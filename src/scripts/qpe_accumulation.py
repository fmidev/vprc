#!/usr/bin/env python
"""Event precipitation accumulations with and without VPR correction.

Evaluates vprc's composite correction on FMI's operational QPE chain:

- composite-products-finland: 600 m ASL pseudo-CAPPI DBZH composite (rack
  ``WAVG``), 250 m EPSG:3067 GeoTIFF, from the public S3 bucket.
- radar_accrate / dbz-to-accrate: rate and 5-min accumulations from the same
  composite, with Z-S where the HARMONIE snow probability exceeds 50 % and Z-R
  elsewhere, interpolated to 1 min along the motion field.

For each 15-min VVP time the script processes every radar as the
radar_vprc_composite DAG does (climatology fallback, quality-weighted
composite), at the composite's CAPPI height, both instantaneous and averaged
over the preceding six hours (legacy pystycappi_ka.pl). Each 5-min step then
uses the latest correction valid at its start and accumulates these variants:

- ``interp_*``: the operational interpolated 5-min accumulation, scaled by
  ``10**(C / (10 b))``. With a constant correction C over the step this equals
  converting the corrected reflectivity, for every 1-min field.
- ``snap_*``: the 5-min dBZ snapshot converted as dbz-to-accrate does, held for
  5 min (no interpolation).
- ``snap_vpr_*``: as ``snap_*``, but Z-R wherever the nearest radar's profile
  shows a melting layer above the antenna (tenable evidence of rain at ground).

Suffixes: ``uncorr`` none, ``inst`` instantaneous, ``avg`` six-hour average,
``avg15`` six-hour average limited to 15 dB as in FMI's operational QPE
(Koistinen and Pohjola 2014, section 4); vprc itself limits at 30 dB (Perl).

The operational phase (snow probability > 50 %) is recovered from the rate
product: for dBZ >= 5 the rate matches exactly one of the two relations.

Outputs per event (1 km block means of the 250 m accumulations):
``accumulations.nc``, ``corrections.nc`` (correction composites, dB) and
``radars.csv`` (per-radar profile source, quality, freezing level, bright band
and correction vs range).

Usage (from the repository root):
    uv run python src/scripts/qpe_accumulation.py fetch-vvp 2026-11-21T06 2026-11-23T06 local/scan/data
    uv run python src/scripts/qpe_accumulation.py fetch-dbz 2026-11-21T06 2026-11-23T06 local/data/qpe/dbz
    uv run python src/scripts/qpe_accumulation.py fetch-accrate 2026-11-21T06 2026-11-23T06 local/data/qpe/accrate
    uv run python src/scripts/qpe_accumulation.py run E1 2026-11-21T06 2026-11-23T06 \\
        --archive local/scan/data --dbz-dir local/data/qpe/dbz \\
        --accrate-dir local/data/qpe/accrate --out local/output/qpe

The fetch commands read dev.tutka (archive and prod accumulation products, kept
about one month) over SSH and the public S3 bucket; they never write remotely.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import click
import numpy as np
import rasterio
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent))

from vprc import average_corrections, process_vvp
from vprc.climatology import generate_climatological_profile
from vprc.composite import CompositeGrid, RadarCorrection, composite_corrections
from vprc.config import get_defaults, get_radar_coords, get_radar_metadata
from vprc.vpr_correction import VPRCorrectionResult, compute_vpr_correction

logger = logging.getLogger("qpe_accumulation")


def radar_coords(radar: str) -> tuple[float, float]:
    """(latitude, longitude) of a configured radar."""
    coords = get_radar_coords(radar)
    if coords is None:
        raise ValueError(f"No coordinates configured for {radar}")
    return coords


def radar_metadata(radar: str) -> dict[str, Any]:
    meta = get_radar_metadata(radar)
    if meta is None:
        raise ValueError(f"Radar {radar} is not configured")
    return meta


# composite-products-finland: rack -pCappi 600 (aboveSeaLevel=true).
CAPPI_HEIGHT_M = 600
STEP = timedelta(minutes=5)
VVP_STEP = timedelta(minutes=15)
# Legacy pystycappi_ka.pl averaged over six hours.
AVG_WINDOW = timedelta(hours=6)
# The DAG's clim_weight and climatology-only quality.
CLIM_WEIGHT = 0.2
MAX_RANGE_KM = 250.0
# 250 m composite cells per 1 km correction cell.
BLOCK = 4
RES_M = 250.0

# dbz-to-accrate finrad-5min.json (image v2025-12-10).
ZR_A, ZR_B = 223.0, 1.53
ZR_A_CONV, ZR_B_CONV = 223.0, 1.43
ZS_A, ZS_B = 115.0, 1.35
# With zr_a == zr_a_c the convective relation starts at 10 log10(zr_a) dBZ.
CONV_DBZ = 10.0 * math.log10(ZR_A)

# DBZH GeoTIFF on S3: uint8, dBZ = 0.5 v - 32.
DBZ_GAIN, DBZ_OFFSET, DBZ_UNDETECT, DBZ_NODATA = 0.5, -32.0, 0, 255
# Phase votes need rates that separate the two relations (equal near 0 dBZ).
PHASE_VOTE_MIN_DBZ = 5.0
# 2 km blocks for filling the recovered phase where there are no votes.
PHASE_BLOCK = 8
# Reach of a radar's melting-layer evidence in the snap_vpr variant.
ML_EVIDENCE_RANGE_KM = 120.0

# Archived HIRLAM freezing levels of these radars are unusable: the operational
# Perl chain runs VIH and NUR with freezing level 0 and garbles KOR's output.
# They borrow the nearest radar's level, converted via ASL.
BORROW_FL = ("KOR", "VIH", "NUR")

S3_URL = "https://fmi-opendata-radar-geotiff.s3.amazonaws.com"
ARCHIVE_HOST = "dev.tutka"
ARCHIVE_ROOT = "/cephfs/radar-archive/raw"
ACCRATE_ROOT = "/smartmet/radar/geotiff/prod/radar-accrate/finrad"

# Koistinen and Pohjola (2014): "The first constraint limits the maximum
# correction to 15 dB everywhere" in FMI's operational QPE.
OPERATIONAL_LIMIT_DB = 15.0

VARIANTS = (
    "interp_uncorr",
    "interp_inst",
    "interp_avg",
    "interp_avg15",
    "snap_uncorr",
    "snap_avg15",
    "snap_vpr_uncorr",
    "snap_vpr_avg15",
)


# ---------------------------------------------------------------------------
# Rate conversion (dbz-to-accrate)
# ---------------------------------------------------------------------------


def rain_rate(dbz: np.ndarray) -> np.ndarray:
    """Rain rate (mm/h) with dbz-to-accrate's stratiform/convective Z-R."""
    strat = 10.0 ** (dbz / (10.0 * ZR_B) - math.log10(ZR_A) / ZR_B)
    conv = 10.0 ** (dbz / (10.0 * ZR_B_CONV) - math.log10(ZR_A_CONV) / ZR_B_CONV)
    return np.where(dbz < CONV_DBZ, strat, conv)


def snow_rate(dbz: np.ndarray) -> np.ndarray:
    """Snow rate (mm/h water equivalent) with dbz-to-accrate's Z-S."""
    return 10.0 ** (dbz / (10.0 * ZS_B) - math.log10(ZS_A) / ZS_B)


def precip_rate(dbz: np.ndarray, snow: np.ndarray) -> np.ndarray:
    """Rate (mm/h) with Z-S where ``snow`` and Z-R elsewhere; 0 where NaN."""
    rate = np.where(snow, snow_rate(dbz), rain_rate(dbz))
    return np.nan_to_num(rate, nan=0.0)


def correction_factor(correction_db: np.ndarray, snow: np.ndarray) -> np.ndarray:
    """Rate factor of a dB correction: 10**(C / (10 b)).

    Exact for every 1-min field of an interpolated accumulation when C is
    constant over the step. The rain exponent ignores the convective relation
    above 23.5 dBZ, which light stratiform events rarely reach.
    """
    # Python-float constants keep the input's dtype (float32 in accumulate_chunk).
    return np.where(
        snow,
        10.0 ** (correction_db / (10.0 * ZS_B)),
        10.0 ** (correction_db / (10.0 * ZR_B)),
    )


def recover_snow_mask(
    dbz: np.ndarray, rate: np.ndarray, block: int = PHASE_BLOCK
) -> np.ndarray | None:
    """Recover dbz-to-accrate's Z-S mask from its rate and the input dBZ.

    Pixels with dBZ >= PHASE_VOTE_MIN_DBZ vote for the relation their rate
    matches. Votes are summed in blocks, and blocks without votes take the
    nearest voted block; the snow probability field is smooth (15 km blur),
    so this fills echo too weak to separate the relations.

    Args:
        dbz: Composite reflectivity (dBZ), NaN without echo.
        rate: dbz-to-accrate rate (mm/h) for the same time, NaN for nodata.

    Returns:
        Boolean mask (True = Z-S), or None if no pixel could vote.
    """
    valid = np.isfinite(dbz) & (dbz >= PHASE_VOTE_MIN_DBZ) & (rate > 0)
    if not valid.any():
        return None
    log_rate = np.log(rate[valid])
    d_rain = np.abs(log_rate - np.log(rain_rate(dbz[valid])))
    d_snow = np.abs(log_rate - np.log(snow_rate(dbz[valid])))
    vote = np.zeros(dbz.shape, dtype=np.int8)
    vote[valid] = np.where(d_snow < d_rain, 1, -1)
    del log_rate, d_rain, d_snow

    ny, nx = dbz.shape
    by, bx = -(-ny // block), -(-nx // block)
    padded = np.zeros((by * block, bx * block), dtype=np.int8)
    padded[:ny, :nx] = vote
    sums = padded.reshape(by, block, bx, block).sum(axis=(1, 3), dtype=np.int32)
    del padded
    known = sums != 0
    _, idx = distance_transform_edt(~known, return_indices=True)
    snow_blocks = (sums > 0)[idx[0], idx[1]]
    mask = np.repeat(np.repeat(snow_blocks, block, axis=0), block, axis=1)[:ny, :nx]
    # Voting pixels keep their own (exact) relation.
    mask[valid] = vote[valid] > 0
    return mask


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventGrid:
    """250 m composite window and the aligned 1 km correction grid."""

    window: Window  # in the 250 m composite raster
    left: float
    top: float

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.window.height), int(self.window.width)

    @property
    def coarse_shape(self) -> tuple[int, int]:
        ny, nx = self.shape
        return ny // BLOCK, nx // BLOCK

    def correction_grid(self) -> CompositeGrid:
        ny, nx = self.coarse_shape
        size = RES_M * BLOCK
        x = self.left + size / 2 + size * np.arange(nx)
        y = self.top - size / 2 - size * np.arange(ny)  # descending, as raster rows
        return CompositeGrid(x=x, y=y, crs=CRS.from_epsg(3067))

    @classmethod
    def covering(
        cls,
        radars: Sequence[str],
        transform: rasterio.Affine,
        raster_shape: tuple[int, int],
    ) -> EventGrid:
        """Window of the composite raster within max range of the radars."""
        tr = Transformer.from_crs(4326, 3067, always_xy=True)
        xy = np.array([tr.transform(*radar_coords(r)[::-1]) for r in radars])
        reach = MAX_RANGE_KM * 1000.0
        col0 = (
            math.floor((xy[:, 0].min() - reach - transform.c) / RES_M / BLOCK) * BLOCK
        )
        col1 = math.ceil((xy[:, 0].max() + reach - transform.c) / RES_M / BLOCK) * BLOCK
        row0 = (
            math.floor((transform.f - xy[:, 1].max() - reach) / RES_M / BLOCK) * BLOCK
        )
        row1 = math.ceil((transform.f - xy[:, 1].min() + reach) / RES_M / BLOCK) * BLOCK
        col0, row0 = max(col0, 0), max(row0, 0)
        col1 = min(col1, raster_shape[1] // BLOCK * BLOCK)
        row1 = min(row1, raster_shape[0] // BLOCK * BLOCK)
        window = Window(col0, row0, col1 - col0, row1 - row0)
        return cls(
            window=window,
            left=transform.c + col0 * RES_M,
            top=transform.f - row0 * RES_M,
        )


def to_fine(field: np.ndarray) -> np.ndarray:
    """Repeat a 1 km field to the 250 m cells it covers."""
    return np.repeat(np.repeat(field, BLOCK, axis=0), BLOCK, axis=1)


def block_sum(field: np.ndarray) -> np.ndarray:
    """Sum 250 m cells to 1 km (float64)."""
    ny, nx = field.shape
    blocks = field.reshape(ny // BLOCK, BLOCK, nx // BLOCK, BLOCK)
    return blocks.sum(axis=(1, 3), dtype=np.float64)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def ts(t: datetime) -> str:
    return t.strftime("%Y%m%d%H%M")


def dbz_path(dbz_dir: Path, t: datetime) -> Path | None:
    """The DBZH composite: ``_finland_`` names from 2026-10-12, ``_composite_`` before."""
    for kind in ("finland", "composite"):
        p = dbz_dir / f"{ts(t)}_{kind}_cappi_600_dbzh_finrad_qc.tif"
        if p.exists():
            return p
    return None


def accrate_path(accrate_dir: Path, t: datetime, quantity: str) -> Path:
    return accrate_dir / f"{ts(t)}_composite_cappi_600_{quantity}_finrad_qc.tif"


def read_dbz(path: Path, window: Window) -> tuple[np.ndarray, np.ndarray]:
    """Reflectivity (dBZ, NaN for undetect and nodata) and the nodata mask."""
    with rasterio.open(path) as ds:
        raw = ds.read(1, window=window)
    nodata = raw == DBZ_NODATA
    dbz = raw.astype(np.float32)
    dbz *= np.float32(DBZ_GAIN)
    dbz += np.float32(DBZ_OFFSET)
    dbz[nodata | (raw == DBZ_UNDETECT)] = np.nan
    return dbz, nodata


def read_accrate(path: Path, window: Window) -> np.ndarray:
    """dbz-to-accrate product in physical units, NaN for nodata."""
    with rasterio.open(path) as ds:
        raw = ds.read(1, window=window)
        nodata = ds.nodata
        gain = float(ds.tags().get("dataset1_data1_what_gain", "0.001"))
    out = raw.astype(np.float32) * gain
    out[raw == nodata] = np.nan
    return out


@dataclass
class RadarState:
    """One radar's profile and correction at one VVP time."""

    time: datetime
    radar: str
    source: (
        str  # observed, clim_only (unusable profile), clim_fallback (missing/failed)
    )
    fl_asl: float
    fl_donor: str | None
    profile_type: str = ""
    bb_detected: bool = False
    bb_bottom_asl: float | None = None
    bb_top_asl: float | None = None
    ml_aloft: bool = False
    correction: VPRCorrectionResult | None = field(default=None, repr=False)


def day_dir(archive: Path, t: datetime, subdir: str) -> Path:
    return archive / t.strftime("%Y/%m/%d") / subdir


def archived_freezing_level(
    archive: Path, subdir: str, t: datetime, radar: str
) -> int | None:
    """HIRLAM freezing level (m above antenna) from the operational Perl .profile."""
    path = (
        day_dir(archive, t, subdir)
        / "VVP_40_corr"
        / radar
        / f"{radar}_{ts(t)}.VVP_40.profile"
    )
    if not path.exists():
        return None
    footer = False
    for line in path.read_text(errors="replace").splitlines()[1:]:
        s = line.strip()
        if s.startswith("kerros,"):
            footer = True
            continue
        if footer and s:
            parts = s.split()
            return int(parts[12]) if len(parts) == 24 else None
    return None


def _distance_km(a: str, b: str) -> float:
    (la1, lo1), (la2, lo2) = radar_coords(a), radar_coords(b)
    p1, p2 = math.radians(la1), math.radians(la2)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(
        math.radians(lo2 - lo1)
    )
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


def freezing_levels_asl(
    archive: Path, subdir: str, t: datetime, radars: Sequence[str]
) -> dict[str, tuple[float, str | None]]:
    """Freezing level (m ASL) per radar and the radar it was borrowed from."""
    own: dict[str, float] = {}
    for r in radars:
        fl = None if r in BORROW_FL else archived_freezing_level(archive, subdir, t, r)
        if fl is not None:
            own[r] = fl + radar_metadata(r)["antenna_height_m"]
    out: dict[str, tuple[float, str | None]] = {}
    for r in radars:
        if r in own:
            out[r] = (own[r], None)
        elif own:
            donor = min(own, key=lambda d: _distance_km(r, d))
            out[r] = (own[donor], donor)
        else:
            raise ValueError(f"No archived freezing level at {t:%Y-%m-%d %H:%M}")
    return out


def climatology_only(radar: str, fl_asl: float) -> VPRCorrectionResult:
    """The DAG's climatology-only correction for a missing or failed profile."""
    # get_radar_metadata() returns the radar section without [defaults].
    meta = {**get_defaults(), **radar_metadata(radar)}
    fl = max(0.0, fl_asl - meta["antenna_height_m"])
    clim = generate_climatological_profile(
        freezing_level_m=fl, lowest_level_m=meta["lowest_level_offset_m"]
    )
    ds = xr.Dataset(
        {"corrected_dbz": (["height"], clim["clim_dbz"].values)},
        coords={"height": clim["height"].values},
        attrs={
            "radar": radar,
            "antenna_height_m": meta["antenna_height_m"],
            "freezing_level_m": fl,
            # The beam geometry of the corrected product, as read_vvp() sets
            # it for observed profiles.
            **{
                key: meta[key]
                for key in (
                    "beamwidth_deg",
                    "horizon_angle_deg",
                    "lowest_elevation_deg",
                )
                if key in meta
            },
        },
    )
    res = compute_vpr_correction(
        ds,
        freezing_level_m=fl,
        include_clim=True,
        clim_weight=CLIM_WEIGHT,
        cappi_heights_m=(CAPPI_HEIGHT_M,),
    )
    res.quality_weight = CLIM_WEIGHT
    return res


def _quiet_vprc() -> None:
    """Silence per-profile processing logs in the worker processes."""
    logging.getLogger("vprc").setLevel(logging.ERROR)


def process_radar(
    args: tuple[Path, str, datetime, str, float, str | None],
) -> RadarState:
    """Process one radar at one time as the DAG does."""
    archive, subdir, t, radar, fl_asl, donor = args
    state = RadarState(t, radar, "observed", fl_asl, donor)
    path = (
        day_dir(archive, t, subdir) / "VVP_40" / radar / f"{ts(t)}_{radar}.VVP_40.txt"
    )
    result: VPRCorrectionResult | None = None
    if path.exists():
        try:
            processed = process_vvp(
                path,
                freezing_level_m=fl_asl,
                clim_weight=CLIM_WEIGHT,
                cappi_heights_m=(CAPPI_HEIGHT_M,),
            )
        except Exception as e:  # noqa: BLE001 - the DAG falls back to climatology
            logger.debug("%s %s failed: %s", radar, ts(t), e)
        else:
            ant = radar_metadata(radar)["antenna_height_m"]
            bb = processed.bright_band
            state.profile_type = processed.classification.profile_type.value
            state.bb_detected = bb.detected
            if bb.detected:
                if bb.bottom_height is not None and bb.bottom_height >= 0:
                    state.bb_bottom_asl = float(bb.bottom_height + ant)
                    state.ml_aloft = bb.bottom_height > 0
                if bb.top_height is not None:
                    state.bb_top_asl = float(bb.top_height + ant)
            result = processed.vpr_correction
            if result is not None and result.corrections.attrs.get(
                "climatology_only", False
            ):
                state.source = "clim_only"
    if result is None:
        result = climatology_only(radar, fl_asl)
        state.source = "clim_fallback"
    # Elevation corrections need the VVP header's angles, which a fallback lacks;
    # average_corrections() requires identical variables, and only CAPPIs are used.
    result.corrections = result.corrections.drop_dims("elevation", errors="ignore")
    state.correction = result
    return state


def radars_in_archive(archive: Path, subdir: str, t: datetime) -> list[str]:
    d = day_dir(archive, t, subdir) / "VVP_40"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def time_range(start: datetime, end: datetime, step: timedelta) -> Iterator[datetime]:
    t = start
    while t <= end:
        yield t
        t += step


def floor_to(t: datetime, step: timedelta) -> datetime:
    epoch = datetime(t.year, t.month, t.day)
    n = (t - epoch) // step
    return epoch + n * step


# ---------------------------------------------------------------------------
# Corrections
# ---------------------------------------------------------------------------


def _radar_correction(
    state: RadarState, result: VPRCorrectionResult
) -> RadarCorrection:
    lat, lon = radar_coords(state.radar)
    return RadarCorrection(state.radar, lat, lon, result, result.quality_weight)


def _composite(
    args: tuple[datetime, list[RadarState], list[list[RadarState]], EventGrid],
) -> tuple[datetime, np.ndarray, np.ndarray]:
    """Instantaneous and time-averaged correction composites (dB) at one time."""
    t, states, history, grid = args
    cgrid = grid.correction_grid()
    inst = composite_corrections(
        [
            _radar_correction(s, s.correction)
            for s in states
            if s.correction is not None
        ],
        cgrid,
        cappi_height_m=CAPPI_HEIGHT_M,
        max_range_km=MAX_RANGE_KM,
    )["correction_db"].values
    averaged = []
    for s, past in zip(states, history, strict=True):
        results = [p.correction for p in past if p.correction is not None]
        avg = average_corrections(
            results, timestamps=[p.time for p in past], weighting="legacy"
        )
        averaged.append(_radar_correction(s, avg))
    avg_field = composite_corrections(
        averaged, cgrid, cappi_height_m=CAPPI_HEIGHT_M, max_range_km=MAX_RANGE_KM
    )["correction_db"].values
    return t, inst.astype(np.float32), avg_field.astype(np.float32)


def compute_corrections(
    archive: Path,
    subdir: str,
    start: datetime,
    end: datetime,
    grid: EventGrid,
    workers: int,
) -> tuple[list[RadarState], xr.Dataset]:
    """Per-radar states and correction composites for every VVP time."""
    first = floor_to(start, VVP_STEP) - AVG_WINDOW + VVP_STEP
    times = list(time_range(first, floor_to(end, VVP_STEP), VVP_STEP))
    jobs = []
    for t in times:
        radars = radars_in_archive(archive, subdir, t)
        if not radars:
            raise click.ClickException(f"No VVP archive for {t:%Y-%m-%d}")
        for r, (fl, donor) in freezing_levels_asl(archive, subdir, t, radars).items():
            jobs.append((archive, subdir, t, r, fl, donor))
    with ProcessPoolExecutor(workers, initializer=_quiet_vprc) as pool:
        states = list(pool.map(process_radar, jobs, chunksize=8))
    logger.info("Processed %d profiles", len(states))

    by_time: dict[datetime, list[RadarState]] = {}
    for s in states:
        by_time.setdefault(s.time, []).append(s)
    by_radar: dict[str, list[RadarState]] = {}
    for s in states:
        by_radar.setdefault(s.radar, []).append(s)

    comp_times = [t for t in times if t >= floor_to(start, VVP_STEP)]
    comp_jobs = []
    for t in comp_times:
        now = by_time[t]
        history = [
            [p for p in by_radar[s.radar] if t - AVG_WINDOW < p.time <= t] for s in now
        ]
        comp_jobs.append((t, now, history, grid))
    with ProcessPoolExecutor(workers) as pool:
        fields = sorted(pool.map(_composite, comp_jobs), key=lambda f: f[0])
    cgrid = grid.correction_grid()
    ds = xr.Dataset(
        {
            "correction_inst": (("time", "y", "x"), np.stack([f[1] for f in fields])),
            "correction_avg": (("time", "y", "x"), np.stack([f[2] for f in fields])),
        },
        coords={"time": [f[0] for f in fields], "y": cgrid.y, "x": cgrid.x},
        attrs={
            "cappi_height_m": CAPPI_HEIGHT_M,
            "avg_window_h": AVG_WINDOW.total_seconds() / 3600,
            "avg_weighting": "legacy",
            "crs": "EPSG:3067",
        },
    )
    for v in ("correction_inst", "correction_avg"):
        ds[v].attrs["units"] = "dB"
    return states, ds


def ml_aloft_field(states: Sequence[RadarState], grid: EventGrid) -> np.ndarray:
    """1 km mask: nearest radar within ML_EVIDENCE_RANGE_KM shows a melting layer aloft."""
    cgrid = grid.correction_grid()
    tr = Transformer.from_crs(4326, 3067, always_xy=True)
    xx, yy = np.meshgrid(cgrid.x, cgrid.y)
    dist = np.stack(
        [
            np.hypot(xx - x, yy - y)
            for x, y in (tr.transform(*radar_coords(s.radar)[::-1]) for s in states)
        ]
    )
    nearest = np.argmin(dist, axis=0)
    in_reach = np.min(dist, axis=0) <= ML_EVIDENCE_RANGE_KM * 1000.0
    aloft = np.array([s.ml_aloft for s in states])
    return aloft[nearest] & in_reach


# ---------------------------------------------------------------------------
# Accumulation
# ---------------------------------------------------------------------------


@dataclass
class ChunkJob:
    steps: list[datetime]
    grid: EventGrid
    dbz_dir: Path
    accrate_dir: Path | None
    corrections: dict[datetime, tuple[np.ndarray, np.ndarray]]  # inst, avg (1 km)
    ml_aloft: dict[datetime, np.ndarray]  # 1 km


@dataclass
class ChunkResult:
    sums: dict[str, np.ndarray]  # 1 km block sums (mm x 16 cells)
    valid_steps: np.ndarray  # 1 km block sums of valid 5-min steps
    snow_steps: np.ndarray  # 1 km block sums of echo steps converted with Z-S
    echo_steps: np.ndarray
    vpr_switched_steps: np.ndarray  # echo steps the ML evidence switched to Z-R
    corr_db_sum: np.ndarray  # sum of the applied avg correction over echo steps
    missing: list[str]


def accumulate_chunk(job: ChunkJob) -> ChunkResult:
    # Each step is summed to 1 km at once, so a worker holds only one step's
    # 250 m fields (float32) and 1 km sums: about 1.4 GB for the Finnish window,
    # instead of 2.5 GB with full-resolution accumulators.
    coarse = job.grid.coarse_shape
    acc = {v: np.zeros(coarse) for v in VARIANTS}
    counts = {
        k: np.zeros(coarse) for k in ("valid", "snow", "echo", "switched", "corr")
    }
    missing: list[str] = []
    hours = np.float32(STEP.total_seconds() / 3600.0)
    for t in job.steps:
        p = dbz_path(job.dbz_dir, t)
        if p is None:
            missing.append(f"dbz {ts(t)}")
            continue
        dbz, nodata = read_dbz(p, job.grid.window)
        interp: np.ndarray | None = None
        snow: np.ndarray | None = None
        if job.accrate_dir is not None:
            acc5 = accrate_path(job.accrate_dir, t, "acrr5min")
            rate_p = accrate_path(job.accrate_dir, t, "rate")
            if acc5.exists() and rate_p.exists():
                interp = read_accrate(acc5, job.grid.window)
                snow = recover_snow_mask(dbz, read_accrate(rate_p, job.grid.window))
            else:
                missing.append(f"accrate {ts(t)}")
        if snow is None:
            # Without a recoverable phase, skip the step rather than guess it.
            if np.isfinite(dbz).any():
                missing.append(f"phase {ts(t)}")
                continue
            snow = np.zeros(dbz.shape, dtype=bool)
        if interp is None:
            missing.append(f"interp {ts(t)}")
            continue

        vvp_t = floor_to(t - STEP, VVP_STEP)
        inst_c, avg_c = (
            to_fine(np.nan_to_num(c, nan=0.0).astype(np.float32))
            for c in job.corrections[vvp_t]
        )
        avg15_c = np.minimum(avg_c, np.float32(OPERATIONAL_LIMIT_DB))
        echo = np.isfinite(dbz)
        counts["valid"] += block_sum(~nodata & np.isfinite(interp))
        counts["echo"] += block_sum(echo)
        counts["snow"] += block_sum(echo & snow)
        counts["corr"] += block_sum(np.where(echo, avg_c, np.float32(0.0)))

        interp0 = np.nan_to_num(interp, copy=False)
        acc["interp_uncorr"] += block_sum(interp0)
        acc["interp_inst"] += block_sum(interp0 * correction_factor(inst_c, snow))
        acc["interp_avg"] += block_sum(interp0 * correction_factor(avg_c, snow))
        acc["interp_avg15"] += block_sum(interp0 * correction_factor(avg15_c, snow))
        del interp, interp0, inst_c
        acc["snap_uncorr"] += block_sum(precip_rate(dbz, snow) * hours)
        acc["snap_avg15"] += block_sum(precip_rate(dbz + avg15_c, snow) * hours)
        vpr_snow = snow & ~to_fine(job.ml_aloft[vvp_t])
        counts["switched"] += block_sum(echo & snow & ~vpr_snow)
        acc["snap_vpr_uncorr"] += block_sum(precip_rate(dbz, vpr_snow) * hours)
        acc["snap_vpr_avg15"] += block_sum(precip_rate(dbz + avg15_c, vpr_snow) * hours)
    return ChunkResult(
        sums=acc,
        valid_steps=counts["valid"],
        snow_steps=counts["snow"],
        echo_steps=counts["echo"],
        vpr_switched_steps=counts["switched"],
        corr_db_sum=counts["corr"],
        missing=missing,
    )


def accumulate(
    start: datetime,
    end: datetime,
    grid: EventGrid,
    dbz_dir: Path,
    accrate_dir: Path | None,
    corrections: xr.Dataset,
    ml_aloft: dict[datetime, np.ndarray],
    workers: int,
) -> tuple[xr.Dataset, list[str]]:
    steps = list(time_range(start + STEP, end, STEP))
    chunks = [steps[i : i + 12] for i in range(0, len(steps), 12)]
    cfields = {
        t: (
            corrections["correction_inst"].sel(time=t).values,
            corrections["correction_avg"].sel(time=t).values,
        )
        for t in corrections["time"].values.astype("datetime64[s]").astype(datetime)
    }
    jobs = []
    for chunk in chunks:
        need = {floor_to(t - STEP, VVP_STEP) for t in chunk}
        jobs.append(
            ChunkJob(
                chunk,
                grid,
                dbz_dir,
                accrate_dir,
                {t: cfields[t] for t in need},
                {t: ml_aloft[t] for t in need},
            )
        )
    total: ChunkResult | None = None
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(accumulate_chunk, jobs):
            if total is None:
                total = res
                continue
            for v in VARIANTS:
                total.sums[v] += res.sums[v]
            total.valid_steps += res.valid_steps
            total.snow_steps += res.snow_steps
            total.echo_steps += res.echo_steps
            total.vpr_switched_steps += res.vpr_switched_steps
            total.corr_db_sum += res.corr_db_sum
            total.missing += res.missing
    assert total is not None
    cells = BLOCK * BLOCK
    cgrid = grid.correction_grid()
    dims = ("y", "x")
    data = {v: (dims, (total.sums[v] / cells).astype(np.float32)) for v in VARIANTS}
    n_steps = len(steps)
    data["valid_fraction"] = (
        dims,
        (total.valid_steps / cells / n_steps).astype(np.float32),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        data["snow_fraction"] = (
            dims,
            (total.snow_steps / total.echo_steps).astype(np.float32),
        )
        data["vpr_switched_fraction"] = (
            dims,
            (total.vpr_switched_steps / total.echo_steps).astype(np.float32),
        )
        data["mean_correction_avg"] = (
            dims,
            (total.corr_db_sum / total.echo_steps).astype(np.float32),
        )
    data["echo_fraction"] = (
        dims,
        (total.echo_steps / cells / n_steps).astype(np.float32),
    )
    ds = xr.Dataset(
        data,
        coords={"y": cgrid.y, "x": cgrid.x},
        attrs={
            "start": start.isoformat(),
            "end": end.isoformat(),
            "n_steps": n_steps,
            "crs": "EPSG:3067",
            "units": "mm (1 km block mean of 250 m accumulations)",
        },
    )
    return ds, total.missing


def write_radar_table(states: Sequence[RadarState], path: Path) -> None:
    ranges = (50, 100, 150, 200, 250)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "time",
                "radar",
                "source",
                "quality",
                "fl_asl",
                "fl_donor",
                "profile_type",
                "bb_detected",
                "bb_bottom_asl",
                "bb_top_asl",
                "ml_aloft",
                *[f"corr_{r}km" for r in ranges],
            ]
        )
        for s in sorted(states, key=lambda s: (s.time, s.radar)):
            c = s.correction
            assert c is not None
            var = "cappi_blended_correction_db"
            if var not in c.corrections:
                var = "cappi_correction_db"
            prof = c.corrections[var].sel(cappi_height=CAPPI_HEIGHT_M, method="nearest")
            vals = prof.interp(range_km=list(ranges)).values
            w.writerow(
                [
                    s.time.isoformat(),
                    s.radar,
                    s.source,
                    f"{c.quality_weight:.3f}",
                    f"{s.fl_asl:.0f}",
                    s.fl_donor or "",
                    s.profile_type,
                    int(s.bb_detected),
                    "" if s.bb_bottom_asl is None else f"{s.bb_bottom_asl:.0f}",
                    "" if s.bb_top_asl is None else f"{s.bb_top_asl:.0f}",
                    int(s.ml_aloft),
                    *[f"{v:.2f}" for v in vals],
                ]
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DATETIME = click.DateTime(formats=["%Y-%m-%dT%H", "%Y-%m-%dT%H:%M", "%Y%m%d%H%M"])


@click.group()
@click.option("-v", "--verbose", is_flag=True)
def cli(verbose: bool) -> None:
    """VPR-corrected event accumulations."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


@cli.command("fetch-dbz")
@click.argument("start", type=DATETIME)
@click.argument("end", type=DATETIME)
@click.argument("dest", type=click.Path(path_type=Path))
def fetch_dbz(start: datetime, end: datetime, dest: Path) -> None:
    """Download 5-min DBZH composites from the public S3 bucket."""
    dest.mkdir(parents=True, exist_ok=True)

    def get(t: datetime) -> bool:
        for kind in ("finland", "composite"):
            name = f"{ts(t)}_{kind}_cappi_600_dbzh_finrad_qc.tif"
            url = f"{S3_URL}/{t:%Y/%m/%d}/finrad/{name}"
            try:
                urllib.request.urlretrieve(url, dest / f"{name}.part")
            except urllib.error.HTTPError:
                continue
            (dest / f"{name}.part").rename(dest / name)
            return True
        logger.warning("No DBZH composite for %s", ts(t))
        return False

    todo = [t for t in time_range(start, end, STEP) if dbz_path(dest, t) is None]
    with ThreadPoolExecutor(8) as pool:
        n = sum(pool.map(get, todo))
    logger.info("Downloaded %d files", n)


@cli.command("fetch-accrate")
@click.argument("start", type=DATETIME)
@click.argument("end", type=DATETIME)
@click.argument("dest", type=click.Path(path_type=Path))
@click.option("--host", default=ARCHIVE_HOST, show_default=True)
@click.option("--root", default=ACCRATE_ROOT, show_default=True)
def fetch_accrate(
    start: datetime, end: datetime, dest: Path, host: str, root: str
) -> None:
    """Copy interpolated 5-min accumulations and rates (read-only SSH)."""
    dest.mkdir(parents=True, exist_ok=True)
    names = [
        f"accrate-5min/{ts(t)}_composite_cappi_600_{q}_finrad_qc.tif"
        for t in time_range(start, end, STEP)
        for q in ("acrr5min", "rate")
        if not accrate_path(dest, t, q).exists()
    ]
    for i in range(0, len(names), 200):
        batch = " ".join(names[i : i + 200])
        tar = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", host, f"cd {root} && tar -cf - {batch}"],
            stdout=subprocess.PIPE,
        )
        subprocess.run(
            ["tar", "-xf", "-", "--strip-components=1", "-C", str(dest)],
            stdin=tar.stdout,
            check=True,
        )
        tar.wait()
    logger.info("Requested %d files", len(names))


@cli.command("fetch-vvp")
@click.argument("start", type=DATETIME)
@click.argument("end", type=DATETIME)
@click.argument("dest", type=click.Path(path_type=Path))
@click.option("--host", default=ARCHIVE_HOST, show_default=True)
@click.option("--root", default=ARCHIVE_ROOT, show_default=True)
def fetch_vvp(start: datetime, end: datetime, dest: Path, host: str, root: str) -> None:
    """Copy VVP inputs and operational .profile files for the averaging window too."""
    first = start - AVG_WINDOW
    day = datetime(first.year, first.month, first.day)
    while day <= end:
        d = f"{day:%Y/%m/%d}"
        (dest / d).mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-am",
                "--timeout=120",
                "--include=VVP_40/",
                "--include=VVP_40/*/",
                "--include=VVP_40/*/*_???.VVP_40.txt",
                "--include=VVP_40_corr/",
                "--include=VVP_40_corr/*/",
                "--include=VVP_40_corr/*/*.VVP_40.profile",
                "--exclude=*",
                f"{host}:{root}/{d}/iris/products/",
                f"{dest / d}/",
            ],
            check=True,
        )
        day += timedelta(days=1)


@cli.command()
@click.argument("name")
@click.argument("start", type=DATETIME)
@click.argument("end", type=DATETIME)
@click.option("--archive", type=click.Path(exists=True, path_type=Path), required=True)
@click.option(
    "--archive-subdir",
    default="",
    help="Between the date and VVP_40, e.g. iris/products on dev.tutka.",
)
@click.option("--dbz-dir", type=click.Path(exists=True, path_type=Path), required=True)
@click.option(
    "--accrate-dir", type=click.Path(exists=True, path_type=Path), required=True
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=Path("local/output/qpe")
)
@click.option(
    "--workers",
    type=int,
    default=min(4, os.cpu_count() or 1),
    show_default=True,
    help="Worker processes; accumulation needs about 1.5 GB each.",
)
def run(
    name: str,
    start: datetime,
    end: datetime,
    archive: Path,
    archive_subdir: str,
    dbz_dir: Path,
    accrate_dir: Path,
    out: Path,
    workers: int,
) -> None:
    """Compute corrections and accumulations for event NAME over (START, END]."""
    out = out / name
    out.mkdir(parents=True, exist_ok=True)
    first = dbz_path(dbz_dir, start + STEP)
    if first is None:
        raise click.ClickException(
            f"No DBZH composite for {ts(start + STEP)} in {dbz_dir}"
        )
    with rasterio.open(first) as ds:
        transform, raster_shape = ds.transform, ds.shape
    radars = radars_in_archive(archive, archive_subdir, start)
    grid = EventGrid.covering(radars, transform, raster_shape)
    logger.info("Window %s, %d radars", grid.window, len(radars))

    states, corrections = compute_corrections(
        archive, archive_subdir, start, end, grid, workers
    )
    write_radar_table(states, out / "radars.csv")
    enc = {
        v: {"dtype": "int16", "scale_factor": 0.01, "_FillValue": -32768, "zlib": True}
        for v in ("correction_inst", "correction_avg")
    }
    corrections.to_netcdf(out / "corrections.nc", encoding=enc)
    logger.info("Wrote corrections for %d times", corrections.sizes["time"])

    by_time: dict[datetime, list[RadarState]] = {}
    for s in states:
        by_time.setdefault(s.time, []).append(s)
    ml = {
        t: ml_aloft_field(by_time[t], grid)
        for t in by_time
        if t >= floor_to(start, VVP_STEP)
    }

    acc, missing = accumulate(
        start, end, grid, dbz_dir, accrate_dir, corrections, ml, workers
    )
    acc.attrs["event"] = name
    acc.attrs["missing"] = len(missing)
    acc.to_netcdf(
        out / "accumulations.nc", encoding={v: {"zlib": True} for v in acc.data_vars}
    )
    if missing:
        (out / "missing.txt").write_text("\n".join(missing) + "\n")
        logger.warning("%d steps missing inputs, see missing.txt", len(missing))
    logger.info("Wrote %s", out / "accumulations.nc")


if __name__ == "__main__":
    cli()
