#!/usr/bin/env python
"""Figures and statistics for an event made by qpe_accumulation.py.

Compares the accumulation variants with each other and with FMI's hourly
precipitation gauges (open data WFS, ``PRA_PT1H_ACC``, hour-ending values),
stratified by distance to the nearest radar as in Koistinen and Pohjola
(2014), Table 3. Gauge totals are compared with the mean of the 3 x 3 km
around the gauge; a gauge counts if every hour is reported and the total is
at least 1 mm. The gauge's mean temperature during precipitating hours gives
its phase class (snow <= 0.5 degC < mixed < 2.5 degC <= rain). Snowfall
undercatch makes absolute snow biases unreliable; the trend with range is the
robust part.

Usage (from the repository root):
    uv run python src/scripts/qpe_report.py local/output/qpe/E1

Writes ``gauges.csv`` (cached), ``gauge_points.csv`` (gauges >= 1 mm with
each variant's value), ``stats.json`` and PNG figures into the event
directory. For each corrected interpolated variant, ``stats.json`` also gives
the slope of the uncorrected radar/gauge ratio (dB) against the applied
correction (dB) over the gauges: -1 if the correction explains the ratios, 0
if it only adds scatter. Coastlines are drawn when pyshp and Natural Earth shapefiles
(cartopy's cache) are available: ``uv run --with pyshp ...``.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent.parent))

from vprc.config import get_radar_coords

logger = logging.getLogger("qpe_report")

WFS_URL = "https://opendata.fmi.fi/wfs"
WFS_BBOX = "19.0,59.5,32.0,70.2"
GAUGE_MIN_MM = 1.0
SNOW_MAX_C, RAIN_MIN_C = 0.5, 2.5
VALID_MIN = 0.95
RANGE_BINS_KM = (0, 50, 100, 150, 200, 250)
PROFILE_BIN_KM = 10
NE = Path.home() / ".local/share/cartopy/shapefiles/natural_earth"

INK, INK2, HAIR, SURFACE = "#191919", "#666666", "#c2c2c2", "#ffffff"
COLORS = {
    "uncorr": "#8a8a8a",
    "inst": "#f47230",
    "avg": "#6a4ce2",
    "avg15": "#257de0",
}
LABELS = {
    "interp_uncorr": "uncorrected",
    "interp_inst": "instantaneous",
    "interp_avg": "6 h average",
    "interp_avg15": "6 h average, 15 dB limit",
    "snap_uncorr": "uncorrected, 5-min snapshots",
    "snap_avg15": "6 h average, 15 dB limit, snapshots",
    "snap_vpr_uncorr": "uncorrected, ML phase",
    "snap_vpr_avg15": "6 h average, 15 dB limit, ML phase",
}
MAIN = ("interp_uncorr", "interp_inst", "interp_avg", "interp_avg15")
ACC_LEVELS = [0.1, 0.3, 1, 2, 4, 8, 16, 32, 64]
ACC_CMAP = LinearSegmentedColormap.from_list(
    "acc",
    [
        "#e8f1fb",
        "#9cc5f0",
        "#4a90dc",
        "#2a5fb0",
        "#6a4ce2",
        "#b23ab8",
        "#e8506b",
        "#f4a340",
    ],
)
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered",
    ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647", "#8a1c1d"],
)


def _color(variant: str) -> str:
    return COLORS[variant.rsplit("_", 1)[-1]]


# ---------------------------------------------------------------------------
# Gauges
# ---------------------------------------------------------------------------


@dataclass
class Gauge:
    lat: float
    lon: float
    total_mm: float
    hours: int
    temp_c: float | None

    @property
    def phase(self) -> str:
        if self.temp_c is None:
            return "unknown"
        if self.temp_c <= SNOW_MAX_C:
            return "snow"
        if self.temp_c >= RAIN_MIN_C:
            return "rain"
        return "mixed"


def _wfs_chunk(
    start: datetime, end: datetime
) -> list[tuple[float, float, datetime, str, float]]:
    query = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "getFeature",
        "storedquery_id": "fmi::observations::weather::hourly::simple",
        "bbox": WFS_BBOX,
        "starttime": f"{start:%Y-%m-%dT%H:%M:%SZ}",
        "endtime": f"{end:%Y-%m-%dT%H:%M:%SZ}",
        "parameters": "PRA_PT1H_ACC,TA_PT1H_AVG",
    }
    url = f"{WFS_URL}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        root = ET.fromstring(resp.read())
    ns = {
        "BsWfs": "http://xml.fmi.fi/schema/wfs/2.0",
        "gml": "http://www.opengis.net/gml/3.2",
    }
    rows = []
    for el in root.iter("{http://xml.fmi.fi/schema/wfs/2.0}BsWfsElement"):
        pos = el.find("BsWfs:Location/gml:Point/gml:pos", ns)
        t = el.find("BsWfs:Time", ns)
        name = el.find("BsWfs:ParameterName", ns)
        value = el.find("BsWfs:ParameterValue", ns)
        if pos is None or t is None or name is None or value is None:
            continue
        assert pos.text and t.text and name.text
        lat, lon = (float(v) for v in pos.text.split())
        when = datetime.strptime(t.text, "%Y-%m-%dT%H:%M:%SZ")
        rows.append((lat, lon, when, name.text, float(value.text or "nan")))
    return rows


def fetch_gauges(start: datetime, end: datetime, cache: Path) -> list[Gauge]:
    """Hourly gauge totals over (start, end], cached as CSV."""
    if not cache.exists():
        rows = []
        t = start + timedelta(hours=1)
        while t <= end:
            t1 = min(t + timedelta(hours=23), end)
            rows += _wfs_chunk(t, t1)
            t = t1 + timedelta(hours=1)
        with cache.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lat", "lon", "time", "parameter", "value"])
            for lat, lon, when, name, value in rows:
                w.writerow([lat, lon, when.isoformat(), name, value])
    precip: dict[tuple[float, float], dict[datetime, float]] = defaultdict(dict)
    temp: dict[tuple[float, float], dict[datetime, float]] = defaultdict(dict)
    with cache.open() as f:
        for rec in csv.DictReader(f):
            key = (float(rec["lat"]), float(rec["lon"]))
            when = datetime.fromisoformat(rec["time"])
            target = precip if rec["parameter"] == "PRA_PT1H_ACC" else temp
            target[key][when] = float(rec["value"])
    n_hours = int((end - start) / timedelta(hours=1))
    gauges = []
    for key, series in precip.items():
        vals = [v for v in series.values() if math.isfinite(v)]
        if len(vals) < n_hours:
            continue
        wet = [
            temp[key].get(t) for t, v in series.items() if math.isfinite(v) and v > 0
        ]
        wet_t = [v for v in wet if v is not None and math.isfinite(v)]
        tmean = float(np.mean(wet_t)) if wet_t else None
        gauges.append(Gauge(key[0], key[1], float(sum(vals)), len(vals), tmean))
    return gauges


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def radar_xy(radars: list[str]) -> np.ndarray:
    tr = Transformer.from_crs(4326, 3067, always_xy=True)
    xy = []
    for r in radars:
        coords = get_radar_coords(r)
        if coords is None:
            raise ValueError(f"No coordinates configured for {r}")
        xy.append(tr.transform(coords[1], coords[0]))
    return np.array(xy)


def nearest_radar(ds: xr.Dataset, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (km) to and index of the nearest radar for every cell."""
    xx, yy = np.meshgrid(ds["x"].values, ds["y"].values)
    d = np.stack([np.hypot(xx - x, yy - y) for x, y in xy]) / 1000.0
    return d.min(axis=0), d.argmin(axis=0)


def coastlines() -> list[np.ndarray]:
    try:
        import shapefile  # type: ignore[import-not-found]
    except ImportError:
        return []
    tr = Transformer.from_crs(4326, 3067, always_xy=True)
    lines = []
    for name in (
        "physical/ne_50m_coastline",
        "cultural/ne_50m_admin_0_boundary_lines_land",
    ):
        path = NE / f"{name}.shp"
        if not path.exists():
            continue
        for shp in shapefile.Reader(str(path)).shapes():
            pts = np.asarray(shp.points)
            if pts.size == 0:
                continue
            if not (
                (pts[:, 0] > 10)
                & (pts[:, 0] < 40)
                & (pts[:, 1] > 55)
                & (pts[:, 1] < 72)
            ).any():
                continue
            parts = [*shp.parts, len(pts)]
            for a, b in zip(parts[:-1], parts[1:], strict=False):
                x, y = tr.transform(pts[a:b, 0], pts[a:b, 1])
                lines.append(np.column_stack([x, y]))
    return lines


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def gauge_values(
    ds: xr.Dataset, gauges: list[Gauge], variants: tuple[str, ...]
) -> list[dict[str, Any]]:
    tr = Transformer.from_crs(4326, 3067, always_xy=True)
    x, y = ds["x"].values, ds["y"].values
    out = []
    for g in gauges:
        gx, gy = tr.transform(g.lon, g.lat)
        i = int(np.argmin(np.abs(y - gy)))
        j = int(np.argmin(np.abs(x - gx)))
        if abs(y[i] - gy) > 1000 or abs(x[j] - gx) > 1000:
            continue
        box = (slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2))
        if float(ds["valid_fraction"].values[box].min()) < VALID_MIN:
            continue
        row: dict[str, Any] = {
            "lat": g.lat,
            "lon": g.lon,
            "x": gx,
            "y": gy,
            "gauge_mm": g.total_mm,
            "phase": g.phase,
            "temp_c": g.temp_c,
        }
        for v in variants:
            row[v] = float(np.nanmean(ds[v].values[box]))
        out.append(row)
    return out


def bias_by_range(
    rows: list[dict[str, Any]], variants: tuple[str, ...], phase: str | None = None
) -> list[dict[str, Any]]:
    """10 log10(sum radar / sum gauge) per range bin (gauges >= 1 mm)."""
    out = []
    for lo, hi in zip(RANGE_BINS_KM[:-1], RANGE_BINS_KM[1:], strict=False):
        sel = [
            r
            for r in rows
            if lo <= r["range_km"] < hi
            and r["gauge_mm"] >= GAUGE_MIN_MM
            and (phase is None or r["phase"] == phase)
        ]
        entry: dict[str, Any] = {"range_km": f"{lo}-{hi}", "n": len(sel)}
        gsum = sum(r["gauge_mm"] for r in sel)
        for v in variants:
            rsum = sum(r[v] for r in sel)
            entry[v] = (
                round(10 * math.log10(rsum / gsum), 2) if sel and rsum > 0 else None
            )
        out.append(entry)
    return out


def range_profile(
    ds: xr.Dataset,
    dist: np.ndarray,
    valid: np.ndarray,
    variants: tuple[str, ...],
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    edges = np.arange(0, 251, PROFILE_BIN_KM)
    centres = (edges[:-1] + edges[1:]) / 2
    sel = valid if mask is None else valid & mask
    idx = np.digitize(dist[sel], edges) - 1
    prof = {}
    for v in variants:
        vals = ds[v].values[sel]
        sums = np.bincount(idx, weights=vals, minlength=len(edges))[: len(centres)]
        counts = np.bincount(idx, minlength=len(edges))[: len(centres)]
        with np.errstate(invalid="ignore", divide="ignore"):
            prof[v] = np.where(counts >= 20, sums / counts, np.nan)
    return centres, prof


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color="#e7e7e7", lw=0.6)
    ax.tick_params(labelsize=8.5, colors=INK2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(HAIR)


def _map_axes(
    ax: plt.Axes, ds: xr.Dataset, xy: np.ndarray, coast: list[np.ndarray]
) -> None:
    for line in coast:
        ax.plot(line[:, 0], line[:, 1], color="#4d4d4d", lw=0.5)
    ax.plot(xy[:, 0], xy[:, 1], "^", ms=4, color=INK)
    ax.set_xlim(ds["x"].values.min(), ds["x"].values.max())
    ax.set_ylim(ds["y"].values.min(), ds["y"].values.max())
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_maps(
    ds: xr.Dataset,
    rows: list[dict[str, Any]],
    xy: np.ndarray,
    valid: np.ndarray,
    coast: list[np.ndarray],
    title: str,
    path: Path,
) -> None:
    extent = (
        ds["x"].values.min() - 500,
        ds["x"].values.max() + 500,
        ds["y"].values.min() - 500,
        ds["y"].values.max() + 500,
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 13.2), constrained_layout=True)
    norm = BoundaryNorm(ACC_LEVELS, ACC_CMAP.N, extend="both")
    bias_norm = TwoSlopeNorm(vcenter=0, vmin=-10, vmax=10)
    for ax, v in zip(
        axes[0], ("interp_uncorr", "interp_avg15", "interp_avg"), strict=True
    ):
        field = np.where(valid, ds[v].values, np.nan)
        im = ax.imshow(
            field,
            extent=extent,
            origin="upper",
            cmap=ACC_CMAP,
            norm=norm,
            interpolation="nearest",
        )
        _map_axes(ax, ds, xy, coast)
        good = [r for r in rows if r["gauge_mm"] >= GAUGE_MIN_MM]
        if good:
            b = [10 * math.log10(max(r[v], 0.01) / r["gauge_mm"]) for r in good]
            sc = ax.scatter(
                [r["x"] for r in good],
                [r["y"] for r in good],
                c=b,
                cmap=DIVERGING,
                norm=bias_norm,
                s=22,
                edgecolors=INK,
                linewidths=0.4,
                zorder=5,
            )
        ax.set_title(
            f"{LABELS[v]}: mean {np.nanmean(field):.2f} mm",
            loc="left",
            fontsize=10.5,
            color=INK,
        )
    fig.colorbar(
        im,
        ax=axes[0, :2],
        orientation="horizontal",
        shrink=0.6,
        label="accumulation (mm)",
    )
    if rows:
        fig.colorbar(
            sc,
            ax=axes[0, 2],
            orientation="horizontal",
            shrink=0.9,
            label="gauge points: 10 log10(radar / gauge) (dB)",
        )

    ax = axes[1, 0]
    f = np.where(valid, ds["snow_fraction"].values, np.nan)
    im = ax.imshow(
        f,
        extent=extent,
        origin="upper",
        cmap="PuBu",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    _map_axes(ax, ds, xy, coast)
    ax.set_title(
        "operational Z-S share of echo steps", loc="left", fontsize=10.5, color=INK
    )
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.9)

    ax = axes[1, 1]
    f = np.where(valid, ds["mean_correction_avg"].values, np.nan)
    im = ax.imshow(
        f,
        extent=extent,
        origin="upper",
        cmap=DIVERGING,
        norm=TwoSlopeNorm(vcenter=0, vmin=-10, vmax=30),
        interpolation="nearest",
    )
    _map_axes(ax, ds, xy, coast)
    ax.contour(
        ds["x"].values,
        ds["y"].values,
        np.nan_to_num(f),
        levels=[15],
        colors=INK,
        linewidths=0.8,
    )
    ax.set_title(
        "mean 6 h average correction on echo (dB)", loc="left", fontsize=10.5, color=INK
    )
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.9)

    ax = axes[1, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = 10 * np.log10(ds["interp_avg15"].values / ds["interp_uncorr"].values)
    ratio = np.where(valid & (ds["interp_uncorr"].values >= 0.1), ratio, np.nan)
    im = ax.imshow(
        ratio,
        extent=extent,
        origin="upper",
        cmap=DIVERGING,
        norm=TwoSlopeNorm(vcenter=0, vmin=-6, vmax=12),
        interpolation="nearest",
    )
    _map_axes(ax, ds, xy, coast)
    ax.set_title(
        "15 dB limit / uncorrected (dB), >= 0.1 mm",
        loc="left",
        fontsize=10.5,
        color=INK,
    )
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def plot_ranges(
    centres: np.ndarray,
    prof: dict[str, np.ndarray],
    bias: dict[str, list[dict[str, Any]]],
    interp_snap: dict[str, np.ndarray],
    title: str,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    ax = axes[0]
    for v in MAIN:
        ax.plot(centres, prof[v], color=_color(v), lw=2, label=LABELS[v])
    ax.set_xlabel("distance to nearest radar (km)", fontsize=9, color=INK2)
    ax.set_ylabel("mean accumulation (mm)", fontsize=9, color=INK2)
    ax.set_title(
        "(a) Area-mean accumulation vs range", loc="left", fontsize=10.5, color=INK
    )
    ax.legend(fontsize=8.5, frameon=False)

    ax = axes[1]
    mids = [
        (lo + hi) / 2
        for lo, hi in zip(RANGE_BINS_KM[:-1], RANGE_BINS_KM[1:], strict=False)
    ]
    styles = {"all": "-", "snow": "--", "rain": ":"}
    for phase, rows in bias.items():
        for v in MAIN:
            vals = [r[v] if r[v] is not None else np.nan for r in rows]
            ax.plot(
                mids,
                vals,
                styles[phase],
                marker="o",
                ms=4,
                color=_color(v),
                label=f"{LABELS[v]} ({phase})" if phase == "all" else None,
            )
        counts = [r["n"] for r in rows]
        if phase == "all":
            for m, n in zip(mids, counts, strict=True):
                ax.annotate(
                    f"n={n}",
                    (m, 0),
                    xytext=(0, -14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=INK2,
                )
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(0, 250)
    ax.set_xlabel("distance to nearest radar (km)", fontsize=9, color=INK2)
    ax.set_ylabel("10 log10(sum radar / sum gauge) (dB)", fontsize=9, color=INK2)
    ax.set_title(
        "(b) Gauge bias vs range: all solid, snow dashed, rain dotted",
        loc="left",
        fontsize=10.5,
        color=INK,
    )
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    ax = axes[2]
    for name, ratio_db in interp_snap.items():
        ax.plot(centres, ratio_db, lw=2, label=name)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("distance to nearest radar (km)", fontsize=9, color=INK2)
    ax.set_ylabel("dB", fontsize=9, color=INK2)
    ax.set_title(
        "(c) Snapshots vs interpolated, ML phase vs operational",
        loc="left",
        fontsize=10.5,
        color=INK,
    )
    ax.legend(fontsize=8, frameon=False)
    for a in axes:
        _style(a)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def plot_radars(
    ds: xr.Dataset,
    dist: np.ndarray,
    near: np.ndarray,
    valid: np.ndarray,
    radars: list[str],
    title: str,
    path: Path,
) -> None:
    n = len(radars)
    ncols = 4
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(16, 3.3 * nrows), constrained_layout=True, sharex=True
    )
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        if k >= n:
            ax.axis("off")
            continue
        centres, prof = range_profile(ds, dist, valid, MAIN, mask=near == k)
        for v in MAIN:
            ax.plot(centres, prof[v], color=_color(v), lw=1.8, label=LABELS[v])
        ax.set_title(radars[k], loc="left", fontsize=10, color=INK)
        _style(ax)
        if k == 0:
            ax.legend(fontsize=7.5, frameon=False)
    fig.supxlabel(
        "distance to the radar, cells where it is the nearest (km)",
        fontsize=9,
        color=INK2,
    )
    fig.supylabel("mean accumulation (mm)", fontsize=9, color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(path, dpi=100, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.command()
@click.argument(
    "event_dir", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("--gauges/--no-gauges", default=True, show_default=True)
def main(event_dir: Path, gauges: bool) -> None:
    """Report on the accumulations in EVENT_DIR."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ds = xr.open_dataset(event_dir / "accumulations.nc").load()
    start = datetime.fromisoformat(ds.attrs["start"])
    end = datetime.fromisoformat(ds.attrs["end"])
    name = ds.attrs.get("event", event_dir.name)
    with (event_dir / "radars.csv").open() as f:
        table = list(csv.DictReader(f))
    radars = sorted({r["radar"] for r in table})
    xy = radar_xy(radars)
    dist, near = nearest_radar(ds, xy)
    valid = (ds["valid_fraction"].values >= VALID_MIN) & (dist <= 250)
    variants = tuple(v for v in LABELS if v in ds)

    rows: list[dict[str, Any]] = []
    if gauges:
        gauge_list = fetch_gauges(start, end, event_dir / "gauges.csv")
        rows = gauge_values(ds, gauge_list, variants)
        tr = Transformer.from_crs(4326, 3067, always_xy=True)
        for r in rows:
            gx, gy = tr.transform(r["lon"], r["lat"])
            r["range_km"] = float(np.min(np.hypot(xy[:, 0] - gx, xy[:, 1] - gy)) / 1000)
        logger.info("%d gauges with complete hourly data inside coverage", len(rows))
    bias = {
        p: bias_by_range(rows, variants, None if p == "all" else p)
        for p in ("all", "snow", "rain")
    }

    centres, prof = range_profile(ds, dist, valid, variants)
    with np.errstate(invalid="ignore", divide="ignore"):
        interp_snap = {
            "uncorrected: snapshots / interpolated": 10
            * np.log10(prof["snap_uncorr"] / prof["interp_uncorr"]),
            "15 dB limit: snapshots / interpolated": 10
            * np.log10(prof["snap_avg15"] / prof["interp_avg15"]),
            "uncorrected: ML phase / operational": 10
            * np.log10(prof["snap_vpr_uncorr"] / prof["snap_uncorr"]),
        }
    stats: dict[str, Any] = {
        "event": name,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "missing_steps": int(ds.attrs.get("missing", 0)),
        "area_mean_mm": {
            v: round(float(np.nanmean(ds[v].values[valid])), 3) for v in variants
        },
        "snow_share_of_echo_steps": round(
            float(np.nanmean(ds["snow_fraction"].values[valid])), 3
        ),
        "vpr_switched_share_of_echo_steps": round(
            float(np.nanmean(ds["vpr_switched_fraction"].values[valid])), 3
        ),
        "range_profile_km": centres.tolist(),
        "range_profile_mm": {
            v: [None if not np.isfinite(x) else round(float(x), 3) for x in prof[v]]
            for v in variants
        },
        "gauges": len(rows),
        "gauges_ge_1mm": sum(r["gauge_mm"] >= GAUGE_MIN_MM for r in rows),
        "gauge_phase_counts": {
            p: sum(r["phase"] == p for r in rows if r["gauge_mm"] >= GAUGE_MIN_MM)
            for p in ("snow", "mixed", "rain", "unknown")
        },
        "gauge_bias_db": bias,
    }
    good = [r for r in rows if r["gauge_mm"] >= GAUGE_MIN_MM]
    if good:
        g = np.array([r["gauge_mm"] for r in good])
        stats["gauge_overall"] = {}
        for v in variants:
            rv = np.array([r[v] for r in good])
            logs = np.log10(np.maximum(rv, 0.05) / g) * 10
            stats["gauge_overall"][v] = {
                "bias_db": round(10 * math.log10(rv.sum() / g.sum()), 2),
                "median_db": round(float(np.median(logs)), 2),
                "spread_db": round(float(np.std(logs)), 2),
            }
        # Does the applied correction explain the uncorrected radar/gauge
        # ratios? A correct correction gives a slope of -1 (the ratio falls
        # by as much as the correction adds); 0 means it adds only scatter.
        uncorr = np.array([max(r["interp_uncorr"], 0.05) for r in good])
        base = 10 * np.log10(uncorr / g)
        for v in variants:
            if v == "interp_uncorr" or not v.startswith("interp"):
                continue
            applied = 10 * np.log10(np.array([max(r[v], 0.05) for r in good]) / uncorr)
            if len(good) >= 5 and np.std(applied) > 0:
                slope = float(np.polyfit(applied, base, 1)[0])
                stats["gauge_overall"][v]["slope_vs_correction"] = round(slope, 2)
                stats["gauge_overall"][v]["r_vs_correction"] = round(
                    float(np.corrcoef(applied, base)[0, 1]), 2
                )
        with (event_dir / "gauge_points.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(good[0]))
            writer.writeheader()
            writer.writerows(good)
    (event_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    coast = coastlines()
    title = f"{name}: {start:%Y-%m-%d %H} - {end:%Y-%m-%d %H} UTC"
    plot_maps(ds, rows, xy, valid, coast, title, event_dir / "maps.png")
    plot_ranges(centres, prof, bias, interp_snap, title, event_dir / "ranges.png")
    plot_radars(ds, dist, near, valid, radars, title, event_dir / "radars.png")
    logger.info("Wrote %s", event_dir)


if __name__ == "__main__":
    main()
