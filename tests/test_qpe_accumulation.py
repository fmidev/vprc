"""Core calculations of the QPE accumulation harness (src/scripts)."""

import math
import runpy
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

SCRIPT = Path(__file__).parents[1] / "src" / "scripts" / "qpe_accumulation.py"


@pytest.fixture(scope="module")
def qpe():
    return runpy.run_path(str(SCRIPT))


def test_rates_match_dbz_to_accrate(qpe):
    """Z = 223 R^1.53 (1.43 from 10 log10 223 dBZ) and Z = 115 S^1.35."""
    dbz = np.array([10.0, 23.0, 30.0])
    rain = qpe["rain_rate"](dbz)
    assert rain[0] == pytest.approx((10.0 / 223.0) ** (1 / 1.53))
    assert rain[1] == pytest.approx((10**2.3 / 223.0) ** (1 / 1.53))
    assert rain[2] == pytest.approx((1000.0 / 223.0) ** (1 / 1.43))
    assert qpe["snow_rate"](np.array([20.0]))[0] == pytest.approx(
        (100 / 115) ** (1 / 1.35)
    )


def test_correction_factor_equals_converting_corrected_reflectivity(qpe):
    """Scaling an accumulation is exact for a step-constant correction."""
    dbz = np.linspace(-20, 10, 41)
    correction = np.linspace(-5, 13, 41)
    for snow in (np.ones(41, bool), np.zeros(41, bool)):
        direct = qpe["precip_rate"](dbz + correction, snow)
        scaled = qpe["precip_rate"](dbz, snow) * qpe["correction_factor"](
            correction, snow
        )
        # Rain stays below the convective relation (23.5 dBZ) here.
        np.testing.assert_allclose(scaled, direct, rtol=1e-12)


def test_recover_snow_mask(qpe):
    """Strong echo votes exactly; weak echo takes its block neighbours' phase."""
    rng = np.random.default_rng(1)
    ny, nx = 32, 48
    truth = np.zeros((ny, nx), bool)
    truth[:, :24] = True
    dbz = rng.uniform(5, 25, (ny, nx)).astype(np.float32)
    weak = rng.random((ny, nx)) < 0.3
    dbz[weak] = -3.0  # the two relations nearly coincide here
    dbz[:, 40:] = np.nan  # no echo
    rate = np.where(truth, qpe["snow_rate"](dbz), qpe["rain_rate"](dbz))
    rate = np.round(rate, 3)  # the product's 0.001 mm/h quantization

    mask = qpe["recover_snow_mask"](dbz, rate)

    echo = np.isfinite(dbz)
    np.testing.assert_array_equal(mask[echo], truth[echo])


def test_recover_snow_mask_without_votes(qpe):
    dbz = np.full((8, 8), -10.0, np.float32)
    assert qpe["recover_snow_mask"](dbz, qpe["rain_rate"](dbz)) is None


def test_event_grid_aligns_correction_cells(qpe):
    transform = from_origin(-208000.0, 7926000.0, 250.0, 250.0)
    grid = qpe["EventGrid"].covering(["KAN", "VIH"], transform, (6144, 5120))
    w = grid.window
    assert w.col_off % 4 == 0 and w.row_off % 4 == 0
    assert w.width % 4 == 0 and w.height % 4 == 0
    cgrid = grid.correction_grid()
    assert (len(cgrid.y), len(cgrid.x)) == grid.coarse_shape
    assert cgrid.x[0] == grid.left + 500.0
    assert cgrid.y[0] == grid.top - 500.0
    assert grid.left == -208000.0 + 250.0 * w.col_off
    field = np.arange(6, dtype=float).reshape(2, 3)
    np.testing.assert_array_equal(qpe["block_sum"](qpe["to_fine"](field)), 16 * field)


def _write(
    path: Path, data: np.ndarray, nodata: float, gain: str | None = None
) -> None:
    profile = {
        "driver": "GTiff",
        "width": data.shape[1],
        "height": data.shape[0],
        "count": 1,
        "dtype": data.dtype,
        "nodata": nodata,
        "crs": "EPSG:3067",
        "transform": from_origin(0.0, 8.0e6, 250.0, 250.0),
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(data, 1)
        if gain is not None:
            ds.update_tags(dataset1_data1_what_gain=gain)


def test_accumulate_chunk(qpe, tmp_path):
    """One snow step: every variant follows from the dBZ and the correction."""
    t = datetime(2026, 11, 21, 6, 5)
    shape = (8, 8)
    raw = np.full(shape, 104, np.uint8)  # 20 dBZ
    raw[0, :4] = 0  # undetect
    raw[-1, -4:] = 255  # nodata
    dbz = raw * 0.5 - 32.0
    rate = qpe["snow_rate"](dbz)
    acc5 = rate * 5 / 60
    stamp = "202611210605"
    _write(tmp_path / f"{stamp}_finland_cappi_600_dbzh_finrad_qc.tif", raw, 255)
    for q, values in (("rate", rate), ("acrr5min", acc5)):
        data = np.round(values / 0.001).astype(np.int32)
        data[raw == 0] = 0
        data[raw == 255] = -1
        _write(
            tmp_path / f"{stamp}_composite_cappi_600_{q}_finrad_qc.tif",
            data,
            -1,
            "0.001",
        )

    grid = qpe["EventGrid"](Window(0, 0, 8, 8), 0.0, 8.0e6)
    vvp_t = datetime(2026, 11, 21, 6, 0)
    inst = np.full((2, 2), 6.0, np.float32)
    avg = np.full((2, 2), 20.0, np.float32)
    ml = np.zeros((2, 2), bool)
    ml[1, 1] = True  # melting layer aloft: Z-R in the ML phase variant
    job = qpe["ChunkJob"](
        [t], grid, tmp_path, tmp_path, {vvp_t: (inst, avg)}, {vvp_t: ml}
    )

    res = qpe["accumulate_chunk"](job)

    assert res.missing == []
    cell = 16  # 250 m cells per 1 km block
    full = acc5[1, 1]  # a fully echoing block
    stored = np.round(full / 0.001) * 0.001  # the product's quantization
    snow_b = 1.35
    expect = {
        "interp_uncorr": stored,
        "interp_inst": stored * 10 ** (6 / (10 * snow_b)),
        "interp_avg": stored * 10 ** (20 / (10 * snow_b)),
        "interp_avg15": stored * 10 ** (15 / (10 * snow_b)),
        "snap_uncorr": full,
        "snap_avg15": full * 10 ** (15 / (10 * snow_b)),
        "snap_vpr_uncorr": full,
    }
    for v, value in expect.items():
        assert res.sums[v][1, 0] / cell == pytest.approx(value, rel=1e-3), v
    # The ML evidence switches block (1, 1) to Z-R, which gives less at 20 dBZ.
    rain = qpe["rain_rate"](np.array([20.0]))[0] * 5 / 60
    assert res.sums["snap_vpr_uncorr"][1, 1] / cell == pytest.approx(
        rain * 12 / 16, rel=1e-3
    )
    assert res.vpr_switched_steps[1, 1] == 12
    # Undetect adds nothing; nodata is not a valid step.
    assert res.sums["snap_uncorr"][0, 0] / cell == pytest.approx(
        full * 12 / 16, rel=1e-3
    )
    assert res.valid_steps[1, 1] == 12
    assert res.echo_steps[0, 0] == 12
    assert math.isclose(res.corr_db_sum[1, 0], 20.0 * 16)


def test_fallback_and_observed_corrections_average(qpe, tmp_path):
    """A missing file's climatology fallback averages with observed profiles."""
    from vprc import average_corrections

    observed_t = datetime(2023, 8, 28, 10, 0)
    missing_t = datetime(2023, 8, 28, 10, 15)
    src = Path(__file__).parent / "data" / "202308281000_KAN.VVP_40.txt"
    dest = tmp_path / "2023/08/28/VVP_40/KAN"
    dest.mkdir(parents=True)
    (dest / src.name).write_bytes(src.read_bytes())

    observed = qpe["process_radar"]((tmp_path, "", observed_t, "KAN", 3000.0, None))
    fallback = qpe["process_radar"]((tmp_path, "", missing_t, "KAN", 3000.0, None))

    assert observed.source == "observed"
    assert fallback.source == "clim_fallback"
    avg = average_corrections(
        [observed.correction, fallback.correction],
        timestamps=[observed_t, missing_t],
        weighting="legacy",
    )
    assert "elevation" not in avg.corrections.dims
    assert list(avg.corrections["cappi_height"].values) == [600]


@pytest.mark.parametrize(("radar", "elevation"), [("KAN", 0.3), ("LUO", 0.1)])
def test_fallback_uses_the_products_lowest_elevation(qpe, radar, elevation):
    """A climatology-only correction follows the pseudo-CAPPI's lowest scan."""
    result = qpe["climatology_only"](radar, 1500.0)
    assert result.corrections.attrs["min_elevation_deg"] == elevation
