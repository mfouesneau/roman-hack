"""Tests for roman_hack.prism (offline except the model-based test, which needs the cached YAML)."""

import numpy as np
import pytest

from roman_hack import prism


def test_fit_plane_recovers_coefficients_with_outliers():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 4087, (2, 300))
    z = -3 + 7 * (x - 2043.5) / 2044 - 36 * (y - 2043.5) / 2044 + rng.normal(0, 2, 300)
    z[:20] += rng.choice([-1, 1], 20) * 60
    c, s, keep = prism.fit_plane(x, y, z)
    np.testing.assert_allclose(c, [-3, 7, -36], atol=0.6)
    assert 1.5 < s < 2.5
    assert not keep[:20].any()


def test_red_edge_offset_finds_step_with_masked_rows():
    rows = np.arange(0.0, 300.0)
    prof = np.where(rows >= 140, 1.0 - (rows - 140) / 400, 0.0) + 0.01 * np.sin(rows)
    prof[150:153] = np.nan
    assert prism.red_edge_offset(rows, prof, y_model=120.0) == pytest.approx(19.5)


def test_sample_along_trace_handles_nan():
    img = np.ones((60, 30))
    img[20, 15] = np.nan
    rows, prof = prism.sample_along_trace(img, np.full(2, 15.0), np.array([10.0, 50.0]), half_width=2, pad=0)
    assert np.allclose(prof, 5.0)  # the NaN is filled from the rows above and below
    assert np.isfinite(prof).all()


def test_sensitivity_edges_synthetic():
    wl = np.linspace(0.6, 2.0, 2801)
    s = np.clip((wl - 0.76) * 50, 0, 1) * np.clip((1.82 - wl) * 50, 0, 1)
    blue, red = prism.sensitivity_edges(wl, s)
    assert blue == pytest.approx(0.77, abs=0.02) and red == pytest.approx(1.81, abs=0.02)


@pytest.mark.skipif(not (prism.DATA_DIR / prism.PRISM_MODEL[1]).exists(), reason="prism model not cached")
def test_trace_offsets_and_pixel_convention():
    t0 = prism.PrismTrace.from_model(sca=1)
    wl = np.array([0.8, 1.2, 1.8])
    x0, y0 = map(np.asarray, t0(1000.0, 2000.0, wl))
    # blue end is at higher y, and the trace is nearly vertical
    assert y0[0] > y0[1] > y0[2]
    assert np.ptp(x0) < 3
    t1 = t0.with_offsets((-30.0, 0.0, 4.0), (5.0, 0.0, -36.0))
    x1, y1 = map(np.asarray, t1(1000.0, 2000.0, wl))
    np.testing.assert_allclose(x1 - x0, -30.0 + 4.0 * (2000 - 2043.5) / 2044, atol=1e-3)
    np.testing.assert_allclose(y1 - y0, 5.0 - 36.0 * (2000 - 2043.5) / 2044, atol=1e-3)


def test_sample_along_trace_fully_masked_column():
    img = np.ones((60, 30))
    img[:, 14] = np.nan
    rows, prof = prism.sample_along_trace(img, np.full(2, 15.0), np.array([10.0, 50.0]), half_width=2, pad=0)
    assert np.allclose(prof, 5.0)


def test_trace_ridge_finds_offset_of_synthetic_traces():
    """Vertical streaks 40 px right of each star, from 160 to 40 px below it, are found without a model.

    A uniform streak has no brightest point, so the ridge may peak anywhere along it.
    """
    rng = np.random.default_rng(11)
    image = rng.normal(0, 1.0, (1024, 1024))
    x, y = rng.uniform(100, 900, (2, 60))
    for xs, ys in zip(x, y, strict=True):
        xc, yc = int(round(xs + 40)), int(round(ys - 100))
        image[max(yc - 60, 0) : yc + 60, xc - 1 : xc + 2] += 20.0
    dx, dy, z = prism.trace_ridge(image, x, y, max_lag=300.0, binning=2)
    assert abs(dx - 40) <= 2 and -165 <= dy <= -35 and z > 10


def test_fit_plane_ransac_ignores_majority_outliers():
    rng = np.random.default_rng(12)
    x, y = rng.uniform(0, 4087, (2, 50))
    z = prism.plane((20.0, -50.0, 120.0), x, y) + rng.normal(0, 0.5, 50)
    z[:30] = rng.uniform(-300, 300, 30)
    c, n = prism.fit_plane_ransac(x, y, z, tol=3.0)
    np.testing.assert_allclose(c, (20.0, -50.0, 120.0), atol=1.0)
    assert n >= 20


def test_cross_dispersion_centre_no_pixel_locking_and_masked():
    """A vertical trace (one sub-pixel phase) gives its true sub-pixel offset; a masked one gives NaN."""
    yy, xx = np.mgrid[0:300, 0:200]
    for true in (0.0, 0.25, 0.5, -0.3):
        img = 40 * np.exp(-0.5 * ((xx - 100.0 - true) / 1.2) ** 2) * ((yy > 50) & (yy < 250))
        img = img + np.random.default_rng(1).normal(0, 0.5, img.shape)
        off, err, width = prism.cross_dispersion_centre(img, np.full(40, 100.0), np.linspace(60, 240, 40))
        assert abs(off - true) < 0.03 and err < 0.03 and abs(width - 1.2) < 0.05
    img[:, 95:106] = np.nan
    assert np.isnan(prism.cross_dispersion_centre(img, np.full(40, 100.0), np.linspace(60, 240, 40))[0])


def test_edge_offset_subpixel():
    rows = np.arange(0.0, 200.0)
    prof = np.clip(rows - 111.8, 0, 1)  # a one-row ramp centred on 112.3
    assert edge_offset_round(rows, prof) == pytest.approx(12.5)
    assert prism.edge_offset(rows, prof, 100.0, subpixel=True) == pytest.approx(12.3, abs=0.01)


def edge_offset_round(rows, prof):
    return prism.edge_offset(rows, prof, 100.0)


def test_trace_tilt_recovers_linear_lean():
    class Vertical:
        """Minimal trace stand-in: x constant, y = y0 + 100 * (wavelength - 1.2)."""

        def __call__(self, x, y, wl):
            return x + 0 * wl, y + 100.0 * (wl - 1.2)

    edges = np.array([0.8, 1.0, 1.2, 1.4, 1.6])
    x, y = np.array([500.0, 900.0]), np.array([1000.0, 1500.0])
    centres = 0.5 * (edges[1:] + edges[:-1])
    offsets = 0.004 * (100.0 * (centres - 1.2))[None, :].repeat(2, axis=0) + 0.3
    np.testing.assert_allclose(
        prism.trace_tilt(Vertical(), x, y, edges, offsets), np.degrees(np.arctan(0.004))
    )
    offsets[1, :2] = np.nan
    assert np.isnan(prism.trace_tilt(Vertical(), x, y, edges, offsets)[1])


@pytest.mark.skipif(
    not (prism.DATA_DIR / prism.PRISM_SENSITIVITY[1]).exists(), reason="sensitivity curves not cached"
)
def test_extract_spectrum_recovers_counts_and_calibration():
    class Vertical:
        """Trace stand-in: x constant, 400 rows per µm (25 Å per row)."""

        def __call__(self, x, y, wl):
            return x + 0 * wl, y + 400.0 * (wl - 1.2)

    rows, cols = np.mgrid[0:800, 0:64]
    per_row = 10.0  # counts per row in the trace
    image = per_row * np.exp(-0.5 * (cols - 32.0) ** 2) / np.sqrt(2 * np.pi) + 2.0  # plus a flat sky
    sp = prism.extract_spectrum(image, np.ones_like(image), Vertical(), 32.0, 400.0, sca=1, gain=1.8)
    ok = np.isfinite(sp.flux)
    assert ok.sum() > 300
    np.testing.assert_allclose(sp.counts[ok], per_row, rtol=0.01)
    np.testing.assert_allclose(sp.dispersion[ok], 25.0, rtol=1e-4)  # float32 trace sampling
    wl, sens = prism.load_sensitivity(1, normalise=False)
    expected = 1.8 * per_row / (np.interp(sp.wavelength[ok], wl, sens) * 25.0)
    np.testing.assert_allclose(sp.flux[ok], expected, rtol=0.011)
