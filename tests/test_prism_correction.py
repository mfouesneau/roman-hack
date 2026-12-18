"""Tests for roman_hack.prism_correction."""

import numpy as np
import pytest

from roman_hack import prism
from roman_hack import prism_correction as pc

GEOM = pc.DetectorGeometry(2044.5, 2044.5, 100.0, 0.11, 4088, (-22.14, 12.15))
MODEL = prism.DATA_DIR / prism.PRISM_MODEL[1]
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="prism model not cached")


def _fpa(x0, y0, g=GEOM):
    """0-based SCA pixel -> FPA degrees, as roman_disperser does (1-based inside)."""
    xs, ys = x0 + 1.0, y0 + 1.0
    k = g.px_per_deg
    return (g.plate_scale * g.xy_center[0] + g.crpix1 - xs) / k, (
        g.plate_scale * g.xy_center[1] + ys - g.crpix2
    ) / k


def test_plane_in_fpa_matches_pixel_plane():
    rng = np.random.default_rng(3)
    coeffs = (-28.9, 3.0, 5.2)
    x, y = rng.uniform(0, 4087, (2, 50))
    xi, eta = _fpa(x, y)
    a, b, c = pc.plane_in_fpa(coeffs, GEOM)
    np.testing.assert_allclose(a + b * xi + c * eta, prism.plane(coeffs, x, y), atol=1e-9)


def test_map_deltas_signs_and_sparsity():
    dX, dY = pc.map_deltas((10.0, 0, 0), (0, 0, 0), GEOM)
    assert dX[0, 0] == pytest.approx(-0.1)  # +10 px in detector x is -0.1 mm in focal-plane X
    assert np.count_nonzero(dX) == 1 and not dY.any()
    dX, dY = pc.map_deltas((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), GEOM)
    assert set(zip(*np.nonzero(dY), strict=True)) <= {(0, 0), (1, 0), (0, 1)}


@needs_model
def test_correction_roundtrip_and_model(tmp_path):
    dxp, dyp = (-28.9, 2.96, 5.23), (4.14, 5.77, -35.91)
    corr = pc.TraceCorrection.from_planes(MODEL, 1, dxp, dyp, {"exposure": "test"})
    back = pc.TraceCorrection.read(corr.write(tmp_path / "c.yaml"))
    np.testing.assert_allclose(back.dX, corr.dX)
    np.testing.assert_allclose(back.dY, corr.dY)
    assert back.dx_plane == pytest.approx(dxp)

    out = corr.write_model(MODEL, tmp_path / pc.corrected_name(MODEL.name, 1))
    fixed = prism.PrismTrace.from_model(sca=1, model_file=out)
    ref = prism.PrismTrace.from_model(sca=1).with_offsets(dxp, dyp)
    x = np.array([100.0, 2000.0, 3900.0])[:, None]
    y = np.array([300.0, 2100.0, 3800.0])[:, None]
    wl = np.linspace(0.76, 1.84, 7)[None, :]
    for a, b in zip(fixed(x, y, wl), ref(x, y, wl), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=5e-3)


@needs_model
def test_apply_refuses_other_model(tmp_path):
    corr = pc.TraceCorrection.from_planes(MODEL, 1, (0, 0, 0), (1, 0, 0), {})
    other = tmp_path / "other.yaml"
    other.write_text(MODEL.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="not the model"):
        corr.apply(other)


def test_pixel_to_fpa_matches_roman_disperser_convention():
    rng = np.random.default_rng(5)
    x, y = rng.uniform(0, 4087, (2, 20))
    np.testing.assert_allclose(pc.pixel_to_fpa(x, y, GEOM), _fpa(x, y), atol=1e-12)


def test_fit_focal_plane_recovers_planes_as_map_deltas():
    """A pixel plane on one detector, fitted at order 1, gives the same map change as map_deltas."""
    rng = np.random.default_rng(6)
    x, y = rng.uniform(0, 4087, (2, 80))
    xi, eta = pc.pixel_to_fpa(x, y, GEOM)
    dx_plane, dy_plane = (-28.0, 4.7, 7.6), (4.4, 6.6, -34.9)
    dX, _, sx, _ = pc.fit_focal_plane(xi, eta, prism.plane(dx_plane, x, y), -1.0, 100.0, order=1)
    dY, _, sy, _ = pc.fit_focal_plane(xi, eta, prism.plane(dy_plane, x, y), +1.0, 100.0, order=1)
    eX, eY = pc.map_deltas(dx_plane, dy_plane, GEOM)
    np.testing.assert_allclose(dX, eX, atol=1e-9)
    np.testing.assert_allclose(dY, eY, atol=1e-9)
    assert sx < 1e-6 and sy < 1e-6


def test_fit_focal_plane_cubic_and_order_check():
    rng = np.random.default_rng(7)
    xi, eta = rng.uniform(-0.4, 0.4, (2, 300))
    true = np.zeros((6, 6))
    true[0, 0], true[1, 0], true[0, 1], true[2, 1], true[0, 3] = 0.3, -0.1, 0.05, 0.4, -0.7
    shift = 100.0 * np.polynomial.polynomial.polyval2d(xi, eta, true) + rng.normal(0, 0.2, 300)
    d, res, scatter, keep = pc.fit_focal_plane(xi, eta, shift, +1.0, 100.0, order=3)
    pv = np.polynomial.polynomial.polyval2d
    np.testing.assert_allclose(100.0 * pv(xi, eta, d), 100.0 * pv(xi, eta, true), atol=0.1)
    assert scatter == pytest.approx(0.2, rel=0.3)
    with pytest.raises(ValueError):
        pc.fit_focal_plane(xi, eta, shift, +1.0, 100.0, order=6)


@needs_model
def test_focal_plane_correction_round_trip(tmp_path):
    import hashlib

    dX, dY = np.zeros((6, 6)), np.zeros((6, 6))
    dX[0, 0], dY[1, 2] = 0.25, -1.5
    corr = pc.FocalPlaneCorrection(
        MODEL.name,
        hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "1",
        (1, 2, 3),
        3,
        dX,
        dY,
        {1: {"n_stars": 10}},
        {"exposure": "test"},
    )
    back = pc.FocalPlaneCorrection.read(corr.write(tmp_path / "c.yaml"))
    assert back.valid_sca == (1, 2, 3) and back.poly_order == 3
    np.testing.assert_array_equal(back.dX, dX)
    np.testing.assert_array_equal(back.dY, dY)
    config = back.apply(MODEL, "x.yaml")
    base = pc.load_config(MODEL)["roman"]["optical_model"]["orders"]["1"]
    new = config["roman"]["optical_model"]["orders"]["1"]
    assert new["xmap_ij_coeff"][0][0] == pytest.approx(base["xmap_ij_coeff"][0][0] + 0.25)
    assert new["ymap_ij_coeff"][1][2] == pytest.approx(base["ymap_ij_coeff"][1][2] - 1.5)
    other = tmp_path / "other.yaml"
    other.write_text(MODEL.read_text() + "\n# changed\n")
    with pytest.raises(ValueError):
        back.apply(other, "x.yaml")


def test_fit_focal_plane_exact_fit_keeps_all_stars():
    # noise-free shifts that the fit reproduces exactly (zero residuals, whatever the BLAS): the robust
    # scatter is 0, and clipping against a zero threshold used to drop every star and return zero coefficients
    rng = np.random.default_rng(0)
    xi, eta = rng.uniform(-0.3, 0.3, (2, 50))
    d, res, scatter, keep = pc.fit_focal_plane(xi, eta, np.full(50, 16.0), +1, 64.0, order=0)
    assert d[0, 0] == 0.25
    assert keep.all()
    assert scatter == 0.0


def test_fit_focal_plane_still_clips_outliers():
    rng = np.random.default_rng(1)
    xi, eta = rng.uniform(-0.3, 0.3, (2, 200))
    shift = 10.0 + rng.normal(0.0, 0.1, 200)
    shift[:5] += 50.0  # five stars with a wrong measurement
    d, res, scatter, keep = pc.fit_focal_plane(xi, eta, shift, +1, 100.0, order=1)
    assert not keep[:5].any()
    assert keep[5:].mean() > 0.95
    assert abs(d[0, 0] - 0.1) < 1e-3
