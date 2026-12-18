"""Tests of roman_hack.sensitivity (version 2 prism sensitivity model)."""

import numpy as np
import pytest

from roman_hack.calibration import RippleModel
from roman_hack.sensitivity import SENSITIVITY_MAP, PrismSensitivity


def _model() -> PrismSensitivity:
    grid = np.round(np.arange(0.82, 1.7501, 0.01), 4)
    ripple = RippleModel(
        path=2.35,
        removals=np.array([100.0]),
        mjd=np.array([0.0, 10.0, 20.0, 110.0]),
        amplitude=np.array([0.01, 0.015, 0.02, 0.01]),
        phase=np.array([0.0, 1.0, 2.0, -1.0]),
        detectors={3: (1.2, 0.3, 0.01)},
        reference_mjd=0.0,
    )
    return PrismSensitivity(
        wavelength=grid,
        shape=1 + 0.05 * (grid - 1.3),
        shape_sigma=np.full(grid.size, 0.002),
        aperture={3: np.full(grid.size, 0.9), 4: np.full(grid.size, 0.95)},
        grey=1.15,
        ripple=ripple,
        epochs=np.array([0.0, 5.0, 10.0, 20.0, 110.0]),
        residual={3: (0.005, 0.008)},
    )


def _preflight(sca):
    w = np.linspace(0.70, 1.95, 300)
    return w, np.where((w > 0.75) & (w < 1.85), 1e17, 0.0)


def test_time_average_is_the_mean_of_dated_factors():
    m = _model()
    w = np.linspace(0.9, 1.6, 50)
    dated = np.mean([m.factor(w, 3, t) for t in m.epochs], axis=0)
    np.testing.assert_allclose(m.factor(w, 3), dated, rtol=1e-12)


def test_factor_terms_and_apply():
    m = _model()
    w = np.array([1.0, 1.3])
    full = m.factor(w, 4, 10.0)
    bare = m.factor(w, 4, 10.0, aperture=False, grey=False)
    np.testing.assert_allclose(full, bare * 0.95 * 1.15)
    np.testing.assert_allclose(m.apply(w, full, 4, 10.0), 1.0)
    assert np.isnan(m.factor([0.5], 4, 10.0)).all()


def test_curve_extends_outside_the_measured_range_with_larger_errors():
    m = _model()
    w, s, e = m.curve(3, 10.0, _preflight(3))
    inside = (w > 0.9) & (w < 1.7)
    edge = (w > 0.76) & (w < 0.8)
    assert np.isfinite(s).all() and np.isfinite(e).all()
    assert (e[edge] / s[edge]).min() > (e[inside] / s[inside]).max()


def test_write_read_round_trip(tmp_path):
    m = _model()
    m.write(tmp_path / "model.yaml", blocks=["a", "b", "c", "d"])
    r = PrismSensitivity.read(tmp_path / "model.yaml")
    w = np.linspace(0.85, 1.7, 30)
    for t in (None, 3.0, 15.0, 120.0):
        np.testing.assert_allclose(r.factor(w, 3, t), m.factor(w, 3, t), rtol=1e-5)
    assert r.residual == m.residual


def test_disperser_folder_loads_in_roman_disperser(tmp_path):
    pipeline = pytest.importorskip("roman_disperser.pipeline")
    m = _model()
    folder = m.write_disperser_dir(tmp_path / "sens", mjd=10.0, scas=(3, 4), preflight=_preflight)
    assert (folder / SENSITIVITY_MAP).exists()
    grid = np.linspace(0.75, 1.85, 120)
    loaded = pipeline.load_sensitivities(folder, 3, grid, ("1",))["1"]
    w, s, _ = m.curve(3, 10.0, _preflight(3))
    np.testing.assert_allclose(loaded, np.interp(grid, w, s), rtol=1e-4)  # float32 columns
