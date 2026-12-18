"""Tests for roman_hack.calibration."""

import numpy as np

from roman_hack.calibration import EmpiricalCalibration, normalise


def _cal() -> EmpiricalCalibration:
    w = np.linspace(0.8, 1.8, 11)
    return EmpiricalCalibration(
        w,
        1 + 0.05 * np.sin(5 * w),
        {1: np.full_like(w, 0.93), 7: np.full_like(w, 0.9)},
        1.15,
        {"note": "test"},
    )


def test_normalise_has_unit_mean_in_band():
    w = np.linspace(0.8, 1.8, 101)
    out = normalise(w, 3.0 + w)
    assert np.isclose(out[(w > 1.0) & (w < 1.6)].mean(), 1.0)


def test_apply_inverts_injected_terms():
    cal = _cal()
    w = np.array([0.9, 1.25, 1.7])
    truth = np.array([1.0, 2.0, 3.0])
    observed = truth * 0.9 * np.interp(w, cal.wavelength, cal.shape) * cal.grey
    assert np.allclose(cal.apply(w, observed, sca=7), truth)


def test_terms_can_be_switched_off():
    cal = _cal()
    w = np.array([1.2])
    assert np.allclose(cal.factor(w, 1, aperture=False, shape=False, grey=False), 1.0)
    assert np.allclose(cal.factor(w, 1, shape=False, grey=False), 0.93)
    assert np.isnan(cal.factor(np.array([2.5]), 1)).all()


def test_yaml_round_trip(tmp_path):
    cal = _cal()
    cal.write(tmp_path / "cal.yaml")
    back = EmpiricalCalibration.read(tmp_path / "cal.yaml")
    assert np.allclose(back.shape, cal.shape) and np.isclose(back.grey, cal.grey)
    assert sorted(back.aperture) == [1, 7] and back.provenance == {"note": "test"}


def test_finite_median_skips_empty_columns_without_warning():
    import warnings

    from roman_hack.calibration import finite_median

    a = np.array([[1.0, np.nan, 5.0], [3.0, np.nan, np.nan], [2.0, np.nan, 7.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = finite_median(a, axis=0)
        assert np.isnan(normalise(np.array([0.5, 0.6]), np.array([1.0, 2.0]))).all()
    assert out[0] == 2.0 and np.isnan(out[1]) and out[2] == 6.0
    assert np.isnan(finite_median(a, axis=0, min_count=3)[2])


def test_empirical_sensitivity_identity_and_extrapolation():
    from roman_hack.calibration import EmpiricalCalibration, empirical_sensitivity

    grid = np.linspace(1.0, 1.5, 6)
    flat = EmpiricalCalibration(grid, np.ones(6), {}, 1.0)
    w = np.linspace(0.8, 1.7, 10)
    s, e, ok = empirical_sensitivity(w, np.full(10, 3.0), flat)
    assert np.allclose(s, 3.0) and np.allclose(e, 0.0)
    assert ok.tolist() == [bool(1.0 <= x <= 1.5) for x in w]
    bent = EmpiricalCalibration(grid, np.linspace(0.95, 1.05, 6), {}, 1.2)
    s, e, ok = empirical_sensitivity(w, np.ones(10), bent, np.full(6, 0.01))
    assert np.isclose(s[0], 1.2 * 0.95) and np.isclose(e[0], 1.2 * np.hypot(0.01, 0.05))


def test_ripple_fit_recovers_amplitude_phase_and_path():
    from roman_hack.calibration import fit_ripple, fit_ripple_path, ripple

    lam = np.linspace(0.85, 1.72, 88)
    ratios = [2.0 * ripple(lam, 0.012 + 0.002 * k, -1.5 + 0.7 * k, 2.47) for k in range(5)]
    path = fit_ripple_path(lam, ratios, np.arange(1.5, 3.5, 0.01))
    assert abs(path - 2.47) < 0.011
    amp, phase, explained = fit_ripple(lam, ratios[2], 2.47)
    assert np.isclose(amp, 0.016, atol=1e-4) and np.isclose(phase, -0.1, atol=0.01)
    assert explained > 0.999


def test_fit_ripple_too_few_samples_is_nan():
    from roman_hack.calibration import fit_ripple

    lam = np.linspace(0.85, 1.72, 88)
    r = np.full(lam.shape, np.nan)
    r[:5] = 1.0
    assert all(np.isnan(fit_ripple(lam, r, 2.47)))


def test_interpolate_ripple_unwraps_and_extrapolates():
    from roman_hack.calibration import interpolate_ripple

    t, a, p = [0.0, 1.0, 2.0], [0.01, 0.02, 0.03], [3.0, -3.0, -2.5]
    amp, ph = interpolate_ripple(0.5, t, a, p)
    assert np.isclose(amp, 0.015) and np.isclose(ph, 3.0 + 0.5 * (2 * np.pi - 6.0))
    amp, ph = interpolate_ripple(3.0, t, a, p)  # extrapolated from the last two
    assert np.isclose(amp, 0.04) and np.isclose(ph, (2 * np.pi - 2.5) + 0.5)


def test_block_departures_recovers_injected_ripple():
    from roman_hack.calibration import block_departures, ripple

    lam = np.linspace(0.8, 1.8, 501)
    star = lam**-2.0
    rips = [ripple(lam, a, p, 2.35) for a, p in ((0.01, 0.0), (0.015, 1.0), (0.02, 2.0))]
    spectra = np.array([star * r for r in rips])
    edges = np.arange(0.85, 1.7201, 0.05)
    got = block_departures(lam, spectra, [True, True, True], edges)
    want = block_departures(lam, np.array(rips), [True, True, True], edges)
    np.testing.assert_allclose(got, want, atol=1e-12)  # the star divides out
    assert np.abs(got - 1).max() > 0.01
    # unchanged star: no departure
    flat = block_departures(lam, np.array([star, star]), [True, True], edges)
    np.testing.assert_allclose(flat, 1, atol=1e-12)


def test_ripple_model_segments_detectors_and_normalisation():
    from roman_hack.calibration import RippleModel, ripple

    m = RippleModel(
        path=2.35,
        removals=np.array([20.0]),
        mjd=np.array([0.0, 10.0, 30.0]),
        amplitude=np.array([0.01, 0.02, 0.05]),
        phase=np.array([0.0, 1.0, -1.0]),
        detectors={7: (1.5, 0.2, 0.01)},
        reference_mjd=0.0,
    )
    assert m.segment(5.0) == 0 and m.segment(20.0) == 1
    # segment 0: interpolated, never using the block after the removal
    a, p, kind = m.parameters(5.0)
    assert np.isclose(a, 0.015) and np.isclose(p, 0.5) and kind == "common"
    a, p, kind = m.parameters(5.0, sca=7)
    assert np.isclose(a, 1.5 * 0.015) and np.isclose(p, 0.5 + 0.2 + 0.05) and kind == "per-detector"
    # segment 1: the one block there, common for every detector
    assert m.parameters(25.0, sca=7) == (0.05, -1.0, "common")
    lam = np.linspace(0.7, 1.9, 1201)
    f = m.factor(lam, 5.0, sca=7)
    inner = (lam >= 1.0) & (lam <= 1.6)
    assert abs(f[inner].mean() - 1) < 2e-3
    assert np.all(f[lam < 0.85] == f[np.argmin(np.abs(lam - 0.85))])  # held at the band edge
    r = ripple(lam, 1.5 * 0.015, 0.75, 2.35)
    ok = (lam >= 0.85) & (lam <= 1.72)
    assert np.allclose(f[ok] / r[ok], (f[ok] / r[ok])[0])


def test_ripple_model_reads_product_yaml():
    from roman_hack.calibration import RippleModel
    from roman_hack.paths import PROJECT_ROOT

    path = PROJECT_ROOT / "products" / "roman_disperser" / "prism_ripple_1042.yaml"
    if not path.exists():
        import pytest

        pytest.skip("ripple product not built")
    m = RippleModel.read(path)
    assert len(m.detectors) == 18 and m.path > 0
    for t, a in zip(m.mjd, m.amplitude, strict=True):  # the common model returns each block's own values
        assert np.isclose(m.parameters(t)[0], a)
