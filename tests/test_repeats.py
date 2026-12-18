"""Tests of roman_hack.repeats."""

import numpy as np
import polars as pl

from roman_hack import repeats


def test_flux_terms_recovers_injected_terms():
    rng = np.random.default_rng(42)
    stars, exposures = 40, 12
    a = rng.normal(0, 1, stars)
    b = rng.normal(0, 0.02, exposures)
    b -= np.median(b)
    rows = []
    for s in range(stars):
        for e in range(exposures):
            if rng.random() < 0.6:
                lnf = a[s] + b[e] + rng.normal(0, 0.003)
                rows.append(
                    {
                        "id": s,
                        "exposure": f"e{e:02d}",
                        "sca": 1,
                        "wavelength": [1.2, 1.3],
                        "flux": [np.exp(lnf)] * 2,
                    }
                )
    spectra, terms = repeats.flux_terms(pl.DataFrame(rows))
    got = terms.sort("exposure")["b"].to_numpy()
    assert np.allclose(got - np.median(got), b - np.median(b), atol=0.003)
    assert repeats.nmad(spectra["res"].to_numpy()) < 0.005


def test_shape_ratios_flags_a_shifted_spectrum():
    grid = np.linspace(0.9, 1.7, 81)
    w = np.linspace(0.8, 1.8, 200)
    base = 1 + 0.5 * (w - 1.3) ** 2
    rows = [
        {
            "id": 1,
            "sca": 1,
            "exposure": f"e{k}",
            "wavelength": w.tolist(),
            "flux": base.tolist(),
            "error": (0.01 * base).tolist(),
        }
        for k in range(5)
    ]
    rows[0]["flux"] = np.interp(w + 0.02, w, base).tolist()  # wavelength scale shifted by 0.02 um
    ratio, relerr, names = repeats.shape_ratios(pl.DataFrame(rows), grid)
    assert ratio.shape == (5, grid.size)
    assert np.nanmax(np.abs(ratio[1:] - 1)) < 1e-12
    assert np.nanmax(np.abs(ratio[0] - 1)) > 0.005
