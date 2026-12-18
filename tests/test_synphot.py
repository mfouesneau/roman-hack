"""Tests for :mod:`roman_hack.synphot`."""

import numpy as np
import pytest

from roman_hack import synphot as sp


def _box(lo, hi, name="box"):
    wave = np.linspace(lo - 0.1, hi + 0.1, 2001)
    return sp.Bandpass(name, wave, ((wave > lo) & (wave < hi)).astype(float))


def test_flat_fnu_has_zero_colour():
    """A flat $f_\\nu$ spectrum has the same AB magnitude in every band, in either flux convention."""
    wave = np.linspace(0.3, 3.0, 5000)
    blue, red = _box(1.0, 1.3), _box(1.5, 1.8)
    fnu = np.ones_like(wave)
    assert sp.ab_mag(wave, fnu, blue, per="nu") - sp.ab_mag(wave, fnu, red, per="nu") == pytest.approx(
        0, abs=1e-6
    )
    flam = fnu / wave**2
    assert sp.ab_mag(wave, flam, blue) - sp.ab_mag(wave, flam, red) == pytest.approx(0, abs=1e-6)


def test_blue_spectrum_is_brighter_in_bluer_band():
    wave = np.linspace(0.3, 3.0, 5000)
    flam = wave**-4.0
    blue, red = _box(1.0, 1.3), _box(1.5, 1.8)
    assert sp.ab_mag(wave, flam, blue) < sp.ab_mag(wave, flam, red)


def test_spectrum_must_cover_band():
    wave = np.linspace(0.3, 1.2, 100)
    with pytest.raises(ValueError):
        sp.ab_mag(wave, np.ones_like(wave), _box(1.0, 1.3))


def test_pivot_of_narrow_box():
    assert _box(1.5, 1.51).pivot == pytest.approx(1.505, rel=1e-3)


def test_manifest_lists_reference_files():
    rows = sp._manifest()
    assert any(r.startswith("filters/roman_effarea_v8/") for r in rows)
    assert any(r.startswith("filters/vista/") for r in rows)
