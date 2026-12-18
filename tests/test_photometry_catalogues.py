"""Offline tests for roman_hack.photometry and roman_hack.catalogues."""

import hashlib

import numpy as np
import polars as pl
import pytest

from roman_hack import catalogues
from roman_hack.photometry import abmag_to_flux, flux_to_abmag


def test_ab_roundtrip():
    mags = np.array([18.0, 23.9, 27.5])
    np.testing.assert_allclose(flux_to_abmag(abmag_to_flux(mags)), mags)


def test_ab_reference_values():
    assert flux_to_abmag(1.0) == pytest.approx(31.4)
    assert abmag_to_flux(23.9) == pytest.approx(1000.0)  # 1 microJy


def test_nonpositive_flux_is_nan_or_null():
    out = flux_to_abmag(np.array([-1.0, 0.0, 10.0]))
    assert np.isnan(out[:2]).all() and np.isfinite(out[2])
    df = pl.DataFrame({"f": [-1.0, 100.0]}).select(m=flux_to_abmag(pl.col("f")))
    assert df["m"][0] is None and df["m"][1] == pytest.approx(26.4)


def test_fields_consistent():
    for name, f in catalogues.FIELDS.items():
        assert f.name == name
        assert set(f.depth_5sigma) == set(f.roman_bands)
        assert f.catalogue_path.startswith(f"{name}/")


def _write_release(root, rel, payload: bytes):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    (root / "MANIFEST.tsv").write_text(f"path\tsize_bytes\tsha256\n{rel}\t{len(payload)}\t{sha}\n")


def test_fetch_file_uses_verified_cache(tmp_path, monkeypatch):
    rel = "x/x_columns.csv"
    _write_release(tmp_path, rel, b"name,unit\nid,\n")
    monkeypatch.setattr(catalogues, "_download", lambda *a: pytest.fail("should not download"))
    assert catalogues.fetch_file(rel, tmp_path) == tmp_path / rel
    assert catalogues.read_manifest(tmp_path)[rel][0] == 14


def test_fetch_file_raises_on_persistent_mismatch(tmp_path, monkeypatch):
    rel = "x/data.bin"
    _write_release(tmp_path, rel, b"good")
    (tmp_path / rel).write_bytes(b"bad!")
    monkeypatch.setattr(catalogues, "_download", lambda url, dest: dest.write_bytes(b"bad!"))
    with pytest.raises(OSError, match="checksum"):
        catalogues.fetch_file(rel, tmp_path)


def test_load_catalogue_unknown_field():
    with pytest.raises(KeyError):
        catalogues.load_catalogue("nope")
