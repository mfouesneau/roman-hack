"""Curve of growth of prism spectra: box sums of bright isolated stars for box half-widths 1 to 10 pixels.

Inputs: the program 1042 prism ``_cal`` files (all 18 detectors of ``r0104201001001001001`` and detector 1
of every exposure), the EDF-N catalogue, the corrected trace model and the per-exposure trace offsets
(``scripts/build_prism_repeats.py:exposure_offsets``).

For each isolated star brighter than ``M146_MAX`` the spectrum is extracted with
:func:`roman_hack.prism.extract_spectrum` for every half-width in ``WIDTHS``, always with the same
background bands (``BACKGROUND`` pixels from the trace, beyond the widest box), so the box sums differ only
by the light the box encloses. The ratio of a box sum to the widest one is the enclosed fraction of the
cross-dispersion profile at each wavelength; the default extraction uses a half-width of 3 pixels.

Writes ``products/roman_disperser/prism_aperture_1042.parquet``: one row per star and file, with ``exposure``,
``sca``, ``id``, ``m146`` (AB), direct position ``x``, ``y`` (pixels), ``wavelength`` (µm, per detector row)
and ``counts_w<w>`` (background-subtracted box sums, e⁻ s⁻¹ per row) for each half-width ``w``.
Deterministic for fixed inputs. Run with ``uv run python scripts/build_prism_aperture.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import roman_datamodels as rdm

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_repeats as bpr  # noqa: E402
import build_prism_spectra as bps  # noqa: E402

from roman_hack import flux_to_abmag, load_catalogue, prism  # noqa: E402

OUT = bps.OUT / "prism_aperture_1042.parquet"
WIDTHS = (1, 2, 3, 4, 5, 6, 8, 10)  # box half-widths, pixels
BACKGROUND = (12, 18)  # pixels from the trace, beyond the widest box
M146_MAX = 19.5  # AB; brighter stars only, so the wings are measured above the noise


def measure_file(path: Path, catalogue, offsets: tuple[float, float]) -> list[dict]:
    """Curve of growth of the bright isolated stars of one prism file.

    Parameters
    ----------
    path : pathlib.Path
        Prism ``_cal`` ASDF file.
    catalogue : polars.LazyFrame
        EDF-N catalogue with ``build_prism_spectra.COLUMNS``.
    offsets : tuple of float
        Across- and along-dispersion trace offsets of the exposure (pixels).

    Returns
    -------
    list of dict
        One row per star with box sums for every half-width.

    """
    exposure, sca = path.name[:20], int(path.name.split("_wfi")[1][:2])
    model = rdm.open(str(path))
    gain = float(np.nanmedian(prism.load_gain(model.meta.ref_file.gain)))
    image, _ = prism.prepare_image(model.data, model.dq)
    image = image * gain
    error = np.asarray(model.err, dtype=float) * gain
    sources = prism.project_catalogue(catalogue, model.meta.wcs).with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")), mtot=flux_to_abmag(pl.col("flux_tot_F146"))
    )
    stars = prism.isolated_stars(sources).filter(pl.col("m146") < M146_MAX)
    trace = prism.PrismTrace.from_model(sca=sca, model_file=bps.MODEL).with_offsets(
        (offsets[0], 0.0, 0.0), (offsets[1], 0.0, 0.0)
    )
    rows = []
    for star in stars.iter_rows(named=True):
        spectra = {
            w: prism.extract_spectrum(
                image, error, trace, star["x"], star["y"], sca, half_width=w, background=BACKGROUND
            )
            for w in WIDTHS
        }
        wave = spectra[WIDTHS[0]].wavelength
        if wave.size < 80:
            continue
        row = {
            "exposure": exposure,
            "sca": sca,
            "id": star["id"],
            "m146": star["m146"],
            "x": star["x"],
            "y": star["y"],
        }
        row["wavelength"] = wave.tolist()
        for w, sp in spectra.items():
            row[f"counts_w{w}"] = sp.counts.tolist()
        rows.append(row)
    return rows


def main() -> None:
    """Measure the reference exposure (18 detectors) and detector 1 of every exposure."""
    offsets = {
        r["exposure"]: (r["dx_offset"], r["dy_offset"]) for r in bpr.exposure_offsets().iter_rows(named=True)
    }
    ref = sorted(bps.L2.glob(f"{bps.EXPOSURE}_0001_wfi*_prism_cal.asdf"))
    sca1 = sorted(p for p in bps.L2.glob("r01042*_0001_wfi01_prism_cal.asdf") if p.name[:20] in offsets)
    files = sorted(set(ref) | set(sca1))
    catalogue = load_catalogue("edfn", columns=bps.COLUMNS, lazy=True)
    rows = []
    for k, path in enumerate(files, 1):
        new = measure_file(path, catalogue, offsets.get(path.name[:20], (0.0, 0.0)))
        print(f"  [{k}/{len(files)}] {path.name[:26]}: {len(new)} stars")
        rows.extend(new)
    table = pl.DataFrame(rows).sort("exposure", "sca", "id")
    table.write_parquet(OUT)
    print(f"wrote {OUT.name}: {table.height} stars from {len(files)} files")


if __name__ == "__main__":
    main()
