"""Extract the isolated EDF-N stars in every program 1042 prism exposure on disk (repeat spectra).

Inputs: the prism ``_cal`` files of program 1042 on disk (``scripts/fetch_mast_1042.py``: detector 1 of all
90 exposures, and detectors 7, 9, 16 and 18 of 17 exposures with ``--set wcs-test``), their CRDS gain
reference files, the EDF-N catalogue (roman-comm-cat v0.1), the corrected trace model
(``scripts/build_prism_correction_fpa.py``), the per-exposure trace offsets measured by
``scripts/prism_stability_1042.py`` and the IRTF stellar library.

The trace position changes from exposure to exposure along the dispersion (the whole focal plane moves
together; see ``docs/analysis/prism_stability_1042.py``). For each exposure we take one offset per axis:
the median residual of its isolated stars against the corrected model, averaged over the detectors measured
for that exposure (detector 1 alone for most). The offset (observed minus model, pixels) is added to the
trace model before extraction. Detector-1 files are also extracted without the offset, to show what it
changes.

Extraction, gain and flux calibration are those of ``scripts/build_prism_spectra.py``
(:func:`roman_hack.prism.extract_spectrum`); each spectrum is fitted with the IRTF library only, which gives a
synthetic F146 magnitude per spectrum.

With ``--other-detectors``, extracts the 13 other detectors instead (``--set all-scas`` files) into
``prism_repeats_others_1042.parquet``, leaving the calibration inputs unchanged.

Writes ``products/roman_disperser/prism_repeats_1042.parquet``: one row per star, exposure, detector and
offset setting (``offset`` true or false), with the applied offsets ``dx_offset`` and ``dy_offset`` (pixels),
the direct position ``x``, ``y`` (0-based pixels), the spectrum (``wavelength`` µm, ``flux`` and ``error``
erg s⁻¹ cm⁻² Å⁻¹), the IRTF fit (``irtf_template``, ``irtf_flux``, ``irtf_chi2nu``, ``irtf_syn_F146``) and
the catalogue magnitude ``cat_F146`` (AB). Deterministic for fixed inputs. Run with
``uv run python scripts/build_prism_repeats.py [--limit N]``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import roman_datamodels as rdm

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_spectra as bps  # noqa: E402

from roman_hack import flux_to_abmag, load_catalogue, prism, synphot  # noqa: E402

OUT = bps.OUT / "prism_repeats_1042.parquet"
# the other 13 detectors (fetch_mast_1042.py --set all-scas), kept apart so that the calibration and the
# ripple fits, which read OUT, are unchanged and these detectors stay an independent test
OUT_OTHERS = bps.OUT / "prism_repeats_others_1042.parquet"
REPEAT_SCAS = (1, 7, 9, 16, 18)
STABILITY = (bps.OUT / "prism_stability_1042.parquet", bps.OUT / "prism_stability_1042_sca7-9-16-18.parquet")


def exposure_offsets() -> pl.DataFrame:
    """Per-exposure trace offsets (pixels) from the stability products.

    Returns
    -------
    polars.DataFrame
        Columns ``exposure``, ``dx_offset`` (across) and ``dy_offset`` (along): the mean over the detectors
        measured for the exposure of the per-detector median residual against the corrected model.

    """
    t = pl.concat([pl.read_parquet(p).select("exposure", "sca", "res_dx", "res_red") for p in STABILITY])
    # Sorted, order-preserving groups: a float mean depends on summation order, and polars does not keep
    # row order in group_by by default, so the offsets (and the output file) would differ in the last bit.
    per_sca = (
        t.sort("exposure", "sca")
        .group_by("exposure", "sca", maintain_order=True)
        .agg(pl.col("res_dx").median(), pl.col("res_red").median())
    )
    return per_sca.group_by("exposure", maintain_order=True).agg(
        pl.col("res_dx").mean().alias("dx_offset"), pl.col("res_red").mean().alias("dy_offset")
    )


def measure_file(
    path: Path, catalogue, irtf: bps.Library, offsets: dict, settings: tuple[bool, ...]
) -> list[dict]:
    """Extract and fit the isolated stars of one prism file.

    Parameters
    ----------
    path : pathlib.Path
        Prism ``_cal`` ASDF file.
    catalogue : polars.LazyFrame
        EDF-N catalogue with ``build_prism_spectra.COLUMNS``.
    irtf : build_prism_spectra.Library
        IRTF templates.
    offsets : dict
        ``(dx_offset, dy_offset)`` in pixels for this exposure.
    settings : tuple of bool
        Offset settings to extract (``True``: offsets applied).

    Returns
    -------
    list of dict
        One row per star and setting with at least 80 usable rows in the fit range.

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
    stars = prism.isolated_stars(sources)
    base = prism.PrismTrace.from_model(sca=sca, model_file=bps.MODEL)
    f146 = synphot.roman_bandpass("F146", sca=sca)
    rows = []
    for applied in settings:
        dx, dy = offsets if applied else (0.0, 0.0)
        trace = base.with_offsets((dx, 0.0, 0.0), (dy, 0.0, 0.0))
        for star in stars.iter_rows(named=True):
            sp = prism.extract_spectrum(image, error, trace, star["x"], star["y"], sca)
            keep = np.isfinite(sp.flux) & np.isfinite(sp.error)
            keep &= (sp.wavelength > bps.FIT_RANGE[0]) & (sp.wavelength < bps.FIT_RANGE[1])
            if keep.sum() < 80:
                continue
            w, f, e = sp.wavelength[keep], sp.flux[keep], sp.error[keep]
            best, scale, chi2nu = bps.fit_library(w, f, e, irtf)
            fit = np.full(sp.wavelength.size, np.nan)
            fit[keep] = (
                scale * synphot.pixel_matrix_from_cumulative(irtf.cumulative[best : best + 1], bps.GRID, w)[0]
            )
            c = star["flux_tot_F146"]
            rows.append(
                {
                    "exposure": exposure,
                    "sca": sca,
                    "offset": applied,
                    "dx_offset": dx,
                    "dy_offset": dy,
                    "gain": gain,
                    "id": star["id"],
                    "x": star["x"],
                    "y": star["y"],
                    "m146": star["m146"],
                    "wavelength": sp.wavelength.tolist(),
                    "flux": sp.flux.tolist(),
                    "error": sp.error.tolist(),
                    "snr": float(np.nanmedian(f / e)),
                    "irtf_template": irtf.templates[best].name,
                    "irtf_flux": fit.tolist(),
                    "irtf_chi2nu": chi2nu,
                    "irtf_syn_F146": bps.synthetic_mag(irtf.templates[best], scale / irtf.norm[best], f146),
                    "cat_F146": float(flux_to_abmag(c)) if c is not None and c > 0 else float("nan"),
                }
            )
    return rows


def main() -> None:
    """Extract every file on disk and write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None, help="process only the first N files (testing)")
    ap.add_argument(
        "--other-detectors",
        action="store_true",
        help=f"extract the detectors other than {REPEAT_SCAS} instead, into {OUT_OTHERS.name}",
    )
    args = ap.parse_args()
    limit = args.limit
    offsets = {
        r["exposure"]: (r["dx_offset"], r["dy_offset"]) for r in exposure_offsets().iter_rows(named=True)
    }
    files = sorted(p for p in bps.L2.glob("r01042*_0001_wfi*_prism_cal.asdf") if p.name[:20] in offsets)
    files = [p for p in files if (int(p.name.split("_wfi")[1][:2]) in REPEAT_SCAS) != args.other_detectors]
    files = files[:limit]
    catalogue = load_catalogue("edfn", columns=bps.COLUMNS, lazy=True)
    irtf = bps.Library.build("irtf", synphot.irtf_library())
    rows = []
    for k, path in enumerate(files, 1):
        settings = (True, False) if "_wfi01_" in path.name else (True,)
        new = measure_file(path, catalogue, irtf, offsets[path.name[:20]], settings)
        print(f"  [{k}/{len(files)}] {path.name[:26]}: {sum(r['offset'] for r in new)} stars")
        rows.extend(new)
    table = pl.DataFrame(rows).sort("exposure", "sca", "offset", "id")
    out = OUT_OTHERS if args.other_detectors else OUT
    table.write_parquet(out)
    print(f"wrote {out.name}: {table.height} spectra from {len(files)} files")


if __name__ == "__main__":
    main()
