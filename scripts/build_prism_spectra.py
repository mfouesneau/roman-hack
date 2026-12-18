"""Extract flux-calibrated prism spectra of isolated EDF-N stars and fit stellar templates.

Inputs: the 18 detectors of prism exposure ``r0104201001001001001`` (program 1042,
``scripts/fetch_mast_1042.py``), their CRDS gain reference files, the EDF-N catalogue (roman-comm-cat
v0.1), the corrected trace model ``products/roman_disperser/Roman_prism_OpticalModel_v0.8_fpacorr.yaml``
(``scripts/build_prism_correction_fpa.py``), the pre-flight prism sensitivity curves and the Pickles
stellar library (``roman_hack.synphot``).

For each isolated star (:func:`roman_hack.prism.isolated_stars`) the spectrum is box-extracted on the
corrected trace and flux-calibrated with the pre-flight sensitivity
(:func:`roman_hack.prism.extract_spectrum`), after converting the ``_cal`` image from DN/s to e⁻/s with the
median gain of the detector (:func:`roman_hack.prism.load_gain`; the ``_cal`` files are not
flux-calibrated). The per-pixel gain map is not used: it raises the template χ²ν from 1.61 to 1.93
without reducing the photometric scatter, so its pixel-scale structure acts as noise here (the flat field
was skipped). Every Pickles template is rebinned to the star's detector rows
(:func:`roman_hack.synphot.rebin_to_pixels`), scaled by least squares over 0.8-1.75 µm (errors with a 3 %
floor), and the template with the lowest χ² is kept. Synthetic AB magnitudes of the scaled template in F062,
F146 and F184 (the star's detector) are compared with the catalogue's total magnitudes: their difference
measures the absolute scale of the extraction (aperture losses, throughput).

Writes ``products/roman_disperser/prism_spectra_1042.parquet``: one row per star, with the spectrum
(``wavelength`` µm, ``flux`` and ``error`` erg s⁻¹ cm⁻² Å⁻¹), the detector's median gain, the best
template (``template``, ``template_flux`` on the same rows, ``chi2nu``), synthetic and catalogue
magnitudes. Deterministic for fixed inputs. Run with ``uv run python scripts/build_prism_spectra.py``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import polars as pl
import roman_datamodels as rdm

from roman_hack import flux_to_abmag, load_catalogue, prism, synphot
from roman_hack.paths import MAST_ROOT, PROJECT_ROOT

EXPOSURE = "r0104201001001001001"
L2 = MAST_ROOT / "1042" / "L2"
OUT = PROJECT_ROOT / "products" / "roman_disperser"
MODEL = OUT / "Roman_prism_OpticalModel_v0.8_fpacorr.yaml"
BANDS = ("F062", "F146", "F184")
FIT_RANGE = (0.82, 1.75)  # µm; IRTF spectra start at 0.802-0.815 µm
GRID = np.arange(0.8155, 1.8, 0.0005)  # µm, common integration grid of the templates (5 Å)
PER_PIXEL_GAIN = False  # True: CRDS per-pixel map (raises chi2nu 1.61 -> 1.93, same photometric scatter)
ERROR_FLOOR = 0.03  # fraction of the flux added in quadrature
COLUMNS = ["id", "ra", "dec", "is_star", "flag_saturated", "flux_nat_tot_0p5_F146"] + [
    f"flux_tot_{b}" for b in BANDS
]


@dataclass
class Library:
    r"""Templates of one stellar library, integrated once on the common grid.

    Attributes
    ----------
    name : str
        Short name, used as a column prefix (``pickles``, ``irtf``, ``btsettl``).
    templates : list of roman_hack.synphot.Template
        The templates.
    cumulative : numpy.ndarray
        :func:`roman_hack.synphot.cumulative_on_grid` on ``GRID``, each template divided by ``norm``.
    norm : numpy.ndarray
        Mean $f_\lambda$ of each template over 1.0-1.6 µm (template units), so that fitted scales are
        comparable between templates.

    """

    name: str
    templates: list
    cumulative: np.ndarray
    norm: np.ndarray

    @classmethod
    def build(cls, name: str, templates: list) -> Library:
        """Normalise and integrate ``templates`` on ``GRID``."""
        cum = synphot.cumulative_on_grid(templates, GRID)
        k0, k1 = np.searchsorted(GRID, (1.0, 1.6))
        norm = (cum[:, k1] - cum[:, k0]) / (GRID[k1] - GRID[k0])
        return cls(name, templates, cum / norm[:, None], norm)


def fit_library(
    wave: np.ndarray, flux: np.ndarray, error: np.ndarray, lib: Library
) -> tuple[int, float, float]:
    r"""Return the index, scale and reduced χ² of the best template of a library.

    Parameters
    ----------
    wave, flux, error : numpy.ndarray
        Spectrum on detector rows (µm; erg s⁻¹ cm⁻² Å⁻¹), restricted to the fit range.
    lib : Library
        Templates.

    Returns
    -------
    index : int
        Best template.
    scale : float
        Least-squares scale of that template, relative to its normalised flux.
    chi2nu : float
        Reduced χ² (one free parameter).

    """
    sig = np.hypot(error, ERROR_FLOOR * np.abs(flux))
    models = synphot.pixel_matrix_from_cumulative(lib.cumulative, GRID, wave)
    w = 1.0 / sig**2
    scale = (models * flux * w).sum(axis=1) / (models**2 * w).sum(axis=1)
    chi2 = (((flux - scale[:, None] * models) / sig) ** 2).sum(axis=1)
    best = int(np.argmin(chi2))
    return best, float(scale[best]), float(chi2[best] / (flux.size - 1))


def synthetic_mag(template, scale: float, bandpass) -> float:
    """AB magnitude of a scaled template in a band.

    NaN if the template does not cover the band, or if the fitted scale is not positive: a non-positive scale
    means the fit failed (the extracted flux is zero or negative), and such a spectrum has no magnitude.
    """
    if not (np.isfinite(scale) and scale > 0):
        return float("nan")
    try:
        return synphot.ab_mag_flam(template.wave, scale * template.flam, bandpass)
    except ValueError:
        return float("nan")


def measure_detector(sca: int, catalogue, libraries: list[Library]) -> pl.DataFrame:
    """Extract the isolated stars of one detector and fit every library.

    Parameters
    ----------
    sca : int
        Detector number.
    catalogue : polars.LazyFrame
        EDF-N catalogue with ``COLUMNS``.
    libraries : list of Library
        Stellar libraries.

    Returns
    -------
    polars.DataFrame
        One row per star with at least 80 usable rows in the fit range.

    """
    exposure = rdm.open(str(L2 / f"{EXPOSURE}_0001_wfi{sca:02d}_prism_cal.asdf"))
    gain = prism.load_gain(exposure.meta.ref_file.gain)
    fill = float(np.nanmedian(gain))
    gain = np.where(np.isfinite(gain), gain, fill) if PER_PIXEL_GAIN else fill
    image, _ = prism.prepare_image(exposure.data, exposure.dq)
    image *= gain
    error = np.asarray(exposure.err, dtype=float) * gain
    sources = prism.project_catalogue(catalogue, exposure.meta.wcs).with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")), mtot=flux_to_abmag(pl.col("flux_tot_F146"))
    )
    stars = prism.isolated_stars(sources)
    trace = prism.PrismTrace.from_model(sca=sca, model_file=MODEL)
    bands = {b: synphot.roman_bandpass(b, sca=sca) for b in BANDS}
    rows = []
    for star in stars.iter_rows(named=True):
        sp = prism.extract_spectrum(image, error, trace, star["x"], star["y"], sca)
        keep = np.isfinite(sp.flux) & np.isfinite(sp.error) & (sp.wavelength > FIT_RANGE[0])
        keep &= sp.wavelength < FIT_RANGE[1]
        if keep.sum() < 80:
            continue
        w, f, e = sp.wavelength[keep], sp.flux[keep], sp.error[keep]
        row = {
            "exposure": EXPOSURE,
            "sca": sca,
            "gain": fill,
            "id": star["id"],
            "x": star["x"],
            "y": star["y"],
            "m146": star["m146"],
            "wavelength": sp.wavelength.tolist(),
            "flux": sp.flux.tolist(),
            "error": sp.error.tolist(),
            "snr": float(np.nanmedian(f / e)),
            "n_fit": int(keep.sum()),
        }
        for b in BANDS:
            c = star[f"flux_tot_{b}"]
            row[f"cat_{b}"] = float(flux_to_abmag(c)) if c is not None and c > 0 else float("nan")
        for lib in libraries:
            best, scale, chi2nu = fit_library(w, f, e, lib)
            t = lib.templates[best]
            model = np.full(sp.wavelength.size, np.nan)
            model[keep] = (
                scale * synphot.pixel_matrix_from_cumulative(lib.cumulative[best : best + 1], GRID, w)[0]
            )
            row[f"{lib.name}_template"] = t.name
            row[f"{lib.name}_flux"] = model.tolist()
            row[f"{lib.name}_chi2nu"] = chi2nu
            for key in ("teff", "logg", "mh"):
                if key in t.params:
                    row[f"{lib.name}_{key}"] = float(t.params[key])
            for b, bp in bands.items():
                row[f"{lib.name}_syn_{b}"] = synthetic_mag(t, scale / lib.norm[best], bp)
        rows.append(row)
    return pl.DataFrame(rows)


def main() -> None:
    """Extract and fit every detector with every library and write the table."""
    if not MODEL.exists():
        sys.exit(f"missing {MODEL.name} (run scripts/build_prism_correction_fpa.py)")
    catalogue = load_catalogue("edfn", columns=COLUMNS, lazy=True)
    libraries = [
        Library.build("pickles", synphot.pickles_library()),
        Library.build("irtf", synphot.irtf_library()),
        Library.build("btsettl", synphot.phoenix_grid(wave_range=(0.6, 2.1))),
    ]
    print("templates:", {lib.name: len(lib.templates) for lib in libraries})
    tabs = []
    for sca in range(1, 19):
        t = measure_detector(sca, catalogue, libraries)
        summary = ", ".join(
            f"{lib.name} chi2nu {t[f'{lib.name}_chi2nu'].median():.2f} "
            f"dF146 {(t[f'{lib.name}_syn_F146'] - t['cat_F146']).median():+.3f}"
            for lib in libraries
        )
        print(f"  SCA{sca:02d}: {t.height} stars; {summary}")
        tabs.append(t)
    table = pl.concat(tabs, how="vertical_relaxed").sort("sca", "id")
    table.write_parquet(OUT / "prism_spectra_1042.parquet")
    print(f"wrote prism_spectra_1042.parquet: {table.height} stars")


if __name__ == "__main__":
    main()
