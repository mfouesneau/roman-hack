r"""Write empirical prism sensitivity files for the disperser, from the program 1042 calibration.

For each detector, $S_\mathrm{emp}(\lambda) = G\,K(\lambda)\,S(\lambda)$ on the wavelength grid of the
pre-flight file (`roman_disperser_data` release ``sensitivities-prism-v1``), in the same FITS layout: one
binary table with ``WAVELENGTH`` (Å), ``SENSITIVITY`` ((e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹)
and ``ERROR`` (same unit). $K$ and $G$ come from ``products/roman_disperser/prism_calibration_1042.yaml``;
the uncertainty of $K$ combines the statistical (bootstrap) and block-to-block terms of
``prism_calibration_curves_1042.parquet``. The pre-flight ``ERROR`` is zero, so ``ERROR`` is the
calibration uncertainty only.

Output: ``products/roman_disperser/sensitivities-prism-empirical-1042/SCA<n>_prism_sens_emp1042.fits``.
The files, and a ``.tar.gz`` bundle of all 18, are also copied to
``docs/data/roman_disperser/sensitivities-prism-empirical-1042/`` for download from the documentation site.
Deterministic (the bundle has fixed member order, times and owners). Run after
``scripts/build_prism_calibration.py``.
"""

from __future__ import annotations

import gzip
import io
import shutil
import tarfile

import numpy as np
import polars as pl
from astropy.io import fits

from roman_hack import prism
from roman_hack.calibration import EmpiricalCalibration, empirical_sensitivity
from roman_hack.paths import PROJECT_ROOT

PRODUCTS = PROJECT_ROOT / "products" / "roman_disperser"
OUT = PRODUCTS / "sensitivities-prism-empirical-1042"
DOWNLOADS = PROJECT_ROOT / "docs" / "data" / "roman_disperser" / OUT.name  # served by the documentation site


def write_detector(sca: int, cal: EmpiricalCalibration, k_sigma: np.ndarray) -> fits.HDUList:
    """Build the empirical sensitivity file of one detector.

    Parameters
    ----------
    sca : int
        Detector number, 1 to 18.
    cal : EmpiricalCalibration
        The calibration ($K$, $G$).
    k_sigma : numpy.ndarray
        Uncertainty of $K$ on ``cal.wavelength`` (dimensionless).

    Returns
    -------
    astropy.io.fits.HDUList
        Primary header with the provenance, and the table extension.

    """
    wl, s = prism.load_sensitivity(sca, normalise=False)
    s_emp, err, measured = empirical_sensitivity(wl, s, cal, k_sigma)
    lo, hi = float(wl[measured].min()), float(wl[measured].max())
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("WAVELENGTH", "E", unit="Angstrom", array=(wl * 1e4).astype(np.float32)),
            fits.Column("SENSITIVITY", "E", unit="e/s/(erg/s/cm2/Angstrom)", array=s_emp.astype(np.float32)),
            fits.Column("ERROR", "E", unit="e/s/(erg/s/cm2/Angstrom)", array=err.astype(np.float32)),
        ]
    )
    head = fits.Header()
    head["SCA"] = (sca, "detector")
    head["ORIGIN"] = ("roman-hack-day empirical calibration", "program 1042, EDF-N")
    head["PREFLT"] = ("sensitivities-prism-v1", "pre-flight file multiplied")
    head["GREY"] = (round(cal.grey, 5), "grey factor G")
    head["KMIN_UM"] = (round(lo, 4), "K measured from (um); held constant below")
    head["KMAX_UM"] = (round(hi, 4), "K measured to (um); held constant above")
    for line in (
        "SENSITIVITY = G * K(lambda) * S_preflight(lambda)",
        "for the light within +-10 px of the trace.",
        "ERROR = G * S * sigma_K, sigma_K = bootstrap and",
        "block-to-block scatter of K combined; outside",
        "KMIN_UM-KMAX_UM also |K_edge - 1|.",
        "Pre-flight ERROR was zero.",
        "Not included: aperture fraction of a +-3 px box,",
        "light beyond +-10 px.",
    ):
        head["COMMENT"] = line
    return fits.HDUList([fits.PrimaryHDU(header=head), table])


def bundle(files: list, path, folder: str | None = None) -> None:
    """Write a reproducible ``.tar.gz`` of ``files`` (sorted, fixed times and owners, no gzip timestamp).

    Parameters
    ----------
    files : list of pathlib.Path
        Files to include, stored under ``folder``.
    path : pathlib.Path
        Output file.
    folder : str, optional
        Folder name of the members in the archive; ``OUT.name`` by default.

    """
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for f in sorted(files):
            info = tar.gettarinfo(str(f), arcname=f"{folder or OUT.name}/{f.name}")
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(f, "rb") as fh:
                tar.addfile(info, fh)
    with open(path, "wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw.getvalue())


def main() -> None:
    """Write the 18 detector files."""
    cal = EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    curves = pl.read_parquet(PRODUCTS / "prism_calibration_curves_1042.parquet")
    assert np.allclose(curves["wavelength"].to_numpy(), cal.wavelength)
    k_sigma = np.hypot(curves["k_stat"].to_numpy(), curves["k_block"].to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    for sca in range(1, 19):
        write_detector(sca, cal, k_sigma).writeto(OUT / f"SCA{sca}_prism_sens_emp1042.fits", overwrite=True)
    files = sorted(OUT.glob("SCA*_prism_sens_emp1042.fits"))
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copyfile(f, DOWNLOADS / f.name)
    bundle(files, DOWNLOADS / f"{OUT.name}.tar.gz")
    print(f"wrote {len(files)} files to {OUT}, copies and a bundle to {DOWNLOADS}")


if __name__ == "__main__":
    main()
