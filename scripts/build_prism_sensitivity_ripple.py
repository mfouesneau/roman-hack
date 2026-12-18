r"""Write time-dependent prism sensitivity files: one per detector and observing block of program 1042.

For detector $d$ and block $b$ (time $t_b$),
$S_{d,b}(\lambda) = G\,K(\lambda)\,S(\lambda)\,F_d(\lambda, t_b)$: the time-averaged empirical sensitivity of
``scripts/build_prism_sensitivity_empirical.py`` multiplied by the ripple factor
$F = R/\langle R\rangle_{1.0-1.6\,\mu m}$ of ``roman_hack.calibration.RippleModel``, read from
``products/roman_disperser/prism_ripple_1042.yaml``. Before the dryout (segment 0) the factor uses the
detector's own amplitude scale, phase offset and phase drift; after it (block ``r0104206003``, segment 1)
only the common ripple of that block is known. The time-averaged files are not changed.

``ERROR`` combines, in quadrature, the statistical uncertainty of $K$ and the departure the ripple model
leaves on that detector (median rms of the leave-one-block-out test,
``prism_ripple_detector_test_1042.parquet``: per-detector model on segment 0, common model on segment 1),
times $G\,S\,F$; outside the measured range of $K$ it also includes $|K_\mathrm{edge} - 1|$, as in the
time-averaged files.

Output: ``products/roman_disperser/sensitivities-prism-ripple-1042/SCA<n>_prism_sens_rip1042_<block>.fits``
(18 detectors x 9 blocks), same FITS layout as the pre-flight and time-averaged files, and
``prism_ripple_factors_1042.parquet`` (the factor $F$ on the calibration grid, per detector and block).
A ``.tar.gz`` bundle of the 162 files goes to ``docs/data/roman_disperser/sensitivities-prism-ripple-1042/``.
Deterministic. Run after ``scripts/build_prism_ripple.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_sensitivity_empirical as bse  # noqa: E402

from roman_hack import prism  # noqa: E402
from roman_hack.calibration import EmpiricalCalibration, RippleModel, empirical_sensitivity  # noqa: E402

PRODUCTS = bse.PRODUCTS
OUT = PRODUCTS / "sensitivities-prism-ripple-1042"
DOWNLOADS = PRODUCTS.parent.parent / "docs" / "data" / "roman_disperser" / OUT.name


def residuals(test: pl.DataFrame) -> dict[tuple[int, int], float]:
    """Departure left by the ripple model on each detector, from the leave-one-block-out test.

    Parameters
    ----------
    test : polars.DataFrame
        ``prism_ripple_detector_test_1042.parquet`` (columns ``sca``, ``rms_drift``, ``rms_common``).

    Returns
    -------
    dict
        ``{(sca, segment): rms}``, dimensionless: the per-detector model's median rms on segment 0, the common
        model's on segment 1.

    """
    med = test.group_by("sca").agg(pl.col("rms_drift", "rms_common").median())
    out = {}
    for r in med.iter_rows(named=True):
        out[r["sca"], 0] = r["rms_drift"]
        out[r["sca"], 1] = r["rms_common"]
    return out


def write_file(
    sca: int,
    block: str,
    mjd: float,
    cal: EmpiricalCalibration,
    model: RippleModel,
    k_stat: np.ndarray,
    resid: float,
) -> tuple[fits.HDUList, np.ndarray]:
    """Build the time-dependent sensitivity file of one detector and block.

    Parameters
    ----------
    sca : int
        Detector, 1 to 18.
    block : str
        Observing block (for example ``r0104201001``).
    mjd : float
        Mean time of the block's exposures, MJD (days).
    cal : EmpiricalCalibration
        $K$ and $G$.
    model : RippleModel
        The ripple.
    k_stat : numpy.ndarray
        Statistical uncertainty of $K$ on ``cal.wavelength`` (dimensionless).
    resid : float
        Departure the ripple model leaves on this detector (dimensionless rms).

    Returns
    -------
    hdul : astropy.io.fits.HDUList
        Primary header with the provenance, and the table extension.
    factor : numpy.ndarray
        Ripple factor $F$ on ``cal.wavelength``.

    """
    wl, s = prism.load_sensitivity(sca, normalise=False)
    sigma = np.hypot(k_stat, resid)
    s_emp, err, measured = empirical_sensitivity(wl, s, cal, sigma)
    f = model.factor(wl, mjd, sca)
    amp, phase, kind = model.parameters(mjd, sca)
    lo, hi = float(wl[measured].min()), float(wl[measured].max())
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("WAVELENGTH", "E", unit="Angstrom", array=(wl * 1e4).astype(np.float32)),
            fits.Column(
                "SENSITIVITY", "E", unit="e/s/(erg/s/cm2/Angstrom)", array=(s_emp * f).astype(np.float32)
            ),
            fits.Column("ERROR", "E", unit="e/s/(erg/s/cm2/Angstrom)", array=(err * f).astype(np.float32)),
        ]
    )
    head = fits.Header()
    head["SCA"] = (sca, "detector")
    head["BLOCK"] = (block, "observing block of program 1042")
    head["MJD"] = (round(mjd, 5), "mean MJD of the block's exposures")
    head["SEGMENT"] = (model.segment(mjd), "ice segment: 0 before, 1 after the dryout")
    head["ORIGIN"] = ("roman-hack-day empirical calibration", "program 1042, EDF-N")
    head["PREFLT"] = ("sensitivities-prism-v1", "pre-flight file multiplied")
    head["GREY"] = (round(cal.grey, 5), "grey factor G")
    head["RIPMODEL"] = (kind, "ripple parameters: per-detector or common")
    head["RIPAMP"] = (round(amp, 5), "ripple amplitude A")
    head["RIPPHASE"] = (round(phase, 4), "ripple phase phi (rad)")
    head["RIPPATH"] = (model.path, "ripple path difference D (um)")
    head["RIPRMS"] = (round(resid, 5), "departure left by the model (rms)")
    head["KMIN_UM"] = (round(lo, 4), "K measured from (um); held constant below")
    head["KMAX_UM"] = (round(hi, 4), "K measured to (um); held constant above")
    for line in (
        "SENSITIVITY = G * K(lambda) * S_preflight(lambda) * F,",
        "F = R / <R>(1.0-1.6 um), R = 1 + A cos(2 pi D / lambda + phi),",
        "lambda held within 0.85-1.72 um.",
        "for the light within +-10 px of the trace.",
        "ERROR = G * S * F * hypot(sigma_K,stat, RIPRMS); outside",
        "KMIN_UM-KMAX_UM also |K_edge - 1|.",
        "Time-averaged version: sensitivities-prism-empirical-1042.",
    ):
        head["COMMENT"] = line
    return fits.HDUList([fits.PrimaryHDU(header=head), table]), model.factor(cal.wavelength, mjd, sca)


def main() -> None:
    """Write the 162 files, the factor table and the bundle."""
    cal = EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    curves = pl.read_parquet(PRODUCTS / "prism_calibration_curves_1042.parquet")
    assert np.allclose(curves["wavelength"].to_numpy(), cal.wavelength)
    k_stat = curves["k_stat"].to_numpy()
    model = RippleModel.read(PRODUCTS / "prism_ripple_1042.yaml")
    resid = residuals(pl.read_parquet(PRODUCTS / "prism_ripple_detector_test_1042.parquet"))
    blocks = pl.read_parquet(PRODUCTS / "prism_ripple_blocks_1042.parquet").select("block", "mjd").sort("mjd")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for block, mjd in blocks.iter_rows():
        for sca in range(1, 19):
            hdul, f = write_file(sca, block, mjd, cal, model, k_stat, resid[sca, model.segment(mjd)])
            hdul.writeto(OUT / f"SCA{sca}_prism_sens_rip1042_{block}.fits", overwrite=True)
            rows.append({"sca": sca, "block": block, "mjd": mjd, "factor": f.tolist()})
    factors = pl.DataFrame(rows).with_columns(wavelength=pl.lit(cal.wavelength.tolist()))
    factors.write_parquet(PRODUCTS / "prism_ripple_factors_1042.parquet")
    files = sorted(OUT.glob("SCA*_prism_sens_rip1042_*.fits"))
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    bse.bundle(files, DOWNLOADS / f"{OUT.name}.tar.gz", folder=OUT.name)
    print(f"wrote {len(files)} files to {OUT}, a bundle to {DOWNLOADS}")


if __name__ == "__main__":
    main()
