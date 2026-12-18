r"""Derive and validate an empirical prism flux calibration (aperture, sensitivity shape, grey scale).

Inputs (all from ``products/roman_disperser/``): the curve of growth ``prism_aperture_1042.parquet``
(``scripts/build_prism_aperture.py``), the repeat spectra ``prism_repeats_1042.parquet``
(``scripts/build_prism_repeats.py``, detectors 1, 7, 9, 16 and 18 in many exposures) and the single-exposure
spectra ``prism_spectra_1042.parquet`` (``scripts/build_prism_spectra.py``, all 18 detectors), with the IRTF
library.

1. Aperture $A_d(\lambda)$: median over the bright stars of each detector of the reference exposure of the
   ±3-pixel box sum over the ±10-pixel one, in 0.06 µm windows.
2. Shape $K(\lambda)$: the repeat spectra with an IRTF fit (χ²ν < 3) are split in two by a hash of the star
   identifier. On the training half, each spectrum is divided by $A_d$ and by its IRTF fit, normalised over
   1.0 to 1.6 µm; $K$ is the median over spectra, lightly smoothed. Also derived: $K$ from each observing
   block and from each detector of the reference exposure, to test its stability, and a block-by-block
   test: the held-out stars of each block divided by a curve from the training stars of all blocks, of the
   other blocks, or of the same block.
3. Grey factor $G$: from the training half, the median difference between the synthetic F146 magnitude of
   the corrected, refitted spectrum and the catalogue's total magnitude.
4. Validation: the test half of the repeat stars and the 13 detectors of the reference exposure that are not
   in the repeats are refitted with IRTF three times: pre-flight calibration, with $A_d$, and with $A_d K$.

Writes ``prism_calibration_1042.yaml`` (:class:`roman_hack.calibration.EmpiricalCalibration`),
``prism_calibration_curves_1042.parquet`` (the shape curves of the stability tests) and
``prism_calibration_validation_1042.parquet`` (per validation spectrum and setting: χ²ν, normalised
data/template ratio on the grid, synthetic and catalogue F146) and
``prism_calibration_exposures_1042.parquet`` (per detector-1 exposure: enclosed fraction, sky level, flux
term, jitter) and ``prism_calibration_blocks_1042.parquet`` (block-by-block test residuals). Deterministic
for fixed inputs. Run with ``uv run python scripts/build_prism_calibration.py``.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_spectra as bps  # noqa: E402

from roman_hack import synphot  # noqa: E402
from roman_hack.calibration import EmpiricalCalibration, finite_median, normalise  # noqa: E402

GRID = np.round(np.arange(0.82, 1.7501, 0.01), 4)  # µm
WINDOW = 0.03  # µm, half-width of the curve-of-growth windows
SEED = 0  # hash seed of the train/test split


def aperture_curves(cog: pl.DataFrame) -> dict[int, np.ndarray]:
    """Median enclosed fraction (±3 over ±10 pixels) per detector on ``GRID``."""
    out = {}
    for (sca,), g in cog.group_by("sca", maintain_order=True):
        fr = []
        for r in g.iter_rows(named=True):
            w, a, b = (np.asarray(r[k]) for k in ("wavelength", "counts_w3", "counts_w10"))
            fr.append(
                [np.nansum(a[np.abs(w - x) < WINDOW]) / np.nansum(b[np.abs(w - x) < WINDOW]) for x in GRID]
            )
        out[int(sca)] = finite_median(np.array(fr), axis=0)
    return dict(sorted(out.items()))


def ratio_on_grid(row: dict, model_col: str, factor: np.ndarray | None = None) -> np.ndarray:
    """Normalised data/template ratio of one spectrum on ``GRID`` (factor: divide the data by it first)."""
    w = np.asarray(row["wavelength"])
    q = np.asarray(row["flux"]) / np.asarray(row[model_col])
    q = np.interp(GRID, w, q, left=np.nan, right=np.nan)
    if factor is not None:
        q = q / factor
    return normalise(GRID, q)


def smooth(curve: np.ndarray) -> np.ndarray:
    """Three-point running mean (ends kept)."""
    c = curve.copy()
    c[1:-1] = (curve[:-2] + curve[1:-1] + curve[2:]) / 3
    return c


def shape_curve(table: pl.DataFrame, aperture: dict[int, np.ndarray], model_col: str) -> np.ndarray:
    """Median normalised ratio of a set of spectra after the aperture correction."""
    r = np.array([ratio_on_grid(row, model_col, aperture[row["sca"]]) for row in table.iter_rows(named=True)])
    return normalise(GRID, smooth(finite_median(r, axis=0)))


def shape_uncertainty(
    table: pl.DataFrame, aperture: dict[int, np.ndarray], n_boot: int = 200, seed: int = SEED
) -> np.ndarray:
    """Statistical uncertainty of the shape curve, by resampling the stars (bootstrap).

    Parameters
    ----------
    table : polars.DataFrame
        Spectra the curve is measured on (the training stars), with ``id``.
    aperture : dict of int to numpy.ndarray
        $A_d$ on ``GRID`` per detector.
    n_boot : int, optional
        Number of resamplings.
    seed : int, optional
        Seed of the random generator (deterministic output).

    Returns
    -------
    numpy.ndarray
        Standard deviation over the resamplings of the curve on ``GRID`` (dimensionless). Stars, not spectra,
        are drawn with replacement, so the repeated spectra of one star stay together.

    """
    r = np.array(
        [ratio_on_grid(row, "irtf_flux", aperture[row["sca"]]) for row in table.iter_rows(named=True)]
    )
    ids = table["id"].to_numpy()
    uniq, inverse = np.unique(ids, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(uniq.size)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        rows = np.concatenate([members[k] for k in pick])
        draws.append(normalise(GRID, smooth(finite_median(r[rows], axis=0))))
    return np.std(np.array(draws), axis=0)


def refit(row: dict, factor_rows: np.ndarray, irtf: bps.Library, f146) -> dict:
    """Refit IRTF to a spectrum divided by ``factor_rows`` (on its rows); return χ²ν, ratio and F146."""
    w, f, e = (np.asarray(row[k], dtype=float) for k in ("wavelength", "flux", "error"))
    f, e = f / factor_rows, e / factor_rows
    keep = np.isfinite(f) & np.isfinite(e) & (w > bps.FIT_RANGE[0]) & (w < bps.FIT_RANGE[1])
    best, scale, chi2nu = bps.fit_library(w[keep], f[keep], e[keep], irtf)
    model = (
        scale * synphot.pixel_matrix_from_cumulative(irtf.cumulative[best : best + 1], bps.GRID, w[keep])[0]
    )
    ratio = normalise(GRID, np.interp(GRID, w[keep], f[keep] / model, left=np.nan, right=np.nan))
    return {
        "chi2nu": chi2nu,
        "template": irtf.templates[best].name,
        "ratio": ratio.tolist(),
        "syn_F146": bps.synthetic_mag(irtf.templates[best], scale / irtf.norm[best], f146),
    }


def validate(table: pl.DataFrame, label: str, cal: EmpiricalCalibration, irtf: bps.Library) -> list[dict]:
    """Refit every spectrum of ``table`` under the three calibration settings."""
    bands = {}
    out = []
    for row in table.iter_rows(named=True):
        sca = row["sca"]
        bands.setdefault(sca, synphot.roman_bandpass("F146", sca=sca))
        w = np.asarray(row["wavelength"])
        for setting, terms in (
            ("pre-flight", {"aperture": False, "shape": False}),
            ("aperture", {"aperture": True, "shape": False}),
            ("aperture + shape", {"aperture": True, "shape": True}),
        ):
            fac = cal.factor(w, sca, grey=False, **terms)
            fac = np.where(np.isfinite(fac), fac, np.nan)
            res = refit(row, fac, irtf, bands[sca])
            out.append(
                {
                    "set": label,
                    "setting": setting,
                    "exposure": row["exposure"],
                    "sca": sca,
                    "id": row["id"],
                    "m146": row["m146"],
                    "cat_F146": row["cat_F146"],
                    "is_m": bool(
                        row["irtf_template"].split()[0].startswith("M") and " V" in row["irtf_template"]
                    ),
                    **res,
                }
            )
    return out


def exposure_table(cog_all: pl.DataFrame, rep: pl.DataFrame) -> pl.DataFrame:
    """Per detector-1 exposure: enclosed fraction, sky level, flux term and guiding jitter.

    Parameters
    ----------
    cog_all : polars.DataFrame
        Curve of growth of all files.
    rep : polars.DataFrame
        Repeat spectra (offset applied).

    Returns
    -------
    polars.DataFrame
        ``exposure``, ``block``, ``mjd``, ``aperture`` (median ±3/±10 box ratio over 1.0 to 1.6 µm),
        ``sky`` (median of the unflagged pixels, DN s⁻¹), ``b`` (flux term of
        :func:`roman_hack.repeats.flux_terms`, natural log) and ``jitter_major`` (mas).

    """
    import roman_datamodels as rdm

    from roman_hack import prism, repeats

    def inner(r):
        w, a, b = (np.asarray(r[k]) for k in ("wavelength", "counts_w3", "counts_w10"))
        m = (w > 1.0) & (w < 1.6)
        return float(np.nansum(a[m]) / np.nansum(b[m]))

    c1 = cog_all.filter(pl.col("sca") == 1)
    ap = (
        c1.with_columns(aperture=pl.Series([inner(r) for r in c1.iter_rows(named=True)]))
        .group_by("exposure", maintain_order=True)
        .agg(pl.col("aperture").median())
    )
    _, terms = repeats.flux_terms(rep)
    sky = []
    for e in ap["exposure"]:
        m = rdm.open(str(bps.L2 / f"{e}_0001_wfi01_prism_cal.asdf"))
        sky.append(prism.prepare_image(m.data, m.dq)[1])
    meta = (
        pl.read_parquet(bps.OUT / "prism_stability_1042.parquet")
        .sort("exposure")
        .group_by("exposure", maintain_order=True)
        .agg(pl.col("mjd", "block", "jitter_major").first())
    )
    return (
        ap.with_columns(sky=pl.Series(sky))
        .join(terms.filter(pl.col("sca") == 1).select("exposure", "b"), on="exposure")
        .join(meta, on="exposure")
        .sort("mjd")
    )


CORRECTIONS = (
    "none",
    "all blocks",
    "other blocks",
    "same block",
)  # source of the shape curve, per block test


def block_curves(rep: pl.DataFrame, aperture: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Shape curve of each observing block, and a test of four shape corrections block by block.

    The test always uses the same spectra, the held-out stars of one block, and changes only the curve they
    are divided by. Each curve is the smoothed median ratio of *training* stars, from all blocks ($K$), from
    the other blocks only, or from the same block only. No held-out spectrum enters any curve.

    Parameters
    ----------
    rep : polars.DataFrame
        Repeat spectra (offset applied, IRTF fit), all stars, with the boolean ``test`` column (held-out).
    aperture : dict of int to numpy.ndarray
        $A_d$ on ``GRID`` per detector.

    Returns
    -------
    dict
        On ``GRID``, mean 1 over 1.0 to 1.6 µm: ``block_<id>`` (all stars of the block, for display),
        ``train_block_<id>`` (training stars of the block) and, for each correction ``c`` of
        ``CORRECTIONS``, ``heldout_<c>_<id>``: the block's held-out median ratio divided by that curve.
        Also writes ``prism_calibration_blocks_1042.parquet``: per block, the numbers of spectra and the
        rms about 1 over 0.85 to 1.72 µm of each ``heldout`` curve (``rms_<c>``, unsmoothed).

    """
    ratios = np.array([ratio_on_grid(r, "irtf_flux", aperture[r["sca"]]) for r in rep.iter_rows(named=True)])
    block = rep["exposure"].str.slice(0, 11).to_numpy()
    held = rep["test"].to_numpy()
    inner = (GRID > 0.85) & (GRID < 1.72)

    def curve(mask: np.ndarray) -> np.ndarray:
        return normalise(GRID, smooth(finite_median(ratios[mask], axis=0)))

    out, rows = {}, []
    for b in sorted(set(block)):
        here = block == b
        out[f"block_{b}"] = curve(here)
        out[f"train_block_{b}"] = curve(here & ~held)
        med = finite_median(ratios[here & held], axis=0)  # the test spectra: held-out stars of this block
        divisors = {
            "none": np.ones_like(GRID),
            "all blocks": curve(~held),
            "other blocks": curve(~here & ~held),
            "same block": out[f"train_block_{b}"],
        }
        row = {"block": b, "n_test": int((here & held).sum()), "n_train": int((here & ~held).sum())}
        for c in CORRECTIONS:
            after = normalise(GRID, med / divisors[c])
            out[f"heldout_{c}_{b}"] = after
            row[f"rms_{c}"] = float(np.sqrt(np.nanmean((after[inner] - 1) ** 2)))
        rows.append(row)
    pl.DataFrame(rows).write_parquet(bps.OUT / "prism_calibration_blocks_1042.parquet")
    return out


def main() -> None:
    """Derive the calibration on the training half and validate it."""
    cog_all = pl.read_parquet(bps.OUT / "prism_aperture_1042.parquet")
    cog = cog_all.filter(pl.col("exposure") == bps.EXPOSURE)
    aperture = aperture_curves(cog)
    rep = pl.read_parquet(bps.OUT / "prism_repeats_1042.parquet").filter(
        pl.col("offset") & (pl.col("irtf_chi2nu") < 3)
    )
    exposure_table(
        cog_all, pl.read_parquet(bps.OUT / "prism_repeats_1042.parquet").filter(pl.col("offset"))
    ).write_parquet(bps.OUT / "prism_calibration_exposures_1042.parquet")
    rep = rep.with_columns(test=(pl.col("id").hash(seed=SEED) % 2) == 1)
    train, test = rep.filter(~pl.col("test")), rep.filter(pl.col("test"))
    shape = shape_curve(train, aperture, "irtf_flux")
    curves = {"wavelength": GRID, "train": shape}
    curves.update(block_curves(rep, aperture))
    # uncertainty of K: statistical (bootstrap over training stars) and block-to-block (scatter of the curves
    # of the 9 blocks, each from its training stars, around K)
    curves["k_stat"] = shape_uncertainty(train, aperture)
    _blk = np.array([v for k, v in curves.items() if k.startswith("train_block_")])
    _dev2 = (_blk - shape) ** 2
    _n = np.isfinite(_dev2).sum(axis=0)
    curves["k_block"] = np.full(GRID.shape, np.nan)  # undefined where no block has data
    curves["k_block"][_n > 0] = np.sqrt(np.nansum(_dev2[:, _n > 0], axis=0) / _n[_n > 0])
    single = pl.read_parquet(bps.OUT / "prism_spectra_1042.parquet").filter(pl.col("irtf_chi2nu") < 3)
    for (sca,), g in single.group_by("sca", maintain_order=True):
        curves[f"sca{int(sca):02d}"] = shape_curve(g, aperture, "irtf_flux")
    curves["test_preflight"] = normalise(
        GRID, finite_median([ratio_on_grid(r, "irtf_flux") for r in test.iter_rows(named=True)], axis=0)
    )

    irtf = bps.Library.build("irtf", synphot.irtf_library())
    cal = EmpiricalCalibration(GRID, shape, aperture, 1.0)
    # grey factor from the training half, after aperture and shape corrections
    grey_rows = validate(train.filter(pl.col("cat_F146").is_finite()), "train", cal, irtf)
    g = pl.DataFrame(grey_rows).filter(pl.col("setting") == "aperture + shape")
    # failed fits (non-positive scale) have no magnitude: count them and leave them out of the median
    dmag = (g["syn_F146"] - g["cat_F146"]).to_numpy()
    n_failed = int((~np.isfinite(dmag)).sum())
    delta = float(np.median(dmag[np.isfinite(dmag)]))  # mag, negative = spectra too bright
    cal.grey = float(10 ** (-0.4 * delta))

    repeated_scas = rep["sca"].unique().to_list()
    others = single.filter(~pl.col("sca").is_in(repeated_scas)).with_columns(
        pl.lit(bps.EXPOSURE).alias("exposure")
    )
    rows = validate(test, "repeats, test half", cal, irtf) + validate(others, "other detectors", cal, irtf)
    val = pl.DataFrame(rows).sort("set", "setting", "exposure", "sca", "id")
    val.write_parquet(bps.OUT / "prism_calibration_validation_1042.parquet")
    pl.DataFrame({k: list(v) for k, v in curves.items()}).write_parquet(
        bps.OUT / "prism_calibration_curves_1042.parquet"
    )

    summary = (
        val.group_by("set", "setting", maintain_order=True)
        .agg(
            pl.col("chi2nu").median().alias("median_chi2nu"),
            (pl.col("syn_F146") - pl.col("cat_F146")).median().alias("median_dF146"),
            pl.len().alias("n"),
        )
        .sort("set", "setting")
    )
    cal.provenance = {
        "inputs": [
            "prism_aperture_1042.parquet (reference exposure r0104201001001001001, 18 detectors)",
            "prism_repeats_1042.parquet (offset applied, IRTF chi2nu < 3)",
            "prism_spectra_1042.parquet (other-detector validation)",
        ],
        "split": (
            f"star id hash (seed {SEED}) % 2; training half {train.height} spectra, test half {test.height}"
        ),
        "training_dF146_mag_before_grey": round(delta, 4),
        "training_spectra_without_magnitude": n_failed,
        "shape_uncertainty_1_to_1p6um": {
            "statistical_median": round(float(np.median(curves["k_stat"][(GRID > 1.0) & (GRID < 1.6)])), 5),
            "block_to_block_median": round(
                float(np.median(curves["k_block"][(GRID > 1.0) & (GRID < 1.6)])), 5
            ),
        },
        "validation": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in summary.iter_rows(named=True)
        ],
    }
    cal.write(bps.OUT / "prism_calibration_1042.yaml")
    # a copy served by the documentation site, for download
    downloads = bps.PROJECT_ROOT / "docs" / "data" / "roman_disperser"
    downloads.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bps.OUT / "prism_calibration_1042.yaml", downloads / "prism_calibration_1042.yaml")
    print(summary)
    print(f"grey factor G = {cal.grey:.4f} (training dF146 {delta:+.4f} mag)")


if __name__ == "__main__":
    main()
