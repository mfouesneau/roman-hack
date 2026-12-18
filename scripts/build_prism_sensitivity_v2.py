r"""Build version 2 of the prism sensitivity: one time-dependent model, $S_d = G K_0 S_\mathrm{pre} F_d(t)$.

Version 1 (``build_prism_calibration.py``, ``build_prism_ripple.py``) fitted the ripple relative to the
time-averaged $K$, which itself contains the average ripple of the training detectors; its per-block files do
not average back to its time-averaged files. Version 2 fits the base shape $K_0$ and the ripples together:

1. ratio of each spectrum to its IRTF template, divided by the aperture fraction, on ``GRID``
   (as ``build_prism_calibration.py``);
2. start from $K_0 = K$ (median over the training half); then repeat: fit the common ripple to each block's
   training curve divided by $K_0$; fit each detector's ripple (training half, all 18 detectors, at least
   ``MIN_DETECTOR_STARS`` per block) and its amplitude scale, phase offset and drift against the common one;
   divide every training spectrum by the ripple of its detector and exposure date, and take the median again
   for $K_0$; stop when $K_0$ changes by less than ``TOL``;
3. grey factor $G$ from the training half: refit IRTF to each spectrum divided by $A_d K_0 F_d(t)$, median
   synthetic minus catalogue F146;
4. leave-one-block-out test per detector (as step 5 of ``build_prism_ripple.py``), whose median rms per
   detector is the model's residual;
5. validation on the held-out half of all detectors under four settings: pre-flight, version 1, version 2
   time-averaged, version 2 at the exposure's date.

The time average is over the exposures of program 1042 (``prism_calibration_exposures_1042.parquet``).
A fixed ripple with the same period could sit in $K_0$ or in $F_d$ (the data cannot separate them); `gauge`
fixes it: $K_0$ keeps the ripple content of $K$, so the ripple averages to zero over the training spectra
(``provenance.ripple_mean_over_training``). An ice-free reference exposure would set the absolute level.

Outputs in ``products/roman_disperser/``: ``prism_sensitivity_1042_v2.yaml`` (the model,
``roman_hack.sensitivity.PrismSensitivity``), ``prism_sensitivity_v2_curves_1042.parquet`` ($K$, $K_0$ and
the iterations), ``prism_sensitivity_v2_validation_1042.parquet``, ``prism_sensitivity_v2_test_1042.parquet``
(leave-one-block-out), and the sensitivity folders for ``roman_disperser`` in
``sensitivities-prism-v2-1042/``:
``mean/`` (time-averaged) and one per observing block, each with its ``sensitivity_map.yaml``. The YAML and a
``.tar.gz`` of the folders are copied to ``docs/data/roman_disperser/``. Deterministic. Run after
``build_prism_ripple.py`` (needs ``prism_repeats_others_1042.parquet``). Version 1 products are not changed.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_calibration as bpc  # noqa: E402
import build_prism_ripple as bpr  # noqa: E402

from roman_hack import synphot  # noqa: E402
from roman_hack.calibration import (  # noqa: E402
    EmpiricalCalibration,
    RippleModel,
    finite_median,
    fit_ripple,
    fit_ripple_path,
    interpolate_ripple,
    normalise,
    ripple,
)
from roman_hack.sensitivity import PrismSensitivity  # noqa: E402

OUT = bpc.bps.OUT
GRID = bpc.GRID
SEED = bpc.SEED
N_ITER = 8  # at most
TOL = 1e-4  # stop when K0 changes by less than this (max over the grid)
FOLDERS = OUT / "sensitivities-prism-v2-1042"
DOWNLOADS = bpc.bps.PROJECT_ROOT / "docs" / "data" / "roman_disperser"
SETTINGS = ("pre-flight", "version 1", "version 2, time-averaged", "version 2, at the date")


def ratios(table: pl.DataFrame, aperture: dict[int, np.ndarray]) -> np.ndarray:
    """Normalised data/template ratio of each spectrum on ``GRID``, divided by the aperture fraction."""
    return np.array(
        [bpc.ratio_on_grid(r, "irtf_flux", aperture[r["sca"]]) for r in table.iter_rows(named=True)]
    )


def shape(r: np.ndarray) -> np.ndarray:
    """Shape curve of a set of ratios: median, smoothed, normalised (as ``build_prism_calibration.py``)."""
    return normalise(GRID, bpc.smooth(finite_median(r, axis=0)))


def fit_ripples(
    k0: np.ndarray,
    r_train: np.ndarray,
    train: pl.DataFrame,
    r_all: pl.DataFrame,
    all_rows: np.ndarray,
    blocks: list[str],
    mjd: np.ndarray,
) -> tuple[RippleModel, float]:
    """Fit the common and per-detector ripples relative to ``k0``.

    Parameters
    ----------
    k0 : numpy.ndarray
        Base shape on ``GRID``.
    r_train : numpy.ndarray
        Ratios of the training spectra (rows of ``train``).
    train : polars.DataFrame
        Training spectra (columns ``block``).
    r_all : polars.DataFrame
        Training spectra of all detectors (columns ``sca``, ``block``), rows of ``all_rows``.
    all_rows : numpy.ndarray
        Their ratios.
    blocks : list of str
        Observing blocks, in time order.
    mjd : numpy.ndarray
        Mean MJD of each block.

    Returns
    -------
    model : RippleModel
    path : float
        Path difference $D$, µm.

    """
    blk = train["block"].to_numpy()
    curves = [shape(r_train[blk == b]) / k0 for b in blocks]
    path = fit_ripple_path(GRID, curves, bpr.PATHS)
    fits = np.array([fit_ripple(GRID, c, path) for c in curves])
    seg = bpr.segments(mjd)
    amp, phase = fits[:, 0], bpr.unwrap_by_segment(fits[:, 1], seg)
    t0 = float(mjd.min())
    day = {b: float(t - t0) for b, t in zip(blocks, mjd, strict=True)}
    seg0 = [b for b, s in zip(blocks, seg, strict=True) if s == 0]
    amp_c = dict(zip(blocks, amp, strict=True))
    ph_c = dict(zip(blocks, phase, strict=True))
    params = {}
    sca_all, blk_all = r_all["sca"].to_numpy(), r_all["block"].to_numpy()
    for sca in range(1, 19):
        amp_d, ph_d = {}, {}
        for b in seg0:
            sel = (sca_all == sca) & (blk_all == b)
            if sel.sum() < bpr.MIN_DETECTOR_STARS:
                continue
            a, p, _ = fit_ripple(GRID, shape(all_rows[sel]) / k0, path)
            amp_d[b], ph_d[b] = a, p
        if len(amp_d) >= 4:
            params[sca] = bpr.detector_parameters(list(amp_d), day, amp_d, ph_d, amp_c, ph_c)
    model = RippleModel(path, np.asarray(bpr.ICE_REMOVALS_MJD), mjd, amp, phase, params, t0)
    return model, path


def gauge(k0: np.ndarray, k: np.ndarray, path: float) -> np.ndarray:
    r"""Remove from ``k0`` any ripple of period ``path`` relative to ``k`` (fixes the ripple's zero point).

    A ripple that is the same in every exposure can sit in $K_0$ or in $F_d$: the data do not separate them.
    The convention here: $K_0$ has the same ripple content as the time-averaged $K$, i.e. the ripple averages
    to zero over the training spectra. Without it the iteration drifts along this degenerate direction.

    Parameters
    ----------
    k0, k : numpy.ndarray
        New base shape and version 1 shape on ``GRID``.
    path : float
        Path difference $D$, µm.

    Returns
    -------
    numpy.ndarray
        ``k0`` divided by its fitted ripple relative to ``k``, normalised over 1.0 to 1.6 µm.

    """
    a, p, _ = fit_ripple(GRID, k0 / k, path)
    return normalise(GRID, k0 / ripple(GRID, a, p, path))


def factors(model: RippleModel, table: pl.DataFrame, when: dict[str, float]) -> np.ndarray:
    """Ripple factor on ``GRID`` for each spectrum of ``table``, at its exposure's date, on its detector."""
    cache = {}
    out = []
    for e, s in zip(table["exposure"], table["sca"], strict=True):
        key = (e, s)
        if key not in cache:
            cache[key] = model.factor(GRID, when[e], s)
        out.append(cache[key])
    return np.array(out)


def loo_test(model: RippleModel, path: float, rep_all, aperture, k0, blocks, mjd):
    """Leave-one-block-out test of the per-detector model (``build_prism_ripple.all_detectors``)."""
    seg = bpr.segments(mjd)
    rows = []
    for i, b in enumerate(blocks):
        others = [j for j in range(len(blocks)) if j != i and seg[j] == seg[i]]
        pred = len(others) >= 2
        a_p, p_p = (
            interpolate_ripple(mjd[i], mjd[others], model.amplitude[others], model.phase[others])
            if pred
            else (np.nan, np.nan)
        )
        rows.append(
            {
                "block": b,
                "day": float(mjd[i] - mjd.min()),
                "segment": int(seg[i]),
                "amplitude": float(model.amplitude[i]),
                "phase_deg": float(np.degrees(model.phase[i])),
                "amplitude_predicted": a_p,
                "phase_predicted_deg": float(np.degrees(p_p)),
            }
        )
    table = pl.DataFrame(rows)
    _, test, _ = bpr.all_detectors(rep_all, aperture, k0, path, table)
    return test


def validate(table, v1: EmpiricalCalibration, v2: PrismSensitivity, when, irtf) -> list[dict]:
    """Refit IRTF to every spectrum of ``table`` under the four ``SETTINGS``."""
    bands, out = {}, []
    for row in table.iter_rows(named=True):
        sca, w = row["sca"], np.asarray(row["wavelength"])
        bands.setdefault(sca, synphot.roman_bandpass("F146", sca=sca))
        t = when[row["exposure"]]
        fac = {
            "pre-flight": np.ones_like(w),
            "version 1": v1.factor(w, sca, grey=True),
            # the time average on GRID, interpolated (the exact average on w costs 90 ripple evaluations)
            "version 2, time-averaged": np.interp(
                w, GRID, v2.factor(GRID, sca, mjd=None, aperture=False, grey=False), left=np.nan, right=np.nan
            )
            * np.interp(w, GRID, v2.aperture[sca], left=np.nan, right=np.nan)
            * v2.grey,
            "version 2, at the date": v2.factor(w, sca, t),
        }
        for setting in SETTINGS:
            f = np.where(np.isfinite(fac[setting]), fac[setting], np.nan)
            res = bpc.refit(row, f, irtf, bands[sca])
            out.append(
                {
                    "setting": setting,
                    "set": row["set"],
                    "exposure": row["exposure"],
                    "block": row["block"],
                    "mjd": t,
                    "sca": sca,
                    "id": row["id"],
                    "m146": row["m146"],
                    "cat_F146": row["cat_F146"],
                    "chi2nu": res["chi2nu"],
                    "template": res["template"],
                    "syn_F146": res["syn_F146"],
                    "ratio": res["ratio"],
                }
            )
    return out


def main() -> None:
    """Fit the version 2 model, test and validate it, and write the products."""
    cog = pl.read_parquet(OUT / "prism_aperture_1042.parquet").filter(pl.col("exposure") == bpc.bps.EXPOSURE)
    aperture = bpc.aperture_curves(cog)
    expo = pl.read_parquet(OUT / "prism_calibration_exposures_1042.parquet").sort("mjd")
    when = dict(zip(expo["exposure"], expo["mjd"], strict=True))
    times = expo.group_by("block").agg(pl.col("mjd").mean()).sort("mjd")
    blocks, mjd = times["block"].to_list(), times["mjd"].to_numpy()

    def load(name, label):
        return (
            pl.read_parquet(OUT / name)
            .filter(pl.col("offset") & (pl.col("irtf_chi2nu") < 3))
            .with_columns(
                block=pl.col("exposure").str.slice(0, 11),
                test=(pl.col("id").hash(seed=SEED) % 2) == 1,
                set=pl.lit(label),
            )
        )

    rep = load("prism_repeats_1042.parquet", "repeats, test half")
    rep_all = pl.concat(
        [rep, load("prism_repeats_others_1042.parquet", "other detectors, test half")], how="diagonal_relaxed"
    )
    train = rep.filter(~pl.col("test"))
    r_train = ratios(train, aperture)
    # per-detector ripples from the training half of every detector: the held-out half stays out of the fit
    train_all = rep_all.filter(~pl.col("test"))
    r_all = ratios(train_all, aperture)

    # 2. K0 and the ripples, together
    k = shape(r_train)
    k0 = k.copy()
    history = [k0]
    for _ in range(N_ITER):
        model, path = fit_ripples(k0, r_train, train, train_all, r_all, blocks, mjd)
        f_train = factors(model, train, when)
        k_new = gauge(shape(r_train / f_train), k, path)
        change = float(np.nanmax(np.abs(k_new - k0)))
        k0 = k_new
        history.append(k0)
        if change < TOL:
            break
    model, path = fit_ripples(k0, r_train, train, train_all, r_all, blocks, mjd)
    f_train = factors(model, train, when)
    inner = (GRID > 1.0) & (GRID < 1.6)
    ripple_mean = finite_median(f_train, axis=0)

    # statistical uncertainty of K0: bootstrap over training stars, ripple divided out
    ids = train["id"].to_numpy()
    uniq, inverse = np.unique(ids, return_inverse=True)
    members = [np.flatnonzero(inverse == j) for j in range(uniq.size)]
    rng = np.random.default_rng(SEED)
    draws = []
    q = r_train / f_train
    for _ in range(200):
        pick = rng.integers(0, uniq.size, uniq.size)
        draws.append(shape(q[np.concatenate([members[j] for j in pick])]))
    k0_sigma = np.std(np.array(draws), axis=0)

    # 3. grey factor from the training half
    irtf = bpc.bps.Library.build("irtf", synphot.irtf_library())
    dmag = []
    bands = {}
    for row in train.filter(pl.col("cat_F146").is_finite()).iter_rows(named=True):
        sca, w = row["sca"], np.asarray(row["wavelength"])
        bands.setdefault(sca, synphot.roman_bandpass("F146", sca=sca))
        fac = (
            np.interp(w, GRID, k0, left=np.nan, right=np.nan)
            * np.interp(w, GRID, aperture[sca], left=np.nan, right=np.nan)
            * model.factor(w, when[row["exposure"]], sca)
        )
        res = bpc.refit(row, np.where(np.isfinite(fac), fac, np.nan), irtf, bands[sca])
        dmag.append(res["syn_F146"] - row["cat_F146"])
    dmag = np.asarray(dmag, dtype=float)
    delta = float(np.median(dmag[np.isfinite(dmag)]))
    grey = float(10 ** (-0.4 * delta))

    # 4. leave-one-block-out residual per detector
    test = loo_test(model, path, rep_all, aperture, k0, blocks, mjd)
    med = test.group_by("sca").agg(pl.col("rms_drift", "rms_common").median())
    residual = {
        int(r["sca"]): (float(r["rms_drift"]), float(r["rms_common"])) for r in med.iter_rows(named=True)
    }

    v1 = EmpiricalCalibration.read(OUT / "prism_calibration_1042.yaml")
    v2 = PrismSensitivity(
        wavelength=GRID,
        shape=k0,
        shape_sigma=k0_sigma,
        aperture=aperture,
        grey=grey,
        ripple=model,
        epochs=expo["mjd"].to_numpy(),
        residual=residual,
    )
    # how far version 1's K is from the version 2 time average of each detector
    v1_vs_v2 = {
        sca: float(np.sqrt(np.nanmean(((k / (k0 * v2.ripple_factor(GRID, sca)))[bpr.INNER] - 1) ** 2)))
        for sca in range(1, 19)
    }
    v2.provenance = {
        "inputs": [
            "prism_repeats_1042.parquet, prism_repeats_others_1042.parquet (offset applied, IRTF chi2nu < 3)",
            "prism_aperture_1042.parquet (reference exposure), prism_calibration_exposures_1042.parquet",
        ],
        "split": (
            f"star id hash (seed {SEED}) % 2; training half of detectors 1, 7, 9, 16, 18: "
            f"{train.height} spectra"
        ),
        "iterations": len(history) - 1,
        "last_change_K0": round(change, 6),
        "ripple_mean_over_training_1_to_1p6um": {
            "rms": round(float(np.sqrt(np.nanmean((ripple_mean[inner] - 1) ** 2))), 5),
            "max": round(float(np.nanmax(np.abs(ripple_mean[inner] - 1))), 5),
        },
        "K0_minus_K_v1_max": round(float(np.nanmax(np.abs(k0 - k)[bpr.INNER])), 5),
        "K_v1_vs_v2_time_average_rms": {int(s): round(v, 5) for s, v in v1_vs_v2.items()},
        "training_dF146_mag_before_grey": round(delta, 4),
        "leave_one_block_out": {
            "detector_blocks": test.height,
            "median_rms_K": round(float(test["rms_K"].median()), 5),
            "median_rms_common": round(float(test["rms_common"].median()), 5),
            "median_rms_per_detector": round(float(test["rms_drift"].median()), 5),
            "median_noise_floor": round(float(test["noise_floor"].median()), 5),
        },
        "residual_rms_note": "segment 0: median leave-one-block-out rms of the per-detector model; segment 1 "
        "(one block, not predictable): the common model's median rms on segment 0, as a proxy",
    }

    # 5. validation on the held-out halves
    held = rep_all.filter(pl.col("test"))
    val = pl.DataFrame(validate(held, v1, v2, when, irtf)).sort("setting", "set", "exposure", "sca", "id")
    summary = (
        val.with_columns(d=pl.col("syn_F146") - pl.col("cat_F146"))
        .group_by("set", "setting")
        .agg(pl.col("chi2nu").median(), pl.col("d").median().alias("median_dF146"), pl.len().alias("n"))
        .sort("set", "setting")
    )
    v2.provenance["validation"] = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        for r in summary.iter_rows(named=True)
    ]

    # products
    v2.write(OUT / "prism_sensitivity_1042_v2.yaml", blocks)
    pl.DataFrame(
        {"wavelength": GRID, "K_v1": k, "K0": k0, "K0_sigma": k0_sigma, "ripple_mean_training": ripple_mean}
        | {f"K0_iter{i}": h for i, h in enumerate(history)}
    ).write_parquet(OUT / "prism_sensitivity_v2_curves_1042.parquet")
    val.write_parquet(OUT / "prism_sensitivity_v2_validation_1042.parquet")
    test.write_parquet(OUT / "prism_sensitivity_v2_test_1042.parquet")
    if FOLDERS.exists():
        shutil.rmtree(FOLDERS)
    v2.write_disperser_dir(FOLDERS / "mean")
    for b, t in zip(blocks, mjd, strict=True):
        v2.write_disperser_dir(FOLDERS / b, mjd=float(t))
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "prism_sensitivity_1042_v2.yaml", DOWNLOADS / "prism_sensitivity_1042_v2.yaml")
    files = sorted(FOLDERS.rglob("*"))
    files = [f for f in files if f.is_file()]
    bundle_rel = [f.relative_to(FOLDERS.parent) for f in files]
    _bundle(files, bundle_rel, DOWNLOADS / f"{FOLDERS.name}.tar.gz")
    print(summary)
    print(
        f"iterations {len(history) - 1}, last change {change:.2e}; G = {grey:.4f}; "
        f"K0-K max {v2.provenance['K0_minus_K_v1_max']}"
    )


def _bundle(files, arcnames, path) -> None:
    """Reproducible ``.tar.gz`` (sorted members, fixed times and owners, no gzip timestamp)."""
    import gzip
    import io
    import tarfile

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for f, a in sorted(zip(files, arcnames, strict=True), key=lambda x: str(x[1])):
            info = tar.gettarinfo(str(f), arcname=str(a))
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(f, "rb") as fh:
                tar.addfile(info, fh)
    with open(path, "wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw.getvalue())


if __name__ == "__main__":
    main()
