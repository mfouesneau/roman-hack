r"""Measure the time-dependent ripple of the prism sensitivity shape and test it as a calibration.

The shape correction $K(\lambda)$ of ``scripts/build_prism_calibration.py`` is the median over all observing
blocks. Each block's own curve differs from it by a ripple, sinusoidal in wavenumber,

$$\frac{K_b(\lambda)}{K(\lambda)} \simeq 1 + A_b\cos\left(\frac{2\pi D}{\lambda} + \phi_b\right),$$

with one path difference $D$ for all blocks and an amplitude $A_b$ and phase $\phi_b$ that change with time
(:func:`roman_hack.calibration.ripple`).

1. $D$: grid search over the training-star curves of the 9 blocks (``train_block_<id>``).
2. $A_b$, $\phi_b$ per block from its training stars; phases unwrapped in time order.
3. Prediction test: for each block, $A$ and $\phi$ interpolated in time from the other 8 blocks
   (:func:`roman_hack.calibration.interpolate_ripple`, linear extrapolation for the first and last block),
   applied to the block's held-out stars already divided by $K$; compared with $K$ alone and with the
   block's own training-star ripple.
4. Diagnostics: $A$, $\phi$ per block and detector (detectors 1, 7, 9, 16, 18; all stars) and per exposure of
   detector 1 (exposures with at least 40 stars), joined with the per-exposure flux term and the number of
   pointings of the pass.
5. Every detector (1 to 18, adding ``prism_repeats_others_1042.parquet``): $A$ and $\phi$ per detector and
   block, and a per-detector model on the blocks before the first ice removal,
   $A_d(t) = s_d A(t)$ and $\phi_d(t) = \phi(t) + c_d + r_d (t - t_0)$, with $A(t)$, $\phi(t)$ the common
   ripple. Tested by leaving one block out: each block's departure from the detector's own mean over the
   blocks is compared with the model's departure, for $K$ alone, the common ripple, the common ripple with
   $s_d$ and $c_d$, and with $s_d$, $c_d$ and $r_d$ (all fitted to the other blocks). The noise floor is the
   departure scatter expected from the stars alone (two random halves of the stars).

Inputs (``products/roman_disperser/``): ``prism_calibration_curves_1042.parquet``,
``prism_calibration_exposures_1042.parquet``, ``prism_repeats_1042.parquet``,
``prism_repeats_others_1042.parquet``, ``prism_aperture_1042.parquet`` and ``prism_stability_1042.parquet``.
Writes ``prism_ripple_1042.yaml`` (parameters per block and per detector, for use with the empirical
sensitivity; copied to ``docs/data/roman_disperser/`` for download) and
``prism_ripple_{blocks,detectors,exposures,all_detectors,detector_test}_1042.parquet``. Deterministic.
Run with ``uv run python scripts/build_prism_ripple.py`` after ``build_prism_calibration.py``.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_calibration as bpc  # noqa: E402

from roman_hack.calibration import (  # noqa: E402
    RIPPLE_BAND,
    fit_ripple,
    fit_ripple_path,
    interpolate_ripple,
    normalise,
    ripple,
)

OUT = bpc.bps.OUT
GRID = bpc.GRID
PATHS = np.round(np.arange(1.5, 4.0001, 0.01), 2)  # µm, trial path differences
INNER = (GRID > 0.85) & (GRID < 1.72)  # µm, range of the residual rms (as in build_prism_calibration)
DETECTORS = (1, 7, 9, 16, 18)
MIN_STARS = 40  # per-exposure curves need at least this many spectra
MIN_DETECTOR_STARS = 15  # per detector and block (step 5)
# Removals of the ice film from the WFI focal plane that fall inside the observations. STScI, "Commissioning
# Data Considerations" (Roman documentation, 8 Dec 2026): a dryout started on 2026-11-20. The same page
# reports periodic decontaminations during commissioning without dates; none can be placed here.
ICE_REMOVALS_MJD = (61364.0,)  # 2026-11-20


def segments(mjd: np.ndarray) -> np.ndarray:
    """Index of the ice-accumulation period of each time: the number of known ice removals before it."""
    return np.searchsorted(np.asarray(ICE_REMOVALS_MJD), np.asarray(mjd), side="right")


def unwrap_by_segment(phase: np.ndarray, segment: np.ndarray) -> np.ndarray:
    """Unwrap phases (time-ordered) within each segment only; a removal of the ice may reset the phase."""
    out = np.asarray(phase, dtype=float).copy()
    for seg in np.unique(segment):
        sel = segment == seg
        out[sel] = np.unwrap(out[sel])
    return out


def rms(curve: np.ndarray) -> float:
    """Rms about 1 over ``INNER`` of a curve normalised over 1.0 to 1.6 µm."""
    c = normalise(GRID, curve)
    return float(np.sqrt(np.nanmean((c[INNER] - 1) ** 2)))


def wrap(phase):
    r"""Wrap angles to $(-\pi, \pi]$ (radians)."""
    return np.angle(np.exp(1j * np.asarray(phase)))


def detector_parameters(blocks, day, amp_d, phase_d, amp_c, phase_c) -> tuple[float, float, float]:
    """Amplitude scale, phase offset (rad) and drift (rad/day) of one detector against the common ripple.

    Parameters
    ----------
    blocks : sequence of str
        Blocks to fit (one segment).
    day : dict of str to float
        Time of each block (days).
    amp_d, phase_d : dict of str to float
        The detector's amplitude and phase (rad) per block.
    amp_c, phase_c : dict of str to float
        The common amplitude and phase (rad) per block.

    Returns
    -------
    scale : float
        Median of $A_d / A$.
    offset : float
        $c_d$, radians, the phase difference at $t = 0$ of ``day``.
    drift : float
        $r_d$, radians per day.

    """
    dphi = np.unwrap([wrap(phase_d[b] - phase_c[b]) for b in blocks])
    drift, offset = np.polyfit([day[b] for b in blocks], dphi, 1)
    return float(np.median([amp_d[b] / amp_c[b] for b in blocks])), float(wrap(offset)), float(drift)


def all_detectors(rep, aperture, k, path, table, seed: int = 1):
    """Ripple per detector and block for detectors 1 to 18, and the leave-one-block-out test (step 5)."""
    seg0 = table.filter(pl.col("segment") == 0)
    pre = seg0["block"].to_list()
    day = dict(zip(pre, seg0["day"], strict=True))
    amp_c = dict(zip(pre, seg0["amplitude"], strict=True))
    ph_c = dict(zip(pre, np.radians(seg0["phase_deg"]), strict=True))
    amp_p = dict(zip(pre, seg0["amplitude_predicted"], strict=True))
    ph_p = dict(zip(pre, np.radians(seg0["phase_predicted_deg"]), strict=True))
    fit_rows, test_rows, params = [], [], {}
    for sca in range(1, 19):
        curves, noise = {}, {}
        for b in table["block"]:
            g = rep.filter((pl.col("sca") == sca) & (pl.col("block") == b))
            if g.height < MIN_DETECTOR_STARS:
                continue
            curves[b] = bpc.shape_curve(g, aperture, "irtf_flux") / k
            a, p, v = fit_ripple(GRID, curves[b], path)
            fit_rows.append(
                {"sca": sca, "block": b, "n": g.height, "amplitude": a, "phase": p, "explained": v}
            )
            half = g.with_columns(h=pl.col("id").hash(seed=seed) % 2)
            c1, c2 = (bpc.shape_curve(half.filter(pl.col("h") == h), aperture, "irtf_flux") for h in (0, 1))
            noise[b] = rms(c1 / c2) / 2  # scatter of one full-sample curve
        have = [b for b in pre if b in curves]
        if len(have) < 4:
            continue
        sub = [r for r in fit_rows if r["sca"] == sca]
        amp_d = {r["block"]: r["amplitude"] for r in sub}
        ph_d = {r["block"]: r["phase"] for r in sub}
        params[sca] = detector_parameters(have, day, amp_d, ph_d, amp_c, ph_c)
        stack = np.array([curves[b] for b in have])
        covered = np.isfinite(stack).any(axis=0)  # grid points outside every block's coverage stay NaN
        mean = np.full(GRID.size, np.nan)
        mean[covered] = np.nanmean(stack[:, covered], axis=0)

        def departure(amp, phase, b, have=have):
            m = {x: ripple(GRID, amp(x), phase(x), path) for x in have}
            return m[b] / np.mean(list(m.values()), axis=0)

        for b in have:
            others = [x for x in have if x != b]
            s, c, r = detector_parameters(others, day, amp_d, ph_d, amp_c, ph_c)
            dep = curves[b] / mean
            o = float(np.angle(np.mean([np.exp(1j * (ph_d[y] - ph_c[y])) for y in others])))
            models = {
                "common": departure(lambda x: amp_p[x], lambda x: ph_p[x], b),
                "offset": departure(lambda x, s=s: s * amp_p[x], lambda x, o=o: ph_p[x] + o, b),
                "drift": departure(
                    lambda x, s=s: s * amp_p[x], lambda x, c=c, r=r: ph_p[x] + c + r * day[x], b
                ),
            }
            test_rows.append(
                {
                    "sca": sca,
                    "block": b,
                    "day": day[b],
                    "rms_K": rms(dep),
                    **{f"rms_{name}": rms(dep / m) for name, m in models.items()},
                    "noise_floor": noise[b] * float(np.sqrt(1 + 1 / len(have))),
                }
            )
    fits = pl.DataFrame(fit_rows).with_columns(phase_deg=pl.col("phase").degrees()).drop("phase")
    return fits, pl.DataFrame(test_rows), params


def main() -> None:
    """Fit the ripple per block, test it on held-out stars, and write the products."""
    curves = pl.read_parquet(OUT / "prism_calibration_curves_1042.parquet")
    k = curves["train"].to_numpy()
    expo = pl.read_parquet(OUT / "prism_calibration_exposures_1042.parquet")
    times = expo.group_by("block").agg(pl.col("mjd").mean()).sort("mjd")
    blocks = times["block"].to_list()
    mjd = times["mjd"].to_numpy()
    t0 = float(mjd.min())

    # 1-2. path difference and per-block ripple from the training stars
    train = [curves[f"train_block_{b}"].to_numpy() / k for b in blocks]
    path = fit_ripple_path(GRID, train, PATHS)
    fits = np.array([fit_ripple(GRID, r, path) for r in train])
    seg = segments(mjd)
    amp, phase, explained = fits[:, 0], unwrap_by_segment(fits[:, 1], seg), fits[:, 2]

    # 3. prediction test on the held-out stars of each block
    rows = []
    for i, b in enumerate(blocks):
        held = curves[f"heldout_all blocks_{b}"].to_numpy()  # held-out stars / K
        # predict only from blocks of the same ice-accumulation period (at least two needed)
        others = [j for j in range(len(blocks)) if j != i and seg[j] == seg[i]]
        predictable = len(others) >= 2
        a_p, p_p = (
            interpolate_ripple(mjd[i], mjd[others], amp[others], phase[others])
            if predictable
            else (np.nan, np.nan)
        )
        rows.append(
            {
                "block": b,
                "mjd": float(mjd[i]),
                "day": float(mjd[i] - t0),
                "amplitude": float(amp[i]),
                "phase_deg": float(np.degrees(phase[i])),
                "explained": float(explained[i]),
                "amplitude_predicted": a_p,
                "phase_predicted_deg": float(np.degrees(p_p)),
                "segment": int(seg[i]),
                "predictable": predictable,
                "extrapolated": predictable and not (min(mjd[others]) < mjd[i] < max(mjd[others])),
                "rms_K": rms(held),
                "rms_ripple_same": rms(held / ripple(GRID, amp[i], phase[i], path)),
                "rms_ripple_predicted": rms(held / ripple(GRID, a_p, p_p, path)) if predictable else np.nan,
            }
        )
    table = pl.DataFrame(rows)
    table.write_parquet(OUT / "prism_ripple_blocks_1042.parquet")

    # 4. diagnostics per detector and per exposure, from all repeat spectra with a good fit
    cog = pl.read_parquet(OUT / "prism_aperture_1042.parquet").filter(pl.col("exposure") == bpc.bps.EXPOSURE)
    aperture = bpc.aperture_curves(cog)
    rep = (
        pl.read_parquet(OUT / "prism_repeats_1042.parquet")
        .filter(pl.col("offset") & (pl.col("irtf_chi2nu") < 3))
        .with_columns(block=pl.col("exposure").str.slice(0, 11))
    )
    det_rows = []
    for sca in DETECTORS:
        ph = []
        for b in blocks:
            g = rep.filter((pl.col("sca") == sca) & (pl.col("block") == b))
            a, p, v = fit_ripple(GRID, bpc.shape_curve(g, aperture, "irtf_flux") / k, path)
            det_rows.append({"sca": sca, "block": b, "n": g.height, "amplitude": a, "explained": v})
            ph.append(p)
        for row, p in zip(det_rows[-len(blocks) :], unwrap_by_segment(np.array(ph), seg), strict=True):
            row["phase_deg"] = float(np.degrees(p))
    pl.DataFrame(det_rows).join(table.select("block", "day"), on="block").write_parquet(
        OUT / "prism_ripple_detectors_1042.parquet"
    )

    pointings = (
        pl.read_parquet(OUT / "prism_stability_1042.parquet")
        .filter(pl.col("sca") == 1)
        .with_columns(block=pl.col("exposure").str.slice(0, 11))
        .group_by("block")
        .agg(pl.col("pointing").n_unique().alias("n_pointings"))
    )
    exp_rows = []
    one = rep.filter(pl.col("sca") == 1)
    for (exposure,), g in one.group_by("exposure", maintain_order=True):
        if g.height < MIN_STARS:
            continue
        a, p, v = fit_ripple(GRID, bpc.shape_curve(g, aperture, "irtf_flux") / k, path)
        exp_rows.append({"exposure": exposure, "n": g.height, "amplitude": a, "phase_deg": np.degrees(p)})
    exposures = (
        expo.join(pl.DataFrame(exp_rows), on="exposure", how="left")
        .join(pointings, on="block", how="left")
        .with_columns(day=pl.col("mjd") - t0, pass_type=pl.col("block").str.slice(8, 3))
        .sort("mjd")
    )
    exposures.write_parquet(OUT / "prism_ripple_exposures_1042.parquet")

    # 5. every detector: per-detector parameters and the leave-one-block-out test
    rep_all = pl.concat(
        [
            rep,
            pl.read_parquet(OUT / "prism_repeats_others_1042.parquet")
            .filter(pl.col("offset") & (pl.col("irtf_chi2nu") < 3))
            .with_columns(block=pl.col("exposure").str.slice(0, 11)),
        ],
        how="diagonal_relaxed",
    )
    fits_all, det_test, det_params = all_detectors(rep_all, aperture, k, path, table)
    fits_all.join(table.select("block", "day", "segment"), on="block").sort("sca", "day").write_parquet(
        OUT / "prism_ripple_all_detectors_1042.parquet"
    )
    det_test.write_parquet(OUT / "prism_ripple_detector_test_1042.parquet")

    record = {
        "prism_sensitivity_ripple": {
            "description": (
                "Time-dependent ripple of the prism sensitivity shape, relative to the shape correction K of "
                "prism_calibration_1042.yaml: K_t(lambda) = K(lambda) * (1 + A cos(2 pi D / lambda + phi)), "
                "renormalised to a mean of 1 over 1.0-1.6 um. Interpolate A and phi (unwrapped) linearly in "
                "MJD between blocks of the same segment (roman_hack.calibration.interpolate_ripple), never "
                "across a removal of the ice; measured on detectors 1, 7, 9, 16, 18 together, whose phases "
                "advance at different rates. Undated decontaminations may also reset the ripple."
            ),
            "path_difference_um": float(path),
            "fit_band_um": list(RIPPLE_BAND),
            "ice_removals": [
                {
                    "mjd": m,
                    "event": "WFI dryout starts (2026-11-20)",
                    "source": "https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/"
                    "commissioning-data-considerations",
                }
                for m in ICE_REMOVALS_MJD
            ],
            "blocks": [
                {
                    "block": r["block"],
                    "mjd": round(r["mjd"], 5),
                    "segment": r["segment"],
                    "amplitude": round(r["amplitude"], 5),
                    "phase_rad": round(float(np.radians(r["phase_deg"])), 4),
                }
                for r in rows
            ],
            "validation": {
                "blocks_predictable": int(table["predictable"].sum()),
                "median_rms_heldout_K_predictable": round(
                    float(table.filter(pl.col("predictable"))["rms_K"].median()), 5
                ),
                "median_rms_heldout_K": round(float(table["rms_K"].median()), 5),
                "median_rms_heldout_ripple_interpolated": round(
                    float(table.filter(pl.col("predictable"))["rms_ripple_predicted"].median()), 5
                ),
                "median_rms_heldout_ripple_same_block": round(float(table["rms_ripple_same"].median()), 5),
            },
            "detectors": {
                "description": (
                    "Per-detector model on segment 0: A_d(t) = scale * A(t), "
                    "phi_d(t) = phi(t) + offset_rad + drift_rad_per_day * (MJD - reference_mjd), with A(t), "
                    "phi(t) interpolated from the blocks above. Fitted to all stars of each detector (1-18)."
                ),
                "reference_mjd": round(t0, 5),
                "parameters": [
                    {
                        "sca": sca,
                        "scale": round(p[0], 4),
                        "offset_rad": round(p[1], 4),
                        "drift_rad_per_day": round(p[2], 5),
                    }
                    for sca, p in det_params.items()
                ],
                "validation": {
                    "detector_blocks": det_test.height,
                    **{
                        f"median_rms_{c}": round(float(det_test[f"rms_{c}"].median()), 5)
                        for c in ("K", "common", "offset", "drift")
                    },
                    "median_noise_floor": round(float(det_test["noise_floor"].median()), 5),
                },
            },
            "code": "scripts/build_prism_ripple.py",
        }
    }
    path_yaml = OUT / "prism_ripple_1042.yaml"
    with open(path_yaml, "w") as fh:
        yaml.safe_dump(record, fh, sort_keys=False, allow_unicode=True)
    downloads = bpc.bps.PROJECT_ROOT / "docs" / "data" / "roman_disperser"
    downloads.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path_yaml, downloads / path_yaml.name)

    print(f"D = {path:.2f} um")
    print(record["prism_sensitivity_ripple"]["detectors"]["validation"])
    print(
        table.select(
            "block", "day", "amplitude", "phase_deg", "rms_K", "rms_ripple_same", "rms_ripple_predicted"
        )
    )
    # check: rms with K alone reproduces the block test of build_prism_calibration
    ref = pl.read_parquet(OUT / "prism_calibration_blocks_1042.parquet").join(table, on="block")
    print("max |rms_K - rms_all blocks| =", float((ref["rms_K"] - ref["rms_all blocks"]).abs().max()))


if __name__ == "__main__":
    main()
