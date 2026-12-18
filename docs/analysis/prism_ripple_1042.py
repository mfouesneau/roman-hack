import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import yaml

    from roman_hack.calibration import (
        EmpiricalCalibration,
        block_departures,
        fit_ripple,
        fit_ripple_path,
        normalise,
        ripple,
    )
    from roman_hack.paths import PROJECT_ROOT
    from roman_hack.references import cite, citet, reference_list

    BLUE, ORANGE, GREEN, MUTED, GREY = "#257de0", "#f47230", "#2e9e5b", "#6b6b70", "#9a9aa0"
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.edgecolor": MUTED,
            "axes.grid": True,
            "grid.color": "#e3e3e6",
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    PRODUCTS = PROJECT_ROOT / "products" / "roman_disperser"
    # schematic water-ice bands in the prism range: centre (µm), width (µm), relative depth (illustrative)
    ICE_BANDS = ((1.04, 0.03, 0.04), (1.25, 0.04, 0.08), (1.50, 0.08, 1.0), (1.65, 0.02, 0.4))
    return (
        EmpiricalCalibration,
        ICE_BANDS,
        block_departures,
        BLUE,
        GREEN,
        GREY,
        MUTED,
        ORANGE,
        PRODUCTS,
        fit_ripple,
        fit_ripple_path,
        mo,
        normalise,
        np,
        pl,
        plt,
        reference_list,
        ripple,
        cite,
        citet,
        yaml,
    )


@app.cell(hide_code=True)
def _(ICE_BANDS, PRODUCTS, fit_ripple_path, normalise, np, pl, ripple, yaml):
    curves = pl.read_parquet(PRODUCTS / "prism_calibration_curves_1042.parquet")
    blocks = pl.read_parquet(PRODUCTS / "prism_ripple_blocks_1042.parquet")
    dets = pl.read_parquet(PRODUCTS / "prism_ripple_detectors_1042.parquet")
    expos = pl.read_parquet(PRODUCTS / "prism_ripple_exposures_1042.parquet")
    with open(PRODUCTS / "prism_ripple_1042.yaml") as _fh:
        record = yaml.safe_load(_fh)["prism_sensitivity_ripple"]
    lam = curves["wavelength"].to_numpy()
    K = curves["train"].to_numpy()
    D = record["path_difference_um"]
    block_ids = blocks["block"].to_list()

    # path difference fitted to each block alone, to test whether the period changes with time
    _paths = np.round(np.arange(1.5, 4.0001, 0.01), 2)
    D_single = [fit_ripple_path(lam, [curves[f"train_block_{b}"].to_numpy() / K], _paths) for b in block_ids]

    _within = (
        expos.filter(pl.col("phase_deg").is_not_null())
        .group_by("block")
        .agg(pl.col("phase_deg").std().alias("sd"), pl.len().alias("n"))
        .filter(pl.col("n") > 1)
    )
    _bsd = (
        expos.with_columns(w=pl.col("b") - pl.col("b").mean().over("block"))
        .group_by("pass_type")
        .agg((100 * pl.col("w").std()).alias("sd"), pl.len().alias("n"))
        .sort("pass_type")
    )
    # direct tests of the other expected signatures on the same curves (fraction of variance explained)
    _band = (lam > 0.85) & (lam < 1.72)
    _dK = np.gradient(K, lam) / K

    def _explained(y, cols):
        ok = _band & np.isfinite(y)
        X = np.c_[[c[ok] for c in cols] + [np.ones(ok.sum())]].T
        yy = y[ok] / y[ok].mean() - 1
        res = yy - X @ np.linalg.lstsq(X, yy, rcond=None)[0]
        return 1 - (res**2).sum() / ((yy - yy.mean()) ** 2).sum()

    _ice = sum(dep * np.exp(-0.5 * ((lam - c) / w) ** 2) for c, w, dep in ICE_BANDS)
    _ratios = [curves[f"train_block_{b}"].to_numpy() / K for b in block_ids]
    explained_shift = [_explained(y, [_dK, (lam - 1.3) * _dK]) for y in _ratios]
    explained_ice = [_explained(y, [_ice]) for y in _ratios]

    # out of sample: the ripple fitted to the training stars of a block, applied without refitting to the
    # held-out stars of the same block (their median ratio, divided by K, normalised)
    def _explained_heldout(r):
        h = normalise(lam, curves[f"heldout_all blocks_{r['block']}"].to_numpy())
        m = normalise(lam, ripple(lam, r["amplitude"], np.radians(r["phase_deg"]), D))
        ok = _band & np.isfinite(h)
        return 1 - np.sum((h[ok] - m[ok]) ** 2) / np.sum((h[ok] - 1) ** 2)

    explained_H = [_explained_heldout(r) for r in blocks.iter_rows(named=True)]

    # flux term: within-block correlations and the pointing pattern
    _w = expos.with_columns(
        [
            (pl.col(c) - pl.col(c).mean().over("block")).alias(c)
            for c in ("b", "sky", "aperture", "jitter_major")
        ]
    ).with_columns(seq=pl.int_range(pl.len()).over("block").cast(pl.Float64))
    corr_b = {c: float(np.corrcoef(_w["b"], _w[c])[0, 1]) for c in ("sky", "aperture", "jitter_major", "seq")}
    # extent of the pointing pattern of each pass: largest separation between two exposures of a block (deg)
    _pt = (
        pl.read_parquet(PRODUCTS / "prism_stability_1042.parquet")
        .filter(pl.col("sca") == 1)
        .group_by("exposure")
        .agg(pl.col("ra_ref", "dec_ref", "block").first())
    )
    spans = {}
    for (_blk,), _g in _pt.group_by("block"):
        _y = _g["dec_ref"].to_numpy()
        _x = (_g["ra_ref"].to_numpy() - np.median(_g["ra_ref"].to_numpy())) * np.cos(
            np.radians(np.median(_y))
        )
        _sep = float(np.hypot(_x[:, None] - _x[None, :], _y[:, None] - _y[None, :]).max())
        spans[_blk[8:11]] = max(spans.get(_blk[8:11], 0.0), _sep)
    _b = expos["b"].to_numpy()
    b_nmad = 100 * 1.4826 * float(np.median(np.abs(_b - np.median(_b))))
    # the ice-accumulation periods: a dryout of the WFI started on 2026-11-20 (STScI 2026b), between the last two
    # blocks; parameters are compared and interpolated within a period only
    _seg0 = blocks.filter(pl.col("segment") == 0)
    _after = blocks.filter(pl.col("segment") > 0)
    _pred = blocks.filter(pl.col("predictable"))
    _t0 = float(blocks["mjd"][0] - blocks["day"][0])
    _d_first = dets.filter(pl.col("block") == block_ids[0])
    _d_after = dets.filter(pl.col("block") == block_ids[-1])
    # water-ice absorption at the 1.5 µm band peak: k = 5.53e-4 at 1.493 µm (Warren & Brandt 2008 table, ice Ih);
    # absorbed fraction of a film of thickness d at normal incidence ~ 4 pi k d / lambda
    _k15, _l15 = 5.53e-4, 1.493
    nums = {
        "D": D,
        "D_single": (min(D_single), max(D_single)),
        "explained": (float(blocks["explained"].min()), float(blocks["explained"].max())),
        "explained_H": (float(min(explained_H)), float(max(explained_H))),
        "amp": (100 * float(blocks["amplitude"].min()), 100 * float(blocks["amplitude"].max())),
        "phase": (float(_seg0["phase_deg"][0]), float(_seg0["phase_deg"][-1])),
        "seg0_days": float(_seg0["day"][-1] - _seg0["day"][0]),
        "seg0_last": _seg0["block"][-1],
        "dryout_day": float(record["ice_removals"][0]["mjd"] - _t0),
        "phase_after": float(_after["phase_deg"][0]),
        "amp_after": 100 * float(_after["amplitude"][0]),
        "amp0": (100 * float(_seg0["amplitude"].min()), 100 * float(_seg0["amplitude"].max())),
        "det_first": (float(_d_first["phase_deg"].min()), float(_d_first["phase_deg"].max())),
        "det_after": (float(_d_after["phase_deg"].min()), float(_d_after["phase_deg"].max())),
        "ice_abs_300nm": 100 * 4 * np.pi * _k15 * 0.3 / _l15,
        "ice_abs_1um": 100 * 4 * np.pi * _k15 * 1.0 / _l15,
        "within_sd": float(_within["sd"].median()),
        "rms_K": 100 * float(_pred["rms_K"].median()),
        "rms_pred": 100 * float(_pred["rms_ripple_predicted"].median()),
        "rms_same": 100 * float(_pred["rms_ripple_same"].median()),
        "n_pred": _pred.height,
        "n_better": int((_pred["rms_ripple_predicted"] < _pred["rms_K"]).sum()),
        "extrap": [b[-5:] for b in _pred.filter(pl.col("extrapolated"))["block"]],
        "after_block": _after["block"][0][-5:],
        "rms_after_K": 100 * float(_after["rms_K"][0]),
        "gap": float(blocks["day"][-1] - blocks["day"][-2]),
        "bsd": {
            r["pass_type"]: (r["sd"], r["n"], 3600 * spans[r["pass_type"]])
            for r in _bsd.iter_rows(named=True)
        },
        # change of D a single growing layer would need to move the crests by the measured phase drift at 1.2 µm
        "dD_needed": (float(_seg0["phase_deg"][-1] - _seg0["phase_deg"][0]) / 360) * 1.2,
        "ex_shift": (min(explained_shift), max(explained_shift)),
        "ex_ice": (min(explained_ice), max(explained_ice)),
        "corr_b": corr_b,
        "span_001": spans["001"],
        "b_nmad": b_nmad,
    }
    return D, D_single, K, block_ids, blocks, curves, dets, expos, lam, nums, record


@app.cell(hide_code=True)
def _(PRODUCTS, np, pl, record):
    # every detector (step 5 of scripts/build_prism_ripple.py): ripple per detector and block, and the
    # leave-one-block-out test of the common and per-detector models
    from roman_hack import prism as _prism
    from roman_hack import prism_correction as _pc

    alld = pl.read_parquet(PRODUCTS / "prism_ripple_all_detectors_1042.parquet")
    dtest = pl.read_parquet(PRODUCTS / "prism_ripple_detector_test_1042.parquet").with_columns(
        pass_type=pl.col("block").str.slice(8, 3)
    )
    dpar = pl.DataFrame(record["detectors"]["parameters"]).with_columns(
        offset_deg=pl.col("offset_rad").degrees(), drift_deg=pl.col("drift_rad_per_day").degrees()
    )
    _cfg = _pc.load_config(_prism.prism_model_path())
    fpa_geom = {s: _pc.DetectorGeometry.from_config(_cfg, s) for s in range(1, 19)}
    pixel_to_fpa = _pc.pixel_to_fpa
    FIVE = (1, 7, 9, 16, 18)
    _cols = ("rms_K", "rms_common", "rms_offset", "rms_drift", "noise_floor")
    _new = dtest.filter(~pl.col("sca").is_in(FIVE))
    _pass = dtest.group_by("pass_type").agg(*(pl.col(c).median() for c in _cols))
    alln = {
        "n": dtest.height,
        "n_new": _new.height,
        "all": {c: 100 * float(dtest[c].median()) for c in _cols},
        "new": {c: 100 * float(_new[c].median()) for c in _cols},
        "common_better_new": int((_new["rms_common"] < _new["rms_K"]).sum()),
        "drift_better": int((dtest["rms_drift"] < dtest["rms_K"]).sum()),
        "drift_vs_common": int((dtest["rms_drift"] < dtest["rms_common"]).sum()),
        "offset": (float(dpar["offset_deg"].min()), float(dpar["offset_deg"].max())),
        "drift": (float(dpar["drift_deg"].min()), float(dpar["drift_deg"].max())),
        "scale": (float(dpar["scale"].min()), float(dpar["scale"].max())),
        "drift1": float(dpar.filter(pl.col("sca") == 1)["drift_deg"][0]),
        "pass": {r["pass_type"]: {c: 100 * r[c] for c in _cols} for r in _pass.iter_rows(named=True)},
        "stars_new": int(alld.filter(~pl.col("sca").is_in(FIVE) & (pl.col("segment") == 0))["n"].median()),
    }
    # phase residual about each detector's linear track, by type of pass
    _b = pl.DataFrame(record["blocks"]).select("block", pl.col("phase_rad").alias("pc"))
    _res = (
        alld.filter(pl.col("segment") == 0)
        .join(_b, on="block")
        .join(dpar, on="sca")
        .with_columns(
            r=np.degrees(1)
            * (
                (
                    pl.col("phase_deg").radians()
                    - pl.col("pc")
                    - pl.col("offset_rad")
                    - pl.col("drift_rad_per_day") * pl.col("day")
                    + np.pi
                )
                % (2 * np.pi)
                - np.pi
            ),
            pass_type=pl.col("block").str.slice(8, 3),
        )
        .group_by("pass_type")
        .agg(pl.col("r").std())
    )
    alln["phase_sd"] = dict(zip(_res["pass_type"], _res["r"], strict=True))
    return FIVE, alld, alln, dpar, dtest, fpa_geom, pixel_to_fpa


@app.cell(hide_code=True)
def _(alln, cite, mo, nums):
    _n = nums
    mo.md(rf"""
    # A time-dependent prism sensitivity: a drifting ripple

    /// admonition | BLUF / TL;DR
        type: abstract

    - **The change of the prism sensitivity shape between observing blocks is a ripple.** Each block's shape
      correction $K_b$, divided by the time-averaged one $K$, is a sinusoid in $1/\lambda$ with one period for
      all blocks ($D = {_n["D"]:.2f}$ µm), which explains {100 * _n["explained"][0]:.0f}–{100 * _n["explained"][1]:.0f} %
      of the difference.
    - **It drifts with time.** Over the {_n["seg0_days"]:.0f} days before the WFI dryout of 20 November 2026
      its phase advances by {_n["phase"][1] - _n["phase"][0]:.0f}° (the crests move to longer wavelengths) and its
      amplitude grows from {_n["amp0"][0]:.1f} to {_n["amp0"][1]:.1f} %, at a different rate on each detector.
      The one block after the dryout is back near the starting phase.
    - **This is the signature expected from the documented ice film.** The data come from program 1042,
      designed to monitor ice building up on the WFI detectors; STScI reports a thin ice film on all detectors,
      kept below 300 nm and removed by decontaminations and dryouts. Ice on an anti-reflection-coated detector
      produces interference fringes that move as the ice grows, as seen on Euclid's NISP detectors. We
      do not attempt a quantitative model of the ice on the coating stack.
    - **It works as a calibration, within one ice-accumulation period.** Amplitude and phase interpolated in
      time from the other blocks predict the held-out stars of a block to {_n["rms_pred"]:.2f} % (median), against
      {_n["rms_K"]:.2f} % with $K$ alone. They cannot be carried across a removal of the ice. Parameters are in
      [`prism_ripple_1042.yaml`](../data/roman_disperser/prism_ripple_1042.yaml).
    - **It holds on all 18 detectors, each with its own phase.** On the 13 detectors not used to build it, the
      common ripple lowers the block-to-block departure from {alln["new"]["rms_K"]:.2f} to
      {alln["new"]["rms_common"]:.2f} % (median, block left out); a per-detector amplitude scale, phase offset
      and phase drift bring it to {alln["new"]["rms_drift"]:.2f} %, against a noise floor of
      {alln["new"]["noise_floor"]:.2f} % (Section 6.2).
    - **The per-exposure flux term follows the pointing pattern**: {_n["bsd"]["001"][0]:.1f} % scatter in the
      passes whose exposures spread over {_n["span_001"]:.1f}°, {_n["bsd"]["002"][0]:.2f} % in those with a small
      dither (less than a detector width). The Level 2 files have no flat field applied.

    The references are at the end of the page.
    ///

    ## 1. Inputs and notation

    This page continues the [empirical calibration](prism_calibration_1042.md), whose Section 5.6 found that
    the sensitivity shape changes between observing blocks.

    **The program.** The data are Roman commissioning program 1042,
    [*CAR-192 Ice Characterization – Trending WSM (Prism)*](https://www.stsci.edu/roman-program-info/program/?program=1042) ({cite("stsci2026a")}). Its abstract states that it
    "aims to monitor and characterize the ice build up on the WFI detectors using spectroscopic observations",
    by "periodic spectroscopic measurements of a set of reference stars which can be compared against the
    baseline to quantify the throughput variations introduced due to ice accumulation (if present)". A
    baseline visit takes prism exposures at 22 dithered positions, repeat visits at 4.

    **The ice.** STScI's notes on the commissioning data ([Commissioning Data Considerations](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/commissioning-data-considerations), {cite("stsci2026b")}) state that "All WFI commissioning data are affected by a thin film of ice on the detectors", whose
    thickness "increases with time since the most recent removal of ice from the WFI focal plane". Periodic
    decontaminations, which warm the focal plane, kept the ice "from exceeding a thickness of 300 nm on any
    detector" (their dates are not given). Dryouts are longer: they warm several telescope components to
    remove "a fraction of the ice from the WFI instrument enclosure". Two were made, "one at the beginning of
    commissioning" and one "starting on November 20, 2026", day {_n["dryout_day"]:.0f} of our observations,
    between the last two blocks. In imaging, "throughput changes by a few percent over the course of approximately one month", up to
    10–15 % in the bluest filters.

    Ice changes a detector's sensitivity mostly through interference, not absorption: it adds a layer to the
    anti-reflection coating of the detector, so the fraction of light that enters it oscillates with
    wavelength, and the oscillation moves as the ice grows (Figure 1a; Section 2 gives the physics). Figure 1b
    shows, ahead of Sections 3 and 4, what this page measures: a ripple whose crests move between observing
    blocks.
    """)
    return


@app.cell(hide_code=True)
def _(record):
    from roman_hack.ripple_plots import ice_figure

    fig_ice = ice_figure(record)
    fig_ice
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 1. How ice changes the sensitivity. (a) Schematic, not to scale: light reflected at the top of the
    ice film, at the interfaces of the anti-reflection coating and at the detector surface interferes, so the
    fraction of light detected oscillates with wavelength; the thicker the ice, the longer the optical path and
    the further the pattern shifts. (b) The ripple fitted to the data (Section 3), relative to the
    time-averaged sensitivity, in the first block, a middle one and the last one before the dryout (solid),
    and in the block after it (dashed). The dots follow one crest from day 0 to day 26.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _n = nums
    mo.md(rf"""
    The inputs and notation:

    - The repeat spectra of the [repeat-spectra page](prism_repeats_1042.md): stars on detectors 1, 7, 9, 16
      and 18, observed in up to 90 exposures of program 1042 over 38 days, each with an IRTF template fit.
    - An **observing block** $b$: consecutive exposures sharing the first 11 characters of their name
      (9 blocks). Every exposure has its own pointing. In the passes ending in `001` (22 exposures) the pointings
      spread over several detector widths; in those ending in `002` and `003` (4 exposures) they form a small
      dither, smaller than one detector.

    This page builds its quantities in six steps; the first five are those of the calibration page.

    1. **One spectrum.** For a spectrum $s$ (star $i$ in exposure $k$ on detector $d$), extracted with the
       pre-flight sensitivity, divide its flux $f_s$ by the aperture fraction $A_d$ and by its best-fitting
       IRTF template $T_s$, and normalise to a mean of 1 over 1.0–1.6 µm:

        $$
        r_s(\lambda) = \frac{{f_s(\lambda)}}{{A_d(\lambda)\,T_s(\lambda)}} \Big/
        \left\langle \frac{{f_s}}{{A_d\,T_s}} \right\rangle_{{1.0-1.6\,\mu\mathrm{{m}}}}.
        $$

        $r_s$ is what is left of the spectrum after the star itself is divided out: the error of the
        pre-flight sensitivity shape, plus noise and template mismatch. Figure 9 of the
        [calibration page](prism_calibration_1042.md) shows this step on one spectrum, and its Figure 11 the
        resulting $K$ (step 3) with its uncertainty.
    2. **Two halves of the stars.** The stars are split in two by a hash of their identifier: a **training**
       half $\mathcal{{T}}$ and a **held-out** half $\mathcal{{H}}$. All spectra of one star fall in the same
       half. Corrections are built from $\mathcal{{T}}$ only; $\mathcal{{H}}$ only tests them.
    3. **The time-averaged correction** $K$: the median of $r_s$ over the training spectra of **all 9
       blocks**, $K(\lambda) = \operatorname{{median}}_{{s \in \mathcal{{T}}}}\, r_s(\lambda)$ (lightly
       smoothed). This is the shape correction delivered by the calibration page.
    4. **One block's correction** $K_b$: the same median, but over the training spectra taken **during block
       $b$ only**, $K_b(\lambda) = \operatorname{{median}}_{{s \in \mathcal{{T}},\, k \in b}}\, r_s(\lambda)$.
       $K$ and $K_b$ differ only in which exposures enter the median: all of them, or one block's. If the
       instrument did not change, every $K_b$ would equal $K$ to within noise; $K_b/K$ measures how block $b$
       departs from the average. This page studies $K_b/K$.
    5. **The test.** For the held-out stars of block $b$, the median of $r_s/K$ (or of $r_s$ divided by any
       other correction) should be flat at 1; its rms about 1 between 0.85 and 1.72 µm is the "shape residual"
       of Figure 5.

    6. **The ripple** (this page): each $K_b/K$ is fitted between 0.85 and 1.72 µm with
       $R(\lambda) = 1 + A\cos(2\pi D/\lambda + \phi)$: amplitude $A$, phase $\phi$, and a path difference
       $D$ in µm common to all blocks (one period every $\Delta(1/\lambda) = 1/D$). The time-dependent
       correction of Section 6 is $K \times R$, with $A$ and $\phi$ interpolated to the date.

    **Which stars are used where.** Everything that is *fitted* ($K$, $K_b$, the ripple's $D$, $A$ and $\phi$)
    uses the training stars only. Sections 3 to 5 describe those fits, so their numbers (the fraction of $K_b/K$
    the ripple explains, the phases) are measured on the same stars they were fitted to: a best case. Every
    *test* uses the held-out stars: applied without refitting to the held-out stars of the same block, the
    ripple explains {100 * _n["explained_H"][0]:.0f}–{100 * _n["explained_H"][1]:.0f} % of their $K_b/K$
    (against {100 * _n["explained"][0]:.0f}–{100 * _n["explained"][1]:.0f} % on the training stars), and the
    calibration test of Section 6 and the star of Section 6.1 are held out too.
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _n = nums
    mo.md(rf"""
    ## 2. What to expect: signatures of a changing instrument

    Before measuring, what would each possible change between blocks do to $K_b/K$? The ratio is normalised
    over 1.0–1.6 µm, so only changes of *shape* remain. Figure 2 simulates four of them, each at three epochs
    (light to dark).

    - **(a) Grey throughput loss**, for example a deposit that scatters light equally at all wavelengths: removed
      by the normalisation. It changes the flux scale, not the shape.
    - **(b) Absorption by a deposit.** Water ice absorbs at fixed wavelengths. In the prism range its bands lie
      near 1.04, 1.25 and 1.5 µm, with a component near 1.65 µm that is strong and sharp in crystalline ice and
      weak in amorphous ice ({cite("mastrapa2008")}); a stronger band at 2.0 µm lies beyond the prism range. The
      1.5 µm complex is by far the strongest: the imaginary part of the refractive index, which sets the
      absorption (the intensity drops by a factor $e$ over a path $\lambda/4\pi k$), is $k \approx 5.5\times10^{{-4}}$ at
      1.49 µm, against $1.3\times10^{{-5}}$ at 1.25 µm and $2\times10^{{-6}}$ at 1.04 µm ({cite("warren2008")},
      crystalline ice near 266 K; amorphous ice has comparable or weaker bands, {cite("mastrapa2008")}). A film of
      thickness $d$ absorbs a fraction $\approx 4\pi k d/\lambda$: {_n["ice_abs_1um"]:.1f} % at the 1.5 µm peak
      for 1 µm of ice, {_n["ice_abs_300nm"]:.2f} % for the 300 nm that STScI allows. A thicker deposit deepens the
      dips, but they **stay at the same wavelengths**.
    - **(c) Interference in a thin transparent layer.** Light reflected at the top and at the bottom of a layer
      of thickness $d$ and refractive index $n$ interferes. At normal incidence the reflectance and transmission
      oscillate with $\cos(4\pi n d/\lambda)$ ({cite("bornwolf1999", "Section 1.6.4")}): a **sinusoid in $1/\lambda$**,
      with one period every $\Delta(1/\lambda) = 1/(2nd)$ and an amplitude set by the index contrasts. The
      extrema sit at $2nd = m\lambda$ ($m$ an integer, shifted by the phases of the reflections), so as the layer
      grows each crest **moves to longer wavelengths** and the period in $1/\lambda$ shortens. Ice has
      $n \approx 1.29$–1.30 in this range when crystalline ({cite("warren2008")}) and less when deposited as
      porous amorphous ice at low temperature (1.05 to 1.29 depending on the deposition angle; {cite("dohnalek2003")}).
      An anti-reflection (AR) coating uses this effect on purpose: a stack of thin layers whose thicknesses and
      indices make the reflections at their interfaces largely cancel over the design band, so that more light enters the detector
      ({cite("bornwolf1999", "Section 1.6")}). The WFI detectors carry such a coating, which "functions
      analogously to an interference filter" ({cite("mosby2020", "Section 2.2")}); ice deposits on its top layer and so adds a layer to that
      interference stack ({cite("terry2026", "Section 4.2")}). Euclid sees this effect on its near-infrared detectors: signal
      modulations "that can only be explained by interference fringes", detector-dependent "because of the
      individual AR coating stacks and differential ice-deposition rates", with "a sinusoidal shape" that evolves
      as the ice grows ({cite("euclid2026")}; see also {cite("gaia2016")} and {cite("euclid2023")} for ice on cold telescope optics). In the simulation a
      single layer of index 1.29 on a surface of index 1.8 grows from 0.80 to 0.90 µm; the numbers are only
      illustrative.
    - **(d) A shift of the wavelength scale**, for example a trace offset along the dispersion: the ratio
      becomes $K(\lambda + \delta\lambda)/K(\lambda)$, the derivative of the structure already in $K$. It is
      fixed to $K$'s own features and changes sign with the shift.

    A fifth candidate, a change of the extraction aperture (the width of the trace), changes the shape smoothly
    with wavelength; the [calibration page](prism_calibration_1042.md) measures the aperture per detector and
    exposure (its Sections 3 and 4.3).
    """)
    return


@app.cell(hide_code=True)
def _(ICE_BANDS, K, MUTED, lam, normalise, np, plt):
    _band = (lam > 0.85) & (lam < 1.72)
    _shades = ["#b7d3f5", "#6aa6ea", "#1f5fae"]
    fig_sig, _ax = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
    _ax = _ax.ravel()

    def _thin_film(d, n1=1.29, ns=1.8):
        r01, r12 = (1 - n1) / (1 + n1), (n1 - ns) / (n1 + ns)
        ph = np.exp(2j * 2 * np.pi * n1 * d / lam)
        return 1 - np.abs((r01 + r12 * ph) / (1 + r01 * r12 * ph)) ** 2

    _absorb = sum(dep * np.exp(-0.5 * ((lam - c) / w) ** 2) for c, w, dep in ICE_BANDS)
    _ref = _thin_film(0.80)
    for _k, _c in enumerate(_shades):
        _ax[0].plot(lam[_band], normalise(lam, np.full(lam.shape, 1 - 0.02 * _k))[_band], color=_c, lw=1.8)
        _ax[1].plot(lam[_band], normalise(lam, np.exp(-0.004 * _k * _absorb))[_band], color=_c, lw=1.8)
        _ax[2].plot(lam[_band], normalise(lam, _thin_film(0.80 + 0.05 * _k) / _ref)[_band], color=_c, lw=1.8)
        _shift = np.interp(lam + 0.004 * _k, lam, K) / K
        _ax[3].plot(lam[_band], normalise(lam, _shift)[_band], color=_c, lw=1.8)
    _titles = [
        "(a) grey throughput loss (0, 2, 4 %)",
        "(b) absorption by ice, deepening (schematic)",
        "(c) interference, layer 0.80 → 0.85 → 0.90 µm",
        "(d) wavelength shift (0, 4, 8 nm)",
    ]
    for _a, _t in zip(_ax, _titles, strict=True):
        _a.set_title(_t, fontsize=9.5, loc="left")
        _a.axhline(1, color=MUTED, lw=0.7)
        _a.set_ylim(0.97, 1.03)
    _ax[2].set_ylim(0.90, 1.10)  # the interference ripple is larger: own scale
    _ax[2].annotate(
        "", xy=(1.42, 1.065), xytext=(1.30, 1.065), arrowprops={"arrowstyle": "->", "color": MUTED}
    )
    _ax[2].text(1.36, 1.075, "crests move to longer λ", ha="center", fontsize=8, color=MUTED)
    for _a in _ax[2:]:
        _a.set_xlabel("wavelength (µm)")
    for _a in _ax[::2]:
        _a.set_ylabel("$K_b / K$ (normalised)")
    fig_sig.tight_layout()
    fig_sig
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    *Figure 2. Expected signatures in $K_b/K$ of four changes between epochs (light: first, dark: last).
    (a) and (d) use the measured $K$ and simple factors; (b) is schematic: the band positions are those of water
    ice ({cite("mastrapa2008")}), the depths exaggerated for visibility; (c) is computed for a single transparent
    layer of index 1.29 on a surface of index 1.8 ({cite("bornwolf1999")}), and shown on a wider vertical scale (±10 %
    instead of ±3 %): its amplitude depends on the index contrasts, which are not known here. We chose its
    thickness to give about the measured period; it is thicker than the ≤300 nm of ice STScI allows, because in the
    instrument the period comes mostly from the anti-reflection stack under the ice (Section 5). Only (b) and (c) produce structure that changes steadily with the thickness of a deposit, and they
    are easy to tell apart: dips that deepen in place, or a ripple that moves.*

    | Change | Signature in $K_b/K$ | Test |
    |---|---|---|
    | grey throughput | none (flux scale only) | per-exposure flux term, Section 7 |
    | absorbing deposit (ice) | dips at 1.04, 1.25, **1.5** (and 1.65) µm that deepen, fixed in wavelength; ≲0.15 % for 300 nm of ice | look for a 1.5 µm dip growing with time |
    | thin transparent layer (ice on the AR coating) | sinusoid in $1/\lambda$; crests move to longer λ as it grows; for a single layer the period also shortens | fit a sinusoid; follow phase and period in time |
    | wavelength-scale shift | derivative of $K$'s features | fit a shift and a stretch of $K$ |
    """)
    return


@app.cell(hide_code=True)
def _(mo, nums):
    _n = nums
    mo.md(rf"""
    ## 3. Measured: the block differences are a ripple

    Figure 3 shows $K_b/K$ for the 9 blocks with the fitted ripple. There is no dip at 1.5 µm growing with time:
    the curves oscillate, about one and a half periods across the range, with crests whose position changes from
    block to block. One sinusoid in $1/\lambda$ with a path difference common to all blocks,
    $D = {_n["D"]:.2f}$ µm, explains {100 * _n["explained"][0]:.0f}–{100 * _n["explained"][1]:.0f} % of each
    block's difference on the training stars it was fitted to, and
    {100 * _n["explained_H"][0]:.0f}–{100 * _n["explained_H"][1]:.0f} % on the held-out stars of the same block
    (no refit).
    """)
    return


@app.cell(hide_code=True)
def _(D, K, MUTED, block_ids, blocks, curves, lam, normalise, np, plt, ripple):
    _band = (lam > 0.85) & (lam < 1.72)
    _cm = plt.get_cmap("viridis", len(block_ids))
    fig_rip, _a = plt.subplots(figsize=(8.5, 6.4))
    for _i, _b in enumerate(block_ids):
        _off = -0.035 * _i
        _y = normalise(lam, curves[f"train_block_{_b}"].to_numpy() / K)
        _r = blocks.row(_i, named=True)
        _m = normalise(lam, ripple(lam, _r["amplitude"], np.radians(_r["phase_deg"]), D))
        _a.plot(lam[_band], (_y + _off)[_band], color=_cm(_i), lw=2)
        _a.plot(lam[_band], (_m + _off)[_band], color=MUTED, lw=1, ls="--")
        _a.axhline(1 + _off, color="#d0d0d4", lw=0.6)
        _a.text(1.735, 1 + _off, f"{_b[-5:]}  day {_r['day']:.0f}", va="center", fontsize=8)
    _a.plot([], [], color=MUTED, lw=1, ls="--", label="fitted ripple")
    _a.set(xlabel="wavelength (µm)", ylabel="$K_b / K$, offset by 3.5 % per block", xlim=(0.84, 1.86))
    _a.set_yticks([])
    _a.legend(loc="upper right", fontsize=8)
    fig_rip.tight_layout()
    fig_rip
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 3. Shape ratio of each observing block (training stars) divided by the mean correction $K$, from the
    first block (top) to the last (bottom), with the fitted ripple (dashed). Each block's crests sit at
    different wavelengths; there is no fixed 1.5 µm dip.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _n = nums
    mo.md(rf"""
    ## 4. The ripple drifts with time

    Figure 4 follows the phase and amplitude. Four facts:

    - **Before the dryout the phase advances steadily**, by {_n["phase"][1] - _n["phase"][0]:.0f}° in
      {_n["seg0_days"]:.0f} days (blocks 01001 to {_n["seg0_last"][-5:]}): the crests move to longer wavelengths,
      as for a growing layer (Figure 2c). The amplitude grows from {_n["amp0"][0]:.1f} to {_n["amp0"][1]:.1f} %.
    - **Within a block it does not change**: the exposures of detector 1 scatter by {_n["within_sd"]:.0f}°
      (median) about their block. The change happens between blocks, days apart.
    - **Each detector drifts at its own rate**: detectors 1 and 18 fastest, 9 and 16 slowest. The cause is
      local to the detectors (or to the light path of each), not one shared optic such as the prism. Euclid
      reports the same for its ice fringes ({cite("euclid2026")}).
    - **After the dryout the phase is back near its start**: {_n["phase_after"]:.0f}° in block
      {_n["after_block"]} ({_n["det_after"][0]:.0f} to {_n["det_after"][1]:.0f}° over the five detectors), against
      {_n["phase"][0]:.0f}° in the first block ({_n["det_first"][0]:.0f} to {_n["det_first"][1]:.0f}°), as if the
      ice had been removed and the ripple had started again. Its amplitude, {_n["amp_after"]:.1f} %, is not back to
      the start.

    A caveat: the phase is known modulo 360°. Within a period we unwrap it by taking the smaller step between
    consecutive blocks, which assumes that no ice was removed between them. STScI reports decontaminations
    without dates; one between two blocks would appear as a step back, and none is seen before the dryout.
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, blocks, dets, expos, nums, plt):
    fig_drift, (_a, _b) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": (1.5, 1)})
    _cols = {1: "#257de0", 7: "#2e9e5b", 9: "#f47230", 16: "#9b59b6", 18: "#6b6b70"}
    _seg = dict(zip(blocks["block"], blocks["segment"], strict=True))
    for _sca, _c in _cols.items():
        _q = dets.filter(dets["sca"] == _sca).sort("day")
        _q = _q.with_columns(segment=_q["block"].replace_strict(_seg))
        for _k, _p in enumerate(sorted(set(_q["segment"]))):  # no line across a removal of the ice
            _r = _q.filter(_q["segment"] == _p)
            _lab = f"detector {_sca}" if _k == 0 else None
            _a.plot(_r["day"], _r["phase_deg"], "-o", color=_c, ms=5, lw=1.3, label=_lab)
            _b.plot(_r["day"], 100 * _r["amplitude"], "-o", color=_c, ms=4, lw=1.1)
    _e = expos.filter(expos["phase_deg"].is_not_null())
    # exposures of detector 1, unwrapped to the branch of their block
    _ref = dict(zip(blocks["block"], blocks["phase_deg"], strict=True))
    _ph = [p + 360 * round((_ref[b] - p) / 360) for p, b in zip(_e["phase_deg"], _e["block"], strict=True)]
    _a.scatter(_e["day"], _ph, s=6, color="#257de0", alpha=0.35, zorder=0, label="detector 1, each exposure")
    for _x in (_a, _b):
        _x.axvline(nums["dryout_day"], color=MUTED, lw=1, ls="--")
    _a.text(nums["dryout_day"] + 0.5, -95, "WFI dryout\nstarts", fontsize=7.5, color=MUTED, va="bottom")
    _a.set(xlabel="days since the first exposure", ylabel="ripple phase φ (deg, unwrapped)")
    _a.legend(fontsize=7.5, ncol=2, loc="upper left")
    _b.set(xlabel="days since the first exposure", ylabel="ripple amplitude A (%)")
    fig_drift.tight_layout()
    fig_drift
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    *Figure 4. Left: phase of the ripple per observing block on each detector with repeat spectra (lines), and
    per exposure of detector 1 (small dots). Right: amplitude. Each detector's curve is measured from all its
    stars of the block; $D$ is held at the common value. Dashed: start of the WFI dryout on 20 November 2026
    ({cite("stsci2026b")}); lines are not drawn across it.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, citet, mo, nums):
    _n = nums
    _cyc = (_n["phase"][1] - _n["phase"][0]) / 360
    mo.md(rf"""
    ## 5. Comparison with the expected signatures

    Each candidate fitted to the 9 block curves of Figure 3 (fraction of each block's difference explained):

    | Expected signature | Fit | Seen? |
    |---|---|---|
    | (b) absorption dips at fixed wavelengths | ice-band profile of Figure 2b, free depth: {100 * _n["ex_ice"][0]:.0f}–{100 * _n["ex_ice"][1]:.0f} % | **No.** No dip at 1.5 µm grows with time; the structure moves. As expected for ≤300 nm of ice (≲{_n["ice_abs_300nm"]:.2f} %). |
    | (d) wavelength shift | shift and stretch of $K$: {100 * _n["ex_shift"][0]:.0f}–{100 * _n["ex_shift"][1]:.0f} % | **No.** |
    | (c) a sinusoid in $1/\lambda$ | ripple, common $D$: {100 * _n["explained"][0]:.0f}–{100 * _n["explained"][1]:.0f} % | **Yes.** |
    | (c) crests moving to longer λ as the layer grows | phase in time (Figure 4) | **Yes**, steadily, at detector-dependent rates, and reset by the dryout. |
    | (c) for a single layer, a period that shortens ($D$ grows) | $D$ fitted to each block alone: {_n["D_single"][0]:.2f}–{_n["D_single"][1]:.2f} µm | **No trend.** A single layer would need $D$ to grow by about {_n["dD_needed"]:.1f} µm. |

    The shape of the change, the direction of its drift, its detector dependence and its reset at the dryout
    are what interference in a growing ice film on the detectors produces: what Euclid measured on its NISP
    detectors ({cite("euclid2026")}), and what STScI ({cite("stsci2026b")}) and {citet("terry2026", "Section 4.2")} describe for
    the Roman detectors.

    The near-constant period is our own interpretation, not taken from the literature: it says that the fringe is
    not produced by the ice alone. For 300 nm of ice, $2nd \approx 0.8$ µm, a third of the measured
    $D = {_n["D"]:.2f}$ µm; the period must come mostly from the anti-reflection stack underneath, whose design is
    proprietary ({cite("mosby2020")}), with the growing ice moving the fringes. We have not modelled the stack. For
    scale only: on Euclid's detectors one fringe corresponds to about 0.39–0.49 µm of ice at 0.94–1.16 µm
    ({cite("euclid2026")}); if Roman's stack behaved alike, the {_cyc:.1f} fringe seen before
    the dryout would be {0.39 * _cyc:.2f}–{0.49 * _cyc:.2f} µm of ice, of the order of STScI's 300 nm limit. The
    stacks differ, so this is an order of magnitude, not a measurement.
    """)
    return


@app.cell(hide_code=True)
def _(mo, nums, record):
    _n = nums
    mo.md(rf"""
    ## 6. A time-dependent calibration

    The ripple is smooth in time between removals of the ice, so it can be predicted there. The model is

    $$K_t(\lambda) = K(\lambda)\,\bigl[1 + A(t)\cos\bigl(2\pi D/\lambda + \phi(t)\bigr)\bigr],$$

    renormalised to a mean of 1 over 1.0–1.6 µm, with $A$ and $\phi$ interpolated linearly in time between the
    blocks **of the same ice-accumulation period** (never across the dryout). The test, block by block: fit $A$
    and $\phi$ on the training stars of the **other** blocks of the period, interpolate to the block's date
    (extrapolate linearly for the first and the last of the period), and apply to the block's **held-out**
    stars (Figure 5).

    - With $K$ alone: {_n["rms_K"]:.2f} % (median over the {_n["n_pred"]} blocks before the dryout).
    - With the interpolated ripple: **{_n["rms_pred"]:.2f} %**, better in {_n["n_better"]} of
      {_n["n_pred"]} blocks (extrapolated: {", ".join(_n["extrap"])}).
    - With the block's own ripple (from its training stars, tested on its held-out stars):
      {_n["rms_same"]:.2f} %, the best two numbers per block can do.
    - Block {_n["after_block"]}, the only one after the dryout, cannot be predicted: no other block shares its
      period. With $K$ it is at {_n["rms_after_K"]:.1f} %.

    Two numbers per block take the residual most of the way from $K$ to the best a per-block curve achieves
    (0.35 %, calibration page Section 5.4).
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, ORANGE, blocks, np, plt):
    fig_pred, _a = plt.subplots(figsize=(8.5, 3.5))
    _x = np.arange(blocks.height)
    _sets = [
        ("rms_K", "mean correction $K$", GREY),
        ("rms_ripple_predicted", "ripple interpolated from other blocks", ORANGE),
        ("rms_ripple_same", "ripple of the same block (stability check)", BLUE),
    ]
    for _i in _x:
        _v = [100 * blocks[c][int(_i)] for c, _, _ in _sets]
        _a.plot([_i, _i], [np.nanmin(_v), np.nanmax(_v)], color=MUTED, lw=0.8, zorder=1)
    for _c, _l, _col in _sets:
        _a.scatter(_x, 100 * blocks[_c].to_numpy(), s=38, color=_col, label=_l, zorder=3)
    for _i in np.flatnonzero(~blocks["predictable"].to_numpy()):
        _a.annotate(
            "after the dryout:\nnot predictable",
            (_i, 100 * blocks["rms_K"][int(_i)]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=MUTED,
        )
    for _i in np.flatnonzero(blocks["extrapolated"].to_numpy()):
        _a.annotate(
            "extrapolated",
            (_i, 100 * blocks["rms_K"][int(_i)]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=MUTED,
        )
    _a.set(
        xticks=_x, xlabel="observing block", ylabel="shape residual of\nheld-out spectra (%)", ylim=(0, 2.0)
    )
    _a.set_xticklabels(
        [f"{b[-5:]}\nday {d:.0f}" for b, d in zip(blocks["block"], blocks["day"], strict=True)]
    )
    _a.tick_params(axis="x", labelsize=7.5)
    _a.legend(fontsize=7.5, loc="upper left")
    fig_pred.tight_layout()
    fig_pred
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 5. Shape residual (rms about 1, 0.85–1.72 µm) of the median held-out spectrum of each block, with
    the mean correction $K$ (grey), with the ripple interpolated in time from the other blocks (orange), and
    with the block's own ripple (blue). The first and last blocks before the dryout are extrapolated; the block
    after it has no other block in its period.*
    """)
    return


@app.cell(hide_code=True)
def _(D, EmpiricalCalibration, PRODUCTS, block_departures, blocks, lam, np, pl, ripple):
    # one held-out star through time: the brightest test-half star of detector 1 observed in all 9 blocks
    _cal = EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    _rep = (
        pl.read_parquet(PRODUCTS / "prism_repeats_1042.parquet")
        .filter(pl.col("offset") & (pl.col("irtf_chi2nu") < 3) & (pl.col("sca") == 1))
        .with_columns(block=pl.col("exposure").str.slice(0, 11), test=(pl.col("id").hash(seed=0) % 2) == 1)
    )
    _cand = (
        _rep.filter(pl.col("test"))
        .group_by("id")
        .agg(pl.col("block").n_unique().alias("nblk"), pl.col("m146").first(), pl.len().alias("nexp"))
        .filter(pl.col("nblk") == blocks.height)
        .sort("m146")
    )
    star = _cand.row(0, named=True)
    _s = _rep.filter(pl.col("id") == star["id"])
    star["template"] = _s["irtf_template"].mode().sort()[0]
    star["templates"] = sorted(set(_s["irtf_template"]))
    _band = (lam > 0.85) & (lam < 1.72)
    _norm = (lam > 1.0) & (lam < 1.6)
    flux_K, flux_R, model = [], [], []
    for _r in blocks.iter_rows(named=True):
        _g = _s.filter(pl.col("block") == _r["block"])
        _f = []
        for _row in _g.iter_rows(named=True):
            _w = np.asarray(_row["wavelength"])
            _f.append(np.interp(lam, _w, _cal.apply(_w, _row["flux"], sca=1), left=np.nan, right=np.nan))
        _fk = np.mean(_f, axis=0)
        flux_K.append(_fk)
        if _r["predictable"]:
            _rip = ripple(lam, _r["amplitude_predicted"], np.radians(_r["phase_predicted_deg"]), D)
            flux_R.append(_fk / (_rip / np.mean(_rip[_norm])))
            model.append(_rip)
        else:  # no prediction across the dryout: left uncorrected, and out of the comparison
            flux_R.append(_fk)
            model.append(np.ones_like(lam))
    flux_K, flux_R, model = np.array(flux_K), np.array(flux_R), np.array(model)
    star_pred = blocks["predictable"].to_numpy()

    # each block / the star's mean spectrum, in 0.05 µm bins (median of five 0.01 µm samples): the ripple spans
    # about 0.5 µm, the bins average down the pixel-to-pixel noise
    star_edges = np.round(np.arange(0.85, 1.7201, 0.05), 3)

    def _binned(f):
        b = block_departures(lam, f, star_pred, star_edges)
        return b, float(np.median(b[star_pred].std(axis=0))), np.sqrt(np.mean((b - 1) ** 2, axis=1))

    rel_K, star_scatter_K, star_rms_K = _binned(flux_K)
    rel_R, star_scatter_R, star_rms_R = _binned(flux_R)
    # what the model predicts for panel (b): dividing by the star's mean removes the star, its template and K,
    # so block b should show its predicted ripple over the mean ripple, processed exactly like the data
    rel_M, _, _ = _binned(model)
    return (
        rel_M,
        flux_K,
        rel_K,
        rel_R,
        star,
        star_edges,
        star_pred,
        star_rms_K,
        star_rms_R,
        star_scatter_K,
        star_scatter_R,
    )


@app.cell(hide_code=True)
def _(mo, star, star_scatter_K, star_scatter_R):
    mo.md(rf"""
    ### 6.1 One star through time

    Figure 6 applies the model to a single star, the way it would be used on new data. Two things are kept out
    of the fit: the star is held out (neither $K$ nor the ripple used its spectra), and the ripple applied to
    each block is **not** that block's own fit but $A$ and $\phi$ **interpolated in time from the other blocks**
    of the period (Section 6), as for an exposure taken between two calibration visits. The star is the
    brightest held-out star of detector 1 observed in all 9 blocks (F146 = {star["m146"]:.1f},
    {star["nexp"]} spectra; best-fitting IRTF templates {", ".join(star["templates"])}).

    What is compared: each block's spectrum divided by the star's own mean spectrum over the 8 blocks before
    the dryout. This removes the star, its template (which changes between exposures) and $K$; what is left is
    how this star's block $b$ departs from its average, the single-star version of $K_b/K$. If the model is
    right, that departure is $R_b/\langle R\rangle$, the ripple predicted for the block divided by the mean of
    the predicted ripples, processed in the same way (dashed in panel b). Panel (c) divides the first by the
    second. In 0.05 µm bins (the ripple spans about 0.5 µm; the bins average down the pixel-to-pixel noise),
    over the 8 blocks:

    - with $K$ alone, the blocks differ by {100 * star_scatter_K:.1f} % (median over wavelength of the spread
      between blocks), in the drifting pattern of Figure 3, and the dashed predictions follow it: high near
      1.1 µm in the first blocks, low there and high beyond 1.4 µm three weeks later;
    - divided by the prediction, they differ by {100 * star_scatter_R:.1f} %. What is left is largest in the
      first block and in the blocks of days 22–26, at the two ends of the period, where the prediction is (or
      is close to) an extrapolation.

    One star at F146 = {star["m146"]:.0f} is near the limit: the residual spread, {100 * star_scatter_R:.1f} %,
    is an upper limit on its noise per bin, and the ripple's amplitude is only 1–2 %. The
    [star-by-star page](prism_ripple_stars_1042.md) shows the same comparison for 50 stars spanning the colour
    range, on all 18 detectors. The block after the dryout has no prediction and is shown in panel (b) only.
    """)
    return


@app.cell(hide_code=True)
def _(
    MUTED, blocks, flux_K, lam, np, plt, rel_K, rel_M, rel_R, star_edges, star_pred, star_rms_K, star_rms_R
):
    _band = (lam > 0.85) & (lam < 1.72)
    _mid = 0.5 * (star_edges[:-1] + star_edges[1:])
    _cm = plt.get_cmap("viridis", blocks.height)
    fig_star, _ax = plt.subplots(1, 3, figsize=(12, 5.2))
    _scale = np.nanmean(flux_K[:, (lam > 1.0) & (lam < 1.6)])
    _step = 0.04
    for _i, _d in enumerate(blocks["day"]):
        _ax[0].plot(lam[_band], (flux_K[_i] / _scale)[_band], color=_cm(_i), lw=1.1)
        _off = -_step * _i
        for _a, _rel, _rms in ((_ax[1], rel_K, star_rms_K), (_ax[2], rel_R, star_rms_R)):
            if _a is _ax[2] and not star_pred[_i]:
                _a.text(
                    1.3,
                    1 + _off,
                    "after the dryout: no prediction",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=MUTED,
                )
                _a.text(0.77, 1 + _off, f"day {_d:.0f}", va="center", fontsize=7.5, color=MUTED)
                continue
            _a.axhline(1 + _off, color="#d0d0d4", lw=0.6)
            _a.plot(_mid, _rel[_i] + _off, "-o", color=_cm(_i), ms=3, lw=1.5)
            if _a is _ax[1] and star_pred[_i]:
                _a.plot(_mid, rel_M[_i] + _off, "--", color="#2b2b2f", lw=1.1)
            _a.text(1.735, 1 + _off, f"{100 * _rms[_i]:.1f} %", va="center", fontsize=7.5, color=MUTED)
            _a.text(0.77, 1 + _off, f"day {_d:.0f}", va="center", fontsize=7.5, color=MUTED)
    _ax[0].set_ylabel("$f_\\lambda$ / mean over 1.0–1.6 µm")
    _ax[0].set_title("(a) the spectrum, calibrated with $K$", fontsize=9.5, loc="left")
    _ax[1].set_title("(b) block / star's mean; dashed: model", fontsize=9.5, loc="left")
    _ax[2].set_title("(c) data / model", fontsize=9.5, loc="left")
    for _a in _ax[1:]:
        _a.set(xlim=(0.76, 1.79), ylim=(1 - _step * (blocks.height - 1) - 0.045, 1 + 0.035), yticks=[])
    for _a in _ax:
        _a.set_xlabel("wavelength (µm)")
    fig_star.tight_layout()
    fig_star
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 6. One held-out star in the 9 observing blocks, coloured by date (first block at the top of (b) and
    (c), each block offset by 4 %). (a) Its spectrum (mean of its exposures in each block), calibrated with the
    time-averaged $K$: the changes are too small to see at this scale. (b) Each block divided by the star's mean
    spectrum, in 0.05 µm bins (solid), and the model's prediction for it (dashed): the ripple with $A$ and $\phi$
    interpolated from the other blocks' training stars, relative to the mean of the predictions. (c) Solid divided
    by dashed: what the model leaves. Numbers at right: rms of each curve about 1.*
    """)
    return


@app.cell(hide_code=True)
def _(alln, cite, mo):
    _a, _w = alln, alln["new"]
    mo.md(rf"""
    ### 6.2 Every detector

    The ripple above is measured on detectors 1, 7, 9, 16 and 18 together. The other 13 detectors each have
    17 exposures (one or more per block), about {_a["stars_new"]} stars per detector and block. Their stars
    and their detectors entered neither $K$ nor the ripple fits, so they test the model out of sample.

    The test works on each detector separately, so that its static sensitivity drops out. For each
    detector, each block's shape (its stars' median ratio to their templates, divided by $K$) is divided by the
    mean over the 8 blocks before the dryout. This departure is compared with the model's departure, the
    model's ripple for that block divided by the mean of its ripples over the same blocks. The models are,
    in order:

    1. the common ripple of this page, interpolated in time from the other blocks;
    2. the same with a per-detector amplitude scale $s_d$ and phase offset $c_d$:
       $A_d(t) = s_d A(t)$, $\phi_d(t) = \phi(t) + c_d$;
    3. the same with a per-detector phase drift $r_d$ added: $\phi_d(t) = \phi(t) + c_d + r_d t$.

    $s_d$, $c_d$ and $r_d$ come from the other blocks of the same detector only (leave one block out). The
    noise floor is the departure scatter that the stars alone produce, from two random halves of each
    detector's stars.

    | Median rms of the departure (%) | $K$ alone | common ripple | + $s_d$, $c_d$ | + $r_d$ | noise floor |
    |---|---|---|---|---|---|
    | all 18 detectors ({_a["n"]} detector-blocks) | {_a["all"]["rms_K"]:.2f} | {_a["all"]["rms_common"]:.2f} | {_a["all"]["rms_offset"]:.2f} | {_a["all"]["rms_drift"]:.2f} | {_a["all"]["noise_floor"]:.2f} |
    | 13 new detectors ({_a["n_new"]}) | {_w["rms_K"]:.2f} | {_w["rms_common"]:.2f} | {_w["rms_offset"]:.2f} | {_w["rms_drift"]:.2f} | {_w["noise_floor"]:.2f} |

    **The common ripple holds on the new detectors**: it lowers the departure on {_a["common_better_new"]} of
    their {_a["n_new"]} detector-blocks. **Each detector has its own phase.** The offsets $c_d$ range from
    {_a["offset"][0]:+.0f}° to {_a["offset"][1]:+.0f}°, the drifts $r_d$ from {_a["drift"][0]:.1f} to
    {_a["drift"][1]:.1f}° per day relative to the common ripple (Figure 7), and the amplitude scales $s_d$ from
    {_a["scale"][0]:.2f} to {_a["scale"][1]:.2f}. The drifts are all negative because detector 1, with 90
    exposures against 17 for the others, supplies most of the stars of the common ripple: the common phase
    follows detector 1 ($r_1$ = {_a["drift1"]:+.1f}° per day), and the other detectors' phases advance more
    slowly. With all three, the model beats $K$ alone on
    {_a["drift_better"]} of {_a["n"]} detector-blocks and the common ripple on {_a["drift_vs_common"]}
    (Figure 8). Euclid finds the same on its NISP detectors ({cite("euclid2026", "Section 5.5.2")}): "The
    fringes are detector-dependent because of the individual AR coating stacks and differential
    ice-deposition rates". Since the
    common ripple averages detectors whose phases differ, its amplitude is smaller than most detectors' own
    ($s_d > 1$).

    **What remains depends on the type of pass.** In the small-dither passes (`002`) the per-detector model
    leaves {_a["pass"]["002"]["rms_drift"]:.2f} %, close to the noise floor of
    {_a["pass"]["002"]["noise_floor"]:.2f} %; the phases scatter by {_a["phase_sd"]["002"]:.0f}° about each
    detector's linear track. In the wide passes (`001`) it leaves {_a["pass"]["001"]["rms_drift"]:.2f} %
    (noise floor {_a["pass"]["001"]["noise_floor"]:.2f} %), with a {_a["phase_sd"]["001"]:.0f}° scatter. In
    those passes the stars cross detectors, so each star's spectra mix several detectors' ripples. This is
    the same pattern as the per-exposure flux term (Section 7) and is consistent with it, but this page does not
    model it.
    """)
    return


@app.cell(hide_code=True)
def _(FIVE, MUTED, alld, dpar, fpa_geom, np, pixel_to_fpa, pl, plt, record):
    from matplotlib.colors import Normalize as _Normalize

    _b = pl.DataFrame(record["blocks"]).select("block", pl.col("phase_rad").alias("pc"))
    _t = alld.filter(pl.col("segment") == 0).join(_b, on="block")
    _norm = _Normalize(float(dpar["drift_deg"].min()), float(dpar["drift_deg"].max()))
    _cmap = plt.get_cmap("viridis")
    _fig, _ax = plt.subplots(
        1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1]}, layout="constrained"
    )
    _days = np.linspace(0, float(_t["day"].max()), 50)
    for _r in dpar.iter_rows(named=True):
        _g = _t.filter(pl.col("sca") == _r["sca"]).sort("day")
        _y = np.degrees(np.unwrap(np.radians(_g["phase_deg"].to_numpy()) - _g["pc"].to_numpy()))
        _fit = np.degrees(_r["offset_rad"] + _r["drift_rad_per_day"] * _days)
        _at = np.degrees(_r["offset_rad"] + _r["drift_rad_per_day"] * _g["day"].to_numpy())
        _y = _y - 360 * np.round(np.mean(_y - _at) / 360)
        _c = _cmap(_norm(_r["drift_deg"]))
        _ax[0].plot(_g["day"], _y, "o", ms=3.5, color=_c, alpha=0.85)
        _ax[0].plot(_days, _fit, "-", color=_c, lw=1.0, alpha=0.8)
    _ax[0].axhline(0, color=MUTED, lw=0.8)
    _ax[0].set_xlabel("days since the first block")
    _ax[0].set_ylabel(r"$\phi_d - \phi$ [deg]")
    _ax[0].set_title("(a) each detector's phase against the common ripple", fontsize=9.5, loc="left")
    _side = np.linspace(0, 4087, 20)
    _ex = np.r_[_side, np.full(20, 4087.0), _side[::-1], np.zeros(20)]
    _ey = np.r_[np.zeros(20), _side, np.full(20, 4087.0), _side[::-1]]
    for _r in dpar.iter_rows(named=True):
        _geo = fpa_geom[_r["sca"]]
        _rgba = _cmap(_norm(_r["drift_deg"]))
        _ax[1].fill(*pixel_to_fpa(_ex, _ey, _geo), color=_rgba, lw=0)
        _ink = "black" if 0.299 * _rgba[0] + 0.587 * _rgba[1] + 0.114 * _rgba[2] > 0.6 else "white"
        _cx, _cy = pixel_to_fpa(2043.5, 2043.5, _geo)
        _ax[1].text(
            _cx,
            _cy + 0.03,
            str(_r["sca"]),
            ha="center",
            va="center",
            fontsize=9,
            color=_ink,
            weight="bold" if _r["sca"] in FIVE else "normal",
        )
        _ax[1].text(
            _cx, _cy - 0.03, f"{_r['offset_deg']:+.0f}°", ha="center", va="center", fontsize=7.5, color=_ink
        )
    _ax[1].set_aspect("equal")
    _ax[1].grid(False)
    _ax[1].set_xlabel("ξ [deg]")
    _ax[1].set_ylabel("η [deg]")
    _ax[1].set_title("(b) drift $r_d$ (colour) and offset $c_d$ on the focal plane", fontsize=9.5, loc="left")
    _fig.colorbar(
        plt.cm.ScalarMappable(norm=_norm, cmap=_cmap), ax=_ax[1], label=r"$r_d$ [deg/day]", shrink=0.9
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 7. The ripple phase of each detector relative to the common ripple, in the 8 blocks before the
    dryout. (a) Points: the phase fitted to each detector and block; lines: the per-detector model
    $c_d + r_d t$ fitted to all 8 blocks; colour: $r_d$. (b) The same $r_d$ (colour) and $c_d$ (degrees, lower
    number) on the focal plane, detector numbers in bold for the five detectors of the common ripple.*
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, FIVE, GREY, MUTED, ORANGE, dtest, pl, plt):
    _cols = ("rms_K", "rms_common", "rms_drift", "noise_floor")
    _m = dtest.group_by("sca").agg(*(pl.col(c).median() for c in _cols)).sort("sca")
    _x = _m["sca"].to_numpy()
    _fig, _a = plt.subplots(figsize=(11, 3.8), layout="constrained")
    _a.vlines(_x, 100 * _m["noise_floor"], 100 * _m["rms_K"], color="#d0d0d4", lw=1)
    for _c, _col, _lab, _mk in (
        ("rms_K", GREY, "time-averaged $K$", "o"),
        ("rms_common", BLUE, "common ripple", "s"),
        ("rms_drift", ORANGE, "+ per-detector $s_d$, $c_d$, $r_d$", "D"),
        ("noise_floor", MUTED, "noise floor", "_"),
    ):
        _a.scatter(
            _x, 100 * _m[_c], color=_col, marker=_mk, s=40 if _mk != "_" else 160, label=_lab, zorder=3
        )
    _a.set_xticks(_x)
    _a.set_xticklabels([f"{s}*" if s in FIVE else str(s) for s in _x])
    _a.set_xlabel("detector (* used in the common ripple)")
    _a.set_ylabel("median rms of the departure [%]")
    _a.set_ylim(0, None)
    _a.legend(fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 8. Median rms, over the 8 blocks before the dryout, of each detector's block departure, with $K$
    alone (grey), after dividing by the common ripple (blue) and by the per-detector model (orange), all
    predicted with that block left out; the bar marks the noise floor of the stars.*
    """)
    return


@app.cell(hide_code=True)
def _(mo, nums, record):
    _n = nums
    _rows = "\n    ".join(
        f"| `{b['block']}` | {b['mjd']:.3f} | {b['segment']} | {100 * b['amplitude']:.2f} | {b['phase_rad']:+.3f} |"
        for b in record["blocks"]
    )
    mo.md(rf"""
    ### Using it

    This section documents version 1, kept for checks. For use, version 2 ([calibration products](../products.md))
    fits the base shape and the ripple together and packages both as `roman_hack.sensitivity.PrismSensitivity`.

    [`prism_ripple_1042.yaml`](../data/roman_disperser/prism_ripple_1042.yaml) gives $D$ and, per block, the
    mean MJD, the ice-accumulation period (`segment`: number of known removals of the ice before it, listed under
    `ice_removals`), $A$ and $\phi$ (radians, unwrapped within a period). For an exposure at MJD $t$ inside the
    measured dates of a period, divide the spectrum calibrated with the
    [empirical sensitivity](prism_calibration_1042.md) by $1 + A(t)\cos(2\pi D/\lambda + \phi(t))$,
    renormalised over 1.0–1.6 µm, using the blocks of that period only:

    ```python
    import yaml
    from roman_hack.calibration import interpolate_ripple, ripple

    with open("prism_ripple_1042.yaml") as fh:
        record = yaml.safe_load(fh)["prism_sensitivity_ripple"]

    segment = sum(r["mjd"] < t for r in record["ice_removals"])
    blocks = [b for b in record["blocks"] if b["segment"] == segment]
    a, phi = interpolate_ripple(t, [b["mjd"] for b in blocks], [b["amplitude"] for b in blocks],
                                [b["phase_rad"] for b in blocks])
    corrected = flux / ripple(wavelength_um, a, phi, record["path_difference_um"])
    ```

    The values are fitted to detectors 1, 7, 9, 16 and 18 together, an average over detectors whose phases
    advance at different rates (Figure 4). For one detector $d$, the `detectors` entry of the same file gives
    `scale` ($s_d$), `offset_rad` ($c_d$) and `drift_rad_per_day` ($r_d$, per day since `reference_mjd`):
    multiply $A(t)$ by $s_d$ and add $c_d + r_d\,(t - t_0)$ to $\phi(t)$ (Section 6.2). These are fitted to
    the 8 blocks before the dryout and, like the common values, apply only to that period. A decontamination
    at an unknown date would also reset the ripple (Section 4). `roman_hack.calibration.RippleModel` does all
    of this: `RippleModel.read("prism_ripple_1042.yaml").factor(wavelength_um, t, sca)` returns the factor that
    multiplies $K$ (divide the calibrated flux by it). Sensitivity files with the factor applied, per detector
    and block, are in Section 6.3.

    | Block | MJD | Period | $A$ (%) | $\phi$ (rad) |
    |---|---|---|---|---|
    {_rows}
    """)
    return


@app.cell(hide_code=True)
def _(PRODUCTS, np, pl):
    # sensitivity files: time-averaged (scripts/build_prism_sensitivity_empirical.py) and per block
    # (scripts/build_prism_sensitivity_ripple.py)
    from astropy.io import fits as _fits

    _blk = pl.read_parquet(PRODUCTS / "prism_ripple_blocks_1042.parquet").select("block", "day", "segment")
    sens_blocks = _blk.sort("day")

    def _read(path):
        with _fits.open(path) as h:
            t, head = h[1].data, h[0].header
            return (
                t["WAVELENGTH"].astype(float) / 1e4,
                t["SENSITIVITY"].astype(float),
                t["ERROR"].astype(float),
                dict(head),
            )

    sens = {}
    for _sca in range(1, 19):
        _w, _s, _e, _ = _read(
            PRODUCTS / "sensitivities-prism-empirical-1042" / f"SCA{_sca}_prism_sens_emp1042.fits"
        )
        sens[_sca, "K"] = (_w, _s, _e, {})
        for _b in sens_blocks["block"]:
            sens[_sca, _b] = _read(
                PRODUCTS / "sensitivities-prism-ripple-1042" / f"SCA{_sca}_prism_sens_rip1042_{_b}.fits"
            )

    def _ratio(a, b, w):
        m = (w > 1.0) & (w < 1.6)  # each detector has its own wavelength grid
        return a[m] / b[m]

    def _med(values):
        return float(np.median(values))

    _ids = sens_blocks["block"].to_list()
    _dets = range(1, 19)
    sens_nums = {
        "err_K": _med([_med(_ratio(sens[d, "K"][2], sens[d, "K"][1], sens[d, "K"][0])) for d in _dets]),
        "err_R": _med(
            [_med(_ratio(sens[d, b][2], sens[d, b][1], sens[d, b][0])) for d in _dets for b in _ids]
        ),
        "ptp": _med(
            [np.ptp(_ratio(sens[d, b][1], sens[d, "K"][1], sens[d, b][0])) for d in _dets for b in _ids]
        ),
    }
    return sens, sens_blocks, sens_nums


@app.cell(hide_code=True)
def _(mo, sens_nums):
    _dl = "../data/roman_disperser/sensitivities-prism-ripple-1042/sensitivities-prism-ripple-1042.tar.gz"
    mo.md(rf"""
    ### 6.3 Sensitivity files: time-averaged and per block

    The ripple can also be applied to the sensitivity itself. Next to the time-averaged files of the
    [empirical calibration](prism_calibration_1042.md) (Section 5.5), which are unchanged, there is now one file
    per detector and observing block, $S_{{d,b}} = G\,K\,S\,F_d(t_b)$, with $F_d$ the factor of
    `RippleModel` above at the block's mean date. Both are in the layout of the pre-flight files
    (`WAVELENGTH`, `SENSITIVITY`, `ERROR`). Both sets are version 1, kept for checks: the per-block files do not
    average exactly to the time-averaged ones (the ripple was fitted relative to $K$, which holds the training
    stars' average ripple), and the folders have no `sensitivity_map.yaml`. Version 2
    ([calibration products](../products.md)) fixes both.

    | | Time-averaged | Per block |
    |---|---|---|
    | Files | `sensitivities-prism-empirical-1042/SCA<n>_prism_sens_emp1042.fits` (18) | `sensitivities-prism-ripple-1042/SCA<n>_prism_sens_rip1042_<block>.fits` (18 × 9) |
    | Shape | $K$, mean over the 9 blocks | $K$ times the ripple of the detector at the block's date |
    | `ERROR` (1.0–1.6 µm, median) | {100 * sens_nums["err_K"]:.2f} %: statistical and block-to-block scatter of $K$ | {100 * sens_nums["err_R"]:.2f} %: statistical, and what the ripple model leaves on that detector (Section 6.2) |
    | Use for | any date; dates outside program 1042 | exposures within the dates of program 1042 |
    | Header | `GREY`, `KMIN_UM`, `KMAX_UM` | also `BLOCK`, `MJD`, `SEGMENT`, `RIPMODEL`, `RIPAMP`, `RIPPHASE`, `RIPRMS` |

    The two differ by the ripple, {100 * sens_nums["ptp"]:.1f} % peak to peak (median over files, 1.0–1.6 µm).
    Before the dryout each file uses its detector's own parameters (`RIPMODEL = per-detector`); for the one
    block after it, only the common ripple measured on that block is known (`RIPMODEL = common`). For an
    exposure between two blocks, `RippleModel.factor` interpolates. The `ERROR` of a per-block file is the
    leave-one-block-out residual, so it already counts the error of predicting a block from the others; the
    files of the 8 blocks were fitted with those blocks included, and should do at least as well. Figure 9
    compares the two versions for one detector. All 162 files:
    [`sensitivities-prism-ripple-1042.tar.gz`]({_dl}).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    sens_pick = mo.ui.slider(start=1, stop=18, step=1, value=1, label="detector", full_width=True)
    sens_pick
    return (sens_pick,)


@app.cell(hide_code=True)
def _(GREY, MUTED, ORANGE, np, plt, sens, sens_blocks, sens_pick):
    _d = sens_pick.value
    _w, _sK, _eK, _ = sens[_d, "K"]
    _band = (_w > 0.78) & (_w < 1.76) & (_sK > 0)
    _cm = plt.get_cmap("viridis", sens_blocks.height)
    fig_sens, _ax = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    _ax[0].fill_between(
        _w[_band],
        1 - _eK[_band] / _sK[_band],
        1 + _eK[_band] / _sK[_band],
        color=GREY,
        alpha=0.25,
        lw=0,
        label="time-averaged file, ± ERROR",
    )
    _ax[0].axhline(1, color=GREY, lw=1)
    _model = ""
    for _i, _r in enumerate(sens_blocks.iter_rows(named=True)):
        _wb, _sb, _eb, _h = sens[_d, _r["block"]]
        _ls = "-" if _r["segment"] == 0 else "--"
        _ax[0].plot(
            _wb[_band],
            _sb[_band] / _sK[_band],
            _ls,
            color=_cm(_i),
            lw=1.3,
            label=f"day {_r['day']:.0f}" + ("" if _r["segment"] == 0 else " (after the dryout)"),
        )
        _ax[1].plot(_wb[_band], 100 * _eb[_band] / _sb[_band], _ls, color=_cm(_i), lw=1.0)
        if _r["segment"] == 0:
            _model = _h["RIPMODEL"]
    _ax[1].plot(_w[_band], 100 * _eK[_band] / _sK[_band], color=ORANGE, lw=2.0, label="time-averaged file")
    _ax[0].set(ylabel="per-block sensitivity / time-averaged", xlabel="wavelength (µm)", ylim=(0.95, 1.04))
    _ax[0].set_title(
        f"(a) detector {_d}: the ripple of each block ({_model} parameters)", fontsize=9.5, loc="left"
    )
    _ax[1].set(ylabel="ERROR / SENSITIVITY (%)", xlabel="wavelength (µm)", ylim=(0, 2.5))
    _ax[1].set_title("(b) uncertainty in each file", fontsize=9.5, loc="left")
    _ax[1].set_ylim(-1.2, 2.5)
    _ax[1].set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    # one legend for both panels, in the empty lower part of (b)
    _h0, _l0 = _ax[0].get_legend_handles_labels()
    _h1, _l1 = _ax[1].get_legend_handles_labels()
    _ax[1].legend(
        _h0 + _h1,
        _l0 + _l1,
        fontsize=7,
        ncol=3,
        loc="lower center",
        title="date of the block (per-block files)",
        title_fontsize=7,
    )
    fig_sens.tight_layout()
    fig_sens
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 9. The two versions of the sensitivity file for one detector (choose it with the slider). (a) Each
    per-block file divided by the time-averaged file: the ripple of the detector at the date of the block
    (solid before the dryout, dashed after it), and the time-averaged file's uncertainty (grey band). Outside
    0.85–1.72 µm the ripple is held at its edge value. (b) Relative uncertainty in the time-averaged file
    (orange) and in the per-block files: removing the ripple removes most of the block-to-block term; beyond
    the measured range of $K$ both include the full correction $|K - 1|$. The per-block files of one detector
    share one uncertainty before the dryout, so their lines overlap.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _s = nums["bsd"]
    _c = nums["corr_b"]
    mo.md(rf"""
    ## 7. The per-exposure flux term follows the pointing pattern

    The calibration also found a flux scale per exposure, $b_{{kd}}$ in
    $\ln F_{{ikd}} = a_i + b_{{kd}}$ (star $i$, exposure $k$, detector $d$), that scatters by
    {nums["b_nmad"]:.1f} % (NMAD, a standard deviation robust to outliers; detector 1). Within a block it hardly
    follows the sky level (r = {_c["sky"]:+.2f}), the
    aperture ({_c["aperture"]:+.2f}), the guiding jitter ({_c["jitter_major"]:+.2f}) or the position in the
    sequence ({_c["seq"]:+.2f}). It does follow the type of pass (Figure 10):

    | Passes | Exposures | Largest separation of two pointings in a block | Scatter of $b$ within blocks |
    |---|---|---|---|
    | `…001` | {_s["001"][1]} | {_s["001"][2]:.0f}″ | {_s["001"][0]:.2f} % |
    | `…002` | {_s["002"][1]} | {_s["002"][2]:.0f}″ | {_s["002"][0]:.2f} % |
    | `…003` | {_s["003"][1]} | {_s["003"][2]:.0f}″ | {_s["003"][0]:.2f} % |

    The two pass types are the program's baseline visits (22 dithered prism positions) and repeat visits (4
    positions; {cite("stsci2026a")}). A detector spans about 0.12° (450″, 4088 pixels of 0.11″;
    {cite("stsci_wfi_quickref")}). In the small dithers a star moves by up to about
    2900 pixels, mostly on the same detector; in the `001` passes (up to {nums["span_001"]:.2f}°) it moves across
    several detectors. The Level 2 files were made **without a flat field** (`flat_field: SKIPPED` in their
    metadata; the exposure pipeline does not apply it to spectroscopic data, {cite("stsci_elp")}). A flat field
    corrects the differences in sensitivity between pixels, across a detector and from one detector to
    another. Pixel-scale structure matters little here: a box sum covers many pixels, the term $b_{{kd}}$ is a
    median over many stars, and the small dithers already move stars by up to 2900 pixels without a large
    scatter. What distinguishes the `001` passes is that stars cross from one detector to another. The star
    term $a_i$ then averages the sensitivities of several detectors (and of distant parts of them), and the
    stars that one exposure places on detector $d$ come out brighter or fainter together by the difference
    between that detector's sensitivity and their average: this is what $b_{{kd}}$ measures. A missing
    correction of the detector-to-detector or large-scale sensitivity would therefore give a larger scatter
    in the `001` passes, as the table shows. This is consistent with a flat-field origin but does not prove
    it. One point it must also explain: the [calibration page](prism_calibration_1042.md) (Section 4.2) finds
    a similar $b$ for one exposure on different detectors, which needs the pointing pattern to move the stars
    of all detectors between more and less sensitive regions in a similar way. We could not test it on one
    detector: the pointings barely overlap there, so star, exposure and position terms are degenerate. It
    needs a joint fit over all 18 detectors.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, ORANGE, expos, pl, plt):
    fig_flux, _a = plt.subplots(figsize=(8.5, 3.2))
    _style = {
        "001": (ORANGE, "pointings spread over several detectors"),
        "002": (BLUE, "small dither"),
        "003": (GREY, "small dither (last block)"),
    }
    _q = expos.with_columns(w=pl.col("b") - pl.col("b").mean().over("block"))
    for _p, (_c, _l) in _style.items():
        _s = _q.filter(_q["pass_type"] == _p)
        _a.scatter(_s["day"], 100 * _s["w"], s=14, color=_c, label=f"passes …{_p}: {_l}")
    _a.axhline(0, color="#6b6b70", lw=0.8)
    _a.set(xlabel="days since the first exposure", ylabel="flux term minus its\nblock mean (%)")
    _a.legend(fontsize=7.5, loc="lower left")
    fig_flux.tight_layout()
    fig_flux
    return


@app.cell(hide_code=True)
def _(cite, citet, mo, reference_list):
    # the reference list is generated from the same table as the in-text links
    _refs = reference_list(
        [
            "bornwolf1999",
            "dohnalek2003",
            "euclid2023",
            "euclid2026",
            "gaia2016",
            "mastrapa2008",
            "mosby2020",
            "stsci2026a",
            "stsci2026b",
            "stsci_elp",
            "stsci_wfi_quickref",
            "terry2026",
            "warren2008",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    *Figure 10. Per-exposure flux term of detector 1, relative to the mean of its block, against time, by type
    of pass.*

    ## 8. What is left

    - **A quantitative model of the fringe**: ice on the anti-reflection stack of each detector, fitted to all
      five detectors at once. It needs the stack's optical design, which is proprietary ({cite("mosby2020")}), and
      the dates of the decontaminations ({cite("stsci2026b")} gives none). {citet("terry2026", "Section 4.2")} report that
      a detector response model with chromatic ice terms "has not yet been implemented in any official SOC data
      processing" and is expected in the Roman calibration files by the start of science operations (January
      2027); when it is, this empirical ripple can be compared with it.
    - **The wide passes**: on every detector the per-detector model leaves more in the `001` passes than in the
      `002` passes (Section 6.2), where stars cross detectors.
    - **The blocks after the dryout**: with one block, the drift after 20 November 2026 cannot be measured.
    - **A flat-field test**: a joint fit of star, exposure and detector-position terms over all detectors.

    ## 9. Reproduce

    ```bash
    uv run python scripts/build_prism_calibration.py   # K, block curves, held-out test (see that page)
    uv run python scripts/build_prism_repeats.py --other-detectors   # spectra of detectors 2-6, 8, 10-15, 17
    uv run python scripts/build_prism_ripple.py        # ripple fits, prediction tests, prism_ripple_1042.yaml
    uv run python scripts/build_prism_sensitivity_empirical.py   # time-averaged sensitivity files (unchanged)
    uv run python scripts/build_prism_sensitivity_ripple.py      # per-block sensitivity files (Section 6.3)
    ```

    The ripple functions are in `roman_hack.calibration` (`ripple`, `fit_ripple`, `fit_ripple_path`,
    `interpolate_ripple`, and `RippleModel` to apply the ripple). The date of the dryout is set in `scripts/build_prism_ripple.py`
    (`ICE_REMOVALS_MJD`).

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
