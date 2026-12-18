import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from roman_hack.calibration import EmpiricalCalibration
    from roman_hack.paths import PROJECT_ROOT
    from roman_hack.references import cite, reference_list
    from roman_hack.spectra_plots import annotate_features, sequence_stack

    BLUE, ORANGE, MUTED, GREY = "#257de0", "#f47230", "#6b6b70", "#9a9aa0"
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
    return (
        BLUE,
        EmpiricalCalibration,
        GREY,
        MUTED,
        ORANGE,
        PRODUCTS,
        cite,
        mo,
        np,
        pl,
        plt,
        reference_list,
        annotate_features,
        sequence_stack,
    )


@app.cell(hide_code=True)
def _(EmpiricalCalibration, PRODUCTS, np, pl):
    # every number on this page is computed here from the saved products, except the COSMOS results, which come
    # from the full catalogues, and the star-by-star ripple test, which are quoted from their pages
    def _nmad(x):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        return float(1.4826 * np.median(np.abs(x - np.median(x))))

    cal = EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    curves = pl.read_parquet(PRODUCTS / "prism_calibration_curves_1042.parquet")
    blocks = pl.read_parquet(PRODUCTS / "prism_calibration_blocks_1042.parquet")
    val = pl.read_parquet(PRODUCTS / "prism_calibration_validation_1042.parquet")
    expo = pl.read_parquet(PRODUCTS / "prism_calibration_exposures_1042.parquet")
    import yaml as _yaml

    with open(PRODUCTS / "prism_ripple_1042.yaml") as _fh:
        _rec = _yaml.safe_load(_fh)["prism_sensitivity_ripple"]
    _ripple, _rdet = _rec["validation"], _rec["detectors"]["validation"]
    # the trace correction was measured on the stars of the reference exposure (all 18 detectors)
    resid = pl.read_parquet(PRODUCTS / "prism_residuals_1042.parquet").filter(
        pl.col("exposure") == "r0104201001001001001"
    )
    with open(PRODUCTS / "prism_trace_correction_fpa.yaml") as _fh:
        _trace = _yaml.safe_load(_fh)["roman_disperser_trace_correction"]
    spectra = pl.read_parquet(PRODUCTS / "prism_spectra_1042.parquet")
    lam = curves["wavelength"].to_numpy()
    inner = (lam > 0.85) & (lam < 1.72)

    # along-dispersion trace offset of each exposure on detector 1 (median over its stars)
    offsets = (
        pl.read_parquet(PRODUCTS / "prism_stability_1042.parquet")
        .filter(pl.col("sca") == 1)
        .sort("exposure")
        .group_by("exposure", maintain_order=True)
        .agg(pl.col("res_red").median().alias("along"), pl.col("mjd", "block").first())
        .sort("mjd")
    )

    # flux scale of the held-out stars after each correction (median spectrum − catalogue F146, mag)
    _t = val.filter((pl.col("set") == "repeats, test half") & pl.col("cat_F146").is_finite())
    flux_steps = {
        _s: float((_g["syn_F146"] - _g["cat_F146"]).median())
        for _s in ("pre-flight", "aperture", "aperture + shape")
        for _g in [_t.filter(pl.col("setting") == _s)]
    }
    # ripple on every detector: leave-one-block-out test, per detector and block (ripple page, Section 6.2)
    rtest = pl.read_parquet(PRODUCTS / "prism_ripple_detector_test_1042.parquet")
    # ripple phase per detector and block, all 18 detectors (ripple page, Sections 4 and 6.2)
    alld = pl.read_parquet(PRODUCTS / "prism_ripple_all_detectors_1042.parquet").filter(pl.col("n") >= 15)
    ripple_rec = _rec
    _new = rtest.filter(~pl.col("sca").is_in([1, 7, 9, 16, 18]))  # detectors not used to build the ripple
    # sensitivity files: relative ERROR over 1.0-1.6 um, time-averaged and per block (ripple page, Section 6.3)
    from astropy.io import fits as _fits

    def _rel_err(path):
        t = _fits.getdata(path, 1)
        w = t["WAVELENGTH"] / 1e4
        m = (w > 1.0) & (w < 1.6)
        return float(np.median(t["ERROR"][m] / t["SENSITIVITY"][m]))

    _err_K = [
        _rel_err(f) for f in sorted((PRODUCTS / "sensitivities-prism-empirical-1042").glob("SCA*.fits"))
    ]
    _err_R = [_rel_err(f) for f in sorted((PRODUCTS / "sensitivities-prism-ripple-1042").glob("SCA*.fits"))]
    _k = curves["k_block"].to_numpy()
    _band = (lam > 1.0) & (lam < 1.6)
    nums = {
        "n_trace_stars": resid.height,
        "n_trace_sca": resid["sca"].n_unique(),
        "ground_max_across": float(np.nanmax(np.abs(resid["dx"].to_numpy()))),
        "ground_max_along": float(np.nanmax(np.abs(resid["dy"].to_numpy()))),
        "res_across": float(_trace["provenance"]["residual_scatter_pix"]["dx"]),
        "res_along": float(_trace["provenance"]["residual_scatter_pix"]["dy"]),
        "n_exp": offsets.height,
        "n_blocks": offsets["block"].n_unique(),
        "along_range": (float(offsets["along"].min()), float(offsets["along"].max())),
        "n_spectra": spectra.height,
        "n_spectra_sca": spectra["sca"].n_unique(),
        "spec_dF146": float((spectra["irtf_syn_F146"] - spectra["cat_F146"]).median()),
        "b_nmad": _nmad(expo["b"]),
        "aperture": float(np.median([np.nanmedian(a[inner]) for a in cal.aperture.values()])),
        "grey": cal.grey,
        "flux_steps": flux_steps,
        "dmag_after": flux_steps["aperture + shape"] + 2.5 * np.log10(cal.grey),
        "blk": {c: float(blocks[f"rms_{c}"].median()) for c in ("none", "all blocks", "other blocks")},
        "n_better": int((blocks["rms_all blocks"] < blocks["rms_none"]).sum()),
        "k_block": float(np.median(_k[_band])),
        "k_dev": float(np.nanmax(np.abs(cal.shape[inner] - 1))),
        "rip_K": 100 * _ripple["median_rms_heldout_K_predictable"],
        "rip_pred": 100 * _ripple["median_rms_heldout_ripple_interpolated"],
        "rdet": {k: 100 * _rdet[f"median_rms_{k}"] for k in ("K", "common", "drift")},
        "rdet_floor": 100 * _rdet["median_noise_floor"],
        "rnew": {k: 100 * float(_new[f"rms_{k}"].median()) for k in ("K", "common", "drift")},
        "rnew_floor": 100 * float(_new["noise_floor"].median()),
        # per block, median over all detectors: blocks where each ripple model leaves more than K alone
        "rblk_worse": {
            c: int((_m[f"rms_{c}"] > _m["rms_K"]).sum())
            for _m in [rtest.group_by("block").agg(pl.col("rms_K", "rms_common", "rms_drift").median())]
            for c in ("common", "drift")
        },
        "rblk_n": rtest["block"].n_unique(),
        # the common ripple before the dryout (segment 0) and in the block after it
        "rip_D": _rec["path_difference_um"],
        "rip_dphi": float(
            np.degrees(
                [b["phase_rad"] for b in _rec["blocks"] if b["segment"] == 0][-1]
                - [b["phase_rad"] for b in _rec["blocks"] if b["segment"] == 0][0]
            )
        ),
        "rip_days": float(
            [b["mjd"] for b in _rec["blocks"] if b["segment"] == 0][-1] - _rec["blocks"][0]["mjd"]
        ),
        "rip_amp": (
            100 * min(b["amplitude"] for b in _rec["blocks"] if b["segment"] == 0),
            100 * max(b["amplitude"] for b in _rec["blocks"] if b["segment"] == 0),
        ),
        "rip_phase_first": float(np.degrees(_rec["blocks"][0]["phase_rad"])),
        "rip_span": float(_rec["blocks"][-1]["mjd"] - _rec["blocks"][0]["mjd"]),
        "rip_phase_after": float(np.degrees(_rec["blocks"][-1]["phase_rad"])),
        "rnew_n": _new.height,
        "rnew_better": int((_new["rms_common"] < _new["rms_K"]).sum()),
        "n_sens_R": len(_err_R),
        "err_K": 100 * float(np.median(_err_K)),
        "err_R": 100 * float(np.median(_err_R)),
    }
    return (
        alld,
        blocks,
        cal,
        curves,
        flux_steps,
        inner,
        lam,
        nums,
        offsets,
        resid,
        ripple_rec,
        rtest,
        spectra,
    )


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _n = nums
    mo.md(rf"""
    # Results recap

    We analyzed Roman Wide Field Instrument (WFI) slitless prism exposures from commissioning program 1042 in
    EDF-N (Euclid Deep Field North). The prism spreads each star's light into a spectrum; the trace is that
    spectrum's path on a detector, and across/along dispersion runs perpendicular/parallel to it. One SCA is one
    detector, an observing block is a group of consecutive exposures, and the Level 2 files are the calibrated
    exposures we measure. Catalogue magnitudes use the F146 band, centred at 1.46 µm.

    /// admonition | BLUF / TL;DR
        type: abstract

    What two and a half days on the public Roman WFI commissioning data taught us, with links to the pages
    that show the evidence.

    - **The prism trace model needed a correction, and has one.** The ground model of `roman_disperser` misplaces
      the traces by up to {_n["ground_max_along"]:.0f} px; a focal-plane polynomial brings them to
      {_n["res_across"]:.2f} px across and {_n["res_along"]:.2f} px along the dispersion (NMAD, all 18 detectors).
      Each exposure then needs one along-dispersion offset, common to the focal plane
      ({_n["along_range"][0]:+.1f} to {_n["along_range"][1]:+.1f} px on detector 1).
    - **Prism spectra can be extracted and flux-calibrated.** {_n["n_spectra"]} isolated stars on
      {_n["n_spectra_sca"]} detectors, fitted to the noise by observed stellar templates ({cite("rayner2009")}).
      With the pre-flight sensitivity and the detector gain, the brightness inferred from each spectrum agrees
      with the catalogue's F146 magnitude to {abs(_n["spec_dF146"]):.2f} mag.
    - **An empirical calibration improves it.** Extraction adds up light inside a fixed box around each trace and
      misses some of it. The aperture fraction recovers that lost light. The grey factor $G$ corrects the overall
      level, off by the same factor at every wavelength. The shape correction $K(\lambda)$ corrects the wavelength
      dependence, which differs from the pre-flight curve. In this data set the box misses
      {100 * (1 - _n["aperture"]):.0f} % of the light, $G = {_n["grey"]:.3f}$, and $K(\lambda)$ reaches
      {100 * _n["k_dev"]:.0f} %. Together these terms give a new sensitivity curve, the counts-to-flux conversion as a
      function of wavelength, delivered for the disperser. On held-out stars this calibration reduces the shape error from
      {100 * _n["blk"]["none"]:.1f} to {100 * _n["blk"]["all blocks"]:.1f} % per observing block.
    - **The sensitivity drifts with time, because of ice on the detectors.** A thin film of ice builds up on
      all WFI detectors and is removed by warming them ({cite("stsci2026b")}); program 1042 was designed to
      monitor it ({cite("stsci2026a")}). The ice does not absorb noticeably at this thickness. It adds a layer to
      the detectors' anti-reflection coating, which works like an interference filter, so the sensitivity gains
      a 1–2 % ripple in wavelength whose crests move as the ice thickens (Figure 7). We measure exactly that: the
      ripple's phase advances by {_n["rip_dphi"]:.0f}° in {_n["rip_days"]:.0f} days, at a different rate on each
      detector, and is back near its start after the WFI dryout of 20 November 2026 (Figure 8). Predicted from
      the other blocks of the same ice-accumulation period, the ripple corrects a block's shape to
      {_n["rip_pred"]:.1f} % instead of {_n["rip_K"]:.1f} %.
    - **The ripple model holds beyond the data it was built from.** On the 13 detectors not used to build it,
      it lowers the block-to-block departure from {_n["rnew"]["K"]:.2f} to {_n["rnew"]["common"]:.2f} % (median,
      block left out); with each detector's own amplitude scale, phase offset and phase drift, to
      {_n["rnew"]["drift"]:.2f} %, against a noise floor of {_n["rnew_floor"]:.2f} % (Figure 9). On 50 single
      held-out stars spanning the colour range, the spread between blocks falls from 1.62 to 1.25 %.
      Sensitivity files per detector and observing block apply it; their uncertainty is {_n["err_R"]:.2f} %
      against {_n["err_K"]:.2f} % for the time-averaged files (1.0–1.6 µm, median).
    - **What we do not understand.** Each exposure has its own flux scale. This is a multiplicative offset that
      makes all spectra in that exposure brighter or fainter by the same factor, and it varies by
      {100 * _n["b_nmad"]:.1f} % across exposures. The scatter is larger when the pointings spread over several
      detectors; the Level 2 data have no flat field applied.
    - **Catalogues (COSMOS).** The `is_star` flag is clean to F158 ≈ 23. Roman F158 is 0.09 mag fainter than
      UltraVISTA H for bright galaxies, of which 0.035 mag is a galaxy-only residual we cannot explain.
    ///
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _n = nums
    mo.md(rf"""
    ## 1. Results at a glance

    | Question | Answer | Status | Page |
    |---|---|---|---|
    | What are the public data? | roman-comm-cat v0.1 catalogues (five fields, about 5.2 million sources) and Level 2 prism exposures of program 1042 (EDF-N) | n/a | [roman-comm-cat](datasets/roman_comm_cat.md), [prism exposure](datasets/mast_l2_prism_1042.md), [WFI overview](roman_wfi.md) |
    | Is the ground prism trace model right? | Right shape and length, wrong place: up to {_n["ground_max_across"]:.0f} px across and {_n["ground_max_along"]:.0f} px along the dispersion | settled | [SCA 1](analysis/prism_trace_correction.md), [all detectors](analysis/prism_trace_correction_fpa.md) |
    | Can it be corrected? | Order-4 focal-plane polynomial in the `roman_disperser` format: {_n["res_across"]:.2f} px across, {_n["res_along"]:.2f} px along ({_n["n_trace_stars"]} stars, {_n["n_trace_sca"]} detectors) | settled | [all detectors](analysis/prism_trace_correction_fpa.md) |
    | Is the trace stable between exposures? | Across: yes. Along: one offset per exposure, the same on all detectors ({_n["along_range"][0]:+.1f} to {_n["along_range"][1]:+.1f} px) | settled; cause open | [trace stability](analysis/prism_stability_1042.md) |
    | Can stars be extracted and calibrated? | {_n["n_spectra"]} stars; gain conversion required; IRTF ({cite("rayner2009")}) and BT-Settl ({cite("allard2012")}) templates fit to the noise; F146 within {abs(_n["spec_dF146"]):.2f} mag | settled | [prism spectra](analysis/prism_spectra_1042.md), [explorer](analysis/prism_spectra_explorer.md) |
    | Do spectra repeat between exposures? | Shape to about 2 % per 0.01 µm; a per-exposure flux scale ({100 * _n["b_nmad"]:.1f} % NMAD) | settled; cause open | [repeat spectra](analysis/prism_repeats_1042.md) |
    | Can the calibration be improved? | Aperture fraction ({_n["aperture"]:.3f}), grey factor ({_n["grey"]:.3f}), shape $K$: {100 * _n["blk"]["none"]:.1f} → {100 * _n["blk"]["all blocks"]:.1f} % per block | settled; about 1 % left | [empirical calibration](analysis/prism_calibration_1042.md) |
    | Why does the shape change between blocks? | A ripple in $1/\lambda$ drifting steadily in time at detector-dependent rates, reset by the 20 November dryout; not absorption bands or a wavelength shift; the interference signature of the documented ice film ({cite("stsci2026b")}) on the anti-reflection-coated detectors ({cite("mosby2020", "Section 2.2")}), as on Euclid's NISP ({cite("euclid2026")}) | measured; consistent with ice, not modelled | [time-dependent sensitivity](analysis/prism_ripple_1042.md) |
    | Can the drift be calibrated? | Ripple amplitude and phase interpolated in time: {_n["rip_K"]:.1f} → {_n["rip_pred"]:.1f} % on held-out stars, within one ice-accumulation period (not across the dryout); on all 18 detectors, with a per-detector amplitude, phase offset and drift, {_n["rdet"]["K"]:.2f} → {_n["rdet"]["drift"]:.2f} % per detector and block (noise floor {_n["rdet_floor"]:.2f} %) | settled | [time-dependent sensitivity](analysis/prism_ripple_1042.md) |
    | Does it hold on detectors and stars not used to build it? | On the 13 other detectors the common ripple beats $K$ alone in {_n["rnew_better"]} of {_n["rnew_n"]} detector-blocks ({_n["rnew"]["K"]:.2f} → {_n["rnew"]["common"]:.2f} %); each detector has its own phase, as expected from individual anti-reflection stacks and ice rates ({cite("euclid2026", "Section 5.5.2")}). On 50 single held-out stars across the colour range: 1.62 → 1.30 % (common) → 1.25 % (per detector) | settled | [time-dependent sensitivity, Section 6.2](analysis/prism_ripple_1042.md), [star by star](analysis/prism_ripple_stars_1042.md) |
    | Is there a sensitivity file for each date? | {_n["n_sens_R"]} files, one per detector and observing block, in the disperser's layout, next to the unchanged time-averaged files; `ERROR` {_n["err_K"]:.2f} → {_n["err_R"]:.2f} % (1.0–1.6 µm, median); `roman_hack.calibration.RippleModel` for any date | settled, within program 1042 | [time-dependent sensitivity, Section 6.3](analysis/prism_ripple_1042.md) |
    | How do the COSMOS catalogue magnitudes compare? | F158 − H = +0.09 mag for bright galaxies: colour term +0.04, zero point +0.015, galaxy-only residual +0.035 | residual open | [COSMOS first look](datasets/roman_comm_cat_cosmos.md), [F158 against H](analysis/cosmos_f158_vs_h.md) |
    | Is `is_star` clean? | Yes to F158 ≈ 23 (4–7 % off the stellar locus at 19–23) | settled | [is_star](analysis/cosmos_is_star.md) |

    ## 2. Key figures

    This page regenerates each figure from the saved products; the linked pages show the full analysis.

    ### 2.1 Where the spectra fall on the detectors
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, np, plt, resid):
    fig_trace, (_a, _b) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": (1.3, 1)})
    _xi, _eta = resid["xi"].to_numpy(), resid["eta"].to_numpy()
    _sc = _a.scatter(_xi, _eta, c=resid["dy"].to_numpy(), s=9, cmap="viridis")
    plt.colorbar(_sc, ax=_a, label="ground-model error along\nthe dispersion (px)")
    _a.set(xlabel="focal-plane ξ (deg)", ylabel="focal-plane η (deg)", aspect="equal")
    _a.set_title("before: ground model, 18 detectors", fontsize=9.5)
    _bins = np.linspace(-2, 2, 81)
    _b.hist((resid["dx"] - resid["corr_dx"]).to_numpy(), bins=_bins, color=BLUE, alpha=0.7, label="across")
    _b.hist((resid["dy"] - resid["corr_dy"]).to_numpy(), bins=_bins, color=ORANGE, alpha=0.6, label="along")
    _b.axvline(0, color=MUTED, lw=0.8)
    _b.set(xlabel="trace position − corrected model (px)", ylabel="stars")
    _b.set_title("after: focal-plane correction", fontsize=9.5)
    _b.legend(fontsize=8)
    fig_trace.tight_layout()
    fig_trace
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 1. The prism trace model. Left: how far the ground model misplaces each star's trace along the
    dispersion, over the focal plane ({nums["n_trace_stars"]} stars on {nums["n_trace_sca"]} detectors). Right: the
    trace positions of the same stars against the corrected model, across and along the dispersion; the fit
    scatter is {nums["res_across"]:.2f} px across and {nums["res_along"]:.2f} px along (stored with the model). From the [all-detector correction](analysis/prism_trace_correction_fpa.md).*
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, offsets, plt):
    fig_stab, _a = plt.subplots(figsize=(9, 3.2))
    _t0 = float(offsets["mjd"].min())
    _blocks = sorted(offsets["block"].unique().to_list())
    _cm = plt.get_cmap("viridis", len(_blocks))
    for _i, _bl in enumerate(_blocks):
        _q = offsets.filter(offsets["block"] == _bl)
        _a.scatter(_q["mjd"] - _t0, _q["along"], s=16, color=_cm(_i), label=_bl[-5:])
    _a.axhline(0, color=MUTED, lw=0.8)
    _a.set(xlabel="days since the first exposure", ylabel="along-dispersion offset,\ndetector 1 (px)")
    _a.legend(
        fontsize=7,
        ncol=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        title="observing block",
        title_fontsize=7,
    )
    fig_stab.tight_layout()
    fig_stab
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 2. The along-dispersion trace offset of each of the {nums["n_exp"]} exposures, measured against the
    corrected model and coloured by observing block (groups of consecutive exposures, days apart). The figure shows
    detector 1 as an example; the other detectors show the same offsets, a translation of the whole focal plane
    that we fit per exposure. From the [trace stability](analysis/prism_stability_1042.md) page.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 The spectra
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, annotate_features, np, plt, sequence_stack, spectra):
    _grid = np.arange(0.80, 1.80, 0.005)
    _sorted, _img = sequence_stack(spectra, _grid)
    fig_seq, (_n, _a) = plt.subplots(
        2, 1, figsize=(9, 5.0), sharex=True, gridspec_kw={"height_ratios": [1, 5.5]}, layout="constrained"
    )
    _im = _a.imshow(
        _img,
        aspect="auto",
        origin="lower",
        extent=(_grid[0], _grid[-1], 0, _img.shape[0]),
        cmap="magma",
        vmin=0.3,
        vmax=1.9,
        interpolation="nearest",
    )
    fig_seq.colorbar(_im, ax=[_n, _a], label="$f_\\lambda$ / mean over 1.0–1.6 µm", shrink=0.85)
    _a.set(xlabel="wavelength (µm)", ylabel="star, sorted by $m_{062} - m_{184}$\n(blue at the bottom)")
    _a.grid(False)
    # features of the cool stars (top rows), identified with the IRTF library (roman_hack.spectra_plots)
    annotate_features(_n, _a, rows=(0.72 * _img.shape[0], _img.shape[0]))
    _n.text(
        1.79, 0.75, "features of the cool stars (top rows)", ha="right", va="bottom", fontsize=8, color=MUTED
    )
    fig_seq
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    mo.md(rf"""
    *Figure 3. The {nums["n_spectra"]} extracted and flux-calibrated stars of a representative exposure, one row
    each, sorted by catalogue colour: from hot stars falling steeply with wavelength (bottom) to M dwarfs (top).
    Marked above: the features visible in the cool stars at the prism's resolution, identified with the IRTF
    library ({cite("rayner2009")}; {cite("cushing2005")}): the Ca II triplet blended with TiO (0.85–0.87 µm), the
    FeH bands at 0.99 µm (Wing–Ford) and 1.19–1.20 µm (blended with K I 1.17 µm), the Na I doublet (1.14 µm),
    the K I doublet (1.24–1.25 µm), and the broad water bands (1.1–1.2 and 1.33–1.5 µm), whose blue edge at
    1.33 µm is the sharpest feature of the coolest stars. Weaker dips near 1.48 and 1.64 µm in the coolest
    stars are not identified here. The hot stars show no lines at this resolution. From the [prism spectra](analysis/prism_spectra_1042.md) page; browse them in the
    [explorer](analysis/prism_spectra_explorer.md).*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Calibrating the flux
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, ORANGE, cal, flux_steps, np, plt):
    _steps = [
        ("pre-flight\ncalibration", flux_steps["pre-flight"], GREY),
        ("÷ aperture\nfraction $A_d$", flux_steps["aperture"], BLUE),
        ("÷ shape\ncorrection $K$", flux_steps["aperture + shape"], "#7a4fd0"),
        (
            f"÷ grey factor\n$G$ = {cal.grey:.3f}",
            flux_steps["aperture + shape"] + 2.5 * np.log10(cal.grey),
            ORANGE,
        ),
    ]
    fig_flux, _a = plt.subplots(figsize=(7.5, 3.2))
    for _i, (_lab, _m, _c) in enumerate(_steps):
        _v = 10 ** (-0.4 * _m)
        _a.bar(_i, _v - 1, bottom=1, color=_c, width=0.6)
        _a.text(_i, max(_v, 1) + 0.004, f"{_v:.3f}", ha="center", fontsize=9)
    _a.axhline(1, color=MUTED, lw=1)
    _a.set(
        xticks=range(4),
        xticklabels=[s[0] for s in _steps],
        ylabel="spectrum / catalogue flux\n(median, F146)",
        ylim=(0.97, 1.18),
    )
    _a.tick_params(axis="x", labelsize=8.5)
    fig_flux.tight_layout()
    fig_flux
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 4. The flux scale of held-out stars (not used to derive the corrections), defined as spectrum flux
    divided by catalogue F146 flux, as we apply each correction of the empirical calibration: recover the light
    missed by the extraction box (aperture fraction), fix the wavelength dependence (shape correction $K$), and
    set the overall level (grey factor $G$). A value of 1 means the inferred brightness matches the catalogue. From
    the [empirical calibration](analysis/prism_calibration_1042.md), Section 4.*
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, ORANGE, cal, curves, inner, lam, plt):
    _k = cal.shape
    _blk, _stat = curves["k_block"].to_numpy(), curves["k_stat"].to_numpy()
    fig_k, _a = plt.subplots(figsize=(7.5, 3.2))
    _a.fill_between(
        lam[inner],
        (_k - _blk)[inner],
        (_k + _blk)[inner],
        color=ORANGE,
        alpha=0.2,
        lw=0,
        label="± block-to-block scatter",
    )
    _a.fill_between(
        lam[inner],
        (_k - 3 * _stat)[inner],
        (_k + 3 * _stat)[inner],
        color=ORANGE,
        alpha=0.6,
        lw=0,
        label="± 3 × statistical",
    )
    _a.plot(lam[inner], _k[inner], color=ORANGE, lw=1.8, label="$K$")
    _a.axhline(1, color=MUTED, lw=0.8)
    _a.set(
        xlabel="wavelength (µm)",
        ylabel="$K$ = empirical / ($G$ × pre-flight)\nsensitivity",
        ylim=(0.93, 1.05),
    )
    _a.legend(fontsize=7.5, loc="lower center", ncol=3)
    fig_k.tight_layout()
    fig_k
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 5. The shape correction of the pre-flight sensitivity. $K(\lambda)$ adjusts how the sensitivity varies
    with wavelength and the grey factor $G$ sets its overall level, so the empirical sensitivity is
    $S_\mathrm{{emp}} = G\,K(\lambda)\,S(\lambda)$ with $G = {nums["grey"]:.3f}$. The changes between observing
    blocks ({100 * nums["k_block"]:.1f} %, light band) set its uncertainty for one exposure, not the number of
    stars (dark band). From the [empirical calibration](analysis/prism_calibration_1042.md), Section 5.3.*
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, ORANGE, blocks, np, plt):
    fig_blk, _a = plt.subplots(figsize=(8, 3.3))
    _x = np.arange(blocks.height)
    for _i in _x:
        _a.plot(
            [_i, _i],
            [100 * blocks["rms_none"][int(_i)], 100 * blocks["rms_all blocks"][int(_i)]],
            color=MUTED,
            lw=1,
            zorder=1,
        )
    _a.scatter(
        _x, 100 * blocks["rms_none"].to_numpy(), s=40, color=GREY, label="pre-flight sensitivity", zorder=3
    )
    _a.scatter(
        _x,
        100 * blocks["rms_all blocks"].to_numpy(),
        s=40,
        color=ORANGE,
        label="empirical sensitivity",
        zorder=3,
    )
    _a.set(
        xticks=_x, xlabel="observing block", ylabel="shape residual of\nheld-out spectra (%)", ylim=(0, 3.6)
    )
    _a.set_xticklabels([b[-5:] for b in blocks["block"]], fontsize=8)
    _a.legend(fontsize=8, loc="upper center", ncol=2)
    fig_blk.tight_layout()
    fig_blk
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 6. Cross-validation of the empirical sensitivity, block by block: how far the median spectrum of each
    block's held-out stars is from its templates (rms about 1, 0.85 to 1.72 µm). It improves
    {nums["n_better"]} of the {nums["n_blocks"]} blocks, from {100 * nums["blk"]["none"]:.1f} to
    {100 * nums["blk"]["all blocks"]:.1f} % (median). For a single spectrum the gain is smaller: the difference
    between a star and its best template (2 to 3 %) is as large as the correction. From the
    [empirical calibration](analysis/prism_calibration_1042.md), Section 5.4.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _n = nums
    mo.md(rf"""
    ### 2.4 Ice on the detectors, and the ripple it makes

    The calibration of Section 2.3 is an average over the {_n["rip_span"]:.0f} days of program 1042. The sensitivity does change
    within that time, and the reason is ice. Step by step:

    1. **Ice builds up on the detectors.** STScI reports that "All WFI commissioning data are affected by a
       thin film of ice" on the detectors, which grows with time since the last removal; periodic
       decontaminations, which warm the focal plane, keep it below 300 nm, and longer dryouts remove more
       ({cite("stsci2026b")}). One dryout started on 20 November 2026, between our last two observing blocks.
       Program 1042 was designed to monitor this ice with repeated prism spectra of the same stars
       ({cite("stsci2026a")}).
    2. **Ice changes the sensitivity by interference, not by absorption.** Each detector carries an
       anti-reflection coating, a stack of thin layers that "functions analogously to an interference filter"
       ({cite("mosby2020", "Section 2.2")}). Ice on top adds one more layer to that stack
       ({cite("terry2026", "Section 4.2")}). Light reflected at each interface interferes, so the fraction of
       light that enters the detector oscillates with wavelength: a ripple, periodic in $1/\lambda$
       (Figure 7a). As the ice thickens, the optical path grows and the crests move to longer wavelengths.
       Absorption is too weak to matter: 300 nm of ice would absorb about 0.14 % at its strongest band in the
       prism range (1.5 µm; [time-dependent sensitivity](analysis/prism_ripple_1042.md), Section 2).
    3. **That is what the data show.** Each observing block's shape correction, divided by the average one, is a
       ripple of {_n["rip_amp"][0]:.1f}–{_n["rip_amp"][1]:.1f} % amplitude, with one period every
       $\Delta(1/\lambda) = 1/D$, $D = {_n["rip_D"]:.2f}$ µm, the same in all blocks; its crests sit at
       different wavelengths in each block (Figure 7b). There is no dip growing at 1.5 µm.
    4. **The ripple's phase is a clock of the ice** (Figure 8). It advances by {_n["rip_dphi"]:.0f}° in
       {_n["rip_days"]:.0f} days, at a different rate on each detector, and after the dryout it is back near
       its start ({_n["rip_phase_after"]:.0f}° against {_n["rip_phase_first"]:.0f}° in the first block). Euclid
       sees the same on its near-infrared detectors: fringes that are "detector-dependent because of the
       individual AR coating stacks and differential ice-deposition rates" ({cite("euclid2026", "Section 5.5.2")}).
    5. **So it can be calibrated**, within one ice-accumulation period (Figure 9): interpolate the ripple to the
       date of an exposure, with each detector's own parameters, and divide it out.

    The period of the ripple is set mostly by the coating, not by the ice: 300 nm of ice alone would give a
    period about three times longer. We have not modelled the coating, whose design is proprietary; the
    [time-dependent sensitivity](analysis/prism_ripple_1042.md) page (Sections 2 to 5) gives the details.
    """)
    return


@app.cell(hide_code=True)
def _(ripple_rec):
    from roman_hack.ripple_plots import ice_figure

    fig_ice = ice_figure(ripple_rec)
    fig_ice
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 7. How ice changes the sensitivity. (a) Schematic, not to scale: light reflected at the top of the
    ice film, at the interfaces of the anti-reflection coating and at the detector surface interferes, so the
    fraction of light detected oscillates with wavelength; the thicker the ice, the longer the optical path and
    the further the pattern shifts. (b) The ripple fitted to the data, relative to the time-averaged
    sensitivity, in the first block, a middle one and the last one before the dryout (solid), and in the block
    after it (dashed). The dots follow one crest from day 0 to day 26. From the
    [time-dependent sensitivity](analysis/prism_ripple_1042.md) page, Sections 2 to 4.*
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, alld, np, pl, plt, ripple_rec):
    _bl = ripple_rec["blocks"]
    _t0 = _bl[0]["mjd"]
    _cday = np.array([b["mjd"] - _t0 for b in _bl])
    _cph = np.degrees([b["phase_rad"] for b in _bl])
    _cseg = np.array([b["segment"] for b in _bl])
    _dry = ripple_rec["ice_removals"][0]["mjd"] - _t0
    fig_phase, _a = plt.subplots(figsize=(8.5, 3.8))
    for _sca in range(1, 19):
        _g = alld.filter(pl.col("sca") == _sca).sort("day")
        for _seg in (0, 1):
            _h = _g.filter(pl.col("segment") == _seg)
            if _h.height == 0:
                continue
            _ph = np.degrees(np.unwrap(np.radians(_h["phase_deg"].to_numpy())))
            # phases are known modulo 360 degrees: place each detector's track next to the common one
            _near = np.argmin(np.abs(_cday[_cseg == _seg][:, None] - _h["day"].to_numpy()[None, :]), axis=0)
            _ph = _ph + 360 * np.round((_cph[_cseg == _seg][_near] - _ph).mean() / 360)
            _a.plot(_h["day"], _ph, "-o", color=GREY, lw=0.8, ms=2.5, alpha=0.7, zorder=1)
    for _seg in (0, 1):
        _m = _cseg == _seg
        _a.plot(
            _cday[_m],
            _cph[_m],
            "-o",
            color=BLUE,
            lw=2.2,
            ms=6,
            zorder=3,
            label="common ripple (detectors 1, 7, 9, 16, 18)" if _seg == 0 else None,
        )
    _a.plot([], [], "-o", color=GREY, lw=0.8, ms=2.5, label="each of the 18 detectors")
    _a.axvline(_dry, color=MUTED, ls="--", lw=1)
    _a.text(_dry + 0.5, _a.get_ylim()[0] + 10, "WFI dryout\nstarts", fontsize=8, color=MUTED, va="bottom")
    _a.set(xlabel="days since the first observing block", ylabel="ripple phase $\\phi$ (degrees)")
    _a.legend(fontsize=8, loc="upper left")
    fig_phase.tight_layout()
    fig_phase
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 8. The ripple's phase against time: the position of its crests, which moves as the ice grows. Blue:
    the common ripple; grey: each detector separately. Before the dryout the phase advances on every detector,
    at its own rate ({nums["rip_dphi"]:.0f}° in {nums["rip_days"]:.0f} days for the common ripple, which follows
    detector 1, the one with the most stars); after it, every detector is back near its starting phase. The
    phase is known modulo 360°; each detector's track is drawn next to the common one. From the
    [time-dependent sensitivity](analysis/prism_ripple_1042.md) page, Sections 4 and 6.2.*
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, ORANGE, np, pl, plt, rtest):
    # ripple page, Section 6.2: median over detectors of each block's departure, block left out
    _new = rtest.filter(~pl.col("sca").is_in([1, 7, 9, 16, 18]))
    fig_rip, _ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for _a, _t, _title in (
        (_ax[0], rtest, "(a) all 18 detectors"),
        (_ax[1], _new, "(b) the 13 detectors not used to build the ripple"),
    ):
        _m = (
            _t.group_by("block", "day")
            .agg(pl.col("rms_K", "rms_common", "rms_drift", "noise_floor").median())
            .sort("day")
        )
        _d = _m["day"].to_numpy()
        _a.fill_between(
            _d, 0, 100 * _m["noise_floor"].to_numpy(), color=GREY, alpha=0.25, lw=0, label="noise floor"
        )
        for _c, _col, _lab, _mk in (
            ("rms_K", GREY, "time-averaged $K$", "o"),
            ("rms_common", BLUE, "common ripple", "s"),
            ("rms_drift", ORANGE, "per-detector ripple", "D"),
        ):
            _a.plot(_d, 100 * _m[_c].to_numpy(), "-" + _mk, color=_col, ms=5, lw=1.3, label=_lab)
        _top = 100 * float(_m.select(pl.max_horizontal("rms_K", "rms_common", "rms_drift")).max().item())
        _a.set(xlabel="days since the first block", ylim=(0, 1.1 * _top))
        _a.set_title(_title, fontsize=9.5, loc="left")
    _ax[0].set_ylabel("departure of a block (%)\nmedian over detectors")
    _ax[1].legend(fontsize=7.5, loc="lower center", ncol=2)
    fig_rip.tight_layout()
    fig_rip
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 9. The drifting ripple as a calibration, tested by leaving each observing block out: how far each
    block's shape departs from the detector's mean over the 8 blocks before the dryout (rms, median over
    detectors), with the time-averaged $K$ only (grey), after dividing by the ripple predicted from the other
    blocks with common parameters (blue) and with each detector's own parameters (orange), and the noise floor
    of the measurement (shaded). (a) All 18 detectors; (b) the 13 detectors whose stars were not used to build
    $K$ or the common ripple: {nums["rnew"]["K"]:.2f} → {nums["rnew"]["common"]:.2f} →
    {nums["rnew"]["drift"]:.2f} % (median). The first and last blocks are predicted by extrapolation when left
    out, so the common ripple does worst there: in (a) it leaves more than $K$ alone in
    {nums["rblk_worse"]["common"]} of the {nums["rblk_n"]} blocks, most at day 26. With each detector's own
    parameters, which follow its drift, the ripple
    {"does better than $K$ in every block" if nums["rblk_worse"]["drift"] == 0 else f"leaves more than $K$ in {nums['rblk_worse']['drift']} blocks"}.
    From the
    [time-dependent sensitivity](analysis/prism_ripple_1042.md) page, Section 6.2.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums, reference_list):
    _refs = reference_list(
        [
            "allard2012",
            "euclid2026",
            "mosby2020",
            "rayner2009",
            "stsci2026a",
            "stsci2026b",
            "terry2026",
        ]
    ).replace("\n", "\n    ")
    _dl = "data/roman_disperser"
    _sens = ", ".join(
        f"[{_n}]({_dl}/sensitivities-prism-empirical-1042/SCA{_n}_prism_sens_emp1042.fits)"
        for _n in range(1, 19)
    )
    mo.md(rf"""
    ## 3. Downloads

    The products to use, with code examples and checks, are on [calibration products](products.md): the
    corrected trace model and version 2 of the sensitivity (rows marked v2). The version 1 files stay for checks.

    | File | What it is | Page |
    |---|---|---|
    | [`Roman_prism_OpticalModel_v0.8_fpacorr.yaml`]({_dl}/Roman_prism_OpticalModel_v0.8_fpacorr.yaml) | corrected prism trace model, loads in `roman_disperser` in place of the ground model | [all-detector correction](analysis/prism_trace_correction_fpa.md) |
    | [`prism_trace_correction_fpa.yaml`]({_dl}/prism_trace_correction_fpa.yaml) | record of the trace correction (coefficient changes, base model checksum) | [all-detector correction](analysis/prism_trace_correction_fpa.md) |
    | [`prism_calibration_1042.yaml`]({_dl}/prism_calibration_1042.yaml) | empirical calibration: aperture fraction per detector, $K$, $G$, provenance (`roman_hack.calibration.EmpiricalCalibration.read`) | [empirical calibration](analysis/prism_calibration_1042.md) |
    | [`prism_ripple_1042.yaml`]({_dl}/prism_ripple_1042.yaml) | time-dependent ripple of the sensitivity shape: path difference, amplitude and phase per observing block, and per-detector scale, phase offset and drift for all 18 detectors (`roman_hack.calibration.RippleModel`) | [time-dependent sensitivity](analysis/prism_ripple_1042.md) |
    | [`prism_sensitivity_1042_v2.yaml`]({_dl}/prism_sensitivity_1042_v2.yaml) | **v2**: time-dependent sensitivity model, shape and ripple fitted together (`roman_hack.sensitivity.PrismSensitivity.read`) | [calibration products](products.md) |
    | [`sensitivities-prism-v2-1042.tar.gz`]({_dl}/sensitivities-prism-v2-1042.tar.gz) | **v2**: sensitivity folders that `roman_disperser` reads directly (`sensitivity_map.yaml`): time-averaged, and one per observing block | [calibration products](products.md) |
    | [`sensitivities-prism-empirical-1042.tar.gz`]({_dl}/sensitivities-prism-empirical-1042/sensitivities-prism-empirical-1042.tar.gz) | v1: empirical sensitivity $G\,K\,S$, 18 detectors, in the layout of the pre-flight files, with an `ERROR` column | [empirical calibration, Section 5.5](analysis/prism_calibration_1042.md) |
    | Single detectors: {_sens} | the same files, one per detector | |
    | [`sensitivities-prism-ripple-1042.tar.gz`]({_dl}/sensitivities-prism-ripple-1042/sensitivities-prism-ripple-1042.tar.gz) | v1: time-dependent version, $G\,K\,S$ times the ripple of each detector, one file per detector and observing block (18 × 9), same layout | [time-dependent sensitivity, Section 6.3](analysis/prism_ripple_1042.md) |

    The along-dispersion offset of each exposure (Figure 2) is not in these files: an extraction has to measure it,
    or take it from `products/roman_disperser/prism_stability_1042.parquet`.

    ## 4. Open questions

    | Question | What we know | What would settle it |
    |---|---|---|
    | How much ice, and how does it make the ripple? | A ripple in $1/\lambda$ whose phase advances at detector-dependent rates and resets at the dryout; its near-constant period points to the anti-reflection stack ({cite("mosby2020", "Section 2.2")}) under a thin ice film; it is fitted per detector, and wide passes, where stars change detector between exposures, leave more (ripple page, Section 8) | a model of ice on the (proprietary) anti-reflection stack; decontamination dates; a chromatic ice correction, expected by January 2027 ({cite("terry2026", "Section 4.2")}) |
    | What sets the per-exposure flux scale ({100 * nums["b_nmad"]:.1f} %)? | Larger (1.1 %) when the pointings of a pass spread over several detectors than in small dithers (0.4 %); not the aperture, sky, jitter or sequence; no flat field applied to Level 2 | a joint fit of star, exposure and detector-position terms over all detectors |
    | Why do the traces shift along the dispersion from exposure to exposure? | A rigid focal-plane translation, up to 0.36″; block offsets plus a few exposures that repeat with the guiding | a direct image in the same guiding, to separate the attitude from the element wheel |
    | What is the +0.035 mag galaxy-only F158 − H residual in COSMOS? | Not magnitude, colour, size, surface brightness or redshift; stars at the same brightness do not show it | image-level photometry of the same galaxies in both bands |

    ## 5. How to reproduce

    We cache downloaded data under `data/` (not versioned). The scripts write their products to
    `products/roman_disperser/`, the saved-products folder that regenerates the figures above. In order:

    ```bash
    uv run python scripts/fetch_mast_1042.py                  # program 1042 Level 2 prism files
    uv run python scripts/fetch_stellar_libraries.py          # IRTF, Pickles, BT-Settl templates
    uv run python scripts/build_prism_correction.py           # trace correction, detector 1
    uv run python scripts/build_prism_correction_fpa.py       # trace correction, all detectors
    uv run python scripts/prism_stability_1042.py             # offsets of all exposures
    uv run python scripts/build_prism_spectra.py              # extraction and template fits
    uv run python scripts/build_prism_repeats.py              # repeat spectra
    uv run python scripts/build_prism_aperture.py             # curve of growth
    uv run python scripts/build_prism_calibration.py          # empirical calibration and tests
    uv run python scripts/build_prism_sensitivity_empirical.py  # sensitivity files for the disperser
    uv run python scripts/build_prism_repeats.py --other-detectors  # repeat spectra, the other 13 detectors
    uv run python scripts/build_prism_ripple.py               # time-dependent ripple of the sensitivity
    uv run python scripts/build_prism_sensitivity_ripple.py   # per-block sensitivity files
    uv run python scripts/build_figures.py                    # static figures
    ```

    Then build this site with
    `uv run --isolated --no-group editor --group docs marimo-book build -b docs/book.yml`.

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
