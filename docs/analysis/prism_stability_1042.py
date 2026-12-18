import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from roman_hack.paths import PROJECT_ROOT
    from roman_hack.references import cite, reference_list

    BLUE, ORANGE = "#257de0", "#f47230"
    INK, MUTED, GRID = "#1d1d1f", "#6b6b70", "#e3e3e6"
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )
    PRODUCTS = PROJECT_ROOT / "products" / "roman_disperser"
    return BLUE, MUTED, ORANGE, PRODUCTS, cite, mo, np, pl, plt, reference_list


@app.cell(hide_code=True)
def _(PRODUCTS, np, pl):
    from astropy.time import Time

    stab = pl.read_parquet(PRODUCTS / "prism_stability_1042.parquet")
    stab_exp = (
        stab.group_by("exposure")
        .agg(
            pl.col("mjd", "block", "pointing", "guide_star_id", "guide_window_x", "jitter_major").first(),
            pl.len().alias("n"),
            pl.col("res_dx").median().alias("across"),
            pl.col("res_red").median().alias("along"),
            pl.col("res_blue").median().alias("blue"),
            (1.4826 * (pl.col("res_dx") - pl.col("res_dx").median()).abs().median() / pl.len().sqrt()).alias(
                "e_across"
            ),
            (
                1.4826 * (pl.col("res_red") - pl.col("res_red").median()).abs().median() / pl.len().sqrt()
            ).alias("e_along"),
        )
        .sort("mjd")
        .with_columns(rel=pl.col("along") - pl.col("along").median().over("block"))
        .with_columns(outlier=pl.col("rel").abs() > 1.0)
    )
    stab_blocks = (
        stab_exp.group_by("block")
        .agg(
            pl.len().alias("n"),
            pl.col("mjd").min(),
            pl.col("along").median(),
            pl.col("across").median(),
            pl.col("outlier").sum().alias("n_out"),
        )
        .sort("mjd")
        .with_columns(
            date=pl.col("mjd").map_elements(lambda m: Time(m, format="mjd").iso[:10], return_dtype=pl.String)
        )
    )
    _clean = stab_exp.filter(~pl.col("outlier"))
    stab_nums = {
        "rel_nmad": float(1.4826 * np.median(np.abs(_clean["rel"].to_numpy()))),
        "e_along": float(stab_exp["e_along"].median()),
        "e_across": float(stab_exp["e_across"].median()),
        "n_out": int(stab_exp["outlier"].sum()),
        "out_rel": stab_exp.filter(pl.col("outlier"))["rel"].to_numpy(),
        "across_range": (float(stab_exp["across"].min()), float(stab_exp["across"].max())),
    }
    return stab, stab_blocks, stab_exp, stab_nums


@app.cell(hide_code=True)
def _(PRODUCTS, pl, stab):
    _corners = pl.read_parquet(PRODUCTS / "prism_stability_1042_sca7-9-16-18.parquet")
    _one = stab.filter(pl.col("exposure").is_in(_corners["exposure"].unique().to_list()))
    _both = pl.concat([_c.select("exposure", "sca", "res_dx", "res_red") for _c in (_one, _corners)])
    wcs_sca = _both.group_by("exposure", "sca").agg(
        pl.col("res_red").median().alias("along"), pl.col("res_dx").median().alias("across")
    )
    wcs_exp = (
        wcs_sca.group_by("exposure")
        .agg(
            pl.col("along").mean().alias("along_mean"),
            pl.col("across").mean().alias("across_mean"),
            pl.len().alias("n_sca"),
        )
        .sort("exposure")
    )
    _r = wcs_sca.join(wcs_exp, on="exposure")
    wcs_nums = {
        "n_exp": wcs_exp.height,
        "rms_along": float((_r["along"] - _r["along_mean"]).std()),
        "rms_across": float((_r["across"] - _r["across_mean"]).std()),
        "range": (float(wcs_exp["along_mean"].min()), float(wcs_exp["along_mean"].max())),
    }
    return wcs_exp, wcs_nums, wcs_sca


@app.cell(hide_code=True)
def _(cite, mo, stab, stab_blocks, stab_exp, stab_nums, wcs_nums):
    _b = stab_blocks
    mo.md(rf"""
    # Prism trace stability across exposures

    /// admonition | BLUF / TL;DR
        type: abstract

    We corrected the prism trace model on one exposure. Measured on all {stab_exp.height} prism exposures
    of SCA 1 in program 1042 ({_b["date"][0]} to {_b["date"][-1]}), it holds across the dispersion to
    {max(abs(v) for v in stab_nums["across_range"]):.1f} px. Along the dispersion the whole trace moves:
    by a block-level offset ({_b["along"].min():+.1f} to {_b["along"].max():+.1f} px between {_b.height}
    observing blocks), with {stab_nums["rel_nmad"]:.2f} px scatter inside a block, plus up to 3 px on
    {stab_nums["n_out"]} exposures whose offset repeats with the pointing and its guiding. On the four corner
    detectors (SCA 7, 9, 16, 18) the offset of each exposure is the same as on SCA 1 to
    {wcs_nums["rms_along"]:.2f} px: a rigid translation of the whole focal plane, up to 0.36″. The large
    offsets look like an attitude-knowledge (WCS) error of the exposure; the block offsets could be that or
    a change in the prism's orientation, which a direct image taken in the same guiding would separate.
    **For extraction, fit one along-dispersion offset per exposure, common to all detectors.**
    ///

    **Inputs.** The corrected prism trace model of the
    [focal-plane correction page](prism_trace_correction_fpa.md) and its sub-pixel trace estimators; the
    Level 2 prism `_cal` files of program 1042 ({cite("stsci2026a")};
    [prism exposure page](../datasets/mast_l2_prism_1042.md)):
    SCA 1 of all {stab_exp.height} exposures, and SCA 7, 9, 16 and 18 of the {wcs_nums["n_exp"]} exposures
    of Section 2 (`scripts/fetch_mast_1042.py`, default set and `--set wcs-test`); the EDF-N
    [roman-comm-cat v0.1](../datasets/roman_comm_cat.md) catalogue for positions. Instrument background:
    [the Roman WFI overview](../roman_wfi.md).
    Products, written by `scripts/prism_stability_1042.py` in `products/roman_disperser/`:
    `prism_stability_1042.parquet` (SCA 1) and `prism_stability_1042_sca7-9-16-18.parquet` (corners), one
    row per star and exposure, with the exposure's pointing and guiding metadata.

    **Notation.** *Along*: residual along the dispersion (detector $y$), observed minus corrected model, in
    pixels, anchored on the red sensitivity cut-off; *across*: the same in $x$. Per exposure we take the
    median over its isolated stars; errors are NMAD/√n. NMAD is $1.4826\times$ the median absolute
    deviation. A *block* is an observing block, the first 11 characters of the exposure name; a
    *pointing* is the next 9.
    """)
    return


@app.cell(hide_code=True)
def _(mo, stab, stab_blocks, stab_exp, stab_nums):
    _b = stab_blocks
    mo.md(rf"""
    ## 1. Ninety exposures of SCA 1

    Program 1042 took {stab_exp.height} prism exposures of EDF-N between {_b["date"][0]} and
    {_b["date"][-1]}, in {_b.height} blocks of 4 or 22 dithered pointings (the first 11 characters of the
    exposure name). Several pointings repeat in different blocks with the same RA, Dec and roll. We measure
    detector 1 of every exposure against the corrected model with the sub-pixel estimators of the
    [focal-plane page, §3](prism_trace_correction_fpa.md)
    ({stab.height} star measurements; `scripts/prism_stability_1042.py`). The fit used only exposure
    `{_b["block"][0]}001001001`.

    - **Across the dispersion the model holds:** the median residual of every exposure is between
      {stab_nums["across_range"][0]:+.2f} and {stab_nums["across_range"][1]:+.2f} px (typical error
      {stab_nums["e_across"]:.2f} px).
    - **Along the dispersion the trace moves as a whole.** The blue and red edges shift together, so the
      trace length does not change. The shift has two parts:
        1. *A block offset*, shared by all exposures of a block: block medians range from
           {_b["along"].min():+.2f} to {_b["along"].max():+.2f} px. Around it, the exposures of a block
           scatter by {stab_nums["rel_nmad"]:.2f} px (NMAD; typical error per exposure
           {stab_nums["e_along"]:.2f} px).
        2. *{stab_nums["n_out"]} outlier exposures*, all in the first two blocks, offset by
           {stab_nums["out_rel"].min():+.1f} to {stab_nums["out_rel"].max():+.1f} px from their block. They
           repeat with the pointing *and its guiding*: two pointings observed in both blocks, three days
           apart, give −0.2 / −0.2 px and −3.1 / −3.2 px both times, while a later block at the same
           pointings, guided with a different set of guide stars, has no outlier. Across, six of the seven
           sit at 0 to +0.26 px, above most other exposures (−0.46 to −0.06 px, 10th to 90th percentile).
           Their guiding jitter (50 to 290 mas) is within the range of the other exposures (30 to 290 mas,
           median 50 mas).

    Section 2 shows that the shift is the same on the four corner detectors of the focal plane: the whole
    dispersed image moves, or the whole WCS does.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, np, plt, stab_blocks, stab_exp):
    fig_stab, (_a, _b) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, height_ratios=[2, 1])
    _i = np.arange(stab_exp.height)
    _o = stab_exp["outlier"].to_numpy()
    for _ax, _col, _err in ((_a, "along", "e_along"), (_b, "across", "e_across")):
        _y, _e = stab_exp[_col].to_numpy(), stab_exp[_err].to_numpy()
        _ax.errorbar(_i[~_o], _y[~_o], _e[~_o], fmt="o", ms=4, color=BLUE, elinewidth=1, label="exposure")
        _ax.errorbar(
            _i[_o],
            _y[_o],
            _e[_o],
            fmt="o",
            ms=5,
            color=ORANGE,
            elinewidth=1,
            label="outlier (> 1 px from block)",
        )
        _ax.axhline(0, color=MUTED, lw=0.8)
    _start = 0
    for _k, _r in enumerate(stab_blocks.iter_rows(named=True)):
        _stop = _start + _r["n"]
        _a.hlines(_r["along"], _start - 0.4, _stop - 0.6, color=MUTED, lw=2)
        if _k % 2:
            for _ax in (_a, _b):
                _ax.axvspan(_start - 0.5, _stop - 0.5, color=MUTED, alpha=0.08, lw=0)
        _a.text(
            0.5 * (_start + _stop) - 0.5,
            1.7,
            f"{_r['block'][6:]}\n{_r['date'][5:]}",
            ha="center",
            fontsize=7,
            color=MUTED,
        )
        _start = _stop
    _a.set(ylabel="along dispersion (px)", ylim=(-3.8, 2.2))
    _a.legend(loc="lower right", fontsize=8, ncols=2)
    _b.set(ylabel="across (px)", xlabel="exposure (in time order)", ylim=(-1, 0.6))
    fig_stab.tight_layout()
    fig_stab
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 1. Median residual of the isolated stars against the corrected model, per exposure of detector 1
    (error bars: NMAD/√n). Grey bars: block medians; shaded bands alternate blocks, labelled with the
    block number and date (month-day, 2026). Orange: exposures more than 1 px from their block's median.*
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, wcs_nums):
    mo.md(rf"""
    ## 2. The shift is common to the focal plane

    For {wcs_nums["n_exp"]} exposures (the seven outliers, their two same-pointing partners, the first exposure
    of every later block, and the fit exposure) we also measured the four corner detectors, SCA 7, 9, 16
    and 18 (`fetch_mast_1042.py --set wcs-test`, `prism_stability_1042.py --scas 7 9 16 18`). Per exposure,
    the five detectors agree: around the exposure's mean, their median residuals scatter by
    {wcs_nums["rms_along"]:.2f} px along the dispersion and {wcs_nums["rms_across"]:.2f} px across, while the
    exposure means range from {wcs_nums["range"][0]:+.1f} to {wcs_nums["range"][1]:+.1f} px. The corners are
    about 27 000 pixels apart, so any rotation is below about 2″. Each detector's file also names a different
    guide star: every WFI detector can run a guide window, a small set of pixels read out faster than the
    rest to hold the pointing ({cite("rdox_wfi_description")}), so the per-file `guide_star_id` is one star
    of the exposure's guiding, not the guide star.

    ## 3. What moves, and what it means for extraction

    The trace offsets are therefore a rigid translation of the whole focal plane, up to 0.36″, mostly along
    the detector $y$ axis, that changes between blocks and repeats with the pointing and its guide stars.
    That is what an attitude-knowledge (WCS) error of the exposure produces. A pointing error alone would
    not: it moves the stars and their spectra together. What matters is the attitude *recorded* in the
    WCS. The pipeline builds the Level 2 WCS, without any fit to the image, from the pointing keywords of
    the exposure (reference RA, Dec and roll, and the V2/V3 reference point) and the CRDS distortion reference
    file ({cite("romancal_assign_wcs")}), and for prism data no later step refines it
    ({cite("stsci_elp")}). If the recorded attitude differs from the true pointing by a small angle, the
    direct position computed for every star on every detector is off by that angle, and the predicted
    traces move with it, while the dispersed images stay where the telescope put them. The
    attitude comes from the guide stars, so errors in their catalogue positions or proper motions would
    give the same offset whenever the same guide stars are used (our hypothesis, not tested here). The
    disperser would not know which guide stars were used, so it explains this repetition poorly.

    The block offsets, shared by exposures with different guide stars, could still come from either. A
    change in the prism's orientation between blocks is an untested hypothesis. The prism is one
    position of the rotating WFI element wheel ({cite("rdox_wfi_elements")}), but no source we found
    quantifies how repeatably its orientation is restored. The two kinds of change would leave different
    signatures. A tilt in the dispersion plane changes the angle of incidence and hence the deviation, so
    it could shift all traces along the dispersion (weakly: the prism is designed for near-zero
    deviation). A clocking error (a rotation of the prism in its own plane, which is what a wheel stopping
    at a slightly different angle mainly does) pivots each trace about the wavelength of zero beam
    deviation, 1550 nm ({cite("rdox_prism")}). The red-edge anchor at 1.817 µm lies about 267 nm from that
    pivot, so clocking would give a common shift across the dispersion there, and a change of trace
    tilt. The offsets measured here are along the dispersion, while across it every exposure stays within
    a few tenths of a pixel (§1). Of the two signatures only a tilt's matches; whether the wheel can tilt
    the prism enough to move the traces by 1 to 3 px is not known. A direct image taken in the same
    guiding would separate attitude from disperser. For extraction: fit one along-dispersion offset per
    exposure, common to all detectors (1 to 3 px); the static model then holds to about 0.2 px.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, np, plt, wcs_exp, wcs_sca):
    fig_wcs, _ax = plt.subplots(figsize=(9, 3.8))
    _order = {e: k for k, e in enumerate(wcs_exp["exposure"].to_list())}
    _marks = {1: ("o", ORANGE), 7: ("s", BLUE), 9: ("^", BLUE), 16: ("v", BLUE), 18: ("D", BLUE)}
    for _s, (_m, _c) in _marks.items():
        _t = wcs_sca.filter(wcs_sca["sca"] == _s)
        _x = np.array([_order[e] for e in _t["exposure"]]) + 0.08 * (_s % 5 - 2)
        _ax.scatter(
            _x, _t["along"], marker=_m, s=26, color=_c, edgecolor="white", lw=0.5, label=f"SCA {_s}", zorder=3
        )
    _ax.axhline(0, color=MUTED, lw=0.8)
    _ax.set_xticks(range(wcs_exp.height))
    _ax.set_xticklabels([e[6:11] + "\n" + e[11:20] for e in wcs_exp["exposure"]], fontsize=6, rotation=90)
    _ax.set(ylabel="along dispersion (px)")
    _ax.set_ylim(-3.8, 1.6)
    _ax.legend(loc="upper center", fontsize=8, ncols=5)
    fig_wcs.tight_layout()
    fig_wcs
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 2. Median along-dispersion residual per detector for the 17 exposures measured on the four
    corners as well as on SCA 1 (exposure names: block, then pointing). The five detectors move together.*
    """)
    return


@app.cell(hide_code=True)
def _(mo, reference_list):
    _refs = reference_list(
        [
            "rdox_prism",
            "rdox_wfi_description",
            "rdox_wfi_elements",
            "romancal_assign_wcs",
            "stsci2026a",
            "stsci_elp",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    ## 4. How to reproduce

    ```bash
    uv run python scripts/fetch_mast_1042.py                  # SCA 1 of all exposures
    uv run python scripts/fetch_mast_1042.py --set wcs-test   # corner detectors, 17 exposures (13.7 GB)
    uv run python scripts/prism_stability_1042.py             # SCA 1
    uv run python scripts/prism_stability_1042.py --scas 7 9 16 18
    ```

    The measurement needs the corrected model `Roman_prism_OpticalModel_v0.8_fpacorr.yaml` from
    `scripts/build_prism_correction_fpa.py`.

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
