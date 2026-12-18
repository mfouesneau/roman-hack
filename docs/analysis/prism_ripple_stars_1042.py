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

    from roman_hack import flux_to_abmag, load_catalogue
    from roman_hack import spectra_plots as sp
    from roman_hack.calibration import EmpiricalCalibration, block_departures, ripple
    from roman_hack.paths import PROJECT_ROOT
    from roman_hack.references import cite, reference_list

    MUTED, GREY, ORANGE, BLUE = "#6b6b70", "#9a9aa0", "#f47230", "#257de0"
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
    MIN_BLOCKS = 5  # of the 8 blocks before the dryout
    MIN_DETECTOR_STARS = 15  # per detector and block, for that detector's ripple fit (as the ripple build)
    return (
        BLUE,
        EmpiricalCalibration,
        GREY,
        MUTED,
        ORANGE,
        MIN_BLOCKS,
        MIN_DETECTOR_STARS,
        PRODUCTS,
        block_departures,
        cite,
        flux_to_abmag,
        load_catalogue,
        mo,
        np,
        pl,
        plt,
        reference_list,
        ripple,
        sp,
        yaml,
    )


@app.cell(hide_code=True)
def _(
    EmpiricalCalibration,
    MIN_BLOCKS,
    MIN_DETECTOR_STARS,
    PRODUCTS,
    block_departures,
    flux_to_abmag,
    load_catalogue,
    np,
    pl,
    ripple,
    sp,
    yaml,
):
    _cal = EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    with open(PRODUCTS / "prism_ripple_1042.yaml") as _fh:
        _record = yaml.safe_load(_fh)["prism_sensitivity_ripple"]
    D = _record["path_difference_um"]
    blocks = pl.read_parquet(PRODUCTS / "prism_ripple_blocks_1042.parquet")
    pred = blocks["predictable"].to_numpy()
    _pre = blocks.filter(pl.col("predictable"))
    _day = dict(zip(_pre["block"], _pre["day"], strict=True))
    _amp_c = dict(zip(_pre["block"], _pre["amplitude"], strict=True))
    _ph_c = dict(zip(_pre["block"], np.radians(_pre["phase_deg"]), strict=True))
    # ripple of each detector and block (all 18 detectors, ripple page Section 6.2)
    _alld = pl.read_parquet(PRODUCTS / "prism_ripple_all_detectors_1042.parquet").filter(
        pl.col("block").is_in(_pre["block"].implode()) & (pl.col("n") >= MIN_DETECTOR_STARS)
    )
    _fit = {
        (r["sca"], r["block"]): (r["amplitude"], np.radians(r["phase_deg"]))
        for r in _alld.iter_rows(named=True)
    }
    # date of each exposure, days since the first exposure (as on the ripple page)
    _eday = dict(
        pl.read_parquet(PRODUCTS / "prism_ripple_exposures_1042.parquet")
        .select("exposure", "day")
        .iter_rows()
    )
    # same wavelength grid as the calibration curves and the ripple page
    lam = pl.read_parquet(PRODUCTS / "prism_calibration_curves_1042.parquet")["wavelength"].to_numpy()
    edges = np.round(np.arange(0.85, 1.7201, 0.05), 3)
    _norm = (lam > 1.0) & (lam < 1.6)

    def _unit(r):
        return r / np.mean(r[_norm])

    def _common(block):
        # common ripple of a block, A and phi interpolated from the other blocks (prism_ripple_1042.yaml)
        r = blocks.filter(pl.col("block") == block).row(0, named=True)
        return _unit(ripple(lam, r["amplitude_predicted"], np.radians(r["phase_predicted_deg"]), D))

    def _per_detector(sca, block):
        # the common prediction with detector sca's amplitude scale, phase offset and drift, fitted to its other
        # blocks only (leave one out, as step 5 of scripts/build_prism_ripple.py)
        others = sorted((b for b in _day if b != block and (sca, b) in _fit), key=_day.get)
        if len(others) < 2:
            return None
        scale = np.median([_fit[sca, b][0] / _amp_c[b] for b in others])
        dphi = np.unwrap([np.angle(np.exp(1j * (_fit[sca, b][1] - _ph_c[b]))) for b in others])
        drift, offset = np.polyfit([_day[b] for b in others], dphi, 1)
        r = blocks.filter(pl.col("block") == block).row(0, named=True)
        return _unit(
            ripple(
                lam,
                scale * r["amplitude_predicted"],
                np.radians(r["phase_predicted_deg"]) + offset + drift * _day[block],
                D,
            )
        )

    _rep = (
        pl.concat(
            [
                pl.read_parquet(PRODUCTS / "prism_repeats_1042.parquet"),
                pl.read_parquet(PRODUCTS / "prism_repeats_others_1042.parquet"),
            ],
            how="diagonal_relaxed",
        )
        .filter(pl.col("offset") & (pl.col("irtf_chi2nu") < 3))
        .with_columns(block=pl.col("exposure").str.slice(0, 11), test=(pl.col("id").hash(seed=0) % 2) == 1)
    )
    # held-out stars observed in at least MIN_BLOCKS of the blocks before the dryout, on any detector, sorted by
    # catalogue colour; 50 of them spread evenly from blue to red, as on the prism spectra explorer
    _cand = (
        _rep.filter(pl.col("test") & pl.col("block").is_in(_pre["block"].implode()))
        .group_by("id")
        .agg(pl.col("block").n_unique().alias("nblk"), pl.col("m146").first())
        .filter(pl.col("nblk") >= MIN_BLOCKS)
    )
    _colour = (
        load_catalogue("edfn", columns=["id", "flux_tot_F062", "flux_tot_F184"], lazy=True)
        .filter(pl.col("id").is_in(_cand["id"].implode()))
        .select("id", colour=flux_to_abmag(pl.col("flux_tot_F062")) - flux_to_abmag(pl.col("flux_tot_F184")))
        .collect()
    )
    _cand = _cand.join(_colour, on="id").filter(pl.col("colour").is_finite()).sort("colour", "id")
    n_candidates = _cand.height
    _cand = _cand[[sp.position_to_row(p, _cand.height) for p in range(sp.N_POSITIONS)]]
    stars = []
    for _c in _cand.iter_rows(named=True):
        _s = _rep.filter(pl.col("id") == _c["id"])
        _flux, _glob, _det, _have, _ef, _ed = [], [], [], [], [], []
        _det_ok = True
        for _r in blocks.iter_rows(named=True):
            _g = _s.filter(pl.col("block") == _r["block"])
            _have.append(_g.height > 0)
            if _g.height == 0:
                _flux.append(np.full(lam.shape, np.nan))
                _glob.append(np.ones_like(lam))
                _det.append(np.ones_like(lam))
                continue
            _f = [
                np.interp(lam, np.asarray(w), _cal.apply(np.asarray(w), f, sca=d), left=np.nan, right=np.nan)
                for w, f, d in zip(_g["wavelength"], _g["flux"], _g["sca"], strict=True)
            ]
            _flux.append(np.mean(_f, axis=0))
            _ef.extend(_f)
            _ed.extend(_eday[e] for e in _g["exposure"])
            if _r["predictable"]:
                # the star may sit on different detectors within a block: average the models of its exposures
                _glob.append(_common(_r["block"]))
                _m = [_per_detector(d, _r["block"]) for d in _g["sca"]]
                _det_ok &= all(m is not None for m in _m)
                _det.append(np.mean([m for m in _m if m is not None] or [np.ones_like(lam)], axis=0))
            else:
                _glob.append(np.ones_like(lam))
                _det.append(np.ones_like(lam))
        _flux, _glob, _det = np.array(_flux), np.array(_glob), np.array(_det)
        _use = pred & np.array(_have)
        _dK = block_departures(lam, _flux, _use, edges)
        _dG = block_departures(lam, _flux / _glob, _use, edges)
        _dD = block_departures(lam, _flux / _det, _use, edges)
        _mG = block_departures(lam, _glob, _use, edges)
        _mD = block_departures(lam, _det, _use, edges)

        def _spread(b, use=_use):
            return float(np.median(b[use].std(axis=0)))

        stars.append(
            {
                "id": _c["id"],
                "scas": sorted(set(_s["sca"].to_list())),
                "m146": _c["m146"],
                "colour": _c["colour"],
                "nexp": _s.height,
                "have": np.array(_have),
                "exp_flux": np.array(_ef)[np.argsort(_ed)],
                "exp_day": np.sort(np.array(_ed)),
                "use": _use,
                "dK": _dK,
                "dG": _dG,
                "dD": _dD,
                "mG": _mG,
                "mD": _mD,
                "det_ok": _det_ok,
                "spread_K": _spread(_dK),
                "spread_G": _spread(_dG),
                "spread_D": _spread(_dD),
            }
        )
    summary = pl.DataFrame(
        [
            {
                **{k: s[k] for k in ("id", "m146", "colour", "nexp", "spread_K", "spread_G", "spread_D")},
                "scas": ", ".join(map(str, s["scas"])),
                "nsca": len(s["scas"]),
                "new_only": not set(s["scas"]) & {1, 7, 9, 16, 18},
            }
            for s in stars
        ]
    )
    return blocks, edges, lam, n_candidates, stars, summary


@app.cell(hide_code=True)
def _(cite, mo, n_candidates, summary):
    _s = summary
    _bG = int((_s["spread_G"] < _s["spread_K"]).sum())
    _bD = int((_s["spread_D"] < _s["spread_G"]).sum())
    _bDK = int((_s["spread_D"] < _s["spread_K"]).sum())
    _multi = int((_s["nsca"] > 1).sum())
    _worst = int(_s["spread_D"].arg_max())
    mo.md(rf"""
    # The drifting ripple, star by star

    /// admonition | BLUF / TL;DR
        type: abstract

    - **What this page checks.** The [time-dependent sensitivity](prism_ripple_1042.md) page fits a drifting
      ripple to the median of many stars and tests it on one star (its Figure 6). Here the same test is run on
      {_s.height} held-out stars on all 18 detectors, spread evenly in catalogue colour from the bluest
      ($m_{{062}} - m_{{184}}$ = {_s["colour"].min():.2f}) to the reddest ({_s["colour"].max():.2f}) of the
      {n_candidates} held-out stars observed in at least 5 of the 8 blocks before the dryout, as on the
      [prism spectra explorer](prism_spectra_explorer.md) (F146 {_s["m146"].min():.1f}–{_s["m146"].max():.1f}).
      {_multi} of them fall on more than one detector over the blocks.
    - **The common ripple reduces the spread of single stars between blocks**: in {_bG} of {_s.height} stars,
      median {100 * _s["spread_K"].median():.2f} % with the time-averaged $K$ against
      {100 * _s["spread_G"].median():.2f} % with the ripple interpolated in time (Figure 1).
    - **Per-detector parameters** (each detector's amplitude scale, phase offset and drift, ripple page Section
      6.2) do better than the common ones in {_bD} of {_s.height} stars (median
      {100 * _s["spread_D"].median():.2f} %), and better than $K$ alone in {_bDK}.
    - What is left includes the noise of single 0.05 µm bins; this page does not separate the two. Some stars
      change in other ways: star {_worst + 1} ({100 * _s["spread_D"][_worst]:.1f} %) has a smooth excess of blue
      light in its first block, not a fringe, which the ripple cannot remove (possibly a neighbour's spectrum
      overlapping its trace in that pointing; not checked here). Choose a star in Figure 2 to see its blocks
      against the model.
    ///

    ## 1. Method

    The ripple is the interference fringe of the thin ice film on the detectors; it drifts as the ice grows
    and was reset by the WFI dryout of 20 November 2026. Dryouts warm several telescope components to remove
    "a fraction of the ice from the WFI instrument enclosure" ({cite("stsci2026b")};
    [time-dependent sensitivity](prism_ripple_1042.md), Sections 1 to 4). We treat the 8 blocks before the
    dryout as one ice-accumulation period, so that they can be predicted from each other. This is an
    assumption: the dates of the decontaminations are not known, but the steady drift of the ripple over these
    blocks is consistent with it. Each detector has its own phase and drift, as expected if each fringe comes
    from the detector's own anti-reflection coating and ice layer, as on Euclid's detectors
    ({cite("euclid2026", "Section 5.5.2")}); hence the second, per-detector version of the model below.

    As in Section 6.1 of the [time-dependent sensitivity](prism_ripple_1042.md) page, for each star:

    - its spectra are calibrated with the time-averaged empirical sensitivity ($K$) and averaged per observing
      block;
    - each block is divided by the star's mean over the 8 blocks before the dryout, normalised over
      1.0–1.6 µm and reduced to 0.05 µm bins (`roman_hack.calibration.block_departures`): this removes the star,
      its template and $K$, leaving how the block departs from the star's average;
    - the model for that departure is the ripple of the block, divided by the mean ripple, with $A$ and $\phi$
      predicted from the **other** blocks of the period (leave one out). Two versions: the common parameters of
      `prism_ripple_1042.yaml`, and the same with the amplitude scale, phase offset and drift of the detector
      each spectrum was taken on, fitted to that detector's other blocks (ripple page, Section 6.2). Between
      blocks a star can land on another detector; within a block its exposures' models are averaged;
    - the **spread** of a star is the median over wavelength bins of the standard deviation between its blocks
      (5 to 8 of them): before (with $K$ only) and after dividing by the model.

    The stars are held out: none of their spectra entered $K$ or the common ripple, so the test cannot reward a
    model for fitting their noise (a hold-out test, [calibration page](prism_calibration_1042.md), Section 1).
    The per-detector fits use all stars of a detector, so each star is one of about 40 in them. The block after
    the dryout cannot be predicted and is left out of the spread.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREY, ORANGE, plt, summary):
    fig_sum, _a = plt.subplots(figsize=(8.5, 3.8))
    _s = summary.sort("colour")
    for _r in _s.iter_rows(named=True):
        _a.plot(
            [_r["colour"]] * 2,
            [100 * _r["spread_K"], 100 * _r["spread_D"]],
            color="#d0d0d4",
            lw=0.8,
            zorder=1,
        )
    _a.scatter(_s["colour"], 100 * _s["spread_K"], s=30, color=GREY, label="time-averaged $K$", zorder=3)
    _a.scatter(
        _s["colour"], 100 * _s["spread_G"], s=30, color=ORANGE, label="ripple, common parameters", zorder=3
    )
    _a.scatter(
        _s["colour"],
        100 * _s["spread_D"],
        s=16,
        color=BLUE,
        marker="D",
        label="ripple, per-detector parameters",
        zorder=4,
    )
    _top = 100 * float(_s["spread_K"].max())
    _a.set(
        xlabel="catalogue colour $m_{062} - m_{184}$ (AB mag)",
        ylabel="spread between blocks (%)",
        ylim=(0, 1.25 * _top),
    )
    _a.legend(fontsize=7.5, loc="upper center", ncol=3)
    fig_sum.tight_layout()
    fig_sum
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 1. Spread of each held-out star between the 8 observing blocks before the dryout (median over
    0.05 µm bins of the standard deviation), against its catalogue colour, with the time-averaged $K$ (grey),
    after dividing by the ripple interpolated from the other blocks with the common parameters (orange) and with
    the parameters of each spectrum's detector (blue).*

    ## 2. One star at a time

    Move the slider to choose a star, from the bluest (1) to the reddest (50); the table of Section 3 lists them
    in the same order. The page build precomputes all 50 positions.
    """)
    return


@app.cell
def _(mo):
    # literal bounds, so that marimo-book precomputes every position at build time
    star_pick = mo.ui.slider(start=1, stop=50, step=1, value=1, label="star", full_width=True)
    star_pick
    return (star_pick,)


@app.cell(hide_code=True)
def _(MUTED, blocks, edges, lam, np, plt, star_pick, stars):
    from matplotlib.colors import Normalize

    _st = stars[min(star_pick.value, len(stars)) - 1]
    _band = (lam > 0.85) & (lam < 1.72)
    _norm_band = (lam > 1.0) & (lam < 1.6)
    _mid = 0.5 * (edges[:-1] + edges[1:])
    _cnorm = Normalize(0, float(blocks["day"].max()))
    _cm = plt.get_cmap("viridis")
    fig_one, _ax = plt.subplots(2, 2, figsize=(11, 8.6), gridspec_kw={"height_ratios": (1, 1.35)})

    # top: every exposure, coloured by date
    # wavelengths covered by every exposure of the star, inside the fitted range
    _ok = _band & np.isfinite(_st["exp_flux"]).all(axis=0)
    _f = _st["exp_flux"] / np.mean(_st["exp_flux"][:, _ok & _norm_band], axis=1, keepdims=True)
    _med = np.median(_f[:, _ok], axis=0)
    _dev = 100 * (_f[:, _ok] / _med - 1)
    _lk = lam[_ok]
    _bins = [(_lk >= lo) & (_lk < hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    _dev_binned = np.array([[np.median(d[b]) if b.any() else np.nan for b in _bins] for d in _dev])
    for _k, _d in enumerate(_st["exp_day"]):
        _c = _cm(_cnorm(_d))
        _ax[0, 0].plot(_lk, _f[_k][_ok], color=_c, lw=0.8, alpha=0.8)
        _ax[0, 1].plot(_mid, _dev_binned[_k], "-", color=_c, lw=1.0, alpha=0.85)
    _ax[0, 0].plot(_lk, _med, color="#2b2b2f", lw=1.2, ls="--", label="median")
    _ax[0, 0].legend(fontsize=7.5, loc="upper right")
    _ax[0, 0].set(xlabel="wavelength (µm)", ylabel="$f_\\lambda$ / mean over 1.0–1.6 µm")
    _ax[0, 0].set_title("(a) each exposure, calibrated with $K$", fontsize=9.5, loc="left")
    _ax[0, 1].axhline(0, color=MUTED, lw=0.8)
    _ax[0, 1].set(xlabel="wavelength (µm)", ylabel="exposure / median − 1 (%)")
    _ax[0, 1].set_title("(b) each exposure relative to the median (0.05 µm bins)", fontsize=9.5, loc="left")
    _sm = plt.cm.ScalarMappable(norm=_cnorm, cmap=_cm)
    fig_one.colorbar(_sm, ax=_ax[0, 1], label="days since the first exposure", pad=0.02)

    # bottom: per block, against the model (as Figure 6 of the ripple page)
    _step = 0.04
    for _i, _d in enumerate(blocks["day"]):
        _off = -_step * _i
        _c = _cm(_cnorm(_d))
        for _a in _ax[1]:
            _a.axhline(1 + _off, color="#d0d0d4", lw=0.6)
            _a.text(0.77, 1 + _off, f"day {_d:.0f}", va="center", fontsize=7.5, color=MUTED)
        if not _st["have"][_i]:
            _ax[1, 0].text(1.3, 1 + _off, "not observed", ha="center", va="center", fontsize=7.5, color=MUTED)
            continue
        _ax[1, 0].plot(_mid, _st["dK"][_i] + _off, "-o", color=_c, ms=3, lw=1.4)
        if _st["use"][_i]:
            _ax[1, 0].plot(_mid, _st["mD"][_i] + _off, "--", color="#2b2b2f", lw=1.0)
            _ax[1, 1].plot(_mid, _st["dD"][_i] + _off, "-o", color=_c, ms=3, lw=1.4)
            _r = np.sqrt(np.mean((_st["dD"][_i] - 1) ** 2))
            _ax[1, 1].text(1.735, 1 + _off, f"{100 * _r:.1f} %", va="center", fontsize=7.5, color=MUTED)
        else:
            _ax[1, 1].text(
                1.3,
                1 + _off,
                "after the dryout: no prediction",
                ha="center",
                va="center",
                fontsize=7.5,
                color=MUTED,
            )
    _ax[1, 0].set_title("(c) block / star's mean; dashed: model", fontsize=9.5, loc="left")
    _ax[1, 1].set_title("(d) data / model (per-detector parameters)", fontsize=9.5, loc="left")
    for _a in _ax[1]:
        _a.set(
            xlim=(0.76, 1.79),
            ylim=(1 - _step * (blocks.height - 1) - 0.045, 1 + 0.035),
            yticks=[],
            xlabel="wavelength (µm)",
        )
    fig_one.suptitle(
        f"star {star_pick.value}: {_st['id']}, detector{'s' if len(_st['scas']) > 1 else ''} "
        f"{', '.join(map(str, _st['scas']))}, F146 {_st['m146']:.1f}, $m_{{062}} - m_{{184}}$ = {_st['colour']:.2f}, "
        f"{_st['nexp']} spectra\nspread between blocks {100 * _st['spread_K']:.1f} % with $K$ → "
        f"{100 * _st['spread_G']:.1f} % common ripple → {100 * _st['spread_D']:.1f} % per-detector ripple",
        fontsize=9,
    )
    fig_one.tight_layout()
    fig_one
    return


@app.cell(hide_code=True)
def _(mo, reference_list, summary):
    # the reference list is generated from the same table as the in-text links
    _refs = reference_list(["euclid2026", "stsci2026b"]).replace("\n", "\n    ")
    _rows = "\n    ".join(
        f"| {k} | `{r['id']}` | {r['scas']} | {r['colour']:.2f} | {r['m146']:.1f} | {r['nexp']} | "
        f"{100 * r['spread_K']:.2f} | {100 * r['spread_G']:.2f} | {100 * r['spread_D']:.2f} |"
        for k, r in enumerate(summary.iter_rows(named=True), 1)  # same order as the slider
    )
    mo.md(rf"""
    *Figure 2. The chosen star. Top: (a) the spectrum of each exposure, calibrated with the time-averaged $K$ and
    normalised over 1.0–1.6 µm, coloured by date, with the median over exposures (dashed); (b) each exposure
    divided by that median, in 0.05 µm bins: the drift is visible as a change of colour along the curves. Bottom,
    as Figure 6 of the ripple page: (c) the mean spectrum of each observing block divided by the star's mean
    (solid) and the per-detector model prediction for it (dashed); (d) their ratio (numbers: rms about 1).
    Blocks offset by 4 %, same colours.*

    ## 3. All stars

    Spread between the 8 blocks before the dryout (%):

    | # | Star | Detectors | $m_{{062}} - m_{{184}}$ | F146 | Spectra | $K$ only | Ripple, common | Ripple, per detector |
    |---|---|---|---|---|---|---|---|---|
    {_rows}

    ## 4. Reproduce

    Inputs: `prism_repeats_1042.parquet`, `prism_repeats_others_1042.parquet`, `prism_calibration_1042.yaml`,
    `prism_ripple_1042.yaml`, `prism_ripple_blocks_1042.parquet`, `prism_ripple_all_detectors_1042.parquet`
    and `prism_ripple_exposures_1042.parquet` (see the [ripple page](prism_ripple_1042.md), Section 9), and the
    EDF-N catalogue for the colours. The page computes everything else when it is built.

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
