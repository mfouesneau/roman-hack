import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import roman_datamodels as rdm

    from roman_hack import flux_to_abmag, load_catalogue, prism
    from roman_hack import prism_correction as pc
    from roman_hack.paths import MAST_ROOT, PROJECT_ROOT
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
    L2 = MAST_ROOT / "1042" / "L2"
    FULL = "r0104201001001001001"
    return (
        BLUE,
        FULL,
        INK,
        L2,
        MUTED,
        ORANGE,
        PRODUCTS,
        flux_to_abmag,
        jnp,
        load_catalogue,
        mo,
        np,
        pc,
        pl,
        plt,
        prism,
        rdm,
        cite,
        reference_list,
    )


@app.cell(hide_code=True)
def _(FULL, PRODUCTS, np, pc, pl):
    coarse = pl.read_parquet(PRODUCTS / "prism_registration_1042.parquet")
    res = pl.read_parquet(PRODUCTS / "prism_residuals_1042.parquet")
    resfull = res.filter(pl.col("exposure") == FULL)
    check = pl.read_parquet(PRODUCTS / "prism_registration_1042_validation.parquet").sort("sca")
    corr = pc.FocalPlaneCorrection.read(PRODUCTS / "prism_trace_correction_fpa.yaml")
    per_sca = (
        coarse.filter(pl.col("exposure") == FULL)
        .group_by("sca")
        .agg(
            pl.len().alias("n"),
            pl.col("ok").first(),
            pl.col("start_method").first(),
            pl.col("dx_scatter").first(),
            pl.col("dy_scatter").first(),
        )
        .sort("sca")
    )

    def nmad(v):
        """1.4826 × median absolute deviation, ignoring NaN."""
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        return float(1.4826 * np.median(np.abs(v - np.median(v))))

    cv_fpa = {
        int(k): v for k, v in corr.provenance["order_selection_leave_one_detector_out_nmad_pix"].items()
    }
    return check, coarse, corr, cv_fpa, nmad, per_sca, res, resfull


@app.cell(hide_code=True)
def _(
    FULL,
    check,
    cite,
    corr,
    cv_fpa,
    mo,
    nmad,
    np,
    per_sca,
    pl,
    res,
    resfull,
):
    _second = per_sca.filter(pl.col("start_method").str.starts_with("focal"))["sca"].to_list()
    _a = np.array(check["dx_plane"].to_list())[:, 0]
    _b = np.array(check["dy_plane"].to_list())[:, 0]
    _k = resfull.filter(pl.col("loo_dx").is_finite())
    _rep = res.filter((pl.col("sca") == 1) & (pl.col("exposure") != FULL))
    _rep_med = _rep.group_by("exposure").agg(pl.col("res_dx").median(), pl.col("res_red").median())
    _tilt = resfull.group_by("sca").agg(pl.col("tilt_deg").median())["tilt_deg"]
    _dl = resfull.with_columns(p=(pl.col("res_blue") - pl.col("res_red")) / pl.col("length_model") * 100)["p"]
    _o = corr.poly_order
    _segrel = np.array(resfull["res_dx_seg"].to_list()) - resfull["res_dx"].to_numpy()[:, None]
    _ends = max(
        np.nanmax(np.abs(np.nanmedian(_segrel[(resfull["sca"] == s).to_numpy()][:, [0, -1]], axis=0)))
        for s in range(1, 19)
    )
    mo.md(rf"""
    # Prism trace correction for the whole focal plane

    /// admonition | BLUF / TL;DR
        type: abstract

    Away from detector 1, the ground prism model (v0.8) of `roman_disperser` misplaces prism traces by up to
    {np.nanmax(np.abs(resfull["dy"].to_numpy())):.0f} px along and
    {np.nanmax(np.abs(resfull["dx"].to_numpy())):.0f} px across the dispersion, far beyond the ±40 px search
    used on SCA 1. A model-free start (cross-correlating each image with spikes at the catalogue positions)
    finds the traces on all 18 detectors ({resfull.height} stars; detectors
    {", ".join(map(str, _second))} in a second pass). A coarse correction brings every trace within 1 px;
    sub-pixel measurements against it then give the final one: a polynomial of order {_o} in focal-plane
    position, added to `xmap_ij_coeff` and `ymap_ij_coeff`, with a scatter of
    {corr.provenance["residual_scatter_pix"]["dx"]:.2f} px across and
    {corr.provenance["residual_scatter_pix"]["dy"]:.2f} px along. The order is chosen by cross-validation:
    leaving one detector out predicts it to {cv_fpa[_o]["dx"]:.2f} px across and {cv_fpa[_o]["dy"]:.2f} px
    along. Inside one detector the shift is curved: a plane leaves 1–3 px, a quadratic 0.1 px across.
    Tested on other exposures, the model holds across the dispersion; along it, the traces of the whole
    focal plane move together by up to about 3 px from exposure to exposure, so extractions need one
    along-dispersion offset per exposure ([stability page](prism_stability_1042.md)). Along the
    wavelength direction, the observed traces tilt relative to the model by {_tilt.min():+.2f}° to
    {_tilt.max():+.2f}° depending on the detector (at most {_ends:.1f} px at a trace end, per-detector
    median), and run {np.nanmedian(_dl.to_numpy()):.2f} % longer. Neither fits the v0.8 format without a
    new per-detector term; both are below the trace width. The model replaces the SCA-1-only correction of the
    [previous page](prism_trace_correction.md).
    ///

    **Inputs.**

    - Prism exposure `{FULL}` of program 1042 (all 18 detectors) and four repeats on detector WFI01, from MAST
      (`scripts/fetch_mast_1042.py`). The exposures are described on the
      [prism exposure page](../datasets/mast_l2_prism_1042.md).
    - EDF-N catalogue (roman-comm-cat v0.1): positions and F146 magnitudes.
    - Prism optical model `Roman_prism_OpticalModel_v0.8.yaml` and
      [roman_disperser](https://github.com/ivastar/roman_disperser) at commit `6d19a20`.
    - The way pixel shifts become map coefficients is on the [SCA 1 correction page](prism_trace_correction.md).
    - Products, regenerated deterministically by `scripts/build_prism_correction_fpa.py` in
      `products/roman_disperser/`: `prism_registration_1042.parquet` (stage-1 per-star shifts),
      `prism_residuals_1042.parquet` (sub-pixel residuals against the final model, per star and per wavelength
      segment), `prism_trace_correction_fpa.yaml` (the correction record),
      `Roman_prism_OpticalModel_v0.8_fpacorr.yaml` (the corrected model) and
      `prism_registration_1042_validation.parquet` (the re-registration check).

    **Notation and units.** $(x, y)$: 0-based detector pixels of the direct position from the Level 2 GWCS;
    $y$ runs along the dispersion, red at low $y$. $\Delta x$, $\Delta y$: observed trace position minus the
    ground model, in pixels ($\Delta y$ anchored on the red sensitivity cut-off). Residuals: the same against
    the corrected model. Pixel planes $\Delta = a + b\,\hat x + c\,\hat y$ with $\hat x = (x - 2043.5)/2044$,
    $\hat y = (y - 2043.5)/2044$. $(\xi, \eta)$: focal-plane position in degrees from the linear detector
    mapping of `roman_disperser` (plate scale 100 px/mm, 0.11 arcsec/px, the nominal WFI pixel scale of
    {cite("rdox_wfi_description")}). $X_{{ij}}$, $Y_{{ij}}$: the model's
    `xmap_ij_coeff` and `ymap_ij_coeff`, in mm. Tilt: $\arctan(\mathrm{{d}}\Delta x/\mathrm{{d}}y)$ along the
    trace, in degrees. Scatters (NMAD) are $1.4826\times$ the median absolute deviation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The ground model is far off away from SCA 1

    On SCA 1 the model is wrong by tens of pixels, and a search of ±40 px around each star's predicted trace
    finds the real one. On other detectors this search finds nothing, or a neighbour's trace. To find the
    traces without trusting the model, we cross-correlate each image with a map of spikes at the
    catalogue positions of stars brighter than F146 = 20.5. Traces of many stars at the same offset from their
    direct positions add up to a vertical ridge in the correlation map, wherever the model puts them. The ridge
    peaks 52 px (calibrated on SCA 1) below the 1.2 µm point of the trace.

    The figure compares SCA 1 with SCA 6, each for the stars in one sixteenth of the detector (the box with the
    strongest ridge among those that agree, see below). The cross marks the ridge position the ground model
    predicts.
    """)
    return


@app.cell(hide_code=True)
def _(FULL, L2, flux_to_abmag, jnp, load_catalogue, np, pl, prism, rdm):
    _cat = load_catalogue("edfn", columns=["id", "ra", "dec", "is_star", "flux_nat_tot_0p5_F146"], lazy=True)
    ridge = {}
    for _sca in (1, 6):
        _e = rdm.open(str(L2 / f"{FULL}_0001_wfi{_sca:02d}_prism_cal.asdf"))
        _im, _ = prism.prepare_image(_e.data, _e.dq)
        _src = prism.project_catalogue(_cat, _e.meta.wcs, margin=750.0).filter(
            flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")) < 20.5
        )
        _x, _y = _src["x"].to_numpy(), _src["y"].to_numpy()
        _tr = prism.PrismTrace.from_model(sca=_sca)
        _, _, _boxes = prism.start_planes(_im, _tr, _x, _y)
        _good = _boxes[_boxes[:, 6] == 1]
        _bx, _by = (int(v // 1022) for v in _good[np.argmax(_good[:, 4]), :2])
        _sel = (_x // 1022 == _bx) & (_y // 1022 == _by)
        _dx, _dy, _z, _zmap = prism.trace_ridge(_im, _x[_sel], _y[_sel], return_map=True)
        _xm, _ym = float(_x[_sel].mean()), float(_y[_sel].mean())
        _mx, _my = (float(np.asarray(v).ravel()[0]) for v in _tr(_xm, _ym, jnp.asarray([1.2])))
        ridge[_sca] = {
            "zmap": _zmap,
            "peak": (_dx, _dy, _z),
            "model": (_mx - _xm, _my - _ym - prism.RIDGE_TO_1P2UM),
            "n": int(_sel.sum()),
            "boxes": _boxes.shape[0],
            "agree": int(_boxes[:, 6].sum()),
        }
    return (ridge,)


@app.cell(hide_code=True)
def _(INK, ORANGE, np, plt, ridge):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for _ax, (_sca, _r) in zip(_axes, ridge.items(), strict=True):
        _pad = (_r["zmap"].shape[0] - 1) // 2
        _ext = np.array([-_pad - 0.5, _pad + 0.5]) * 2
        _ax.imshow(
            np.clip(_r["zmap"], 0, None),
            origin="lower",
            cmap="Greys",
            extent=(*_ext, *_ext),
            vmax=0.6 * _r["peak"][2],
        )
        _ax.plot(*_r["model"], "x", color=ORANGE, ms=12, mew=2.5, label="ground model")
        _ax.plot(
            _r["peak"][0],
            _r["peak"][1],
            "o",
            mfc="none",
            mec=INK,
            ms=16,
            mew=1.5,
            label=f"peak, {_r['peak'][2]:.0f}σ",
        )
        _ax.set_title(f"SCA {_sca}, {_r['n']} stars", loc="left", fontsize=10)
        _ax.set_xlabel("lag across dispersion [pix]")
        _ax.grid(False)
        _ax.legend(loc="lower left", fontsize=8)
    _axes[0].set_ylabel("lag along dispersion [pix]")
    _fig.suptitle(
        "image × catalogue spikes: the trace ridge, without a trace model", x=0.01, ha="left", fontsize=10
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(cite, mo, np, ridge):
    _o = {s: np.hypot(r["peak"][0] - r["model"][0], r["peak"][1] - r["model"][1]) for s, r in ridge.items()}
    mo.md(rf"""
    On SCA 1 the ridge is {_o[1]:.0f} px from the model's prediction; on SCA 6 it is {_o[6]:.0f} px away.
    Not every box gives the right ridge: on SCA 1, {ridge[1]["agree"]} of {ridge[1]["boxes"]} usable boxes
    agree, and the others lock on structure hundreds of pixels away (dense fields, bright neighbours).

    `roman_hack.prism.start_planes` runs this on a 4 × 4 grid of boxes per detector (at least 10 stars and a
    ridge of 8σ per box). A box can lock on unrelated structure, so the code fits the start planes to the
    largest set of boxes that agree within 25 px across and 40 px along, trying all triplets of boxes. The
    per-star registration then starts from these planes with a ±20 px search; its first pass along the
    dispersion fits the plane with RANSAC (random sample consensus: fit many minimal subsets of stars and
    keep the plane that most stars agree with, {cite("fischler1981")}), because a misplaced start can leave
    more wrong edges than right.
    A detector passes if its per-star scatter about its planes is below 4 px across and 5 px along. Those
    that fail (or have too few usable boxes) get a second pass, started from the stage-1 focal-plane fit to the
    detectors that passed.
    """)
    return


@app.cell(hide_code=True)
def _(mo, per_sca):
    _rows = "\n".join(
        f"| {r['sca']} | {r['n']} | {r['dx_scatter']:.2f} | {r['dy_scatter']:.2f} | "
        f"{'yes' if r['ok'] else 'no'} | {'1 (model-free)' if r['start_method'].startswith('model') else '2'} |"
        for r in per_sca.iter_rows(named=True)
    )
    mo.md(
        "## 2. Registration on 18 detectors\n\n"
        "Stage 1 measures each star with `roman_hack.prism.register_traces` and fits planes per detector. The "
        "table gives the per-star scatter about each detector's planes and the pass that produced it.\n\n"
        "| SCA | stars | scatter Δx [pix] | scatter Δy [pix] | passed | pass |\n"
        "|---:|---:|---:|---:|:---:|:---|\n" + _rows
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The map shows every registered star at its focal-plane position, coloured by its final (sub-pixel, §3)
    shift relative to the ground model, and by the tilt of its trace relative to the corrected model (§7).
    The shifts change smoothly across the whole focal plane, also across the gaps between detectors: they come
    from one smooth field, which a polynomial over the focal plane can describe. The tilt does not: it changes
    from one detector to the next.
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, np, pc, plt, prism, resfull):
    _config = pc.load_config(prism.prism_model_path())
    _side = np.linspace(0, 4087, 20)
    _ex = np.r_[_side, np.full(20, 4087.0), _side[::-1], np.zeros(20)]
    _ey = np.r_[np.zeros(20), _side, np.full(20, 4087.0), _side[::-1]]
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    _panels = (
        ("dx", "Δx (across) [pix]"),
        ("dy", "Δy (along) [pix]"),
        ("tilt_deg", "tilt vs corrected model [deg]"),
    )
    for _ax, (_col, _lab) in zip(_axes, _panels, strict=True):
        _v = resfull[_col].to_numpy()
        _lim = np.nanpercentile(np.abs(_v), 99 if _col != "tilt_deg" else 95)
        for _s in range(1, 19):
            _g = pc.DetectorGeometry.from_config(_config, _s)
            _ax.plot(*pc.pixel_to_fpa(_ex, _ey, _g), color=MUTED, lw=0.8)
            _cx, _cy = pc.pixel_to_fpa(2043.5, 2043.5, _g)
            _ax.text(_cx, _cy, str(_s), ha="center", va="center", fontsize=9, color=MUTED, alpha=0.7)
        _sc = _ax.scatter(
            resfull["xi"], resfull["eta"], c=_v, cmap="RdBu_r", vmin=-_lim, vmax=_lim, s=9, lw=0
        )
        _fig.colorbar(_sc, ax=_ax, label=_lab, shrink=0.85)
        _ax.set_xlabel("ξ [deg]")
        _ax.set_aspect("equal")
        _ax.grid(False)
    _axes[0].set_ylabel("η [deg]")
    _fig.suptitle(
        "per star: shift relative to the ground model, and trace tilt relative to the corrected model",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Two stages: why stage-1 shifts are not good enough

    Stage 1 fits an order-3 polynomial to the per-star shifts of `register_traces`. That brings every trace
    within about 1 px of the model, but its per-star shifts have two defects:

    - **Pixel locking across.** `register_traces` shifts the model trace and sums the image along it with
      bilinear interpolation. That score is piecewise linear in the shift, with kinks where the trace crosses
      pixel boundaries. On detectors where the trace is nearly vertical (SCA 1: less than 1.5 px across over
      its length), all kinks coincide and the maximum locks to the pixel grid.
    - **Window clipping.** After the first pass, the search for each star covers ±3 px (across) and ±20 px
      (along) around its detector's plane. Where the true shift bends away from the plane by more than that, near
      the corners, the star sits at the window edge.

    Stage 2 measures the residuals against the stage-1 model, where they are below 1 px and no window limits
    them, with sub-pixel estimators: across, a Gaussian fit to the cross-dispersion profile pooled over all rows
    of the trace (`roman_hack.prism.cross_dispersion_centre`); along, the red sensitivity cut-off with a
    centroid refinement of the steepest step. The stage-1 shift plus the residual is the final shift.

    The figure shows both defects. Left: the sub-pixel phase of the across shift on SCA 1. Right: stage-1
    minus final shift against the distance from the detector centre, for all detectors.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, FULL, MUTED, ORANGE, coarse, jnp, np, pl, plt, prism, resfull):
    _j = coarse.filter(pl.col("exposure") == FULL).join(
        resfull.select("sca", "id", pl.col("dx").alias("dx_new")), on=["sca", "id"]
    )
    _s1 = _j.filter(pl.col("sca") == 1)
    _tr = prism.PrismTrace.from_model(sca=1)
    _xt, _ = _tr(
        jnp.asarray(_s1["x"].to_numpy())[:, None],
        jnp.asarray(_s1["y"].to_numpy())[:, None],
        jnp.linspace(0.85, 1.7, 60)[None, :],
    )
    _base = np.asarray(_xt).mean(axis=1)
    _ph_old = (_base + _s1["dx"].to_numpy()) % 1
    _ph_new = (_base + _s1["dx_new"].to_numpy()) % 1
    _px = np.array(
        [prism.plane(p, x, y) for p, x, y in zip(_j["dx_plane"].to_list(), _j["x"], _j["y"], strict=True)]
    )
    _edge = np.abs(_j["dx"].to_numpy() - _px) > 2.95
    _r = np.hypot(_j["x"].to_numpy() - 2043.5, _j["y"].to_numpy() - 2043.5) / 2044
    _d = _j["dx"].to_numpy() - _j["dx_new"].to_numpy()
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    _bins = np.linspace(0, 1, 11)
    _axes[0].hist(_ph_old, bins=_bins, color=MUTED, alpha=0.8, label="stage 1 (register_traces)")
    _axes[0].hist(_ph_new, bins=_bins, histtype="step", color=BLUE, lw=2, label="sub-pixel fit")
    _axes[0].set_xlabel("phase of trace position mod 1 pixel")
    _axes[0].set_ylabel("stars (SCA 1)")
    _axes[0].legend(fontsize=8, loc="upper center")
    _axes[0].set_title("pixel locking", loc="left", fontsize=10)
    _axes[1].plot(_r[~_edge], _d[~_edge], "o", color=MUTED, ms=3, alpha=0.6, label="inside the window")
    _axes[1].plot(
        _r[_edge], _d[_edge], "o", color=ORANGE, ms=4, label=f"at the ±3 px window edge ({_edge.sum()})"
    )
    _axes[1].axhline(0, color=MUTED, lw=0.8)
    _axes[1].set_ylim(-6, 6)
    _axes[1].set_xlabel("distance from detector centre [half-widths]")
    _axes[1].set_ylabel("stage 1 − final Δx [pix]")
    _axes[1].legend(fontsize=8, loc="upper left")
    _axes[1].set_title("window clipping", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Plane, quadratic, or one polynomial for the focal plane

    More terms always lower the scatter about a fit, so we compare the models by cross-validation: we
    predict each star, or each detector, from a fit that does not include it.

    **Per detector.** We fit each detector's final shifts with a polynomial in $(\hat x, \hat y)$ of order
    1 (plane, 3 terms), 2 (quadratic, 6 terms) or 3 (10 terms), with 3σ clipping, and predict every star
    from the fit to the others (leave-one-out). The figure shows the NMAD of these predictions.
    """)
    return


@app.cell(hide_code=True)
def _(nmad, np, pl, resfull):
    def design(x, y, n):
        u, v = (x - 2043.5) / 2044, (y - 2043.5) / 2044
        return np.column_stack([u**i * v**j for i in range(n + 1) for j in range(n + 1 - i)])

    def robust_fit(a, z):
        k = np.isfinite(z)
        for _ in range(5):
            c, *_ = np.linalg.lstsq(a[k], z[k], rcond=None)
            r = z - a @ c
            k2 = np.isfinite(z) & (np.abs(r - np.median(r[k])) < 3 * nmad(r[k]))
            if (k2 == k).all():
                break
            k = k2
        return c

    _rows = []
    for _s in range(1, 19):
        _g = resfull.filter(pl.col("sca") == _s)
        _x, _y = _g["x"].to_numpy(), _g["y"].to_numpy()
        _out = [_s]
        for _col in ("dx", "dy"):
            _z = _g[_col].to_numpy()
            for _n in (1, 2, 3):
                _a = design(_x, _y, _n)
                _loo = np.full(_z.size, np.nan)
                for _i in np.flatnonzero(np.isfinite(_z)):
                    _m = np.ones(_z.size, bool)
                    _m[_i] = False
                    _loo[_i] = _z[_i] - _a[_i] @ robust_fit(_a[_m], _z[_m])
                _out.append(nmad(_loo))
        _rows.append(_out)
    cv_sca = np.array(_rows)
    return cv_sca, design, robust_fit


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, cv_sca, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.4), sharex=True)
    for _ax, _off, _lab in zip(_axes, (1, 4), ("Δx (across)", "Δy (along)"), strict=True):
        for _k, (_c, _name) in enumerate(((MUTED, "plane"), (BLUE, "quadratic"), (ORANGE, "cubic"))):
            _ax.semilogy(cv_sca[:, 0], cv_sca[:, _off + _k], "o-", color=_c, ms=5, lw=1.2, label=_name)
        _ax.set_xticks(cv_sca[:, 0])
        _ax.tick_params(axis="x", labelsize=8)
        _ax.set_xlabel("SCA")
        _ax.set_title(_lab, loc="left", fontsize=10)
    _axes[0].set_ylabel("leave-one-out NMAD [pix]")
    _axes[0].legend(fontsize=8)
    _fig.suptitle(
        "per-detector polynomial in (x̂, ŷ): cross-validated prediction error", x=0.01, ha="left", fontsize=10
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Where the plane fails.** The residuals of each model against position show what a model misses. Points:
    the stars of SCA 1; lines: running medians over the stars of all 18 detectors. We fit the plane and the
    quadratic to each detector, with 3σ clipping; "focal plane" is the final order-4 model. Along the
    dispersion the residual is that of the red cut-off.
    """)
    return


@app.cell(hide_code=True)
def _(design, np, pl, resfull, robust_fit):
    _parts = []
    for _s in range(1, 19):
        _g = resfull.filter(pl.col("sca") == _s)
        _x, _y = _g["x"].to_numpy(), _g["y"].to_numpy()
        _cols = {}
        for _col in ("dx", "dy"):
            _z = _g[_col].to_numpy()
            for _n, _name in ((1, "plane"), (2, "quadratic")):
                _a = design(_x, _y, _n)
                _cols[f"{_col}_{_name}"] = _z - _a @ robust_fit(_a, _z)
        _parts.append(
            _g.select("sca", "x", "y").with_columns(
                **{k: pl.Series(v) for k, v in _cols.items()},
                dx_fpa=_g["res_dx"],
                dy_fpa=_g["res_red"],
            )
        )
    resid_models = pl.concat(_parts).with_columns(
        xh=(pl.col("x") - 2043.5) / 2044, yh=(pl.col("y") - 2043.5) / 2044
    )
    return (resid_models,)


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, np, pl, plt, resid_models):
    _models = (("plane", MUTED, "o"), ("quadratic", BLUE, "s"), ("fpa", ORANGE, "^"))
    _names = {
        "plane": "plane (per detector)",
        "quadratic": "quadratic (per detector)",
        "fpa": "focal plane, final",
    }
    _s1 = resid_models.filter(pl.col("sca") == 1)
    _bins = np.linspace(-1.0, 1.0, 11)
    _mid = 0.5 * (_bins[1:] + _bins[:-1])
    _fig, _axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, sharey="row")
    for _r, (_axis, _lim) in enumerate((("dx", 4.0), ("dy", 8.0))):
        for _c, _pos in enumerate(("xh", "yh")):
            _ax = _axes[_r, _c]
            for _m, _col, _mk in _models:
                _v = f"{_axis}_{_m}"
                _ax.plot(_s1[_pos], _s1[_v], _mk, color=_col, ms=3.5, alpha=0.55, lw=0)
                _p = resid_models[_pos].to_numpy()
                _z = resid_models[_v].to_numpy()
                _med = [
                    np.nanmedian(_z[(_p >= a) & (_p < b)]) for a, b in zip(_bins[:-1], _bins[1:], strict=True)
                ]
                _ax.plot(_mid, _med, "-", color=_col, lw=2, label=_names[_m])
            _ax.axhline(0, color=MUTED, lw=0.8)
            _ax.set_ylim(-_lim, _lim)
        _axes[_r, 0].set_ylabel(("Δx (across)", "Δy (along)")[_r] + " residual [pix]")
    _axes[1, 0].set_xlabel("x̂ (across)")
    _axes[1, 1].set_xlabel("ŷ (along)")
    _axes[0, 0].legend(fontsize=8, loc="upper left")
    _fig.suptitle(
        "residuals against position: SCA 1 stars (points), median over all detectors (lines)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo, nmad, np, pl, resid_models):
    _bins = np.linspace(-1.0, 1.0, 6)

    def _binned(col, pos):
        p, z = resid_models[pos].to_numpy(), resid_models[col].to_numpy()
        return np.array(
            [np.nanmedian(z[(p >= a) & (p < b)]) for a, b in zip(_bins[:-1], _bins[1:], strict=True)]
        )

    _bowl = _binned("dy_plane", "yh")
    _dome = max(np.ptp(_binned("dx_plane", "xh")), np.ptp(_binned("dx_plane", "yh")))
    _flat = max(
        np.nanmax(np.abs(_binned(f"{a}_{m}", pos)))
        for a in ("dx", "dy")
        for m in ("quadratic", "fpa")
        for pos in ("xh", "yh")
    )
    _corner = resid_models.filter((pl.col("xh").abs() > 0.8) & (pl.col("yh").abs() > 0.8))

    def _row(m):
        return tuple(np.nanmedian(np.abs(_corner[f"{a}_{m}"].to_numpy())) for a in ("dx", "dy"))

    _pc, _qc, _fc = (_row(m) for m in ("plane", "quadratic", "fpa"))
    mo.md(rf"""
    Along the dispersion the plane leaves a bowl: the median residual is {_bowl[0]:+.1f} and {_bowl[-1]:+.1f} px
    at the two ends of $\hat y$ and {_bowl[2]:+.1f} px in the middle, the signature of curvature. Across, the
    curvature changes sign from one detector to the next, so the median over all detectors shows only a weak
    trend ({_dome:.1f} px peak to peak), while each detector's plane is off by 1–3 px (figure above). The
    quadratic and the final model show no trend with position: every binned median is within {_flat:.2f} px of
    zero. In the {_corner.height} stars in the detector corners ($|\hat x|, |\hat y| > 0.8$), where the stage-1
    search clipped (§3), the median absolute residual across is {_pc[0]:.2f} px for the plane, {_qc[0]:.2f} px for
    the quadratic and {_fc[0]:.2f} px for the final model (along: {_pc[1]:.2f}, {_qc[1]:.2f} and {_fc[1]:.2f} px).
    The residual scatters over all stars are {nmad(resid_models["dx_quadratic"]):.2f} px (quadratic) and
    {nmad(resid_models["dx_fpa"]):.2f} px (final) across.
    """)
    return


@app.cell(hide_code=True)
def _(corr, cv_fpa, cv_sca, mo, np):
    _o = corr.poly_order
    _rows = "\n".join(
        f"| {n} | {v['dx']:.3f} | {v['dy']:.3f} |{' **chosen**' if n == _o else ''} |"
        for n, v in cv_fpa.items()
    )
    mo.md(rf"""
    The plane's 1–3 px scatter of §2 is not measurement noise: a quadratic predicts each star to
    {cv_sca[:, 2].min():.2f}–{cv_sca[:, 2].max():.2f} px across and {cv_sca[:, 5].min():.2f}–{cv_sca[:, 5].max():.2f}
    px along. A cubic improves further across: median {np.median(cv_sca[:, 3]):.2f} against
    {np.median(cv_sca[:, 2]):.2f} px, better on {int((cv_sca[:, 3] < cv_sca[:, 2]).sum())} of 18 detectors. So
    the curvature across goes beyond quadratic. Along, the cubic is better on only
    {int((cv_sca[:, 6] < cv_sca[:, 5]).sum())} detectors (median {np.median(cv_sca[:, 6]):.2f} against
    {np.median(cv_sca[:, 5]):.2f} px): the edge measurement, about 0.5 px per star, hides anything beyond
    quadratic.

    **Focal plane.** One polynomial of total order $n$ in $(\xi, \eta)$, fitted to all detectors, is what the
    `xmap`/`ymap` format holds. A quadratic in $(\hat x, \hat y)$ inside each detector stays a quadratic in
    $(\xi, \eta)$, because the detector mapping is linear, but 18 independent quadratics are not one polynomial.
    The test is to leave out one whole detector and predict it from the fit to the others:

    | order $n$ | NMAD Δx [pix] | NMAD Δy [pix] | |
    |---:|---:|---:|:---|
    {_rows}

    The order is the lowest within 0.05 px of the best in both axes: {_o}. It predicts a missing detector about
    as well as that detector's own quadratic predicts its stars, so one focal-plane polynomial loses nothing
    against 18 per-detector fits.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Validation

    Three tests, shown in the figure from left to right:

    1. **Leave one detector out.** The order-chosen polynomial, refitted without one detector, predicts its
       stars' shifts.
    2. **Re-registration against the corrected model.** We load the corrected model through
       `roman_disperser` like the ground one and register it again on every detector with the original
       SCA 1 settings of `register_traces` (±40 px around the model, no start planes). Every detector
       should give planes near zero.
    3. **Repeat exposures.** The fit did not use the four repeats of SCA 1. They come from different
       times and pointings, so different stars fall on the detector. The figure shows the median sub-pixel
       residual of each exposure against the corrected model.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, FULL, MUTED, ORANGE, check, np, pl, plt, res, resfull):
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2, 2, 1.3]})
    _k = resfull.filter(pl.col("loo_dx").is_finite()).with_columns(
        rx=pl.col("dx") - pl.col("loo_dx"), ry=pl.col("dy") - pl.col("loo_dy")
    )
    _g = (
        _k.group_by("sca")
        .agg(
            pl.col("rx").median().alias("mx"),
            pl.col("ry").median().alias("my"),
            pl.col("rx").quantile(0.16).alias("lx"),
            pl.col("rx").quantile(0.84).alias("hx"),
            pl.col("ry").quantile(0.16).alias("ly"),
            pl.col("ry").quantile(0.84).alias("hy"),
        )
        .sort("sca")
    )
    _s = _g["sca"].to_numpy()
    _ax = _axes[0]
    for _off, _m, _l, _h, _c, _lab in (
        (-0.15, "mx", "lx", "hx", MUTED, "Δx"),
        (0.15, "my", "ly", "hy", BLUE, "Δy"),
    ):
        _ax.errorbar(
            _s + _off,
            _g[_m],
            yerr=[_g[_m] - _g[_l], _g[_h] - _g[_m]],
            fmt="o",
            color=_c,
            ms=5,
            capsize=0,
            label=_lab,
        )
    _ax.axhline(0, color=MUTED, lw=0.8)
    _ax.set_xticks(_s)
    _ax.tick_params(axis="x", labelsize=7)
    _ax.set_xlabel("SCA left out")
    _ax.set_ylabel("measured − predicted [pix]")
    _ax.set_title("1. leave one detector out (16–84 %)", loc="left", fontsize=10)
    _ax.legend(fontsize=8)

    _ax = _axes[1]
    _a = np.array(check["dx_plane"].to_list())
    _b = np.array(check["dy_plane"].to_list())
    _cs = check["sca"].to_numpy()
    _ax.errorbar(
        _cs - 0.15, _a[:, 0], yerr=check["dx_scatter"], fmt="o", color=MUTED, ms=5, capsize=0, label="Δx"
    )
    _ax.errorbar(
        _cs + 0.15, _b[:, 0], yerr=check["dy_scatter"], fmt="o", color=BLUE, ms=5, capsize=0, label="Δy"
    )
    _ax.axhline(0, color=MUTED, lw=0.8)
    _ax.set_xticks(_cs)
    _ax.tick_params(axis="x", labelsize=7)
    _ax.set_xlabel("SCA")
    _ax.set_ylabel("plane at detector centre [pix]")
    _ax.set_title("2. corrected model, ±40 px search", loc="left", fontsize=10)
    _ax.legend(fontsize=8)

    _ax = _axes[2]
    _r = (
        res.filter(pl.col("sca") == 1)
        .group_by("exposure")
        .agg(
            pl.col("res_dx").median(),
            pl.col("res_red").median(),
            (1.4826 * (pl.col("res_dx") - pl.col("res_dx").median()).abs().median() / pl.len().sqrt()).alias(
                "ex"
            ),
            (
                1.4826 * (pl.col("res_red") - pl.col("res_red").median()).abs().median() / pl.len().sqrt()
            ).alias("ey"),
        )
        .sort("exposure")
    )
    _i = np.arange(_r.height)
    _fit = (_r["exposure"] == FULL).to_numpy()
    _ax.errorbar(_i - 0.1, _r["res_dx"], yerr=_r["ex"], fmt="o", color=MUTED, ms=5, capsize=0, label="Δx")
    _ax.errorbar(_i + 0.1, _r["res_red"], yerr=_r["ey"], fmt="o", color=BLUE, ms=5, capsize=0, label="Δy")
    _ax.plot(
        _i[_fit] + 0.1,
        _r["res_red"].to_numpy()[_fit],
        "o",
        mfc="none",
        mec=ORANGE,
        ms=10,
        mew=1.5,
        label="in fit",
    )
    _ax.axhline(0, color=MUTED, lw=0.8)
    _ax.set_xticks(_i, [e.removeprefix("r01042") for e in _r["exposure"]], rotation=60, fontsize=6)
    _ax.set_ylabel("median residual [pix]")
    _ax.set_title("3. SCA 1, 5 exposures", loc="left", fontsize=10)
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(FULL, check, mo, nmad, np, pl, res, resfull):
    _k = resfull.filter(pl.col("loo_dx").is_finite())
    _per = (
        _k.group_by("sca")
        .agg(
            (pl.col("dx") - pl.col("loo_dx")).median().abs().alias("a"),
            (pl.col("dy") - pl.col("loo_dy")).median().abs().alias("b"),
        )
        .with_columns(w=pl.max_horizontal("a", "b"))
        .sort("w", descending=True)
    )
    _worst = float(_per["w"][0])
    _bad = _per.filter(pl.col("w") > 1.0)["sca"].sort().to_list()
    _rest = float(_per.filter(pl.col("w") <= 1.0)["w"].max())
    _a = np.array(check["dx_plane"].to_list())
    _b = np.array(check["dy_plane"].to_list())
    _rep = res.filter((pl.col("sca") == 1) & (pl.col("exposure") != FULL))
    _m = _rep.group_by("exposure").agg(pl.col("res_dx").median(), pl.col("res_red").median())
    _all1 = res.filter(pl.col("sca") == 1)
    # error of the difference of two exposure medians (median error = 1.2533 sigma / sqrt(n))
    _ex = np.sqrt(2) * 1.2533 * nmad(_all1["res_dx"]) / np.sqrt(_all1.height / 5)
    _ey = np.sqrt(2) * 1.2533 * nmad(_all1["res_red"]) / np.sqrt(_all1.height / 5)
    _big = np.ptp(_m["res_red"].to_numpy()) / _ey > 3 or np.ptp(_m["res_dx"].to_numpy()) / _ex > 3
    _verdict = (
        "the trace position changes from one exposure to the next by more than the measurement error, a limit "
        "for any static model"
        if _big
        else "the exposures agree within their errors"
    )
    mo.md(rf"""
    1. Left out of the fit, a detector's stars are predicted to an NMAD of
       {nmad(_k["dx"] - _k["loo_dx"]):.2f} px across and {nmad(_k["dy"] - _k["loo_dy"]):.2f} px along; the worst
       per-detector median offset is {_worst:.2f} px, on {" and ".join(f"SCA {s}" for s in _bad)} along
       the dispersion. These sit at the corners of the focal plane, where leaving one out means extrapolating
       the polynomial; every other detector is within {_rest:.2f} px.
    2. Against the corrected model, the plane constants $a$ of `register_traces` are all within
       {np.abs(_a[:, 0]).max():.2f} px (across) and {np.abs(_b[:, 0]).max():.2f} px (along) of zero. This test
       inherits the pixel locking of `register_traces` (§3), so it checks the placement to about 0.3 px
       across, not better.
    3. The repeats' median residuals are within {np.abs(_m["res_dx"].to_numpy()).max():.2f} px across and
       {np.abs(_m["res_red"].to_numpy()).max():.2f} px along ({_rep.height} stars). The largest difference
       between two exposures is {np.ptp(_m["res_dx"].to_numpy()) / _ex:.0f} times its error across and
       {np.ptp(_m["res_red"].to_numpy()) / _ey:.0f} times along: {_verdict}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Stability across exposures

    We fitted the model on one exposure. Tested on all 90 prism exposures of SCA 1 and on the four corner
    detectors of 17 of them, it holds across the dispersion; along it, the whole focal plane's traces move
    together by up to about 3 px from exposure to exposure. Fit one along-dispersion offset per exposure.
    Details: [prism trace stability across exposures](prism_stability_1042.md).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. The wavelength direction

    A shift of `xmap`/`ymap` moves a trace as a whole. An error of the model's dispersion (`ids`) or curvature
    (`crv`) would instead change with wavelength along the trace. Two tests, on the residuals against the
    corrected model:

    - **Across.** We measure the cross-dispersion offset in six wavelength segments of each trace
      (0.8–1.75 µm), relative to the offset of the whole trace. A tilt of the trace relative to the model makes it run
      linearly with the detector row; a curvature error would bend it.
    - **Along.** The distance between the blue and red sensitivity cut-offs, observed minus model, measures the
      error of the trace length.

    Left: the median segment offset of each detector against wavelength. Middle: the median tilt of each
    detector, fitted per star (`roman_hack.prism.trace_tilt`). Right: the trace-length error.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, FULL, MUTED, ORANGE, np, pl, plt, res):
    _edges = np.array(res["segment_edges_um"][0].to_list())
    _mid = 0.5 * (_edges[1:] + _edges[:-1])
    _seg = np.array(res["res_dx_seg"].to_list()) - res["res_dx"].to_numpy()[:, None]
    _full = (res["exposure"] == FULL).to_numpy()
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.2, 1.3, 1.3]})
    _ax = _axes[0]
    for _s in range(1, 19):
        _sel = _full & (res["sca"] == _s).to_numpy()
        _ax.plot(_mid, np.nanmedian(_seg[_sel], axis=0), "-", color=MUTED, lw=1, alpha=0.7)
    _sel = _full & (res["sca"] == 14).to_numpy()
    _ax.plot(_mid, np.nanmedian(_seg[_sel], axis=0), "o-", color=BLUE, lw=2, ms=5, label="SCA 14")
    _sel = _full & (res["sca"] == 1).to_numpy()
    _ax.plot(_mid, np.nanmedian(_seg[_sel], axis=0), "o-", color=ORANGE, lw=2, ms=5, label="SCA 1")
    _ax.axhline(0, color=MUTED, lw=0.8)
    _ax.set_xlabel("wavelength [µm]")
    _ax.set_ylabel("segment − whole-trace offset [pix]")
    _ax.set_title("across, per detector (median)", loc="left", fontsize=10)
    _ax.legend(fontsize=8)

    _t = (
        res.with_columns(pct=(pl.col("res_blue") - pl.col("res_red")) / pl.col("length_model") * 100)
        .group_by("exposure", "sca")
        .agg(
            pl.col("tilt_deg").median().alias("tilt"),
            (
                1.4826 * (pl.col("tilt_deg") - pl.col("tilt_deg").median()).abs().median() / pl.len().sqrt()
            ).alias("et"),
            pl.col("pct").median(),
            (1.4826 * (pl.col("pct") - pl.col("pct").median()).abs().median() / pl.len().sqrt()).alias("ep"),
        )
        .sort("sca", "exposure")
    )
    _f = _t.filter(pl.col("exposure") == FULL)
    _r = _t.filter(pl.col("exposure") != FULL)
    for _ax, _col, _err, _lab in (
        (_axes[1], "tilt", "et", "tilt [deg]"),
        (_axes[2], "pct", "ep", "trace length error [%]"),
    ):
        _ax.errorbar(
            _f["sca"], _f[_col], yerr=_f[_err], fmt="o", color=BLUE, ms=5, capsize=0, label="exposure in fit"
        )
        _ax.errorbar(
            _r["sca"] + np.linspace(0.15, 0.45, _r.height),
            _r[_col],
            yerr=_r[_err],
            fmt="s",
            color=ORANGE,
            ms=4,
            capsize=0,
            label="SCA 1 repeats",
        )
        _ax.axhline(0, color=MUTED, lw=0.8)
        _ax.set_xticks(range(1, 19))
        _ax.tick_params(axis="x", labelsize=8)
        _ax.set_xlabel("SCA")
        _ax.set_ylabel(_lab)
        _ax.legend(fontsize=8)
    _axes[1].set_title("tilt of the trace relative to the model", loc="left", fontsize=10)
    _axes[2].set_title("blue-to-red distance, observed vs model", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(FULL, cite, mo, nmad, np, pl, res, resfull):
    _edges = np.array(res["segment_edges_um"][0].to_list())
    _seg = np.array(resfull["res_dx_seg"].to_list()) - resfull["res_dx"].to_numpy()[:, None]
    _tilt = resfull.group_by("sca").agg(pl.col("tilt_deg").median()).sort("sca")
    _t1 = res.filter(pl.col("sca") == 1).group_by("exposure").agg(pl.col("tilt_deg").median())["tilt_deg"]
    _p = resfull.with_columns(p=(pl.col("res_blue") - pl.col("res_red")) / pl.col("length_model") * 100)
    _pp = _p.group_by("sca").agg(pl.col("p").median())["p"]
    _p1 = (
        res.filter(pl.col("sca") == 1)
        .with_columns(p=(pl.col("res_blue") - pl.col("res_red")) / pl.col("length_model") * 100)
        .group_by("exposure")
        .agg(pl.col("p").median())["p"]
    )
    _len = float(resfull["length_model"].median())
    _ends = max(
        np.nanmax(np.abs(np.nanmedian(_seg[(resfull["sca"] == s).to_numpy()][:, [0, -1]], axis=0)))
        for s in range(1, 19)
    )
    mo.md(rf"""
    **Across: a tilt, no curvature error.** On every detector the segment offsets run monotonically from blue
    to red, approximately linearly with the detector row: the trace is tilted relative to the model, by
    {_tilt["tilt_deg"].min():+.2f}° to {_tilt["tilt_deg"].max():+.2f}° depending on the detector (per-star NMAD
    {nmad(resfull["tilt_deg"]):.2f}°, so a per-detector error of about 0.01°). The five SCA 1 exposures agree
    ({_t1.min():+.3f}° to {_t1.max():+.3f}°): the tilt is stable. At a trace end it moves the trace by at most
    {_ends:.2f} px (per-detector median), a fraction of the trace width. The tilt does not
    follow a smooth pattern over the focal plane (§2 map): neighbouring
    detectors differ by 0.1°. That is the signature of small rotations of the detectors (1–4 mrad) relative to
    the model's layout. The v0.8 format has one global `pos_angle_detector`, which `roman_disperser` uses only
    to draw the detector outlines; the field-dependent `crv` terms could absorb the tilt only approximately.
    A per-detector rotation term would be the natural place.

    **Along: traces about {np.nanmedian(_p["p"].to_numpy()):.2f} % longer.** The blue-to-red distance exceeds
    the model by {_pp.min():+.2f} to {_pp.max():+.2f} % per detector (about {_len:.0f} px long, so up to
    {_pp.max() * _len / 100:.1f} px); the SCA 1 exposures give {_p1.min():+.2f} to {_p1.max():+.2f} %. This is
    the same quantity as the +0.3 % on the [SCA 1 page](prism_trace_correction.md). It cannot be separated
    from an error of the pre-flight sensitivity curves. At the blue cut-off (0.762 µm) the corrected model
    disperses about 0.45 px/nm on SCA 1 (0.40 px/nm at 0.8 µm, the 25 Å per row of the
    [prism spectra page](prism_spectra_1042.md); the [SCA 1 page](prism_trace_correction.md), §1,
    explains why the blue end disperses most). A blue cut-off 1 to 3 nm off would therefore move the edge
    by the measured amounts, and ground tests found the prism's edges shifting by up to several nm off-axis
    ({cite("bray2024")}, as summarised by {cite("rdox_prism")}).
    So we do not fold it into `ids`.
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 8. Where the shift could come from

    We measure the shifts between the trace on the image and the direct position from the Level 2 GWCS
    projected through the trace model. The model places each trace relative to that direct position, so
    an error in the position, or in how the model maps it to the focal plane, moves the trace by nearly
    the same amount. The GWCS and the trace model use different focal-plane geometries. The GWCS converts
    detector pixels, through a 2-D distortion polynomial per detector from a CRDS reference file, to
    angles in the telescope's V2/V3 frame, and then to the sky using the exposure's recorded attitude
    ({cite("rdox_coordinates")}; {cite("romancal_assign_wcs")}; the
    [stability page](prism_stability_1042.md), §3, discusses how the attitude enters). The trace model maps detector pixels to the focal
    plane linearly, with a fixed 0.11 arcsec/px and the detector centres of its configuration. The flight
    GWCS of these exposures has pixel scales below 0.11 arcsec/px that vary with the detector (figure
    below). In an exploratory comparison (not reproduced on this page) of the GWCS `v2v3` frame with the
    model's `xy_centers`, detector centres also differed by up to 40 arcsec. A pixel-scale error of 5 % is
    about 100 px at the edge of a detector, the size of the slopes we measure. So a large part of the
    correction is probably the trace model's simplified focal-plane geometry, not its dispersion. The
    correction calibrates the pair "Level 2 GWCS + trace model": use it with direct positions computed the
    same way.

    The figure shows the GWCS pixel scale of each detector at its centre.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, FULL, L2, MUTED, np, plt, rdm):
    _scale = []
    for _s in range(1, 19):
        _w = rdm.open(str(L2 / f"{FULL}_0001_wfi{_s:02d}_prism_cal.asdf")).meta.wcs
        _ra, _dec = _w(np.array([2043.5, 2044.5, 2043.5]), np.array([2043.5, 2043.5, 2044.5]))
        _c = np.cos(np.radians(_dec[0]))
        _sx = 3600 * np.hypot((_ra[1] - _ra[0]) * _c, _dec[1] - _dec[0])
        _sy = 3600 * np.hypot((_ra[2] - _ra[0]) * _c, _dec[2] - _dec[0])
        _scale.append((_s, _sx, _sy))
    _scale = np.array(_scale)
    _fig, _ax = plt.subplots(figsize=(9, 3.2))
    _ax.plot(_scale[:, 0] - 0.12, _scale[:, 1], "o", color=MUTED, ms=7, label="along x (across dispersion)")
    _ax.plot(_scale[:, 0] + 0.12, _scale[:, 2], "o", color=BLUE, ms=7, label="along y (along dispersion)")
    _ax.axhline(0.11, color=MUTED, lw=1, ls="--")
    _ax.text(18.6, 0.11, "trace model: 0.11", va="bottom", ha="right", fontsize=8, color=MUTED)
    _ax.set_xticks(range(1, 19))
    _ax.set_xlabel("SCA")
    _ax.set_ylabel("pixel scale [arcsec/pix]")
    _ax.legend(fontsize=8, loc="lower left")
    _ax.set_title("Level 2 GWCS pixel scale at each detector's centre", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(corr, mo, reference_list):
    _refs = reference_list(
        [
            "bray2024",
            "fischler1981",
            "rdox_prism",
            "rdox_coordinates",
            "rdox_wfi_description",
            "romancal_assign_wcs",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    ## 9. Using it

    **Downloads:** [`Roman_prism_OpticalModel_v0.8_fpacorr.yaml`](../data/roman_disperser/Roman_prism_OpticalModel_v0.8_fpacorr.yaml)
    (the corrected model) and
    [`prism_trace_correction_fpa.yaml`](../data/roman_disperser/prism_trace_correction_fpa.yaml)
    (the correction record).

    `Roman_prism_OpticalModel_v0.8_fpacorr.yaml` is the ground model with $\delta X$ and $\delta Y$ added to
    the first {corr.poly_order + 1} × {corr.poly_order + 1} corner of `xmap_ij_coeff` and `ymap_ij_coeff`
    (order "1" only; `ids`, `crv` and the sensitivity unchanged). Load it in `roman_disperser` in place of the
    ground model. `prism_trace_correction_fpa.yaml` records the coefficient changes, the base model's SHA-256
    (it refuses to apply to a different base), the detectors it was fitted on and per-detector diagnostics.
    With `roman_hack`:

    ```python
    from roman_hack import prism_correction as pc

    corr = pc.FocalPlaneCorrection.read("products/roman_disperser/prism_trace_correction_fpa.yaml")
    corr.write_model(base_model_path, "Roman_prism_OpticalModel_v0.8_fpacorr.yaml")
    ```

    ## Caveats

    - One full exposure: we fit the polynomial on {len(corr.valid_sca)} detectors of a single pointing.
      §6 tests stability over time on SCA 1 (90 exposures) and four corner detectors: along the
      dispersion the trace shifts by 1 to 3 px between exposures, so fit one along-dispersion offset per
      exposure.
    - Order {corr.poly_order} in $(\xi, \eta)$ has {(corr.poly_order + 1) * (corr.poly_order + 2) // 2}
      coefficients per axis. It describes this focal plane inside the detectors; do not evaluate it
      outside them.
    - As on SCA 1, the along-dispersion anchor is the red cut-off of the pre-flight sensitivity curve, and
      direct positions come from the Level 2 GWCS (§8).
    - Not corrected: the per-detector trace tilt (up to about 0.2°) and the 0.2 % trace-length excess (§7).
      Both stay below a pixel at the trace ends.
    - We calibrated the ridge-to-trace distance (52 px) on SCA 1. It only sets the start; the registration
      that follows does not use it.

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
