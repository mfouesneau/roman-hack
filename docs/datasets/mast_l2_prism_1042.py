import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    layout_file="layouts/mast_l2_prism_1042.slides.json",
)


@app.cell(hide_code=True)
def _():

    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import roman_datamodels as rdm

    from roman_hack import flux_to_abmag, load_catalogue, prism
    from roman_hack.paths import MAST_ROOT
    from roman_hack.references import cite, citet, reference_list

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
    return (
        BLUE,
        INK,
        MAST_ROOT,
        MUTED,
        ORANGE,
        cite,
        citet,
        flux_to_abmag,
        jnp,
        load_catalogue,
        mo,
        np,
        pl,
        plt,
        prism,
        rdm,
        reference_list,
    )


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    # Prism exposure from program 1042 (MAST Level 2)

    /// admonition | BLUF / TL;DR
        type: abstract

    One 298 s P127 prism exposure on detector WFI01, taken on 23 October 2026 in the EDF-N field, from
    commissioning calibration program 1042
    ([CAR-192 "Ice Characterization – Trending WSM (Prism)"](https://www.stsci.edu/roman-program-info/program/?program=1042);
    {cite("stsci2026a")}), which monitors the ice that builds up on the WFI detectors ({cite("stsci2026b")}).
    The Level 2 `_cal` file holds the dispersed image in DN/s; the pipeline did not flat-field or
    flux-calibrate it. The ground (pre-flight) prism trace model from `roman_disperser` gets the trace shape right but
    misplaces it. On 47 isolated EDF-N catalogue stars (F146 18.1–20.5), the predicted traces
    must move by −40 to −16 px across the dispersion and by +46 to −37 px along it, both changing
    linearly over the detector. Two fitted planes place the traces to 1.8 px (across) and 2.9 px
    (along, ≈ 0.027 µm at the 1.82 µm red cut-off) per star. The
    [correction page](../analysis/prism_trace_correction.md) writes the same correction as a
    `roman_disperser` model; there the blue cut-off confirms the model's trace length to 0.3 %. Mask only `DO_NOT_USE` (and
    `GW_AFFECTED_DATA`) pixels: `JUMP_DET` flags sit on the bright trace cores.
    ///

    In slitless data, where each source sits on the sky sets the wavelength at a pixel
    ([WFI overview](../roman_wfi.md), section 3), so extracting a spectrum needs the source's direct
    position and a trace model that maps that position and a wavelength to a pixel.

    **Inputs.**

    - `data/roman/mast/1042/L2/r0104201001001001001_0001_wfi01_prism_cal.asdf` (MAST, RomanCAL Level 2,
      downloaded 14 December 2026; we have not scripted the download yet).
    - EDF-N catalogue of [roman-comm-cat v0.1](roman_comm_cat.md), for source positions and F146 magnitudes.
    - Prism optical model `Roman_prism_OpticalModel_v0.8.yaml` (ground, 2025-09-17) and the SCA 1 prism
      sensitivity curve, from the `roman_disperser_data` releases; evaluated with
      [roman_disperser](https://github.com/ivastar/roman_disperser) (JAX) through `roman_hack.prism`.

    **Notation and units.** Detector pixels $(x, y)$ are 0-based, as returned by the Level 2 GWCS;
    the prism disperses along $y$, red (1.8 µm) at low $y$. Image values in DN/s. Wavelength $\lambda$
    in µm. "Direct position" is where a source would fall without the prism, computed from its catalogue
    RA, Dec with the exposure's GWCS. We write offsets as planes over the detector,
    $\Delta = a + b\,\hat x + c\,\hat y$ with $\hat x = (x - 2043.5)/2044$, $\hat y = (y - 2043.5)/2044$,
    so $b$ and $c$ are the changes from the detector centre to its edges. Magnitudes are AB, F146
    point-source totals (`flux_nat_tot_0p5_F146`), not corrected for Galactic extinction.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The exposure
    """)


@app.cell
def _(MAST_ROOT, np, prism, rdm):
    PRISM_FILE = MAST_ROOT / "1042/L2/r0104201001001001001_0001_wfi01_prism_cal.asdf"
    exposure = rdm.open(str(PRISM_FILE))
    # sky-subtracted, NaN where DO_NOT_USE or GW_AFFECTED_DATA (JUMP_DET pixels are kept: see caveats)
    im, sky = prism.prepare_image(exposure.data, exposure.dq)
    _m = exposure.meta
    meta_rows = {
        "program": f"{_m.observation.program}: {_m.program.title}",
        "visit / exposure": f"{_m.observation.visit_id} / {_m.observation.exposure}",
        "detector, element": f"{_m.instrument.detector}, {_m.instrument.optical_element}",
        "start (UTC)": str(_m.exposure.start_time),
        "exposure time": f"{_m.exposure.exposure_time:.1f} s ({_m.exposure.ma_table_name})",
        "aperture, RA/Dec ref": f"{_m.wcsinfo.aperture_name}, {_m.wcsinfo.ra_ref:.4f}, {_m.wcsinfo.dec_ref:.4f}",
        "flat field": str(_m.cal_step.flat_field),
        "flux conversion": str(_m.photometry.conversion_megajanskys),
        "median sky": f"{sky:.3f} DN/s",
        "masked pixels (DO_NOT_USE, GW_AFFECTED_DATA)": f"{100 * np.isnan(im).mean():.1f} %",
    }
    meta_rows
    return exposure, im


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    The pipeline skips the flat field (normal for slitless data: the flat depends on wavelength) and
    leaves the `photometry` block empty, so values stay in DN/s: it does not apply the flatfield reference
    file to data obtained in spectroscopic mode ({cite("stsci_elp")}). The [WFI overview](../roman_wfi.md),
    section 4, explains why and how slitless extraction flat-fields instead, and defines DN and the gain.

    Below, the whole detector (4 × 4 binned) with the direct positions of catalogue stars brighter than
    F146 = 20 (circles). Every spectrum is a short vertical streak displaced from its circle; the
    rest of this page is about predicting that displacement.
    """)


@app.cell
def _(exposure, flux_to_abmag, load_catalogue, pl, prism):
    _cols = ["id", "ra", "dec", "is_star", "flag_saturated", "flux_nat_tot_0p5_F146", "flux_tot_F146"]
    # sources up to 300 px off the detector, whose spectra can still land on it
    sources = prism.project_catalogue(
        load_catalogue("edfn", columns=_cols, lazy=True), exposure.meta.wcs
    ).with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")),
        mtot=flux_to_abmag(pl.col("flux_tot_F146")),
    )
    on_chip = sources.filter(pl.col("x").is_between(0, 4087) & pl.col("y").is_between(0, 4087))
    {"sources on chip": on_chip.height, "stars": on_chip["is_star"].sum()}
    return (sources,)


@app.cell
def _(ORANGE, im, np, pl, plt, sources):
    # 4x4 block mean over the unmasked pixels only; fully masked blocks stay NaN (shown blank)
    _blk = im.reshape(1022, 4, 1022, 4)
    _ok = np.isfinite(_blk)
    _n = _ok.sum(axis=(1, 3))
    _sum = np.where(_ok, _blk, 0.0).sum(axis=(1, 3))
    _b = np.full(_n.shape, np.nan)
    np.divide(_sum, _n, out=_b, where=_n > 0)
    _fig, _ax = plt.subplots(figsize=(7, 7))
    _ax.imshow(
        _b,
        origin="lower",
        cmap="Greys",
        vmin=np.nanpercentile(_b, 5),
        vmax=np.nanpercentile(_b, 99.5),
        extent=(-0.5, 4087.5, -0.5, 4087.5),
    )
    _s = sources.filter(pl.col("is_star") & (pl.col("m146") < 20))
    _ax.scatter(
        _s["x"], _s["y"], s=40, facecolors="none", edgecolors=ORANGE, lw=0.8, label="star, direct position"
    )
    _ax.set_xlim(-0.5, 4087.5)
    _ax.set_ylim(-0.5, 4087.5)
    _ax.set_xlabel("x [pix]")
    _ax.set_ylabel("y [pix]")
    _ax.grid(False)
    _ax.legend(loc="upper right")
    _ax.set_title("WFI01 prism exposure (4×4 binned, sky subtracted)", loc="left", fontsize=11)
    _fig


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 2. The trace model

    The prism optical model maps a direct position and a wavelength to a detector position. At the
    detector centre the trace spans about 190 px from 0.75 to 1.85 µm. The dispersion is very uneven:
    about 0.0025 µm/px at 0.8 µm and 0.0094 µm/px at 1.8 µm, i.e. the blue end is spread out and
    the red end compressed, because the refractive index of the prism glass changes fastest in the blue
    ([WFI overview](../roman_wfi.md), section 3). The sensitivity curve of detector 1 has two sharp edges, a rise at
    0.762 µm and a fall at 1.817 µm (dotted lines). They bound the prism bandpass: 760–1800 nm on the RDox
    Prism page (on-axis laboratory values;
    [RDox, prism](https://roman-docs.ipac.caltech.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/prism);
    {cite("bray2024")}), 0.75–1.80 µm on the RDox optical-elements page ({cite("rdox_wfi_elements")}).
    We use the red edge as a wavelength anchor. A sharp edge in the sensitivity becomes a sharp
    edge in every spectrum at the same wavelength, whatever the source, so its pixel position measures where
    the model's wavelength scale lands.
    """)


@app.cell
def _(BLUE, INK, MUTED, jnp, np, plt, prism):
    trace0 = prism.PrismTrace.from_model(sca=1)
    sens_wl, sens = prism.load_sensitivity(1)
    lam_blue, lam_red = prism.sensitivity_edges(sens_wl, sens)
    _wl = np.linspace(0.75, 1.85, 221)
    _xt, _yt = trace0(2043.5, 2043.5, jnp.asarray(_wl))
    _dy = np.asarray(_yt) - 2043.5
    _fig, (_a1, _a2, _a3) = plt.subplots(1, 3, figsize=(12, 3.4))
    _a1.plot(_wl, _dy, color=BLUE)
    _a1.set_xlabel("λ [µm]")
    _a1.set_ylabel("y − y_direct [pix]")
    _a1.set_title("trace position (detector centre)", loc="left", fontsize=10)
    _a2.plot(_wl, np.abs(np.gradient(_wl, _dy)), color=BLUE)
    _a2.set_xlabel("λ [µm]")
    _a2.set_ylabel("|dλ/dy| [µm/pix]")
    _a2.set_title("dispersion", loc="left", fontsize=10)
    _a3.plot(sens_wl, sens, color=INK, lw=1.5)
    for _l in (lam_blue, lam_red):
        _a3.axvline(_l, color=MUTED, ls=":", lw=1.2)
    _a3.set_xlim(0.6, 2.0)
    _a3.set_xlabel("λ [µm]")
    _a3.set_ylabel("sensitivity / max")
    _a3.set_title("SCA 1 prism sensitivity", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return lam_red, sens, sens_wl, trace0


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Raw predictions against the data

    The six brightest unsaturated, isolated stars (no catalogue source brighter than the star + 2.5 mag
    within 12 px across and 260 px along the dispersion). Red: the model trace from 0.75 to 1.85 µm,
    with wavelengths marked; cyan cross: direct position. The observed streaks have the predicted shape
    but sit about 30 px to the left, and their vertical position does not match either.
    """)


@app.cell
def _(prism, sources):
    stars = prism.isolated_stars(sources)
    {
        "isolated stars (F146 < 20.5)": stars.height,
        "F146 range": (round(stars["m146"].min(), 2), round(stars["m146"].max(), 2)),
    }
    return (stars,)


@app.cell
def _(im, jnp, np, plt):
    _marks = np.array([0.75, 0.9, 1.0, 1.2, 1.4, 1.6, 1.85])

    def cutouts(trace, rows, title):
        """Show 2×3 cutouts with the trace of `trace` overlaid."""
        fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
        for ax, r in zip(axs.flat, rows, strict=False):
            xt, yt = (np.asarray(v) for v in trace(r["x"], r["y"], jnp.asarray(_marks)))
            xc, yc, hw = int(r["x"]), int(r["y"]), 150
            sub = im[yc - hw : yc + hw, xc - hw : xc + hw]
            ax.imshow(
                sub,
                origin="lower",
                cmap="Greys",
                vmin=np.nanpercentile(sub, 5),
                vmax=np.nanpercentile(sub, 99.7),
                extent=(xc - hw - 0.5, xc + hw - 0.5, yc - hw - 0.5, yc + hw - 0.5),
            )
            ax.plot(xt, yt, ".-", color="#d62728", ms=5, lw=0.8)
            ax.plot(r["x"], r["y"], "+", color="#00b894", ms=14, mew=1.5)
            for xx, yy, lam in zip(xt, yt, _marks, strict=True):
                ax.annotate(
                    f"{lam:.2f}",
                    (xx, yy),
                    fontsize=6,
                    color="#d62728",
                    xytext=(4, 0),
                    textcoords="offset points",
                )
            ax.set_title(f"F146 = {r['m146']:.1f} at ({r['x']:.0f}, {r['y']:.0f})", fontsize=9)
            ax.grid(False)
        fig.suptitle(title, x=0.02, ha="left", fontsize=11)
        fig.tight_layout()
        return fig

    return (cutouts,)


@app.cell
def _(cutouts, stars, trace0):
    cutouts(trace0, list(stars.head(6).iter_rows(named=True)), "ground model, no correction")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Across the dispersion: $\Delta x$

    For a trial shift $\delta$, we sample the image along all predicted star traces (0.85 to 1.7 µm)
    shifted by $\delta$ in $x$, and add up $\tanh(I/s)$ so every star weighs about the same
    (`prism.register_cross_dispersion`). The global maximum gives the common shift; repeating it star by
    star in a ±6 px window around it gives a $\Delta x$ per star, to which we fit a plane. Because the shift
    varies by more than ±6 px over the detector, we then repeat the per-star search twice within ±3 px of
    the current plane's prediction for each star (`prism.register_traces`, which also does the $\Delta y$ step
    of section 5).
    """)


@app.cell
def _(BLUE, ORANGE, im, lam_red, np, pl, plt, prism, stars, trace0):
    reg = prism.register_traces(im, trace0, stars["x"].to_numpy(), stars["y"].to_numpy(), lam_red)
    dx_global, _grid, _scores = reg.dx_global, reg.search, reg.scores
    dx_coef, dx_scatter = reg.dx_plane, reg.dx_scatter
    stars_dx = stars.with_columns(dx=pl.Series(reg.dx), keep_dx=pl.Series(reg.keep_dx))
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    _a1.plot(_grid, _scores, color=BLUE)
    _a1.axvline(dx_global, color=ORANGE, lw=1.2, ls="--")
    _a1.set_xlabel("trial Δx [pix]")
    _a1.set_ylabel("score")
    _a1.set_title(f"all stars: best Δx = {dx_global:.1f} px", loc="left", fontsize=10)
    _sc = _a2.scatter(
        stars_dx["y"],
        stars_dx["dx"] - prism.plane((0, dx_coef[1], 0), stars_dx["x"], 0 * stars_dx["y"] + 2043.5),
        c=stars_dx["x"],
        cmap="Blues",
        vmin=-1500,
        vmax=4087,
        s=28,
        edgecolors="k",
        linewidths=0.3,
    )
    _yy = np.linspace(0, 4087, 2)
    _a2.plot(
        _yy,
        prism.plane((dx_coef[0], 0, dx_coef[2]), 2043.5, _yy),
        color=ORANGE,
        lw=1.5,
        label="plane (x term removed)",
    )
    _a2.set_xlabel("direct y [pix]")
    _a2.set_ylabel("Δx − x term [pix]")
    _a2.legend(loc="lower right")
    _fig.colorbar(_sc, ax=_a2, label="direct x [pix]")
    _a2.set_title(f"per star; scatter {dx_scatter:.2f} px", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return dx_coef, dx_scatter, reg, stars_dx


@app.cell(hide_code=True)
def _(dx_coef, dx_scatter, mo):
    mo.md(rf"""
    $\Delta x = {dx_coef[0]:.1f} {dx_coef[1]:+.1f}\,\hat x {dx_coef[2]:+.1f}\,\hat y$ px, scatter
    (1.4826 × median absolute residual) {dx_scatter:.2f} px. The shift changes by up to ±{abs(dx_coef[1]) + abs(dx_coef[2]):.0f} px over
    the detector: more than the half width of a 7 px extraction box, so a constant shift is not enough.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Along the dispersion: $\Delta y$ from the red edge

    Shifting a vertical trace along itself barely changes the light it collects, so the method above
    cannot fix $\Delta y$. Instead we use the sharp fall of the sensitivity at
    $\lambda_\mathrm{red} = 1.817$ µm: along each trace (with $\Delta x$ applied), we sum 7 columns per
    row and find the row of steepest rise of the profile within ±60 px of where the model puts
    $\lambda_\mathrm{red}$ (`prism.sample_along_trace`, `prism.red_edge_offset`), then within ±20 px of the
    plane's prediction in two refinement passes. We fit the per-star difference with a plane, with 3σ
    clipping. The blue cut-off (0.762 µm) is softer, as the sensitivity only rises to 35 % of its peak there.
    The [correction page](../analysis/prism_trace_correction.md) uses it to test the length of the trace.
    """)


@app.cell
def _(np, pl, prism, reg, stars_dx):
    stars_dy = stars_dx.with_columns(dy_red=pl.Series(reg.dy), keep_dy=pl.Series(reg.keep_dy))
    dy_coef, dy_scatter = reg.dy_plane, reg.dy_scatter
    # bootstrap uncertainty of the plane coefficients
    _rng = np.random.default_rng(20261215)
    _boot = []
    for _ in range(300):
        _i = _rng.integers(0, stars_dy.height, stars_dy.height)
        _boot.append(
            prism.fit_plane(
                stars_dy["x"].to_numpy()[_i], stars_dy["y"].to_numpy()[_i], stars_dy["dy_red"].to_numpy()[_i]
            )[0]
        )
    dy_err = np.std(_boot, axis=0)
    return dy_coef, dy_err, dy_scatter, stars_dy


@app.cell
def _(BLUE, MUTED, ORANGE, dy_coef, np, pl, plt, prism, stars_dy):
    _k = stars_dy.filter(pl.col("keep_dy"))
    _r = stars_dy.filter(~pl.col("keep_dy"))
    _xterm = lambda d: prism.plane((0, dy_coef[1], 0), d["x"], 2043.5)  # noqa: E731
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.6), width_ratios=[2, 1])
    _sc = _a1.scatter(
        _k["y"],
        _k["dy_red"] - _xterm(_k),
        c=_k["x"],
        cmap="Blues",
        vmin=-1500,
        vmax=4087,
        s=28,
        edgecolors="k",
        linewidths=0.3,
        label="kept",
    )
    _a1.scatter(_r["y"], _r["dy_red"] - _xterm(_r), marker="x", color=MUTED, s=20, label="clipped")
    _yy = np.linspace(0, 4087, 2)
    _a1.plot(
        _yy,
        prism.plane((dy_coef[0], 0, dy_coef[2]), 2043.5, _yy),
        color=ORANGE,
        lw=1.5,
        label="plane (x term removed)",
    )
    _a1.set_xlabel("direct y [pix]")
    _a1.set_ylabel("Δy_red − x term [pix]")
    _a1.legend(loc="upper right", fontsize=8)
    _fig.colorbar(_sc, ax=_a1, label="direct x [pix]")
    _res = (_k["dy_red"] - prism.plane(dy_coef, _k["x"], _k["y"])).to_numpy()
    _a2.hist(_res, bins=np.arange(-15, 15.1, 1.5), color=BLUE)
    _a2.set_xlabel("residual [pix]")
    _a2.set_ylabel("stars")
    _fig.tight_layout()
    _fig


@app.cell(hide_code=True)
def _(dy_coef, dy_err, dy_scatter, mo, stars_dy):
    mo.md(rf"""
    $\Delta y = ({dy_coef[0]:.1f} \pm {dy_err[0]:.1f}) + ({dy_coef[1]:.1f} \pm {dy_err[1]:.1f})\,\hat x + ({dy_coef[2]:.1f} \pm {dy_err[2]:.1f})\,\hat y$ px 

    (bootstrap errors), scatter (1.4826 × median absolute residual)
    {dy_scatter:.1f} px, {stars_dy["keep_dy"].sum()} of {stars_dy.height} stars kept. The dominant term is
    the $\hat y$ slope: the model's along-dispersion position is off by about {abs(dy_coef[2]) / 2044 * 100:.1f} %
    of the distance from the detector centre, as if its scale along $y$ were wrong. At the red edge
    1 px ≈ 0.0094 µm, so the scatter corresponds to about {dy_scatter * 0.0094:.3f} µm per star. The few
    clipped stars sit well above the plane; they most likely have a neighbour's spectrum or a masked
    stretch near their red edge.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Corrected traces

    The same six stars with both planes applied.
    """)


@app.cell
def _(cutouts, dx_coef, dy_coef, stars, trace0):
    trace1 = trace0.with_offsets(dx_coef, dy_coef)
    cutouts(trace1, list(stars.head(6).iter_rows(named=True)), "ground model + Δx, Δy planes")
    return (trace1,)


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 7. A first extracted spectrum

    Box extraction (7 px wide) of the brightest isolated star on the corrected trace, in DN/s per
    detector row (left), and divided by the SCA 1 sensitivity and by the wavelength step per row, i.e.
    proportional to $F_\lambda$ up to an unknown constant (right). The right panel is only indicative: the
    sensitivity curve is pre-flight, there is no flat field, and only the red edge anchors the wavelength
    scale. We fill masked pixels from the rows above and below in the same column.

    Two checks come for free. The observed blue cut-off falls at about 0.765 µm, close to the sensitivity
    edge (0.762 µm), so the model's trace length is roughly right for this star. The dip near 0.86 µm lies
    where the Ca II triplet (0.850–0.866 µm; {cite("cenarro2001")}) of a cool star would be, but this
    needs confirmation on more stars before it means anything.
    """)


@app.cell
def _(BLUE, INK, im, np, plt, prism, sens, sens_wl, stars, trace1):
    _r = stars.row(0, named=True)
    _lam, _counts = prism.box_extract(im, trace1, _r["x"], _r["y"], np.linspace(0.7, 1.95, 400))
    _ok = (_lam > 0.78) & (_lam < 1.80)
    _flam = np.full_like(_counts, np.nan)
    _flam[_ok] = _counts[_ok] / np.interp(_lam[_ok], sens_wl, sens) / np.abs(np.gradient(_lam))[_ok]
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    _a1.plot(_lam, _counts, color=INK, lw=1)
    _a1.set_xlabel("λ [µm]")
    _a1.set_ylabel("DN/s per row")
    _a1.set_title(f"star F146 = {_r['m146']:.1f} at ({_r['x']:.0f}, {_r['y']:.0f})", loc="left", fontsize=10)
    _a2.plot(_lam[_ok], _flam[_ok] / np.nanmedian(_flam[_ok]), color=BLUE, lw=1)
    _a2.set_xlabel("λ [µm]")
    _a2.set_ylabel("relative F_λ")
    _a2.set_title("divided by sensitivity × dλ/row", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig


@app.cell(hide_code=True)
def _(cite, mo, reference_list):
    _refs = reference_list(
        [
            "stsci2026a",
            "stsci2026b",
            "stsci_elp",
            "kummel2009",
            "cenarro2001",
            "anderson2011",
            "bray2024",
            "rdox_wfi_elements",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    ## Caveats and next steps

    - The trace model is the **ground** prism model; GDPS (the Grism/Prism Data Processing System,
      [optical model repository](https://github.com/RomanSpaceTelescope/GDPS_optical_model/tree/main)) has an
      in-flight model for the grism only (December 2026). The corrections here are empirical, for this
      exposure and detector.
    - Only the red end anchors the wavelength scale. The trace length (dispersion scale) is the
      model's; one star's blue cut-off agrees, but testing it across the detector needs a systematic
      blue-edge measurement, stellar absorption features or an emission-line source.
    - Contamination: we chose isolated stars from the catalogue, but we do not model faint neighbours or
      the spectra of sources outside the detector. Slitless pipelines model the
      spectra of all catalogue sources and estimate the contaminating flux in each pixel of a spectrum
      ({cite("kummel2009")}).
    - We mask only `DO_NOT_USE` and `GW_AFFECTED_DATA` pixels
      ([romancal data quality flags](https://roman-pipeline.readthedocs.io/en/latest/roman/references_general/references_general.html)).
      `JUMP_DET` marks a pixel whose ramp failed the jump test, i.e. showed an apparent step between
      resultants; the ramp fit splits the ramp there and fits the segments, so the pixel keeps a count rate
      ({cite("anderson2011")};
      [romancal ramp fitting](https://roman-pipeline.readthedocs.io/en/latest/roman/ramp_fitting/ols-description.html)).
      On this exposure the flags follow the bright trace cores, so the signal itself triggers them
      (for example residual non-linearity, or a noise model that trips the jump test at high count rates),
      not cosmic rays, which hit random pixels; we have not established the cause. Masking every `dq != 0`
      pixel removed the core of
      the spectra, left a gappy, biased extraction and nearly doubled the Δy scatter (4.5 instead of 2.6 px in a
      single-pass registration).
    - Next: script the MAST download, apply the same registration to the other 1042 prism exposures
      (Tom Harvey's [`roman-wfi-grizli`](https://github.com/tHarvey303/roman-wfi-grizli) quasar example
      lists some), and compare with its `ctx0001` model and Gaia-based registration.

    ## References

    {_refs}
    - STScI, Roman documentation (RDox), [prism](https://roman-docs.ipac.caltech.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/prism).
    - STScI, romancal documentation:
      [ramp fitting](https://roman-pipeline.readthedocs.io/en/latest/roman/ramp_fitting/ols-description.html),
      [data quality flags](https://roman-pipeline.readthedocs.io/en/latest/roman/references_general/references_general.html).
    """)


if __name__ == "__main__":
    app.run()
