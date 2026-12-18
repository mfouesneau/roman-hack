import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from roman_hack import flux_to_abmag, load_catalogue
    from roman_hack import synphot as sp
    from roman_hack.references import cite, citet, reference_list

    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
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
        AQUA,
        BLUE,
        INK,
        MUTED,
        ORANGE,
        flux_to_abmag,
        load_catalogue,
        mo,
        np,
        pl,
        plt,
        sp,
        cite,
        citet,
        reference_list,
    )


@app.cell(hide_code=True)
def _(cite, citet, mo):
    mo.md(rf"""
    # Roman F158 against UltraVISTA H in COSMOS: what the +0.09 mag is made of

    /// admonition | BLUF / TL;DR
        type: abstract

    Bright COSMOS galaxies are fainter in Roman F158 than in UltraVISTA H by +0.087 mag (median, F158 < 22;
    [COSMOS first look](../datasets/roman_comm_cat_cosmos.md), section 5). That offset has three parts:

    1. **A real colour term, about +0.04 mag.** F158 reaches 0.12 µm bluer than H, so its colour against H
       depends on the spectrum. Galaxy templates predict F158 − H ≈ 0.11 (J − H) in AB, and the data follow a
       slope of 0.095. At the median J − H = 0.32 this is +0.04 mag. Single continuum
       templates give +0.03 to +0.09 at that colour, so the colour term is uncertain at the few-0.01 mag level.
    2. **A small zero-point difference, ≈ +0.015 mag.** F to K stars at the brightness of galaxy cores
       (F158 = 20–23) sit +0.015 mag above the stellar-template prediction; brighter stars sit lower (≈ −0.006),
       because all stars step by ~0.02 mag around F158 ≈ 19.5 ([`is_star` page](cosmos_is_star.md)). M dwarfs
       sit higher, because the template colour term does not follow them. A calibration error would shift stars
       and galaxies alike, so the zero points of the two catalogues agree to 1–2 %.
    3. **A galaxy-only residual, ≈ +0.035 mag, not explained.** After removing the colour term, galaxies
       sit +0.045 to +0.05 mag high whatever their magnitude, colour, size, central brightness or photometric
       redshift. Stars at the same central brightness sit at +0.015, so count-rate effects do not explain the
       difference. What is left is either a template shortfall for real galaxies near
       1.5 µm, or a difference in how the release builds the external totals for resolved and unresolved sources.

    For galaxy colours, apply about −0.05 mag to F158 − H (or +0.05 to H) on top of the template colour
    term. For stars, the two systems agree to 0.01–0.02 mag.
    ///

    **Inputs.** COSMOS catalogue of [roman-comm-cat v0.1](../datasets/roman_comm_cat.md) (`cosmos_1049`). Roman WFI
    effective areas v8 (2024-03-01, pre-flight, [roman-technical-information](https://github.com/RomanSpaceTelescope/roman-technical-information)
    at commit `14a9b0c`), averaged over the 18 detectors as in a co-add. VISTA/VIRCAM J, H, Ks transmissions
    ({cite("sutherland2015")}) from the [SVO filter service](https://svo2.cab.inta-csic.es/theory/fps/);
    {citet("mccracken2012")} describe the UltraVISTA survey. {citet("pickles1998")} stellar library (131 spectra,
    0.115–2.5 µm). eazy ({cite("brammer2008")}) `fsps_QSF_12_v3` galaxy templates, built with FSPS
    ({cite("conroy2009")}) (12, at redshift 0 to 3; eazy-photoz commit `f651e94`).
    We cache all of them under `data/`, with checksums listed in `src/roman_hack/refdata.tsv` (`roman_hack.synphot`).

    **Notation.** AB magnitudes ({cite("okegunn1983")}); colours such as $\mathrm{{F158}} - H$ are differences of AB
    magnitudes. $d$ is the observed F158 − H. The *colour term* is the part of $d$ that comes from the source
    spectrum: two bands with different transmission curves weight the spectrum differently, so their AB
    magnitudes differ unless $f_\nu$ is flat across both. The *zero point* here is the offset between the Roman and
    UltraVISTA calibrations, measured on stars; an error in a band's calibration shifts every source in that
    band by the same amount, whatever its spectrum or size. The *residual* is $d$ minus the template colour term at the object's J − H.
    Magnitudes are not corrected for Galactic extinction: $E(B-V) \approx 0.016$ in COSMOS, so
    $A_{{158}} - A_H < 0.003$ mag.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. How the catalogue builds F158 − H

    For a source bright in F158 (S/N > 5, `tot_method_vista_h` = 0), the release builds the UltraVISTA total as
    $f_{\mathrm{tot},H} = f_{\mathrm{tot},158} \times (f_{H} / f_{158}^\ast)_{2\,\mathrm{FWHM}}$. The second factor is the
    ratio of the H flux to the flux of the F158 image *convolved to the H PSF*, both in a circular aperture of twice the
    H FWHM. The ground-based H image is blurrier than the Roman one; convolving the sharper image to the broader PSF
    makes the aperture collect the same fraction of each source's light in both bands, so the ratio measures the
    colour and not the difference in resolution. Therefore

    $$d = \mathrm{F158}_\mathrm{tot} - H_\mathrm{tot} = -2.5\log_{10}\left(f_{158}^\ast / f_H\right)_{2\,\mathrm{FWHM}}:$$

    the Roman total-flux recipe cancels exactly. Only three things can make $d$ differ from zero: the spectrum of the
    source (colour term), the zero points of the two images, and the PSF matching of the aperture colour. The
    release builds J − H the same way, from the UltraVISTA images only. It is an independent measure of the spectral
    slope.

    For stars we use an independent route: the native-resolution Roman point-source total
    (`flux_nat_tot_0p5_F158`) against the point-source total measured on the H image alone (`flux_pstot_vista_h`).
    For bright stars both routes agree to 0.001 mag (section 4).
    """)
    return


@app.cell
def _(sp):
    f158 = sp.roman_bandpass("F158")
    f158_scas = [sp.roman_bandpass("F158", sca=s) for s in range(1, 19)]
    vJ, vH, vK = (sp.vista_bandpass(b) for b in ("J", "H", "Ks"))
    return f158, f158_scas, vH, vJ, vK


@app.cell
def _(BLUE, INK, MUTED, ORANGE, f158, f158_scas, np, plt, vH, vJ, vK):
    _fig, _ax = plt.subplots(figsize=(9, 3.8))
    _lo = np.min([np.interp(f158.wave, b.wave, b.normalised()) for b in f158_scas], axis=0)
    _hi = np.max([np.interp(f158.wave, b.wave, b.normalised()) for b in f158_scas], axis=0)
    _ax.fill_between(f158.wave, _lo, _hi, color=BLUE, alpha=0.25, lw=0, label="F158, range over 18 SCAs")
    _ax.plot(f158.wave, f158.normalised(), color=BLUE, label=f"F158 (mean), pivot {f158.pivot:.3f} µm")
    for _b, _c in ((vJ, MUTED), (vH, ORANGE), (vK, INK)):
        _ax.plot(_b.wave, _b.normalised(), color=_c, lw=1.5, label=f"{_b.name}, pivot {_b.pivot:.3f} µm")
    _ax.set_xlim(1.05, 2.45)
    _ax.set_xlabel("λ [µm]")
    _ax.set_ylabel("response / max")
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(f158, f158_scas, mo, vH):
    _p = [b.pivot for b in f158_scas]
    mo.md(rf"""
    F158 is wider than H and starts {vH.wave[vH.normalised() > 0.5][0] - f158.wave[f158.normalised() > 0.5][0]:.2f} µm
    bluer (half-maximum points), while the red edges nearly coincide. The pivot wavelength of F158 also
    changes from detector to detector ({min(_p):.4f} to {max(_p):.4f} µm). Section 2 estimates its effect
    on colours.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The expected colour term

    Synthetic photometry of the stellar library and of the galaxy templates redshifted from 0 to 3 in steps of
    0.05: we integrate each spectrum through each band's response, weighted by photon counts, and convert the
    result to an AB magnitude. Because J − H measures the slope of the spectrum between 1.25 and 1.65 µm, which brackets the blue part
    of F158 that H misses, F158 − H should follow it
    closely. Lines: least-squares fits of F158 − H against J − H, separately for stars and galaxies.
    """)
    return


@app.cell
def _(f158, f158_scas, np, sp, vH, vJ):
    def _mag(t, b):
        return sp.ab_mag(t.wave, t.flam, b)

    stars_syn = np.array(
        [(_mag(t, vJ) - _mag(t, vH), _mag(t, f158) - _mag(t, vH)) for t in sp.pickles_library()]
    )
    _zgrid = np.arange(0.0, 3.001, 0.05)
    _gal = []
    for _k, _t in enumerate(sp.eazy_templates()):
        for _z in _zgrid:
            _tz = _t.redshifted(_z)
            _gal.append((_k + 1, _z, _mag(_tz, vJ) - _mag(_tz, vH), _mag(_tz, f158) - _mag(_tz, vH)))
    gal_syn = np.array(_gal)
    star_fit = np.polyfit(stars_syn[:, 0], stars_syn[:, 1], 1)
    gal_fit = np.polyfit(gal_syn[:, 2], gal_syn[:, 3], 1)
    gal_fit_rms = float(np.std(gal_syn[:, 3] - np.polyval(gal_fit, gal_syn[:, 2])))
    # detector-to-detector spread of the colour term for a red galaxy template
    _red = sp.eazy_templates()[5].redshifted(1.0)
    sca_spread = np.ptp([_mag(_red, b) - _mag(_red, vH) for b in f158_scas])
    return gal_fit, gal_fit_rms, gal_syn, sca_spread, star_fit, stars_syn


@app.cell
def _(INK, MUTED, gal_fit, gal_syn, np, plt, star_fit, stars_syn):
    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    _sc = _ax.scatter(
        gal_syn[:, 2],
        gal_syn[:, 3],
        c=gal_syn[:, 1],
        cmap="Blues",
        s=10,
        vmin=-0.5,
        vmax=3,
        label="galaxy templates (colour: z)",
    )
    _ax.scatter(stars_syn[:, 0], stars_syn[:, 1], color=INK, marker="*", s=24, label="Pickles stars")
    _x = np.linspace(-0.7, 2.0, 2)
    _ax.plot(
        _x,
        np.polyval(gal_fit, _x),
        color=MUTED,
        lw=1.5,
        label=f"galaxies: {gal_fit[0]:.3f} (J−H) {gal_fit[1]:+.3f}",
    )
    _ax.plot(
        _x,
        np.polyval(star_fit, _x),
        color=INK,
        lw=1.2,
        ls="--",
        label=f"stars: {star_fit[0]:.3f} (J−H) {star_fit[1]:+.3f}",
    )
    _ax.set_xlim(-0.7, 2.0)
    _ax.set_ylim(-0.3, 0.4)
    _ax.set_xlabel("J − H (AB)")
    _ax.set_ylabel("F158 − H (AB)")
    _ax.legend(loc="upper left", fontsize=8)
    _fig.colorbar(_sc, ax=_ax, label="redshift")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(gal_fit, gal_fit_rms, gal_syn, mo, np, sca_spread, star_fit):
    _near = gal_syn[np.abs(gal_syn[:, 2] - 0.32) < 0.03]
    _cont = _near[~np.isin(_near[:, 0], (9, 10))]
    mo.md(rf"""
    Galaxies: F158 − H = {gal_fit[0]:.3f} (J − H) {gal_fit[1]:+.3f}, scatter {gal_fit_rms:.3f} mag about the fit;
    stars: {star_fit[0]:.3f} (J − H) {star_fit[1]:+.3f}. At J − H = 0.32 the continuum-dominated templates give
    {np.min(_cont[:, 3]):+.3f} to {np.max(_cont[:, 3]):+.3f}. The two emission-line templates (9 and 10) swing from
    {np.min(_near[:, 3]):+.2f} to {np.max(_near[:, 3]):+.2f} at the redshifts where Hα or [O III] falls in F158 but
    not in H. For a red galaxy, the detector-to-detector change of F158 moves F158 − H by up to {sca_spread:.3f} mag.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Galaxies: observed against expected

    Clean galaxies (`use_phot`, `use_F158`, not `is_star`) with colour-based J and H totals
    (`tot_method` = 0, S/N > 5, `covfrac` > 0.95, no brighter neighbour), F158 < 22.
    """)
    return


@app.cell
def _(flux_to_abmag, load_catalogue, pl):
    _cols = [
        "use_phot",
        "use_F158",
        "is_star",
        "flag_saturated",
        "flux_tot_F158",
        "flux_nat_tot_0p5_F158",
        "flux_radius_50_K",
        "pz_z_phot",
        "pz_z_p16",
        "pz_z_p84",
        "flux_tot_hsc_g",
        "flux_tot_hsc_z",
    ]
    for _b in ("j", "h"):
        _cols += [
            f"flux_tot_vista_{_b}",
            f"err_tot_vista_{_b}",
            f"flux_pstot_vista_{_b}",
            f"tot_method_vista_{_b}",
            f"covfrac_vista_{_b}",
            f"blend_ext_vista_{_b}",
        ]
    cosmos = load_catalogue("cosmos_1049", columns=_cols)

    def _clean(b):
        return (pl.col(f"covfrac_vista_{b}") > 0.95) & ~pl.col(f"blend_ext_vista_{b}")

    def _ab(c):
        return flux_to_abmag(pl.col(c))

    galaxies = (
        cosmos.filter(
            pl.col("use_phot")
            & pl.col("use_F158")
            & ~pl.col("is_star")
            & _clean("h")
            & _clean("j")
            & (pl.col("tot_method_vista_h") == 0)
            & (pl.col("tot_method_vista_j") == 0)
            & (pl.col("flux_tot_vista_h") > 5 * pl.col("err_tot_vista_h"))
            & (pl.col("flux_tot_vista_j") > 5 * pl.col("err_tot_vista_j"))
        )
        .with_columns(
            m158=_ab("flux_tot_F158"),
            mcore=_ab("flux_nat_tot_0p5_F158"),
            d=_ab("flux_tot_F158") - _ab("flux_tot_vista_h"),
            jh=_ab("flux_tot_vista_j") - _ab("flux_tot_vista_h"),
        )
        .drop_nulls(["m158", "d", "jh"])
        .filter(pl.col("m158") < 22)
    )
    stars = (
        cosmos.filter(
            pl.col("is_star") & pl.col("use_F158") & ~pl.col("flag_saturated") & _clean("h") & _clean("j")
        )
        .with_columns(
            m158=_ab("flux_nat_tot_0p5_F158"),
            d=_ab("flux_nat_tot_0p5_F158") - _ab("flux_pstot_vista_h"),
            d_tot=_ab("flux_tot_F158") - _ab("flux_tot_vista_h"),
            jh=_ab("flux_pstot_vista_j") - _ab("flux_pstot_vista_h"),
            gz=_ab("flux_tot_hsc_g") - _ab("flux_tot_hsc_z"),
        )
        .drop_nulls(["m158", "d", "jh"])
        .filter(pl.col("m158").is_between(17, 23) & pl.col("jh").is_between(-0.3, 0.2))
    )
    return galaxies, stars


@app.cell
def _(gal_fit, galaxies, np, pl, star_fit, stars):
    gal_r = galaxies.with_columns(res=pl.col("d") - (gal_fit[0] * pl.col("jh") + gal_fit[1]))
    star_r = stars.with_columns(
        res=pl.col("d") - (star_fit[0] * pl.col("jh") + star_fit[1]),
        res_tot=pl.col("d_tot") - (star_fit[0] * pl.col("jh") + star_fit[1]),
    )
    _rng = np.random.default_rng(20261215)

    def boot_median(a, n=300):
        """Return the median of `a` and its bootstrap standard error."""
        a = np.asarray(a)
        a = a[np.isfinite(a)]
        return float(np.median(a)), float(np.std([np.median(_rng.choice(a, a.size)) for _ in range(n)]))

    obs_fit = np.polyfit(gal_r["jh"].to_numpy(), gal_r["d"].to_numpy(), 1)
    return boot_median, gal_r, obs_fit, star_r


@app.cell
def _(BLUE, INK, ORANGE, gal_fit, gal_r, np, obs_fit, pl, plt):
    _bins = (
        gal_r.with_columns(((pl.col("jh") + 0.3) / 0.1).floor().alias("b"))
        .group_by("b")
        .agg(pl.col("jh").median(), pl.col("d").median(), pl.len())
        .filter(pl.col("len") >= 50)
        .sort("jh")
    )
    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    _ax.hexbin(
        gal_r["jh"],
        gal_r["d"],
        gridsize=(60, 45),
        extent=(-0.3, 1.2, -0.2, 0.4),
        bins="log",
        cmap="Greys",
        mincnt=1,
        linewidths=0,
        alpha=0.6,
    )
    _x = np.linspace(-0.3, 1.2, 2)
    _ax.plot(_x, np.polyval(gal_fit, _x), color=INK, lw=1.2, ls="--", label="template colour term")
    _ax.plot(
        _bins["jh"], _bins["d"], "o-", color=BLUE, ms=4, label=f"observed median (fit slope {obs_fit[0]:.3f})"
    )
    _off = float(gal_r["res"].median())
    _ax.plot(_x, np.polyval(gal_fit, _x) + _off, color=ORANGE, lw=1.2, label=f"template {_off:+.3f}")
    _ax.set_xlim(-0.3, 1.2)
    _ax.set_ylim(-0.2, 0.4)
    _ax.set_xlabel("J − H (AB, UltraVISTA)")
    _ax.set_ylabel("F158 − H (AB)")
    _ax.legend(loc="upper left", fontsize=8)
    _ax.set_title(f"{gal_r.height:,} COSMOS galaxies, F158 < 22", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(boot_median, gal_fit, gal_r, mo, np, obs_fit):
    _d, _de = boot_median(gal_r["d"])
    _r, _re = boot_median(gal_r["res"])
    _jh = float(np.median(gal_r["jh"]))
    mo.md(rf"""
    Observed: median $d$ = {_d:+.3f} ± {_de:.4f} at median J − H = {_jh:.2f}; the observed slope against J − H is
    {obs_fit[0]:.3f}, against {gal_fit[0]:.3f} expected. The template colour term at the median colour is
    {np.polyval(gal_fit, _jh):+.3f}, which leaves a residual of **{_r:+.3f} ± {_re:.4f} mag** (median of the
    per-galaxy residuals).

    A single line in J − H ignores redshift. The next figure uses each galaxy's photometric redshift (`pz_z_phot`,
    68 % interval narrower than 0.2 (1 + z)): we interpolate the prediction in J − H among the templates at that
    redshift.
    """)
    return


@app.cell
def _(gal_r, gal_syn, np, pl):
    _zg = np.unique(gal_syn[:, 1])

    def _predict(z, jh, exclude=()):
        out = np.full(z.size, np.nan)
        iz = np.clip(np.round(z / 0.05).astype(int), 0, _zg.size - 1)
        for k in np.unique(iz):
            rows = gal_syn[np.isclose(gal_syn[:, 1], _zg[k]) & ~np.isin(gal_syn[:, 0], exclude)]
            o = np.argsort(rows[:, 2])
            sel = iz == k
            out[sel] = np.interp(jh[sel], rows[o, 2], rows[o, 3])
        return out

    _zcut = gal_r.filter(
        pl.col("pz_z_phot").is_finite()
        & (pl.col("pz_z_phot") < 3)
        & ((pl.col("pz_z_p84") - pl.col("pz_z_p16")) < 0.2 * (1 + pl.col("pz_z_phot")))
    )
    _z, _jh = _zcut["pz_z_phot"].to_numpy(), _zcut["jh"].to_numpy()
    gal_z = _zcut.with_columns(
        res_z=pl.Series(_zcut["d"].to_numpy() - _predict(_z, _jh)),
        res_z_cont=pl.Series(_zcut["d"].to_numpy() - _predict(_z, _jh, exclude=(9, 10))),
    )
    return (gal_z,)


@app.cell
def _(BLUE, MUTED, ORANGE, gal_z, np, pl, plt):
    _edges = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    _rows = []
    for _lo, _hi in zip(_edges[:-1], _edges[1:], strict=True):
        _s = gal_z.filter(pl.col("pz_z_phot").is_between(_lo, _hi, closed="left"))
        if _s.height >= 100:
            _rows.append(
                (_s["pz_z_phot"].median(), _s["res_z"].median(), _s["res_z_cont"].median(), _s.height)
            )
    _a = np.array(_rows)
    _fig, _ax = plt.subplots(figsize=(7.5, 3.2))
    _ax.plot(_a[:, 0], _a[:, 1], "o-", color=BLUE, ms=4, label="all 12 templates")
    _ax.plot(_a[:, 0], _a[:, 2], "s--", color=ORANGE, ms=4, label="without emission-line templates 9, 10")
    _ax.axhline(0, color=MUTED, lw=1)
    _ax.set_ylim(-0.02, 0.08)
    _ax.set_xlabel("photometric redshift")
    _ax.set_ylabel("residual F158 − H [mag]")
    _ax.legend(loc="lower right", fontsize=8)
    _ax.set_title(f"{gal_z.height:,} galaxies with a tight photo-z", loc="left", fontsize=10)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(boot_median, gal_z, mo):
    _r, _re = boot_median(gal_z["res_z"])
    _rc, _ = boot_median(gal_z["res_z_cont"])
    mo.md(rf"""
    With the redshift known, the residual is {_r:+.3f} ± {_re:.4f} mag ({_rc:+.3f} without the emission-line
    templates). It stays between +0.03 and +0.06 at every redshift, so it is not a redshift-dependent template
    feature: no single spectral feature moving through the band can cause it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What the residual does and does not depend on

    Median residual in bins of total magnitude, central brightness (the 0.5″ native-resolution F158 point-source total,
    which sets the peak count rate), half-light radius, and J − H. The figure shows stars (main stellar locus,
    −0.3 < J − H < 0.2) where the quantity applies. Error bars are bootstrap errors of the medians.

    Central brightness is the test for count-rate effects. HgCdTe detectors respond slightly non-linearly to the
    rate at which photons arrive (count-rate non-linearity; a preliminary RDox estimate for the WFI detectors, with
    characterization still ongoing, is ≲ 0.5 % over four decades of flux;
    [RDox, non-ideal detector effects](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors/non-ideal-detector-effects)),
    so a residual caused by them would change with the peak count rate and would affect stars and galaxies of the
    same central brightness alike.
    """)
    return


@app.cell
def _(BLUE, INK, MUTED, ORANGE, gal_r, np, pl, plt, star_r):
    def _binned(df, col, edges):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            r = df.filter(pl.col(col).is_between(lo, hi, closed="left"))["res"].to_numpy()
            if r.size >= 100:
                rng = np.random.default_rng(20261215)
                err = np.std([np.median(rng.choice(r, r.size)) for _ in range(200)])
                x = df.filter(pl.col(col).is_between(lo, hi, closed="left"))[col].median()
                out.append((x, np.median(r), err))
        return np.array(out)

    _fig, _axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    _panels = [
        ("m158", np.arange(16.5, 22.01, 0.5), "total F158 [AB]", True),
        ("mcore", np.arange(17.0, 24.01, 0.5), "central F158 (0.5″ point-source total) [AB]", True),
        (
            "flux_radius_50_K",
            np.quantile(gal_r["flux_radius_50_K"].to_numpy(), np.linspace(0, 1, 9)),
            "half-light radius [″]",
            False,
        ),
        ("jh", np.arange(-0.3, 1.01, 0.1), "J − H (AB)", True),
    ]
    _sr = star_r.with_columns(mcore=pl.col("m158"))
    for _ax, (_col, _edges, _lab, _with_stars) in zip(_axs, _panels, strict=True):
        _g = _binned(gal_r, _col, _edges)
        _ax.errorbar(_g[:, 0], _g[:, 1], _g[:, 2], fmt="o-", color=BLUE, ms=4, label="galaxies")
        if _with_stars:
            _s = _binned(_sr, _col, _edges if _col != "jh" else np.arange(-0.3, 0.21, 0.1))
            if _s.size:
                _ax.errorbar(_s[:, 0], _s[:, 1], _s[:, 2], fmt="*-", color=ORANGE, ms=7, label="stars")
        _ax.axhline(0, color=MUTED, lw=1)
        _ax.set_xlabel(_lab)
    _axs[0].set_ylabel("residual F158 − H [mag]")
    _axs[0].set_ylim(-0.03, 0.08)
    _axs[0].legend(loc="lower left", fontsize=8)
    _r50_star = float(np.median(star_r["flux_radius_50_K"]))
    _axs[2].axvline(_r50_star, color=INK, lw=1, ls=":")
    _axs[2].text(_r50_star * 1.05, 0.072, "stars", fontsize=8, color=INK)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(boot_median, mo, pl, star_r):
    _b = star_r.filter(pl.col("m158") < 19)
    _r, _re = boot_median(_b["res"])
    _rt, _rte = boot_median(_b["res_tot"])
    _f = star_r.filter(pl.col("m158") >= 20)
    _rf, _rfe = boot_median(_f["res"])
    mo.md(rf"""
    - **Stars, F158 = 17–19** ({_b.height} stars): residual {_r:+.3f} ± {_re:.4f} with point-source totals, and
      {_rt:+.3f} ± {_rte:.4f} with the catalogue's colour-based totals. Both routes agree, so the aperture colour
      works for point sources. The residual is the zero-point mismatch plus any stellar-template error, about +1 %.
    - **The star residual depends on colour** (right panel): it rises from about 0 at J − H = −0.15 to +0.02 to
      +0.03 at J − H ≈ 0.05–0.1. The observed stellar colour term is therefore steeper than Pickles predicts. The
      zero point is +0.01 where most stars sit (J − H ≈ 0.05) and uncertain by ±0.01–0.02 mag.
    - **Stars are redder in F158 − H at the faint end** ({_rf:+.3f} ± {_rfe:.4f} at F158 = 20–23). The
      [`is_star` page](cosmos_is_star.md) shows this is not contamination. M dwarfs dominate faint
      `is_star` samples, and they sit 0.02–0.03 mag above the Pickles colour term. All star types also step up
      by ~0.02 mag between F158 ≈ 18.5 and 20.5, for a reason the release does not give.
    - **Galaxies are flat** at +0.04 to +0.05 in total magnitude, central brightness, size and colour. F to K stars
      at the brightness of galaxy cores (F158 = 20–23) sit at +0.015, so galaxies and stars still differ by
      ~0.035 mag at the same central brightness. Count-rate effects do not explain the galaxy residual.
    - The step between stars (half-light radius ≈ 0.13″) and the most compact galaxies (≈ 0.2″) and the flat run
      beyond it look the same for any resolved source. The residual may therefore come from how the external
      aperture colour treats resolved sources. Testing this needs the images (next tests, section 5).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The decomposition
    """)
    return


@app.cell(hide_code=True)
def _(boot_median, gal_fit, gal_r, gal_syn, mo, np, pl, reference_list, star_r):
    _refs = reference_list(
        ["brammer2008", "conroy2009", "mccracken2012", "okegunn1983", "pickles1998", "sutherland2015"]
    ).replace("\n", "\n    ")
    _near = gal_syn[(np.abs(gal_syn[:, 2] - 0.32) < 0.03) & ~np.isin(gal_syn[:, 0], (9, 10))]
    _lo, _hi = float(np.min(_near[:, 3])), float(np.max(_near[:, 3]))
    _d, _de = boot_median(gal_r["d"])
    _jh = float(np.median(gal_r["jh"]))
    _ct = float(np.polyval(gal_fit, _jh))
    _zp, _zpe = boot_median(star_r.filter((pl.col("m158") >= 20) & (pl.col("gz") < 1.4))["res"])
    _zpb, _ = boot_median(star_r.filter((pl.col("m158") < 19) & (pl.col("gz") < 1.4))["res"])
    _res, _rese = boot_median(gal_r["res"])
    mo.md(rf"""
    | part | mag | how it is measured |
    |---|---|---|
    | observed F158 − H, galaxies F158 < 22 | {_d:+.3f} ± {_de:.4f} | median, colour-based totals |
    | colour term at J − H = {_jh:.2f} | {_ct:+.3f} (single templates {_lo:+.3f} to {_hi:+.3f}) | eazy templates, z = 0–3 |
    | zero points (F158 vs H) | {_zp:+.3f} ± {_zpe:.4f} (±0.01 syst.) | F–K stars (g − z < 1.4) at F158 = 20–23 against Pickles; {_zpb:+.3f} at F158 = 17–19 |
    | galaxy-only residual | {_res - _zp:+.3f} | galaxy residual {_res:+.3f} minus the star value |

    The last line is the unexplained part. It is about the same size as the template systematic of the colour term,
    so an error in the galaxy templates near 1.5 µm is still a candidate. The rest of this page argues against
    calibration, magnitude, count-rate, size and redshift effects.

    **Next tests.** (1) Galaxies with spectra, or a second template set, to check the colour term
    at J − H ≈ 0.3. (2) Re-measure F158 − H for a few hundred galaxies directly on the Roman and UltraVISTA
    images, to test the external aperture colour of resolved sources.

    **Caveats.** The Roman effective areas are pre-flight (v8). The SVO VISTA curves may not include every
    element of the system response. Either would change the colour term by ~0.01 mag. We separate stars and
    galaxies with `is_star`, which is clean to a few per cent down to F158 ≈ 23 ([`is_star` page](cosmos_is_star.md)).

    ## References

    {_refs}
    - STScI, Roman documentation (RDox),
      [non-ideal detector effects](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors/non-ideal-detector-effects).
    - Spanish Virtual Observatory, [SVO filter profile service](https://svo2.cab.inta-csic.es/theory/fps/).
    """)
    return


if __name__ == "__main__":
    app.run()
