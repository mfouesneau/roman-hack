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
        cite,
        citet,
        reference_list,
    )


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    # How clean is `is_star` in COSMOS?

    /// admonition | BLUF / TL;DR
        type: abstract

    The release's `is_star` flag is clean down to F158 ≈ 23 in COSMOS. Stars and galaxies separate in the
    g − z against z − Ks diagram whatever their size. In that diagram only 4–7 % of `is_star` sources at
    F158 = 19–23 lie off the stellar locus, rising to ~15 % at F158 = 23–24. Fewer than 1 % of galaxies at
    F158 = 20–23 sit on the locus.

    The red clump of faint `is_star` sources at F062 − F158 ≈ 1 noted in the
    [COSMOS first look](../datasets/roman_comm_cat_cosmos.md) is made of real stars (96 % on the locus),
    not compact galaxies.

    Below F158 ≈ 22 the flag rests on the size locus alone: the PSF-star bit disappears and few faint
    stars have a Gaia match. It still works there, because galaxies at that brightness are resolved.

    Consequence for [F158 against UltraVISTA H](cosmos_f158_vs_h.md): the faint stars' higher F158 − H is
    **not** contamination. Colour-confirmed stars show two real effects. M dwarfs sit 0.02–0.03 mag above the
    stellar colour term. All star types step up by ~0.02 mag between F158 ≈ 18.5 and 20.5, which the
    release does not explain. With F–K stars at the galaxies' core brightness, the F158 − H zero point is
    ≈ +0.015 and the galaxy-only residual ≈ +0.035 mag.
    ///

    **Inputs.** COSMOS catalogue of [roman-comm-cat v0.1](../datasets/roman_comm_cat.md) (`cosmos_1049`): `is_star`,
    `star_bits` (1 on the stellar size locus, 2 matched to Gaia DR3 ({cite("gaia2023")}), 4 PSF fit acceptable, 8 PSF
    star; `is_star` needs bit 1, 2 or 8 and an acceptable PSF fit, unless the fit was not measured or the source is
    Gaia-matched), `conc_ref` (concentration F(0.8″)/F(0.3″) in the native reference band), `flux_radius_50_K`, and
    the total fluxes in HSC g and z ({cite("aihara2018")}) and UltraVISTA Ks ({cite("mccracken2012")}).

    **Why size separates stars from galaxies.** A star is a point source, so its image is the PSF: every star
    has the same half-light radius and concentration whatever its brightness, and stars form a narrow "size locus".
    Galaxies are extended and sit above it. Faint galaxies are smaller and noisier, so the two populations merge
    at faint magnitudes ({cite("bertin1996")}). A colour test does not depend on size and so checks the flag
    independently.

    **Notation.** AB magnitudes. $m$ is the F158 point-source total `flux_nat_tot_0p5_F158`, used as the
    magnitude of every source on this page. For galaxies it measures the central brightness, not the total.
    $\delta$ is the distance in z − Ks from the stellar locus at the source's g − z. We do not correct for
    Galactic extinction ($E(B-V) \approx 0.016$).
    """)
    return


@app.cell
def _(flux_to_abmag, load_catalogue, pl):
    _cols = [
        "is_star",
        "star_bits",
        "conc_ref",
        "flux_radius_50_K",
        "flux_nat_tot_0p5_F158",
        "flux_tot_F062",
        "flux_tot_F158",
        "use_F158",
        "flag_saturated",
        "flux_pstot_vista_h",
        "flux_pstot_vista_j",
        "covfrac_vista_h",
        "blend_ext_vista_h",
    ]
    for _b in ("hsc_g", "hsc_z", "vista_ks"):
        _cols += [f"flux_tot_{_b}", f"err_tot_{_b}", f"covfrac_{_b}", f"blend_ext_{_b}"]
    cat = load_catalogue("cosmos_1049", columns=_cols).filter(pl.col("use_F158"))

    def _ab(c):
        return flux_to_abmag(pl.col(c))

    cat = cat.with_columns(
        m=_ab("flux_nat_tot_0p5_F158"),
        gz=_ab("flux_tot_hsc_g") - _ab("flux_tot_hsc_z"),
        zk=_ab("flux_tot_hsc_z") - _ab("flux_tot_vista_ks"),
        c62=_ab("flux_tot_F062") - _ab("flux_tot_F158"),
        d_h=_ab("flux_nat_tot_0p5_F158") - _ab("flux_pstot_vista_h"),
        jh=_ab("flux_pstot_vista_j") - _ab("flux_pstot_vista_h"),
    )
    return (cat,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What `is_star` rests on

    Fraction of `is_star` sources with each evidence bit, and the number of `is_star` sources, per magnitude.
    """)
    return


@app.cell
def _(AQUA, BLUE, INK, ORANGE, cat, np, pl, plt):
    _s = cat.filter(pl.col("is_star") & pl.col("m").is_between(16, 25)).with_columns(
        pl.col("m").floor().alias("b")
    )
    _t = (
        _s.group_by("b")
        .agg(
            pl.len(),
            *[((pl.col("star_bits") & _bit) > 0).mean().alias(f"bit{_bit}") for _bit in (1, 2, 4, 8)],
        )
        .filter(pl.col("len") >= 20)
        .sort("b")
    )
    bits_table = _t
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    _x = _t["b"].to_numpy() + 0.5
    for _bit, _lab, _c in (
        (1, "1 size locus", BLUE),
        (2, "2 Gaia DR3", ORANGE),
        (4, "4 PSF fit acceptable", AQUA),
        (8, "8 PSF star", INK),
    ):
        _a1.plot(_x, _t[f"bit{_bit}"], "o-", color=_c, ms=4, label=_lab)
    _a1.set_xlabel("F158 point-source total $m$ [AB]")
    _a1.set_ylabel("fraction of is_star")
    _a1.set_ylim(-0.03, 1.05)
    _a1.legend(loc="lower left", fontsize=8)
    _a2.bar(_x, _t["len"], width=0.8, color=BLUE)
    _a2.set_xlabel("F158 point-source total $m$ [AB]")
    _a2.set_ylabel("is_star sources per mag")
    _fig.tight_layout()
    _fig
    return (bits_table,)


@app.cell(hide_code=True)
def _(bits_table, mo, pl):
    _r = {int(b): (n, b2, b8) for b, n, b2, b8 in bits_table.select("b", "len", "bit2", "bit8").iter_rows()}
    mo.md(rf"""
    Gaia matches thin out quickly: {_r[19][1]:.0%} of `is_star` sources at F158 = 19–20 have one, {_r[21][1]:.0%} at
    21–22. The PSF-star bit drops from {_r[21][2]:.0%} at 21–22 to {_r[22][2]:.0%} at 22–23 and to zero beyond.
    Fainter than F158 ≈ 22 the flag therefore rests on the size locus (bit 1) and an acceptable PSF fit, and it
    stops at F158 ≈ 24, where stars and galaxies no longer separate in size.
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 2. An independent test: the gzK diagram

    Stars and galaxies separate in g − z against z − Ks ({cite("daddi2004")} used B − z): at a given g − z,
    stars are 0.5–1 mag bluer in z − Ks than galaxies, because their spectra turn over in the near infrared.
    The stellar locus is the running median of bright Gaia-matched `is_star` sources (F158 = 17–20). Every
    source needs S/N > 5 in g, z and Ks, coverage above 95 % and no brighter neighbour in those bands, so the
    test runs out at F158 ≈ 24.
    """)
    return


@app.cell
def _(cat, np, pl):
    _ok = pl.lit(True)
    for _b in ("hsc_g", "hsc_z", "vista_ks"):
        _ok = (
            _ok
            & (pl.col(f"covfrac_{_b}") > 0.95)
            & ~pl.col(f"blend_ext_{_b}")
            & (pl.col(f"flux_tot_{_b}") > 5 * pl.col(f"err_tot_{_b}"))
        )
    gzk = cat.filter(_ok).drop_nulls(["gz", "zk", "m"])
    _ref = gzk.filter(pl.col("is_star") & ((pl.col("star_bits") & 2) > 0) & pl.col("m").is_between(17, 20))
    _loc = (
        _ref.with_columns(((pl.col("gz") + 0.5) / 0.25).floor().alias("b"))
        .group_by("b")
        .agg(pl.col("gz").median(), pl.col("zk").median(), pl.len())
        .filter(pl.col("len") > 20)
        .sort("gz")
    )
    locus = (_loc["gz"].to_numpy(), _loc["zk"].to_numpy())
    gzk = gzk.filter(pl.col("gz").is_between(locus[0][0], locus[0][-1]))
    gzk = gzk.with_columns(delta=pl.Series(gzk["zk"].to_numpy() - np.interp(gzk["gz"].to_numpy(), *locus)))
    DELTA_OFF = 0.3
    return DELTA_OFF, gzk, locus


@app.cell
def _(BLUE, INK, ORANGE, gzk, locus, np, pl, plt):
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    for _ax, (_lo, _hi) in zip(_axs, ((17, 20), (21.5, 23.5)), strict=True):
        _g = gzk.filter(~pl.col("is_star") & pl.col("m").is_between(_lo, _hi))
        _s = gzk.filter(pl.col("is_star") & pl.col("m").is_between(_lo, _hi))
        _ax.hexbin(
            _g["gz"],
            _g["zk"],
            gridsize=50,
            extent=(-0.5, 4.5, -1.2, 2.8),
            bins="log",
            cmap="Blues",
            mincnt=1,
            linewidths=0,
        )
        _ax.scatter(_s["gz"], _s["zk"], s=3, color=ORANGE, alpha=0.6, lw=0, label=f"is_star ({_s.height:,})")
        _x = np.linspace(locus[0][0], locus[0][-1], 50)
        _ax.plot(_x, np.interp(_x, *locus), color=INK, lw=1.3, label="stellar locus (Gaia stars)")
        _ax.plot(_x, np.interp(_x, *locus) + 0.3, color=INK, lw=1, ls="--", label="locus + 0.3")
        _ax.set_title(f"F158 = {_lo}–{_hi}; blue: other sources ({_g.height:,})", loc="left", fontsize=10)
        _ax.set_xlabel("g − z (AB)")
        _ax.legend(loc="upper left", fontsize=8, markerscale=4)
    _axs[0].set_ylabel("z − Ks (AB)")
    _axs[0].set_xlim(-0.5, 4.5)
    _axs[0].set_ylim(-1.2, 2.8)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(BLUE, DELTA_OFF, MUTED, ORANGE, gzk, np, pl, plt):
    _rows = []
    for _lo in range(17, 24):
        _b = gzk.filter(pl.col("m").is_between(_lo, _lo + 1, closed="left"))
        _s = _b.filter(pl.col("is_star"))["delta"].to_numpy()
        _g = _b.filter(~pl.col("is_star"))["delta"].to_numpy()
        _rows.append((_lo + 0.5, _s.size, np.mean(_s > DELTA_OFF), _g.size, np.mean(np.abs(_g) < 0.15)))
    contamination = np.array(_rows)
    _c = contamination
    _err = np.sqrt(_c[:, 2] * (1 - _c[:, 2]) / _c[:, 1])
    _fig, _ax = plt.subplots(figsize=(7.5, 3.4))
    _ax.errorbar(
        _c[:, 0], _c[:, 2], _err, fmt="o-", color=ORANGE, ms=4, label="is_star off the locus (δ > 0.3)"
    )
    _ax.plot(_c[:, 0], _c[:, 4], "s--", color=BLUE, ms=4, label="other sources on the locus (|δ| < 0.15)")
    _ax.axhline(0, color=MUTED, lw=1)
    _ax.set_xlabel("F158 point-source total $m$ [AB]")
    _ax.set_ylabel("fraction")
    _ax.set_ylim(-0.01, 0.3)
    _ax.legend(loc="upper left", fontsize=8)
    _fig.tight_layout()
    _fig
    return (contamination,)


@app.cell(hide_code=True)
def _(DELTA_OFF, cite, contamination, gzk, mo, pl):
    _c = {int(r[0]): r for r in contamination}
    _fs = gzk.filter(
        pl.col("is_star") & pl.col("m").is_between(21.5, 23) & pl.col("c62").is_between(0.8, 1.3)
    )
    _on = float((_fs["delta"].abs() < DELTA_OFF).mean())
    _gaia = gzk.filter(pl.col("is_star") & ((pl.col("star_bits") & 2) > 0) & pl.col("m").is_between(17, 20))
    _hi = float((_gaia["delta"] > DELTA_OFF).mean())
    mo.md(rf"""
    - Off-locus fraction of `is_star`: {_c[18][2]:.0%} at F158 = 18–19, where a group of point sources sits in the
      galaxy region of the diagram (z − Ks ≈ 1, left panel; probably quasars and compact bright galaxies), then
      {_c[19][2]:.0%} (F158 = 19–20), {_c[20][2]:.0%}, {_c[21][2]:.0%}, {_c[22][2]:.0%},
      and {_c[23][2]:.0%} at 23–24. Some of these are real stars: {_hi:.0%} of the bright Gaia-matched stars that
      define the locus also lie beyond δ = 0.3 (blends, variables, saturated Ks). The galaxy share of `is_star` is
      therefore at most a few per cent to F158 = 23.
    - The other way round: {_c[20][4]:.1%} to {_c[22][4]:.1%} of non-`is_star` sources at F158 = 20–23 sit on the
      locus, rising to {_c[23][4]:.1%} at 23–24. The flag misses few stars.
    - The faint red clump of the COSMOS first look: of the {_fs.height} `is_star` sources at F158 = 21.5–23 with
      F062 − F158 = 0.8–1.3, **{_on:.0%} lie on the stellar locus**. They are K and M dwarfs of the thick disc and
      halo, not compact galaxies: at this faintness and high Galactic latitude, stars kiloparsecs above the
      plane, in the thick disc and halo, dominate star counts ({cite("juric2008")}). Their F062 − F158
      overlaps the galaxies', which is why the earlier test failed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Consequence for F158 − H of stars

    Residual F158 − H of gzK-confirmed stars (|δ| < 0.15, unsaturated, clean H photometry, −0.3 < J − H < 0.2),
    after the Pickles colour term of [F158 against UltraVISTA H](cosmos_f158_vs_h.md),
    0.135 (J − H) + 0.009. We split stars by g − z, which tracks temperature: g − z < 1.4 covers F to early K stars,
    and g − z > 2.6 covers M dwarfs. The band marks the galaxies' residual on that page, +0.045 to +0.05 at every
    central brightness.
    """)
    return


@app.cell
def _(AQUA, BLUE, INK, ORANGE, gzk, np, pl, plt):
    star_h = gzk.filter(
        pl.col("is_star")
        & (pl.col("delta").abs() < 0.15)
        & ~pl.col("flag_saturated")
        & (pl.col("covfrac_vista_h") > 0.95)
        & ~pl.col("blend_ext_vista_h")
        & pl.col("jh").is_between(-0.3, 0.2)
    ).with_columns(res=pl.col("d_h") - (0.135 * pl.col("jh") + 0.009))
    TYPES = (
        ("g − z < 1.4 (F–K)", -9.0, 1.4, AQUA),
        ("1.4–2.6 (K–early M)", 1.4, 2.6, ORANGE),
        ("> 2.6 (M)", 2.6, 9.0, INK),
    )

    def binned_residual(df, lo=17.0, hi=23.0, step=0.5, nmin=40):
        """Median residual per magnitude bin with bootstrap errors."""
        rng = np.random.default_rng(20261215)
        out = []
        for a in np.arange(lo, hi, step):
            r = df.filter(pl.col("m").is_between(a, a + step, closed="left"))["res"].drop_nulls().to_numpy()
            if r.size >= nmin:
                boot = [np.median(rng.choice(r, r.size)) for _ in range(200)]
                out.append((a + step / 2, np.median(r), np.std(boot)))
        return np.array(out)

    _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
    _ax.axhspan(0.045, 0.05, color=BLUE, alpha=0.25, lw=0, label="galaxies (any central F158)")
    for _k, (_lab, _lo, _hi, _c) in enumerate(TYPES):
        _b = binned_residual(star_h.filter(pl.col("gz").is_between(_lo, _hi, closed="left")))
        _ax.errorbar(_b[:, 0] + 0.04 * (_k - 1), _b[:, 1], _b[:, 2], fmt="o-", color=_c, ms=4, label=_lab)
    _ax.axhline(0, color=INK, lw=0.8)
    _ax.set_xlabel("F158 point-source total $m$ [AB]")
    _ax.set_ylabel("residual F158 − H [mag]")
    _ax.set_ylim(-0.025, 0.07)
    _ax.legend(loc="upper left", fontsize=8, ncol=2)
    _fig.tight_layout()
    _fig
    return TYPES, binned_residual, star_h


@app.cell(hide_code=True)
def _(cite, mo, np, pl, reference_list, star_h):
    _refs = reference_list(
        [
            "aihara2018",
            "bertin1996",
            "cushing2005",
            "daddi2004",
            "gaia2023",
            "juric2008",
            "mccracken2012",
            "rayner2009",
        ]
    ).replace("\n", "\n    ")

    def _med(gz_lo, gz_hi, m_lo, m_hi):
        r = star_h.filter(pl.col("gz").is_between(gz_lo, gz_hi) & pl.col("m").is_between(m_lo, m_hi))["res"]
        return float(np.median(r.to_numpy())), r.len()

    _bb, _nbb = _med(-9, 1.4, 17, 19)
    _bf, _nbf = _med(-9, 1.4, 20, 23)
    _mb, _ = _med(2.6, 9, 17, 19)
    _mf, _ = _med(2.6, 9, 20, 23)
    _x = star_h.drop_nulls(["res", "gz", "m"])
    _A = np.c_[np.ones(_x.height), _x["gz"].to_numpy(), np.clip(_x["m"].to_numpy(), 18.5, 20.5) - 18.5]
    _coef = np.linalg.lstsq(_A, _x["res"].to_numpy(), rcond=None)[0]
    zp_faint = _bf
    mo.md(rf"""
    Two separate effects, both present in colour-confirmed stars, so neither comes from contamination:

    - **Star type.** At fixed brightness, the residual rises with g − z, by {_coef[1]:.3f} mag per mag of g − z.
      F to K stars match the Pickles colour term; M dwarfs sit 0.02–0.03 mag above it. M dwarfs have deep water
      absorption at 1.35–1.45 µm ({cite("cushing2005")}; {cite("rayner2009")}), in the blue part of F158 but
      outside H, and a single line in J − H does not follow it.
    - **Brightness.** At fixed g − z, the residual steps up by {_coef[2] * 2:.3f} mag between F158 ≈ 18.5 and 20.5
      and is flat on either side: F–K stars go from {_bb:+.3f} (F158 = 17–19, {_nbb} stars) to {_bf:+.3f} (F158 = 20–23,
      {_nbf} stars); M dwarfs from {_mb:+.3f} to {_mf:+.3f}. A step with plateaus does not look like count-rate
      non-linearity, which follows a power law in flux: on HST WFC3/IR, a HgCdTe detector, it is a fixed
      0.0075 mag per factor of 10 in count rate
      ([WFC3 Data Handbook, section 7.7](https://hst-docs.stsci.edu/wfc3dhb/chapter-7-wfc3-ir-sources-of-error/7-7-count-rate-non-linearity)).
      For the Roman WFI, a preliminary RDox estimate (characterization ongoing) is ≲ 0.5 % over four decades
      of flux ([RDox](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors/non-ideal-detector-effects)).
      If the WFC3/IR rate applied, F158 = 18.5 to 20.5 (0.8 dex in count rate) would give about
      0.8 × 0.0075 ≈ 0.006 mag, a smooth trend rather than a step, against the measured
      {_coef[2] * 2:.3f} mag. More likely a recipe changes with brightness, for example
      a correction applied to bright stars only in the Roman point-source total or in the H point-source total.
      The release does not say.

    The previous "faint stars drift toward galaxies" is therefore two things: M dwarfs (unmatched by Gaia)
    dominate faint `is_star` samples, and all stars step by ~0.02 mag at F158 ≈ 19.5.

    **For the [F158 − H decomposition](cosmos_f158_vs_h.md):** the best-modelled stars (F–K) at the
    brightness of galaxy cores (F158 = 20–23) give a zero point of {zp_faint:+.3f}. The bright-star value is
    {_bb:+.3f}. Galaxy cores sit at the faint plateau, so {zp_faint:+.3f} is the zero point that applies to
    galaxies. That leaves a galaxy-only residual of about +0.035 mag, with a ±0.01 mag systematic from the
    brightness step and the choice of reference stars.

    ## References

    {_refs}
    - STScI, Roman documentation (RDox),
      [non-ideal detector effects](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors/non-ideal-detector-effects).
    - STScI, [WFC3 Data Handbook, section 7.7, count rate non-linearity](https://hst-docs.stsci.edu/wfc3dhb/chapter-7-wfc3-ir-sources-of-error/7-7-count-rate-non-linearity).
    """)
    return (zp_faint,)


if __name__ == "__main__":
    app.run()
