import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from roman_hack.catalogues import FIELDS, load_catalogue
    from roman_hack.photometry import flux_to_abmag
    from roman_hack.references import cite, citet, reference_list

    # Palette: validated categorical slots 1-3 and the single-hue blue ramp (dataviz reference).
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
        FIELDS,
        INK,
        MUTED,
        ORANGE,
        cite,
        citet,
        flux_to_abmag,
        load_catalogue,
        mo,
        np,
        pl,
        plt,
        reference_list,
    )


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    # COSMOS (program 1049): first look at roman-comm-cat v0.1

    /// admonition | BLUF / TL;DR
        type: abstract

    The COSMOS catalogue has 283,635 sources over 0.79 deg² in two Roman bands
    (F062, F158) plus 11 ground-based bands; 94 % pass `use_phot`. Galaxy number counts peak at
    F062 ≈ 25.5 and F158 ≈ 24.5 (total magnitudes), close to the release's total-flux depths (25.1, 24.1)
    and brighter than its 5σ point-source depths (25.8, 25.3). The 8,722 `is_star` sources are clean: a
    colour test that does not use size finds a few per cent of galaxies among them down to F158 ≈ 23. The faint
    red group at F062 − F158 ≈ 1 that overlaps the galaxy cloud is made of real K and M dwarfs
    ([how clean is `is_star`](../analysis/cosmos_is_star.md)). For bright clean galaxies (F158 < 22) Roman F158 is **0.09 mag fainter** than
    UltraVISTA H (NMAD 0.035): a +0.04 colour term, a +0.015 zero point and an unexplained +0.035
    galaxy-only residual ([F158 against UltraVISTA H](../analysis/cosmos_f158_vs_h.md)). F158
    sources with no H counterpart are 3–5 % of the sample where at most two F158 exposures overlap,
    against < 0.2 % elsewhere, as the README warns. 2.5 % of fitted galaxies have photo-z > 6 (1.5 %
    of the well-constrained ones).
    ///

    **Inputs.** `cosmos_1049/cosmos_1049_roman_comm_cat_v0.1.parquet` from
    [roman-comm-cat v0.1](https://s3.nexus.mpcdf.mpg.de/roman-commissioning/catalogues/v0.1/index.html),
    fetched and SHA-256-checked by `roman_hack.catalogues.load_catalogue`. Dataset description, units
    and caveats: [roman-comm-cat v0.1](roman_comm_cat.md). The field is the COSMOS survey field
    ({cite("scoville2007")}); the ground-based bands come from CFHT, the Hyper Suprime-Cam Subaru Strategic
    Program ({cite("aihara2018")}) and UltraVISTA ({cite("mccracken2012")}).

    **Notation and units.** Fluxes $f$ in nJy; AB magnitudes $m = 31.4 - 2.5\log_{{10}}(f/\mathrm{{nJy}})$
    ({cite("okegunn1983")}). Magnitudes use total fluxes (`flux_tot_<b>`), colours the PSF-matched 1″ apertures
    (`flux_aper_1_<b>`): after PSF matching, a fixed aperture collects the same fraction of a source's light
    in both bands, so the aperture flux ratio is the colour. S/N is `flux / err` of the same measurement.
    NMAD is the normalised median absolute deviation ([notation](roman_comm_cat.md#notation-and-units)).

    **Galactic extinction.** The catalogue fluxes are *not* corrected for Galactic extinction; the
    release only estimates it on the side (`ebv_sf11`, `A_<b>`; see
    [Galactic extinction](roman_comm_cat.md#galactic-extinction)). On this page, only the F062 − F158
    colour of section 4 is dereddened, by $A_{{062}} - A_{{158}} \approx 0.03$ mag. Every magnitude
    (number counts, F158 − H, exposure test) is the observed, uncorrected one. In COSMOS
    $E(B-V) = 0.014$ to 0.019, so $A_{{062}} \le 0.05$ and $A_{{158}} \le 0.01$ mag.
    """)


@app.cell
def _(FIELDS, load_catalogue):
    field = FIELDS["cosmos_1049"]
    cols = [
        "id",
        "ra",
        "dec",
        "det_mode",
        "use_phot",
        "is_star",
        "flag_lowexp",
        "flag_blend",
        "flag_star_halo",
        "flag_star_spike",
        "conc_ref",
        "flux_radius_50_K",
        "ebv_sf11",
        *[
            f"{q}_{b}"
            for b in field.roman_bands
            for q in (
                "flux_tot",
                "err_tot",
                "flux_aper_1",
                "err_aper_1",
                "flux_nat_tot_0p5",
                "A",
                "nexp",
                "use",
            )
        ],
        "flux_tot_vista_h",
        "err_tot_vista_h",
        "flux_pstot_vista_h",
        "err_pstot_vista_h",
        "tot_method_vista_h",
        "covfrac_vista_h",
        "blend_ext_vista_h",
        "pz_fitted",
        "pz_z_phot",
        "pz_z_p16",
        "pz_z_p84",
        "pz_delta_chi2_lowz",
    ]
    cat = load_catalogue(field.name, columns=cols)
    cat.shape
    return cat, field


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What is in the file

    Fractions of all sources. `use_phot` is the release's "good source" flag; `hot` sources come
    from the faint, strongly deblended detection pass (the
    [dataset page](roman_comm_cat.md#how-the-catalogues-were-made-summary) describes two-pass detection).
    `flag_blend` marks sources that may share light with a neighbour.
    """)


@app.cell
def _(cat, pl):
    summary = cat.select(
        pl.len().alias("sources"),
        pl.col("use_phot").mean().alias("use_phot"),
        pl.col("is_star").mean().alias("is_star"),
        pl.col("flag_lowexp").mean().alias("flag_lowexp"),
        pl.col("flag_blend").mean().alias("flag_blend"),
        (pl.col("flag_star_halo") | pl.col("flag_star_spike")).mean().alias("star_mask"),
        (pl.col("det_mode") == "hot").mean().alias("hot_pass"),
        (pl.col("nexp_F158") <= 2).mean().alias("nexp_F158<=2"),
        pl.col("nexp_F158").median().alias("median nexp_F158"),
    )
    summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Footprint and exposure depth

    Each hexagon shows the median number of F158 exposures at the source centres. The field is
    a mosaic of WFI pointings, so the exposure count, and with it the depth, changes in steps across
    the field: for background-limited data the noise falls about as $1/\sqrt{N}$ with the number $N$ of
    exposures, so going from 2 to 8 exposures gains about 0.75 mag in 5σ depth. The thin areas at the edges are where
    most low-exposure artefacts live (section 6).
    """)


@app.cell
def _(cat, np, plt):
    _fig, _ax = plt.subplots(figsize=(6.4, 5.6))
    _hb = _ax.hexbin(
        cat["ra"],
        cat["dec"],
        C=cat["nexp_F158"],
        reduce_C_function=np.median,
        gridsize=90,
        cmap="Blues",
        vmin=0,
        mincnt=3,
        linewidths=0,
    )
    _ax.set_aspect(1 / np.cos(np.deg2rad(cat["dec"].median())))
    _ax.invert_xaxis()
    _ax.set_xlabel("RA [deg]")
    _ax.set_ylabel("Dec [deg]")
    _ax.grid(False)
    _fig.colorbar(_hb, ax=_ax, shrink=0.8, label="median F158 exposures")
    _ax.set_title("COSMOS 1049: F158 exposure count", loc="left", fontsize=11)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Number counts against the quoted depth

    Differential counts per 0.25 mag per deg² for sources with `use_phot`, `use_<b>` and no
    star flag, in total-flux magnitudes. The true galaxy counts keep rising toward faint magnitudes; a
    catalogue's counts turn over where more and more sources fall below its detection threshold.
    Incompleteness sets in brightward of the turnover, so the turnover is a rough indicator of the depth,
    not the magnitude where incompleteness begins. Dashed lines mark the release's 5σ point-source depths
    (0.5″ aperture). F158 is the detection band, so its counts stop sharply near 26; the release
    measures F062 at the F158 positions, and noise dominates its faint tail. The counts turn over about 0.3 to 0.8 mag brighter than those lines: total
    fluxes of extended galaxies carry larger errors, because their light is spread over a larger aperture
    that contains more sky noise than the 0.5″ aperture of a point source (the release's median total-flux
    5σ limits are F062 25.1 and F158 24.1). Choose the selection with the widget; the site build precomputes all
    options.
    """)


@app.cell
def _(mo):
    selection = mo.ui.dropdown(
        options=["use_phot", "use_phot & nexp >= 3", "all sources"],
        value="use_phot",
        label="selection",
    )
    return (selection,)


@app.cell
def _(AQUA, BLUE, INK, cat, field, flux_to_abmag, mo, np, pl, plt, selection):
    _bins = np.arange(16, 30.01, 0.25)
    _fig, _ax = plt.subplots(figsize=(6.8, 4.2))
    for _b, _c in zip(field.roman_bands, (AQUA, BLUE), strict=True):
        _sel = pl.lit(True)
        if selection.value != "all sources":
            _sel = pl.col("use_phot") & pl.col(f"use_{_b}") & ~pl.col("is_star")
        if selection.value == "use_phot & nexp >= 3":
            _sel = _sel & (pl.col(f"nexp_{_b}") >= 3)
        _m = cat.filter(_sel).select(flux_to_abmag(pl.col(f"flux_tot_{_b}")).alias("m"))["m"]
        _n, _ = np.histogram(_m.drop_nulls().to_numpy(), _bins)
        _ax.step(
            _bins[:-1],
            _n / field.area_deg2 / 0.25,
            where="post",
            color=_c,
            label=_b,
        )
        _ax.axvline(field.depth_5sigma[_b], color=_c, ls="--", lw=1.2)
        _ax.text(
            field.depth_5sigma[_b] + 0.1,
            3e2,
            f"5σ {_b}",
            color=INK,
            fontsize=8,
            rotation=90,
        )
    _ax.set_yscale("log")
    _ax.set_xlabel("total AB magnitude")
    _ax.set_ylabel("N / (0.25 mag deg²)")
    _ax.legend(loc="upper left")
    _ax.set_title(f"COSMOS number counts ({selection.value})", loc="left", fontsize=11)
    mo.vstack([selection, _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Stars and galaxies in F062 − F158

    Colour from the PSF-matched 1″ apertures, corrected for Galactic extinction:
    $c = m_{062} - m_{158} - (A_{062} - A_{158})$. The figure shows only clean sources with S/N > 10
    in both bands. `is_star` marks sources the release classifies as stars, mainly because they are as compact
    as the PSF (see [how clean is `is_star`](../analysis/cosmos_is_star.md)); a colour adds an independent
    test. A star's F062 − F158 colour tracks its temperature: cooler stars emit relatively more in the near
    infrared. Bright `is_star` sources (orange) spread over $c \approx 0$ to 2.5, as expected for a
    temperature sequence from hot stars to M dwarfs, with a blue clump near 0. Fainter than
    F158 ≈ 21.5, a dense group of `is_star` sources sits at $c \approx 1$ inside the galaxy cloud
    (blue density): about 30 % of the stars shown. In this colour they overlap the galaxies, but the
    g − z against z − Ks diagram separates them: 96 % lie on the stellar locus, so they are K and M dwarfs
    of the thick disc and halo, not compact galaxies ([how clean is `is_star`](../analysis/cosmos_is_star.md),
    which also explains why such stars dominate at these magnitudes).
    """)


@app.cell
def _(BLUE, ORANGE, cat, flux_to_abmag, pl, plt):
    cmd = cat.filter(
        pl.col("use_phot")
        & pl.col("use_F062")
        & pl.col("use_F158")
        & (pl.col("flux_aper_1_F062") > 10 * pl.col("err_aper_1_F062"))
        & (pl.col("flux_aper_1_F158") > 10 * pl.col("err_aper_1_F158"))
    ).select(
        "is_star",
        flux_to_abmag(pl.col("flux_tot_F158")).alias("m158"),
        (
            flux_to_abmag(pl.col("flux_aper_1_F062"))
            - flux_to_abmag(pl.col("flux_aper_1_F158"))
            - (pl.col("A_F062") - pl.col("A_F158"))
        ).alias("c"),
    )
    _gal = cmd.filter(~pl.col("is_star"))
    _star = cmd.filter(pl.col("is_star"))
    _fig, _ax = plt.subplots(figsize=(6.8, 4.6))
    _ax.hexbin(
        _gal["m158"],
        _gal["c"],
        gridsize=(80, 60),
        extent=(16, 27, -1, 3.5),
        bins="log",
        cmap="Blues",
        mincnt=1,
        linewidths=0,
    )
    _ax.scatter(
        _star["m158"],
        _star["c"],
        s=3,
        color=ORANGE,
        alpha=0.6,
        lw=0,
        label=f"is_star ({_star.height:,})",
    )
    _ax.plot([], [], "h", color=BLUE, label=f"galaxies ({_gal.height:,})")
    _ax.set_xlim(16, 27)
    _ax.set_ylim(-1, 3.5)
    _ax.set_xlabel("F158 total AB")
    _ax.set_ylabel("F062 − F158 (1″, dereddened)")
    _ax.legend(loc="upper left", markerscale=3)
    _ax.set_title("Colour-magnitude diagram", loc="left", fontsize=11)
    _fig


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 5. Roman F158 against UltraVISTA H

    F158 (1.38–1.77 µm) and VISTA H (1.5–1.8 µm at half maximum,
    [SVO filter profile Paranal/VISTA.H](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Paranal/VISTA.H&&mode=browse&gname=Paranal&gname2=VISTA);
    VISTA: {cite("sutherland2015")}) overlap, so for galaxies the
    magnitude difference should be small and flat with magnitude. It is not zero in general: two bands with
    different transmission curves weight the spectrum differently, so their AB magnitudes differ by an amount
    that depends on the slope of the spectrum across them (a *colour term*), plus any difference between the
    zero points of the two calibrations. We use clean galaxies with the colour-based external
    total (`tot_method_vista_h` = 0), full H coverage (`covfrac` > 0.95) and no brighter neighbour in
    the H aperture. The line is the running median in 0.5 mag bins, the band the 16–84 % range.
    Neither magnitude is dereddened. The catalogue gives no extinction for the H band, but at these
    wavelengths $A_H \approx A_{{158}} \approx 0.009$ mag, so dereddening would change F158 − H by
    much less than 0.01 mag.
    """)


@app.cell
def _(BLUE, INK, cat, flux_to_abmag, pl, plt):
    vh = (
        cat.filter(
            pl.col("use_phot")
            & pl.col("use_F158")
            & ~pl.col("is_star")
            & (pl.col("tot_method_vista_h") == 0)
            & (pl.col("covfrac_vista_h") > 0.95)
            & ~pl.col("blend_ext_vista_h")
            & (pl.col("flux_tot_vista_h") > 5 * pl.col("err_tot_vista_h"))
        )
        .select(
            flux_to_abmag(pl.col("flux_tot_F158")).alias("m158"),
            (flux_to_abmag(pl.col("flux_tot_F158")) - flux_to_abmag(pl.col("flux_tot_vista_h"))).alias("d"),
        )
        .drop_nulls()
    )
    # 0.5 mag bins anchored at F158 = 17 (bin index = floor((m - 17) / 0.5))
    _stats = (
        vh.with_columns(((pl.col("m158") - 17.0) / 0.5).floor().cast(pl.Int32).alias("bin"))
        .group_by("bin")
        .agg(
            pl.col("m158").median().alias("x"),
            pl.col("d").median().alias("med"),
            pl.col("d").quantile(0.16).alias("lo"),
            pl.col("d").quantile(0.84).alias("hi"),
            pl.len(),
        )
        .filter(pl.col("len") >= 30)
        .sort("x")
    )
    _fig, _ax = plt.subplots(figsize=(6.8, 4.0))
    _ax.hexbin(
        vh["m158"],
        vh["d"],
        gridsize=(70, 50),
        extent=(17, 25.5, -1, 1),
        bins="log",
        cmap="Greys",
        mincnt=1,
        linewidths=0,
        alpha=0.6,
    )
    _ax.fill_between(_stats["x"], _stats["lo"], _stats["hi"], color=BLUE, alpha=0.2, lw=0)
    _ax.plot(_stats["x"], _stats["med"], color=BLUE, label="running median")
    _ax.axhline(0, color=INK, lw=0.8)
    _ax.set_ylim(-1, 1)
    _ax.set_xlabel("F158 total AB")
    _ax.set_ylabel("F158 − H (total, AB)")
    _ax.legend(loc="lower left")
    _ax.set_title(
        f"Roman F158 vs UltraVISTA H, {vh.height:,} galaxies",
        loc="left",
        fontsize=11,
    )
    bright_offset = vh.filter(pl.col("m158") < 22)["d"].median()
    _fig
    return (bright_offset,)


@app.cell(hide_code=True)
def _(bright_offset, mo):
    mo.md(f"""
    Median F158 − H for galaxies brighter than F158 = 22: **{bright_offset:+.3f} mag**.

    The [F158 against UltraVISTA H](../analysis/cosmos_f158_vs_h.md) page splits this into a colour term from the
    band shapes (≈ +0.04), a zero-point difference measured on stars (≈ +0.015) and a galaxy-only residual
    (≈ +0.035) that remains unexplained.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Single-band F158 sources and the exposure count

    The release README warns that transients, asteroids (COSMOS is at ecliptic latitude ≈ −9°) and
    persistence survive as sources where only a few exposures overlap. Asteroids concentrate toward the
    ecliptic and move between exposures, so each appears at one position in one exposure. The
    [WFI overview](../roman_wfi.md), section 1, explains persistence.
    Where many exposures overlap, the co-add dilutes such one-off signals or rejects them as outliers; where
    only one or two overlap, it cannot tell them from real sources. Test: among clean sources
    with F158 S/N > 8 and full H coverage, the fraction with no H counterpart (H point-source
    S/N < 2), as a function of the number of F158 exposures.
    """)


@app.cell
def _(ORANGE, cat, pl, plt):
    lone = (
        cat.filter(
            pl.col("use_phot")
            & pl.col("use_F158")
            & (pl.col("flux_tot_F158") > 8 * pl.col("err_tot_F158"))
            & (pl.col("covfrac_vista_h") > 0.95)
        )
        .with_columns(
            (pl.col("flux_pstot_vista_h") < 2 * pl.col("err_pstot_vista_h")).alias("no_h"),
            pl.col("nexp_F158").alias("nexp"),
        )
        .group_by("nexp")
        .agg(pl.col("no_h").mean().alias("frac"), pl.len().alias("n"))
        .sort("nexp")
    )
    _fig, _ax = plt.subplots(figsize=(6.4, 3.6))
    _ax.bar(lone["nexp"], 100 * lone["frac"], width=0.7, color=ORANGE)
    for _x, _y, _n in lone.select("nexp", "frac", "n").iter_rows():
        _ax.text(_x, 100 * _y, f"n={_n:,}", ha="center", va="bottom", fontsize=7)
    _ax.set_xlabel("F158 exposures at source centre")
    _ax.set_ylabel("% without H counterpart")
    _ax.set_title(
        "F158 detections without an UltraVISTA H counterpart",
        loc="left",
        fontsize=11,
    )
    _fig


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 7. Photometric redshifts

    A photometric-redshift code estimates the redshift by fitting the observed fluxes in all bands with
    templates over a grid of redshifts; eazy-py, used by the release, fits non-negative linear combinations
    of its templates at each redshift ({cite("brammer2008")}). `pz_z_phot` is the maximum-likelihood
    redshift of that fit, without a magnitude prior (eazy `z_ml`; column description in
    `cosmos_1049_columns.csv` of the release). The figure
    shows fitted clean galaxies, split by how well the redshift is constrained
    ($z_{{84}} - z_{{16}} < 0.3\,(1+z)$, with $z_{{16}}$ and $z_{{84}}$ the 16th and 84th percentiles of the
    redshift probability distribution). The README warns that the excess at z > 6 is mostly
    poorly constrained faint sources, and that the release did not tune the photo-z against spectroscopy.
    The distribution is spiky, with peaks near z ≈ 6.4 and 9 to 10 even among the "well-constrained"
    fits, and a spike near z ≈ 12: the template grid and band gaps imprint
    preferred solutions. With few bands, a strong spectral break can sit in a gap between two filters over
    a range of redshifts; the colours then barely change over that range, and the best fit can pile up where
    the break crosses a band edge.
    """)


@app.cell
def _(BLUE, MUTED, cat, np, pl, plt):
    pz = cat.filter(pl.col("pz_fitted") & pl.col("use_phot") & ~pl.col("is_star")).with_columns(
        ((pl.col("pz_z_p84") - pl.col("pz_z_p16")) < 0.3 * (1 + pl.col("pz_z_phot"))).alias("good")
    )
    _bins = np.arange(0, 12.01, 0.1)
    _fig, _ax = plt.subplots(figsize=(6.8, 3.8))
    _ax.hist(
        pz.filter(~pl.col("good"))["pz_z_phot"],
        _bins,
        color=MUTED,
        alpha=0.5,
        label="poorly constrained",
    )
    _ax.hist(
        pz.filter(pl.col("good"))["pz_z_phot"],
        _bins,
        histtype="step",
        color=BLUE,
        lw=2,
        label="z84 − z16 < 0.3 (1+z)",
    )
    _ax.set_yscale("log")
    _ax.set_xlabel("pz_z_phot")
    _ax.set_ylabel("sources per Δz = 0.1")
    _ax.legend()
    _ax.set_title("COSMOS photo-z distribution", loc="left", fontsize=11)
    pz_stats = pz.select(
        pl.len().alias("fitted"),
        pl.col("good").mean().alias("frac_good"),
        (pl.col("pz_z_phot") > 6).mean().alias("frac_z>6"),
        (pl.col("pz_z_phot") > 6).filter(pl.col("good")).mean().alias("frac_z>6 | good"),
    )
    _fig
    return (pz_stats,)


@app.cell
def _(pz_stats):
    pz_stats


@app.cell(hide_code=True)
def _(mo, reference_list):
    _refs = reference_list(
        [
            "aihara2018",
            "brammer2008",
            "mccracken2012",
            "okegunn1983",
            "scoville2007",
            "sutherland2015",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    ## Next steps

    - Repeat for the deeper fields (EDF-S has six Roman bands; PFAC has the deepest F158).
    - Use the stellar locus in section 4 to check the per-epoch flux scale across tiles.
    - Cross-match the local MAST program 1042 prism exposure (`data/roman/mast/1042/L2/`) with the
      EDF-N catalogue to pick bright targets for spectral extraction.

    ## References

    {_refs}
    - Spanish Virtual Observatory, [SVO filter profile service](https://svo2.cab.inta-csic.es/theory/fps/).
    """)


if __name__ == "__main__":
    app.run()
