import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import roman_datamodels as rdm

    from roman_hack import prism
    from roman_hack.paths import MAST_ROOT, PROJECT_ROOT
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
    PRODUCTS = PROJECT_ROOT / "products" / "roman_disperser"
    L2 = MAST_ROOT / "1042" / "L2"
    MODEL = PRODUCTS / "Roman_prism_OpticalModel_v0.8_fpacorr.yaml"
    SCALE = 1e-19  # plotting unit, erg s⁻¹ cm⁻² Å⁻¹
    SHOWN = (0.78, 1.78)  # µm; outside, the sensitivity is too low for a stable flux
    return (
        cite,
        citet,
        reference_list,
        BLUE,
        INK,
        L2,
        MODEL,
        MUTED,
        ORANGE,
        PRODUCTS,
        PROJECT_ROOT,
        SCALE,
        SHOWN,
        mo,
        np,
        pl,
        plt,
        prism,
        rdm,
    )


@app.cell(hide_code=True)
def _(PRODUCTS, np, pl):
    LIBS = {"pickles": "Pickles", "irtf": "IRTF", "btsettl": "BT-Settl"}
    LIB = "irtf"  # reference library of Figures 1, 2 and 4
    spec = pl.read_parquet(PRODUCTS / "prism_spectra_1042.parquet").with_columns(
        *[(pl.col(f"{k}_syn_F146") - pl.col("cat_F146")).alias(f"{k}_d146") for k in LIBS],
        *[(pl.col(f"{k}_syn_F184") - pl.col("cat_F184")).alias(f"{k}_d184") for k in LIBS],
        d146=pl.col(f"{LIB}_syn_F146") - pl.col("cat_F146"),
        colour=pl.col("cat_F062") - pl.col("cat_F184"),
        is_m=pl.col("irtf_template").str.contains(r"^M[\d.]+ V"),
    )
    good = spec.filter(pl.col(f"{LIB}_chi2nu") < 3)

    def nmad(x):
        """Normalised median absolute deviation (same units as ``x``)."""
        x = np.asarray(x, dtype=float)
        return float(1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))))

    def ratio_grid(table, grid, lib):
        """Data / best template of library ``lib`` for every star, interpolated on ``grid`` (µm)."""
        rows = []
        for r in table.iter_rows(named=True):
            w = np.asarray(r["wavelength"])
            q = np.asarray(r["flux"]) / np.asarray(r[f"{lib}_flux"])
            rows.append(np.interp(grid, w, q, left=np.nan, right=np.nan))
        return np.array(rows)

    per_sca = (
        spec.group_by("sca")
        .agg(pl.len().alias("n"), pl.col("gain").first(), pl.col("d146").median())
        .sort("sca")
        .with_columns(before=pl.col("d146") + 2.5 * pl.col("gain").log10())
    )
    grid = np.linspace(0.8, 1.76, 97)
    ratios = {
        k: (
            ratio_grid(good.filter(pl.col("is_m")), grid, k),
            ratio_grid(good.filter(~pl.col("is_m")), grid, k),
        )
        for k in LIBS
    }

    from roman_hack.calibration import finite_median as _finite_median

    def _median_in(r, lo, hi):
        return _finite_median(r, axis=0)[(grid > lo) & (grid < hi)]

    shape = {
        k: {
            "m_vs_o": float(np.nanmax(np.abs(_median_in(rm, 0.95, 1.69) - _median_in(ro, 0.95, 1.69)))),
            "dip": float(np.nanmin(_median_in(ro, 0.86, 0.92))),
            "plateau": float(np.nanmedian(_median_in(ro, 1.1, 1.3))),
            "red": float(np.nanmedian(_median_in(ro, 1.7, 1.76))),
        }
        for k, (rm, ro) in ratios.items()
    }
    lib_table = pl.DataFrame(
        [
            {
                "library": name,
                "chi2nu": float(spec[f"{k}_chi2nu"].median()),
                "d146": float(spec[f"{k}_d146"].median()),
                "s146": nmad(spec[f"{k}_d146"]),
                "d184": float(spec[f"{k}_d184"].median()),
                "s184": nmad(spec[f"{k}_d184"]),
                "n_used": spec[f"{k}_template"].n_unique(),
            }
            for k, name in LIBS.items()
        ]
    )
    _md = spec.filter(pl.col("is_m"))
    bt = {
        "low_logg": float((_md["btsettl_logg"] < 4).mean()),
        "mh_edge": float(spec["btsettl_mh"].is_in([0.0, -2.0]).mean()),
    }
    return LIB, LIBS, bt, good, grid, lib_table, nmad, per_sca, ratios, shape, spec


@app.cell(hide_code=True)
def _(LIB, bt, good, lib_table, mo, nmad, per_sca, shape, spec):
    _t = {r["library"]: r for r in lib_table.iter_rows(named=True)}
    _s = shape[LIB]
    mo.md(
        rf"""
    # Prism spectra of EDF-N stars

    /// admonition | BLUF / TL;DR
        type: abstract

    With the corrected trace model, we extract {spec.height} isolated stars on all 18 detectors of one prism
    exposure (program 1042, EDF-N, $m_{{146}}$ = {spec["m146"].min():.1f} to {spec["m146"].max():.1f} AB).
    We flux-calibrate them with the pre-flight sensitivity curves, after converting the Level 2 count rates
    from DN/s to e⁻/s with each detector's gain ({per_sca["gain"].min():.2f} to {per_sca["gain"].max():.2f}
    e⁻/DN, CRDS ground values). The gain conversion is required: without it the flux scale is off by
    {per_sca["before"].min():.2f} to {per_sca["before"].max():.2f} mag from detector to detector.

    - **Templates.** We fit each spectrum with one free scale against three libraries. The Pickles
      (1998) templates leave a median χ²ν of {_t["Pickles"]["chi2nu"]:.2f}; the observed IRTF library
      ({_t["IRTF"]["chi2nu"]:.2f}) and the BT-Settl model grid ({_t["BT-Settl"]["chi2nu"]:.2f}) fit to
      the noise. IRTF is our reference.
    - **Flux scale.** Synthetic F146 magnitudes are {-spec["d146"].median():.3f} mag brighter than the
      catalogue (NMAD {nmad(spec["d146"]):.3f} mag, no trend with magnitude), and
      {-_t["BT-Settl"]["d146"]:.3f} to {-_t["Pickles"]["d146"]:.3f} mag across the three libraries.
      F184 depends on the library ({_t["Pickles"]["d184"]:+.2f} to {_t["BT-Settl"]["d184"]:+.2f} mag):
      81 % of that band lies beyond the 1.75 µm fit limit, so it tests the template, not the calibration.
    - **Shape.** The {good["is_m"].sum()} M dwarfs fitted with Pickles show a ±6 % ripple across the water
      band; with IRTF or BT-Settl it is gone (M dwarfs and other stars agree within
      {100 * shape["irtf"]["m_vs_o"]:.1f} and {100 * shape["btsettl"]["m_vs_o"]:.1f} %), so it was the
      template. What remains in all three libraries and for all spectral types is the calibration: a
      {100 * (1 - _s["dip"]):.0f} % dip at 0.89 µm, a +{100 * (_s["plateau"] - 1):.0f} % plateau at 1.1 to
      1.3 µm and a {100 * (1 - _s["red"]):.0f} % drop beyond 1.7 µm.
    - **Fits.** Median S/N per detector row {spec["snr"].median():.0f} (errors from the Level 2 ``err``
      array plus a 3 % floor). BT-Settl fits well but does not constrain gravity or metallicity at this
      resolution: {100 * bt["low_logg"]:.0f} % of the M dwarfs get log g < 4 and {100 * bt["mh_edge"]:.0f} %
      of the [M/H] values sit at the grid edges.

    The flux scale rests on a box extraction without aperture correction, a skipped flat field, and the
    pre-flight sensitivity: read the {100 * (10 ** (-0.4 * spec["d146"].median()) - 1):.0f} % excess as
    the sum of those, not as a measured throughput error.
    ///

    **Inputs.** Prism exposure `r0104201001001001001` (all 18 detectors; see
    [the prism exposure page](../datasets/mast_l2_prism_1042.md)), the trace model corrected on the same
    exposure ([prism trace correction, all detectors](prism_trace_correction_fpa.md)), the EDF-N
    [roman-comm-cat v0.1](../datasets/roman_comm_cat.md) catalogue for positions and magnitudes, the
    pre-flight per-detector prism sensitivity curves of `roman_disperser`, the CRDS gain reference files named
    in each Level 2 file (`meta.ref_file.gain`), and three stellar libraries (Section 2). Instrument
    background: [the Roman WFI overview](../roman_wfi.md).
    Product: `products/roman_disperser/prism_spectra_1042.parquet`, written by
    `scripts/build_prism_spectra.py`; `scripts/fetch_stellar_libraries.py` fetches the libraries.

    **Notation.** $\lambda$ wavelength (µm), $y$ detector row along the dispersion, $f_\lambda$ flux density
    (erg s⁻¹ cm⁻² Å⁻¹), $m_{{146}}$ catalogue F146 magnitude (AB), χ²ν reduced χ² of a template fit.
    """
    )
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 1. Extraction and flux calibration

    Isolated stars are the catalogue stars with $m_{{146}} < 20.5$ and no source brighter than
    $m_{{146}} + 2.5$ within 12 pixels across the trace and 260 pixels along it, far enough from the edges
    for the whole trace to land on the detector (`prism.isolated_stars`). For each detector row the trace
    covers, we sum the signal in a box $\pm 3$ pixels across the corrected trace and subtract a local
    background: the median of the pixels 7 to 12 pixels away on both sides, smoothed over 15 rows. These bands sample what
    lies under the trace without belonging to the star: sky, detector signal and the dispersed light of
    other sources, whose parallel traces overlap this one when they lie within a few pixels across it. A box
    gives every pixel the same weight. Optimal extraction ({cite("horne1986")}) instead weights each pixel
    by the expected cross-dispersion profile over its variance, which raises the S/N of faint spectra but
    needs a profile model; we keep the box. The trace model gives the wavelength of each row, and, in the
    flux-calibration convention of the aXe slitless software ({cite("kummel2009")}),

    $$f_\lambda(y) = \frac{{g\,C(y)}}{{S(\lambda)\,|\mathrm{{d}}\lambda/\mathrm{{d}}y|}},$$

    with $C$ the box sum (DN s⁻¹), $g$ the detector's median gain (e⁻/DN), $S$ the pre-flight sensitivity
    and $\mathrm{{d}}\lambda/\mathrm{{d}}y$ the dispersion (Å per row, about 25 Å at 0.8 µm, 67 Å at
    1.2 µm and 94 Å at 1.75 µm on SCA 1; the prism disperses most strongly in the blue, see the
    [trace correction page](prism_trace_correction.md)). $S$ is the electron rate per ångström produced
    by a unit flux density: (e⁻ s⁻¹ Å⁻¹) per (erg s⁻¹ cm⁻² Å⁻¹), i.e. e⁻ cm² erg⁻¹. The aXe convention
    usually writes this unit more loosely as (e⁻ s⁻¹) per (erg s⁻¹ cm⁻² Å⁻¹). It equals
    $S(\lambda) = A_\mathrm{{eff}}(\lambda)\,\lambda/(hc)$, with $A_\mathrm{{eff}}$ the telescope's
    collecting area times the throughput of the optics, prism and detector, and $hc/\lambda$ the photon
    energy. Dividing $g\,C$ by $\mathrm{{d}}\lambda/\mathrm{{d}}y$ turns electrons per second per row into
    electrons per second per ångström, and dividing by $S$ turns that into $f_\lambda$. We drop rows where
    $S$ is below 5 % of its peak (`prism.extract_spectrum`).

    The H4RG-10 detectors ({cite("mosby2020")}) collect charge, and their readout electronics digitise it
    into data numbers (DN); the gain $g$, in e⁻/DN, converts DN back to electrons. The Level 2 `_cal` prism
    files stay in DN/s, and no pipeline step converts them to electrons. For imaging, the photom step
    stores one scalar per detector and optical element that converts DN/s to MJy/sr, and the flux step
    multiplies the data by it ({cite("romancal_photom")}; {cite("romancal_flux")}); in these prism files the flux step is
    INCOMPLETE and the factor is not populated. So we apply the gain ourselves: the median gain of each
    detector, from the gain reference file each exposure names in the Calibration Reference Data System
    ({cite("stsci_crds")}; `prism.load_gain`). We use the median rather than the per-pixel map: the map
    raises the template χ²ν from 1.61 to 1.93 without reducing the photometric scatter, so at this level
    its pixel-scale structure acts as noise.

    The flat field is SKIPPED in these files: the pipeline does not apply the flat-field reference file to
    data obtained in spectroscopic mode ({cite("stsci_elp")}). For imaging, the step divides by the flat for the
    detector and optical element ({cite("romancal_flatfield")}). Our reading of why: in a slitless image the
    wavelength a pixel receives depends on the position of each source, so an imaging flat does not apply
    as it stands. Slitless software instead flat-fields each pixel during extraction, once its wavelength
    is known ({cite("kummel2009")}).
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, INK, L2, LIB, LIBS, MODEL, MUTED, ORANGE, SCALE, SHOWN, good, np, pl, plt, prism, rdm):
    _star = good.filter(pl.col("sca") == 1).sort("snr", descending=True).row(0, named=True)
    _exp = rdm.open(str(L2 / f"{_star['exposure']}_0001_wfi01_prism_cal.asdf"))
    _img, _ = prism.prepare_image(_exp.data, _exp.dq)
    _trace = prism.PrismTrace.from_model(sca=1, model_file=MODEL)
    _wl = np.linspace(0.75, 1.85, 200)
    _xt, _yt = (np.asarray(v) for v in _trace(_star["x"], _star["y"], _wl))
    _x0, _y0, _y1 = int(round(np.median(_xt))), int(_yt.min()) - 15, int(_yt.max()) + 15
    _cut = _img[_y0:_y1, _x0 - 22 : _x0 + 23]
    fig_extract, (_a, _b) = plt.subplots(1, 2, figsize=(9.5, 4.6), width_ratios=[1, 2.3])
    _a.imshow(
        np.arcsinh(_cut / np.nanpercentile(_cut, 90)),
        origin="lower",
        cmap="Greys",
        extent=(_x0 - 22.5, _x0 + 22.5, _y0 - 0.5, _y1 - 0.5),
        aspect="auto",
    )
    _a.grid(False)
    for _d, _c, _ls in ((3.5, BLUE, "-"), (7, ORANGE, "--"), (12, ORANGE, "--")):
        for _sign in (-1, 1):
            _a.plot(_xt + _sign * _d, _yt, color=_c, lw=1.2, ls=_ls)
    for _lam in (0.8, 1.0, 1.2, 1.5, 1.8):
        _xl, _yl = (float(np.asarray(v)[0]) for v in _trace(_star["x"], _star["y"], np.array([_lam])))
        _a.annotate(f"{_lam:g} µm", (_xl + 13, _yl), color=INK, fontsize=8, va="center")
    _a.set(xlabel="x (pixel)", ylabel="y (pixel)", title="SCA 1 cut-out")
    _keep = (np.asarray(_star["wavelength"]) > SHOWN[0]) & (np.asarray(_star["wavelength"]) < SHOWN[1])
    _w, _f, _e, _m, _bt = (
        np.asarray(_star[k])[_keep] for k in ("wavelength", "flux", "error", f"{LIB}_flux", "btsettl_flux")
    )
    _b.fill_between(_w, (_f - _e) / SCALE, (_f + _e) / SCALE, color=BLUE, alpha=0.25, lw=0)
    _b.plot(_w, _f / SCALE, color=BLUE, lw=1.5, label="extracted")
    _b.plot(_w, _m / SCALE, color=ORANGE, lw=1.5, label=f"{LIBS[LIB]} {_star[f'{LIB}_template']}")
    _b.plot(
        _w,
        _bt / SCALE,
        color=MUTED,
        lw=1.2,
        ls="--",
        label=f"BT-Settl {_star['btsettl_teff']:.0f} K, log g {_star['btsettl_logg']:.1f}",
    )
    _b.set(
        xlabel="wavelength (µm)",
        ylabel=r"$f_\lambda$ (10$^{-19}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)",
        title=f"m146 = {_star['m146']:.2f}, χ²ν = {_star[f'{LIB}_chi2nu']:.2f} ({LIBS[LIB]})",
    )
    _b.set_ylim(bottom=0)
    _b.legend(loc="upper right")
    fig_extract.tight_layout()
    fig_extract
    return


@app.cell(hide_code=True)
def _(cite, citet, mo):
    mo.md(rf"""
    *Figure 1. Left: the brightest isolated star of SCA 1 (arcsinh stretch). Blue lines: the extraction
    box (±3 pixels around the corrected trace); orange dashed: the inner and outer edges of the background
    bands on both sides. Wavelength increases downward on this detector. Right: its extracted spectrum
    (1σ band from the Level 2 errors), the best-fitting scaled IRTF spectrum (orange) and BT-Settl model
    (grey dashed), rebinned to the detector rows and smoothed by a 1-row Gaussian. Only 0.78 to 1.78 µm is
    shown: beyond, the sensitivity falls toward the 5 % cut and the noise of the calibrated flux grows
    fast.*

    ## 2. Template fits, a gallery and the spectral sequence

    We compare each spectrum with every template of a library, averaged over the wavelength range of each
    detector row and smoothed by a 1-row Gaussian (the line-spread function). The single free parameter
    is a scale, fitted by weighted least squares over 0.82 to 1.75 µm, and we keep the template with the
    lowest χ². We do this for three libraries:

    | Library | What it is | Used here |
    |---|---|---|
    | {citet("pickles1998")}, PASP 110, 863 | spectral atlas; observed spectra to 1.06 µm for all stars and to 2.5 µm for about half, elsewhere a smooth curve from standard colours | 131 templates, O to M, classes I to V |
    | IRTF Spectral Library ({cite("rayner2009")}, ApJS 185, 289) | observed SpeX spectra, 0.8 to 2.5 µm, R ≈ 2000 | 73 stars F to M, classes III to V, E(B−V) ≤ 0.05 |
    | BT-Settl ({cite("allard2012")}, Phil. Trans. R. Soc. A 370, 2765) | model atmospheres (STScI `phoenix` grid) | 2337 spectra, $T_\mathrm{{eff}}$ 2400 to 7600 K, log g 1 to 5.5, [M/H] 0 to −2 |

    We exclude IRTF stars with a header E(B−V) above 0.05 rather than deredden them: for nearby stars the
    header value is unreliable (0.11 to 0.12 for some stars within 15 pc). M dwarfs give the best fit for
    most stars at these magnitudes and this latitude.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, LIB, MUTED, ORANGE, SCALE, SHOWN, good, np, pl, plt):
    _t = pl.col(f"{LIB}_template")
    _groups = [
        ("F and G", _t.str.contains(r"^[FG]") & ~_t.str.contains("III")),
        ("K dwarf", _t.str.contains(r"^K[\d.]+ V")),
        ("giant", _t.str.contains("III")),
        ("early M dwarf", _t.str.contains(r"^M[01][\d.]* V")),
        ("M2 to M3.5 dwarf", _t.str.contains(r"^M[23][\d.]* V")),
        ("late M dwarf", _t.str.contains(r"^M[4-9][\d.]* V")),
    ]
    fig_gallery, _axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for _ax, (_name, _sel) in zip(_axes.ravel(), _groups, strict=True):
        _g = good.filter(_sel).sort("snr", descending=True)
        _r = _g.row(min(2, _g.height - 1), named=True)
        _keep = (np.asarray(_r["wavelength"]) > SHOWN[0]) & (np.asarray(_r["wavelength"]) < SHOWN[1])
        _w, _f, _e, _m, _bt = (
            np.asarray(_r[k])[_keep] for k in ("wavelength", "flux", "error", f"{LIB}_flux", "btsettl_flux")
        )
        _ax.fill_between(_w, (_f - _e) / SCALE, (_f + _e) / SCALE, color=BLUE, alpha=0.25, lw=0)
        _ax.plot(_w, _f / SCALE, color=BLUE, lw=1.3)
        _ax.plot(_w, _m / SCALE, color=ORANGE, lw=1.3)
        _ax.plot(_w, _bt / SCALE, color=MUTED, lw=1.0, ls="--")
        _ax.set_title(f"{_name}: {_r[f'{LIB}_template']}", fontsize=9)
        _ax.text(
            0.97,
            0.95,
            f"SCA {_r['sca']}, m146 {_r['m146']:.1f}\nχ²ν {_r[f'{LIB}_chi2nu']:.2f}"
            f"\nBT-Settl {_r['btsettl_teff']:.0f} K",
            transform=_ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=MUTED,
        )
        _ax.set_xlim(*SHOWN)
        _ax.set_ylim(bottom=0)
    for _ax in _axes[1]:
        _ax.set_xlabel("wavelength (µm)")
    for _ax in _axes[:, 0]:
        _ax.set_ylabel(r"$f_\lambda$ (10$^{-19}$ cgs Å$^{-1}$)")
    _axes[0, 0].plot([], [], color=BLUE, label="extracted")
    _axes[0, 0].plot([], [], color=ORANGE, label="IRTF")
    _axes[0, 0].plot([], [], color=MUTED, ls="--", label="BT-Settl")
    _axes[0, 0].legend(loc="lower center", fontsize=8)
    fig_gallery.tight_layout()
    fig_gallery
    return


@app.cell(hide_code=True)
def _(cite, good, mo):
    mo.md(rf"""
    *Figure 2. One star per IRTF template group (the third-highest S/N of its group, to avoid the extremes),
    with the best IRTF spectrum in orange and the best BT-Settl model dashed. The cgs unit is
    erg s⁻¹ cm⁻².*

    Figure 3 stacks the {good.height} spectra with χ²ν < 3 (IRTF), each divided by its mean between 1.0 and
    1.6 µm and sorted by catalogue colour ($m_{{062}} - m_{{184}}$, blue at the top), so the order does not
    depend on any template. The slope changes smoothly from the F and G stars at the top, brightest at the
    blue end, to the M dwarfs at the bottom, whose flux peaks near 1 µm and steps down at 1.33 µm, at the
    edge of the water band. In cool atmospheres water vapour absorbs in a band between the J and H bands,
    around 1.4 µm. Its index is roughly constant from M0 to M4 and then decreases steadily, as the band
    deepens toward later types ({cite("cushing2005", "§3.3")}). A second water
    band, near 1.9 µm, lies beyond the prism's range.
    """)
    return


@app.cell(hide_code=True)
def _(good, grid):
    from roman_hack.spectra_plots import sequence_stack

    seq, seq_img = sequence_stack(good, grid)
    return seq, seq_img


@app.cell(hide_code=True)
def _(grid, plt, seq_img):
    from roman_hack.spectra_plots import annotate_features

    fig_sequence, (_strip, _ax) = plt.subplots(
        2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 5.5]}, layout="constrained"
    )
    _im = _ax.imshow(
        seq_img,
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1.6,
        extent=(grid[0], grid[-1], len(seq_img) - 0.5, -0.5),
        interpolation="nearest",
    )
    _ax.grid(False)
    _ax.set(xlabel="wavelength (µm)", ylabel="star (sorted by catalogue colour, blue at top)")
    fig_sequence.colorbar(_im, ax=[_strip, _ax], label="flux / mean(1.0–1.6 µm)", shrink=0.85)
    # features of the cool stars (bottom rows), identified with the IRTF library
    annotate_features(_strip, _ax, rows=(0.72 * len(seq_img), len(seq_img) - 0.5))
    _strip.text(
        grid[-1],
        0.75,
        "features of the cool stars (bottom rows)",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#6b6b70",
    )
    fig_sequence
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    *Figure 3. The spectral sequence of the isolated EDF-N stars, all 18 detectors of one exposure. Marked
    above: the features visible in the cool stars at the prism's resolution, identified with the IRTF library
    ({cite("rayner2009")}; {cite("cushing2005")}): the Ca II triplet blended with TiO (0.85–0.87 µm), the FeH
    bands at 0.99 µm (Wing–Ford) and 1.19–1.20 µm (blended with K I 1.17 µm), the Na I doublet (1.14 µm), the
    K I doublet (1.24–1.25 µm), and the broad water bands (1.1–1.2 and 1.33–1.5 µm). Weaker dips near 1.48 and
    1.64 µm in the coolest stars are not identified here. The hot stars show no lines at this resolution.*

    Figure 4 reads the stack row by row: it steps through 50 rows spread evenly from the bluest star to the
    reddest, marking each on the stack (left) and showing that star's calibrated spectrum with its best
    IRTF spectrum and BT-Settl model (right). To stop on a row, use the
    [spectra explorer](prism_spectra_explorer.md), which has a slider over the same 50 rows.
    """)
    return


@app.cell(hide_code=True)
def _(PROJECT_ROOT, mo):
    mo.vstack(
        [
            mo.image(src=PROJECT_ROOT / "docs/images/prism_spectra_sequence.gif", width="100%"),
            mo.md(r"""
    /// admonition | Interactive version
        type: tip

    To stop on a row, open the [prism spectra explorer](prism_spectra_explorer.md): the same figure with
    a slider over the 50 rows.
    ///
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 4 (animated; built by `scripts/build_figures.py`). Left: the stack of Figure 3, with the
    shown row in orange. Right: that star's spectrum (1σ band; triangles mark pixels above the plotted range, such as hot pixels), best IRTF spectrum
    (orange) and best BT-Settl model (grey dashed); title: detector,
    catalogue F146 magnitude, catalogue F062 − F184 colour and the IRTF fit's χ²ν. Same units as
    Figure 2. Interactive version: [prism spectra explorer](prism_spectra_explorer.md).*
    """)
    return


@app.cell(hide_code=True)
def _(cite, citet, lib_table, mo, nmad, per_sca, spec):
    _rows = "\n".join(
        f"    | {r['library']} | {r['n_used']} | {r['chi2nu']:.2f} | {r['d146']:+.3f} ± {r['s146']:.3f} |"
        f" {r['d184']:+.3f} ± {r['s184']:.3f} |"
        for r in lib_table.iter_rows(named=True)
    )
    mo.md(rf"""
    ## 3. Flux scale: gain and synthetic photometry

    The scaled template of each star gives a synthetic AB magnitude in F146 and F184 (the star's detector's
    effective area curve, `synphot.ab_mag_flam`), which we compare with the catalogue's total magnitudes.
    A synthetic magnitude integrates the template's photon flux through the band's effective area and
    expresses it on the AB scale ({cite("okegunn1983")}), so it is what the imaging catalogue would
    measure for that spectrum. It needs the template beyond the fitted range wherever the band extends
    past it: F146 spans 0.927 to 2.000 µm and F184 1.683 to 2.000 µm ({cite("stsci_wfi_quickref")}), both
    beyond the prism's red edge near 1.80 µm, which leaves only about a third of the F184 range inside the
    prism band.
    Without the gain, the median offset per detector ranges from {per_sca["before"].min():.2f} to
    {per_sca["before"].max():.2f} mag and follows $2.5\log_{{10}} g$ (Figure 5, left). With the gain and
    the IRTF fits, the offsets collapse to {per_sca["d146"].min():+.3f} to {per_sca["d146"].max():+.3f} mag
    per detector, {spec["d146"].median():+.3f} mag overall, with a star-to-star NMAD of
    {nmad(spec["d146"]):.3f} mag that does not depend on magnitude (Figure 5, right).

    The three libraries agree on F146 to about 0.02 mag but not on F184 (median ± NMAD over the
    {spec.height} stars, synthetic minus catalogue):

    | Library | templates chosen | median χ²ν | F146 (mag) | F184 (mag) |
    |---|---|---|---|---|
{_rows}

    The fit stops at 1.75 µm, while 31 % of the F146 band and 81 % of the F184 band (weighted by
    photons) lie beyond it, out to 2.0 µm. There the synthetic magnitude is the template's own
    extrapolation, which differs between libraries: F146 is a calibration test, F184 mostly a template test.

    The remaining {-spec["d146"].median():.2f} mag in F146 (the spectra are about
    {100 * (10 ** (-0.4 * spec["d146"].median()) - 1):.0f} % too bright) is the sum of several effects of
    either sign: the box misses PSF wings (which would make the spectra fainter), the pre-flight sensitivity
    is not an in-flight calibration, the flat field was skipped, and the gain is a ground value. A
    curve of growth (the flux inside the box as a function of its width, the analogue of the aperture
    growth curve of {citet("stetson1990")}) on bright isolated stars would separate the aperture term.
    The aperture loss should grow toward the red. The diffraction core of the PSF widens in proportion
    to $\lambda/D$ ({cite("bornwolf1999")}), but the 0.11″ pixels undersample it and the prism PSF is not
    diffraction-limited, especially off-axis ({cite("rdox_prism")}, from {citet("bray2024")}), so its width
    need not scale with $\lambda$.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, nmad, np, per_sca, plt, spec):
    fig_scale, (_a, _b) = plt.subplots(1, 2, figsize=(10, 4.2))
    _g = 2.5 * np.log10(per_sca["gain"].to_numpy())
    _a.plot([0.5, 0.85], [0.5, 0.85], color=MUTED, lw=1, ls="--", label="1:1")
    _a.scatter(_g, per_sca["before"], s=36, color=BLUE, edgecolor="white", zorder=3, label="without gain")
    _a.scatter(_g, per_sca["d146"], s=36, color=ORANGE, edgecolor="white", zorder=3, label="with gain")
    for _x, _y, _s in zip(_g, per_sca["before"], per_sca["sca"], strict=True):
        _a.annotate(str(_s), (_x, _y), xytext=(4, 2), textcoords="offset points", fontsize=7, color=MUTED)
    _a.axhline(0, color=MUTED, lw=0.8)
    _a.set(
        xlabel=r"$2.5\,\log_{10}$ gain (mag)",
        ylabel="median synthetic − catalogue F146 (mag)",
        title="per detector",
    )
    _a.legend(loc="center right", fontsize=8)
    _m, _d = spec["m146"].to_numpy(), spec["d146"].to_numpy()
    _b.scatter(_m, _d, s=8, color=BLUE, alpha=0.45, lw=0, label="star")
    _edges = np.arange(17.5, 21.01, 0.5)
    _mid = 0.5 * (_edges[1:] + _edges[:-1])
    _med = []
    for _lo, _hi in zip(_edges[:-1], _edges[1:], strict=True):
        _v = _d[(_m >= _lo) & (_m < _hi) & np.isfinite(_d)]
        _med.append(float(np.median(_v)) if _v.size else np.nan)  # empty bin: no median, no point
    _b.plot(_mid, _med, color=ORANGE, marker="o", ms=6, label="binned median")
    _b.axhline(0, color=MUTED, lw=0.8)
    _b.set(
        ylim=(-0.5, 0.4),
        xlabel="catalogue m146 (AB, 0.5″ aperture to total)",
        ylabel="synthetic − catalogue F146 (mag)",
        title=f"with gain: NMAD {nmad(_d):.3f} mag",
    )
    _b.legend(loc="lower left", fontsize=8)
    fig_scale.tight_layout()
    fig_scale
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 5. Left: median synthetic minus catalogue F146 magnitude per detector (numbers), with and
    without the gain, against the gain in magnitudes (IRTF fits). Right: per star with the gain applied;
    the y-axis is clipped at ±0.4 mag.*

    ## 4. Flux-calibration shape

    The ratio of each spectrum to its best template, as a function of wavelength, shows the shape errors
    that a single scale cannot absorb. A calibration error (sensitivity curve or wavelength scale) is the
    same for every star and every library. A template error depends on the spectral type and changes
    with the library. Figure 6 splits the stars into M dwarfs and the others (by their IRTF type) and
    shows the ratio for each library.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, LIBS, MUTED, ORANGE, grid, np, plt, ratios):
    from roman_hack.calibration import finite_percentile as _finite_percentile

    fig_shape, _axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for _ax, (_k, _name) in zip(_axes, LIBS.items(), strict=True):
        _rm, _ro = ratios[_k]
        for _r, _c, _lab in ((_ro, BLUE, "other stars"), (_rm, ORANGE, "M dwarfs")):
            _lo, _med, _hi = _finite_percentile(_r, [16, 50, 84], axis=0)
            _ax.fill_between(grid, _lo, _hi, color=_c, alpha=0.18, lw=0)
            _ax.plot(grid, _med, color=_c, lw=1.6, label=f"{_lab} (n = {_r.shape[0]})")
        _ax.axhline(1, color=MUTED, lw=0.8)
        _ax.axvspan(1.33, 1.5, color=MUTED, alpha=0.08, lw=0)
        _ax.text(1.415, 1.13, "H$_2$O", ha="center", color=MUTED, fontsize=9)
        _ax.set(title=_name, xlabel="wavelength (µm)", ylim=(0.8, 1.17), xlim=(0.8, 1.76))
    _axes[0].set_ylabel("data / best template")
    _axes[0].legend(loc="lower center", fontsize=8)
    fig_shape.tight_layout()
    fig_shape
    return


@app.cell(hide_code=True)
def _(bt, cite, good, mo, reference_list, shape):
    _refs = reference_list(
        [
            "allard2012",
            "bornwolf1999",
            "cushing2005",
            "horne1986",
            "mosby2020",
            "okegunn1983",
            "pickles1998",
            "rayner2009",
            "rdox_wfi_elements",
            "stsci_crds",
            "romancal_flatfield",
            "romancal_flux",
            "stetson1990",
            "bray2024",
            "kummel2009",
            "romancal_photom",
            "stsci_elp",
            "stsci_wfi_quickref",
            "rdox_prism",
        ]
    ).replace("\n", "\n    ")
    _p, _i, _b = shape["pickles"], shape["irtf"], shape["btsettl"]
    mo.md(rf"""
    *Figure 6. Data / best template for the {good.height} spectra with χ²ν < 3 (IRTF), for each library:
    median and 16 to 84 % range, split by IRTF spectral type.*

    - **Template error, removed by the new libraries.** With Pickles, the M dwarfs depart from the other
      stars by up to {100 * _p["m_vs_o"]:.0f} % around the water band (+7 % near 1.3 µm, −6 % near 1.5 µm):
      between about 1.06 and 1.4 µm all Pickles M-dwarf templates (M0 V to M6 V) are smooth curves built
      from standard colours ({cite("pickles1998")}; Section 2 table), so they lack the blue side of the
      1.4 µm water band; only M2 V, M2.5 V and M5 V contain measured structure, beyond about 1.4 µm.
      With the observed IRTF spectra the two groups agree within {100 * _i["m_vs_o"]:.1f} %, and within
      {100 * _b["m_vs_o"]:.1f} % with BT-Settl.
    - **Calibration error, in every library.** All stars share a dip at 0.89 µm
      ({100 * (1 - _p["dip"]):.0f}, {100 * (1 - _i["dip"]):.0f} and {100 * (1 - _b["dip"]):.0f} % for
      Pickles, IRTF and BT-Settl), a plateau at 1.1 to 1.3 µm (+{100 * (_p["plateau"] - 1):.0f},
      +{100 * (_i["plateau"] - 1):.0f}, +{100 * (_b["plateau"] - 1):.0f} %) and a drop beyond 1.7 µm
      ({100 * (1 - _p["red"]):.0f}, {100 * (1 - _i["red"]):.0f}, {100 * (1 - _b["red"]):.0f} %). These
      belong to the pre-flight sensitivity curve or to the wavelength scale. The red drop sits where the
      sensitivity falls steeply, so a small wavelength error matters most there (the trace-length error
      of +0.2 % found on the [trace correction page](prism_trace_correction_fpa.md) is 0.003 µm there).
      These ratios could give a correction curve for the sensitivity, but it would absorb the
      flat-field and aperture terms of this one exposure.

    BT-Settl reaches the same χ²ν as IRTF but its parameters are not measurements:
    {100 * bt["low_logg"]:.0f} % of the IRTF M dwarfs get a BT-Settl log g below 4, and
    {100 * bt["mh_edge"]:.0f} % of the [M/H] values sit at an edge of the grid (0 or −2). At R ≈ 80 to 180
    ({cite("rdox_wfi_elements")}) and with one free scale, gravity and metallicity trade off against
    temperature and the calibration shape. Use the BT-Settl fit as a smooth template, not to derive
    stellar parameters.

    ## 5. Caveats and how to reproduce

    - One exposure; we corrected the trace model on it, so these are in-sample positions. In other
      exposures the trace shifts along the dispersion by 1 to 3 px
      ([trace stability](prism_stability_1042.md)), so their wavelengths need one fitted offset
      per exposure before this calibration applies.
    - Box extraction with a fixed ±3-pixel width, no optimal weighting ({cite("horne1986")}), no aperture
      correction, no correction for contamination by fainter neighbours (the selection excludes only
      sources brighter than $m + 2.5$). In a slitless image all traces run parallel: a neighbour offset along the
      dispersion lays its spectrum on the same rows at shifted wavelengths, and one a few pixels across
      falls partly in the box or in the background bands. The local background removes such light only
      where it covers the bands as evenly as the box.
    - Gains are ground (TVAC) values; the flat field is skipped in these Level 2 files; the sensitivity
      curves are pre-flight.
    - Catalogue magnitudes are observed (not corrected for Galactic extinction), as are the spectra, so
      the comparison is consistent. The template type absorbs any reddening; no library is reddened.

    Fetch the libraries with `uv run python scripts/fetch_stellar_libraries.py` (IRTF from the IRTF web
    site, BT-Settl from the STScI reference atlases; about 3 GB; `src/roman_hack/refdata.tsv` records
    each file with its SHA-256), then rebuild with `uv run python scripts/build_prism_spectra.py`
    (needs the corrected model from `scripts/build_prism_correction_fpa.py`); the output is
    byte-identical between runs.

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
