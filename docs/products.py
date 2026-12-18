import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import roman_datamodels as rdm
    import yaml

    from roman_hack import flux_to_abmag, load_catalogue
    from roman_hack import spectra_plots as sp
    from roman_hack.paths import MAST_ROOT, PROJECT_ROOT
    from roman_hack.references import cite, reference_list

    BLUE, ORANGE, MUTED, GREY, INK = "#257de0", "#f47230", "#6b6b70", "#9a9aa0", "#1d1d1f"
    LIGHT_BLUE = "#9cc3ef"
    PRODUCTS = PROJECT_ROOT / "products" / "roman_disperser"
    DOWNLOADS = PROJECT_ROOT / "docs" / "data" / "roman_disperser"
    SETTINGS = ("pre-flight", "version 1", "version 2, time-averaged", "version 2, at the date")
    STYLE = {
        "pre-flight": {"color": GREY, "ls": ":"},
        "version 1": {"color": ORANGE, "ls": "--"},
        "version 2, time-averaged": {"color": LIGHT_BLUE, "ls": "-"},
        "version 2, at the date": {"color": BLUE, "ls": "-"},
    }
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.grid": True,
            "grid.color": "#e3e3e6",
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.8,
            "legend.frameon": False,
        }
    )
    return (
        BLUE,
        DOWNLOADS,
        GREY,
        LIGHT_BLUE,
        MAST_ROOT,
        MUTED,
        ORANGE,
        PRODUCTS,
        SETTINGS,
        STYLE,
        cite,
        flux_to_abmag,
        jnp,
        load_catalogue,
        mo,
        np,
        pl,
        plt,
        rdm,
        reference_list,
        sp,
        yaml,
    )


@app.cell(hide_code=True)
def _(PRODUCTS, SETTINGS, flux_to_abmag, load_catalogue, np, pl, sp, yaml):
    import datetime

    # every number quoted in the text comes from the saved products (scripts/build_prism_sensitivity_v2.py,
    # scripts/build_prism_correction_fpa.py)
    # trace model: total offset from the ground model and residual to the corrected model, per star
    trace_res = pl.read_parquet(PRODUCTS / "prism_residuals_1042.parquet")
    _ok_y = trace_res.filter(pl.col("dy").is_finite() & pl.col("res_red").is_finite())
    tnum = {
        "n": trace_res.height,
        "nexp": trace_res["exposure"].n_unique(),
        "dx_before": float(trace_res["dx"].abs().median()),
        "dy_before": float(_ok_y["dy"].abs().median()),
        "dx_max": float(trace_res["dx"].abs().max()),
        "dy_max": float(_ok_y["dy"].abs().max()),
        "dx_after": float(trace_res["res_dx"].abs().median()),
        "dy_after": float(_ok_y["res_red"].abs().median()),
    }

    # sensitivity model and its validation on the held-out stars
    with open(PRODUCTS / "prism_sensitivity_1042_v2.yaml") as _fh:
        v2_doc = yaml.safe_load(_fh)
    v2_prov = v2_doc["prism_sensitivity_model"]["provenance"]
    val = pl.read_parquet(PRODUCTS / "prism_sensitivity_v2_validation_1042.parquet").with_columns(
        dmag=pl.col("syn_F146") - pl.col("cat_F146")
    )
    vsum = {
        s: {
            "chi2": float(g["chi2nu"].median()),
            "dmag": float(g["dmag"].drop_nans().median()),
            "n": g.height,
        }
        for s in SETTINGS
        for g in [val.filter(pl.col("setting") == s)]
    }
    loo = pl.read_parquet(PRODUCTS / "prism_sensitivity_v2_test_1042.parquet")

    # 50 held-out stars spread over the colour range: binned data/template ratio per exposure, per setting
    lam = pl.read_parquet(PRODUCTS / "prism_sensitivity_v2_curves_1042.parquet")["wavelength"].to_numpy()
    edges = np.round(np.arange(0.85, 1.7201, 0.05), 3)
    _bins = [(lam >= a) & (lam < b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    _after = v2_doc["prism_sensitivity_ripple"]["ice_removals"][0]["mjd"]
    _pre = val.filter(pl.col("mjd") < _after)  # before the dryout: the blocks the per-detector model covers
    _cand = (
        _pre.filter(pl.col("setting") == "version 1")
        .group_by("id")
        .agg(pl.col("block").n_unique().alias("nblk"))
        .filter(pl.col("nblk") >= 5)
    )
    _colour = (
        load_catalogue("edfn", columns=["id", "flux_tot_F062", "flux_tot_F184"], lazy=True)
        .filter(pl.col("id").is_in(_cand["id"].implode()))
        .select("id", colour=flux_to_abmag(pl.col("flux_tot_F062")) - flux_to_abmag(pl.col("flux_tot_F184")))
        .collect()
    )
    _cand = _cand.join(_colour, on="id").filter(pl.col("colour").is_finite()).sort("colour", "id")
    n_candidates = _cand.height
    _pick = _cand[[sp.position_to_row(p, _cand.height) for p in range(sp.N_POSITIONS)]]
    stars = []
    for _c in _pick.iter_rows(named=True):
        _rec = {"id": _c["id"], "colour": _c["colour"], "binned": {}, "scatter": {}}
        for _s in SETTINGS:
            _g = _pre.filter((pl.col("setting") == _s) & (pl.col("id") == _c["id"])).sort("mjd")
            _r = np.array(_g["ratio"].to_list(), dtype=float)
            _rb = np.array(
                [[np.nanmedian(x[b]) if np.isfinite(x[b]).any() else np.nan for b in _bins] for x in _r]
            )
            _rb = _rb / np.nanmedian(_rb, axis=0)
            _rec["binned"][_s] = _rb
            _rec["scatter"][_s] = float(np.nanmedian(np.nanstd(_rb, axis=0)))
            if _s == "version 1":
                _rec["ratio_v1"] = _r
        _rec["mjd"] = _g["mjd"].to_numpy()
        _rec["exp_block"] = _g["block"].to_list()
        _rec["exp_sca"] = _g["sca"].to_list()
        _rec["scas"] = sorted(set(_g["sca"].to_list()))
        _rec["m146"] = float(_g["m146"][0])
        stars.append(_rec)
    snum = {s: float(np.median([st["scatter"][s] for st in stars])) for s in SETTINGS}
    snum["better"] = sum(st["scatter"]["version 2, at the date"] < st["scatter"]["version 1"] for st in stars)
    snum["nexp"] = int(np.median([st["mjd"].size for st in stars]))

    def _date(mjd):
        return (datetime.date(1858, 11, 17) + datetime.timedelta(days=float(mjd))).strftime("%-d %B %Y")

    _blk = [b["mjd"] for b in v2_doc["prism_sensitivity_ripple"]["blocks"]]
    dates = {
        "first": _date(min(_blk)),
        "last": _date(max(_blk)),
        "dryout": _date(_after),
        "span": (min(_blk), max(_blk)),
    }
    return dates, edges, lam, loo, n_candidates, snum, stars, tnum, trace_res, v2_prov, val, vsum


@app.cell(hide_code=True)
def _(cite, dates, mo, snum, tnum, v2_prov, vsum):
    _v1, _v2m, _v2t, _pf = (
        vsum["version 1"],
        vsum["version 2, time-averaged"],
        vsum["version 2, at the date"],
        vsum["pre-flight"],
    )
    _loo = v2_prov["leave_one_block_out"]
    mo.md(rf"""
    # Calibration products and how to use them

    /// admonition | BLUF / TL;DR
        type: abstract

    - **Three products, from the commissioning data of program 1042.** (1) A corrected prism trace model, a
      YAML file that `roman_disperser` reads in place of the ground model. (2) A prism sensitivity model that
      depends on the date of the exposure, "version 2" (`roman_hack.sensitivity.PrismSensitivity`).
      (3) Ready-made sensitivity folders that `roman_disperser` reads directly. If you extract with
      `roman_disperser`, use (1) and (3); with your own extraction, use (2). Section 1 lists the files.
    - **Traces land on the stars.** The ground model places the spectra a median {tnum["dx_before"]:.0f} pixels
      off across the dispersion and {tnum["dy_before"]:.0f} pixels along it (up to {tnum["dx_max"]:.0f} and
      {tnum["dy_max"]:.0f}). With the corrected model the median residual is {tnum["dx_after"]:.2f} and
      {tnum["dy_after"]:.2f} pixels ({tnum["n"]} stars, {tnum["nexp"]} exposures, 18 detectors).
    - **One sensitivity model, at any date.** $S_d(\lambda, t) = G\,K_0(\lambda)\,S_{{\mathrm{{pre}},d}}(\lambda)\,
      F_d(\lambda, t)$ for detector $d$ at wavelength $\lambda$ and date $t$: the pre-flight curve
      $S_{{\mathrm{{pre}},d}}$ times a flux scale $G$, a shape correction $K_0$ common to all detectors, and a
      ripple $F_d$ caused by ice on the detectors that drifts with time. Averaging this model over the
      program's exposures gives the time-averaged sensitivity, so the dated and time-averaged sensitivities
      are consistent by construction.
    - **The date matters.** On {_v2t["n"]} spectra of stars not used in the fit, the median reduced χ² of the
      best stellar template is {_pf["chi2"]:.2f} with the pre-flight sensitivity, {_v1["chi2"]:.2f} with
      version 1 (our earlier calibration, one time-averaged curve per detector), {_v2m["chi2"]:.2f} with the
      time-averaged model and {_v2t["chi2"]:.2f} with the model at the exposure's date. The time-averaged model
      matches version 1; the gain comes from using the model at the exposure's date. The flux scale moves from
      {_pf["dmag"]:+.3f} mag to {_v2t["dmag"]:+.3f} mag against the catalogue F146.
    - **Applied to 50 stars.** For 50 held-out stars from blue to red, the scatter of a star's spectrum between
      its exposures drops from {100 * snum["version 1"]:.2f} % (version 1) to
      {100 * snum["version 2, at the date"]:.2f} % (model at the date); it drops for {snum["better"]} of the 50.
    - **Limits.** Before the dryout of {dates["dryout"]} (a warm-up of several telescope components to remove
      part of the ice, {cite("stsci2026b")}),
      the model predicts the ripple of an observing block it has not seen to
      {100 * _loo["median_rms_per_detector"]:.1f} % rms per detector, where noise alone gives
      {100 * _loo["median_noise_floor"]:.1f} %. After the dryout only one observing block constrains the
      ripple. The ripple's zero point is a convention that leaves the sensitivity nearly unchanged
      (Section 3.1). Dates outside the program are extrapolations.
    ///

    New to the instrument? The [Roman WFI overview](roman_wfi.md) explains the prism, traces, detectors and
    the Level 2 files used here (the instrument: {cite("spergel2015")}, {cite("rdox_wfi_description")}; its
    H4RG-10 detectors: {cite("mosby2020")}; the prism and its ground characterisation: {cite("bray2024")}).
    The [results recap](recap.md) tells how each product was found.
    """)


@app.cell(hide_code=True)
def _(DOWNLOADS, cite, mo):
    _dl = "data/roman_disperser"
    _rows = [
        (
            "Roman_prism_OpticalModel_v0.8_fpacorr.yaml",
            "corrected prism trace model, all 18 detectors",
            "`roman_disperser`: `optical_model_path=`; `roman_hack.prism.PrismTrace.from_model(sca, model_file=)`",
            "analysis/prism_trace_correction_fpa.md",
        ),
        (
            "prism_sensitivity_1042_v2.yaml",
            "sensitivity model version 2: $K_0$, $G$, aperture fractions, ripple per block and detector",
            "`roman_hack.sensitivity.PrismSensitivity.read`",
            "analysis/prism_ripple_1042.md",
        ),
        (
            "sensitivities-prism-v2-1042.tar.gz",
            "sensitivity folders for `roman_disperser`: `mean/` (time-averaged) and one per observing block, "
            "each with its `sensitivity_map.yaml`",
            "`roman_disperser`: `sensitivity_dir=`",
            "analysis/prism_ripple_1042.md",
        ),
    ]
    _missing = [f for f, *_ in _rows if not (DOWNLOADS / f).exists()]
    assert not _missing, _missing
    _table = "\n    ".join(f"| [`{f}`]({_dl}/{f}) | {w} | {u} | [page]({p}) |" for f, w, u, p in _rows)
    mo.md(rf"""
    ## 1. What is delivered

    | File | What it is | Load with | How it was made |
    |---|---|---|---|
    {_table}

    Version 1 of the sensitivity (a time-averaged file set and a per-block file set, built separately) stays on
    its pages for checks; version 2 replaces it for use. In version 1 the shape and the ripple were fitted one
    after the other, and its per-block files did not average to its time-averaged files (by up to 1 % rms on
    some detectors).

    For a date without a ready folder, write one with `PrismSensitivity.write_disperser_dir(folder, mjd=...)`,
    where `mjd` is the exposure's start time as a Modified Julian Date (Section 3.2). The package itself is the
    `src/roman_hack` folder of this repository; its core needs only numpy, astropy, polars, pyyaml and scipy:

    ```bash
    pip install "roman-hack @ <path or URL of this repository>"            # products only
    pip install "roman-hack[prism,plots] @ <path or URL of this repository>"  # traces (JAX, roman_disperser), figures
    ```

    Data files (the pre-flight reference files of `roman_disperser_data`: the prism sensitivities,
    {cite("romangrspit2026")}, and the optical model, {cite("romangrspit2026b")}; downloaded on first use and
    checked against their SHA-256) go to
    `$ROMAN_HACK_DATA` if set, to `data/` in a checkout, and to `~/.cache/roman_hack` otherwise.
    """)


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 2. Trace model

    The trace is the curve a star's spectrum draws on the detector; the optical model predicts it from the
    star's position, and the slitless extraction follows it ({cite("kummel2009")}). The prism and its
    dispersion were characterised on the ground before launch ({cite("bray2024")}; {cite("rdox_prism")}). The
    ground (pre-flight) model ({cite("romangrspit2026b")}), evaluated with `roman_disperser`
    ({cite("padmanabhan2026")}), places the spectra tens to hundreds of pixels from where they fall in flight. The corrected model changes only the coefficients of the model's
    focal-plane maps, so every code that reads the ground model reads it too.
    """)


@app.cell
def _(DOWNLOADS):
    from roman_hack import prism  # needs the [prism] extra (JAX, roman_disperser)

    # DOWNLOADS: the folder holding the files of Section 1 (on this site, docs/data/roman_disperser)
    MODEL = DOWNLOADS / "Roman_prism_OpticalModel_v0.8_fpacorr.yaml"

    # the ground model (downloaded on first use) and the corrected one, for detector 1
    trace0 = prism.PrismTrace.from_model(sca=1)
    trace_new = prism.PrismTrace.from_model(sca=1, model_file=MODEL)

    # in roman_disperser itself, pass the corrected model as the optical model:
    # from roman_disperser import pipeline
    # pipeline.resolve_paths(optical_model_path=MODEL, element="prism", ...)
    return prism, trace0, trace_new


@app.cell(hide_code=True)
def _(MAST_ROOT, flux_to_abmag, load_catalogue, pl, prism, rdm):
    # the first exposure of program 1042, detector 1, and isolated catalogue stars on it
    _file = MAST_ROOT / "1042/L2/r0104201001001001001_0001_wfi01_prism_cal.asdf"
    _exposure = rdm.open(str(_file))
    image, _sky = prism.prepare_image(_exposure.data, _exposure.dq)
    _cols = ["id", "ra", "dec", "is_star", "flag_saturated", "flux_nat_tot_0p5_F146", "flux_tot_F146"]
    _sources = prism.project_catalogue(
        load_catalogue("edfn", columns=_cols, lazy=True), _exposure.meta.wcs
    ).with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")),
        mtot=flux_to_abmag(pl.col("flux_tot_F146")),
    )
    six = list(prism.isolated_stars(_sources).head(6).iter_rows(named=True))
    return image, six


@app.cell(hide_code=True)
def _(image, jnp, np, plt):
    _marks = np.array([0.75, 0.9, 1.0, 1.2, 1.4, 1.6, 1.85])

    def cutouts(trace, rows, title):
        """Show 2×3 cutouts of ``image`` around ``rows`` with the trace of ``trace`` overlaid."""
        fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
        for ax, r in zip(axs.flat, rows, strict=False):
            xt, yt = (np.asarray(v) for v in trace(r["x"], r["y"], jnp.asarray(_marks)))
            xc, yc, hw = int(r["x"]), int(r["y"]), 150
            sub = image[yc - hw : yc + hw, xc - hw : xc + hw]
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
            for xx, yy, lam_mark in zip(xt, yt, _marks, strict=True):
                ax.annotate(
                    f"{lam_mark:.2f}",
                    (xx, yy),
                    fontsize=6,
                    color="#d62728",
                    xytext=(4, 0),
                    textcoords="offset points",
                )
            ax.set_xlim(xc - hw, xc + hw)
            ax.set_ylim(yc - hw, yc + hw)
            ax.set_title(f"F146 = {r['m146']:.1f} at ({r['x']:.0f}, {r['y']:.0f})", fontsize=9)
            ax.grid(False)
        fig.suptitle(title, x=0.02, ha="left", fontsize=11)
        fig.tight_layout()
        return fig

    return (cutouts,)


@app.cell
def _(cutouts, six, trace0):
    cutouts(trace0, six, "ground model, no correction")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 1.** Six isolated stars on detector 1 (first exposure of program 1042), 300 × 300 pixel cutouts.
    Green cross: the star's position in the catalogue; red: the trace predicted by the ground model, with
    wavelengths in µm. The spectra (vertical streaks) are tens of pixels away from the prediction.
    """)


@app.cell
def _(cutouts, six, trace_new):
    cutouts(trace_new, six, "corrected model (Roman_prism_OpticalModel_v0.8_fpacorr.yaml)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 2.** The same stars with the corrected model: the predicted traces now run along the spectra,
    with the 0.75 µm mark near their blue end and the 1.85 µm mark at the sharp red cut-off.
    """)


@app.cell(hide_code=True)
def _(BLUE, ORANGE, np, pl, plt, tnum, trace_res):
    _per = (
        trace_res.group_by("sca")
        .agg(
            pl.col("dx").abs().median().alias("dx_b"),
            pl.col("dy").abs().drop_nans().median().alias("dy_b"),
            pl.col("res_dx").abs().median().alias("dx_a"),
            pl.col("res_red").abs().drop_nans().median().alias("dy_a"),
            pl.len().alias("n"),
        )
        .sort("sca")
    )
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for _ax, (_b, _a, _t) in zip(
        _axs,
        (("dx_b", "dx_a", "across the dispersion"), ("dy_b", "dy_a", "along the dispersion")),
        strict=True,
    ):
        _s = _per["sca"].to_numpy()
        _ax.plot(_s, _per[_b], "o", color=ORANGE, ms=7, label="ground model: offset")
        _ax.plot(_s, _per[_a], "o", color=BLUE, ms=7, label="corrected model: residual")
        _ax.set_yscale("log")
        _ax.set_xticks(np.arange(1, 19))
        _ax.set_xlabel("detector")
        _ax.set_title(_t, fontsize=10, loc="left")
    _axs[0].set_ylabel("median |offset| per detector (pixels)")
    _axs[0].legend(loc="center left", fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo, tnum):
    mo.md(rf"""
    **Figure 3.** Trace position against the stars, per detector: median distance between the predicted
    and the measured trace with the ground model (orange) and with the corrected model (blue), across the
    dispersion (left) and along it (right; the measured position is that of the red cut-off near 1.85 µm),
    logarithmic scale. {tnum["n"]} stars in
    {tnum["nexp"]} exposures. Along the dispersion each exposure also has its own small offset (about a pixel,
    [trace stability](analysis/prism_stability_1042.md)); measure it on the red cut-off of bright stars in each
    exposure (`roman_hack.prism.red_edge_offset`).
    """)


@app.cell(hide_code=True)
def _(cite, dates, mo, v2_prov):
    mo.md(rf"""
    ## 3. Sensitivity model

    The sensitivity $S$ converts a flux density into the count rate of a spectrum: a detector row collects
    $S\,f_\lambda\,|\mathrm{{d}}\lambda/\mathrm{{d}}y|$ electrons per second, with $S$ in
    (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹), the convention of the slitless extraction software aXe
    ({cite("kummel2009")}). We assume the same unit for the pre-flight files ({cite("romangrspit2026")}), whose
    tables carry no unit keywords. In the commissioning
    spectra of
    program 1042 the pre-flight curve $S_\mathrm{{pre}}$ is off in three ways ([empirical calibration](analysis/prism_calibration_1042.md)):
    a flux scale off by a few per cent, a shape error of a few per cent that is the same on every detector, and
    a ripple of 1 to 2 % amplitude whose phase drifts within days. The ripple comes from a thin film of ice on
    the detectors: water ice builds up on the cold focal plane and decontaminations, which warm it, remove it
    for a while ({cite("stsci2026b")}); program 1042 was designed to monitor it ({cite("stsci2026a")}). The
    detectors carry an antireflection coating, a thin-film interference filter
    ({cite("mosby2020", "Section 2.2")}), and the ice adds one more layer to it ({cite("terry2026", "Section 4.2")}).
    Light reflected at the interfaces interferes, so the fraction transmitted oscillates with $1/\lambda$
    ({cite("bornwolf1999", "Section 1.6.4")}). Ice fringes of the same origin appear in the flat fields of
    Euclid's near-infrared instrument ({cite("euclid2026", "Sections 5.5.2 and 6.4")}). From {dates["dryout"]}
    a dryout, a longer warm-up of several telescope components, removed part of the ice from the instrument
    enclosure ({cite("stsci2026b")}), and the ripple changed (the [ripple page](analysis/prism_ripple_1042.md)
    explains it). Version 2 describes the three together:

    $$S_d(\lambda, t) = G\,K_0(\lambda)\,S_{{\mathrm{{pre}},d}}(\lambda)\,F_d(\lambda, t),$$

    - $G$: grey factor, the flux scale, fitted to the F146 magnitudes (AB, {cite("okegunn1983")}) of the
      [roman-comm-cat](datasets/roman_comm_cat.md) catalogue through the pre-flight F146 bandpass of each
      detector ({cite("roman_effarea_v8")}). $G$ is only as absolute as that catalogue: the imaging throughput
      itself drifts by a few per cent over about a month because of the same ice ({cite("stsci2026b")});
    - $K_0$: shape correction, the same on all detectors, mean 1 over 1.0 to 1.6 µm;
    - $F_d = R/\langle R \rangle_{{1.0-1.6\,\mu m}}$, $R = 1 + A_d(t) \cos(2\pi D/\lambda + \phi_d(t))$:
      the ripple of detector $d$, with path difference $D$ (µm), amplitude and phase interpolated between
      observing blocks (groups of exposures taken together), and per detector an amplitude scale, a phase
      offset and a phase drift;
    - $f_{{\mathrm{{ap}},d}}(\lambda)$ (aperture fraction, a separate term, written $A_d$ on the
      [calibration page](analysis/prism_calibration_1042.md)): the share of a star's light within ±10 pixels of
      the trace that falls inside a ±3-pixel extraction box, measured as a curve of growth of the box width
      ({cite("stetson1990")}).

    $K_0$ and the ripples are fitted together on half of the stars observed in several exposures (the training
    half; the other half
    is kept for the tests below): each training spectrum is divided by the ripple of its detector at its date
    before $K_0$ is taken as the median. The time-averaged sensitivity of a detector is
    $G\,K_0\,S_{{\mathrm{{pre}},d}}\,\bar F_d$ with $\bar F_d$ the average of $F_d$ over the program's
    exposures.

    ### 3.1 The zero point of the ripple

    A ripple that is the same in every exposure could sit in $K_0$ or in $F_d$: these data cannot tell the two
    apart, and an unconstrained fit wanders between them. The model fixes it: $K_0$ has the same ripple content
    as the time-averaged shape of version 1, so the ripple averages to near zero over the training spectra
    (residual {100 * v2_prov["ripple_mean_over_training_1_to_1p6um"]["rms"]:.2f} % rms). $K_0$ then
    differs from version 1's $K$ by at most {100 * v2_prov["K0_minus_K_v1_max"]:.2f} %. An exposure without ice
    would set the absolute level.

    For a user the choice matters little: it moves a fixed pattern between $K_0$ and $F_d$, and their product,
    the sensitivity at a date the data cover, barely changes. A fit without the convention, which drifted,
    gave median reduced χ² on the held-out stars within 0.02 of the values below. Only $K_0$ or $F_d$ taken
    alone depend on it.

    ### 3.2 Using the model

    `model.factor(wavelength, sca, mjd)` returns the number to divide by when a spectrum was extracted in a
    ±3-pixel box and calibrated with the pre-flight sensitivity; leave out `mjd` for the time-averaged
    correction, and `model.apply` does the division. With `aperture=False` the correction applies to the light
    within ±10 pixels of the trace; for another box width, use `aperture=False` and divide by the enclosed
    fraction of that box. `mjd` is the exposure's start time as a Modified Julian Date.
    """)


@app.cell
def _(DOWNLOADS):
    import tempfile
    from pathlib import Path

    import numpy
    from roman_disperser import pipeline  # only to read the folder back, as the disperser does

    from roman_hack.sensitivity import PrismSensitivity  # core install, no extras needed

    # DOWNLOADS: the folder holding the files of Section 1
    model = PrismSensitivity.read(DOWNLOADS / "prism_sensitivity_1042_v2.yaml")

    # correction of a flux extracted with the pre-flight sensitivity in a ±3-pixel box, detector 7,
    # at a date (MJD) or time-averaged (mjd=None); divide the flux by it, or call model.apply
    wl = numpy.linspace(0.85, 1.7, 5)  # µm
    at_date = model.factor(wl, sca=7, mjd=61350.0)
    averaged = model.factor(wl, sca=7)

    # a sensitivity folder for roman_disperser, at that date
    folder = model.write_disperser_dir(Path(tempfile.mkdtemp()) / "sens_61350", mjd=61350.0)
    sens = pipeline.load_sensitivities(folder, 7, numpy.linspace(0.75, 1.85, 200), ("1",))["1"]

    {
        "correction at MJD 61350": at_date.round(4).tolist(),
        "time-averaged correction": averaged.round(4).tolist(),
        "folder": sorted(p.name for p in folder.iterdir())[:3] + ["..."],
        "roman_disperser sensitivity, detector 7": f"{sens.size} values, max {sens.max():.3e}",
    }
    return (model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `model.curve(sca, mjd)` returns the sensitivity itself on the pre-flight wavelength grid with its
    uncertainty. Outside the range where $K_0$ is measured (0.82 to 1.75 µm) the shape is held at its edge
    value and the uncertainty includes the whole correction there.

    ### 3.3 The model terms and two tests

    Figure 4 shows the sensitivity itself and how it changes from the pre-flight curve; Figure 5 shows the two
    wavelength-dependent terms it is made of. Figure 6 tests whether the ripple of a block can be predicted
    from the other blocks; Figure 7 tests the whole sensitivity on stars not used in the fit.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pick a detector:
    """)


@app.cell
def _(mo):
    sens_pick = mo.ui.slider(start=1, stop=18, step=1, value=7, label="detector", full_width=True)
    sens_pick
    return (sens_pick,)


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, ORANGE, PRODUCTS, model, np, plt, sens_pick):
    from matplotlib.colors import Normalize as _Norm

    from roman_hack.calibration import EmpiricalCalibration
    from roman_hack.disperser_data import load_sensitivity

    _d = sens_pick.value
    _pre = load_sensitivity(_d, normalise=False)
    _w, _s0 = _pre
    _band = (_w > 0.76) & (_w < 1.84) & (_s0 > 0)
    _w, _s0 = _w[_band], _s0[_band]
    _, _sm, _em = model.curve(_d, None, (_w, _s0))
    _v1 = EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    _k1 = _v1.grey * np.interp(_w, _v1.wavelength, _v1.shape)  # version 1, held at its edges like version 2
    _scale = 1e16
    _rip = model.ripple
    _cn = _Norm(float(_rip.mjd.min()), float(_rip.mjd.max()))
    _cm = plt.get_cmap("viridis")
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 4.2))
    _ax = _axs[0]
    _ax.plot(_w, _s0 / _scale, color=GREY, ls=":", lw=2, label="pre-flight")
    _ax.fill_between(_w, (_sm - _em) / _scale, (_sm + _em) / _scale, color=BLUE, alpha=0.25, lw=0)
    _ax.plot(_w, _sm / _scale, color=BLUE, lw=1.8, label="version 2, time-averaged (± uncertainty)")
    _ax.set_xlabel("wavelength (µm)")
    _ax.set_ylabel(r"$S_d$ ($10^{16}$ e$^-$ cm$^2$ erg$^{-1}$)")
    _ax.legend(fontsize=8, loc="lower center")
    _ax.set_title(f"(a) detector {_d}: sensitivity", fontsize=10, loc="left")
    _ax = _axs[1]
    for _t in _rip.mjd:
        _, _st, _ = model.curve(_d, float(_t), (_w, _s0))
        _ax.plot(_w, _st / _s0, color=_cm(_cn(_t)), lw=0.9)
    _ax.fill_between(_w, (_sm - _em) / _s0, (_sm + _em) / _s0, color=BLUE, alpha=0.25, lw=0)
    _ax.plot(_w, _sm / _s0, color=BLUE, lw=2.2, label="version 2, time-averaged")
    _ax.plot(_w, _k1, color=ORANGE, ls="--", lw=1.6, label="version 1 ($G\\,K$)")
    _ax.axhline(1, color=GREY, lw=0.8)
    _ax.plot([], [], color=_cm(0.5), lw=0.9, label="version 2 at each observing block")
    _ax.set_xlabel("wavelength (µm)")
    _ax.set_ylabel("sensitivity / pre-flight")
    _ax.legend(fontsize=8, loc="lower center")
    _ax.set_title("(b) change from the pre-flight curve", fontsize=10, loc="left")
    _cb = _fig.colorbar(plt.cm.ScalarMappable(norm=_cn, cmap=_cm), ax=_ax, pad=0.01)
    _cb.set_label("MJD of the observing block", color=MUTED)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo, model):
    _g = model.grey
    mo.md(rf"""
    **Figure 4.** The sensitivity of one detector (choose it with the slider), in the unit of the pre-flight
    files. (a) Pre-flight curve and version 2 averaged over the program's exposures, with its 1σ uncertainty
    (band). (b) The same divided by the pre-flight curve: the level is raised by $G$ = {_g:.3f} (the pre-flight
    curve makes spectra about {100 * (1 - 1 / _g):.0f} % too bright), the shape changes by a few per cent
    ($K_0$), and at each observing block the ripple of that date (colour) moves the curve by 1 to 2 % around
    the average. Version 1 (orange) has no ripple. Outside 0.82 to 1.75 µm the shape is held at its edge value
    and the uncertainty grows to include the whole correction.
    """)


@app.cell(hide_code=True)
def _(BLUE, GREY, MUTED, ORANGE, PRODUCTS, model, np, pl, plt):
    from matplotlib.colors import Normalize

    _c = pl.read_parquet(PRODUCTS / "prism_sensitivity_v2_curves_1042.parquet")
    _w = _c["wavelength"].to_numpy()
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax = _axs[0]
    _k0, _sig = _c["K0"].to_numpy(), _c["K0_sigma"].to_numpy()
    _ax.fill_between(_w, _k0 - _sig, _k0 + _sig, color=BLUE, alpha=0.25, lw=0)
    _ax.plot(_w, _k0, color=BLUE, label="$K_0$ (version 2)")
    _ax.plot(_w, _c["K_v1"], color=ORANGE, ls="--", label="$K$ (version 1)")
    _ax.axhline(1, color=GREY, lw=0.8)
    _ax.set_xlabel("wavelength (µm)")
    _ax.set_ylabel("shape correction")
    _ax.legend(fontsize=8)
    _ax.set_title("(a) shape correction", fontsize=10, loc="left")

    _ax = _axs[1]
    _sca = 7
    _wl = np.linspace(0.82, 1.75, 600)
    _rip = model.ripple
    _norm = Normalize(float(_rip.mjd.min()), float(_rip.mjd.max()))
    _cm = plt.get_cmap("viridis")
    for _t in _rip.mjd:
        _ax.plot(_wl, 100 * (model.ripple_factor(_wl, _sca, float(_t)) - 1), color=_cm(_norm(_t)), lw=1.1)
    _ax.plot(_wl, 100 * (model.ripple_factor(_wl, _sca) - 1), color="k", lw=2, label="time average")
    _sm = plt.cm.ScalarMappable(norm=_norm, cmap=_cm)
    _cb = _fig.colorbar(_sm, ax=_ax, pad=0.01)
    _cb.set_label("MJD of the observing block", color=MUTED)
    _ax.set_xlabel("wavelength (µm)")
    _ax.set_ylabel(r"$F_d - 1$ (%)")
    _ax.legend(fontsize=8, loc="lower right")
    _ax.set_title(f"(b) ripple of detector {_sca}, at each observing block", fontsize=10, loc="left")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    **Figure 5.** The two wavelength-dependent terms. (a) Shape correction $K_0$ with its statistical
    uncertainty (band: scatter over 200 bootstrap resamplings of the training stars, {cite("efron1979")}), and version 1's $K$: they agree to 0.1 % by the convention of Section 3.1.
    (b) Ripple factor $F_d$ of detector 7 at the mean date of each observing block (colour), and its average
    over the program's exposures (black), which enters the time-averaged sensitivity. Before the dryout the
    crests move to longer wavelengths from block to block; the last block, after the dryout, starts again from
    a different phase.
    """)


@app.cell(hide_code=True)
def _(BLUE, GREY, LIGHT_BLUE, ORANGE, loo, np, pl, plt):
    _per = (
        loo.group_by("sca")
        .agg(pl.col("rms_K", "rms_common", "rms_drift", "noise_floor").median())
        .sort("sca")
    )
    _fig, _ax = plt.subplots(figsize=(11, 3.6))
    _s = _per["sca"].to_numpy()
    for _col, _lab, _c, _m in (
        ("rms_K", "no ripple (time-averaged shape only)", ORANGE, "o"),
        ("rms_common", "common ripple", LIGHT_BLUE, "s"),
        ("rms_drift", "per-detector ripple (version 2)", BLUE, "D"),
    ):
        _ax.plot(_s, 100 * _per[_col], _m, color=_c, ms=7, label=_lab, ls="none")
    _ax.plot(_s, 100 * _per["noise_floor"], "_", color=GREY, ms=16, mew=2, label="noise floor")
    _ax.set_xticks(np.arange(1, 19))
    _ax.set_xlabel("detector")
    _ax.set_ylabel("rms departure (%)")
    _ax.set_ylim(0, None)
    _ax.legend(fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(cite, loo, mo, v2_prov):
    _g = v2_prov["leave_one_block_out"]
    mo.md(rf"""
    **Figure 6.** Can the ripple of a block be predicted without seeing it? For each detector and block, three
    models built from the other blocks only are compared with the measured shape of that block: no ripple
    (orange), one ripple shared by all detectors (light blue, the "common ripple") and the per-detector ripple
    of version 2 (blue). This is leave-one-out cross-validation over the blocks
    ({cite("hastie2009", "Section 7.10")}) (median rms
    departure over 0.85 to 1.72 µm per detector; {loo.height} detector-block pairs before the dryout). Median
    over all pairs: {100 * _g["median_rms_K"]:.2f} % without a ripple, {100 * _g["median_rms_common"]:.2f} %
    with the common ripple, {100 * _g["median_rms_per_detector"]:.2f} % with the per-detector ripple, against a
    noise floor of {100 * _g["median_noise_floor"]:.2f} % (the scatter between two halves of the stars). The
    per-detector ripple closes
    {100 * (_g["median_rms_K"] - _g["median_rms_per_detector"]) / (_g["median_rms_K"] - _g["median_noise_floor"]):.0f} %
    of the gap between no ripple and the noise floor.
    """)


@app.cell(hide_code=True)
def _(GREY, SETTINGS, STYLE, np, pl, plt, val):
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 3.9))
    _ax = _axs[0]
    for _s in SETTINGS:
        _x = np.sort(val.filter(pl.col("setting") == _s)["chi2nu"].drop_nans().to_numpy())
        _ax.plot(_x, np.arange(1, _x.size + 1) / _x.size, label=_s, **STYLE[_s])
    _ax.set_xlim(0.3, 2.5)
    _ax.set_xlabel(r"reduced $\chi^2$ of the best stellar template")
    _ax.set_ylabel("fraction of held-out spectra")
    _ax.legend(fontsize=8, loc="lower right")
    _ax.set_title("(a) template fits", fontsize=10, loc="left")
    _ax = _axs[1]
    _b = np.linspace(-0.25, 0.2, 61)
    for _s in ("pre-flight", "version 2, at the date"):
        _d = val.filter(pl.col("setting") == _s)["dmag"].drop_nans().to_numpy()
        _ax.hist(_d, bins=_b, histtype="step", lw=1.8, color=STYLE[_s]["color"], label=_s)
    _ax.axvline(0, color=GREY, lw=0.8)
    _ax.set_xlabel("synthetic − catalogue F146 (mag)")
    _ax.set_ylabel("spectra")
    _ax.legend(fontsize=8)
    _ax.set_title("(b) flux scale", fontsize=10, loc="left")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(cite, mo, vsum):
    _rows = "\n    ".join(f"| {s} | {v['chi2']:.3f} | {v['dmag']:+.4f} | {v['n']} |" for s, v in vsum.items())
    mo.md(rf"""
    **Figure 7.** Validation on the held-out half of the stars, all 18 detectors, all exposures (a hold-out test,
    {cite("hastie2009", "Section 7.2")}). Every spectrum
    is divided by the correction of each of the four calibrations (settings) and fitted again with the IRTF
    stellar templates ({cite("rayner2009")}). (a) Cumulative
    distribution of the reduced χ² of the best template. (b) Synthetic F146 magnitude (AB) of the fitted
    template, through the pre-flight F146 bandpass of the detector ({cite("roman_effarea_v8")}), minus the
    catalogue magnitude.

    | Setting | median reduced χ² | median synthetic − catalogue F146 (mag) | spectra |
    |---|---|---|---|
    {_rows}

    Values below 1 suggest the pipeline uncertainties are somewhat too large; we compare the settings with each
    other, not with 1. The time-averaged model does as well as version 1, as it should: both describe the
    program on average.
    The model at the exposure's date is what improves the fits.
    """)


@app.cell(hide_code=True)
def _(mo, n_candidates, snum):
    mo.md(rf"""
    ## 4. Fifty stars

    Fifty held-out stars observed in at least five of the eight blocks before the dryout (out of
    {n_candidates} such stars), spread evenly in catalogue colour F062 − F184 from blue to red, as on the
    [spectra explorer](analysis/prism_spectra_explorer.md); median {snum["nexp"]} exposures per star. For each
    exposure the ratio of the calibrated spectrum to its fitted template is binned in 0.05 µm steps and divided
    by the star's median ratio: what remains is how the star's spectrum changes from one exposure to the next.
    A time-averaged sensitivity cannot remove that change; a sensitivity at the exposure's date can.
    """)


@app.cell(hide_code=True)
def _(SETTINGS, STYLE, np, plt, stars):
    _fig, _ax = plt.subplots(figsize=(11, 3.8))
    _col = np.array([s["colour"] for s in stars])
    _mk = {
        "pre-flight": "o",
        "version 1": "s",
        "version 2, time-averaged": "^",
        "version 2, at the date": "D",
    }
    for _s in SETTINGS:
        _y = 100 * np.array([s["scatter"][_s] for s in stars])
        _ax.plot(_col, _y, _mk[_s], color=STYLE[_s]["color"], ms=6, ls="none", label=_s)
    for _c, _a, _b in zip(
        _col,
        [s["scatter"]["version 1"] for s in stars],
        [s["scatter"]["version 2, at the date"] for s in stars],
        strict=True,
    ):
        _ax.plot([_c, _c], [100 * _a, 100 * _b], color="#c8c8cc", lw=0.8, zorder=0)
    _ax.set_xlabel("catalogue colour F062 − F184 (mag)")
    _ax.set_ylabel("scatter between exposures (%)")
    _ax.set_ylim(0, None)
    _ax.legend(fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo, snum):
    mo.md(rf"""
    **Figure 8.** Scatter of each star's spectrum between its exposures (median over wavelength of the standard
    deviation of the binned ratio), for the four calibrations; grey lines join version 1 and the model at the
    date. Medians: {100 * snum["pre-flight"]:.2f} % (pre-flight), {100 * snum["version 1"]:.2f} % (version 1),
    {100 * snum["version 2, time-averaged"]:.2f} % (time-averaged), {100 * snum["version 2, at the date"]:.2f} %
    (at the date); lower with the model at the date than with version 1 for {snum["better"]} of the 50 stars.
    Part of what remains is photon noise, which is larger for faint stars (Figure 9 gives each star's F146).

    Pick a star (1 is the bluest, 50 the reddest; it opens on star 42, a bright star):
    """)


@app.cell
def _(mo):
    star_pick = mo.ui.slider(start=1, stop=50, step=1, value=42, label="star", full_width=True)
    star_pick
    return (star_pick,)


@app.cell(hide_code=True)
def _(MUTED, dates, edges, lam, model, np, plt, star_pick, stars):
    from matplotlib.colors import Normalize as _Normalize

    _st = stars[min(star_pick.value, len(stars)) - 1]
    _mid = 0.5 * (edges[:-1] + edges[1:])
    _bins = [(lam >= a) & (lam < b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    _t = _st["mjd"]
    _cn = _Normalize(*dates["span"])
    _cm = plt.get_cmap("viridis")
    _fig, _ax = plt.subplots(2, 2, figsize=(11, 8.6), gridspec_kw={"height_ratios": (1, 1.35)})

    # top: every exposure, calibrated with version 1, coloured by date
    _band = (lam > 0.85) & (lam < 1.72)
    _r1 = _st["ratio_v1"]
    _ok = _band & np.isfinite(_r1).all(axis=0)
    _f = _r1 / np.nanmean(_r1[:, _ok & (lam > 1.0) & (lam < 1.6)], axis=1, keepdims=True)
    _med = np.median(_f[:, _ok], axis=0)
    for _k, _tt in enumerate(_t):
        _c = _cm(_cn(_tt))
        _ax[0, 0].plot(lam[_ok], _f[_k][_ok], color=_c, lw=0.8, alpha=0.85)
        _ax[0, 1].plot(_mid, 100 * (_st["binned"]["version 1"][_k] - 1), color=_c, lw=1.0, alpha=0.9)
    _ax[0, 0].plot(lam[_ok], _med, color="#2b2b2f", lw=1.2, ls="--", label="median")
    _ax[0, 0].legend(fontsize=7.5, loc="upper right")
    _ax[0, 0].set(xlabel="wavelength (µm)", ylabel="data / template, mean 1 over 1.0–1.6 µm")
    _ax[0, 0].set_title("(a) each exposure, calibrated with version 1", fontsize=9.5, loc="left")
    _ax[0, 1].axhline(0, color=MUTED, lw=0.8)
    _ax[0, 1].set(xlabel="wavelength (µm)", ylabel="exposure / star median − 1 (%)")
    _ax[0, 1].set_title("(b) each exposure relative to the median (0.05 µm bins)", fontsize=9.5, loc="left")
    _fig.colorbar(
        plt.cm.ScalarMappable(norm=_cn, cmap=_cm), ax=_ax[0, 1], label="MJD of the exposure", pad=0.02
    )

    # bottom: per observing block; (c) version 1 with the model's ripple dashed, (d) model at the date
    _fd = np.array([model.ripple_factor(lam, s, float(tt)) for s, tt in zip(_st["exp_sca"], _t, strict=True)])
    _fdb = np.array([[np.mean(x[b]) for b in _bins] for x in _fd])
    _fdb = _fdb / np.median(_fdb, axis=0)
    _blocks = list(dict.fromkeys(_st["exp_block"]))
    _bt = {b: float(np.mean(_t[np.array(_st["exp_block"]) == b])) for b in _blocks}
    _blocks.sort(key=_bt.get)
    _step = 0.04
    _eb = np.array(_st["exp_block"])
    for _i, _b in enumerate(_blocks):
        _off = -_step * _i
        _sel = _eb == _b
        _c = _cm(_cn(_bt[_b]))
        for _a in _ax[1]:
            _a.axhline(1 + _off, color="#d0d0d4", lw=0.6)
            _a.text(0.69, 1 + _off, f"MJD {_bt[_b]:.0f}", va="center", fontsize=7.5, color=MUTED)
        _v1 = np.nanmean(_st["binned"]["version 1"][_sel], axis=0)
        _v2 = np.nanmean(_st["binned"]["version 2, at the date"][_sel], axis=0)
        _ax[1, 0].plot(_mid, _v1 + _off, "-o", color=_c, ms=3, lw=1.4)
        _ax[1, 0].plot(_mid, _fdb[_sel].mean(axis=0) + _off, "--", color="#2b2b2f", lw=1.0)
        _ax[1, 1].plot(_mid, _v2 + _off, "-o", color=_c, ms=3, lw=1.4)
        for _a, _v in ((_ax[1, 0], _v1), (_ax[1, 1], _v2)):
            _rms = np.sqrt(np.nanmean((_v - 1) ** 2))
            _a.text(1.735, 1 + _off, f"{100 * _rms:.1f} %", va="center", fontsize=7.5, color=MUTED)
    _ax[1, 0].set_title(
        "(c) block / star's median, version 1; dashed: model ripple", fontsize=9.5, loc="left"
    )
    _ax[1, 1].set_title("(d) block / star's median, model at the date", fontsize=9.5, loc="left")
    for _a in _ax[1]:
        _a.set(
            xlim=(0.68, 1.79),
            ylim=(1 - _step * (len(_blocks) - 1) - 0.07, 1 + 0.06),
            yticks=[],
            xlabel="wavelength (µm)",
        )
    _fig.suptitle(
        f"star {star_pick.value}: {_st['id']}, detector{'s' if len(_st['scas']) > 1 else ''} "
        f"{', '.join(map(str, _st['scas']))}, F146 {_st['m146']:.1f}, F062 − F184 = {_st['colour']:.2f}, "
        f"{_t.size} spectra\nscatter between exposures {100 * _st['scatter']['version 1']:.2f} % with version 1 → "
        f"{100 * _st['scatter']['version 2, at the date']:.2f} % with the model at the date",
        fontsize=9,
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Figure 9.** One star, every exposure before the dryout (colour: date), in the layout of the
    [star-by-star page](analysis/prism_ripple_stars_1042.md). (a) Each exposure's spectrum divided by its fitted
    template, calibrated with version 1. (b) The same in 0.05 µm bins, relative to the star's median over its
    exposures. (c) Mean of (b) per observing block (offset for clarity, rms on the right), with the ripple the
    model predicts for that block on the star's detectors (dashed). (d) The same with the model at the date:
    for most stars the pattern that follows the date flattens; for faint stars noise dominates both columns.
    """)


@app.cell(hide_code=True)
def _(cite, dates, mo, reference_list, v2_prov):
    _refs = reference_list(
        [
            "bornwolf1999",
            "bray2024",
            "efron1979",
            "euclid2026",
            "hastie2009",
            "kummel2009",
            "mosby2020",
            "okegunn1983",
            "rayner2009",
            "rdox_prism",
            "rdox_wfi_description",
            "padmanabhan2026",
            "roman_effarea_v8",
            "romangrspit2026",
            "romangrspit2026b",
            "spergel2015",
            "stetson1990",
            "stsci2026a",
            "stsci2026b",
            "stsci_elp",
            "terry2026",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    ## 5. Limits

    - **Program 1042 only.** The ripple is interpolated between the observing blocks of {dates["first"]} to
      {dates["last"]}; `mjd` outside that range is an extrapolation of a drift that depends on how ice builds
      up, and decontaminations reset it ({cite("stsci2026b")}).
    - **After the dryout** one observing block constrains the ripple: the model uses the common ripple there,
      and the per-detector terms are not tested (`model.residual` holds the uncertainty used).
    - **Zero point of the ripple**: a convention (Section 3.1).
    - **Along the dispersion** each exposure has its own trace offset of about a pixel, which the trace model
      does not include: measure it on the red cut-off of bright stars in each exposure
      (`roman_hack.prism.red_edge_offset`; [trace stability](analysis/prism_stability_1042.md)).
    - **Flat field**: the pipeline does not flat-field slitless data ({cite("stsci_elp")}); the model absorbs
      detector-average effects only.
    - **Not an official calibration**: the official processing does not yet include a chromatic ice model
      ({cite("terry2026", "Section 4.2")}); these products are a commissioning-data study.

    ## 6. Reproduce

    ```bash
    uv run python scripts/build_prism_correction_fpa.py      # trace model
    uv run python scripts/build_prism_calibration.py         # aperture fractions, version 1
    uv run python scripts/build_prism_ripple.py              # ripple measurements
    uv run python scripts/build_prism_sensitivity_v2.py      # version 2 model, validation, folders
    ```

    Inputs, iterations and validation numbers are in the `provenance` block of `prism_sensitivity_1042_v2.yaml`
    ({v2_prov["iterations"]} iterations). Tests: `tests/test_sensitivity.py` (including a folder read by
    `roman_disperser`).

    ## References

    {_refs}
    """)


if __name__ == "__main__":
    app.run()
