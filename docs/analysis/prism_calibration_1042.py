import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import sys

    import astropy.units as u
    import marimo as mo
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import roman_datamodels as rdm
    from astropy.coordinates import SkyCoord, get_sun
    from astropy.time import Time

    from roman_hack import calibration, prism, repeats, synphot
    from roman_hack.paths import PROJECT_ROOT
    from roman_hack.references import cite, reference_list

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import build_prism_spectra as bps

    BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#2e9e5b"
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
    SETTINGS = ("pre-flight", "aperture", "aperture + shape")
    return (
        BLUE,
        GREEN,
        MUTED,
        ORANGE,
        PRODUCTS,
        SETTINGS,
        SkyCoord,
        Time,
        bps,
        calibration,
        cite,
        mo,
        np,
        patches,
        pl,
        plt,
        prism,
        rdm,
        reference_list,
        repeats,
        synphot,
        get_sun,
        u,
    )


@app.cell(hide_code=True)
def _(PRODUCTS, SETTINGS, SkyCoord, Time, bps, calibration, get_sun, np, pl, prism, rdm, repeats, synphot, u):
    cal = calibration.EmpiricalCalibration.read(PRODUCTS / "prism_calibration_1042.yaml")
    curves = pl.read_parquet(PRODUCTS / "prism_calibration_curves_1042.parquet")
    val = pl.read_parquet(PRODUCTS / "prism_calibration_validation_1042.parquet")
    expo = pl.read_parquet(PRODUCTS / "prism_calibration_exposures_1042.parquet")
    blocks = pl.read_parquet(PRODUCTS / "prism_calibration_blocks_1042.parquet")
    cog = pl.read_parquet(PRODUCTS / "prism_aperture_1042.parquet").filter(pl.col("exposure") == bps.EXPOSURE)
    lam = curves["wavelength"].to_numpy()
    inner = (lam > 0.85) & (lam < 1.72)

    # curve of growth: median enclosed fraction (relative to ±10 px) per half-width, in a few windows
    widths = (1, 2, 3, 4, 5, 6, 8, 10)
    cog_lam = (0.9, 1.2, 1.5, 1.72)
    _f = []
    for _r in cog.iter_rows(named=True):
        _w, _b = np.asarray(_r["wavelength"]), np.asarray(_r["counts_w10"])
        _f.append(
            [
                [
                    np.nansum(np.asarray(_r[f"counts_w{k}"])[np.abs(_w - x) < 0.03])
                    / np.nansum(_b[np.abs(_w - x) < 0.03])
                    for x in cog_lam
                ]
                for k in widths
            ]
        )
    cog_frac = calibration.finite_median(np.array(_f), axis=0)  # (width, wavelength)

    # effect signatures, each as a normalised data/template ratio
    ap_mean = calibration.normalise(lam, np.nanmean(np.array(list(cal.aperture.values())), axis=0))
    single = pl.read_parquet(PRODUCTS / "prism_spectra_1042.parquet").filter(pl.col("irtf_chi2nu") < 3)
    # wavelength shift: a featureless spectrum (flat f_lambda), so that only the instrument term
    # d ln(S D)/d lambda shows; a real star adds its own slope and its absorption features
    _trace = prism.PrismTrace.from_model(sca=1, model_file=bps.MODEL)
    _w = np.linspace(0.5, 2.2, 2000)
    _flat = synphot.Template("flat", _w, np.ones_like(_w))
    shift_curves = {}
    for _px in (-3.0, -1.0, 1.0, 3.0):
        _s = calibration.signatures(1, _trace, 2000.0, 2000.0, _flat, shift_px=_px)
        shift_curves[_px] = calibration.normalise(
            lam, np.interp(lam, _s["wavelength"], _s["shift"], left=np.nan, right=np.nan)
        )
    shift_sig = shift_curves[1.0]
    _m = single.filter(pl.col("irtf_template").str.contains(r"^M[\d.]+ ?V"))
    _t = [
        calibration.normalise(
            lam,
            np.interp(lam, np.asarray(w), np.asarray(p) / np.asarray(i), left=np.nan, right=np.nan),
        )
        for w, p, i in zip(_m["wavelength"], _m["pickles_flux"], _m["irtf_flux"], strict=True)
    ]
    tmpl_sig = calibration.normalise(lam, calibration.finite_median(np.array(_t), axis=0))
    observed = curves["test_preflight"].to_numpy()

    # wavelength shift of +2 px for real spectral types: the signature depends on the star's spectrum
    _lib = {t.name: t for t in synphot.irtf_library()}
    shift_types = {}
    for _name, _tpl in (
        ("featureless", _flat),
        ("G2 V", _lib["G2 V HD76151"]),
        ("K5 V", _lib["K5 V HD36003"]),
        ("M3 V", _lib["M3 V Gl388"]),
    ):
        _s = calibration.signatures(1, _trace, 2000.0, 2000.0, _tpl, shift_px=2.0)
        shift_types[_name] = calibration.normalise(
            lam, np.interp(lam, _s["wavelength"], _s["shift"], left=np.nan, right=np.nan)
        )

    # the 13 other detectors (one exposure of block 01001), corrected with K and with block 01001's own curve
    # (quoted under Figure 10)
    _pre_o = calibration.finite_median(
        np.array(
            val.filter((pl.col("set") == "other detectors") & (pl.col("setting") == "aperture"))[
                "ratio"
            ].to_list()
        ),
        axis=0,
    )
    # all three at the ratio level, like the block test: the aperture-corrected median ratio divided by a curve
    vo_curves = {
        "none": calibration.normalise(lam, _pre_o),
        "all blocks": calibration.normalise(lam, _pre_o / cal.shape),
        "same block": calibration.normalise(lam, _pre_o / curves["train_block_r0104201001"].to_numpy()),
    }

    # exposure timeline (detector 1): date, observing block, roll
    timeline = (
        pl.read_parquet(PRODUCTS / "prism_stability_1042.parquet")
        .sort("exposure")
        .group_by("exposure", maintain_order=True)
        .agg(pl.col("mjd", "block", "roll_ref").first())
        .sort("mjd")
    )

    # what differs between blocks: depth of the pattern (scale of K - 1 that best fits each block's curve),
    # date, roll, Sun angle, sky level, and the CRDS reference files of the pipeline
    _K = curves["train"].to_numpy()
    _st = (
        pl.read_parquet(PRODUCTS / "prism_stability_1042.parquet")
        .group_by("block")
        .agg(pl.col("mjd").mean(), pl.col("ra_ref", "dec_ref", "roll_ref", "exposure").first())
        .sort("block")
    )
    _rows = []
    for _r in _st.iter_rows(named=True):
        _cb = curves[f"train_block_{_r['block']}"].to_numpy()
        _m = inner & np.isfinite(_cb) & np.isfinite(_K)
        _alpha = float(np.sum((_cb[_m] - 1) * (_K[_m] - 1)) / np.sum((_K[_m] - 1) ** 2))
        _t = Time(_r["mjd"], format="mjd")
        _sun = SkyCoord(get_sun(_t).ra, get_sun(_t).dec)
        _pt = SkyCoord(_r["ra_ref"] * u.deg, _r["dec_ref"] * u.deg)
        _ref = rdm.open(str(bps.L2 / f"{_r['exposure']}_0001_wfi01_prism_cal.asdf")).meta.ref_file
        _rows.append(
            {
                "block": _r["block"][-5:],
                "day": _r["mjd"] - float(timeline["mjd"].min()),
                "depth": _alpha,
                "rms_vs_K": float(np.sqrt(np.mean((_cb[_m] - _K[_m]) ** 2))),
                "rms_vs_scaled_K": float(np.sqrt(np.mean((_cb[_m] - 1 - _alpha * (_K[_m] - 1)) ** 2))),
                "roll": _r["roll_ref"],
                "sun_angle": float(_pt.separation(_sun).deg),
                "sky": float(expo.filter(pl.col("block") == _r["block"])["sky"].median()),
                "refs": ";".join(
                    f"{_k}={_ref[_k]}"
                    for _k in (
                        "dark",
                        "gain",
                        "linearity",
                        "photom",
                        "flat",
                        "mask",
                        "saturation",
                        "readnoise",
                    )
                ),
            }
        )
    block_props = pl.DataFrame(_rows)

    # decomposition of the observed residual: aperture fixed at its measured value, the rest fitted
    _k = inner & np.isfinite(observed) & np.isfinite(shift_sig) & np.isfinite(tmpl_sig)
    _y = observed[_k] - ap_mean[_k]
    _X = np.c_[np.ones(_k.sum()), shift_sig[_k] - 1, tmpl_sig[_k] - 1]
    _c, *_ = np.linalg.lstsq(_X, _y, rcond=None)
    _fit = np.full_like(lam, np.nan)
    _fit[_k] = ap_mean[_k] + _X @ _c

    def _rms(v):
        return float(np.sqrt(np.nanmean((v[inner] - 1) ** 2)))

    # validation summaries
    def _summary(label):
        out = {}
        for s in SETTINGS:
            q = val.filter((pl.col("set") == label) & (pl.col("setting") == s))
            r = np.array(q["ratio"].to_list())
            d = (q["syn_F146"] - q["cat_F146"]).to_numpy()
            out[s] = {
                "median_ratio": calibration.finite_median(r, axis=0),
                "rms": float(np.sqrt(np.nanmean((calibration.finite_median(r, axis=0)[inner] - 1) ** 2))),
                "chi2": float(np.nanmedian(q["chi2nu"])),
                "dmag": float(np.nanmedian(d)),
                "dmag_grey": float(np.nanmedian(d)) + 2.5 * np.log10(cal.grey) * (s == SETTINGS[-1]),
                "nmad": float(repeats.nmad(d[np.isfinite(d)])),
                "n": q.height,
                "table": q,
            }
        return out

    vt = _summary("repeats, test half")
    vo = _summary("other detectors")
    _sca = np.array([curves[f"sca{s:02d}"].to_numpy() for s in range(1, 19)])
    _bb = expo["b"].to_numpy()
    _A = np.c_[np.ones(expo.height), expo["sky"].to_numpy()]
    _cs, *_ = np.linalg.lstsq(_A, _bb, rcond=None)
    nums = {
        "n_cog": cog.height,
        "a3": cog_frac[widths.index(3)],
        "a6": cog_frac[widths.index(6)],
        "a8": cog_frac[widths.index(8)],
        "ap_sca": (
            min(float(np.nanmedian(a[inner])) for a in cal.aperture.values()),
            max(float(np.nanmedian(a[inner])) for a in cal.aperture.values()),
        ),
        "ap_exp_nmad": float(repeats.nmad(expo["aperture"].to_numpy())),
        "ap_exp_range": (float(expo["aperture"].min()), float(expo["aperture"].max())),
        "rho_ap_b": float(np.corrcoef(np.log(expo["aperture"].to_numpy()), _bb)[0, 1]),
        "hj": expo.sort("jitter_major").row(-1, named=True),
        "ap_med": float(expo["aperture"].median()),
        "rho_sky_b": float(np.corrcoef(expo["sky"].to_numpy(), _bb)[0, 1]),
        "b_nmad": float(repeats.nmad(_bb)),
        "b_nmad_sky": float(repeats.nmad(_bb - _A @ _cs)),
        "sky_slope": float(_cs[1]),
        "sky_range": (float(expo["sky"].min()), float(expo["sky"].max())),
        "rms_obs": _rms(observed),
        "rms_after_ap": float(np.sqrt(np.nanmean((observed[inner] - ap_mean[inner]) ** 2))),
        "rms_fit": float(np.sqrt(np.nanmean((observed[_k] - _fit[_k]) ** 2))),
        "coef_shift": float(_c[1]),
        "coef_tmpl": float(_c[2]),
        "K_range": (float(np.nanmin(cal.shape[inner])), float(np.nanmax(cal.shape[inner]))),
        "feat": {
            _n: (
                min(
                    float(_f(curves[_c].to_numpy()[(lam > _lo) & (lam < _hi)]))
                    for _c in curves.columns
                    if _c.startswith("block_")
                ),
                max(
                    float(_f(curves[_c].to_numpy()[(lam > _lo) & (lam < _hi)]))
                    for _c in curves.columns
                    if _c.startswith("block_")
                ),
            )
            for _n, _lo, _hi, _f in (("dip", 0.97, 1.06, np.nanmin), ("peak", 1.24, 1.33, np.nanmax))
        },
        "shift1": float(np.nanmax(np.abs(shift_curves[1.0][inner] - 1))),
        "vo_rms": {_c: float(np.sqrt(np.nanmean((_v[inner] - 1) ** 2))) for _c, _v in vo_curves.items()},
        "vo_n": int(
            val.filter((pl.col("set") == "other detectors") & (pl.col("setting") == "aperture")).height
        ),
        "blk": {
            _c: float(blocks[f"rms_{_c}"].median())
            for _c in ("none", "all blocks", "other blocks", "same block")
        },
        "blk_range": {
            _c: (float(blocks[f"rms_{_c}"].min()), float(blocks[f"rms_{_c}"].max()))
            for _c in ("none", "all blocks", "other blocks", "same block")
        },
        "blk_worse": [
            _b[-5:] for _b in blocks.filter(pl.col("rms_all blocks") > pl.col("rms_none"))["block"].to_list()
        ],
        "n_blocks": blocks.height,
        "sun_range": (float(block_props["sun_angle"].min()), float(block_props["sun_angle"].max())),
        "depth_range": (float(block_props["depth"].min()), float(block_props["depth"].max())),
        "refs_same": block_props["refs"].n_unique() == 1,
        "rho_depth": {
            _k: float(np.corrcoef(block_props["depth"], block_props[_k])[0, 1])
            for _k in ("day", "roll", "sky")
        },
        "k_stat": float(np.median(curves["k_stat"].to_numpy()[(lam > 1.0) & (lam < 1.6)])),
        "k_block": float(np.median(curves["k_block"].to_numpy()[(lam > 1.0) & (lam < 1.6)])),
        "k_block_max": float(np.nanmax(curves["k_block"].to_numpy()[inner])),
        "feat_K": {
            "dip": float(np.min(cal.shape[(lam > 0.95) & (lam < 1.1)])),
            "peak": float(np.max(cal.shape[(lam > 1.2) & (lam < 1.35)])),
            "red": float(cal.shape[np.argmin(np.abs(lam - 1.71))]),
        },
        "sca_spread": float(np.nanmedian(np.nanstd(_sca[:, inner], axis=0))),
        "sca_spread_max": float(np.nanmax(np.nanstd(_sca[:, inner], axis=0))),
        "grey": cal.grey,
        "grey_mag": 2.5 * np.log10(cal.grey),
        "train_dmag": cal.provenance["training_dF146_mag_before_grey"],
        "split": cal.provenance["split"],
    }
    return (
        ap_mean,
        cal,
        cog_frac,
        cog_lam,
        curves,
        expo,
        block_props,
        blocks,
        inner,
        lam,
        nums,
        observed,
        shift_curves,
        shift_sig,
        shift_types,
        timeline,
        tmpl_sig,
        vo,
        vt,
        widths,
    )


@app.cell(hide_code=True)
def _(mo, nums, vo, vt):
    _p, _s = "pre-flight", "aperture + shape"
    mo.md(rf"""
    # Empirical prism calibration

    /// admonition | BLUF / TL;DR
        type: abstract

    We tried to correct the pre-flight flux calibration of the prism spectra with three factors measured on
    the sky: an aperture correction (light outside the extraction box), a grey factor (overall flux scale) and
    a shape correction of the sensitivity curve. The first two work; the third works only partly, because the
    shape error changes between groups of exposures taken on different days.

    - **Aperture (settled).** The ±3-pixel extraction box misses about 7 % of a star's light, almost the same at
      all wavelengths and in all exposures.
    - **Flux scale (settled, one open term).** After the aperture correction the spectra are
      {100 * (nums["grey"] - 1):.0f} % brighter than the catalogue's F146 photometry. One grey factor
      $G = {nums["grey"]:.3f}$ fixes this (held-out stars: {vt[_s]["dmag_grey"]:+.3f} mag). In addition, each
      exposure has its own flux scale, common to all its stars, which scatters by {100 * nums["b_nmad"]:.1f} %
      between exposures; it is not an aperture effect and its cause is not known.
    - **Shape (improved, about 1 % left).** With the pre-flight calibration, the spectra differ from their templates by
      about 2 % in a pattern that is the same for all stars: an error in the shape of the sensitivity curve. But
      the depth of the pattern changes between observing blocks (the 9 groups of consecutive exposures, days
      apart). Tested block by block on stars not used to measure the corrections, one average curve $K$ for all
      blocks reduces the residual from {100 * nums["blk"]["none"]:.1f} to {100 * nums["blk"]["all blocks"]:.1f} %
      (median over the blocks), and the block-to-block changes leave about 1 %.
    - **Deliverable.** An empirical sensitivity curve per detector, $S_\mathrm{{emp}} = G\,K\,S$, in the format of the
      disperser's sensitivity files, with an uncertainty column
      (`products/roman_disperser/sensitivities-prism-empirical-1042/`).

    Next step: find what changes between blocks.
    ///
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 1. What we calibrate, and with which data

    **The calibration.** The extraction of the [prism spectra page](prism_spectra_1042.md) sums each detector
    row over a box of ±3 pixels across the trace and converts counts to flux with the pre-flight sensitivity
    curve and the detector gain, giving $f_\lambda$. The gain $g$ converts the detector's data numbers (DN)
    into electrons; we use the median gain of each detector from the gain reference file of the Calibration
    Reference Data System (CRDS, {cite("stsci_crds")}), not its per-pixel map. The sensitivity $S(\lambda)$
    is the count rate per ångström of spectrum that a source of unit $f_\lambda$ produces. A detector row
    covers $|\mathrm{{d}}\lambda/\mathrm{{d}}y|$ Å, so it collects $S\,f_\lambda\,|\mathrm{{d}}\lambda/\mathrm{{d}}y|$
    electrons per second, and the extraction inverts this:
    $f_\lambda = g\,C / (S\,|\mathrm{{d}}\lambda/\mathrm{{d}}y|)$, with $C$ the box sum in DN s⁻¹. Our code
    expresses $S$ in (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹ (`roman_hack.prism.load_sensitivity`). The pre-flight
    curves, one per detector, come "from the SSC prism configuration delivery" (SCA 1 calibrated on
    2024-12-05, SCAs 2 to 18 on 2025-05-05; {cite("romangrspit2026")}), before the launch. The empirical
    calibration divides $f_\lambda$ by three factors:

    $$f_\lambda^\mathrm{{cal}} = \frac{{f_\lambda}}{{A_d(\lambda)\,K(\lambda)\,G}},$$

    - $A_d(\lambda)$, the **aperture fraction**: the fraction of the star's light that falls inside the box, for
      detector $d$ (about 0.93; Section 3);
    - $G$, the **grey factor** ("grey": the same at all wavelengths): one number for all wavelengths,
      detectors and exposures, the overall flux scale against the catalogue photometry (Section 4);
    - $K(\lambda)$, the **shape correction**: the error of the shape of the pre-flight sensitivity curve, with
      mean 1 over 1.0 to 1.6 µm so that it does not change the flux scale (Section 5).

    The usual practice measures a sensitivity curve on spectrophotometric standard stars, whose absolute
    spectra are known: the observed count rate divided by the known flux is $S(\lambda)$
    ({cite("bohlin2014")}). Here the known spectra are instead stellar templates fitted to many field stars,
    which fix the shape, and the [catalogue](../datasets/roman_comm_cat.md) photometry, which fixes the overall
    scale.

    The result is in `products/roman_disperser/prism_calibration_1042.yaml`;
    `roman_hack.calibration.EmpiricalCalibration` applies it.

    **Exposures and observing blocks.** Program 1042 observed the EDF-N field (Euclid Deep Field North) in
    90 prism exposures over 38 days. They were taken in 9 groups of consecutive exposures, which we call **observing blocks**: the
    exposures whose names share the first 11 characters (program 01042, execution plan, pass; e.g. all
    `r0104201001…` exposures form block 01001). Within a block the exposures follow each other within hours, at
    one pointing and roll; between blocks there are days. Figure 1 shows them.
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, np, plt, timeline):
    _t0 = float(timeline["mjd"].min())
    _blocks = sorted(timeline["block"].unique().to_list())
    _cm = plt.get_cmap("viridis", len(_blocks))
    fig_time, _a = plt.subplots(figsize=(9.5, 2.6))
    for _i, _b in enumerate(_blocks):
        _q = timeline.filter(timeline["block"] == _b)
        _d = _q["mjd"].to_numpy() - _t0
        _y = np.full(_d.size, _i)
        _a.scatter(_d, _y, s=18, color=_cm(_i), marker="|", lw=2)
        _a.text(
            _d.max() + 0.6,
            _i,
            f"{_b[-5:]}: {_q.height} exposures, roll {float(_q['roll_ref'][0]):.0f}°",
            va="center",
            fontsize=7.5,
        )
    _a.set(
        yticks=range(len(_blocks)),
        yticklabels=[b[-5:] for b in _blocks],
        xlabel="days since the first exposure",
        ylabel="observing block",
        xlim=(-1, 52),
    )
    _a.tick_params(axis="y", labelsize=7.5)
    _a.invert_yaxis()
    _a.grid(axis="y", color=MUTED, alpha=0.2)
    fig_time.tight_layout()
    fig_time
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    *Figure 1. The 90 prism exposures of program 1042 (one tick each), grouped into the 9 observing blocks. A
    block's exposures are taken within hours of each other; blocks are days apart. The roll of the telescope is
    the same within a block.*

    **The spectra used.**

    - The *repeat spectra* ([repeat spectra page](prism_repeats_1042.md)): detectors 1, 7, 9, 16 and 18 in many of
      the exposures, with the trace offset of each exposure applied; most stars are seen several times. The stars
      are split at random (by a hash of their identifier) into two halves: the **training stars**, used to measure
      $K$ and $G$, and the **held-out stars**, used only to test them. A correction tested on the stars it was
      measured on partly fits their noise and their individual template errors, and so looks better than it
      is; testing it on other stars guards against this. This is a hold-out test, the simplest form of
      cross-validation ({cite("hastie2009", "Section 7.2")}). It does not guard against errors shared by all
      stars (such as an error of the template library) or by all stars of an exposure, which both halves
      contain.
    - The *reference exposure* `r0104201001001001001` (the first exposure of block 01001), all 18 detectors:
      used for the aperture measurement (Section 3) and to test the calibration on the 13 detectors that are not
      in the repeat spectra.

    **How a calibration is judged.** For the shape: the ratio of an extracted spectrum to a fitted stellar
    template (IRTF library of observed stellar spectra, {cite("rayner2009")}), divided by its mean over 1.0
    to 1.6 µm so that only the shape is left; a perfect calibration gives 1 at all wavelengths. For the flux
    scale: the F146 magnitude computed from the spectrum against the catalogue's F146 magnitude (Section 4.1).
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo):
    mo.md(rf"""
    ## 2. What can bend a spectrum, and how each effect looks

    Before measuring anything, what would each kind of miscalibration do to the ratio of a spectrum to its
    template? The table lists the candidates; Figure 2 shows the predicted signature of four of them next to the
    ratio measured with the pre-flight calibration.

    | Effect | Predicted signature in the shape ratio | Same for all stars? | Same for all exposures? |
    |---|---|---|---|
    | Grey throughput or gain error | none (removed by the normalisation); shows up only in the flux scale | yes | possibly not |
    | Aperture loss (the PSF grows with λ) | smooth tilt | yes, per detector | if the PSF changes |
    | Wavelength shift (wrong trace offset) | depends on the slope of the sensitivity *and of the star's spectrum* | no | no |
    | Template mismatch | features of the stellar type | no | yes |
    | Sensitivity-curve error | any shape, but the same for every star | yes | yes |

    Why each row looks as it does:

    - **Aperture loss.** The diffraction part of the PSF scales as $\lambda/D$, with $D$ the telescope
      aperture ({cite("bornwolf1999", "Section 8.5.2")}): for $D = 2.4$ m ({cite("spergel2015")}),
      $\lambda/D \approx 0.09$″ at 1 µm, less than one 0.11″ pixel ({cite("stsci_wfi_quickref")}). Because
      the pixels undersample the PSF, the observed width grows more slowly than $\lambda$, but it still grows:
      a box of fixed width holds less of the light at long wavelengths than at short ones, and the ratio tilts
      down to the red.
    - **Wavelength shift.** If the wavelength assigned to a row is off by $\delta\lambda$, the row's counts are
      calibrated and compared with the template at the wrong wavelength. To first order the ratio becomes
      $1 - \delta\lambda\,\mathrm{{d}}\ln(S\,|\mathrm{{d}}\lambda/\mathrm{{d}}y|\,f_\lambda)/\mathrm{{d}}\lambda$:
      it follows the logarithmic slope of the count spectrum (sensitivity × dispersion × stellar spectrum),
      so the signature depends on the star.
    - **Template mismatch.** No template matches a star exactly, and two kinds of error behave differently.
      Mismatch between a star and its best template (spectral type, gravity, metallicity) differs from star
      to star, so it partly cancels in a median over many stars of different types. Errors in the library's
      own calibration are common to all stars fitted with it: they do not cancel, end up in $K$ and look like
      a sensitivity error. The test is to compare libraries built in different ways: the residual is the
      same with three of them (below), and an error common to all three would remain (Section 6).
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, GREEN, MUTED, ORANGE, ap_mean, inner, lam, observed, plt, shift_types, tmpl_sig):
    fig_eff, _axes = plt.subplots(2, 2, figsize=(9.5, 5.8), sharex=True, sharey=True)
    _grey = "#9a9aa0"
    for _ax in _axes.flat:
        _ax.axhline(1, color=MUTED, lw=0.8)
        _ax.plot(lam[inner], observed[inner], color=_grey, lw=3, alpha=0.6, label="measured (pre-flight)")
        _ax.set_ylim(0.93, 1.07)
    _a = _axes[0, 0]
    _a.axhline(1.0, color=BLUE, lw=1.8, label="predicted: flat line")
    _a.set_title("grey throughput or gain error", fontsize=9.5)
    _a = _axes[0, 1]
    _a.plot(lam[inner], ap_mean[inner], color=BLUE, lw=1.8, label="predicted (measured aperture)")
    _a.set_title("aperture loss", fontsize=9.5)
    _a = _axes[1, 0]
    _cols = {"featureless": "#1d1d1f", "G2 V": "#e0a23a", "K5 V": ORANGE, "M3 V": "#b04a12"}
    for _n, _v in shift_types.items():
        _a.plot(lam[inner], _v[inner], color=_cols[_n], lw=1.3, label=f"+2 px, {_n}")
    _a.set_title("wavelength shift of 2 pixels, by spectral type", fontsize=9.5)
    _a = _axes[1, 1]
    _a.plot(lam[inner], tmpl_sig[inner], color=GREEN, lw=1.8, label="Pickles / IRTF fit, M dwarfs")
    _a.set_title("template mismatch", fontsize=9.5)
    for _ax in _axes.flat:
        _ax.legend(fontsize=7, loc="lower left")
    for _ax in _axes[1]:
        _ax.set_xlabel("wavelength (µm)")
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("spectrum / template\n(mean 1 over 1.0–1.6 µm)")
    fig_eff.tight_layout()
    fig_eff
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    mo.md(rf"""
    *Figure 2. Expected signatures of four kinds of miscalibration, compared with the data. Each panel shows the
    ratio of a spectrum to its template, divided by its mean over 1.0 to 1.6 µm. Grey (the same in every panel):
    what we measure, the median ratio for the held-out stars with the pre-flight calibration (rms
    {100 * nums["rms_obs"]:.1f} % about 1). Coloured: what each miscalibration alone would produce.
    Grey throughput: nothing; a wrong overall scale disappears in the normalisation. Aperture loss: the measured
    aperture fraction of Section 3, a slight tilt. Wavelength shift: simulated by dispersing a spectrum with the
    pre-flight sensitivity and calibrating it with wavelengths shifted by 2 pixels (`roman_hack.calibration.signatures`,
    detector 1); the signature depends on the star (black: a spectrum with no features; colours: three IRTF
    stars), and has the opposite sign for a shift the other way. Template mismatch: the ratio of two template
    libraries' fits to the same M dwarfs ({cite("pickles1998")}; IRTF, {cite("rayner2009")}), as a measure of
    how much the choice of template can bend the ratio.*

    None of the four reproduces the measured pattern: a dip at 0.9 to 1.05 µm, a plateau at 1.2 to 1.3 µm and a
    drop beyond 1.6 µm. Fitting the measured ratio with the aperture tilt plus free amounts of a shift and of the
    template difference leaves {100 * nums["rms_fit"]:.1f} % rms, hardly less than the
    {100 * nums["rms_after_ap"]:.1f} % left after the aperture alone. We correct the trace offsets exposure by
    exposure (the [repeat spectra](prism_repeats_1042.md) show that the shape no longer depends on them), and the
    pattern is the same for all spectral types and three template libraries (Pickles, IRTF and the BT-Settl
    models of {cite("allard2012")}; [prism spectra, Section 4](prism_spectra_1042.md)). That leaves the last
    line of the table: an error in the shape of the pre-flight sensitivity curve, which Section 5 measures.

    ## 3. Aperture: how much light the box misses

    A narrow extraction box keeps the noise of the sky and the light of neighbours low, but it misses the
    wings of the PSF. The standard remedy in stellar photometry is the curve of growth
    ({cite("stetson1990")}): on bright, isolated stars, measure the flux in boxes of increasing size until it
    levels off; the fraction that the small box holds is the aperture correction, applied to all stars.

    `scripts/build_prism_aperture.py` extracts every isolated star brighter than m146 = 19.5 with boxes of
    half-width 1 to 10 pixels, with the background measured 12 to 18 pixels from the trace so that it does not
    overlap the widest box. It covers the 18 detectors of the reference exposure ({nums["n_cog"]} stars) and
    detector 1 of all 90 exposures. Light beyond 10 pixels is not measured; it is a grey loss, absorbed by the
    grey factor of Section 4. Figure 3 sketches the measurement; Figure 4 shows the result.
    """)
    return


@app.cell(hide_code=True)
def _(np, patches, plt, BLUE, MUTED, ORANGE):
    # schematic: a synthetic trace (Moffat profile across, smooth spectrum along) and its cross-section
    _ny, _nx = 120, 49
    _x = np.arange(_nx) - _nx // 2
    _y = np.arange(_ny)
    _prof = (1 + (_x / 1.3) ** 2) ** -1.4
    _spec = np.exp(-(((_y - 60) / 45) ** 2))
    _img = _spec[:, None] * _prof[None, :]
    fig_schem, (_a, _b) = plt.subplots(1, 2, figsize=(9.5, 4.4), width_ratios=[1, 1.35])
    _a.imshow(
        np.sqrt(_img),
        origin="lower",
        cmap="Greys",
        extent=(_x[0] - 0.5, _x[-1] + 0.5, -0.5, _ny - 0.5),
        aspect="auto",
    )
    for _w, _c, _lw, _ty in ((10, MUTED, 1.2, 108), (3, ORANGE, 2.0, 96), (1, BLUE, 1.2, 84)):
        _a.add_patch(patches.Rectangle((-_w - 0.5, -0.5), 2 * _w + 1, _ny, fill=False, ec=_c, lw=_lw))
        _a.annotate(
            "", xy=(_w + 0.5, _ty), xytext=(0, _ty), arrowprops={"arrowstyle": "->", "color": _c, "lw": 1.2}
        )
        _a.text(_w + 1.0, _ty - 1.5, f"$w$ = {_w}", color=_c, fontsize=8)
    for _sgn in (-1, 1):
        _a.add_patch(patches.Rectangle((_sgn * 15 - 3.5, -0.5), 7, _ny, fc="#2e9e5b", alpha=0.18, ec="none"))
    _a.text(-21.5, 4, "background\n12–18 px", color="#2e9e5b", fontsize=7.5)
    _a.add_patch(patches.Rectangle((-24, 52), 48, 12, fill=False, ec="#7a4fd0", lw=1.6, ls="--"))
    _a.text(-23.5, 66, "rows of one 0.06 µm window", color="#7a4fd0", fontsize=7.5)
    _a.set(
        xlabel="cross-dispersion offset from the trace (px)",
        ylabel="detector row = wavelength along the trace",
        yticks=[],
    )
    _a.set_title("box extraction of one star", fontsize=10)
    _a.grid(False)
    _fine = np.linspace(-12, 12, 600)
    _p = (1 + (_fine / 1.3) ** 2) ** -1.4
    _b.plot(_fine, _p, color="#1d1d1f", lw=1.6)
    _b.fill_between(
        _fine, _p, where=np.abs(_fine) <= 10.5, color=MUTED, alpha=0.18, label="within ±10 px (reference)"
    )
    _b.fill_between(
        _fine, _p, where=np.abs(_fine) <= 3.5, color=ORANGE, alpha=0.45, label="within ±3 px (box used)"
    )
    _tot = np.trapezoid(_p[np.abs(_fine) <= 10.5], _fine[np.abs(_fine) <= 10.5])
    _in3 = np.trapezoid(_p[np.abs(_fine) <= 3.5], _fine[np.abs(_fine) <= 3.5])
    _b.text(
        4.0, 0.2, f"enclosed fraction\n= orange / grey\n≈ {_in3 / _tot:.2f} for this profile", fontsize=8.5
    )
    _b.set(
        xlabel="cross-dispersion offset (px)",
        ylabel="signal summed over the window",
        yticks=[],
        xlim=(-12, 12),
    )
    _b.set_title("cross-section of the window", fontsize=10)
    _ins = _b.inset_axes([0.66, 0.5, 0.31, 0.3])
    _ins.plot(_fine, _p, color="#1d1d1f", lw=1)
    _ins.fill_between(_fine, _p, where=np.abs(_fine) <= 10.5, color=MUTED, alpha=0.3)
    _ins.fill_between(_fine, _p, where=np.abs(_fine) <= 3.5, color=ORANGE, alpha=0.45)
    _ins.set(ylim=(0, 0.08), xlim=(-12, 12), yticks=[], xticks=[-10, -3, 3, 10])
    _ins.tick_params(labelsize=7)
    _ins.set_title("wings, zoomed: light outside the box", fontsize=7)
    _b.legend(fontsize=8, loc="upper left")
    fig_schem.tight_layout()
    fig_schem
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 3. Schematic of the curve-of-growth measurement (a synthetic star whose profile has the measured
    curve of growth at 1.2 µm, not data). Left: a prism trace
    runs along the detector rows, so each row is a wavelength. Boxes of half-width $w$ = 1 to 10 pixels are
    centred on the trace model (three shown); the background is the median of the green bands, 12 to 18
    pixels away, outside every box. Rows are grouped in windows of 0.06 µm (dashed). Right: the signal of one
    window across the trace. The enclosed fraction for half-width $w$ is the box sum over $\pm w$ divided by
    the sum over $\pm 10$ pixels.*

    How to read Figure 4. Left panel: the horizontal axis is the half-width $w$, the vertical axis the enclosed
    fraction, one curve per wavelength window (median over stars); all curves reach 1 at $w = 10$ by
    construction, and the dashed line marks the ±3-pixel box of the extraction. Right panel: the value of
    the left panel at $w = 3$, now as a function of wavelength, for each detector; this is $A_d(\lambda)$, the
    aperture correction.
    """)
    return


@app.cell(hide_code=True)
def _(calibration, BLUE, MUTED, ORANGE, cal, cog_frac, cog_lam, inner, lam, np, plt, widths):
    fig_cog, (_a, _b) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    _cols = ["#9cc3f0", BLUE, "#1a4f8f", ORANGE]
    for _j, _x in enumerate(cog_lam):
        _a.plot(widths, cog_frac[:, _j], "o-", color=_cols[_j], lw=1.5, ms=4, label=f"{_x:.2f} µm")
    _a.axvline(3, color=MUTED, lw=0.8, ls="--")
    _a.text(3.2, 0.74, "box used\n(±3 px)", fontsize=8, color=MUTED)
    _a.set(xlabel="box half-width (px)", ylabel="flux / flux within ±10 px", ylim=(0.68, 1.01))
    _a.legend(fontsize=8, loc="lower right")
    _a.set_title("curve of growth, reference exposure", fontsize=10)
    for _s, _ap in cal.aperture.items():
        _b.plot(lam[inner], _ap[inner], color=BLUE, lw=0.8, alpha=0.45)
    _b.plot(
        lam[inner],
        calibration.finite_median(np.array(list(cal.aperture.values())), axis=0)[inner],
        color=ORANGE,
        lw=2,
        label="median of 18 detectors",
    )
    _b.plot([], [], color=BLUE, lw=0.8, label="each detector, $A_d(\\lambda)$")
    _b.set(xlabel="wavelength (µm)", ylabel="fraction in the ±3 px box")
    _b.legend(fontsize=8, loc="lower left")
    _b.set_title("aperture correction", fontsize=10)
    fig_cog.tight_layout()
    fig_cog
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    mo.md(rf"""
    *Figure 4. Left: median fraction of the light within ±10 pixels that a box of a given half-width holds, at four
    wavelengths. The ±3-pixel box holds {100 * nums["a3"][0]:.1f} to {100 * nums["a3"][-1]:.1f} %; ±8 pixels hold
    {100 * nums["a8"][1]:.1f} %. Right: the aperture fraction $A_d(\lambda)$ for each detector; its median over 1.0
    to 1.6 µm ranges from {nums["ap_sca"][0]:.3f} to {nums["ap_sca"][1]:.3f} between detectors.*

    The box misses about 7 % of the light, almost independently of wavelength: the PSF widens towards the red,
    but the box loses only {100 * (nums["a3"][0] - nums["a3"][-1]):.1f} % more at 1.72 µm than at 0.9 µm. The
    aperture correction therefore matters for the flux scale and hardly for the shape. Between the exposures of
    detector 1 the aperture fraction varies by only {100 * nums["ap_exp_nmad"]:.2f} % (Section 4.3), so one curve
    per detector is enough.

    ## 4. Flux scale

    ### 4.1 The grey factor

    We test the flux scale against the catalogue: the F146 magnitude computed from the (template-fitted)
    spectrum, by integrating it over the F146 filter bandpass (synthetic photometry), against the catalogue's
    F146 magnitude, measured on the images. We integrate the template fitted to the spectrum,
    because F146 extends to 2.0 µm and the prism only to about 1.8 µm ({cite("stsci_wfi_quickref")}); the
    bandpass is the pre-flight F146 effective area (version 8, 2024-03-01) of
    [roman-technical-information](https://github.com/RomanSpaceTelescope/roman-technical-information). A
    wavelength-independent error (in the absolute sensitivity, the gain or the photometric zero point) moves
    every spectrum up or down by the same factor; that factor is what $G$ measures. Figure 5 follows the
    median flux ratio, spectrum over catalogue, through the corrections; a ratio of 1 means the spectra agree
    with the photometry.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, cal, np, plt, vt):
    _steps = [
        ("pre-flight\ncalibration", vt["pre-flight"]["dmag"], "#9a9aa0"),
        ("÷ aperture fraction\n$A_d$ (≈ 0.93)", vt["aperture"]["dmag"], BLUE),
        ("÷ shape\ncorrection $K$", vt["aperture + shape"]["dmag"], "#7a4fd0"),
        (f"÷ grey factor\n$G$ = {cal.grey:.3f}", vt["aperture + shape"]["dmag_grey"], ORANGE),
    ]
    fig_wf, _a = plt.subplots(figsize=(8.5, 3.4))
    _r = [10 ** (-0.4 * _m) for _, _m, _ in _steps]
    for _i, ((_lab, _m, _c), _v) in enumerate(zip(_steps, _r, strict=True)):
        _a.bar(_i, _v - 1, bottom=1, color=_c, width=0.6)
        _a.text(_i, _v + 0.004, f"{_v:.3f}", ha="center", fontsize=9)
    _a.axhline(1, color=MUTED, lw=1)
    _a.text(3.45, 0.996, "1 = agrees with the catalogue", fontsize=8, color=MUTED, ha="right", va="top")
    _a.set(
        xticks=range(len(_steps)),
        xticklabels=[s[0] for s in _steps],
        ylabel="flux of the spectra / catalogue flux\n(median, F146 band)",
        ylim=(0.97, 1.18),
    )
    _a.tick_params(axis="x", labelsize=8.5)
    fig_wf.tight_layout()
    fig_wf
    return


@app.cell(hide_code=True)
def _(mo, nums, vo, vt):
    _p, _a, _s = "pre-flight", "aperture", "aperture + shape"
    mo.md(rf"""
    *Figure 5. The flux scale, step by step, for the held-out stars: median ratio of the flux of the spectra to
    the catalogue flux in the F146 band, after each correction is applied in turn.*

    With the pre-flight calibration the spectra are already {100 * (10 ** (-0.4 * vt[_p]["dmag"]) - 1):.0f} %
    brighter than the catalogue. Dividing by the aperture fraction adds back the ~7 % of the light that the box
    misses, so the spectra become brighter still. The shape correction changes the F146 flux by about 1 %
    (it has mean 1 over 1.0 to 1.6 µm, but F146 extends to 2 µm). The grey factor $G = {nums["grey"]:.3f}$ is the
    one number that brings the result to 1; it is measured on the training stars, so the held-out stars test it.

    $G$ means that the prism delivers about {100 * (nums["grey"] - 1):.0f} % more counts than the pre-flight
    sensitivity and the CRDS gain predict, for the light within ±10 pixels (the light beyond would make $G$ larger
    still). The absolute sensitivity, the gain and the zero points of the catalogue photometry all enter $G$ and
    cannot be told apart here. Figure 6 checks that one number is enough: after all corrections the agreement
    does not depend on magnitude, and the 13 detectors not used to measure $G$ sit at
    {vo[_s]["dmag_grey"]:+.3f} mag.
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, ORANGE, SETTINGS, cal, np, pl, plt, vo, vt):
    fig_flux, (_a, _b) = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    _g = 2.5 * np.log10(cal.grey)
    _cases = (
        ("pre-flight calibration", SETTINGS[0], 0.0, "#9a9aa0"),
        ("all corrections ($A_d$, $K$, $G$)", SETTINGS[2], _g, ORANGE),
    )
    _bins = np.arange(17.0, 20.01, 0.5)
    for _lab, _s, _off, _c in _cases:
        _t = pl.concat([vt[_s]["table"], vo[_s]["table"]]).filter(pl.col("cat_F146").is_finite())
        _d = (_t["syn_F146"] - _t["cat_F146"]).to_numpy() + _off
        _m = _t["m146"].to_numpy()
        _x = 0.5 * (_bins[1:] + _bins[:-1])
        _y = []
        for _lo, _hi in zip(_bins[:-1], _bins[1:], strict=True):
            _v = _d[(_m >= _lo) & (_m < _hi) & np.isfinite(_d)]
            _y.append(float(np.median(_v)) if _v.size else np.nan)  # empty bin: no median, no point
        _a.plot(_x, _y, "o-", color=_c, lw=1.6, ms=4, label=_lab)
        _per = _t.with_columns(d=pl.Series(_d)).group_by("sca").agg(pl.col("d").median()).sort("sca")
        _b.plot(_per["sca"], _per["d"], "o-", color=_c, lw=1.2, ms=4)
    for _ax in (_a, _b):
        _ax.axhline(0, color=MUTED, lw=0.8)
    _a.set(xlabel="catalogue m146 (bin centre)", ylabel="spectrum − catalogue F146 (mag)")
    _a.legend(fontsize=8)
    _b.set(xlabel="detector", xticks=range(1, 19, 2))
    fig_flux.tight_layout()
    fig_flux
    return


@app.cell(hide_code=True)
def _(mo, nums, vt):
    _s = "aperture + shape"
    mo.md(rf"""
    *Figure 6. Spectrum minus catalogue F146 magnitude for all test spectra (held-out stars and the 13 other
    detectors), against magnitude (left, median per 0.5-mag bin) and per detector (right, median). Grey: pre-flight
    calibration; orange: all corrections. Negative: the spectrum is brighter than the photometry. After the
    corrections the scatter per spectrum is {vt[_s]["nmad"]:.3f} mag (NMAD); the detector-to-detector scatter
    (right) is not corrected.*

    ### 4.2 The per-exposure flux term

    The grey factor $G \approx {nums["grey"]:.3f}$ is one number for all exposures. But a star does not come out with
    the same flux in every exposure. To measure this we use the stars seen in several exposures (the repeat
    spectra). For star $i$ observed in exposure $k$ on detector $d$, let $F_{{ikd}}$ be its band flux, the mean
    calibrated $f_\lambda$ over 1.0 to 1.6 µm. In one exposure a star falls on one detector only, so $d$ is set by
    $i$ and $k$; it is written out because the exposure term below depends on it. The
    [repeat spectra](prism_repeats_1042.md) page fits all of them together as

    $$\ln F_{{ikd}} = a_i + b_{{kd}},$$

    with one number per star, $a_i$ (its mean log flux), and one number per exposure and detector, $b_{{kd}}$,
    shared by all the stars of that exposure on that detector. We call $b_{{kd}}$ the **exposure flux term**: all
    stars of exposure $k$ on detector $d$ come out brighter (positive) or fainter (negative) than their average by
    the fraction $\exp(b_{{kd}}) - 1 \approx b_{{kd}}$. Only differences between exposures can be measured, so the
    median of $b_{{kd}}$ over the exposures of a detector is set to 0. Below we use detector 1 and write $b$ for
    $b_{{k1}}$, the term of exposure $k$ on detector 1.

    Figure 7 shows what this means for two exposures. Over the 90 exposures of detector 1, $b$ scatters by
    {100 * nums["b_nmad"]:.1f} % (NMAD: 1.4826 times the median absolute deviation from the median, equal to
    the standard deviation for Gaussian scatter and robust to outliers), and the same exposure has a similar
    $b$ on the other detectors ([repeat spectra](prism_repeats_1042.md)): a calibration that is right for one
    exposure is off by about that much, in total flux, for another.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, PRODUCTS, expo, np, pl, plt, repeats):
    _rep = pl.read_parquet(PRODUCTS / "prism_repeats_1042.parquet").filter(
        pl.col("offset") & (pl.col("sca") == 1)
    )
    _sp, _terms = repeats.flux_terms(_rep)
    _hj = expo.sort("jitter_major")["exposure"][-1]
    _typ = expo.with_columns(d=(pl.col("b") - pl.col("b").median()).abs()).sort("d")["exposure"][0]
    fig_bterm, _axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for _ax, _e, _c, _lab in (
        (_axes[0], _typ, BLUE, "a typical exposure"),
        (_axes[1], _hj, ORANGE, "the largest-jitter exposure"),
    ):
        _t = _sp.filter(pl.col("exposure") == _e)
        _d = 100 * (np.exp(_t["lnf"].to_numpy() - _t["a"].to_numpy()) - 1)
        _ax.scatter(_t["m146"], _d, s=12, color=_c, alpha=0.7)
        _b = 100 * (np.exp(float(_t["b"][0])) - 1)
        _ax.axhline(0, color=MUTED, lw=0.8)
        _ax.axhline(_b, color=_c, lw=2, label=f"exposure flux term: {0.0 if abs(_b) < 0.05 else _b:+.1f} %")
        _ax.set(xlabel="catalogue m146", ylim=(-12, 12), title=f"{_lab}\n{_e}")
        _ax.title.set_fontsize(9)
        _ax.legend(fontsize=8, loc="upper left")
    _axes[0].set_ylabel("star flux / star's mean − 1 (%)")
    fig_bterm.tight_layout()
    fig_bterm
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 7. What the exposure flux term measures. Each point is one star in one detector-1 exposure: its band
    flux in that exposure divided by its average over all the exposures where it was seen, minus 1. The stars
    scatter by their noise, but their median is offset from zero; that offset is $b$ for this exposure (thick
    line). Left: an exposure with $b$ near zero. Right: the exposure with the largest guiding jitter, where all the
    stars are fainter together. Only detector 1 is used here, so $b$ differs slightly from the five-detector
    fit of Figure 8.*

    ### 4.3 What the per-exposure flux term is not

    If the image were sharper in some exposures than in others, more or less light would fall inside the ±3-pixel
    box, and all stars of the exposure would change together, like $b$. Figure 8 tests this with the
    aperture fraction of each exposure, and also tests the sky level.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, ORANGE, expo, np, plt):
    fig_exp, (_a, _b) = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    _bb = 100 * (np.exp(expo["b"].to_numpy()) - 1)
    _hj = expo["jitter_major"].to_numpy() > 140
    _a.scatter(
        100 * (expo["aperture"].to_numpy() / np.median(expo["aperture"].to_numpy()) - 1),
        _bb,
        s=14,
        color=BLUE,
    )
    _a.scatter(
        100 * (expo["aperture"].to_numpy()[_hj] / np.median(expo["aperture"].to_numpy()) - 1),
        _bb[_hj],
        s=40,
        facecolor="none",
        edgecolor=ORANGE,
        lw=1.4,
        label="jitter > 140 mas",
    )
    _lim = (-4.2, 4.2)
    _a.plot(_lim, _lim, color="#9a9aa0", lw=1, ls="--", label="if the term were all aperture")
    _a.set(
        xlabel="aperture fraction of the exposure,\nrelative to the median exposure (%)",
        ylabel="exposure flux term $b$ (%)",
        xlim=(-2, 2),
        ylim=_lim,
    )
    _a.legend(fontsize=8, loc="upper left")
    _blocks = expo["block"].to_list()
    _ub = sorted(set(_blocks))
    _cm = plt.get_cmap("viridis", len(_ub))
    for _i, _bl in enumerate(_ub):
        _m = np.array([b == _bl for b in _blocks])
        _b.scatter(expo["sky"].to_numpy()[_m], _bb[_m], s=14, color=_cm(_i), label=_bl[-5:])
    _b.set(xlabel="sky level, detector 1 (DN s$^{-1}$)")
    _b.legend(fontsize=7, title="block", title_fontsize=7, ncol=3, loc="upper left")
    fig_exp.tight_layout()
    fig_exp
    return


@app.cell(hide_code=True)
def _(mo, np, nums):
    mo.md(rf"""
    *Figure 8. Each point is one exposure on detector 1. Left: the exposure flux term $b$ against the aperture
    fraction of that exposure (the median over its stars of the box-to-±10-pixel flux ratio, 1.0 to 1.6 µm),
    expressed as the percentage difference from the median over all 90 exposures. The dashed line is what an
    aperture effect would give: a 1 % drop in the aperture fraction makes every star 1 % fainter. Orange circles:
    exposures with a large guiding jitter. Right: $b$ against the sky level of the exposure, coloured by observing
    block.*

    The flux term is not an aperture effect. The aperture fraction changes by only
    {100 * nums["ap_exp_nmad"]:.2f} % (NMAD) between exposures and does not follow $b$ (correlation
    {nums["rho_ap_b"]:+.2f}). Even the exposure with the largest guiding jitter
    ({nums["hj"]["jitter_major"]:.0f} mas) has an aperture fraction only
    {100 * (1 - nums["hj"]["aperture"] / nums["ap_med"]):.2f} % below the median, while its stars are
    {100 * abs(np.exp(nums["hj"]["b"]) - 1):.1f} % fainter. $b$ does follow the sky level, but only from block to
    block (correlation {nums["rho_sky_b"]:+.2f} over all exposures, none within a block): blocks with a higher sky
    also have a higher $b$. This points to something that changes between blocks, not to the sky subtraction. We
    leave $b$ uncorrected here. The [time-dependent sensitivity page](prism_ripple_1042.md) (its Section 7)
    finds that $b$ scatters more within blocks in the passes whose pointings spread over several detectors,
    and discusses the missing flat field (Section 5.6) as a possible cause.

    ## 5. Sensitivity shape

    ### 5.1 How $K$ is measured

    `scripts/build_prism_calibration.py` takes every spectrum of a training star (with a good IRTF fit, χ²ν < 3),
    divides it by its detector's aperture fraction $A_d(\lambda)$ and by its IRTF fit, divides the ratio by its mean
    over 1.0 to 1.6 µm, and takes the median over all training spectra, from all 9 blocks. Figure 9 follows the
    steps for one star.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, PRODUCTS, cal, calibration, inner, lam, np, pl, plt):
    _rep = pl.read_parquet(PRODUCTS / "prism_repeats_1042.parquet").filter(
        pl.col("offset") & (pl.col("irtf_chi2nu") < 3) & (pl.col("sca") == 1)
    )
    _train = _rep.filter((pl.col("id").hash(seed=0) % 2) == 0)
    _r = _train.sort("snr", descending=True).row(0, named=True)
    _w = np.asarray(_r["wavelength"])
    _f, _m = np.asarray(_r["flux"]), np.asarray(_r["irtf_flux"])
    _ap = np.interp(_w, lam, cal.aperture[1], left=np.nan, right=np.nan)
    _ratio = calibration.normalise(_w, _f / _ap / _m)
    _many = np.array(
        [
            calibration.normalise(
                lam,
                np.interp(
                    lam,
                    np.asarray(r["wavelength"]),
                    np.asarray(r["flux"]) / np.asarray(r["irtf_flux"]),
                    left=np.nan,
                    right=np.nan,
                )
                / cal.aperture[r["sca"]],
            )
            for r in _train.sample(n=200, seed=1).iter_rows(named=True)
        ]
    )
    fig_kstep, _axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    _a = _axes[0]
    _a.plot(_w, _f / 1e-18, color=BLUE, lw=1.2, label="extracted (pre-flight)")
    _a.plot(_w, _f / _ap / 1e-18, color="#1a4f8f", lw=1.2, ls="--", label="÷ aperture $A_1(\\lambda)$")
    _a.plot(_w, _m / 1e-18, color=ORANGE, lw=1.6, label=f"IRTF fit ({_r['irtf_template']})")
    _a.set(
        xlabel="wavelength (µm)",
        ylabel=r"$f_\lambda$ (10$^{-18}$ cgs/Å)",
        xlim=(0.82, 1.76),
        title="1. one star, one exposure",
    )
    _a.legend(fontsize=7)
    _b = _axes[1]
    _b.axvspan(1.0, 1.6, color=MUTED, alpha=0.12, label="normalisation band")
    _b.plot(_w, _ratio, color=BLUE, lw=1.0)
    _b.axhline(1, color=MUTED, lw=0.8)
    _b.set(
        xlabel="wavelength (µm)",
        ylabel="data / (aperture × template)",
        xlim=(0.82, 1.76),
        ylim=(0.85, 1.15),
        title="2. ratio, mean 1 over 1.0–1.6 µm",
    )
    _b.legend(fontsize=7, loc="lower center")
    _c = _axes[2]
    for _row in _many:
        _c.plot(lam[inner], _row[inner], color=BLUE, lw=0.4, alpha=0.12)
    _c.plot(lam[inner], cal.shape[inner], color=ORANGE, lw=2.2, label="median of all training spectra = $K$")
    _c.axhline(1, color=MUTED, lw=0.8)
    _c.set(xlabel="wavelength (µm)", ylim=(0.85, 1.15), title="3. many stars → median")
    _c.legend(fontsize=7, loc="lower center")
    for _ax in _axes:
        _ax.title.set_fontsize(9.5)
    fig_kstep.tight_layout()
    fig_kstep
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 9. How $K$ is measured. (1) The highest signal-to-noise training spectrum on detector 1, calibrated
    with the pre-flight sensitivity (blue), divided by the aperture fraction (dashed), and its IRTF fit (orange).
    (2) Their ratio, divided by its mean over 1.0 to 1.6 µm (grey band) so that only the shape is left. A single
    ratio is noisy and carries the star's own mismatch to its template. (3) The same ratio for 200 training
    spectra of different stars (thin lines) and the median over all training spectra, which is $K$: the noise
    and the star-to-star template differences average out, the common pattern of the sensitivity remains. The
    training spectra come from all 9 observing blocks, so $K$ is an average over the blocks.*

    ### 5.2 The shape changes between observing blocks

    Is one curve enough for all exposures? We measure the same curve separately for each observing block of the
    repeat spectra (training and held-out stars of that block's exposures; left panel of Figure 10), and for each
    of the 18 detectors of the reference exposure, the first exposure of block 01001 (right panel).
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, ORANGE, cal, curves, inner, lam, plt):
    fig_k, (_a, _b) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    _blk = sorted(c for c in curves.columns if c.startswith("block_"))
    _cm = plt.get_cmap("viridis", len(_blk))
    for _i, _c in enumerate(_blk):
        _a.plot(lam[inner], curves[_c].to_numpy()[inner], color=_cm(_i), lw=1.1, label=_c[-5:])
    _a.plot(lam[inner], cal.shape[inner], color=ORANGE, lw=2.4, label="$K$ (all blocks)")
    _a.set(xlabel="wavelength (µm)", ylabel="spectrum / (aperture × template)", ylim=(0.92, 1.085))
    _a.legend(fontsize=7, loc="upper center", ncol=5, title="observing block", title_fontsize=7)
    _a.set_title("one curve per observing block", fontsize=9.5)
    for _s in range(1, 19):
        _b.plot(lam[inner], curves[f"sca{_s:02d}"].to_numpy()[inner], color="#9cc3f0", lw=0.8)
    _b.plot([], [], color="#9cc3f0", lw=0.8, label="each detector, reference exposure")
    _b.plot(
        lam[inner],
        curves["block_r0104201001"].to_numpy()[inner],
        color=_cm(0),
        lw=2.2,
        label="block 01001 (detectors 1, 7, 9, 16, 18)",
    )
    _b.plot(lam[inner], cal.shape[inner], color=ORANGE, lw=2.4, label="$K$ (all blocks)")
    _b.set(xlabel="wavelength (µm)")
    _b.legend(fontsize=7, loc="upper center")
    _b.set_title("the 18 detectors of one exposure of block 01001", fontsize=9.5)
    for _x in (_a, _b):
        _x.axhline(1, color=MUTED, lw=0.8)
    fig_k.tight_layout()
    fig_k
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    mo.md(rf"""
    *Figure 10. The shape of the sensitivity error, measured per observing block (left) and per detector in one
    exposure (right). Orange: $K$, the average over all blocks used for the correction. Left: the features stay at
    the same wavelengths, but their depth changes from block to block; the dip at 1.0 µm goes from
    {nums["feat"]["dip"][0]:.3f} to {nums["feat"]["dip"][1]:.3f} and the peak at 1.29 µm from
    {nums["feat"]["peak"][0]:.3f} to {nums["feat"]["peak"][1]:.3f}. Right: the 18 detectors of the reference
    exposure (light blue) agree with each other to {100 * nums["sca_spread"]:.1f} %, and with the curve of their
    own block measured on other detectors (dark), but not with $K$.*

    The right panel answers why the detectors of the reference exposure do not scatter around $K$: they belong to
    block 01001, whose pattern is weaker than the average. The shape error is a property of the observing block,
    shared by all detectors, not of the detector. The blocks share many stars, so the change is in the data, not in
    the templates; it does not follow the trace offsets, and its cause is not identified. The same holds for
    detectors never used to measure any curve: on the 13 other detectors of the reference exposure
    ({nums["vo_n"]} spectra), the curve of block 01001 from detectors 1, 7, 9, 16 and 18 reduces the residual from
    {100 * nums["vo_rms"]["none"]:.1f} to {100 * nums["vo_rms"]["same block"]:.1f} %, while $K$ leaves
    {100 * nums["vo_rms"]["all blocks"]:.1f} %.

    ### 5.3 The empirical sensitivity curve

    Put together, the calibration of this page amounts to a new sensitivity curve. The pre-flight
    calibration divides the count rate by the sensitivity $S(\lambda)$; ours divides in addition by $K(\lambda)$ and
    $G$ (the aperture fraction $A_d$ is kept apart: it depends on the extraction box, not on the instrument). The
    empirical sensitivity is therefore

    $$S_\mathrm{{emp}}(\lambda) = G\,K(\lambda)\,S(\lambda),$$

    for the light within ±10 pixels of the trace. Figure 11 shows it for detector 1, with its uncertainty. The
    uncertainty has two parts:

    - **statistical**: how well the training stars determine $K$. We redraw the training stars at random with
      replacement 200 times and recompute $K$ each time (a bootstrap, {cite("efron1979")}); the scatter of the results is
      {100 * nums["k_stat"]:.2f} % (median over 1.0 to 1.6 µm), negligible;
    - **block to block**: how much the curve of one observing block differs from $K$ (Section 5.2), the rms over
      the 9 blocks of their curve minus $K$: {100 * nums["k_block"]:.1f} % (median over 1.0 to 1.6 µm), up to
      {100 * nums["k_block_max"]:.1f} % near 1.0 µm. This is the uncertainty of $S_\mathrm{{emp}}$ for any one
      exposure.
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, ORANGE, PRODUCTS, cal, curves, inner, lam, np, plt, prism):
    from astropy.io import fits as _fits

    _wl, _sens = prism.load_sensitivity(1, normalise=False)
    _s = np.interp(lam, _wl, _sens)
    # the delivered file for the disperser (scripts/build_prism_sensitivity_empirical.py)
    _f = _fits.getdata(PRODUCTS / "sensitivities-prism-empirical-1042" / "SCA1_prism_sens_emp1042.fits", 1)
    _fw = np.asarray(_f["WAVELENGTH"], dtype=float) / 1e4
    _fs, _fe = np.asarray(_f["SENSITIVITY"], dtype=float), np.asarray(_f["ERROR"], dtype=float)
    _in = (_fw > 0.76) & (_fw < 1.83)
    _k = cal.shape
    _stat, _blk = curves["k_stat"].to_numpy(), curves["k_block"].to_numpy()
    fig_sens, (_a, _b) = plt.subplots(
        2, 1, figsize=(8.5, 5.6), sharex=True, gridspec_kw={"height_ratios": (1.3, 1)}
    )
    _sc = 1e16
    _a.plot(_fw[_in], np.interp(_fw[_in], _wl, _sens) / _sc, color="#9a9aa0", lw=2, label="pre-flight $S$")
    _a.fill_between(_fw[_in], (_fs - _fe)[_in] / _sc, (_fs + _fe)[_in] / _sc, color=ORANGE, alpha=0.25, lw=0)
    _a.plot(
        _fw[_in],
        _fs[_in] / _sc,
        color=ORANGE,
        lw=2,
        label=f"empirical $S_\\mathrm{{emp}} = G\\,K\\,S$, $G$ = {cal.grey:.3f} (file, ± ERROR)",
    )
    for _x in (float(lam[inner][0]), float(lam[inner][-1])):
        _a.axvline(_x, color=MUTED, lw=0.8, ls=":")
        _b.axvline(_x, color=MUTED, lw=0.8, ls=":")
    _a.set(ylabel="sensitivity, detector 1\n($10^{16}$ e$^-$ s$^{-1}$ / (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$))")
    _a.legend(fontsize=8.5)
    _b.fill_between(
        lam[inner],
        (_k - _blk)[inner],
        (_k + _blk)[inner],
        color=ORANGE,
        alpha=0.2,
        lw=0,
        label="± block-to-block scatter",
    )
    _b.fill_between(
        lam[inner],
        (_k - 3 * _stat)[inner],
        (_k + 3 * _stat)[inner],
        color=ORANGE,
        alpha=0.6,
        lw=0,
        label="± 3 × statistical",
    )
    _b.plot(lam[inner], _k[inner], color=ORANGE, lw=1.6, label="$K$")
    _b.axhline(1, color=MUTED, lw=0.8)
    _b.set(xlabel="wavelength (µm)", ylabel="$K = S_\\mathrm{emp} / (G\\,S)$", ylim=(0.93, 1.05))
    _b.legend(fontsize=7.5, loc="lower center", ncol=3)
    fig_sens.tight_layout()
    fig_sens
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    mo.md(rf"""
    *Figure 11. Top: the pre-flight sensitivity of detector 1 (grey) and the empirical one (orange), as written in
    the file for the disperser (Section 5.5), with its ERROR column (band); the empirical curve is
    $G = {nums["grey"]:.3f}$ times higher overall. Dotted lines: the range where $K$ is measured; outside it, $K$ is
    held at its edge value and the error includes the whole correction. Bottom: the ratio without the grey
    factor, $K$, with its two uncertainties: statistical (dark band, ±3σ, barely visible) and
    block to block (light band, ±1σ). The departures of $K$ from 1 (a dip of {100 * (1 - nums["feat_K"]["dip"]):.0f} %
    near 1.0 µm, a bump of {100 * (nums["feat_K"]["peak"] - 1):.0f} % at 1.29 µm, a drop of
    {100 * (1 - nums["feat_K"]["red"]):.0f} % at 1.7 µm) are two to four times the block-to-block scatter.*

    ### 5.4 Is the empirical curve worth using?

    The test is the hold-out test of Section 1. $K$ was measured on the training stars only; we apply it to
    the **held-out stars**, which were never used, and check whether their spectra now match their templates.
    Because the shape changes between blocks, we do this block by block: for each block, the median over its
    held-out spectra of spectrum / template (mean 1 over 1.0 to 1.6 µm), and its rms about 1, which would be 0
    for a perfect calibration. Figure 12 compares, for each block:

    - the **pre-flight** sensitivity $S$ (grey);
    - the **empirical** sensitivity $S_\mathrm{{emp}}$, i.e. $K$ (orange);
    - for comparison only, a curve measured on the training stars **of that block only** (blue). This is not a
      calibration one could apply to a new observation: it is fitted to the same exposures as the spectra it is
      tested on, so it also absorbs anything particular to them. It shows how stable the pattern is *within* a
      block.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, blocks, np, plt):
    _corr = ("none", "all blocks", "same block")
    _lab = {
        "none": "pre-flight sensitivity $S$",
        "all blocks": "empirical sensitivity ($K$)",
        "same block": "same-block curve (stability check, not a calibration)",
    }
    _col = {"none": "#9a9aa0", "all blocks": ORANGE, "same block": BLUE}
    fig_ba, _a = plt.subplots(figsize=(8.5, 3.8))
    _x = np.arange(blocks.height)
    for _i in _x:
        _a.plot(
            [_i, _i],
            [100 * blocks["rms_none"][int(_i)], 100 * blocks["rms_all blocks"][int(_i)]],
            color=MUTED,
            lw=1,
            zorder=1,
        )
    for _c in _corr:
        _a.scatter(_x, 100 * blocks[f"rms_{_c}"].to_numpy(), s=46, color=_col[_c], label=_lab[_c], zorder=3)
    _a.set(
        xticks=_x,
        xlabel="observing block",
        ylabel="residual of held-out spectra\n(rms about 1, %)",
        ylim=(0, 3.9),
    )
    _a.set_xticklabels([b[-5:] for b in blocks["block"]], fontsize=8)
    _a.legend(fontsize=8, loc="upper center", ncol=3)
    fig_ba.tight_layout()
    fig_ba
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    *Figure 12. Cross-validation, block by block: how far the held-out spectra of each block are from their
    templates (rms about 1 of their median spectrum/template ratio, 0.85 to 1.72 µm), with the pre-flight
    sensitivity (grey), the empirical sensitivity (orange) and a curve measured in the same block (blue). Lower is
    better. The numbers are in Table 1.*

    The empirical sensitivity is better than the pre-flight one in 8 of the 9 blocks: the residual drops from
    {100 * nums["blk"]["none"]:.1f} % to {100 * nums["blk"]["all blocks"]:.1f} % (median over the blocks). It does not
    reach zero, because $K$ has the average depth of the pattern and each block its own: about 1 % is left, as the
    block-to-block uncertainty of Figure 11 predicts. In block {", ".join(nums["blk_worse"])}, whose pattern is the
    weakest, $K$ over-corrects and the residual goes up.

    The blue points are close to an overfit, because their curve is measured on the same exposures. What they do show
    is that the pattern is reproducible within a block: other stars of the same exposures give the same curve to
    {100 * nums["blk"]["same block"]:.2f} %. So the block-to-block differences are real changes of the instrument
    response or of the data, not noise in the curves.

    The improvement does not depend on the block having been used to
    measure $K$: measured without it, $K$ leaves {100 * nums["blk"]["other blocks"]:.1f} % instead of
    {100 * nums["blk"]["all blocks"]:.1f} %, so a new observation can expect about the same.

    Figure 13 shows what this means for individual spectra: four held-out stars, before and after the correction.
    """)
    return


@app.cell(hide_code=True)
def _(PRODUCTS, bps, cal, np, pl, synphot):
    # four held-out spectra of different temperature, for illustration: the highest-S/N F star, K star and
    # late M dwarf (M4 to M6) with a good pre-flight fit (χ²ν < 2) outside block 06003, and the highest-S/N
    # star of block 06003, where K over-corrects on average
    _rep = (
        pl.read_parquet(PRODUCTS / "prism_repeats_1042.parquet")
        .filter(pl.col("offset") & (pl.col("irtf_chi2nu") < 2))
        .filter((pl.col("id").hash(seed=0) % 2) == 1)  # held-out half, as in build_prism_calibration.py
        .with_columns(block=pl.col("exposure").str.slice(6, 5), cls=pl.col("irtf_template").str.slice(0, 1))
        .sort("snr", descending=True)
    )
    _outside = _rep.filter(pl.col("block") != "06003")
    _picks = [
        _outside.filter(pl.col("cls") == "F").row(0, named=True),
        _outside.filter(pl.col("cls") == "K").row(0, named=True),
        _outside.filter(pl.col("irtf_template").str.contains(r"^M[456]")).row(0, named=True),
        _rep.filter(pl.col("block") == "06003").row(0, named=True),
    ]
    _irtf = bps.Library.build("irtf", synphot.irtf_library())
    examples = []
    for _r in _picks:
        _w, _f, _e = (np.asarray(_r[_k], dtype=float) for _k in ("wavelength", "flux", "error"))
        _corr = _f / cal.factor(_w, _r["sca"])
        _ecorr = _e / cal.factor(_w, _r["sca"])
        _keep = np.isfinite(_corr) & np.isfinite(_ecorr) & (_w > bps.FIT_RANGE[0]) & (_w < bps.FIT_RANGE[1])
        _best, _scale, _chi2 = bps.fit_library(_w[_keep], _corr[_keep], _ecorr[_keep], _irtf)
        _model = np.full(_w.shape, np.nan)
        _model[_keep] = (
            _scale
            * synphot.pixel_matrix_from_cumulative(_irtf.cumulative[_best : _best + 1], bps.GRID, _w[_keep])[
                0
            ]
        )
        _inner = (_w > 0.85) & (_w < 1.72)
        examples.append(
            {
                "level": float(np.nanmedian((_corr / _f)[_inner])),
                "label": f"{_r['irtf_template'].split()[0]}, block {_r['block']}, m146 = {_r['m146']:.1f}",
                "wavelength": _w,
                "preflight": _f,
                "preflight_fit": np.asarray(_r["irtf_flux"], dtype=float),
                "preflight_chi2": float(_r["irtf_chi2nu"]),
                "corrected": _corr,
                "corrected_fit": _model,
                "corrected_chi2": float(_chi2),
                "corrected_template": _irtf.templates[_best].name,
            }
        )
    return (examples,)


@app.cell(hide_code=True)
def _(MUTED, ORANGE, examples, np, plt):
    fig_ex, _axes = plt.subplots(
        2, 4, figsize=(12, 5.2), sharex=True, gridspec_kw={"height_ratios": (1.6, 1)}, sharey="row"
    )
    _grey = "#9a9aa0"
    for _j, _x in enumerate(examples):
        _w = _x["wavelength"]
        _m = (_w > 0.85) & (_w < 1.72)
        _a, _b = _axes[0, _j], _axes[1, _j]
        _sc = np.nanmedian(_x["corrected_fit"][_m])  # each star scaled to its corrected fit
        _a.plot(_w[_m], _x["preflight"][_m] / _sc, color=_grey, lw=1.2, label="original extraction")
        _a.plot(_w[_m], _x["corrected"][_m] / _sc, color=ORANGE, lw=1.2, label="corrected ($A_d$, $K$, $G$)")
        _a.plot(_w[_m], _x["corrected_fit"][_m] / _sc, color="#1d1d1f", lw=1.0, label="IRTF fit")
        _a.set_title(_x["label"], fontsize=9)
        for _key, _fit, _c in (
            ("preflight", "preflight_fit", _grey),
            ("corrected", "corrected_fit", ORANGE),
        ):
            _q = _x[_key][_m] / _x[_fit][_m]
            _q = _q / np.nanmean(_q[(_w[_m] > 1.0) & (_w[_m] < 1.6)])
            _rms = 100 * np.sqrt(np.nanmean((_q - 1) ** 2))
            # median in 0.03 µm bins, so the systematic shape shows through the pixel noise
            _edges = np.arange(0.85, 1.7201, 0.03)
            _idx = np.digitize(_w[_m], _edges)
            _bx, _by = [], []
            for _k in range(1, _edges.size):
                _v = _q[(_idx == _k) & np.isfinite(_q)]
                if _v.size:
                    _bx.append(0.5 * (_edges[_k - 1] + _edges[_k]))
                    _by.append(float(np.median(_v)))
            _b.plot(_w[_m], _q, color=_c, lw=0.6, alpha=0.35)
            _brms = 100 * np.sqrt(np.mean((np.asarray(_by) - 1) ** 2))
            _b.plot(
                _bx,
                _by,
                color=_c,
                lw=1.8,
                marker="o",
                ms=2.5,
                label=f"rms {_rms:.1f} % (binned {_brms:.1f} %)",
            )
            _x[f"{_key}_binned_rms"] = _brms
        _b.axhline(1, color=MUTED, lw=0.8)
        _b.set(xlabel="wavelength (µm)", ylim=(0.88, 1.12))
        _b.legend(fontsize=7, loc="lower center")
    _axes[0, 0].set_ylabel("$f_\\lambda$ / median of the fit")
    _axes[1, 0].set_ylabel("spectrum / its fit\n(mean 1 over 1.0–1.6 µm)")
    _axes[0, 0].legend(fontsize=7.5, loc="upper right")
    fig_ex.tight_layout()
    fig_ex
    return


@app.cell(hide_code=True)
def _(examples, mo, np, nums):
    _chi = "; ".join(
        f"{x['label'].split(',')[0]} {x['preflight_chi2']:.2f} → {x['corrected_chi2']:.2f}" for x in examples
    )
    _level = float(np.median([x["level"] for x in examples]))
    _b = {k: ", ".join(f"{x[f'{k}_binned_rms']:.1f}" for x in examples) for k in ("preflight", "corrected")}
    mo.md(rf"""
    *Figure 13. Four held-out spectra (stars never used to derive the calibration) of different temperature,
    chosen by rule: the highest-S/N F star, K star and late M dwarf (M4 to M6) with a good fit outside block 06003,
    and the highest-S/N star of block 06003, where the correction over-corrects on average. Top: the original
    extraction (pre-flight calibration, grey), the corrected spectrum (orange) and the IRTF template fitted to it
    (black), all divided by the median of the fit. Bottom: each spectrum divided by its own IRTF fit, normalised
    over 1.0 to 1.6 µm; thin: per pixel, thick: median in 0.03 µm bins. The original and corrected spectra are
    fitted separately, so their best templates can differ. χ²ν of the fits, original → corrected: {_chi}.*

    In the top row the corrected spectra lie about {100 * (1 - _level):.0f} % below the original extractions: the
    aperture correction raises the flux by ~7 %, the grey factor lowers it by {100 * (1 - 1 / nums["grey"]):.0f} %.
    In shape, the binned rms of spectrum/fit goes from {_b["preflight"]} % to {_b["corrected"]} % (same order as
    the columns). Below 1.05 µm the spectra of the F star and of both M dwarfs move towards their templates; beyond
    1.6 µm the drop of the F star is removed, while for the M dwarfs the correction slightly overshoots. The K star
    does not change.

    But one spectrum keeps 2 to 3 % of structure that is not the sensitivity: the difference between the star and
    its best template (for example the peak at 1.37 µm in the M dwarfs, at the edge of the water band, or the K
    star's dip at 1.35 µm), plus noise. It is as large as the pattern we remove, so star by star the correction is
    modest; it shows clearly in the median over many stars (Figures 9 and 12), where these differences average
    out. At this level, the star of block 06003 shows no over-correction: its own template mismatch hides the
    ~1 % block effect.

    /// admonition | Conclusions on the sensitivity curve
        type: note

    1. **A new curve can be derived**: $S_\mathrm{{emp}} = G\,K\,S$, with $G = {nums["grey"]:.3f}$, for each detector,
       written for the disperser in `products/roman_disperser/sensitivities-prism-empirical-1042/` (Section 5.5).
       It is {100 * (nums["grey"] - 1):.0f} % higher overall and differs in shape by up to 4 %.
    2. **Its uncertainty is set by the blocks, not by the number of stars**: {100 * nums["k_block"]:.1f} % (up to
       {100 * nums["k_block_max"]:.1f} %) for any one exposure, against {100 * nums["k_stat"]:.2f} % statistical.
    3. **It is worth using**: on stars not used to derive it, it reduces the shape error from
       {100 * nums["blk"]["none"]:.1f} to {100 * nums["blk"]["all blocks"]:.1f} %, in all blocks but one.
    4. **For one spectrum the gain is modest**: the difference between a star and its best template (2 to 3 %)
       is as large as the correction (Figure 13). The calibration matters most for averages over many stars and
       for the flux scale.
    5. **About 1 % is left, and it changes from block to block.** Its cause is not known (Section 5.6); until it
       is, this is the accuracy to expect for the shape of a prism spectrum.
    ///
    """)
    return


@app.cell(hide_code=True)
def _(blocks, mo):
    _rows = "\n".join(
        f"| {r['block'][-5:]} | {r['n_train']} | {r['n_test']} | {100 * r['rms_none']:.2f} |"
        f" {100 * r['rms_all blocks']:.2f} | {100 * r['rms_same block']:.2f} |"
        for r in blocks.iter_rows(named=True)
    )
    mo.md(
        "| block | training spectra | held-out spectra | pre-flight $S$ | empirical $S_\\mathrm{emp}$ |"
        " curve of the same block |\n|---|---|---|---|---|---|\n"
        + _rows
        + "\n\n*Table 1. Cross-validation block by block: residual (%) of the median ratio of each block's"
        " held-out spectra to their templates, rms about 1 over 0.85 to 1.72 µm, after the aperture correction"
        " and the shape correction listed.*"
    )
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _dl = "../data/roman_disperser/sensitivities-prism-empirical-1042"  # copies made by the build script
    _links = ", ".join(f"[detector {_n}]({_dl}/SCA{_n}_prism_sens_emp1042.fits)" for _n in range(1, 19))
    mo.md(rf"""
    ### 5.5 The sensitivity files for the disperser

    `scripts/build_prism_sensitivity_empirical.py` writes one file per detector,
    `products/roman_disperser/sensitivities-prism-empirical-1042/SCA<n>_prism_sens_emp1042.fits`, in the layout of
    the pre-flight files the disperser reads (release `sensitivities-prism-v1` of `roman_disperser_data`,
    {cite("romangrspit2026")}): one binary table with `WAVELENGTH`, `SENSITIVITY` and `ERROR`, on the same
    wavelength grid. The pre-flight files carry no unit keywords; we read them, as our code does
    (`roman_hack.prism.load_sensitivity`), with `WAVELENGTH` in Å and `SENSITIVITY` and `ERROR` in
    (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹, and our files state these units in their column headers. `SENSITIVITY` is
    $S$ as defined in Section 1: a detector row collects $S\,f_\lambda\,|\mathrm{{d}}\lambda/\mathrm{{d}}y|$
    electrons per second, so a simulation multiplies a model $f_\lambda$ by $S$ and the dispersion to predict
    counts, and an extraction divides by them to recover $f_\lambda$. `ERROR` is zero in every row of the
    pre-flight files; in ours it holds our 1σ uncertainty of $K$, the bootstrap and block-to-block scatters
    combined in quadrature, times $G\,S$. These files are version 1 of the calibration, kept for checks: the
    folder has no `sensitivity_map.yaml`, so `roman_disperser` does not read it as it is. For use, take version 2
    from [calibration products](../products.md), whose folders the disperser reads directly.

    **Downloads:** {_links}, or all 18 in one archive,
    [`sensitivities-prism-empirical-1042.tar.gz`]({_dl}/sensitivities-prism-empirical-1042.tar.gz).

    | Column | Content |
    |---|---|
    | `SENSITIVITY` | $G\,K(\lambda)\,S(\lambda)$, with $G = {nums["grey"]:.3f}$ and the pre-flight $S$ of the detector |
    | `ERROR` | $G\,S\,\sigma_K$: statistical and block-to-block uncertainty of $K$ combined (the pre-flight files have zero) |

    Caveats, also in the FITS headers:

    - $K$ is measured from 0.85 to 1.72 µm (keywords `KMIN_UM`, `KMAX_UM`). Outside, it is held at its edge value
      and `ERROR` includes the whole correction $|K_\mathrm{{edge}} - 1|$.
    - The curve refers to the light within ±10 pixels of the trace. For a simulation of the total light it is a
      slight underestimate (by the unmeasured light beyond 10 pixels, Section 3).
    - It does not include the aperture fraction $A_d$ of the ±3-pixel extraction box: an extraction with that box
      still needs it (`roman_hack.calibration.EmpiricalCalibration`).
    - $G$ and $K$ are the same for all detectors; the detector-to-detector flux offsets of Figure 6 (a few
      hundredths of a magnitude) are not corrected.
    - The block-to-block changes of the shape are not modelled; they are what `ERROR` mostly describes. They are
      a drifting ripple, and files with the ripple of each detector and observing block applied are on the
      [time-dependent sensitivity](prism_ripple_1042.md) page (Section 6.3); these time-averaged files stay the
      reference.
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    _refs = "the same in all blocks" if nums["refs_same"] else "different between blocks"
    mo.md(rf"""
    ### 5.6 What changes between blocks?

    The shape changes between blocks, but not because of the data processing: the calibration reference files
    used by the pipeline (dark, gain, linearity, photometry, mask, saturation, read noise) are {_refs}. The
    flat field, which divides out the differences in sensitivity between pixels and across the detector, is not
    applied to spectroscopic data by the Roman exposure pipeline ({cite("stsci_elp")}); the Level 2 files record
    the step as skipped. The source gives no reason; ours is that in a slitless image the wavelength a pixel
    receives depends on the position of each source, so an imaging flat does not apply as it stands. The
    pattern is also the same for bright and faint stars and for all detectors (Section 5.2), which argues
    against two other explanations:

    - **a contaminating bright object** would affect the stars near it or along its trace, not every star of
      every detector in the same way;
    - **a background or stray-light spectrum** left in the data would add the same counts to every star, and so
      change faint stars much more than bright ones.

    What remains is a change of the multiplicative response of the whole focal plane (throughput or detector
    response), or something common to all spectra of an exposure that we have not identified. Figure 14 compares
    the depth of the pattern in each block with what we know of the observations.

    The page [Time-dependent prism sensitivity](prism_ripple_1042.md) takes this further: the difference
    between blocks is a ripple, sinusoidal in $1/\lambda$, whose phase drifts steadily with time at a rate that
    differs between detectors and is reset by the WFI dryout of 20 November 2026. Dryouts warm several telescope
    components to remove "a fraction of the ice from the WFI instrument enclosure" ({cite("stsci2026b")}). This
    is the signature of the thin ice film that STScI reports on all WFI detectors during commissioning
    ({cite("stsci2026b")}), which program 1042 ({cite("stsci2026a")}) was designed to monitor. Light reflected
    at the top and at the bottom of a thin film interferes ({cite("bornwolf1999", "Section 1.6")}), and the
    fringes move as the film grows ([time-dependent sensitivity, Section 2](prism_ripple_1042.md)).
    Interpolated in time within one ice-accumulation period, the ripple predicts the shape of a block to about
    0.5 %, against 1.0 % with $K$.
    """)
    return


@app.cell(hide_code=True)
def _(MUTED, ORANGE, block_props, plt):
    fig_why, (_a, _b) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for _r in block_props.iter_rows(named=True):
        _c = ORANGE if _r["roll"] > 210 else "#257de0"
        _a.scatter(_r["day"], _r["depth"], color=_c, s=40, zorder=3)
        _a.annotate(
            _r["block"],
            (_r["day"], _r["depth"]),
            xytext=(4, -11 if _r["block"] == "03002" else 4),
            textcoords="offset points",
            fontsize=7,
        )
        _b.scatter(_r["sky"], _r["depth"], color=_c, s=40, zorder=3)
    _a.scatter([], [], color=ORANGE, label="roll 225°")
    _a.scatter([], [], color="#257de0", label="roll 202°")
    _a.axhline(1, color=MUTED, lw=0.8)
    _b.axhline(1, color=MUTED, lw=0.8)
    _a.set(xlabel="days since the first exposure", ylabel="depth of the pattern\n(1 = depth of $K$)")
    _b.set(xlabel="median sky level of the block, detector 1 (DN s$^{-1}$)")
    _a.legend(fontsize=8)
    fig_why.tight_layout()
    fig_why
    return


@app.cell(hide_code=True)
def _(block_props, mo, nums):
    _gain = [100 * (1 - r["rms_vs_scaled_K"] / r["rms_vs_K"]) for r in block_props.iter_rows(named=True)]
    mo.md(rf"""
    *Figure 14. Depth of the sensitivity pattern in each observing block against date (left) and sky level
    (right), coloured by roll. The depth is the factor by which $K - 1$ must be multiplied to best match the
    block's curve: 1 is the average, 0 no pattern.*

    The depth ranges from {nums["depth_range"][0]:.2f} to {nums["depth_range"][1]:.2f}. It rises over the first two
    weeks, falls at the change of roll and is lowest in the last block, 38 days after the first. Its correlation
    with date is {nums["rho_depth"]["day"]:+.2f}, with roll {nums["rho_depth"]["roll"]:+.2f} and with sky level
    {nums["rho_depth"]["sky"]:+.2f}, from 9 blocks only. The angle between the pointing and the Sun is
    {nums["sun_range"][0]:.1f}° to {nums["sun_range"][1]:.1f}° in all blocks, so it cannot be tested here.

    A depth alone does not describe the blocks either: scaling $K$ removes only {min(_gain):.0f} to {max(_gain):.0f} % of
    the difference between a block's curve and $K$, so the shape of the pattern changes too.

    **So these data cannot predict the pattern from time, roll, Sun angle or sky level.** We cannot
    assume a time-dependent $K$: 9 blocks, with roll and date partly tied together, are not enough to separate
    them. That needs telemetry (detector and optics temperatures), which is not in the Level 2 files, or a
    program that repeats one field over a longer time. This is the open question of the page.
    """)
    return


@app.cell(hide_code=True)
def _(mo, nums, reference_list, vt):
    _s = "aperture + shape"
    # the reference list is generated from the same table as the in-text links
    _refs = reference_list(
        [
            "allard2012",
            "bohlin2014",
            "bornwolf1999",
            "efron1979",
            "hastie2009",
            "pickles1998",
            "rayner2009",
            "romangrspit2026",
            "spergel2015",
            "stetson1990",
            "stsci2026a",
            "stsci2026b",
            "stsci_crds",
            "stsci_elp",
            "stsci_wfi_quickref",
        ]
    ).replace("\n", "\n    ")
    mo.md(rf"""
    ## 6. What is calibrated, and what is open

    | Term | Status | Accuracy |
    |---|---|---|
    | Aperture fraction $A_d(\lambda)$ | measured per detector, stable between exposures | {100 * nums["ap_exp_nmad"]:.2f} % between exposures |
    | Grey factor $G$ | measured on the training stars | {vt[_s]["dmag_grey"]:+.3f} mag on held-out stars |
    | Shape $K(\lambda)$, one curve | measured on all blocks | {100 * nums["blk"]["all blocks"]:.1f} % rms left per block |
    | Empirical sensitivity $S_\mathrm{{emp}} = G\,K\,S$ | file per detector, for the disperser | ERROR column: {100 * nums["k_block"]:.1f} % typical |
    | Exposure flux term $b$ | measured, not corrected; follows the pointing pattern, possibly the missing flat field ([ripple page, Section 7](prism_ripple_1042.md)) | {100 * nums["b_nmad"]:.1f} % NMAD between exposures |
    | Block-to-block shape change | measured, not corrected; cause unknown | dip depth {nums["feat"]["dip"][0]:.3f} to {nums["feat"]["dip"][1]:.3f} |

    Also not covered: the light beyond ±10 pixels (part of $G$) and the wavelengths outside 0.85 to 1.72 µm.
    Assumed: the IRTF templates are right on average; the three libraries agree on the residual
    ([prism spectra page](prism_spectra_1042.md)), but an error common to all of them would end up in $K$.

    ## 7. How to reproduce

    ```bash
    uv run python scripts/build_prism_aperture.py      # curve of growth, 107 files, about 10 min
    uv run python scripts/build_prism_calibration.py   # calibration and tests, a few minutes
    uv run python scripts/build_prism_sensitivity_empirical.py   # sensitivity files for the disperser
    ```

    The first two need the products of `scripts/build_prism_spectra.py` and `scripts/build_prism_repeats.py`. The outputs
    are deterministic.

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
