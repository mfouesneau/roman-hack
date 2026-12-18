import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from roman_hack import repeats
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
    LAM = np.linspace(0.84, 1.72, 89)  # µm, grid of the shape comparison
    BIG = 1.5  # px, |along-dispersion offset| above which an exposure counts as strongly shifted
    return BIG, BLUE, LAM, MUTED, ORANGE, PRODUCTS, cite, mo, np, pl, plt, reference_list, repeats


@app.cell(hide_code=True)
def _(BIG, LAM, PRODUCTS, np, pl, repeats):
    rep = pl.read_parquet(PRODUCTS / "prism_repeats_1042.parquet")
    on = rep.filter(pl.col("offset"))
    sca1 = {k: rep.filter((pl.col("sca") == 1) & (pl.col("offset") == k)) for k in (True, False)}
    shape = {}
    _shifted = sca1[True].filter(pl.col("dy_offset").abs() > BIG)["exposure"].unique().to_list()
    for _k, _t in sca1.items():
        _r, _e, _x = repeats.shape_ratios(_t, LAM)
        _big = np.isin(_x, _shifted)
        shape[_k] = {
            "nmad": repeats.nmad(_r, axis=0),
            "expected": np.nanmedian(_e, axis=0),
            "n": _r.shape[0],
            "big_median": np.nanmedian(_r[_big], axis=0),
            "n_big": int(_big.sum()),
        }
    spectra, terms = repeats.flux_terms(on)
    spectra = spectra.with_columns(
        noise=pl.Series(
            [
                repeats.band_noise(w, f, e)
                for w, f, e in zip(spectra["wavelength"], spectra["flux"], spectra["error"], strict=True)
            ]
        )
    )
    meta = (
        pl.read_parquet(PRODUCTS / "prism_stability_1042.parquet")
        .group_by("exposure")
        .agg(pl.col("mjd", "jitter_major").first())
    )
    terms = (
        terms.join(meta, on="exposure", how="left")
        .with_columns(bc=pl.col("b") - pl.col("b").mean().over("sca"))
        .sort("mjd", "sca")
    )
    _wide = terms.pivot(on="sca", index="exposure", values="bc").drop_nulls()
    _m = _wide.select([str(s) for s in (1, 7, 9, 16, 18)]).to_numpy()
    _loo = (_m.sum(axis=1, keepdims=True) - _m) / 4
    _t1 = terms.filter(pl.col("sca") == 1)
    _epochs = on.group_by("id", "sca").len()
    nums = {
        "n_files": rep.select("exposure", "sca").unique().height,
        "n_spectra": on.height,
        "n_multi": int((_epochs["len"] >= 2).sum()),
        "n5_sca1": int(_epochs.filter((pl.col("sca") == 1) & (pl.col("len") >= 5)).height),
        "max_epochs": int(_epochs["len"].max()),
        "raw": float(repeats.nmad((spectra["lnf"] - spectra["a"]).to_numpy())),
        "res": float(repeats.nmad(spectra["res"].to_numpy())),
        "b1_nmad": float(repeats.nmad(_t1["bc"].to_numpy())),
        "b1_range": (float(_t1["bc"].min()), float(_t1["bc"].max())),
        "n_all5": _wide.height,
        "loo": [float(np.corrcoef(_m[:, k], _loo[:, k])[0, 1]) for k in range(5)],
        "jit": _t1.sort("jitter_major").row(-1, named=True),
        # spectra excluded from the flux model because their mean band flux is not positive
        "n_nonpos": int(
            sum(not (repeats.band_flux(w, f) > 0) for w, f in zip(on["wavelength"], on["flux"], strict=True))
        ),
    }
    # large-scale flat field: residuals in 512-pixel cells of detector 1, two independent halves of the stars
    _q = spectra.filter(pl.col("sca") == 1).with_columns(
        cell=(pl.col("x") // 512).cast(pl.Int32) * 8 + (pl.col("y") // 512).cast(pl.Int32),
        half=pl.col("id").hash(seed=0) % 2,
    )
    _c = (
        _q.group_by("cell", "half")
        .agg(pl.col("res").median(), pl.len())
        .filter(pl.col("len") >= 8)
        .pivot(on="half", index="cell", values="res")
        .drop_nulls()
    )
    _h0, _h1 = _c["0"].to_numpy(), _c["1"].to_numpy()
    nums["cells"] = {
        "n": len(_h0),
        "nmad": float(repeats.nmad(np.r_[_h0, _h1])),
        "corr": float(np.corrcoef(_h0, _h1)[0, 1]),
    }
    return nums, on, shape, spectra, terms


@app.cell(hide_code=True)
def _(BIG, cite, mo, np, nums, shape):
    _floor = nums["res"]
    _j = nums["jit"]
    mo.md(rf"""
    # Repeat prism spectra across exposures

    /// admonition | BLUF / TL;DR
        type: abstract

    We extracted the isolated EDF-N stars in every program 1042 prism file on disk ({nums["n_files"]} files:
    detector 1 of all 90 exposures and the four corner detectors of 17 of them), with the trace shifted by
    the offset measured for each exposure. {nums["n_multi"]} stars appear at least twice on the same
    detector, up to {nums["max_epochs"]} times.

    - **Shape.** Normalised to the star's median spectrum, a spectrum repeats to
      {100 * float(np.nanmedian(shape[True]["nmad"])):.1f} % per 0.01 µm (median over
      wavelength), against {100 * float(np.nanmedian(shape[True]["expected"])):.1f} %
      expected from the Level 2 errors. Without the per-exposure offset, the {shape[False]["n_big"]} spectra
      of exposures shifted by more than {BIG:g} px show a wavelength-shift signature
      ({100 * (shape[False]["big_median"][9] - 1):+.1f} % at 0.93 µm, {100 * (shape[False]["big_median"][-1] - 1):+.1f} % at 1.72 µm);
      with it, {100 * (shape[True]["big_median"][9] - 1):+.1f} % and {100 * (shape[True]["big_median"][-1] - 1):+.1f} %.
    - **Flux scale.** A star's mean flux (1.0 to 1.6 µm) scatters by {100 * nums["raw"]:.1f} % between
      exposures. Most of it is one term per exposure, shared by the stars of the exposure and by the
      detectors of the focal plane: {100 * nums["b1_nmad"]:.1f} % (NMAD) on detector 1, from
      {100 * nums["b1_range"][0]:+.1f} to {100 * nums["b1_range"][1]:+.1f} %. The exposure with the largest
      guiding jitter ({_j["jitter_major"]:.0f} mas) is {100 * abs(_j["bc"]):.1f} % faint on detector 1, but the
      curve of growth on the [calibration page](prism_calibration_1042.md) shows that the box loses too little
      extra light to explain it: the term is not an aperture effect, and its cause is not identified.
    - **What is left.** {100 * _floor:.2f} % per spectrum: the photon noise plus a floor of about 0.5 % at all
      magnitudes. Averaged over 512-pixel cells of detector 1 it drops to {100 * nums["cells"]["nmad"]:.2f} %:
      the skipped flat field does not matter at that scale.

    For a calibration: fit the along-dispersion offset per exposure, fit one flux term per exposure (or
    tie it to the PSF), and expect a 0.5 % floor per spectrum.
    ///

    **Inputs.** `products/roman_disperser/prism_repeats_1042.parquet`, written by
    `scripts/build_prism_repeats.py` from the Level 2 files of program 1042 ({cite("stsci2026a")}; see the
    [prism exposure page](../datasets/mast_l2_prism_1042.md)), with the corrected trace model of the
    [focal-plane correction](prism_trace_correction_fpa.md), the per-exposure offsets of the
    [trace stability page](prism_stability_1042.md), and the gain and flux calibration of the
    [prism spectra page](prism_spectra_1042.md) (IRTF fits). Analysis functions: `roman_hack.repeats`.

    **Notation.** $F$: mean $f_\lambda$ of a spectrum between 1.0 and 1.6 µm. Flux model
    $\ln F_{{ikd}} = a_i + b_{{kd}} + \epsilon_{{ikd}}$ for star $i$ in exposure $k$ on detector $d$ (in one exposure a
    star falls on one detector, so $i$ and $k$ set $d$): star term $a$, exposure term $b$, residual
    $\epsilon$ (natural log, so a fractional difference). Shape ratio: a spectrum divided by its star's median spectrum and normalised to 1 over 1.0 to 1.6 µm. NMAD:
    $1.4826\times$ the median absolute deviation.
    """)
    return


@app.cell(hide_code=True)
def _(mo, nums):
    mo.md(rf"""
    ## 1. The data

    `scripts/build_prism_repeats.py` runs the extraction of the [prism spectra page](prism_spectra_1042.md)
    on every file: the same isolated-star selection, box, background, gain and pre-flight sensitivity. It
    shifts the trace model by the exposure's offset, the median residual of its stars against the corrected
    model ([trace stability](prism_stability_1042.md)), averaged over the detectors measured for that
    exposure. It also extracts detector 1 without the offset. This gives {nums["n_spectra"]} spectra with
    the offset. Because of the dithers, a star usually lands on a given detector only a few times;
    {nums["n5_sca1"]} stars have five or more spectra on detector 1.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, np, on, pl, plt):
    _counts = on.filter(pl.col("sca") == 1).group_by("id").agg(pl.len(), pl.col("m146").first())
    _id = _counts.filter(pl.col("m146") > 18.5).sort("len", descending=True)["id"][0]
    _t = on.filter((pl.col("sca") == 1) & (pl.col("id") == _id))
    _g = np.linspace(0.8, 1.76, 300)
    _f = np.array(
        [
            np.interp(_g, np.asarray(w), np.asarray(f), left=np.nan, right=np.nan)
            for w, f in zip(_t["wavelength"], _t["flux"], strict=True)
        ]
    )
    _med = np.nanmedian(_f, axis=0)
    fig_star, (_a, _b) = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True, height_ratios=[2, 1])
    for _row in _f:
        _a.plot(_g, _row / 1e-19, color=BLUE, lw=0.6, alpha=0.35)
        _b.plot(_g, _row / _med, color=BLUE, lw=0.6, alpha=0.35)
    _a.plot(_g, _med / 1e-19, color=ORANGE, lw=1.6, label="median")
    _a.plot([], [], color=BLUE, lw=0.8, label=f"{_t.height} exposures")
    _a.set(
        ylabel=r"$f_\lambda$ (10$^{-19}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)",
        title=f"star {_id}, detector 1, m146 = {_t['m146'][0]:.1f}",
    )
    _a.set_ylim(bottom=0)
    _a.legend(loc="upper right", fontsize=8)
    _b.axhline(1, color=MUTED, lw=0.8)
    _b.set(xlabel="wavelength (µm)", ylabel="spectrum / median", ylim=(0.85, 1.15), xlim=(0.8, 1.76))
    fig_star.tight_layout()
    fig_star
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 1. The detector-1 star with the most spectra among those fainter than m146 = 18.5: every
    calibrated spectrum (blue) and their median (orange); bottom, each spectrum over the median. Both the
    overall level and the shape vary by about 1 to 2 % from exposure to exposure. The isolated spikes are
    cosmic rays or hot pixels left unmasked in one exposure; with repeated spectra we can reject them.*

    ## 2. Shape and the per-exposure offset

    Dividing each spectrum by its star's median spectrum and normalising over 1.0 to 1.6 µm removes the
    star and the overall flux scale; what remains is noise and anything that changes the shape between
    exposures. A wrong along-dispersion offset assigns wrong wavelengths to the detector rows, which
    shows up where the sensitivity or the spectrum changes fast: at both ends of the range and across the
    water band.
    """)
    return


@app.cell(hide_code=True)
def _(BIG, BLUE, LAM, MUTED, ORANGE, plt, shape):
    fig_shape, (_a, _b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    _a.plot(LAM, 100 * shape[True]["nmad"], color=BLUE, label="with offset")
    _a.plot(LAM, 100 * shape[False]["nmad"], color=ORANGE, lw=1.3, label="without offset")
    _a.plot(
        LAM, 100 * shape[True]["expected"], color=MUTED, lw=1.2, ls="--", label="expected (Level 2 errors)"
    )
    _a.set(
        xlabel="wavelength (µm)",
        ylabel="scatter of shape ratio (%, NMAD)",
        ylim=(0, 7),
        title=f"detector 1, {shape[True]['n']} spectra",
    )
    _a.legend(fontsize=8)
    _b.plot(LAM, 100 * (shape[True]["big_median"] - 1), color=BLUE, label="with offset")
    _b.plot(LAM, 100 * (shape[False]["big_median"] - 1), color=ORANGE, lw=1.3, label="without offset")
    _b.axhline(0, color=MUTED, lw=0.8)
    _b.set(
        xlabel="wavelength (µm)",
        ylabel="median shape ratio − 1 (%)",
        ylim=(-3, 3.5),
        title=f"exposures shifted by > {BIG:g} px ({shape[True]['n_big']} spectra)",
    )
    _b.legend(fontsize=8)
    fig_shape.tight_layout()
    fig_shape
    return


@app.cell(hide_code=True)
def _(mo, shape):
    mo.md(rf"""
    *Figure 2. Left: scatter of the shape ratio against wavelength for the detector-1 stars with at least five
    spectra, with and without the per-exposure offset, and the median fractional error of the spectra.
    Right: median shape ratio of the spectra from exposures whose along-dispersion offset exceeds 1.5 px.*

    Over most of the range the shape repeats to about 2 %, 0.5 % above the noise. The offset makes little
    difference on average, since most exposures move by less than a pixel, but for the strongly shifted
    exposures it removes a tilt of the spectrum: without it, they come out
    {100 * abs(shape[False]["big_median"][16] - 1):.1f} % faint at 1.0 µm and
    {100 * (shape[False]["big_median"][-1] - 1):.1f} % bright at 1.72 µm, where the sensitivity falls
    steeply. Below 0.9 µm the scatter rises to 4 to 6 % for all settings: the sensitivity is low and
    changes fast there, so the calibrated flux is noisy.
    """)
    return


@app.cell(hide_code=True)
def _(cite, mo, nums):
    mo.md(rf"""
    ## 3. Flux scale: one term per exposure

    We fit $\ln F_{{ikd}} = a_i + b_{{kd}}$ to the {nums["n_multi"]} stars seen at least twice
    (`repeats.flux_terms`, alternating medians). We leave out {nums["n_nonpos"]} of the {nums["n_spectra"]}
    spectra because their mean flux over 1.0 to 1.6 µm is zero or negative: failed extractions (the
    background bands or a neighbour carry more light than the box, or the catalogue source shows no
    spectrum), most of them one catalogue source that never shows a usable spectrum. The star-to-star
    scatter between exposures drops from {100 * nums["raw"]:.1f} % to {100 * nums["res"]:.2f} % once each
    exposure and detector has its own term. On detector 1 the term spans
    {100 * nums["b1_range"][0]:+.1f} to {100 * nums["b1_range"][1]:+.1f} % (NMAD
    {100 * nums["b1_nmad"]:.1f} %). Each star falls on one detector only, so the star terms absorb a
    constant per detector; Figure 3 compares detectors after subtracting each one's mean.

    In the {nums["n_all5"]} exposures with all five detectors, the focal plane shares the term: the
    term of detectors 1, 7, 16 and 18 correlates with the mean of the other four at
    {min(nums["loo"][k] for k in (0, 1, 3, 4)):.2f} to {max(nums["loo"][k] for k in (0, 1, 3, 4)):.2f}.
    Detector 9 does not follow ({nums["loo"][2]:+.2f}); in particular it shows no deficit in the high-jitter
    exposure. A term common to the field points to the exposure (throughput, or the state of the image) rather
    than to the individual detectors. Guiding jitter smears the PSF during the exposure. Only the jitter
    across the dispersion widens the profile relative to the box, and a box of fixed width then loses
    light; jitter along the dispersion smears the spectrum in wavelength instead. The curve of growth (the
    enclosed flux as a function of box width, the analogue of the aperture growth curve of
    {cite("stetson1990")}) measures that loss. The fraction of light inside the box hardly changes between
    exposures, even for the high-jitter one ([calibration page](prism_calibration_1042.md)), so the
    exposure term is not an aperture effect.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, nums, pl, plt, terms):
    from astropy.time import Time

    fig_terms, _ax = plt.subplots(figsize=(10, 3.8))
    _marks = {
        1: ("o", BLUE, 22),
        7: ("s", MUTED, 18),
        9: ("^", MUTED, 18),
        16: ("v", MUTED, 18),
        18: ("D", MUTED, 16),
    }
    _t0 = float(terms["mjd"].min())
    for _s, (_m, _c, _z) in _marks.items():
        _t = terms.filter(pl.col("sca") == _s)
        _ax.scatter(
            _t["mjd"] - _t0,
            100 * _t["bc"],
            marker=_m,
            s=_z,
            color=_c,
            label=f"SCA {_s}",
            zorder=3 if _s == 1 else 2,
        )
    _j = nums["jit"]
    _ax.annotate(
        f"jitter {_j['jitter_major']:.0f} mas",
        (
            _j["mjd"] - _t0,
            100 * terms.filter((pl.col("exposure") == _j["exposure"]) & (pl.col("sca") == 1))["bc"][0],
        ),
        xytext=(12, -4),
        textcoords="offset points",
        color=ORANGE,
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": ORANGE},
    )
    _ax.axhline(0, color=MUTED, lw=0.8)
    _ax.set(
        xlabel=f"days since {Time(_t0, format='mjd').iso[:10]}",
        ylabel="exposure flux term (%)",
    )
    _ax.legend(loc="lower right", fontsize=8, ncols=5)
    fig_terms.tight_layout()
    fig_terms
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    *Figure 3. Exposure flux term $b$ (each detector's mean removed), against time. Blue: detector 1 (all 90
    exposures); grey: the four corner detectors. Exposures within a block are minutes apart, so they
    overlap at this scale.*

    ## 4. What is left: noise, and a 0.5 % floor
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, MUTED, ORANGE, np, pl, plt, repeats, spectra):
    _edges = np.arange(17.5, 20.76, 0.5)
    _mid = 0.5 * (_edges[1:] + _edges[:-1])
    _obs, _exp = [], []
    for _lo, _hi in zip(_edges[:-1], _edges[1:], strict=True):
        _s = spectra.filter((pl.col("m146") >= _lo) & (pl.col("m146") < _hi))
        _obs.append(100 * repeats.nmad(_s["res"].to_numpy()))
        _exp.append(100 * float(_s["noise"].median()))
    _obs, _exp = np.array(_obs), np.array(_exp)
    floor_pct = float(np.sqrt(np.nanmedian(np.clip(_obs**2 - _exp**2, 0, None))))
    fig_floor, _ax = plt.subplots(figsize=(6.4, 3.8))
    _ax.plot(_mid, _obs, "o-", color=BLUE, label="residual scatter (NMAD)")
    _ax.plot(_mid, _exp, "s--", color=MUTED, lw=1.2, label="photon and read noise (Level 2 errors)")
    _ax.plot(_mid, np.hypot(_exp, floor_pct), color=ORANGE, lw=1.2, label=f"noise ⊕ {floor_pct:.2f} % floor")
    _ax.set(xlabel="catalogue m146 (AB)", ylabel="flux residual per spectrum (%)", ylim=(0, None))
    _ax.legend(fontsize=8)
    fig_floor.tight_layout()
    fig_floor
    return (floor_pct,)


@app.cell(hide_code=True)
def _(floor_pct, mo, nums, reference_list):
    _refs = reference_list(["stetson1990", "stsci2026a"]).replace("\n", "\n    ")
    mo.md(rf"""
    *Figure 4. Residual of the flux model per spectrum against magnitude (all detectors), the noise expected
    from the Level 2 errors, and that noise plus a constant floor in quadrature.*

    The residual follows the noise plus a floor of {floor_pct:.2f} % at all magnitudes. The floor is not the
    flat field at large scales: averaged over {nums["cells"]["n"]} cells of 512 × 512 pixels on detector 1,
    the residuals scatter by {100 * nums["cells"]["nmad"]:.2f} %, and two independent halves of the stars agree
    only weakly (correlation {nums["cells"]["corr"]:.2f}). Candidates at the pixel scale are the
    flat field itself (skipped in these files), where the star falls within a pixel relative to the box
    edges (the PSF core is comparable to a 0.11″ pixel, so undersampled, and the box sums bilinear samples on
    the model path; the captured fraction, and the detector's response within a pixel, then depend on
    where the trace centre falls within a pixel), and faint neighbours whose traces overlap the box.

    ## 5. Consequences for the calibration

    - **Wavelengths.** Use the per-exposure along-dispersion offset; it matters at the 2 % level for the
      strongly shifted exposures and at the blue and red ends.
    - **Flux scale.** The pre-flight calibration plus gain is stable to about 1 % between exposures, but each
      exposure needs its own scale. The exposure term is common to the focal plane and is not an aperture
      effect; the [calibration page](prism_calibration_1042.md) tests the aperture, the sky level and time.
    - **Flat field.** Not needed at the percent level for these box extractions.
    - **Shape.** The repeatability (2 % per 0.01 µm) is far below the 3 to 6 % calibration-shape errors
      found against templates on the [prism spectra page](prism_spectra_1042.md), so we can measure and
      correct those from many exposures.

    ## 6. How to reproduce

    ```bash
    uv run python scripts/prism_stability_1042.py                 # per-exposure offsets, detector 1
    uv run python scripts/prism_stability_1042.py --scas 7 9 16 18
    uv run python scripts/build_prism_repeats.py                  # 158 files, about 5 min
    ```

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
