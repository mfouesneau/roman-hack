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

    from roman_hack import prism, synphot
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
    L2 = MAST_ROOT / "1042" / "L2"
    FULL = "r0104201001001001001"
    MODEL = PROJECT_ROOT / "products" / "roman_disperser" / "Roman_prism_OpticalModel_v0.8_fpacorr.yaml"
    BANDS = ("F062", "F087", "F106", "F129", "F158", "F184", "F213", "F146")
    return (
        BANDS,
        BLUE,
        FULL,
        INK,
        L2,
        MODEL,
        MUTED,
        ORANGE,
        cite,
        mo,
        np,
        pl,
        plt,
        prism,
        rdm,
        reference_list,
        synphot,
    )


@app.cell(hide_code=True)
def _(FULL, L2, MODEL, np, prism, rdm):
    # Focal plane from the flight WCS of one commissioning exposure: detector corners and a prism trace per
    # detector, in the telescope's (V2, V3) frame (arcsec).
    _edge = np.r_[np.linspace(0, 4087, 20), np.full(20, 4087.0), np.linspace(4087, 0, 20), np.zeros(20)]
    _edge_y = np.r_[np.zeros(20), np.linspace(0, 4087, 20), np.full(20, 4087.0), np.linspace(4087, 0, 20)]
    fpa = {}
    _area = 0.0
    for _s in range(1, 19):
        _w = rdm.open(str(L2 / f"{FULL}_0001_wfi{_s:02d}_prism_cal.asdf")).meta.wcs
        _to = _w.get_transform("detector", "v2v3")
        _v2, _v3 = _to(_edge, _edge_y)
        _tr = prism.PrismTrace.from_model(sca=_s, model_file=MODEL)
        _lam = np.linspace(0.76, 1.8, 30)
        _xt, _yt = (np.asarray(v) for v in _tr(2044.0, 2044.0, _lam))
        _t2, _t3 = _to(_xt, _yt)
        _c2, _c3 = _to(np.array([2044.0]), np.array([2044.0]))
        fpa[_s] = {"v2": _v2, "v3": _v3, "trace": (_t2, _t3), "centre": (float(_c2[0]), float(_c3[0]))}
        _area += 0.5 * abs(np.dot(_v2, np.roll(_v3, 1)) - np.dot(_v3, np.roll(_v2, 1)))
    fpa_area_deg2 = _area / 3600**2
    _sc = []
    for _s in range(1, 19):
        _to = rdm.open(str(L2 / f"{FULL}_0001_wfi{_s:02d}_prism_cal.asdf")).meta.wcs.get_transform(
            "detector", "v2v3"
        )
        _a2, _a3 = _to(np.array([2043.5, 2044.5, 2043.5]), np.array([2043.5, 2043.5, 2044.5]))
        _sc += [np.hypot(_a2[1] - _a2[0], _a3[1] - _a3[0]), np.hypot(_a2[2] - _a2[0], _a3[2] - _a3[0])]
    pixel_scale = (float(np.min(_sc)), float(np.max(_sc)))
    return fpa, fpa_area_deg2, pixel_scale


@app.cell(hide_code=True)
def _(cite, fpa_area_deg2, mo, pixel_scale):
    mo.md(rf"""
    # The Roman Wide Field Instrument, for this project

    /// admonition | BLUF / TL;DR
        type: abstract

    Roman's Wide Field Instrument (WFI) is a 0.28 deg² near-infrared camera: 18 detectors of
    4088 × 4088 active pixels at about 0.11″ per pixel, behind a 2.4 m telescope. One wheel in front of the
    detectors selects what reaches them: one of eight imaging filters (0.48 to 2.3 µm), a **grism**
    (1.00 to 1.93 µm, R ≈ 460 λ/µm) or a **prism** (0.75 to 1.80 µm, R ≈ 80 to 180;
    {cite("rdox_wfi_elements")}). Both dispersers are
    slitless: every source in the field leaves a spectrum on the detector, a few hundred pixels long, at a
    position set by its sky position and wavelength. The data we work with are the commissioning prism
    exposures of program 1042 (EDF-N) and the roman-comm-cat source catalogues. In flight, the Level 2 WCS
    of these exposures gives pixel scales of {pixel_scale[0]:.4f}″ to {pixel_scale[1]:.4f}″ and an active area
    of {fpa_area_deg2:.3f} deg² (nominal 0.11″ and 0.281 deg²).
    ///

    This page is an overview of what the other pages assume. Numbers quoted in the text are pre-flight values
    from the STScI Roman documentation (RDox) and the `roman-technical-information` repository; numbers
    computed on the page come from the files we use (Level 2 WCS, effective-area tables, our corrected prism
    model). Units: wavelength λ in µm, angles in arcsec (″) or degrees, effective area in m².

    ## 1. Telescope, detectors and field of view

    | | |
    |---|---|
    | Telescope | 2.4 m primary, 2.36 m effective aperture (stop) |
    | Detectors | 18 Teledyne H4RG-10 HgCdTe arrays ("SCAs", sensor chip assemblies), 4096 × 4096 pixels of 10 µm, of which 4088 × 4088 see light (a 4-pixel border of reference pixels) |
    | Layout | three rows of six detectors; detector numbers WFI01 to WFI18 |
    | Pixel scale | 0.11″ (nominal); one detector covers about 7.5′ × 7.5′ |
    | Field of view | 0.281 deg² of active pixels (0.320 deg² including the gaps), about 0.8° × 0.4° |
    | Position | off-axis: the field centre is 0.496° from the telescope boresight |
    | Wavelength range | 0.48 to 2.3 µm (filters); detector cut-off near 2.5 µm |

    The 4-pixel border of each detector does not see light
    ([MAST, WFI triplet test data](https://archive.stsci.edu/missions-and-data/roman/wfi-triplet-test-data)):
    these reference pixels track the drift of the bias, which the pipeline then removes from the light-sensitive pixels
    ({cite("mosby2020")}). **Persistence:** a bright source leaves a faint afterimage on the detector that
    decays about as $1/t$ over the following exposures
    ([RDox, non-ideal detector effects](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors/non-ideal-detector-effects)),
    so where few exposures overlap it can survive as a spurious source in a catalogue.

    The figure draws the 18 detectors with the flight WCS of the commissioning exposure
    `{"r0104201001001001001"}`, in the telescope frame (V2, V3; arcsec). On each detector, the arrow is the
    prism spectrum of a star at the detector centre, from 0.76 µm (tail) to 1.8 µm (head), from our
    corrected trace model ([prism trace correction](analysis/prism_trace_correction_fpa.md)).
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, INK, MUTED, ORANGE, fpa, plt):
    fig_fpa, _ax = plt.subplots(figsize=(9, 5.2))
    for _s, _d in fpa.items():
        _ax.fill(_d["v2"], _d["v3"], color=BLUE if _s != 1 else ORANGE, alpha=0.12, lw=0)
        _ax.plot(_d["v2"], _d["v3"], color=BLUE if _s != 1 else ORANGE, lw=1)
        _t2, _t3 = _d["trace"]
        _ax.annotate(
            "",
            xy=(_t2[-1], _t3[-1]),
            xytext=(_t2[0], _t3[0]),
            arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.2},
        )
        _c2, _c3 = _d["centre"]
        _ax.text(_c2 + 120, _c3 + 120, str(_s), fontsize=9, color=MUTED)
    _ax.set(xlabel="V2 (arcsec)", ylabel="V3 (arcsec)", aspect="equal")
    _ax.invert_xaxis()
    _ax.set_title("WFI focal plane from the Level 2 WCS (SCA 1 in orange)", loc="left", fontsize=10)
    fig_fpa.tight_layout()
    fig_fpa
    return


@app.cell(hide_code=True)
def _(BANDS, np, pl, synphot):
    _rows = []
    for _b in (*BANDS, "Prism", "Grism_1stOrder"):
        _bp = synphot.roman_bandpass(_b)
        _w, _r = _bp.wave, _bp.response
        _half = _w[_r > 0.5 * _r.max()]
        _rows.append(
            {
                "element": _b.replace("_1stOrder", " (1st order)"),
                "half-maximum range (µm)": f"{_half.min():.3f}–{_half.max():.3f}",
                "pivot (µm)": round(float(np.sqrt(np.trapezoid(_r * _w, _w) / np.trapezoid(_r / _w, _w))), 3),
                "peak effective area (m²)": round(float(_r.max()), 2),
            }
        )
    band_table = pl.DataFrame(_rows)
    return (band_table,)


@app.cell(hide_code=True)
def _(band_table, cite, mo):
    mo.md(rf"""
    ## 2. Imaging filters

    Eight filters: six contiguous medium bands from 0.48 to 2.0 µm (F062 to F184), F213 at the red end and
    a wide band F146 (0.93 to 2.0 µm) for the faintest sources. Names give the central wavelength in units
    of 10 nm. The effective area $A(\lambda)$ is the collecting area of the telescope multiplied by the
    throughput of mirrors, filter and detector quantum efficiency: it converts a photon flux density into a
    count rate. The table and figure come from the version 8 effective-area tables (`roman-technical-information`,
    2024-03-01), averaged over the 18 detectors; "half-maximum range" is where the effective area exceeds
    half its peak, and the pivot wavelength is
    $\lambda_p = \sqrt{{\int A\lambda\,d\lambda / \int A\lambda^{{-1}}\,d\lambda}}$, the wavelength at which
    band-averaged $f_\nu$ and $f_\lambda$ convert as $f_\nu = f_\lambda \lambda_p^2 / c$ for any spectrum
    ({cite("tokunaga2005")}). Other sources give
    widths with other definitions (full filter edges, FWHM or an RMS width): compare like with like.

    {mo.as_html(band_table)}

    The catalogues we use (roman-comm-cat) list F062, F087, F106, F129, F146, F158, F184 and F213
    fluxes, depending on the field ([dataset page](datasets/roman_comm_cat.md)).
    """)
    return


@app.cell(hide_code=True)
def _(BANDS, BLUE, INK, MUTED, ORANGE, np, plt, synphot):
    fig_bands, _ax = plt.subplots(figsize=(9.5, 4))
    _shades = plt.cm.Blues
    for _k, _b in enumerate(BANDS):
        _bp = synphot.roman_bandpass(_b)
        _wide = _b == "F146"
        _ax.plot(
            _bp.wave,
            _bp.response,
            color=MUTED if _wide else _shades(0.45 + 0.5 * _k / 7),
            lw=1.2,
            ls="--" if _wide else "-",
        )
        _ax.text(
            float(
                np.sqrt(
                    np.trapezoid(_bp.response * _bp.wave, _bp.wave)
                    / np.trapezoid(_bp.response / _bp.wave, _bp.wave)
                )
            ),
            2.78 if _wide else 0.12 + 0.18 * (_k % 2),
            _b,
            ha="center",
            fontsize=8,
            color=INK if not _wide else MUTED,
        )
    for _b, _c, _lab in (("Prism", ORANGE, "prism"), ("Grism_1stOrder", BLUE, "grism (1st order)")):
        _bp = synphot.roman_bandpass(_b)
        _ax.fill_between(_bp.wave, 0, _bp.response, color=_c, alpha=0.15, lw=0)
        _ax.plot(_bp.wave, _bp.response, color=_c, lw=1.5, label=_lab)
    _ax.set(xlabel="wavelength (µm)", ylabel="effective area (m²)", xlim=(0.4, 2.45), ylim=(0, 3.1))
    _ax.legend(loc="upper right", fontsize=8)
    _ax.set_title("WFI effective areas (v8 tables, mean of 18 detectors)", loc="left", fontsize=10)
    fig_bands.tight_layout()
    fig_bands
    return


@app.cell(hide_code=True)
def _(MODEL, np, prism):
    _tr = prism.PrismTrace.from_model(sca=1, model_file=MODEL)
    disp_lam = np.linspace(0.76, 1.8, 300)
    _x, _y = (np.asarray(v) for v in _tr(2044.0, 2044.0, disp_lam))
    disp_A_per_px = np.abs(np.gradient(disp_lam, _y)) * 1e4
    prism_R = disp_lam * 1e4 / (2 * disp_A_per_px)
    prism_length_px = float(np.ptp(_y))
    return disp_A_per_px, disp_lam, prism_R, prism_length_px


@app.cell(hide_code=True)
def _(cite, disp_lam, mo, prism_R, prism_length_px):
    mo.md(rf"""
    ## 3. Slitless spectroscopy: prism and grism

    | | Prism (P127) | Grism (G150) |
    |---|---|---|
    | Wavelength range | 0.75–1.80 µm | 1.00–1.93 µm |
    | Resolving power (per 2 pixels) | R ≈ 80–180, highest in the blue | R ≈ 461 λ/µm, i.e. about 460–890 |
    | Dispersion direction (on-axis, detector) | −Y | +Y |
    | Main survey use | supernova spectra, High Latitude Time Domain Survey | galaxy redshifts (Hα, [O III]), High Latitude Wide Area Survey |

    The prism range and resolving power in the table are those of the RDox optical-elements page
    ({cite("rdox_wfi_elements")}). The RDox Prism page gives on-axis laboratory values of 760–1800 nm and
    R ≈ 100–180 per 2-pixel resolution element
    ([RDox, prism](https://roman-docs.ipac.caltech.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/prism);
    {cite("bray2024")}); our corrected trace model gives its own values below. The grism resolving power
    differs between sources (R = 451, 461, "~600", 475–900); we quote the
    repository value. Neither element has a slit: each disperses the whole field. In a slit spectrograph the
    slit fixes which source the instrument observes and where each wavelength lands. Without a slit, the source's own
    position on the sky plays that role, so we know the wavelength scale of each spectrum only once we know its
    direct (undispersed) position. Each source produces a trace whose position depends on the
    source's position in the field and on wavelength. Traces of neighbouring sources overlap and contaminate
    each other, and the dispersed sky of the whole band falls on every pixel. The image width of a source
    also sets the spectral resolution: an extended source smears its own spectrum ({cite("kummel2009")}).
    This is why our prism analyses use isolated stars ([prism spectra](analysis/prism_spectra_1042.md)).

    A prism disperses non-linearly, because the refractive index of glass changes faster with wavelength
    in the blue than in the red (normal dispersion; {cite("bornwolf1999")}). A grism adds a grating, whose
    dispersion is close to linear in wavelength. On our corrected model of SCA 1, a trace from 0.76 to 1.8 µm is
    {prism_length_px:.0f} pixels long, and the resolving power per two pixels falls from
    {prism_R[0]:.0f} at 0.76 µm to a minimum of {prism_R.min():.0f} near {disp_lam[prism_R.argmin()]:.1f} µm,
    then rises slightly to {prism_R[-1]:.0f} at 1.8 µm (figure). The `roman_disperser` optical model
    describes the trace position; on these data we had to correct it by tens to hundreds of pixels
    ([prism trace correction](analysis/prism_trace_correction_fpa.md)).
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, ORANGE, disp_A_per_px, disp_lam, plt, prism_R):
    fig_disp, (_a, _b) = plt.subplots(1, 2, figsize=(9, 3.4))
    _a.plot(disp_lam, disp_A_per_px, color=BLUE)
    _a.set(xlabel="wavelength (µm)", ylabel="Å per pixel")
    _a.set_title("prism dispersion, SCA 1", loc="left", fontsize=10)
    _b.plot(disp_lam, prism_R, color=ORANGE)
    _b.set(xlabel="wavelength (µm)", ylabel="R per 2 pixels")
    _b.set_title("prism resolving power, SCA 1", loc="left", fontsize=10)
    fig_disp.tight_layout()
    fig_disp
    return


@app.cell(hide_code=True)
def _(FULL, L2, cite, mo, rdm, reference_list):
    # papers come from the shared reference table (roman_hack.references), with links to the documents
    _refs = reference_list(
        [
            "spergel2015",
            "mosby2020",
            "tokunaga2005",
            "kummel2009",
            "bornwolf1999",
            "offenberg2001",
            "anderson2011",
            "rdox_wfi_elements",
            "rdox_wfi_description",
            "stsci_wfi_quickref",
            "rdox_coordinates",
            "bray2024",
            "stsci_elp",
        ]
    ).replace("\n", "\n    ")
    _m = rdm.open(str(L2 / f"{FULL}_0001_wfi01_prism_cal.asdf")).meta
    mo.md(rf"""
    *Figure: dispersion and resolving power of the prism along a trace at the centre of SCA 1, from the
    corrected trace model; R is λ divided by the wavelength range of two pixels (the PSF is about two pixels
    wide).*

    ## 4. Readout and Level 2 data

    The WFI reads its detectors non-destructively during the exposure ("up the ramp"): each read measures the
    charge collected so far without resetting the pixel, so the signal of a pixel grows as a ramp whose slope
    is the count rate. On board, the electronics average groups of reads into **resultants**, following a MultiAccum (MA)
    table; the ground pipeline fits the ramp of resultants of each pixel and returns a count rate. Fitting
    the whole ramp lowers the read noise compared with a single difference of two reads, and a cosmic ray
    shows as a step in the ramp: the fit detects it, flags the pixel (`JUMP_DET`), splits the ramp at the
    step and fits the segments on either side ({cite("offenberg2001")}; {cite("anderson2011")};
    [romancal ramp fitting](https://roman-pipeline.readthedocs.io/en/latest/roman/ramp_fitting/ols-description.html)).
    The read time is 3.16 s for imaging and 5.14 s for
    spectroscopy (current MA tables); our prism files report `frame_time` = {_m.exposure.frame_time} s,
    `{_m.exposure.ma_table_name}` with {_m.exposure.nresultants} resultants, for an exposure time of
    {_m.exposure.exposure_time:.0f} s.

    Level 2 `_cal` files hold the count-rate image (`data`), its error (`err`), a data-quality bit mask (`dq`;
    bits listed in the [romancal data quality flags](https://roman-pipeline.readthedocs.io/en/latest/roman/references_general/references_general.html))
    and a GWCS (`meta.wcs`) from pixels to the sky through the telescope frame (V2, V3). For the prism files
    of this release, the data stay in DN/s (`meta.cal_step.flux` is INCOMPLETE) and the pipeline skips the flat
    field: it does not apply the flatfield reference file to data obtained in spectroscopic mode ({cite("stsci_elp")}).
    **Why slitless data are not flat-fielded as images.** A flat field corrects the pixel-to-pixel
    sensitivity, which depends on wavelength. In an imaging flat each pixel sees one band; in a slitless
    image the wavelength a pixel receives depends on the position of each source, so an imaging flat does
    not apply as it stands. Slitless extraction software instead flat-fields each pixel during extraction,
    at the wavelength assigned to it from the trace model ({cite("kummel2009")}). A DN (data number) is the unit of the analogue-to-digital converter; converting
    to electrons needs the gain of each detector, from the CRDS reference file named in the file's metadata
    (`meta.ref_file.gain`; 1.6 to 2.1 e⁻/DN for these detectors, about 1.8 typical).

    ## 5. Where this project uses it

    - [roman-comm-cat v0.1](datasets/roman_comm_cat.md): source catalogues from WFI imaging, in the bands
      above.
    - [Prism exposure (program 1042)](datasets/mast_l2_prism_1042.md): the slitless prism data on EDF-N.
    - [Prism trace correction, all detectors](analysis/prism_trace_correction_fpa.md): where the traces
      really fall on the 18 detectors, and how stable they are.
    - [Prism spectra of EDF-N stars](analysis/prism_spectra_1042.md): extraction and flux calibration.

    ## References

    - STScI, Roman Documentation (RDox), further pages:
      [MultiAccum tables](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-multiaccum-ma-tables),
      [prism](https://roman-docs.ipac.caltech.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/prism),
      [non-ideal detector effects](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors/non-ideal-detector-effects).
    - STScI, romancal documentation:
      [ramp fitting](https://roman-pipeline.readthedocs.io/en/latest/roman/ramp_fitting/ols-description.html),
      [data quality flags](https://roman-pipeline.readthedocs.io/en/latest/roman/references_general/references_general.html).
    - MAST, [WFI triplet test data](https://archive.stsci.edu/missions-and-data/roman/wfi-triplet-test-data)
      (reference pixels).
    - [roman-technical-information](https://github.com/RomanSpaceTelescope/roman-technical-information):
      effective areas (v8, 2024-03-01), filter and disperser parameters.
    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
