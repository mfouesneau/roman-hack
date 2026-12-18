import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import polars as pl

    from roman_hack import spectra_plots as sp
    from roman_hack.paths import PROJECT_ROOT
    from roman_hack.references import cite, reference_list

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
            "legend.frameon": False,
        }
    )
    PRODUCT = PROJECT_ROOT / "products" / "roman_disperser" / "prism_spectra_1042.parquet"
    return PRODUCT, cite, mo, pl, plt, reference_list, sp


@app.cell(hide_code=True)
def _(PRODUCT, pl, sp):
    ordered, image = sp.sequence_stack(pl.read_parquet(PRODUCT).filter(pl.col("irtf_chi2nu") < 3))
    return image, ordered


@app.cell(hide_code=True)
def _(image, mo, ordered, sp):
    mo.md(rf"""
    # Prism spectra explorer

    /// admonition | BLUF / TL;DR
        type: abstract

    Browse the {len(image)} calibrated prism spectra of isolated EDF-N stars (one exposure of program 1042,
    all 18 detectors, IRTF fits with χ²ν < 3), sorted by catalogue colour. The slider picks one of
    {sp.N_POSITIONS} rows spread evenly from the bluest star ($m_{{062}} - m_{{184}}$ =
    {ordered["colour"][0]:.2f}) to the reddest ({ordered["colour"][-1]:.2f}); the site build renders each
    position. The [prism spectra page](prism_spectra_1042.md) describes the extraction, calibration and
    fits.
    ///

    **Inputs.** `products/roman_disperser/prism_spectra_1042.parquet` (`scripts/build_prism_spectra.py`);
    figure code in `roman_hack.spectra_plots`, shared with the animation of the prism spectra page.

    **Notation.** $f_\lambda$ flux density (erg s⁻¹ cm⁻² Å⁻¹); $m_{{146}}$ catalogue F146 magnitude (AB);
    χ²ν reduced χ² of the IRTF fit.
    """)
    return


@app.cell
def _(mo, sp):
    position = mo.ui.slider(
        start=0, stop=49, step=1, value=25, label="row in the stack (blue to red)", full_width=True
    )
    position
    return (position,)


@app.cell(hide_code=True)
def _(image, ordered, plt, position, sp):
    fig_explore, _axes = plt.subplots(1, 2, figsize=(10.5, 4.4), width_ratios=[1, 1.35])
    sp.draw_explorer(_axes, ordered, image, sp.position_to_row(position.value, len(image)))
    fig_explore.tight_layout()
    fig_explore
    return


@app.cell(hide_code=True)
def _(cite, mo, reference_list):
    _refs = reference_list(["allard2012", "rayner2009"]).replace("\n", "\n    ")
    mo.md(rf"""
    *Left: the spectra, each divided by its mean between 1.0 and 1.6 µm, sorted by catalogue colour (blue at
    the top); the orange line marks the selected row. Right: that star's calibrated spectrum (1σ band;
    triangles mark pixels above the plotted range, such as hot pixels), the best spectrum of the IRTF
    Spectral Library ({cite("rayner2009")}; orange) and the best BT-Settl model ({cite("allard2012")}; grey
    dashed). Title: detector, catalogue F146 magnitude, catalogue
    F062 − F184 colour and the IRTF fit's χ²ν.*

    ## References

    {_refs}
    """)
    return


if __name__ == "__main__":
    app.run()
