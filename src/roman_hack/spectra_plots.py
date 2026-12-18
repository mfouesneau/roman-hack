r"""Figures of the prism spectra product shared by the docs pages and ``scripts/build_figures.py``.

The input is ``products/roman_disperser/prism_spectra_1042.parquet`` written by
``scripts/build_prism_spectra.py``: one row per star with list columns ``wavelength`` (µm),
``flux`` and ``error`` ($f_\lambda$, erg s⁻¹ cm⁻² Å⁻¹), the best template of each library
(``{lib}_template``, ``{lib}_flux``, ``{lib}_chi2nu``) and the catalogue magnitudes
``cat_F062``, ``cat_F146`` and ``cat_F184`` (AB).
"""

from __future__ import annotations

import numpy as np
import polars as pl

BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#6b6b70"
SCALE = 1e-19  # plotting unit of f_lambda, erg s⁻¹ cm⁻² Å⁻¹
SHOWN = (0.78, 1.78)  # µm; outside, the sensitivity is too low for a stable flux
GRID = np.linspace(0.8, 1.76, 97)  # µm, wavelength grid of the stack image
N_POSITIONS = 50  # rows shown by the explorer and the animation


# Features of cool stars visible at the prism's resolution, identified with the IRTF spectral library
# (Rayner et al. 2009; Cushing et al. 2005): label and line positions (µm), and the broad water bands (µm).
STELLAR_FEATURES = (
    ("Ca II + TiO", (0.850, 0.854, 0.866)),
    ("FeH", (0.990,)),
    ("Na I", (1.138, 1.141)),
    ("FeH", (1.194, 1.200)),
    ("K I", (1.243, 1.252)),
)
WATER_BANDS = ((1.10, 1.20), (1.33, 1.50))


def annotate_features(
    strip, image=None, rows: tuple[float, float] | None = None, ink: str = "#2b2b2f"
) -> None:
    """Mark the features of cool stars above a stack of spectra.

    Narrow features are drawn as ticks with labels on ``strip`` (labels on two staggered heights so that
    neighbours do not overlap), the water bands as bars below them; optional dashed guides run through the
    rows of the cool stars on ``image``.

    Parameters
    ----------
    strip : matplotlib.axes.Axes
        Axes above the stack, sharing its wavelength axis (µm); its frame is switched off.
    image : matplotlib.axes.Axes, optional
        The stack, to draw guides on.
    rows : tuple of float, optional
        Range of the image's y axis (data units) occupied by the cool stars, where the guides are drawn.
    ink : str, optional
        Colour of the ticks and labels.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> fig, (top, img) = plt.subplots(2, 1, sharex=True)
    >>> annotate_features(top, img, rows=(80, 100))
    >>> plt.close(fig)

    """
    strip.set_axis_off()
    strip.set_ylim(0, 1)
    for k, (label, lines) in enumerate(STELLAR_FEATURES):
        high = k % 2 == 0
        top = 0.62 if high else 0.45
        for x in lines:
            strip.plot([x, x], [0.32, top], color=ink, lw=1.0)
            if image is not None and rows is not None:
                image.plot([x, x], rows, color="white", lw=0.7, ls=(0, (2, 2)), alpha=0.7)
        strip.text(np.mean(lines), top + 0.04, label, ha="center", va="bottom", fontsize=7.5, color=ink)
    for lo, hi in WATER_BANDS:
        strip.plot([lo, hi], [0.12, 0.12], color="#1d6fa5", lw=2.2, solid_capstyle="butt")
        strip.text(0.5 * (lo + hi), 0.16, "H$_2$O", ha="center", va="bottom", fontsize=7.5, color="#1d6fa5")


def sequence_stack(spectra: pl.DataFrame, grid: np.ndarray = GRID) -> tuple[pl.DataFrame, np.ndarray]:
    r"""Sort spectra by catalogue colour and stack them, each normalised, on a common grid.

    Parameters
    ----------
    spectra : polars.DataFrame
        Rows of the prism spectra product (columns ``wavelength`` in µm, ``flux`` in
        erg s⁻¹ cm⁻² Å⁻¹, ``cat_F062`` and ``cat_F184`` in AB mag).
    grid : numpy.ndarray, optional
        Wavelength grid of the image, in µm.

    Returns
    -------
    sorted : polars.DataFrame
        The rows sorted by $m_{062} - m_{184}$ (bluest first), with a ``colour`` column (mag).
    image : numpy.ndarray
        Array of shape ``(len(sorted), len(grid))``: each spectrum divided by its mean
        between 1.0 and 1.6 µm, NaN outside its wavelength range.

    Examples
    --------
    >>> t = pl.DataFrame({"wavelength": [[1.0, 1.5]], "flux": [[2.0, 2.0]],
    ...                   "cat_F062": [19.0], "cat_F184": [18.0]})
    >>> s, img = sequence_stack(t, np.array([1.0, 1.2, 1.5]))
    >>> img.tolist()
    [[1.0, 1.0, 1.0]]

    """
    ordered = spectra.with_columns(colour=pl.col("cat_F062") - pl.col("cat_F184")).sort("colour")
    rows = []
    for r in ordered.iter_rows(named=True):
        w, f = np.asarray(r["wavelength"]), np.asarray(r["flux"])
        norm = np.nanmean(f[(w >= 1.0) & (w <= 1.6)])
        rows.append(np.interp(grid, w, f / norm, left=np.nan, right=np.nan))
    return ordered, np.array(rows)


def position_to_row(position: int, n_rows: int, n_positions: int = N_POSITIONS) -> int:
    """Map an explorer position to a row of the stack, spreading positions evenly.

    Parameters
    ----------
    position : int
        Position, from 0 (bluest star) to ``n_positions - 1`` (reddest).
    n_rows : int
        Number of rows in the stack.
    n_positions : int, optional
        Number of positions.

    Returns
    -------
    int
        Row index in the stack.

    Examples
    --------
    >>> position_to_row(0, 760), position_to_row(49, 760)
    (0, 759)

    """
    return int(round(position * (n_rows - 1) / (n_positions - 1)))


def draw_explorer(
    axes, ordered: pl.DataFrame, image: np.ndarray, row: int, lib: str = "irtf", grid=GRID
) -> None:
    r"""Draw the stack with one row marked and that star's spectrum with its best templates.

    The upper limit of the spectrum panel comes from the templates and the 98th percentile of
    the flux, so a hot pixel (in the flux or in its error) does not set the scale; pixels
    above it are marked with triangles on the top edge.

    Parameters
    ----------
    axes : tuple of matplotlib.axes.Axes
        Left (stack) and right (spectrum) axes.
    ordered, image
        Output of `sequence_stack`.
    row : int
        Row of the stack to show.
    lib : str, optional
        Library of the orange template (``"irtf"``, ``"pickles"`` or ``"btsettl"``); the
        BT-Settl model is always drawn dashed.
    grid : numpy.ndarray, optional
        Wavelength grid of ``image``, in µm.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig, axes = plt.subplots(1, 2)
    >>> draw_explorer(axes, ordered, image, row=10)  # doctest: +SKIP

    """
    a, b = axes
    a.imshow(
        image,
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1.6,
        extent=(grid[0], grid[-1], len(image) - 0.5, -0.5),
        interpolation="nearest",
    )
    a.grid(False)
    a.axhline(row, color=ORANGE, lw=1.6)
    a.annotate(
        "",
        (grid[0], row),
        xytext=(grid[0] - 0.06, row),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.6},
        annotation_clip=False,
    )
    a.set(
        xlabel="wavelength (µm)",
        ylabel="star (sorted by catalogue colour)",
        title=f"row {row} of {len(image)}",
    )

    r = ordered.row(row, named=True)
    keep = (np.asarray(r["wavelength"]) > SHOWN[0]) & (np.asarray(r["wavelength"]) < SHOWN[1])
    w, f, e, m, bt = (
        np.asarray(r[k])[keep] / (1 if k == "wavelength" else SCALE)
        for k in ("wavelength", "flux", "error", f"{lib}_flux", "btsettl_flux")
    )
    top = 1.2 * max(np.nanmax(m), np.nanmax(bt), np.nanpercentile(f, 98))
    b.fill_between(w, f - e, f + e, color=BLUE, alpha=0.25, lw=0)
    b.plot(w, f, color=BLUE, lw=1.5, label="extracted")
    b.plot(
        w, m, color=ORANGE, lw=1.3, label=f"{lib.upper() if lib == 'irtf' else lib} {r[f'{lib}_template']}"
    )
    b.plot(w, bt, color=MUTED, lw=1.1, ls="--", label=f"BT-Settl {r['btsettl_teff']:.0f} K")
    high = f > top
    if high.any():
        b.plot(
            w[high], np.full(high.sum(), top), "^", color=BLUE, ms=6, clip_on=False, label="above the axis"
        )
    b.set(
        xlim=SHOWN,
        ylim=(0, top),
        xlabel="wavelength (µm)",
        ylabel=r"$f_\lambda$ (10$^{-19}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)",
    )
    b.set_title(
        f"SCA {r['sca']}, m146 {r['m146']:.1f}, F062−F184 {r['colour']:.2f}, χ²ν {r[f'{lib}_chi2nu']:.2f}",
        fontsize=9,
    )
    b.legend(loc="upper right", fontsize=8)
