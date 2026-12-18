"""Build the static documentation figures (diagrams) deterministically.

Run from the project root:

    uv run python scripts/build_figures.py

Writes SVG files to ``docs/images/`` (the folder marimo-book copies into the site).
Each figure is defined by a node/edge list
below; matplotlib's SVG writer is given a fixed hash salt and no date so that
re-running produces byte-identical files.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
INK, EDGE, FILL, ACCENT = "#1d1d1f", "#6b6b70", "#f3f6fb", "#257de0"
HILITE, HILITE_FILL = "#f47230", "#fde3d4"

plt.rcParams.update({"svg.hashsalt": "roman-hack-2026", "font.size": 9, "svg.fonttype": "path"})


@dataclass
class Node:
    """A labelled box at centre ``(x, y)`` in figure units; ``w``, ``h`` are its size."""

    key: str
    x: float
    y: float
    text: str
    w: float = 2.2
    h: float = 0.9
    accent: bool = False
    highlight: bool = False


def draw(name: str, nodes: list[Node], edges: list[tuple], size: tuple[float, float]) -> Path:
    """Draw a box-and-arrow diagram and save it as ``docs/images/<name>.svg``.

    Parameters
    ----------
    name : str
        Output file stem.
    nodes : list of Node
        Boxes, positioned in data units (1 unit = 1 inch at the given size).
    edges : list of tuple
        Arrows ``(from_key, to_key)`` drawn edge to edge; a third element ``"dashed"`` draws a
        dashed arrow in the highlight colour.
    size : (float, float)
        Figure width and height in inches (also the data extent).

    Returns
    -------
    pathlib.Path
        Path of the written SVG.

    """
    fig = plt.figure(figsize=size)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, size[0])
    ax.set_ylim(0, size[1])
    ax.axis("off")
    by_key = {n.key: n for n in nodes}
    for n in nodes:
        ax.add_patch(
            FancyBboxPatch(
                (n.x - n.w / 2, n.y - n.h / 2),
                n.w,
                n.h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                fc=HILITE_FILL if n.highlight else FILL,
                ec=HILITE if n.highlight else ACCENT if n.accent else EDGE,
                lw=1.6 if (n.accent or n.highlight) else 1.0,
            )
        )
        ax.text(n.x, n.y, n.text, ha="center", va="center", color=INK, linespacing=1.3)
    for edge in edges:
        a, b = edge[0], edge[1]
        dashed = len(edge) > 2 and edge[2] == "dashed"
        na, nb = by_key[a], by_key[b]
        dx, dy = nb.x - na.x, nb.y - na.y
        # leave from the side facing the target
        if abs(dx) * (na.h + nb.h) >= abs(dy) * (na.w + nb.w):
            start = (na.x + na.w / 2 * (1 if dx > 0 else -1), na.y)
            end = (nb.x - nb.w / 2 * (1 if dx > 0 else -1), nb.y)
        else:
            start = (na.x, na.y + na.h / 2 * (1 if dy > 0 else -1))
            end = (nb.x, nb.y - nb.h / 2 * (1 if dy > 0 else -1))
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=10,
                color=HILITE if dashed else EDGE,
                lw=1.2 if dashed else 1.0,
                ls="--" if dashed else "-",
                shrinkA=2,
                shrinkB=2,
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.svg"
    fig.savefig(path, metadata={"Date": None, "Creator": None})
    plt.close(fig)
    return path


def data_sources() -> Path:
    """Diagram of the public data products and where this project uses them."""
    nodes = [
        Node(
            "stsci", 1.4, 2.0, "STScI public release\n8 Dec 2026\nL2 exposures (RomanCAL 1.2.0)", w=2.4, h=1.0
        ),
        Node("cat", 4.4, 3.1, "roman-comm-cat v0.1\n5 field catalogues\nParquet, 1.79 GB", accent=True),
        Node("coadd", 4.4, 2.0, "co-added tiles\n795 ASDF, 3.5 TB"),
        Node("mast", 4.4, 0.9, "MAST L2 exposures\nimaging + prism"),
        Node("docs", 7.3, 2.0, "dataset pages\nand notebooks", accent=True),
    ]
    edges = [
        ("stsci", "cat"),
        ("stsci", "coadd"),
        ("stsci", "mast"),
        ("cat", "docs"),
        ("coadd", "docs"),
        ("mast", "docs"),
    ]
    return draw("data_sources", nodes, edges, (8.6, 4.0))


def comm_cat_pipeline() -> Path:
    """Diagram of how roman-comm-cat v0.1 was built (summary of the release README)."""
    nodes = [
        Node("l2", 1.2, 2.4, "STScI L2 cal\nexposures", w=1.8),
        Node("pre", 3.5, 2.4, "destripe, background,\nGaia DR3 astrometry,\nper-epoch flux scale", h=1.1),
        Node("co", 6.0, 2.4, "spizzle co-adds\n0.055″/px, sky-cell tiles", w=2.3),
        Node("det", 6.0, 0.8, "SEP detection\ncold 8σ + hot 2σ", w=2.3),
        Node("psf", 8.7, 2.4, "PSF-match to\nreddest band"),
        Node("phot", 8.7, 0.8, "apertures 0.5″, 1.0″\ntotal = aper × tot_corr", accent=True),
        Node("ext", 11.3, 1.85, "external bands\n(COSMOS, EDF-N)", w=2.1),
        Node("pz", 11.3, 0.6, "eazy-py photo-z\nno prior", w=2.1),
    ]
    edges = [
        ("l2", "pre"),
        ("pre", "co"),
        ("co", "det"),
        ("co", "psf"),
        ("psf", "phot"),
        ("det", "phot"),
        ("phot", "ext"),
        ("phot", "pz"),
    ]
    return draw("comm_cat_pipeline", nodes, edges, (12.6, 3.1))


def prism_model_chain() -> Path:
    """Diagram of how roman_disperser places a prism trace, and where the SCA 1 correction enters."""
    nodes = [
        Node("src", 1.3, 3.0, "source RA, Dec", w=2.0, h=0.7),
        Node("dir", 1.3, 1.8, "direct position x, y\n(SCA pixels,\nLevel 2 GWCS)", w=2.0, h=1.0),
        Node("fpa", 3.9, 1.8, "focal plane ξ, η\n(deg, linear in x, y)", w=2.2),
        Node(
            "ref",
            7.3,
            3.0,
            "trace reference point\nat 1.2 µm (mm)\nxmap X_ij, ymap Y_ij",
            w=2.5,
            h=1.0,
            accent=True,
        ),
        Node("ids", 7.3, 1.8, "along the trace δy(λ)\nids D_ijk", w=2.5, h=0.8),
        Node("crv", 7.3, 0.6, "across the trace δx(δy)\ncrv C_ijk", w=2.5, h=0.8),
        Node("tr", 10.6, 1.8, "trace x, y(λ)\n(SCA pixels)", w=2.0),
        Node(
            "corr",
            7.3,
            4.35,
            "empirical SCA 1 correction\nΔX_ij, ΔY_ij (6 terms)",
            w=2.7,
            h=0.8,
            highlight=True,
        ),
    ]
    edges = [
        ("src", "dir"),
        ("dir", "fpa"),
        ("fpa", "ref"),
        ("fpa", "ids"),
        ("fpa", "crv"),
        ("ref", "tr"),
        ("ids", "tr"),
        ("crv", "tr"),
        ("corr", "ref", "dashed"),
    ]
    return draw("prism_model_chain", nodes, edges, (11.8, 4.9))


def prism_spectra_sequence() -> Path:
    """Animated GIF of the prism spectral sequence: one frame per explorer position.

    Needs ``products/roman_disperser/prism_spectra_1042.parquet`` (``scripts/build_prism_spectra.py``).
    Frames are drawn on an Agg canvas and written with Pillow; the output is byte-identical between runs.
    """
    import numpy as np
    import polars as pl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    from roman_hack import spectra_plots as sp

    product = OUT.parents[1] / "products" / "roman_disperser" / "prism_spectra_1042.parquet"
    good = pl.read_parquet(product).filter(pl.col("irtf_chi2nu") < 3)
    ordered, image = sp.sequence_stack(good)
    style = {
        "font.size": 9,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": INK,
        "axes.grid": True,
        "grid.color": "#e3e3e6",
        "grid.linewidth": 0.6,
        "xtick.color": EDGE,
        "ytick.color": EDGE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
    frames = []
    with plt.rc_context(style):
        for position in range(sp.N_POSITIONS):
            fig = Figure(figsize=(10.5, 4.2), dpi=90)
            canvas = FigureCanvasAgg(fig)
            axes = fig.subplots(1, 2, width_ratios=[1, 1.35])
            sp.draw_explorer(axes, ordered, image, sp.position_to_row(position, len(image)))
            fig.tight_layout()
            canvas.draw()
            frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3]))
    palette = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = OUT / "prism_spectra_sequence.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=600, loop=0, optimize=False)
    return path


if __name__ == "__main__":
    for build in (data_sources, comm_cat_pipeline, prism_model_chain, prism_spectra_sequence):
        print(build())
