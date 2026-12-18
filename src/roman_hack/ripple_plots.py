r"""Figures of the time-dependent prism sensitivity shared by the docs pages.

The input is the ripple record of ``products/roman_disperser/prism_ripple_1042.yaml`` (key
``prism_sensitivity_ripple``, written by ``scripts/build_prism_ripple.py``): the path difference $D$ (µm) and,
per observing block, the mean MJD, the ice-accumulation segment, the amplitude $A$ and the phase $\phi$
(radians) of the ripple $R(\lambda) = 1 + A\cos(2\pi D/\lambda + \phi)$.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from roman_hack.calibration import NORM_BAND, ripple

ORANGE, MUTED, GREY, INK, ICE = "#f47230", "#6b6b70", "#9a9aa0", "#2b2b2f", "#1d6fa5"


def _schematic(ax) -> None:
    """Draw the detector, its anti-reflection coating, the ice film and the light rays (not to scale)."""
    ax.set_axis_off()
    ax.set(xlim=(0, 10), ylim=(0, 10))
    for y0, h, colour in (
        (0.3, 2.6, "#4a4a55"),
        (2.9, 0.75, "#c9b27c"),
        (3.65, 0.55, "#e3d3a6"),
        (4.2, 0.75, "#c9b27c"),
        (4.95, 0.9, "#bfe3f5"),
    ):
        ax.add_patch(Rectangle((0.3, y0), 6.0, h, color=colour, lw=0))
    ax.text(0.5, 1.5, "detector (HgCdTe)", color="white", fontsize=9, va="center")
    ax.text(6.5, 3.9, "anti-reflection\ncoating (fixed)", fontsize=8.5, va="center", color=INK)
    ax.text(6.5, 5.4, "ice film: grows\nwith time, removed\nby warming", fontsize=8.5, va="center", color=ICE)
    ax.annotate("", xy=(6.35, 4.95), xytext=(6.35, 5.85), arrowprops={"arrowstyle": "<->", "color": ICE})
    xs = 2.6
    ax.annotate(
        "", xy=(xs, 5.85), xytext=(1.0, 9.3), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2}
    )
    ax.text(0.4, 9.6, "starlight", color=ORANGE, fontsize=9)
    for k, (xb, yb) in enumerate(((xs, 5.85), (xs + 0.45, 4.95), (xs + 1.1, 2.9))):
        if k:
            ax.plot([xs, xb], [5.85, yb], color=ORANGE, lw=1.2, alpha=0.7)
        ax.annotate("", xy=(xb + 1.6, 9.0), xytext=(xb, yb), arrowprops={"arrowstyle": "-|>", "color": MUTED})
    ax.text(4.35, 9.3, "reflections at each\ninterface interfere", fontsize=8.5, color=MUTED)
    ax.annotate(
        "", xy=(xs + 1.35, 0.6), xytext=(xs + 1.1, 2.9), arrowprops={"arrowstyle": "-|>", "color": ORANGE}
    )
    ax.text(xs + 1.5, 0.75, "light detected", color="white", fontsize=8)
    ax.set_title("(a) a detector with ice on its coating (not to scale)", fontsize=9.5, loc="left")


def ice_figure(record: dict):
    r"""How ice changes the prism sensitivity: a schematic, and the ripple measured in four observing blocks.

    Left: a detector with its anti-reflection coating and an ice film, and the reflections that interfere.
    Right: the ripple $R/\langle R\rangle_{1.0-1.6\,\mu m} - 1$ (%) of the first block, a middle one and the
    last one before the first ice removal (solid), and of the last block (dashed), with one crest followed
    from the first to the last block before the removal.

    Parameters
    ----------
    record : dict
        The ``prism_sensitivity_ripple`` entry of ``prism_ripple_1042.yaml``.

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> rec = {"path_difference_um": 2.35, "blocks": [
    ...     {"mjd": 0.0, "segment": 0, "amplitude": 0.01, "phase_rad": 0.0},
    ...     {"mjd": 5.0, "segment": 0, "amplitude": 0.015, "phase_rad": 1.0},
    ...     {"mjd": 10.0, "segment": 0, "amplitude": 0.02, "phase_rad": 2.0},
    ...     {"mjd": 20.0, "segment": 1, "amplitude": 0.02, "phase_rad": 0.0}]}
    >>> fig = ice_figure(rec)
    >>> len(fig.axes)
    2

    """
    blocks = record["blocks"]
    path = record["path_difference_um"]
    t0 = blocks[0]["mjd"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    _schematic(ax[0])
    b = ax[1]
    lam = np.linspace(0.85, 1.72, 400)
    inner = (lam > NORM_BAND[0]) & (lam < NORM_BAND[1])
    cmap = plt.get_cmap("viridis", len(blocks))

    def curve(i):
        r = ripple(lam, blocks[i]["amplitude"], blocks[i]["phase_rad"], path)
        return 100 * (r / r[inner].mean() - 1)

    seg0 = [i for i, x in enumerate(blocks) if x["segment"] == 0]
    first, last = seg0[0], seg0[-1]
    for i in sorted({first, seg0[len(seg0) // 2 - 1], last}):
        b.plot(lam, curve(i), color=cmap(i), lw=2, label=f"day {blocks[i]['mjd'] - t0:.0f}")
    b.plot(
        lam,
        curve(len(blocks) - 1),
        "--",
        color=cmap(len(blocks) - 1),
        lw=1.6,
        label=f"day {blocks[-1]['mjd'] - t0:.0f}, after the dryout",
    )
    # follow one crest from the first block to the last before the removal
    lo, hi = (lam > 0.95) & (lam < 1.3), (lam > 1.3) & (lam < 1.7)
    c0 = lam[lo][np.argmax(curve(first)[lo])]
    c1 = lam[hi][np.argmax(curve(last)[hi])]
    for c, i in ((c0, first), (c1, last)):
        b.plot(c, np.interp(c, lam, curve(i)), "o", color=cmap(i), ms=7, mec="white")
    b.annotate("", xy=(c1, 2.6), xytext=(c0, 2.6), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.2})
    b.text(
        0.5 * (c0 + c1),
        2.75,
        "a crest moves to longer\nwavelengths as the ice grows",
        ha="center",
        fontsize=8,
        color=INK,
    )
    b.axhline(0, color=GREY, lw=0.8)
    b.set(xlabel="wavelength (µm)", ylabel="sensitivity relative to the average (%)", ylim=(-3, 3.9))
    b.set_title("(b) the ripple measured in four observing blocks", fontsize=9.5, loc="left")
    b.legend(fontsize=7.5, loc="lower center", ncol=2)
    fig.tight_layout()
    return fig
