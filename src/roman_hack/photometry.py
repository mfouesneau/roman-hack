r"""Flux and magnitude conversions for catalogues with fluxes in nJy.

The AB zero point in nJy is $m_\mathrm{AB} = 31.4 - 2.5\log_{10}(f/\mathrm{nJy})$,
since $3631\,\mathrm{Jy} = 3.631\times10^{12}\,\mathrm{nJy}$ and
$2.5\log_{10}(3.631\times10^{12}) \simeq 31.4$.
"""

import numpy as np
import polars as pl

AB_ZEROPOINT_NJY: float = 31.4
"""AB magnitude of a 1 nJy source (mag)."""


def flux_to_abmag(flux: float | np.ndarray | pl.Expr) -> float | np.ndarray | pl.Expr:
    r"""Convert a flux density in nJy to an AB magnitude.

    $$m_\mathrm{AB} = 31.4 - 2.5\log_{10}(f / \mathrm{nJy})$$

    Parameters
    ----------
    flux : float, numpy.ndarray or polars.Expr
        Flux density in nJy. Non-positive values give NaN (numpy) or null/NaN (polars).

    Returns
    -------
    float, numpy.ndarray or polars.Expr
        AB magnitude (mag), same type as the input.

    Examples
    --------
    >>> round(flux_to_abmag(3631e9), 3)  # 3631 Jy is AB = 0
    -0.0
    >>> flux_to_abmag(1.0)
    31.4

    """
    if isinstance(flux, pl.Expr):
        return pl.when(flux > 0).then(AB_ZEROPOINT_NJY - 2.5 * flux.log10()).otherwise(None)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.asarray(flux, dtype=float)
        mag = np.where(f > 0, AB_ZEROPOINT_NJY - 2.5 * np.log10(np.where(f > 0, f, 1.0)), np.nan)
    return float(mag) if mag.ndim == 0 else mag


def abmag_to_flux(mag: float | np.ndarray) -> float | np.ndarray:
    r"""Convert an AB magnitude to a flux density in nJy.

    $$f / \mathrm{nJy} = 10^{-0.4\,(m_\mathrm{AB} - 31.4)}$$

    Parameters
    ----------
    mag : float or numpy.ndarray
        AB magnitude (mag).

    Returns
    -------
    float or numpy.ndarray
        Flux density in nJy.

    Examples
    --------
    >>> abmag_to_flux(31.4)
    1.0
    >>> round(abmag_to_flux(23.9), 3)  # 1 microJy
    1000.0

    """
    f = 10.0 ** (-0.4 * (np.asarray(mag, dtype=float) - AB_ZEROPOINT_NJY))
    return float(f) if f.ndim == 0 else f
