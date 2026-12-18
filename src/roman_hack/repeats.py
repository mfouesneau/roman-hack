r"""Repeatability of prism spectra measured in several exposures.

The input is a table of extracted spectra with one row per star and exposure (for example
``products/roman_disperser/prism_repeats_1042.parquet`` from ``scripts/build_prism_repeats.py``): star
identifier ``id``, ``exposure``, detector ``sca``, and list columns ``wavelength`` (µm), ``flux`` and
``error`` ($f_\lambda$, any common unit).

Two questions are separated:

- **Flux scale.** The mean flux of a spectrum over a band, $F$, is modelled as
  $\ln F_{ikd} = a_i + b_{kd} + \epsilon_{ikd}$ for star $i$ in exposure $k$ on detector $d$ (a star falls on
  one detector per exposure, so $d$ is set by $i$ and $k$): $a_i$ is the star's brightness, $b_{kd}$ a
  throughput term shared by all stars of one exposure and detector, and
  $\epsilon$ what remains (noise, flat field, aperture). `flux_terms` fits it by alternating medians.
- **Shape.** Each spectrum divided by its star's median spectrum and normalised over the band
  (`shape_ratios`); its scatter against wavelength shows registration errors and noise.
"""

from __future__ import annotations

import numpy as np
import polars as pl

BAND = (1.0, 1.6)  # µm, band of the flux-scale measurement and of the shape normalisation


def nmad(x, axis=None):
    r"""Normalised median absolute deviation, ignoring NaN.

    Parameters
    ----------
    x : array_like
        Values.
    axis : int, optional
        Axis along which to compute it; default all values.

    Returns
    -------
    float or numpy.ndarray
        $1.4826\times$ the median absolute deviation, same units as ``x``.

    Examples
    --------
    >>> round(float(nmad([1.0, 2.0, 3.0, 4.0, 100.0])), 3)
    1.483

    """
    x = np.asarray(x, dtype=float)
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x, axis=axis, keepdims=True)), axis=axis)


def band_flux(wavelength, flux, band: tuple[float, float] = BAND) -> float:
    """Mean flux of a spectrum over a wavelength band.

    Parameters
    ----------
    wavelength : array_like
        Wavelength of each detector row, µm.
    flux : array_like
        Flux density, any unit.
    band : tuple of float, optional
        Band limits, µm.

    Returns
    -------
    float
        Mean of the finite fluxes in the band (same unit as ``flux``); NaN if there are none.

    Examples
    --------
    >>> band_flux([0.9, 1.1, 1.3, 1.7], [9.0, 2.0, 4.0, 9.0])
    3.0

    """
    w, f = np.asarray(wavelength, dtype=float), np.asarray(flux, dtype=float)
    k = (w > band[0]) & (w < band[1]) & np.isfinite(f)
    return float(np.mean(f[k])) if k.any() else float("nan")


def band_noise(wavelength, flux, error, band: tuple[float, float] = BAND) -> float:
    r"""Fractional error of `band_flux` from the per-row errors (rows independent).

    Parameters
    ----------
    wavelength, flux, error : array_like
        Spectrum (µm; flux and its 1σ error in the same unit).
    band : tuple of float, optional
        Band limits, µm.

    Returns
    -------
    float
        $\sqrt{\sum \sigma_i^2}/n$ divided by the band flux (dimensionless).

    Examples
    --------
    >>> round(band_noise([1.1, 1.2, 1.3, 1.4], [2.0, 2.0, 2.0, 2.0], [0.2, 0.2, 0.2, 0.2]), 3)
    0.05

    """
    w, f, e = (np.asarray(v, dtype=float) for v in (wavelength, flux, error))
    k = (w > band[0]) & (w < band[1]) & np.isfinite(f) & np.isfinite(e)
    return float(np.sqrt((e[k] ** 2).sum()) / k.sum() / np.mean(f[k]))


def flux_terms(table: pl.DataFrame, n_iter: int = 30, band: tuple[float, float] = BAND):
    r"""Fit $\ln F_{ikd} = a_i + b_{kd}$ by alternating medians.

    Parameters
    ----------
    table : polars.DataFrame
        Spectra with ``id``, ``exposure``, ``sca``, ``wavelength`` and ``flux``. Stars seen once carry no
        information on $b$ and are dropped.
    n_iter : int, optional
        Number of alternations (each sets $a$, then $b$).
    band : tuple of float, optional
        Band of the mean flux, µm.

    Returns
    -------
    spectra : polars.DataFrame
        Input rows used, with ``lnf`` ($\ln F$), ``a``, ``b`` and the residual ``res`` (natural log, so
        about a fractional flux difference).
    exposures : polars.DataFrame
        One row per exposure and detector: ``b`` (median over the exposure-detectors set to 0) and ``n``,
        the number of stars.

    Notes
    -----
    Spectra with a zero or negative mean flux in the band are dropped (failed extractions; see the comment
    in the code), as are stars left with a single spectrum.

    A constant per detector cannot be separated from the star terms when no star is seen on two
    detectors; compare detectors after subtracting each detector's mean $b$.

    Examples
    --------
    >>> t = pl.DataFrame({
    ...     "id": [1, 1, 2, 2], "exposure": ["e1", "e2", "e1", "e2"], "sca": [1, 1, 1, 1],
    ...     "wavelength": [[1.2]] * 4, "flux": [[1.0], [1.1], [2.0], [2.2]]})
    >>> spectra, exposures = flux_terms(t)
    >>> [round(v, 3) for v in exposures.sort("exposure")["b"].to_list()]
    [-0.048, 0.048]

    """
    # DECISION: spectra whose mean band flux is zero or negative are dropped from the flux model.
    # $\ln F$ is undefined for them, and they are not faint stars but failed extractions: the background
    # bands (or a neighbour) carry more light than the box, or the catalogue source has no spectrum at its
    # position. In the program 1042 repeats this drops 13 of 7704 spectra, most of them one catalogue
    # source (id 2110180190001204, m146 = 18.7) that never shows a usable spectrum. The log warnings are
    # silenced on purpose; the number of spectra dropped is reported on the docs page
    # (docs/analysis/prism_repeats_1042.py, Section 3).
    with np.errstate(invalid="ignore", divide="ignore"):
        lnf = [np.log(band_flux(w, f, band)) for w, f in zip(table["wavelength"], table["flux"], strict=True)]
    t = table.with_columns(lnf=pl.Series(lnf, dtype=pl.Float64)).filter(pl.col("lnf").is_finite())
    t = t.filter(pl.len().over("id") >= 2)
    b = t.select("exposure", "sca").unique().with_columns(b=pl.lit(0.0))
    for _ in range(n_iter):
        a = (
            t.join(b, on=["exposure", "sca"])
            .group_by("id")
            .agg((pl.col("lnf") - pl.col("b")).median().alias("a"))
        )
        b = (
            t.join(a, on="id")
            .group_by("exposure", "sca")
            .agg((pl.col("lnf") - pl.col("a")).median().alias("b"), pl.len().alias("n"))
        )
        b = b.with_columns(pl.col("b") - pl.col("b").median())
    a = (
        t.join(b, on=["exposure", "sca"])
        .group_by("id")
        .agg((pl.col("lnf") - pl.col("b")).median().alias("a"))
    )
    spectra = (
        t.join(a, on="id")
        .join(b.select("exposure", "sca", "b"), on=["exposure", "sca"])
        .with_columns(res=pl.col("lnf") - pl.col("a") - pl.col("b"))
    )
    return spectra, b.sort("exposure", "sca")


def shape_ratios(
    table: pl.DataFrame, grid: np.ndarray, min_epochs: int = 5, band: tuple[float, float] = BAND
):
    """Spectra divided by their star's median spectrum, normalised over a band.

    Parameters
    ----------
    table : polars.DataFrame
        Spectra with ``id``, ``sca``, ``exposure``, ``wavelength``, ``flux`` and ``error``.
    grid : numpy.ndarray
        Wavelength grid, µm.
    min_epochs : int, optional
        Minimum number of spectra of a star (on one detector) to use it.
    band : tuple of float, optional
        Band of the normalisation, µm.

    Returns
    -------
    ratio : numpy.ndarray
        Shape ``(n_spectra, len(grid))``: each spectrum over its star's median spectrum, divided by the
        median of that ratio in the band (dimensionless, 1 for a perfectly repeatable shape).
    relerr : numpy.ndarray
        Same shape: the spectrum's fractional error.
    exposures : list of str
        Exposure of each row.

    Examples
    --------
    >>> t = pl.DataFrame({"id": [1] * 5, "sca": [1] * 5, "exposure": list("abcde"),
    ...     "wavelength": [[1.0, 1.3, 1.7]] * 5, "flux": [[2.0, 2.0, 2.0]] * 5, "error": [[0.1] * 3] * 5})
    >>> r, e, x = shape_ratios(t, np.array([1.1, 1.5]))
    >>> r.tolist()
    [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]

    """
    inband = (grid > band[0]) & (grid < band[1])
    ratios, errors, names = [], [], []
    for _, g in table.group_by("id", "sca", maintain_order=True):
        if g.height < min_epochs:
            continue
        f = np.array(
            [
                np.interp(grid, np.asarray(w), np.asarray(v), left=np.nan, right=np.nan)
                for w, v in zip(g["wavelength"], g["flux"], strict=True)
            ]
        )
        e = np.array(
            [
                np.interp(grid, np.asarray(w), np.asarray(v), left=np.nan, right=np.nan)
                for w, v in zip(g["wavelength"], g["error"], strict=True)
            ]
        )
        r = f / np.nanmedian(f, axis=0)
        r /= np.nanmedian(r[:, inband], axis=1, keepdims=True)
        ratios.append(r)
        errors.append(e / f)
        names.extend(g["exposure"].to_list())
    return np.vstack(ratios), np.vstack(errors), names
