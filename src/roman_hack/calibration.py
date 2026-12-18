r"""Empirical flux calibration of prism spectra, and the signatures of the effects it corrects.

The extraction (:func:`roman_hack.prism.extract_spectrum`) calibrates a box sum $C$ with the pre-flight
sensitivity $S$ and the dispersion $D = |\mathrm{d}\lambda/\mathrm{d}y|$: $f_\lambda = gC/(S D)$. The
empirical calibration corrects that flux by three factors:

$$f_\lambda^\mathrm{cal} = \frac{f_\lambda}{A_d(\lambda)\,K(\lambda)\,G},$$

- $A_d(\lambda)$: fraction of the cross-dispersion profile inside the ±3-pixel box relative to ±10 pixels,
  per detector $d$ (curve of growth);
- $K(\lambda)$: shape correction of the sensitivity, normalised to a mean of 1 over 1.0 to 1.6 µm;
- $G$: a grey factor that ties the flux scale to the catalogue's F146 total magnitudes.

`signatures` simulates what other effects do to the ratio of an extracted spectrum to its template, so
the observed residual can be compared with each of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NORM_BAND = (1.0, 1.6)  # µm, band over which shape curves are normalised to 1


def finite_median(values, axis: int = 0, min_count: int = 1) -> np.ndarray:
    """Median over an axis, using only finite values, where there are enough of them.

    Unlike `numpy.nanmedian`, a slice with fewer than ``min_count`` finite values is not reduced at all: it is
    NaN in the output by construction, and no "All-NaN slice" warning is raised. Use it to stack spectra
    resampled on a common grid, where grid points beyond a spectrum's range are NaN.

    Parameters
    ----------
    values : array_like
        Values (any unit); NaN or inf mark missing data.
    axis : int, optional
        Axis to reduce.
    min_count : int, optional
        Fewest finite values needed for a median.

    Returns
    -------
    numpy.ndarray
        Median along ``axis`` (same unit as ``values``); NaN where fewer than ``min_count`` values are finite.

    Examples
    --------
    >>> finite_median(np.array([[1.0, np.nan], [3.0, np.nan]])).tolist()
    [2.0, nan]

    """
    a = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    flat = a.reshape(a.shape[0], -1)
    ok = np.isfinite(flat)
    enough = ok.sum(axis=0) >= max(min_count, 1)
    out = np.full(flat.shape[1], np.nan)
    if enough.any():
        cols = np.where(ok[:, enough], flat[:, enough], np.nan)
        out[enough] = np.nanmedian(cols, axis=0)
    return out.reshape(a.shape[1:])


def finite_percentile(values, q, axis: int = 0, min_count: int = 1) -> np.ndarray:
    """Percentiles over an axis, using only finite values, where there are enough of them.

    The percentile counterpart of `finite_median`: slices with fewer than ``min_count`` finite values are
    NaN in
    the output by construction, without a warning.

    Parameters
    ----------
    values : array_like
        Values (any unit); NaN or inf mark missing data.
    q : float or sequence of float
        Percentiles, 0 to 100.
    axis : int, optional
        Axis to reduce.
    min_count : int, optional
        Fewest finite values needed.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(q),) + reduced shape`` for a sequence ``q``, else the reduced shape; NaN where fewer than
        ``min_count`` values are finite.

    Examples
    --------
    >>> finite_percentile(np.array([[1.0, np.nan], [3.0, np.nan]]), [0, 100]).tolist()
    [[1.0, nan], [3.0, nan]]

    """
    a = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    flat = a.reshape(a.shape[0], -1)
    ok = np.isfinite(flat)
    enough = ok.sum(axis=0) >= max(min_count, 1)
    qs = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.full((qs.size, flat.shape[1]), np.nan)
    if enough.any():
        cols = np.where(ok[:, enough], flat[:, enough], np.nan)
        out[:, enough] = np.nanpercentile(cols, qs, axis=0)
    out = out.reshape((qs.size,) + a.shape[1:])
    return out if np.ndim(q) else out[0]


def normalise(wavelength: np.ndarray, curve: np.ndarray, band: tuple[float, float] = NORM_BAND) -> np.ndarray:
    """Divide a curve by its mean over a band.

    Parameters
    ----------
    wavelength : numpy.ndarray
        Wavelength, µm.
    curve : numpy.ndarray
        Values on ``wavelength``.
    band : tuple of float, optional
        Band, µm.

    Returns
    -------
    numpy.ndarray
        ``curve`` divided by its mean in the band (non-finite values ignored); all NaN if the band holds no
        finite value.

    Examples
    --------
    >>> normalise(np.array([0.9, 1.2, 1.4, 1.7]), np.array([4.0, 2.0, 2.0, 1.0])).tolist()
    [2.0, 1.0, 1.0, 0.5]

    """
    w = np.asarray(wavelength, dtype=float)
    c = np.asarray(curve, dtype=float)
    inside = c[(w > band[0]) & (w < band[1])]
    inside = inside[np.isfinite(inside)]
    if inside.size == 0:  # nothing to normalise by: the whole curve is undefined
        return np.full_like(c, np.nan)
    return c / inside.mean()


def signatures(
    sca: int,
    trace,
    x: float,
    y: float,
    template,
    shift_px: float = 1.0,
    stretch: float = 0.002,
    anchor: float = 1.75,
) -> dict[str, np.ndarray]:
    r"""Simulate the data/template ratio produced by wavelength-scale errors for one star.

    The true dispersed image is computed from ``template`` and the pre-flight sensitivity, then calibrated
    with a wrong wavelength assignment, exactly as the extraction would.

    Parameters
    ----------
    sca : int
        Detector number (sensitivity curve).
    trace : roman_hack.prism.PrismTrace
        Trace model used for the wavelength assignment.
    x, y : float
        Direct position of the star, 0-based pixels.
    template : roman_hack.synphot.Template
        Spectrum of the star ($f_\lambda$).
    shift_px : float, optional
        Along-dispersion offset of the true trace relative to the model, pixels.
    stretch : float, optional
        Fractional trace-length error (true trace longer by this fraction), anchored at ``anchor``.
    anchor : float, optional
        Wavelength kept fixed by the stretch, µm (the red cut-off, as in the registration).

    Returns
    -------
    dict
        ``wavelength`` (µm, assigned wavelength of each detector row), ``shift`` and ``stretch``: the
        ratio of the calibrated flux to the template at the assigned wavelength, normalised over 1.0 to
        1.6 µm (dimensionless). NaN for rows whose true or assigned wavelength lies within 0.01 µm of the
        ends of the template (or beyond).

    Examples
    --------
    >>> sig = signatures(1, trace, 2000.0, 2000.0, template, shift_px=1.0)  # doctest: +SKIP
    >>> sig["shift"].shape == sig["wavelength"].shape  # doctest: +SKIP
    True

    """
    from roman_hack import prism, synphot

    wl_s, sens = prism.load_sensitivity(sca, normalise=False)
    wl = np.linspace(0.75, 1.85, 600)
    xt, yt = (np.asarray(v, dtype=float) for v in trace(x, y, wl))
    order = np.argsort(yt)
    rows = np.arange(np.ceil(yt.min()), np.floor(yt.max()) + 1)
    lam_of_row = lambda r: np.interp(r, yt[order], wl[order])  # noqa: E731
    lam_a = lam_of_row(rows)
    keep = np.interp(lam_a, wl_s, sens, left=0, right=0) > 0.05 * sens.max()
    rows, lam_a = rows[keep], lam_a[keep]
    o = np.argsort(lam_a)
    rows, lam_a = rows[o], lam_a[o]

    # rows whose pixel (true or assigned wavelength) reaches beyond the template are left undefined: the
    # rebinned template would be zero or partly empty there, and the ratio meaningless
    margin = 0.01  # µm, more than one pixel
    lo, hi = float(np.min(template.wave)) + margin, float(np.max(template.wave)) - margin

    def calibrated_ratio(lam_t: np.ndarray) -> np.ndarray:
        covered = (lam_a > lo) & (lam_a < hi) & (lam_t > lo) & (lam_t < hi)
        d_t = np.abs(np.gradient(lam_t)) * 1e4
        d_a = np.abs(np.gradient(lam_a)) * 1e4
        counts = synphot.rebin_to_pixels(template, lam_t) * np.interp(lam_t, wl_s, sens) * d_t
        measured = counts / (np.interp(lam_a, wl_s, sens) * d_a)
        ratio = np.full(lam_a.shape, np.nan)
        ratio[covered] = measured[covered] / synphot.rebin_to_pixels(template, lam_a)[covered]
        return normalise(lam_a, ratio)

    lam_shift = lam_of_row(rows - shift_px)
    lam_stretch = anchor + (lam_a - anchor) / (1.0 + stretch)
    return {
        "wavelength": lam_a,
        "shift": calibrated_ratio(lam_shift),
        "stretch": calibrated_ratio(lam_stretch),
    }


@dataclass
class EmpiricalCalibration:
    r"""Empirical correction of the pre-flight prism flux calibration.

    Attributes
    ----------
    wavelength : numpy.ndarray
        Grid of the correction curves, µm.
    shape : numpy.ndarray
        $K(\lambda)$, mean 1 over 1.0 to 1.6 µm (dimensionless).
    aperture : dict of int to numpy.ndarray
        $A_d(\lambda)$ for each detector: enclosed fraction of the ±3-pixel box relative to ±10 pixels.
    grey : float
        $G$, multiplicative flux-scale factor (dimensionless).
    provenance : dict
        Inputs and validation numbers.

    """

    wavelength: np.ndarray
    shape: np.ndarray
    aperture: dict[int, np.ndarray]
    grey: float
    provenance: dict = field(default_factory=dict)

    def factor(
        self, wavelength, sca: int, aperture: bool = True, shape: bool = True, grey: bool = True
    ) -> np.ndarray:
        r"""Total correction factor $A_d K G$ at given wavelengths; divide the extracted flux by it.

        Parameters
        ----------
        wavelength : array_like
            Wavelengths, µm.
        sca : int
            Detector number.
        aperture, shape, grey : bool, optional
            Which terms to include (for before/after comparisons).

        Returns
        -------
        numpy.ndarray
            Correction factor (dimensionless); NaN outside the grid.

        Examples
        --------
        >>> w = np.array([1.0, 2.0])
        >>> cal = EmpiricalCalibration(w, np.array([1.0, 0.5]), {1: np.array([0.9, 0.9])}, 1.1)
        >>> cal.factor([1.5], sca=1).round(4).tolist()
        [0.7425]

        """
        w = np.asarray(wavelength, dtype=float)
        f = np.ones_like(w)
        nan = dict(left=np.nan, right=np.nan)
        if aperture:
            f = f * np.interp(w, self.wavelength, self.aperture[sca], **nan)
        if shape:
            f = f * np.interp(w, self.wavelength, self.shape, **nan)
        if grey:
            f = f * self.grey
        return f

    def apply(self, wavelength, flux, sca: int, **terms) -> np.ndarray:
        """Calibrated flux: ``flux`` divided by `factor` (same unit as ``flux``).

        Examples
        --------
        >>> w = np.array([1.0, 2.0])
        >>> cal = EmpiricalCalibration(w, np.array([1.0, 1.0]), {1: np.array([0.5, 0.5])}, 1.0)
        >>> cal.apply([1.5], [1.0], sca=1).tolist()
        [2.0]

        """
        return np.asarray(flux, dtype=float) / self.factor(wavelength, sca, **terms)

    def write(self, path: Path | str) -> None:
        """Write the calibration as YAML (lists of floats)."""
        import yaml

        payload = {
            "description": "Empirical prism calibration: f_cal = f_preflight / (A_d(lambda) K(lambda) G)",
            "wavelength_um": [round(float(v), 6) for v in self.wavelength],
            "shape_K": [round(float(v), 6) for v in self.shape],
            "aperture_A": {int(k): [round(float(v), 6) for v in a] for k, a in sorted(self.aperture.items())},
            "grey_G": round(float(self.grey), 6),
            "provenance": self.provenance,
        }
        Path(path).write_text(yaml.safe_dump(payload, sort_keys=False))

    @classmethod
    def read(cls, path: Path | str) -> EmpiricalCalibration:
        """Read a calibration written by `write`."""
        import yaml

        p = yaml.safe_load(Path(path).read_text())
        return cls(
            np.asarray(p["wavelength_um"]),
            np.asarray(p["shape_K"]),
            {int(k): np.asarray(v) for k, v in p["aperture_A"].items()},
            float(p["grey_G"]),
            p.get("provenance", {}),
        )


def empirical_sensitivity(
    wavelength: np.ndarray,
    sensitivity: np.ndarray,
    cal: EmpiricalCalibration,
    k_sigma: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Empirical prism sensitivity $S_\mathrm{emp} = G\,K(\lambda)\,S(\lambda)$ and its uncertainty.

    The extraction divides the count rate by the sensitivity, so dividing the calibrated flux by $K\,G$ is the
    same as multiplying the sensitivity by $G\,K$. The aperture fraction $A_d$ is not included: it belongs to
    the ±3-pixel extraction box, not to the instrument. $S_\mathrm{emp}$ refers to the light within ±10 pixels
    of the trace; the light beyond is not measured, so the sensitivity to the total light is slightly higher.

    Outside the wavelengths where $K$ is measured, $K$ is held at its value at the nearest measured
    wavelength, and the uncertainty there is that value's uncertainty combined with $|K_\mathrm{edge} - 1|$
    (the full correction is treated as uncertain).

    Parameters
    ----------
    wavelength : numpy.ndarray
        Wavelength of the sensitivity curve, µm.
    sensitivity : numpy.ndarray
        Pre-flight sensitivity $S$, any unit (e.g. (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹).
    cal : EmpiricalCalibration
        Provides $K$ (``shape`` on ``wavelength``) and $G$ (``grey``).
    k_sigma : numpy.ndarray, optional
        Uncertainty of $K$ on ``cal.wavelength`` (dimensionless). Zero if not given.

    Returns
    -------
    sensitivity : numpy.ndarray
        $S_\mathrm{emp}$, same unit as ``sensitivity``.
    error : numpy.ndarray
        Its uncertainty, $G\,S\,\sigma_K$, same unit.
    measured : numpy.ndarray of bool
        True where $K$ is measured, False where it is extrapolated.

    Examples
    --------
    >>> cal = EmpiricalCalibration(np.array([1.0, 1.5]), np.array([0.9, 1.1]), {}, 2.0)
    >>> s, e, ok = empirical_sensitivity(np.array([0.8, 1.25, 1.7]), np.ones(3), cal, np.array([0.01, 0.01]))
    >>> s.round(3).tolist(), ok.tolist()
    ([1.8, 2.0, 2.2], [False, True, False])

    """
    w = np.asarray(wavelength, dtype=float)
    s = np.asarray(sensitivity, dtype=float)
    ok = np.isfinite(cal.shape)
    kw, kv = cal.wavelength[ok], cal.shape[ok]
    ks = np.zeros_like(kv) if k_sigma is None else np.asarray(k_sigma, dtype=float)[ok]
    k = np.interp(w, kw, kv)  # held at the edge values outside the measured range
    sigma = np.interp(w, kw, ks)
    measured = (w >= kw[0]) & (w <= kw[-1])
    sigma = np.where(measured, sigma, np.hypot(sigma, k - 1.0))
    return cal.grey * k * s, cal.grey * sigma * np.abs(s), measured


RIPPLE_BAND = (0.85, 1.72)  # µm, range over which the ripple is fitted


def ripple(wavelength, amplitude: float, phase: float, path: float) -> np.ndarray:
    r"""Sinusoidal ripple in wavenumber, the time-dependent part of the prism sensitivity shape.

    $$R(\lambda) = 1 + A\cos\left(\frac{2\pi D}{\lambda} + \phi\right)$$

    Parameters
    ----------
    wavelength : array_like
        Wavelength $\lambda$ in µm.
    amplitude : float
        Amplitude $A$ (dimensionless; 0.01 is a 1 % ripple).
    phase : float
        Phase $\phi$ in radians.
    path : float
        Path difference $D$ in µm: the ripple has one period per $\Delta(1/\lambda) = 1/D$.

    Returns
    -------
    numpy.ndarray
        $R(\lambda)$, dimensionless.

    Examples
    --------
    >>> import numpy as np
    >>> r = ripple(np.array([1.0, 1.25]), 0.02, 0.0, 2.5)
    >>> np.round(r, 3).tolist()
    [0.98, 1.02]

    """
    lam = np.asarray(wavelength, dtype=float)
    return 1.0 + amplitude * np.cos(2.0 * np.pi * path / lam + phase)


def fit_ripple(
    wavelength, ratio, path: float, band: tuple[float, float] = RIPPLE_BAND
) -> tuple[float, float, float]:
    r"""Fit $A$ and $\phi$ of a ripple of fixed path difference to a shape ratio.

    The ratio is divided by its mean over ``band``; the fit is linear,
    $r - 1 = a\cos(2\pi D/\lambda) + b\sin(2\pi D/\lambda) + c$, with $A = \sqrt{a^2 + b^2}$ and
    $\phi = \operatorname{atan2}(-b, a)$. Only finite samples inside ``band`` are used.

    Parameters
    ----------
    wavelength : array_like
        Wavelength in µm.
    ratio : array_like
        Shape ratio (for example a block's curve divided by $K$), any normalisation.
    path : float
        Path difference $D$ in µm.
    band : tuple of float, optional
        Wavelength range of the fit, µm.

    Returns
    -------
    amplitude : float
        $A$, dimensionless.
    phase : float
        $\phi$ in radians, in $(-\pi, \pi]$.
    explained : float
        Fraction of the variance of the ratio inside ``band`` explained by the ripple. NaN, with NaN
        amplitude and phase, when fewer than 10 samples are usable.

    Examples
    --------
    >>> import numpy as np
    >>> lam = np.linspace(0.85, 1.72, 88)
    >>> a, p, v = fit_ripple(lam, 3.0 * ripple(lam, 0.015, 1.0, 2.47), 2.47)
    >>> round(a, 4), round(p, 4), round(v, 4)
    (0.015, 1.0, 1.0)

    """
    lam = np.asarray(wavelength, dtype=float)
    r = np.asarray(ratio, dtype=float)
    ok = np.isfinite(r) & (lam > band[0]) & (lam < band[1])
    if ok.sum() < 10:
        return np.nan, np.nan, np.nan
    y = r[ok] / r[ok].mean() - 1.0
    arg = 2.0 * np.pi * path / lam[ok]
    design = np.c_[np.cos(arg), np.sin(arg), np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    total = ((y - y.mean()) ** 2).sum()
    explained = 1.0 - (resid**2).sum() / total if total > 0 else np.nan
    return float(np.hypot(coef[0], coef[1])), float(np.arctan2(-coef[1], coef[0])), float(explained)


def fit_ripple_path(wavelength, ratios, paths, band: tuple[float, float] = RIPPLE_BAND) -> float:
    r"""Path difference $D$ shared by several shape ratios, by a grid search.

    For each trial $D$ every ratio is fitted with its own amplitude and phase (:func:`fit_ripple`); the
    chosen $D$ minimises the summed squared residual.

    Parameters
    ----------
    wavelength : array_like
        Wavelength in µm.
    ratios : sequence of array_like
        Shape ratios, one per block.
    paths : array_like
        Trial path differences in µm.
    band : tuple of float, optional
        Wavelength range of the fit, µm.

    Returns
    -------
    float
        The best path difference, µm.

    Examples
    --------
    >>> import numpy as np
    >>> lam = np.linspace(0.85, 1.72, 88)
    >>> rs = [ripple(lam, 0.01, p, 2.4) for p in (0.0, 1.0, 2.0)]
    >>> round(fit_ripple_path(lam, rs, np.arange(1.5, 3.5, 0.01)), 2)
    2.4

    """
    lam = np.asarray(wavelength, dtype=float)
    ok = (lam > band[0]) & (lam < band[1])
    cost = []
    for path in np.asarray(paths, dtype=float):
        total = 0.0
        for ratio in ratios:
            amp, phase, _ = fit_ripple(lam, ratio, path, band)
            r = np.asarray(ratio, dtype=float)
            use = ok & np.isfinite(r)
            y = r[use] / r[use].mean()
            model = ripple(lam[use], amp, phase, path)
            total += float(((y / y.mean() - model / model.mean()) ** 2).sum())
        cost.append(total)
    return float(np.asarray(paths, dtype=float)[int(np.argmin(cost))])


def interpolate_ripple(time: float, times, amplitudes, phases) -> tuple[float, float]:
    r"""Ripple amplitude and phase at a given time, from measurements at other times.

    Phases are unwrapped in time order, then amplitude and phase are interpolated linearly; outside the
    measured times they are extrapolated linearly from the two nearest measurements.

    Parameters
    ----------
    time : float
        Time at which to predict (for example MJD, days).
    times : array_like
        Times of the measurements, same unit.
    amplitudes : array_like
        Measured amplitudes $A$, dimensionless.
    phases : array_like
        Measured phases $\phi$, radians.

    Returns
    -------
    amplitude : float
        Predicted $A$.
    phase : float
        Predicted $\phi$ in radians (unwrapped, not reduced to $(-\pi, \pi]$).

    Examples
    --------
    >>> a, p = interpolate_ripple(1.5, [0.0, 1.0, 2.0], [0.01, 0.02, 0.03], [3.0, -3.0, -2.5])
    >>> round(a, 3), round(p, 3)
    (0.025, 3.533)

    """
    t = np.asarray(times, dtype=float)
    order = np.argsort(t)
    t = t[order]
    amp = np.asarray(amplitudes, dtype=float)[order]
    ph = np.unwrap(np.asarray(phases, dtype=float)[order])
    if t[0] <= time <= t[-1]:
        return float(np.interp(time, t, amp)), float(np.interp(time, t, ph))
    pick = slice(0, 2) if time < t[0] else slice(-2, None)
    slope_a = np.polyfit(t[pick], amp[pick], 1)
    slope_p = np.polyfit(t[pick], ph[pick], 1)
    return float(np.polyval(slope_a, time)), float(np.polyval(slope_p, time))


@dataclass
class RippleModel:
    r"""Time-dependent ripple of the prism sensitivity shape, relative to the time-averaged $K$.

    The ripple $R(\lambda) = 1 + A\cos(2\pi D/\lambda + \phi)$ multiplies $K$, divided by its mean over
    1.0 to 1.6 µm, so that $K_t = K\,R/\langle R\rangle_{1.0-1.6\,\mu m}$. $A$ and $\phi$ are interpolated
    in time between the observing blocks of the same ice-accumulation segment (never across a removal of
    the ice). On segment 0, each detector $d$ has its own amplitude scale $s_d$, phase offset $c_d$ and phase
    drift $r_d$:

    $$A_d(t) = s_d\,A(t), \qquad \phi_d(t) = \phi(t) + c_d + r_d\,(t - t_0).$$

    Read from ``products/roman_disperser/prism_ripple_1042.yaml`` (``scripts/build_prism_ripple.py``).

    Parameters
    ----------
    path : float
        Path difference $D$, µm.
    removals : numpy.ndarray
        MJD of each removal of the ice (segment boundaries), days.
    mjd, amplitude, phase : numpy.ndarray
        Time (MJD, days), amplitude $A$ and phase $\phi$ (radians) of the common ripple in each block.
    detectors : dict, optional
        ``{sca: (s_d, c_d [rad], r_d [rad/day])}``, valid on segment 0.
    reference_mjd : float, optional
        $t_0$ of the drift, MJD.
    band : tuple of float, optional
        Wavelength range (µm) where the ripple is measured; it is held at its edge values outside.

    Examples
    --------
    >>> m = RippleModel(2.0, np.array([10.0]), np.array([0.0, 2.0]), np.array([0.01, 0.03]), np.zeros(2))
    >>> a, p, kind = m.parameters(1.0, sca=3)  # no per-detector parameters: the common ripple
    >>> round(a, 4), round(p, 4), kind
    (0.02, 0.0, 'common')

    """

    path: float
    removals: np.ndarray
    mjd: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    detectors: dict = field(default_factory=dict)
    reference_mjd: float = 0.0
    band: tuple[float, float] = RIPPLE_BAND

    def segment(self, mjd: float) -> int:
        """Ice-accumulation segment of a time: number of ice removals at or before it.

        Parameters
        ----------
        mjd : float
            Time, MJD (days).

        Returns
        -------
        int
            0 before the first removal, 1 after it, and so on.

        """
        return int(np.searchsorted(np.sort(self.removals), mjd, side="right"))

    def parameters(self, mjd: float, sca: int | None = None) -> tuple[float, float, str]:
        r"""Amplitude and phase of the ripple at a time, on one detector.

        Parameters
        ----------
        mjd : float
            Time, MJD (days).
        sca : int, optional
            Detector. Its own parameters are used on segment 0 when known; otherwise the common ripple.

        Returns
        -------
        amplitude : float
            $A$, dimensionless.
        phase : float
            $\phi$, radians (unwrapped).
        model : str
            ``"per-detector"`` or ``"common"``.

        Raises
        ------
        ValueError
            If no block was measured in the segment of ``mjd``.

        """
        seg = self.segment(mjd)
        same = np.array([self.segment(t) == seg for t in self.mjd])
        if not same.any():
            raise ValueError(f"no ripple measured in segment {seg} (MJD {mjd})")
        t, a, p = self.mjd[same], self.amplitude[same], self.phase[same]
        if t.size == 1:
            amp, phase = float(a[0]), float(p[0])
        else:
            amp, phase = interpolate_ripple(mjd, t, a, p)
        if seg == 0 and sca in self.detectors:
            scale, offset, drift = self.detectors[sca]
            return scale * amp, phase + offset + drift * (mjd - self.reference_mjd), "per-detector"
        return amp, phase, "common"

    def factor(self, wavelength, mjd: float, sca: int | None = None) -> np.ndarray:
        r"""Multiplicative correction of $K$ at a time: $R/\langle R\rangle_{1.0-1.6\,\mu m}$.

        Parameters
        ----------
        wavelength : array_like
            Wavelength, µm. Outside ``band`` the factor is held at its value at the nearest edge.
        mjd : float
            Time, MJD (days).
        sca : int, optional
            Detector (see `parameters`).

        Returns
        -------
        numpy.ndarray
            Dimensionless factor, mean 1 over 1.0 to 1.6 µm.

        Examples
        --------
        >>> m = RippleModel(2.0, np.array([]), np.array([0.0]), np.array([0.02]), np.array([0.5]))
        >>> f = m.factor(np.linspace(1.0, 1.6, 2001), 0.0)
        >>> round(float(f.mean()), 3)
        1.0

        """
        amp, phase, _ = self.parameters(mjd, sca)
        lam = np.clip(np.asarray(wavelength, dtype=float), *self.band)
        norm = np.linspace(*NORM_BAND, 2001)
        return ripple(lam, amp, phase, self.path) / np.mean(ripple(norm, amp, phase, self.path))

    @classmethod
    def read(cls, path: Path | str) -> RippleModel:
        """Read the model from ``prism_ripple_1042.yaml``.

        Parameters
        ----------
        path : pathlib.Path or str
            The YAML file.

        Returns
        -------
        RippleModel

        """
        import yaml

        with open(path) as fh:
            return cls.from_record(yaml.safe_load(fh)["prism_sensitivity_ripple"])

    @classmethod
    def from_record(cls, rec: dict) -> RippleModel:
        """Build the model from a ``prism_sensitivity_ripple`` record (the inverse of `to_record`).

        Parameters
        ----------
        rec : dict
            Keys ``path_difference_um``, ``blocks`` (``mjd``, ``amplitude``, ``phase_rad``), and optionally
            ``ice_removals`` (``mjd``), ``detectors`` (``reference_mjd``, ``parameters``) and ``fit_band_um``.

        Returns
        -------
        RippleModel

        """
        blocks = rec["blocks"]
        det = rec.get("detectors", {})
        return cls(
            path=float(rec["path_difference_um"]),
            removals=np.array([r["mjd"] for r in rec.get("ice_removals", [])], dtype=float),
            mjd=np.array([b["mjd"] for b in blocks], dtype=float),
            amplitude=np.array([b["amplitude"] for b in blocks], dtype=float),
            phase=np.array([b["phase_rad"] for b in blocks], dtype=float),
            detectors={
                int(p["sca"]): (float(p["scale"]), float(p["offset_rad"]), float(p["drift_rad_per_day"]))
                for p in det.get("parameters", [])
            },
            reference_mjd=float(det.get("reference_mjd", 0.0)),
            band=tuple(rec.get("fit_band_um", RIPPLE_BAND)),
        )

    def to_record(self, blocks: list[str] | None = None) -> dict:
        """Return the model as a plain dictionary, in the layout read by `from_record`.

        Parameters
        ----------
        blocks : list of str, optional
            Names of the blocks, in the order of ``mjd``.

        Returns
        -------
        dict

        Examples
        --------
        >>> m = RippleModel(2.0, np.array([5.0]), np.array([0.0, 9.0]), np.array([0.01, 0.02]), np.zeros(2))
        >>> RippleModel.from_record(m.to_record()).parameters(9.0)[0]
        0.02

        """
        names = blocks or [f"block{i}" for i in range(len(self.mjd))]
        return {
            "path_difference_um": float(self.path),
            "fit_band_um": [float(v) for v in self.band],
            "ice_removals": [{"mjd": float(t)} for t in self.removals],
            "blocks": [
                {
                    "block": n,
                    "mjd": round(float(t), 5),
                    "segment": self.segment(float(t)),
                    "amplitude": round(float(a), 6),
                    "phase_rad": round(float(p), 5),
                }
                for n, t, a, p in zip(names, self.mjd, self.amplitude, self.phase, strict=True)
            ],
            "detectors": {
                "reference_mjd": float(self.reference_mjd),
                "parameters": [
                    {
                        "sca": int(k),
                        "scale": round(float(v[0]), 5),
                        "offset_rad": round(float(v[1]), 5),
                        "drift_rad_per_day": round(float(v[2]), 6),
                    }
                    for k, v in sorted(self.detectors.items())
                ],
            },
        }


def block_departures(
    wavelength,
    spectra,
    reference,
    edges,
    band: tuple[float, float] = NORM_BAND,
) -> np.ndarray:
    r"""Shape departure of each spectrum of one star from the star's mean spectrum, in wavelength bins.

    Dividing by the star's own mean removes the star, its template and any time-independent calibration,
    leaving how each epoch departs from the average: the single-star version of $K_b/K$. Each spectrum is
    divided by the mean of the reference spectra, normalised to a mean of 1 over `band`, and reduced to the
    median of each bin; each bin is finally divided by its mean over the reference spectra.

    Parameters
    ----------
    wavelength : array_like, shape (n,)
        Wavelength grid in µm, common to all spectra.
    spectra : array_like, shape (m, n)
        One spectrum per epoch (for example the mean calibrated spectrum of the star in each observing block),
        any flux unit.
    reference : array_like of bool, shape (m,)
        Epochs that define the mean; the other epochs are still returned, relative to that mean.
    edges : array_like, shape (k + 1,)
        Bin edges in µm.
    band : tuple of float, optional
        Normalisation range in µm (default 1.0–1.6).

    Returns
    -------
    numpy.ndarray, shape (m, k)
        Departure of each epoch in each bin, dimensionless; 1 means no departure.

    Examples
    --------
    >>> lam = np.linspace(0.8, 1.8, 101)
    >>> spectra = np.array([1 + 0.01 * np.cos(9 * lam), 1 - 0.01 * np.cos(9 * lam)])
    >>> d = block_departures(lam, spectra, [True, True], [0.9, 1.3, 1.7])
    >>> np.round(d, 3)
    array([[0.993, 1.005],
           [1.007, 0.995]])

    """
    lam = np.asarray(wavelength, dtype=float)
    f = np.asarray(spectra, dtype=float)
    ref = np.asarray(reference, dtype=bool)
    norm = (lam > band[0]) & (lam < band[1])
    rel = f / np.mean(f[ref], axis=0)
    rel = rel / np.mean(rel[:, norm], axis=1, keepdims=True)
    e = np.asarray(edges, dtype=float)
    binned = np.array(
        [[np.median(r[(lam >= lo) & (lam < hi)]) for lo, hi in zip(e[:-1], e[1:], strict=True)] for r in rel]
    )
    return binned / binned[ref].mean(axis=0)
