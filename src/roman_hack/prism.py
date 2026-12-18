r"""Roman WFI prism (P127) traces: prediction, empirical registration and box extraction.

The trace model is the ground (pre-flight) prism optical model distributed with
``roman_disperser`` (``Roman_prism_OpticalModel_v0.8.yaml``), evaluated with its JAX
implementation. On commissioning data the predicted traces are offset from the observed ones,
so this module measures the offsets on bright stars and corrects them:

- cross-dispersion (x): a shift $\Delta x$, found by maximising the light collected along all
  predicted star traces (:func:`register_cross_dispersion`);
- along-dispersion (y): the position of the sharp red cut-off of the prism sensitivity
  (about 1.82 µm), measured per star (:func:`red_edge_offset`) and fitted as a plane over the
  detector (:func:`fit_plane`).

Pixel convention: all functions take and return **0-based** detector pixels, as returned by the
Level 2 GWCS (``meta.wcs.invert``). The optical model uses 1-based (FITS) pixels
(``crpix = 2044.5`` for 4088 pixels); the conversion is done here.

Wavelengths are in µm, images in the units of the Level 2 file (DN/s for prism ``_cal``
files, whose ``photometry`` conversion is not populated).
"""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from jax.scipy.ndimage import map_coordinates

from roman_hack.disperser_data import (  # noqa: F401  (re-exported: the reference files used to live here)
    DATA_DIR,
    PRISM_MODEL,
    PRISM_SENSITIVITY,
    load_sensitivity,
    prism_model_path,
)


def sensitivity_edges(wavelength: np.ndarray, sensitivity: np.ndarray) -> tuple[float, float]:
    """Wavelengths of the steepest rise (blue edge) and steepest fall (red edge) of a sensitivity curve.

    Parameters
    ----------
    wavelength : numpy.ndarray
        Wavelength in µm, increasing.
    sensitivity : numpy.ndarray
        Sensitivity (any normalisation).

    Returns
    -------
    blue, red : float
        Edge wavelengths in µm; the blue edge is searched below 1.0 µm, the red one above 1.5 µm.

    Examples
    --------
    >>> wl = np.linspace(0.6, 2.0, 1401)
    >>> s = ((wl > 0.76) & (wl < 1.82)).astype(float)
    >>> [round(v, 2) for v in sensitivity_edges(wl, s)]
    [0.76, 1.82]

    """
    g = np.gradient(sensitivity, wavelength)
    blue = wavelength < 1.0
    red = wavelength > 1.5
    return float(wavelength[blue][np.argmax(g[blue])]), float(wavelength[red][np.argmin(g[red])])


def _as_plane(c) -> tuple[float, float, float]:
    return (float(c[0]), float(c[1]), float(c[2]))


def plane(coeffs, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    r"""Evaluate $a + b\,\hat x + c\,\hat y$ on the detector.

    $\hat x = (x - 2043.5)/2044$ and $\hat y = (y - 2043.5)/2044$ for 0-based pixels, so
    $\hat x, \hat y \in [-1, 1]$ over the 4088 × 4088 detector and $b$, $c$ are the changes
    from the centre to the edge.

    Parameters
    ----------
    coeffs : sequence of 3 float
        $(a, b, c)$, in the units of the result (e.g. pixels).
    x, y : float or numpy.ndarray
        0-based detector pixels.

    Returns
    -------
    numpy.ndarray
        Plane value(s).

    Examples
    --------
    >>> float(plane((1.0, 2.0, -3.0), 4087.5, -0.5))  # outer pixel edges: x̂ = 1, ŷ = -1
    6.0

    """
    a, b, c = coeffs
    return a + b * (np.asarray(x) - 2043.5) / 2044.0 + c * (np.asarray(y) - 2043.5) / 2044.0


@dataclass(frozen=True)
class PrismTrace:
    r"""Prism trace model for one detector, with optional empirical offsets.

    Parameters
    ----------
    payload : dict
        ``roman_disperser.optical_model_jax.make_sca_payload`` output for this detector, order 1.
    sca : int
        Detector number.
    dx_plane : tuple of float, optional
        Cross-dispersion shift added to the model trace, as a plane
        $\Delta x = a + b\,\hat x + c\,\hat y$ (pixels; see :func:`plane`). Default no shift.
    dy_plane : tuple of float, optional
        Along-dispersion shift as a plane $\Delta y = a + b\,\hat x + c\,\hat y$ (pixels).
        Default no shift.

    """

    payload: dict
    sca: int
    dx_plane: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dy_plane: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_model(cls, sca: int, model_file: Path | str | None = None) -> PrismTrace:
        """Build the trace model of one detector from the prism optical model YAML.

        Parameters
        ----------
        sca : int
            Detector number, 1 to 18.
        model_file : pathlib.Path or str, optional
            Optical-model YAML; default the cached ground model (:func:`prism_model_path`).

        Returns
        -------
        PrismTrace
            Model without empirical offsets.

        """
        from roman_disperser import optical_model_jax as omj
        from roman_disperser.optical_model import RomanOpticalModel

        model = RomanOpticalModel(str(model_file or prism_model_path()))
        return cls(payload=omj.make_sca_payload(model, sca=sca, order="1"), sca=sca)

    def with_offsets(self, dx_plane, dy_plane) -> PrismTrace:
        """Return a copy with empirical offsets.

        Parameters
        ----------
        dx_plane, dy_plane : sequence of 3 float
            Plane coefficients $(a, b, c)$ of the cross- and along-dispersion shifts (pixels).

        Returns
        -------
        PrismTrace
            New trace model.

        """
        return PrismTrace(self.payload, self.sca, _as_plane(dx_plane), _as_plane(dy_plane))

    def dx(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        r"""Cross-dispersion shift at direct position $(x, y)$ (0-based pixels), in pixels."""
        return plane(self.dx_plane, x, y)

    def dy(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        r"""Along-dispersion shift at direct position $(x, y)$ (0-based pixels), in pixels."""
        return plane(self.dy_plane, x, y)

    def __call__(self, x, y, wavelength) -> tuple[jax.Array, jax.Array]:
        """Dispersed position of a source at direct position $(x, y)$ for given wavelengths.

        Parameters
        ----------
        x, y : float or array_like
            Direct (undispersed) position, 0-based pixels.
        wavelength : float or array_like
            Wavelength in µm. Broadcasts against ``x`` and ``y``.

        Returns
        -------
        xt, yt : jax.Array
            Trace position, 0-based pixels, including the empirical offsets.

        Examples
        --------
        >>> trace = PrismTrace.from_model(sca=1)  # doctest: +SKIP
        >>> xt, yt = trace(1000.0, 2000.0, jnp.linspace(0.8, 1.8, 5))  # doctest: +SKIP

        """
        from roman_disperser import optical_model_jax as omj

        xt, yt = omj.trace_sca(
            self.payload, jnp.asarray(x) + 1.0, jnp.asarray(y) + 1.0, jnp.asarray(wavelength)
        )
        return xt - 1.0 + jnp.asarray(self.dx(x, y)), yt - 1.0 + jnp.asarray(self.dy(x, y))


def sample_along_trace(
    image: np.ndarray, xt: np.ndarray, yt: np.ndarray, half_width: int = 3, pad: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Sum an image across a near-vertical trace, row by row.

    For each detector row between the trace ends (plus ``pad`` rows each side), the trace's
    x position is interpolated and the image is summed over ``2 * half_width + 1`` columns
    centred on it (bilinear interpolation). Masked pixels must be NaN; each masked sample is
    replaced by linear interpolation along the same column offset from the neighbouring rows; a
    column offset with no valid sample is replaced by the mean of the others.

    Parameters
    ----------
    image : numpy.ndarray
        2-D image (rows = y), NaN where masked.
    xt, yt : numpy.ndarray
        Trace positions (0-based pixels) at increasing or decreasing wavelength.
    half_width : int, optional
        Half width of the summing window across the trace (pixels).
    pad : int, optional
        Extra rows beyond each trace end (pixels).

    Returns
    -------
    rows : numpy.ndarray
        Row coordinates (y, pixels).
    profile : numpy.ndarray
        Summed signal per row, in image units × pixels.

    Examples
    --------
    >>> img = np.zeros((50, 20)); img[10:40, 9:12] = 1.0
    >>> rows, prof = sample_along_trace(img, np.full(2, 10.0), np.array([10.0, 39.0]), 1, 2)
    >>> float(prof[rows == 20][0])
    3.0

    """
    xt = np.asarray(xt, dtype=float)
    yt = np.asarray(yt, dtype=float)
    order = np.argsort(yt)
    rows = np.arange(np.floor(yt.min()) - pad, np.ceil(yt.max()) + pad + 1)
    xc = np.interp(rows, yt[order], xt[order])
    offsets = np.arange(-half_width, half_width + 1)
    yy = np.broadcast_to(rows[:, None], (rows.size, offsets.size))
    xx = xc[:, None] + offsets[None, :]
    vals = np.array(
        map_coordinates(
            jnp.asarray(image, dtype=jnp.float32),
            [jnp.asarray(yy), jnp.asarray(xx)],
            order=1,
            mode="constant",
            cval=jnp.nan,
        )
    )
    # fill masked samples from the adjacent rows of the same column (the spectrum is smooth along y)
    for k in range(offsets.size):
        col = vals[:, k]
        ok = np.isfinite(col)
        if 2 <= ok.sum() < col.size:
            vals[:, k] = np.interp(rows, rows[ok], col[ok])
    # a fully masked column (bad detector column) is replaced by the mean of the valid ones
    nvalid = np.isfinite(vals).sum(axis=1)
    profile = np.where(nvalid > 0, np.nansum(vals, axis=1) * offsets.size / np.maximum(nvalid, 1), np.nan)
    return rows, profile


def register_cross_dispersion(
    image: np.ndarray, xt: jax.Array, yt: jax.Array, search: np.ndarray, scale: float | None = None
) -> tuple[float, np.ndarray]:
    r"""Find the common x shift that puts most light on a set of predicted traces.

    The score of a shift $\delta$ is
    $\sum_{i,\lambda} \tanh\left(I(y_{i\lambda}, x_{i\lambda}+\delta)/s\right)$,
    so that each bright star counts about equally.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, masked pixels set to 0.
    xt, yt : jax.Array
        Predicted traces, shape (n_sources, n_wavelengths), 0-based pixels.
    search : numpy.ndarray
        Trial shifts in pixels.
    scale : float, optional
        Softening scale $s$; default 5 times the image standard deviation.

    Returns
    -------
    best : float
        Shift with the highest score (pixels).
    scores : numpy.ndarray
        Score for each trial shift.

    """
    img = jnp.asarray(image, dtype=jnp.float32)
    s = float(scale if scale is not None else 5 * np.std(image))

    def score(d):
        v = map_coordinates(img, [yt, xt + d], order=1, mode="constant", cval=0.0)
        return jnp.sum(jnp.tanh(v / s))

    scores = np.asarray(jax.vmap(score)(jnp.asarray(search, dtype=jnp.float32)), dtype=float)
    return float(search[np.argmax(scores)]), scores


def cross_dispersion_centre(
    image: np.ndarray, xt: np.ndarray, yt: np.ndarray, half_width: int = 6, min_rows: int = 10
) -> tuple[float, float, float]:
    r"""Sub-pixel cross-dispersion offset of a trace from its predicted path.

    For every detector row the trace covers, the raw pixels within ±``half_width`` columns of the predicted
    centre $x_c(y)$ are taken at their offsets $u = x_{\rm pix} - x_c(y)$. The pooled samples are fitted
    with a Gaussian plus a constant; the Gaussian centre is the offset. Because $x_c$ moves by fractions of
    a pixel from row to row (tilt and curvature of the trace), the pooled profile is sampled at many
    sub-pixel phases, and the fit is free of the pixel locking that a shift-and-sum score with bilinear
    interpolation shows for nearly vertical traces.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    xt, yt : numpy.ndarray
        Predicted trace path (0-based pixels), e.g. over a wavelength range.
    half_width : int, optional
        Half width of the window across the trace (pixels).
    min_rows : int, optional
        Fewest rows with valid data for a fit.

    Returns
    -------
    offset : float
        Observed minus predicted cross-dispersion position (pixels); NaN if the fit fails.
    error : float
        Formal 1σ error of the offset, with the covariance scaled to the fit's residuals (pixels).
    width : float
        Gaussian σ of the profile (pixels).

    Examples
    --------
    >>> import numpy as np
    >>> yy, xx = np.mgrid[0:300, 0:200]
    >>> img = 50 * np.exp(-0.5 * ((xx - 100.37) / 1.1) ** 2) * ((yy > 50) & (yy < 250))
    >>> off, err, w = cross_dispersion_centre(img, np.full(50, 100.0), np.linspace(60, 240, 50))
    >>> round(off, 2), round(w, 2)
    (0.37, 1.1)

    """
    from scipy.optimize import curve_fit

    xt = np.asarray(xt, dtype=float)
    yt = np.asarray(yt, dtype=float)
    order = np.argsort(yt)
    rows = np.arange(int(np.ceil(yt.min())), int(np.floor(yt.max())) + 1)
    rows = rows[(rows >= 0) & (rows < image.shape[0])]
    xc = np.interp(rows, yt[order], xt[order])
    cols = np.floor(xc)[:, None].astype(int) + np.arange(-half_width, half_width + 2)[None, :]
    inside = (cols >= 0) & (cols < image.shape[1])
    vals = np.where(inside, image[rows[:, None], np.clip(cols, 0, image.shape[1] - 1)], np.nan)
    u = cols - xc[:, None]
    ok = np.isfinite(vals) & (np.abs(u) <= half_width)
    if ok.any(axis=1).sum() < min_rows:
        return float("nan"), float("nan"), float("nan")
    u, v = u[ok], vals[ok]

    def model(t, a, mu, sig, b):
        return a * np.exp(-0.5 * ((t - mu) / sig) ** 2) + b

    b0 = float(np.median(v))
    core = np.abs(u) < 2
    if core.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    p0 = (float(np.percentile(v[core], 90) - b0), 0.0, 1.2, b0)
    try:
        p, cov = curve_fit(
            model,
            u,
            v,
            p0=p0,
            bounds=([0, -half_width / 2, 0.4, -np.inf], [np.inf, half_width / 2, 4.0, np.inf]),
        )
    # parenthesized on purpose (and kept so by fmt: skip): parsers older than Python 3.14 read it
    except (RuntimeError, ValueError):  # fmt: skip
        return float("nan"), float("nan"), float("nan")
    err = float(np.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) else float("nan")
    return float(p[1]), err, float(p[2])


def cross_dispersion_offsets(
    image: np.ndarray,
    trace: PrismTrace,
    x: np.ndarray,
    y: np.ndarray,
    wavelength_edges=(0.85, 1.7),
    half_width: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-dispersion offsets of many traces, optionally in wavelength segments.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    trace : PrismTrace
        Trace model; offsets are measured relative to it.
    x, y : numpy.ndarray
        Direct positions (0-based pixels).
    wavelength_edges : sequence of float, optional
        Segment edges in µm; one segment by default (0.85 to 1.7 µm).
    half_width : int, optional
        Half width of the window across the trace (pixels).

    Returns
    -------
    offset, error : numpy.ndarray
        Shape ``(len(x), len(wavelength_edges) - 1)``, pixels (see :func:`cross_dispersion_centre`).

    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.asarray(wavelength_edges, dtype=float)
    off = np.full((x.size, edges.size - 1), np.nan)
    err = np.full_like(off, np.nan)
    for j in range(edges.size - 1):
        wl = jnp.linspace(edges[j], edges[j + 1], 40)
        xt, yt = (np.asarray(v) for v in trace(jnp.asarray(x)[:, None], jnp.asarray(y)[:, None], wl[None, :]))
        for i in range(x.size):
            off[i, j], err[i, j], _ = cross_dispersion_centre(image, xt[i], yt[i], half_width)
    return off, err


def trace_tilt(
    trace: PrismTrace,
    x: np.ndarray,
    y: np.ndarray,
    wavelength_edges,
    offsets: np.ndarray,
    min_segments: int = 4,
) -> np.ndarray:
    r"""Tilt of observed traces relative to the model, from cross-dispersion offsets in wavelength segments.

    For each star, the segment offsets of :func:`cross_dispersion_offsets` are fitted with a straight line
    against the detector row of each segment's centre (the mean row of the model trace over the segment).
    The slope $\mathrm{d}\Delta x/\mathrm{d}y$ is returned as an angle.

    Parameters
    ----------
    trace : PrismTrace
        Trace model the offsets were measured against.
    x, y : numpy.ndarray
        Direct positions (0-based pixels).
    wavelength_edges : sequence of float
        Segment edges (µm), as passed to :func:`cross_dispersion_offsets`.
    offsets : numpy.ndarray
        Segment offsets, shape ``(len(x), len(wavelength_edges) - 1)`` (pixels).
    min_segments : int, optional
        Fewest finite segments for a fit.

    Returns
    -------
    numpy.ndarray
        Tilt in degrees, $\arctan(\mathrm{d}\Delta x/\mathrm{d}y)$: positive when the observed trace leans
        towards $+x$ with increasing row (towards the blue end). NaN where too few segments.

    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.asarray(wavelength_edges, dtype=float)
    rows = np.empty((x.size, edges.size - 1))
    for j in range(edges.size - 1):
        wl = jnp.linspace(edges[j], edges[j + 1], 40)
        _, yt = trace(jnp.asarray(x)[:, None], jnp.asarray(y)[:, None], wl[None, :])
        rows[:, j] = np.asarray(yt).mean(axis=1)
    tilt = np.full(x.size, np.nan)
    for i in range(x.size):
        ok = np.isfinite(offsets[i])
        if ok.sum() >= min_segments:
            tilt[i] = np.degrees(np.arctan(np.polyfit(rows[i, ok], offsets[i, ok], 1)[0]))
    return tilt


def edge_offset(
    rows: np.ndarray,
    profile: np.ndarray,
    y_model: float,
    kind: str = "rise",
    window: float = 60.0,
    subpixel: bool = False,
) -> float:
    """Offset between an observed and a predicted sharp edge along a prism trace.

    The prism traces run from red (low y) to blue (high y). The red cut-off of the sensitivity is
    therefore a sharp **rise** of the profile with increasing row, and the blue cut-off a sharp
    **fall**. The observed edge is the row of steepest rise (or fall) within ``window`` pixels of the
    prediction, after a 5-row running median.

    Parameters
    ----------
    rows, profile : numpy.ndarray
        Output of :func:`sample_along_trace`; NaN rows are interpolated over.
    y_model : float
        Predicted row of the edge (pixels).
    kind : {"rise", "fall"}, optional
        "rise" for the red cut-off, "fall" for the blue one.
    window : float, optional
        Search half-window (pixels).
    subpixel : bool, optional
        Refine the steepest step by the centroid of it and its two neighbours (exact for an edge
        spread over up to two rows). Without it the result is quantised to half-integer rows relative
        to the profile's row grid.

    Returns
    -------
    float
        Observed minus predicted edge row (pixels); NaN if the profile has too few valid rows.

    Examples
    --------
    >>> rows = np.arange(0.0, 200.0)
    >>> edge_offset(rows, np.where(rows >= 112, 1.0, 0.0), y_model=100.0)
    11.5
    >>> edge_offset(rows, np.where(rows <= 90, 1.0, 0.0), y_model=100.0, kind="fall")
    -9.5

    """
    from scipy.ndimage import median_filter

    if kind not in ("rise", "fall"):
        raise ValueError(f"kind must be 'rise' or 'fall', not {kind!r}")
    ok = np.isfinite(profile)
    if ok.sum() < 20:
        return float("nan")
    p = median_filter(np.interp(rows, rows[ok], profile[ok]), 5)
    sel = np.abs(rows - y_model) < window
    if sel.sum() < 3:  # the window lies off the sampled rows (trace leaves the detector)
        return float("nan")
    d = np.diff(p[sel])
    i = int(np.argmax(d) if kind == "rise" else np.argmin(d))
    shift = 0.0
    if subpixel and 0 < i < d.size - 1:
        w = np.clip(d[i - 1 : i + 2] * (1 if kind == "rise" else -1), 0, None)
        if w.sum() > 0:
            shift = float(np.dot(w, (-1.0, 0.0, 1.0)) / w.sum())
    return float(0.5 * (rows[sel][i] + rows[sel][i + 1]) + shift - y_model)


def red_edge_offset(rows: np.ndarray, profile: np.ndarray, y_model: float, window: float = 60.0) -> float:
    """Offset of the red cut-off: :func:`edge_offset` with ``kind="rise"``.

    Parameters
    ----------
    rows, profile : numpy.ndarray
        Output of :func:`sample_along_trace`.
    y_model : float
        Predicted row of the red edge (pixels).
    window : float, optional
        Search half-window (pixels).

    Returns
    -------
    float
        Observed minus predicted edge row (pixels).

    Examples
    --------
    >>> rows = np.arange(0.0, 200.0)
    >>> red_edge_offset(rows, np.where(rows >= 112, 1.0, 0.0), y_model=100.0)
    11.5

    """
    return edge_offset(rows, profile, y_model, kind="rise", window=window)


def fit_plane(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, clip: float = 3.0, iterations: int = 5
) -> tuple[np.ndarray, float, np.ndarray]:
    r"""Fit $z = a + b\,\hat x + c\,\hat y$ with iterative sigma clipping.

    $\hat x = (x - 2043.5)/2044$, $\hat y = (y - 2043.5)/2044$ (0-based detector pixels), so
    $b$ and $c$ are the changes from the detector centre to its edge.

    Parameters
    ----------
    x, y : numpy.ndarray
        Positions (0-based pixels).
    z : numpy.ndarray
        Values to fit (e.g. edge offsets in pixels).
    clip : float, optional
        Rejection threshold in units of the robust scatter (1.4826 × MAD).
    iterations : int, optional
        Number of fit-and-clip passes.

    Returns
    -------
    coeffs : numpy.ndarray
        $(a, b, c)$.
    scatter : float
        Robust scatter of the kept residuals.
    keep : numpy.ndarray
        Boolean mask of the points kept in the final fit.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> x, y = rng.uniform(0, 4087, (2, 200))
    >>> z = 5 + 2 * (x - 2043.5) / 2044 - 30 * (y - 2043.5) / 2044 + rng.normal(0, 1, 200)
    >>> z[:10] += 50
    >>> c, s, keep = fit_plane(x, y, z)
    >>> np.round(c).tolist(), int((~keep[:10]).sum())
    ([5.0, 2.0, -30.0], 10)

    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    a = np.c_[np.ones_like(x), (x - 2043.5) / 2044.0, (y - 2043.5) / 2044.0]
    keep = np.isfinite(z)
    coeffs = np.zeros(3)
    scatter = float("nan")
    for _ in range(iterations):
        coeffs, *_ = np.linalg.lstsq(a[keep], z[keep], rcond=None)
        res = z - a @ coeffs
        scatter = float(1.4826 * np.median(np.abs(res[keep])))
        keep = np.isfinite(z) & (np.abs(res) < clip * scatter)
    return coeffs, scatter, keep


def fit_plane_ransac(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, tol: float = 6.0, trials: int = 3000, seed: int = 0
) -> tuple[np.ndarray, int]:
    r"""Fit $z = a + b\,\hat x + c\,\hat y$ robustly by random sampling (RANSAC).

    Planes through random triplets are scored by the number of points within ``tol``; the best one is
    refined by least squares on its inliers. Use it when most measurements may be wrong (for example
    edges found on neighbours), where :func:`fit_plane` would follow the outliers.

    Parameters
    ----------
    x, y : numpy.ndarray
        Positions (0-based pixels).
    z : numpy.ndarray
        Values (pixels); NaN values are ignored.
    tol : float, optional
        Inlier tolerance (pixels).
    trials : int, optional
        Number of random triplets.
    seed : int, optional
        Seed of the random generator (the result is deterministic).

    Returns
    -------
    coeffs : numpy.ndarray
        $(a, b, c)$.
    n_inliers : int
        Number of points within ``tol`` of the returned plane.

    Examples
    --------
    >>> rng = np.random.default_rng(3)
    >>> x, y = rng.uniform(0, 4087, (2, 60))
    >>> z = 10 - 100 * (y - 2043.5) / 2044 + rng.normal(0, 1, 60)
    >>> z[:35] = rng.uniform(-200, 200, 35)  # most points are wrong
    >>> c, n = fit_plane_ransac(x, y, z)
    >>> np.round(c, -1).tolist(), n >= 25
    ([10.0, 0.0, -100.0], True)

    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    a = np.c_[np.ones_like(x), (x - 2043.5) / 2044.0, (y - 2043.5) / 2044.0]
    ok = np.flatnonzero(np.isfinite(z))
    rng = np.random.default_rng(seed)
    best, best_n = np.zeros(3), -1
    for _ in range(trials):
        i = rng.choice(ok, 3, replace=False)
        try:
            c = np.linalg.solve(a[i], z[i])
        except np.linalg.LinAlgError:
            continue
        n = int(np.sum(np.abs(z[ok] - a[ok] @ c) < tol))
        if n > best_n:
            best, best_n = c, n
    inl = ok[np.abs(z[ok] - a[ok] @ best) < tol]
    if inl.size >= 3:
        best, *_ = np.linalg.lstsq(a[inl], z[inl], rcond=None)
    return best, int(np.sum(np.abs(z[ok] - a[ok] @ best) < tol))


def box_extract(
    image: np.ndarray, trace: PrismTrace, x: float, y: float, wavelength: np.ndarray, half_width: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Box extraction of a prism spectrum on its (corrected) trace.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    trace : PrismTrace
        Trace model, normally with empirical offsets.
    x, y : float
        Direct position of the source (0-based pixels).
    wavelength : numpy.ndarray
        Wavelength grid (µm) on which to sample the trace; increasing.
    half_width : int, optional
        Half width of the extraction box across the trace (pixels).

    Returns
    -------
    wavelength : numpy.ndarray
        Wavelength of each detector row on the trace (µm), increasing.
    counts : numpy.ndarray
        Summed signal per row (image units × pixels, e.g. DN/s), not flux-calibrated.

    """
    xt, yt = trace(x, y, wavelength)
    rows, prof = sample_along_trace(image, np.asarray(xt), np.asarray(yt), half_width=half_width, pad=0)
    order = np.argsort(np.asarray(yt))
    lam = np.interp(rows, np.asarray(yt)[order], np.asarray(wavelength)[order])
    o = np.argsort(lam)
    return lam[o], prof[o]


def load_gain(reference: str) -> np.ndarray:
    """Per-pixel gain of one detector from its CRDS gain reference file.

    The file is fetched once into ``data/roman/crds/`` and checked against the SHA-256 listed in
    ``roman_hack/refdata.tsv``. Level 2 files name their reference in ``meta.ref_file.gain``.

    Parameters
    ----------
    reference : str
        Reference name, with or without the ``crds://`` prefix (e.g. ``roman_wfi_gain_0056.asdf``).

    Returns
    -------
    numpy.ndarray
        Gain in e⁻/DN on the 4088 × 4088 science array (reference pixels removed); NaN where the
        reference file flags ``DO_NOT_USE``.

    Examples
    --------
    >>> g = load_gain("crds://roman_wfi_gain_0056.asdf")  # doctest: +SKIP
    >>> g.shape, round(float(np.nanmedian(g)), 2)  # doctest: +SKIP
    ((4088, 4088), 2.1)

    """
    import asdf

    from roman_hack.synphot import fetch

    path = fetch(f"roman/crds/{reference.removeprefix('crds://')}")
    with asdf.open(path) as af:
        ref = af["roman"]
        gain = np.array(ref["data"], dtype=float)[4:-4, 4:-4]
        dq = np.asarray(ref["dq"])[4:-4, 4:-4]
    gain[(dq & 1) != 0] = np.nan
    return gain


@dataclass
class Spectrum:
    r"""A flux-calibrated prism spectrum (see :func:`extract_spectrum`).

    Attributes
    ----------
    wavelength : numpy.ndarray
        Wavelength of each detector row on the trace (µm), increasing.
    flux, error : numpy.ndarray
        Flux density $f_\lambda$ and its 1σ error, in erg s⁻¹ cm⁻² Å⁻¹ × ``gain`` (see
        :func:`extract_spectrum`); NaN where the sensitivity is below 5 % of its peak.
    counts : numpy.ndarray
        Background-subtracted box sum per row (image units, DN s⁻¹).
    dispersion : numpy.ndarray
        Ångström per detector row.

    """

    wavelength: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    counts: np.ndarray
    dispersion: np.ndarray


def extract_spectrum(
    image: np.ndarray,
    error: np.ndarray,
    trace: PrismTrace,
    x: float,
    y: float,
    sca: int,
    half_width: int = 3,
    background: tuple[int, int] = (7, 12),
    gain: float = 1.0,
) -> Spectrum:
    r"""Box-extract and flux-calibrate one prism spectrum.

    For each detector row the trace covers, the signal is summed over $2w + 1$ pixels across the trace
    (bilinear sampling on the model path) and a local background is subtracted: the median of the samples
    between ``background[0]`` and ``background[1]`` pixels on both sides, smoothed with a 15-row running
    median. The wavelength of each row comes from the trace model, and

    $$f_\lambda = \frac{g\,C}{S(\lambda)\,|\mathrm{d}\lambda/\mathrm{d}y|},$$

    with $C$ the box sum (DN s⁻¹), $g$ the gain (e⁻/DN), $S$ the pre-flight sensitivity
    ((e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹, :func:`load_sensitivity` with ``normalise=False``) and
    $\mathrm{d}\lambda/\mathrm{d}y$ the dispersion in Å per row. The box misses the PSF wings outside
    ±``half_width``; no aperture correction is applied.

    Parameters
    ----------
    image : numpy.ndarray
        Sky-subtracted image (DN s⁻¹), NaN where masked (:func:`prepare_image`).
    error : numpy.ndarray
        Level 2 ``err`` array (DN s⁻¹).
    trace : PrismTrace
        Trace model, normally the corrected one.
    x, y : float
        Direct position (0-based pixels).
    sca : int
        Detector number (selects the sensitivity curve).
    half_width : int, optional
        Half width $w$ of the extraction box (pixels).
    background : tuple of int, optional
        Inner and outer distance of the background bands from the trace (pixels).
    gain : float, optional
        Electrons per DN; 1 by default, so the flux scale carries the gain as an unknown factor.

    Returns
    -------
    Spectrum
        Wavelength, flux density, error, box sums and dispersion per row.

    """
    wl_s, sens = load_sensitivity(sca, normalise=False)
    good = sens > 0.05 * sens.max()
    lo, hi = float(wl_s[good].min()), float(wl_s[good].max())
    wl = np.linspace(lo, hi, 400)
    xt, yt = (np.asarray(v, dtype=float) for v in trace(x, y, jnp.asarray(wl)))
    rows, box = sample_along_trace(image, xt, yt, half_width=half_width, pad=0)
    _, var = sample_along_trace(np.asarray(error, dtype=float) ** 2, xt, yt, half_width=half_width, pad=0)
    inside = (rows >= yt.min()) & (rows <= yt.max())  # rows beyond the trace ends would clamp the wavelength
    rows, box = rows[inside], box[inside]
    var = var[inside]
    order = np.argsort(yt)
    xc = np.interp(rows, yt[order], xt[order])
    offsets = np.r_[-np.arange(background[0], background[1] + 1), np.arange(background[0], background[1] + 1)]
    yy = np.broadcast_to(rows[:, None], (rows.size, offsets.size))
    side = np.array(
        map_coordinates(
            jnp.asarray(image, dtype=jnp.float32),
            [jnp.asarray(yy), jnp.asarray(xc[:, None] + offsets[None, :])],
            order=1,
            mode="constant",
            cval=jnp.nan,
        )
    )
    from scipy.ndimage import median_filter

    level = np.nanmedian(side, axis=1)
    ok = np.isfinite(level)
    if ok.sum() > 2:
        level = median_filter(
            np.interp(np.arange(rows.size), np.flatnonzero(ok), level[ok]), 15, mode="nearest"
        )
    counts = box - (2 * half_width + 1) * level
    lam = np.interp(rows, yt[order], wl[order])
    disp = np.abs(np.gradient(lam, rows)) * 1e4
    s_row = np.interp(lam, wl_s, sens, left=0.0, right=0.0)
    usable = s_row > 0.05 * sens.max()
    scale = np.where(usable, gain / np.where(usable, s_row * disp, 1.0), np.nan)
    o = np.argsort(lam)
    return Spectrum(lam[o], (counts * scale)[o], (np.sqrt(np.abs(var)) * scale)[o], counts[o], disp[o])


def isolated_stars(
    sources: pl.DataFrame,
    mag: str = "m146",
    mag_total: str = "mtot",
    max_mag: float = 20.5,
    contrast: float = 2.5,
    half_width: float = 12.0,
    half_length: float = 260.0,
    x_range: tuple[float, float] = (150.0, 3938.0),
    y_range: tuple[float, float] = (250.0, 3838.0),
) -> pl.DataFrame:
    """Select unsaturated catalogue stars whose prism spectrum is free of brighter neighbours.

    A star is kept if no other source brighter than ``mag + contrast`` lies within ``half_width``
    pixels across and ``half_length`` pixels along the dispersion, and its direct position is far
    enough from the detector edges for the whole trace to land on it.

    Parameters
    ----------
    sources : polars.DataFrame
        Catalogue projected on the exposure, with columns ``id``, ``x``, ``y`` (0-based direct
        position, pixels), ``is_star``, ``flag_saturated``, ``mag`` and ``mag_total``. Include sources
        just off the detector, whose spectra can still fall on it.
    mag, mag_total : str, optional
        Column names of the star magnitude (selection, AB) and of the magnitude used for the
        neighbours (AB; null for undetected).
    max_mag : float, optional
        Faint limit of the selected stars (AB mag).
    contrast : float, optional
        Neighbours fainter than the star by more than this many magnitudes are ignored.
    half_width, half_length : float, optional
        Half size of the exclusion box across and along the dispersion (pixels).
    x_range, y_range : tuple of float, optional
        Allowed direct positions (pixels).

    Returns
    -------
    polars.DataFrame
        The selected stars, brightest first.

    Examples
    --------
    >>> import polars as pl
    >>> src = pl.DataFrame({"id": [1, 2, 3], "x": [1000.0, 1005.0, 3000.0], "y": [1000.0, 1100.0, 2000.0],
    ...                     "is_star": [True, True, True], "flag_saturated": [False] * 3,
    ...                     "m146": [19.0, 18.0, 19.5], "mtot": [19.0, 18.0, 19.5]})
    >>> isolated_stars(src)["id"].to_list()
    [3]

    """
    bright = sources.filter(pl.col(mag_total).is_not_null())
    cand = sources.filter(
        pl.col("x").is_between(*x_range)
        & pl.col("y").is_between(*y_range)
        & pl.col("is_star")
        & ~pl.col("flag_saturated")
        & (pl.col(mag) < max_mag)
    )
    bx, by, bm, bid = (bright[c].to_numpy() for c in ("x", "y", mag_total, "id"))
    keep = [
        not np.any(
            (bid != r["id"])
            & (np.abs(bx - r["x"]) < half_width)
            & (np.abs(by - r["y"]) < half_length)
            & (bm < r[mag] + contrast)
        )
        for r in cand.iter_rows(named=True)
    ]
    return cand.filter(pl.Series(keep, dtype=pl.Boolean)).sort(mag)


@dataclass(frozen=True)
class Registration:
    r"""Result of :func:`register_traces`.

    Attributes
    ----------
    search, scores : numpy.ndarray
        Trial global $\Delta x$ (pixels) and their light-sum score.
    dx_global : float
        Best common cross-dispersion shift (pixels).
    dx, dy : numpy.ndarray
        Per-star cross-dispersion shift and red-edge offset (pixels; NaN if not measurable).
    dx_plane, dy_plane : numpy.ndarray
        Plane coefficients $(a, b, c)$ fitted to ``dx`` and ``dy`` (pixels; see :func:`plane`).
    dx_scatter, dy_scatter : float
        Robust scatter of the kept points about the planes (pixels).
    keep_dx, keep_dy : numpy.ndarray
        Points kept by the sigma clipping.

    """

    search: np.ndarray
    scores: np.ndarray
    dx_global: float
    dx: np.ndarray
    dx_plane: np.ndarray
    dx_scatter: float
    keep_dx: np.ndarray
    dy: np.ndarray
    dy_plane: np.ndarray
    dy_scatter: float
    keep_dy: np.ndarray


def _per_star_dx(img0, trace, x, y, centre, half):
    wl = jnp.linspace(0.85, 1.7, 60)
    xt, yt = trace(jnp.asarray(x)[:, None], jnp.asarray(y)[:, None], wl[None, :])
    out = np.empty(x.size)
    for i in range(x.size):
        grid = np.arange(centre[i] - half, centre[i] + half + 0.01, 0.1)
        out[i] = register_cross_dispersion(img0, xt[i : i + 1], yt[i : i + 1], grid)[0]
    return out


def _per_star_dy(image, trace, x, y, lam_red, centre, window):
    wl = np.linspace(0.7, 1.95, 300)
    out = np.full(x.size, np.nan)
    for i in range(x.size):
        xr, yr = (np.asarray(v) for v in trace(x[i], y[i], jnp.asarray(wl)))
        rows, prof = sample_along_trace(image, xr, yr)
        y_model = float(np.interp(lam_red, wl, yr)) + centre[i]
        out[i] = red_edge_offset(rows, prof, y_model, window=window) + centre[i]
    return out


def register_traces(
    image: np.ndarray,
    trace: PrismTrace,
    x: np.ndarray,
    y: np.ndarray,
    lam_red: float,
    search: np.ndarray | None = None,
    local: float = 6.0,
    iterations: int = 3,
    start_dx_plane=None,
    start_dy_plane=None,
    robust: bool = False,
) -> Registration:
    r"""Measure the cross- and along-dispersion offsets of predicted traces on stars and fit planes.

    1. Common $\Delta x$: maximise the light-sum score of all traces (0.85 to 1.7 µm) over ``search``.
    2. Per-star $\Delta x$, 0.1 px steps, within ±``local`` px of the common shift; plane fit with
       3σ clipping.
    3. With the $\Delta x$ plane applied, per-star offset of the red cut-off ``lam_red``
       (:func:`red_edge_offset`, ±60 px); plane fit with 3σ clipping.
    4. ``iterations - 1`` refinements: each star is searched again within ±``local``/2 px (across)
       and ±20 px (along) of the current plane's prediction *for that star*, and the planes are refitted.
       This removes the bias of a fixed search window when the shift varies over the detector by more
       than the window.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    trace : PrismTrace
        Trace model to register (its own offsets are kept and the measured ones are relative to it).
    x, y : numpy.ndarray
        Direct positions of isolated stars (0-based pixels), e.g. from :func:`isolated_stars`.
    lam_red : float
        Wavelength of the red cut-off (µm), from :func:`sensitivity_edges`.
    search : numpy.ndarray, optional
        Trial common shifts (pixels); default -60 to 60 in 0.2 px steps.
    local : float, optional
        Half range of the first per-star search around the common shift (pixels).
    iterations : int, optional
        Number of passes (at least 1).
    start_dx_plane, start_dy_plane : sequence of 3 float, optional
        Planes (pixels) applied to the trace before the search, e.g. from :func:`start_planes` when the
        model is off by more than the search windows; the returned offsets and planes include them.
    robust : bool, optional
        If true, the first along-dispersion pass searches ±60 px around the start and fits the plane with
        :func:`fit_plane_ransac` before the usual clipped fit, so that a minority of correct edges
        suffices.

    Returns
    -------
    Registration
        Per-star offsets (relative to ``trace``) and fitted planes after the last pass.

    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if start_dx_plane is not None or start_dy_plane is not None:
        sdx = np.asarray(start_dx_plane if start_dx_plane is not None else (0.0, 0.0, 0.0), dtype=float)
        sdy = np.asarray(start_dy_plane if start_dy_plane is not None else (0.0, 0.0, 0.0), dtype=float)
        shifted = trace.with_offsets(np.add(trace.dx_plane, sdx), np.add(trace.dy_plane, sdy))
        r = register_traces(image, shifted, x, y, lam_red, search, local, iterations, robust=robust)
        px, py = plane(sdx, x, y), plane(sdy, x, y)
        return Registration(
            r.search,
            r.scores,
            r.dx_global,
            r.dx + px,
            r.dx_plane + sdx,
            r.dx_scatter,
            r.keep_dx,
            r.dy + py,
            r.dy_plane + sdy,
            r.dy_scatter,
            r.keep_dy,
        )
    search = np.arange(-60.0, 60.01, 0.2) if search is None else np.asarray(search, dtype=float)
    img0 = np.nan_to_num(image)
    wl = jnp.linspace(0.85, 1.7, 60)
    xt, yt = trace(jnp.asarray(x)[:, None], jnp.asarray(y)[:, None], wl[None, :])
    dx_global, scores = register_cross_dispersion(img0, xt, yt, search)

    dx = _per_star_dx(img0, trace, x, y, np.full(x.size, dx_global), local)
    dx_plane, dx_scatter, keep_dx = fit_plane(x, y, dx)
    t = trace.with_offsets(np.add(trace.dx_plane, dx_plane), trace.dy_plane)
    dy = _per_star_dy(image, t, x, y, lam_red, np.zeros(x.size), 60.0)
    if robust:
        start, _ = fit_plane_ransac(x, y, dy)
        dy = _per_star_dy(image, t, x, y, lam_red, plane(start, x, y), 20.0)
    dy_plane, dy_scatter, keep_dy = fit_plane(x, y, dy)
    for _ in range(max(iterations, 1) - 1):
        # search each star around its plane prediction; offsets stay relative to `trace`
        dx = _per_star_dx(img0, trace, x, y, plane(dx_plane, x, y), local / 2)
        dx_plane, dx_scatter, keep_dx = fit_plane(x, y, dx)
        t = trace.with_offsets(np.add(trace.dx_plane, dx_plane), trace.dy_plane)
        dy = _per_star_dy(image, t, x, y, lam_red, plane(dy_plane, x, y), 20.0)
        dy_plane, dy_scatter, keep_dy = fit_plane(x, y, dy)
    return Registration(
        search, scores, dx_global, dx, dx_plane, dx_scatter, keep_dx, dy, dy_plane, dy_scatter, keep_dy
    )


def trace_ridge(
    image: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    max_lag: float = 700.0,
    binning: int = 2,
    return_map: bool = False,
):
    r"""Mean trace position relative to the direct positions of a set of stars, without a trace model.

    Cross-correlates the image (compressed with $\tanh(I/3\sigma)$ and binned) with spikes at the direct
    positions. The correlation is the average stellar trace: a ridge whose peak is the brightest part of
    the traces, relative to the stars.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    x, y : numpy.ndarray
        Direct positions (0-based pixels; may lie off the detector).
    max_lag : float, optional
        Largest offset searched in each direction (pixels).
    binning : int, optional
        Binning of the image before correlation.
    return_map : bool, optional
        Also return the significance map, indexed ``[i_dy, i_dx]`` with lags
        ``binning * (arange(2 * pad + 1) - pad)``, ``pad = int(max_lag // binning)``.

    Returns
    -------
    dx, dy : float
        Offset of the correlation peak (pixels).
    significance : float
        Peak height above the median, in units of the robust scatter of the correlation map.
    zmap : numpy.ndarray
        Only with ``return_map``: the significance map.

    """
    finite = image[np.isfinite(image)]
    sig = float(np.std(finite[:: max(finite.size // 200000, 1)]))
    n = image.shape[0] // binning
    d = np.tanh(np.nan_to_num(image) / (3 * sig))[: n * binning, : n * binning]
    d = d.reshape(n, binning, n, binning).mean(axis=(1, 3))
    d = d - d.mean()
    pad = int(max_lag // binning)
    size = n + 2 * pad
    spikes = np.zeros((size, size))
    xi = np.round(np.asarray(x) / binning).astype(int) + pad
    yi = np.round(np.asarray(y) / binning).astype(int) + pad
    ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
    np.add.at(spikes, (yi[ok], xi[ok]), 1.0)
    canvas = np.zeros((size, size))
    canvas[pad : pad + n, pad : pad + n] = d
    cc = np.fft.fftshift(
        np.real(np.fft.ifft2(np.fft.fft2(canvas) * np.conj(np.fft.fft2(spikes - spikes.mean()))))
    )
    c0 = size // 2
    win = cc[c0 - pad : c0 + pad + 1, c0 - pad : c0 + pad + 1]
    med = np.median(win)
    z = (win - med) / (1.4826 * np.median(np.abs(win - med)))
    j, i = np.unravel_index(np.argmax(z), z.shape)
    out = (float((i - pad) * binning), float((j - pad) * binning), float(z.max()))
    return (*out, z) if return_map else out


RIDGE_TO_1P2UM = 52.0
"""Along-dispersion offset (pixels) from the ridge of :func:`trace_ridge` to the 1.2 µm point of the trace,
measured on program 1042 SCA 1 (the ridge is the brightest, redder part of the stellar traces)."""


def start_planes(
    image: np.ndarray,
    trace: PrismTrace,
    x: np.ndarray,
    y: np.ndarray,
    regions: int = 4,
    min_sources: int = 10,
    min_significance: float = 8.0,
    tol: tuple[float, float] = (25.0, 40.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Estimate trace-offset planes model-free, region by region, as a start for :func:`register_traces`.

    The detector is cut into ``regions`` × ``regions`` boxes. In each box, :func:`trace_ridge` of the
    sources there gives the mean trace position; the 1.2 µm point is taken :data:`RIDGE_TO_1P2UM` pixels
    above the ridge, and compared with the model's 1.2 µm point at the sources' mean position. A ridge can
    lock on an unrelated structure, so the planes are fitted to the largest set of boxes that agree: every
    triplet of boxes defines a pair of planes, the pair with most boxes within ``tol`` wins (exhaustive,
    deterministic), and the planes are refitted on those boxes.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    trace : PrismTrace
        Trace model.
    x, y : numpy.ndarray
        Direct positions of catalogue sources (0-based pixels), for example all sources brighter than
        F146 = 20.5 within 750 px of the detector.
    regions : int, optional
        Number of boxes per side.
    min_sources : int, optional
        Fewest sources for a box to be used.
    min_significance : float, optional
        Smallest ridge significance for a box to be used.
    tol : tuple of float, optional
        Agreement tolerance across and along the dispersion (pixels).

    Returns
    -------
    dx_plane, dy_plane : numpy.ndarray
        Start planes (pixels, see :func:`plane`).
    boxes : numpy.ndarray
        One row per used box: mean x, mean y, dx, dy, ridge significance, number of sources, and 1 if the
        box agrees with the planes (0 otherwise).

    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, image.shape[1], regions + 1)
    rows = []
    for a in range(regions):
        for b in range(regions):
            sel = (x >= edges[a]) & (x < edges[a + 1]) & (y >= edges[b]) & (y < edges[b + 1])
            if sel.sum() < min_sources:
                continue
            rx, ry, z = trace_ridge(image, x[sel], y[sel])
            if z < min_significance:
                continue
            xm, ym = float(x[sel].mean()), float(y[sel].mean())
            mx, my = (float(np.asarray(v).ravel()[0]) for v in trace(xm, ym, jnp.asarray([1.2])))
            rows.append((xm, ym, xm + rx - mx, ym + ry + RIDGE_TO_1P2UM - my, z, int(sel.sum())))
    boxes = np.array(rows, dtype=float).reshape(-1, 6)
    if boxes.shape[0] < 3:
        raise ValueError(f"only {boxes.shape[0]} usable regions; cannot fit start planes")
    a = np.c_[np.ones(boxes.shape[0]), (boxes[:, 0] - 2043.5) / 2044.0, (boxes[:, 1] - 2043.5) / 2044.0]
    best_key, best_in = (-1, 0.0), np.zeros(boxes.shape[0], bool)
    for trio in combinations(range(boxes.shape[0]), 3):
        idx = list(trio)
        try:
            cx = np.linalg.solve(a[idx], boxes[idx, 2])
            cy = np.linalg.solve(a[idx], boxes[idx, 3])
        except np.linalg.LinAlgError:
            continue
        rx, ry = np.abs(boxes[:, 2] - a @ cx), np.abs(boxes[:, 3] - a @ cy)
        inl = (rx < tol[0]) & (ry < tol[1])
        key = (int(inl.sum()), -float(np.sum(rx[inl] / tol[0] + ry[inl] / tol[1])))
        if key > best_key:
            best_key, best_in = key, inl
    if best_in.sum() < 3:
        raise ValueError("start planes: fewer than 3 regions agree")
    dx_plane, *_ = np.linalg.lstsq(a[best_in], boxes[best_in, 2], rcond=None)
    dy_plane, *_ = np.linalg.lstsq(a[best_in], boxes[best_in, 3], rcond=None)
    return dx_plane, dy_plane, np.c_[boxes, best_in.astype(float)]


def edge_offsets(
    image: np.ndarray,
    trace: PrismTrace,
    x: np.ndarray,
    y: np.ndarray,
    lam_blue: float,
    lam_red: float,
    window: float = 40.0,
    subpixel: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed minus predicted rows of both sensitivity cut-offs along each trace.

    The difference of the two offsets measures the error of the model's trace length, i.e. of its
    dispersion scale, independently of any shift of the whole trace.

    Parameters
    ----------
    image : numpy.ndarray
        Background-subtracted image, NaN where masked.
    trace : PrismTrace
        Trace model (normally already registered).
    x, y : numpy.ndarray
        Direct positions (0-based pixels).
    lam_blue, lam_red : float
        Cut-off wavelengths (µm), from :func:`sensitivity_edges`.
    window : float, optional
        Search half-window around each predicted edge (pixels).
    subpixel : bool, optional
        Parabolic refinement of each edge (see :func:`edge_offset`).

    Returns
    -------
    blue, red : numpy.ndarray
        Offsets of the blue and red cut-offs (pixels; NaN where not measurable).
    length : numpy.ndarray
        Predicted distance between the two cut-offs (pixels).

    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    wl = np.linspace(0.7, 1.95, 300)
    blue, red, length = (np.full(x.size, np.nan) for _ in range(3))
    for i in range(x.size):
        xr, yr = (np.asarray(v) for v in trace(x[i], y[i], jnp.asarray(wl)))
        rows, prof = sample_along_trace(image, xr, yr)
        yb, yr_ = float(np.interp(lam_blue, wl, yr)), float(np.interp(lam_red, wl, yr))
        blue[i] = edge_offset(rows, prof, yb, kind="fall", window=window, subpixel=subpixel)
        red[i] = edge_offset(rows, prof, yr_, kind="rise", window=window, subpixel=subpixel)
        length[i] = yb - yr_
    return blue, red, length


def prepare_image(data: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, float]:
    """Sky-subtract a Level 2 slitless image and mask its unusable pixels.

    Only ``DO_NOT_USE`` and ``GW_AFFECTED_DATA`` pixels are masked. Other flags, in particular
    ``JUMP_DET``, mark valid ramp fits; ``JUMP_DET`` is set on most bright trace pixels, so masking
    every flagged pixel removes the core of the spectra.

    Parameters
    ----------
    data : numpy.ndarray
        Level 2 ``data`` array (DN/s for prism ``_cal`` files).
    dq : numpy.ndarray
        Level 2 ``dq`` bit mask.

    Returns
    -------
    image : numpy.ndarray
        ``data`` minus the sky, NaN where masked (float64).
    sky : float
        Median of the unflagged pixels (same units as ``data``).

    Examples
    --------
    >>> from roman_datamodels.dqflags import pixel
    >>> d = np.ones((4, 4)); q = np.zeros((4, 4), dtype=np.uint32)
    >>> q[0, 0] = pixel.DO_NOT_USE; q[1, 1] = pixel.JUMP_DET; d[1, 1] = 5.0
    >>> im, sky = prepare_image(d, q)
    >>> sky, bool(np.isnan(im[0, 0])), float(im[1, 1])
    (1.0, True, 4.0)

    """
    from roman_datamodels.dqflags import pixel

    image = np.asarray(data, dtype=float)
    dq = np.asarray(dq)
    bad = int(pixel.DO_NOT_USE | pixel.GW_AFFECTED_DATA)
    good = ((dq & bad) == 0) & np.isfinite(image)
    sky = float(np.median(image[(dq == 0) & np.isfinite(image)]))
    return np.where(good, image - sky, np.nan), sky


def project_catalogue(catalogue: pl.LazyFrame | pl.DataFrame, wcs, margin: float = 300.0) -> pl.DataFrame:
    """Project catalogue sources onto a detector with its Level 2 GWCS.

    Parameters
    ----------
    catalogue : polars.LazyFrame or polars.DataFrame
        Must have ``ra`` and ``dec`` columns (deg).
    wcs : gwcs.WCS
        ``meta.wcs`` of the exposure (forward: 0-based pixel to RA, Dec).
    margin : float, optional
        Keep sources up to this many pixels outside the 4088 × 4088 detector, whose spectra can
        still land on it.

    Returns
    -------
    polars.DataFrame
        Sources with added ``x``, ``y`` (0-based direct position, pixels).

    """
    edge = np.array([-margin, 2043.5, 4087.0 + margin])
    gx, gy = np.meshgrid(edge, edge)
    ra, dec = (np.asarray(v) for v in wcs(gx.ravel(), gy.ravel(), with_bounding_box=False))
    lazy = catalogue.lazy()
    cat = lazy.filter(
        pl.col("ra").is_between(float(ra.min()), float(ra.max()))
        & pl.col("dec").is_between(float(dec.min()), float(dec.max()))
    ).collect()
    x, y = wcs.invert(cat["ra"].to_numpy(), cat["dec"].to_numpy())
    lo, hi = -margin, 4087.0 + margin
    return cat.with_columns(x=pl.Series(np.asarray(x)), y=pl.Series(np.asarray(y))).filter(
        pl.col("x").is_between(lo, hi) & pl.col("y").is_between(lo, hi)
    )
