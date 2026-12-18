r"""Express an empirical prism trace correction in the ``roman_disperser`` optical-model format.

The ``roman_disperser`` optical model (``RomanOpticalModel``) places the trace of a source at
focal-plane position $(\xi, \eta)$ (FPA, degrees) in four steps:

1. reference point of the trace at $\lambda_\mathrm{ref}$ = 1.2 µm, in mm on the focal plane (MPA):
   $X = \sum_{ij} X_{ij}\,\xi^i \eta^j$ and $Y = \sum_{ij} Y_{ij}\,\xi^i \eta^j$
   (``xmap_ij_coeff``, ``ymap_ij_coeff``);
2. offset along the trace $\delta y(\lambda; \xi, \eta)$ (``ids_ijk_coeff``);
3. offset across the trace $\delta x(\delta y; \xi, \eta)$ (``crv_ijk_coeff``);
4. conversion of $(X + \delta x, Y + \delta y)$ to detector pixels with the plate scale $P$
   (100 px/mm) and the SCA centre, with $x$ flipped.

A wavelength-independent shift of the trace that depends linearly on the direct position, as
measured with :func:`roman_hack.prism.register_traces`, is therefore *exactly* a change of the
constant and linear terms of $X_{ij}$ and $Y_{ij}$; ``ids`` and ``crv`` are left untouched.

The SCA pixel to FPA mapping of ``roman_disperser`` is linear (no rotation, no distortion):

$$\xi = \frac{p}{3600}\left(P x_c + c_1 - x_s\right), \qquad
  \eta = \frac{p}{3600}\left(P y_c + y_s - c_2\right),$$

with $x_s, y_s$ 1-based SCA pixels, $c_1 = c_2 = 2044.5$ (``crpix``), $p = 0.11$ arcsec/px and
$(x_c, y_c)$ the SCA centre in mm. With $k = 3600/p$ px/deg and $H = 2044$ px, the plane variables
of :func:`roman_hack.prism.plane` are $\hat x = (P x_c - k\xi)/H$ and $\hat y = (k\eta - P y_c)/H$,
so a plane $a + b\hat x + c\hat y$ (pixels) is
$\alpha + \beta\xi + \gamma\eta$ with $\alpha = a + (b x_c - c y_c) P/H$, $\beta = -bk/H$,
$\gamma = ck/H$. The trace moves by $\Delta x_s = -P\,\Delta X$ and $\Delta y_s = P\,\Delta Y$.

**Scope.** The map polynomials are shared by all 18 detectors. A correction measured on one
detector and folded into $X_{ij}$, $Y_{ij}$ is exact on that detector and an unvalidated linear
extrapolation everywhere else. The correction file written here records that limit
(``valid_sca``).
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ARCSEC_PER_DEG = 3600.0


def _as_plane(c) -> tuple[float, float, float]:
    return (float(c[0]), float(c[1]), float(c[2]))


@dataclass(frozen=True)
class DetectorGeometry:
    """The ``detector_model`` constants needed to map SCA pixels to the focal plane.

    Parameters
    ----------
    crpix1, crpix2 : float
        Reference pixel (1-based) of every SCA.
    plate_scale : float
        Pixels per mm on the focal plane.
    pixel_scale : float
        Arcsec per pixel.
    naxis1 : int
        Detector width (pixels).
    xy_center : tuple of float
        Centre of the SCA on the focal plane (mm).

    """

    crpix1: float
    crpix2: float
    plate_scale: float
    pixel_scale: float
    naxis1: int
    xy_center: tuple[float, float]

    @classmethod
    def from_config(cls, config: dict, sca: int) -> DetectorGeometry:
        """Read the geometry of one SCA from a parsed optical-model YAML.

        Parameters
        ----------
        config : dict
            Parsed YAML (top-level key ``roman``).
        sca : int
            Detector number.

        Returns
        -------
        DetectorGeometry
            Geometry of that detector.

        """
        det = config["roman"]["detector_model"]
        xc, yc = det["xy_centers"][sca]
        return cls(
            float(det["crpix1"]),
            float(det["crpix2"]),
            float(det["plate_scale"]),
            float(det["pixel_scale"]),
            int(det["naxis1"]),
            (float(xc), float(yc)),
        )

    @property
    def px_per_deg(self) -> float:
        """$k = 3600/p$, detector pixels per degree on the focal plane."""
        return ARCSEC_PER_DEG / self.pixel_scale

    @property
    def half_size(self) -> float:
        """$H$, half the detector width (pixels)."""
        return self.naxis1 / 2.0


def plane_in_fpa(coeffs, geom: DetectorGeometry) -> np.ndarray:
    r"""Rewrite a pixel plane $a + b\hat x + c\hat y$ as $\alpha + \beta\xi + \gamma\eta$.

    Parameters
    ----------
    coeffs : sequence of 3 float
        $(a, b, c)$ in pixels, for $\hat x = (x - 2043.5)/2044$, $\hat y = (y - 2043.5)/2044$
        (0-based pixels; see :func:`roman_hack.prism.plane`).
    geom : DetectorGeometry
        Geometry of the detector the plane was measured on.

    Returns
    -------
    numpy.ndarray
        $(\alpha, \beta, \gamma)$ in pixels, pixels/deg, pixels/deg.

    Examples
    --------
    >>> g = DetectorGeometry(2044.5, 2044.5, 100.0, 0.11, 4088, (0.0, 0.0))
    >>> np.round(plane_in_fpa((1.0, 0.0, 0.0), g), 6).tolist()
    [1.0, -0.0, 0.0]

    """
    a, b, c = (float(v) for v in coeffs)
    p, h, k = geom.plate_scale, geom.half_size, geom.px_per_deg
    xc, yc = geom.xy_center
    return np.array([a + (b * xc - c * yc) * p / h, -b * k / h, c * k / h])


def map_deltas(dx_plane, dy_plane, geom: DetectorGeometry, shape=(6, 6)) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the changes of ``xmap_ij_coeff`` and ``ymap_ij_coeff`` that shift traces by given planes.

    Parameters
    ----------
    dx_plane, dy_plane : sequence of 3 float
        Cross- and along-dispersion shifts as pixel planes (see :func:`roman_hack.prism.plane`).
    geom : DetectorGeometry
        Geometry of the detector the planes were measured on.
    shape : tuple of int, optional
        Shape of the coefficient matrices (``dimen_map``).

    Returns
    -------
    dX, dY : numpy.ndarray
        Arrays to add to $X_{ij}$ and $Y_{ij}$ (mm, mm/deg); only the $[0,0]$, $[1,0]$ and $[0,1]$
        entries are non-zero. Index $[i, j]$ multiplies $\xi^i \eta^j$.

    Examples
    --------
    A constant 100 px shift along the dispersion is 1 mm in $Y_{00}$:

    >>> g = DetectorGeometry(2044.5, 2044.5, 100.0, 0.11, 4088, (-22.14, 12.15))
    >>> dX, dY = map_deltas((0, 0, 0), (100, 0, 0), g)
    >>> float(dY[0, 0]), float(abs(dX).max())
    (1.0, 0.0)

    """
    fx = plane_in_fpa(dx_plane, geom)
    fy = plane_in_fpa(dy_plane, geom)
    dX = np.zeros(shape)
    dY = np.zeros(shape)
    # detector x is flipped with respect to the focal-plane X; y is not
    dX[0, 0], dX[1, 0], dX[0, 1] = -fx / geom.plate_scale
    dY[0, 0], dY[1, 0], dY[0, 1] = fy / geom.plate_scale
    return dX, dY


def load_config(path: Path | str) -> dict:
    """Parse an optical-model YAML the way ``RomanOpticalModel`` does.

    Parameters
    ----------
    path : pathlib.Path or str
        YAML file.

    Returns
    -------
    dict
        Parsed configuration.

    """
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)  # noqa: S506 (same loader as roman_disperser)


def apply_map_deltas(config: dict, dX: np.ndarray, dY: np.ndarray, order: str = "1") -> dict:
    """Return a copy of an optical-model configuration with changed trace maps.

    Parameters
    ----------
    config : dict
        Parsed optical-model YAML.
    dX, dY : numpy.ndarray
        Changes of ``xmap_ij_coeff`` and ``ymap_ij_coeff`` (from :func:`map_deltas`).
    order : str, optional
        Spectral order to change.

    Returns
    -------
    dict
        New configuration; the input is not modified.

    """
    new = copy.deepcopy(config)
    o = new["roman"]["optical_model"]["orders"][order]
    for key, delta in (("xmap_ij_coeff", dX), ("ymap_ij_coeff", dY)):
        o[key] = (np.asarray(o[key], dtype=float) + delta).tolist()
    return new


@dataclass(frozen=True)
class TraceCorrection:
    """An empirical trace-position correction for one detector of a ``roman_disperser`` model.

    Parameters
    ----------
    base_model : str
        File name of the optical model the correction applies to.
    base_sha256 : str
        SHA-256 of that file.
    sca : int
        Detector the correction was measured on (the only one where it is validated).
    order : str
        Spectral order.
    dx_plane, dy_plane : tuple of float
        Pixel planes (0-based pixels, see :func:`roman_hack.prism.plane`).
    dX, dY : numpy.ndarray
        Equivalent changes of ``xmap_ij_coeff`` and ``ymap_ij_coeff``.
    provenance : dict
        Free-form description of the data and the measurement.

    """

    base_model: str
    base_sha256: str
    sca: int
    order: str
    dx_plane: tuple[float, float, float]
    dy_plane: tuple[float, float, float]
    dX: np.ndarray
    dY: np.ndarray
    provenance: dict

    @classmethod
    def from_planes(
        cls, base_yaml: Path | str, sca: int, dx_plane, dy_plane, provenance: dict, order: str = "1"
    ) -> TraceCorrection:
        """Build the correction from measured pixel planes.

        Parameters
        ----------
        base_yaml : pathlib.Path or str
            Optical model the planes were measured against.
        sca : int
            Detector number.
        dx_plane, dy_plane : sequence of 3 float
            Measured pixel planes.
        provenance : dict
            Description of the data and method (stored with the correction).
        order : str, optional
            Spectral order.

        Returns
        -------
        TraceCorrection
            The correction.

        """
        base_yaml = Path(base_yaml)
        config = load_config(base_yaml)
        shape = tuple(int(v) for v in config["roman"]["optical_model"]["dimen_map"].values())
        geom = DetectorGeometry.from_config(config, sca)
        dX, dY = map_deltas(dx_plane, dy_plane, geom, shape=shape)
        return cls(
            base_yaml.name,
            hashlib.sha256(base_yaml.read_bytes()).hexdigest(),
            sca,
            order,
            _as_plane(dx_plane),
            _as_plane(dy_plane),
            dX,
            dY,
            provenance,
        )

    def to_dict(self) -> dict:
        """Plain-data form, as written by :meth:`write`.

        Returns
        -------
        dict
            YAML-serialisable record.

        """

        def nonzero(m):
            return {f"{i},{j}": float(m[i, j]) for i, j in zip(*np.nonzero(m), strict=True)}

        return {
            "roman_disperser_trace_correction": {
                "base_model": self.base_model,
                "base_sha256": self.base_sha256,
                "order": self.order,
                "valid_sca": [self.sca],
                "pixel_planes": {
                    "convention": "delta = a + b*xhat + c*yhat; xhat = (x - 2043.5)/2044, "
                    "yhat = (y - 2043.5)/2044, x, y = 0-based direct (undispersed) SCA position; "
                    "delta added to the 0-based trace position",
                    "dx_pix": list(self.dx_plane),
                    "dy_pix": list(self.dy_plane),
                },
                "map_coefficient_deltas": {
                    "convention": "add to optical_model.orders[order].xmap_ij_coeff / ymap_ij_coeff; "
                    "key 'i,j' multiplies xfpa**i * yfpa**j (deg); values in mm, mm/deg",
                    "xmap_ij_coeff": nonzero(self.dX),
                    "ymap_ij_coeff": nonzero(self.dY),
                },
                "provenance": self.provenance,
            }
        }

    def write(self, path: Path | str) -> Path:
        """Write the correction record as YAML.

        Parameters
        ----------
        path : pathlib.Path or str
            Output file.

        Returns
        -------
        pathlib.Path
            The written file.

        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, width=110))
        return path

    @classmethod
    def read(cls, path: Path | str) -> TraceCorrection:
        """Read a correction record written by :meth:`write`.

        Parameters
        ----------
        path : pathlib.Path or str
            Correction file.

        Returns
        -------
        TraceCorrection
            The correction.

        """
        rec = yaml.safe_load(Path(path).read_text())["roman_disperser_trace_correction"]
        deltas = rec["map_coefficient_deltas"]
        mats = []
        for key in ("xmap_ij_coeff", "ymap_ij_coeff"):
            m = np.zeros((6, 6))
            for ij, v in deltas[key].items():
                i, j = (int(t) for t in ij.split(","))
                m[i, j] = v
            mats.append(m)
        return cls(
            rec["base_model"],
            rec["base_sha256"],
            int(rec["valid_sca"][0]),
            str(rec["order"]),
            _as_plane(rec["pixel_planes"]["dx_pix"]),
            _as_plane(rec["pixel_planes"]["dy_pix"]),
            mats[0],
            mats[1],
            rec["provenance"],
        )

    def apply(self, base_yaml: Path | str) -> dict:
        """Corrected optical-model configuration.

        Parameters
        ----------
        base_yaml : pathlib.Path or str
            The base optical model; its SHA-256 must match ``base_sha256``.

        Returns
        -------
        dict
            Corrected configuration, with ``meta`` updated (file name, description, history).

        """
        base_yaml = Path(base_yaml)
        if hashlib.sha256(base_yaml.read_bytes()).hexdigest() != self.base_sha256:
            raise ValueError(f"{base_yaml.name} is not the model this correction was measured on")
        config = apply_map_deltas(load_config(base_yaml), self.dX, self.dY, self.order)
        meta = config["roman"]["meta"]
        meta["filename"] = corrected_name(self.base_model, self.sca)
        meta["description"] = (
            f"{meta.get('description', '')} + empirical trace-position correction for SCA {self.sca} "
            "(xmap/ymap constant and linear terms only); NOT validated on other SCAs"
        ).strip()
        history = meta.get("history") or ""
        meta["history"] = (
            f"{history} Derived from {self.base_model} (sha256 {self.base_sha256[:12]}): "
            f"dx plane {[round(v, 3) for v in self.dx_plane]} px, "
            f"dy plane {[round(v, 3) for v in self.dy_plane]} px, "
            f"measured on {self.provenance.get('exposure', '?')}."
        ).strip()
        return config

    def write_model(self, base_yaml: Path | str, path: Path | str) -> Path:
        """Write the corrected optical model, loadable with ``RomanOpticalModel``.

        Parameters
        ----------
        base_yaml : pathlib.Path or str
            The base optical model.
        path : pathlib.Path or str
            Output YAML file.

        Returns
        -------
        pathlib.Path
            The written file.

        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(self.apply(base_yaml), sort_keys=False, default_flow_style=None, width=200)
        path.write_text(text)
        return path


def corrected_name(base_model: str, sca: int) -> str:
    """File name of a corrected model.

    Parameters
    ----------
    base_model : str
        Base file name.
    sca : int
        Detector number.

    Returns
    -------
    str
        e.g. ``Roman_prism_OpticalModel_v0.8_sca01corr.yaml``.

    Examples
    --------
    >>> corrected_name("Roman_prism_OpticalModel_v0.8.yaml", 1)
    'Roman_prism_OpticalModel_v0.8_sca01corr.yaml'

    """
    stem = base_model.removesuffix(".yaml")
    return f"{stem}_sca{sca:02d}corr.yaml"


def pixel_to_fpa(x, y, geom: DetectorGeometry) -> tuple[np.ndarray, np.ndarray]:
    r"""Map 0-based SCA pixels to focal-plane angles the way ``roman_disperser`` does.

    $\xi = (P x_c + c_1 - x_s)/k$ and $\eta = (P y_c + y_s - c_2)/k$, with $x_s = x + 1$,
    $y_s = y + 1$ (1-based) and $k = 3600/p$ pixels per degree.

    Parameters
    ----------
    x, y : array_like
        Direct (undispersed) positions, 0-based detector pixels.
    geom : DetectorGeometry
        Geometry of the detector.

    Returns
    -------
    xi, eta : numpy.ndarray
        Focal-plane coordinates (degrees).

    Examples
    --------
    The reference pixel of a detector centred on the focal-plane origin maps to (0, 0):

    >>> g = DetectorGeometry(2044.5, 2044.5, 100.0, 0.11, 4088, (0.0, 0.0))
    >>> [float(v) for v in pixel_to_fpa(2043.5, 2043.5, g)]
    [0.0, 0.0]

    """
    xs = np.asarray(x, dtype=float) + 1.0
    ys = np.asarray(y, dtype=float) + 1.0
    xc, yc = geom.xy_center
    p, k = geom.plate_scale, geom.px_per_deg
    return (p * xc + geom.crpix1 - xs) / k, (p * yc + ys - geom.crpix2) / k


def _poly_terms(order: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]


def fit_focal_plane(
    xi: np.ndarray,
    eta: np.ndarray,
    shift_pix: np.ndarray,
    sign: float,
    plate_scale: float,
    order: int = 2,
    shape: tuple[int, int] = (6, 6),
    clip: float = 3.0,
    iterations: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    r"""Fit a focal-plane polynomial change of a trace map to per-star pixel shifts.

    Fits $s = \sigma P \sum_{i+j \le n} \Delta_{ij}\,\xi^i\eta^j$ with iterative sigma clipping, where $s$ are
    the measured shifts in detector pixels, $P$ the plate scale (px/mm) and $\sigma = -1$ for the
    cross-dispersion ($x$) shift (detector $x$ is flipped against the map $X$) or $+1$ along the
    dispersion ($y$). $\Delta_{ij}$ (mm per deg$^{i+j}$) is added to ``xmap_ij_coeff`` or
    ``ymap_ij_coeff``.

    Parameters
    ----------
    xi, eta : numpy.ndarray
        Focal-plane positions of the stars (degrees), from :func:`pixel_to_fpa`.
    shift_pix : numpy.ndarray
        Measured shifts (pixels); NaN values are ignored.
    sign : float
        $-1$ for $x$ shifts (``xmap``), $+1$ for $y$ shifts (``ymap``).
    plate_scale : float
        $P$, pixels per mm.
    order : int, optional
        Total polynomial order $n$; must fit in ``shape``.
    shape : tuple of int, optional
        Shape of the map coefficient matrices.
    clip : float, optional
        Rejection threshold in units of the robust scatter (1.4826 × MAD).
    iterations : int, optional
        Number of fit-and-clip passes.

    Returns
    -------
    delta : numpy.ndarray
        Coefficient changes, shape ``shape``; ``delta[i, j]`` multiplies $\xi^i\eta^j$.
    residual : numpy.ndarray
        Measured minus fitted shift for every star (pixels).
    scatter : float
        Robust scatter of the kept residuals (pixels).
    keep : numpy.ndarray
        Stars kept in the final fit.

    Examples
    --------
    A constant 10 px shift along the dispersion is 0.1 mm in ``ymap[0, 0]``:

    >>> rng = np.random.default_rng(0)
    >>> xi, eta = rng.uniform(-0.3, 0.3, (2, 50))
    >>> d, r, s, k = fit_focal_plane(xi, eta, np.full(50, 10.0), +1, 100.0, order=1)
    >>> round(float(d[0, 0]), 6), round(float(abs(d[1:, :]).max()), 6)
    (0.1, 0.0)

    """
    terms = _poly_terms(order)
    if max(max(t) for t in terms) >= min(shape):
        raise ValueError(f"order {order} does not fit in coefficient matrices of shape {shape}")
    xi, eta, s = (np.asarray(v, dtype=float) for v in (xi, eta, shift_pix))
    design = np.stack([sign * plate_scale * xi**i * eta**j for i, j in terms], axis=1)
    keep = np.isfinite(s)
    coeffs = np.zeros(len(terms))
    scatter = float("nan")
    for _ in range(iterations):
        coeffs, *_ = np.linalg.lstsq(design[keep], s[keep], rcond=None)
        res = s - design @ coeffs
        scatter = float(1.4826 * np.median(np.abs(res[keep])))
        if not scatter > 0:
            break  # exact fit (noise-free input): nothing to clip, and a zero threshold would drop every star
        new_keep = np.isfinite(s) & (np.abs(res) <= clip * scatter)
        if new_keep.sum() < len(terms):
            break  # clipping would leave too few stars to determine the terms
        keep = new_keep
    delta = np.zeros(shape)
    for (i, j), c in zip(terms, coeffs, strict=True):
        delta[i, j] = c
    return delta, s - design @ coeffs, scatter, keep


def _nonzero(m: np.ndarray) -> dict[str, float]:
    return {f"{i},{j}": float(m[i, j]) for i, j in zip(*np.nonzero(m), strict=True)}


def _from_nonzero(d: dict, shape: tuple[int, int] = (6, 6)) -> np.ndarray:
    m = np.zeros(shape)
    for ij, v in d.items():
        i, j = (int(t) for t in ij.split(","))
        m[i, j] = v
    return m


@dataclass(frozen=True)
class FocalPlaneCorrection:
    """An empirical trace-position correction for several detectors, as one change of the shared maps.

    Parameters
    ----------
    base_model : str
        File name of the optical model the correction applies to.
    base_sha256 : str
        SHA-256 of that file.
    order : str
        Spectral order.
    valid_sca : tuple of int
        Detectors with measured stars (the correction is validated there only).
    poly_order : int
        Total order of the fitted focal-plane polynomial.
    dX, dY : numpy.ndarray
        Changes of ``xmap_ij_coeff`` and ``ymap_ij_coeff`` (mm, mm/deg, ...).
    per_sca : dict
        Per-detector diagnostics (number of stars, residual median and scatter, per-detector planes).
    provenance : dict
        Free-form description of the data and the measurement.

    """

    base_model: str
    base_sha256: str
    order: str
    valid_sca: tuple[int, ...]
    poly_order: int
    dX: np.ndarray
    dY: np.ndarray
    per_sca: dict
    provenance: dict

    def to_dict(self) -> dict:
        """Plain-data form, as written by :meth:`write`.

        Returns
        -------
        dict
            YAML-serialisable record.

        """
        return {
            "roman_disperser_trace_correction": {
                "base_model": self.base_model,
                "base_sha256": self.base_sha256,
                "order": self.order,
                "valid_sca": list(self.valid_sca),
                "map_coefficient_deltas": {
                    "convention": "add to optical_model.orders[order].xmap_ij_coeff / ymap_ij_coeff; "
                    "key 'i,j' multiplies xfpa**i * yfpa**j (deg); values in mm per deg**(i+j)",
                    "poly_order": self.poly_order,
                    "xmap_ij_coeff": _nonzero(self.dX),
                    "ymap_ij_coeff": _nonzero(self.dY),
                },
                "per_sca": self.per_sca,
                "provenance": self.provenance,
            }
        }

    def write(self, path: Path | str) -> Path:
        """Write the correction record as YAML.

        Parameters
        ----------
        path : pathlib.Path or str
            Output file.

        Returns
        -------
        pathlib.Path
            The written file.

        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, width=110))
        return path

    @classmethod
    def read(cls, path: Path | str) -> FocalPlaneCorrection:
        """Read a record written by :meth:`write`.

        Parameters
        ----------
        path : pathlib.Path or str
            Correction file.

        Returns
        -------
        FocalPlaneCorrection
            The correction.

        """
        rec = yaml.safe_load(Path(path).read_text())["roman_disperser_trace_correction"]
        deltas = rec["map_coefficient_deltas"]
        return cls(
            rec["base_model"],
            rec["base_sha256"],
            str(rec["order"]),
            tuple(int(s) for s in rec["valid_sca"]),
            int(deltas["poly_order"]),
            _from_nonzero(deltas["xmap_ij_coeff"]),
            _from_nonzero(deltas["ymap_ij_coeff"]),
            rec["per_sca"],
            rec["provenance"],
        )

    def apply(self, base_yaml: Path | str, filename: str) -> dict:
        """Corrected optical-model configuration.

        Parameters
        ----------
        base_yaml : pathlib.Path or str
            The base optical model; its SHA-256 must match ``base_sha256``.
        filename : str
            File name recorded in the corrected model's ``meta``.

        Returns
        -------
        dict
            Corrected configuration, with ``meta`` updated (file name, description, history).

        """
        base_yaml = Path(base_yaml)
        if hashlib.sha256(base_yaml.read_bytes()).hexdigest() != self.base_sha256:
            raise ValueError(f"{base_yaml.name} is not the model this correction was measured on")
        config = apply_map_deltas(load_config(base_yaml), self.dX, self.dY, self.order)
        meta = config["roman"]["meta"]
        meta["filename"] = filename
        scas = ", ".join(str(s) for s in self.valid_sca)
        meta["description"] = (
            f"{meta.get('description', '')} + empirical trace-position correction "
            f"(xmap/ymap, focal-plane polynomial of order {self.poly_order}) validated on SCAs {scas}"
        ).strip()
        history = meta.get("history") or ""
        meta["history"] = (
            f"{history} Derived from {self.base_model} (sha256 {self.base_sha256[:12]}) with stars measured "
            f"on {self.provenance.get('exposure', '?')}."
        ).strip()
        return config

    def write_model(self, base_yaml: Path | str, path: Path | str) -> Path:
        """Write the corrected optical model, loadable with ``RomanOpticalModel``.

        Parameters
        ----------
        base_yaml : pathlib.Path or str
            The base optical model.
        path : pathlib.Path or str
            Output YAML file.

        Returns
        -------
        pathlib.Path
            The written file.

        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config = self.apply(base_yaml, path.name)
        path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=200))
        return path
