r"""Synthetic photometry: bandpasses, spectral templates and AB magnitudes.

All reference inputs (Roman effective areas, VISTA filter curves, Pickles stellar spectra, eazy galaxy
templates) are listed with their source URL and SHA-256 in ``refdata.tsv`` next to this module and are
cached under ``data/``; :func:`fetch` downloads a missing file and checks it.

Magnitudes are photon-counting AB magnitudes:

$$m = -2.5\log_{10}\frac{\int f_\nu\,T(\lambda)\,d\lambda/\lambda}
{\int f_{\nu,0}\,T(\lambda)\,d\lambda/\lambda},\qquad f_{\nu,0} = 3631\ \mathrm{Jy},$$

with $T$ the photon response (effective area or transmission; its normalisation cancels). Colours only
need relative spectra, so template fluxes are in arbitrary units.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from roman_hack.paths import DATA_ROOT

MANIFEST = Path(__file__).with_name("refdata.tsv")
C_UM_S = 2.99792458e14
"""Speed of light in µm/s."""


@cache
def _manifest() -> dict[str, tuple[str, str]]:
    rows = {}
    for line in MANIFEST.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rel, sha, url = line.split("\t")
        rows[rel] = (sha, url)
    return rows


def fetch(relpath: str, data_root: Path | str = DATA_ROOT) -> Path:
    """Return the local path of a reference file, downloading and checking it if needed.

    Parameters
    ----------
    relpath : str
        Path under ``data/`` as listed in ``refdata.tsv``.
    data_root : pathlib.Path or str, optional
        Data cache root.

    Returns
    -------
    pathlib.Path
        Local file with the listed SHA-256.

    Raises
    ------
    KeyError
        If the file is not in the manifest.
    OSError
        If the downloaded file does not match its checksum.

    """
    sha, url = _manifest()[relpath]
    path = Path(data_root) / relpath
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)  # noqa: S310 (listed URLs only)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise OSError(f"{relpath}: checksum mismatch after download from {url}")
    return path


def _listed(prefix: str) -> list[str]:
    return sorted(k for k in _manifest() if k.startswith(prefix))


@dataclass(frozen=True)
class Bandpass:
    """A photon-response curve.

    Parameters
    ----------
    name : str
        Label, e.g. ``"F158"`` or ``"VISTA H"``.
    wave : numpy.ndarray
        Wavelength in µm, increasing.
    response : numpy.ndarray
        Photon response (any normalisation).

    """

    name: str
    wave: np.ndarray
    response: np.ndarray

    def normalised(self) -> np.ndarray:
        """Response divided by its maximum."""
        return self.response / self.response.max()

    @property
    def pivot(self) -> float:
        r"""Pivot wavelength $\sqrt{\int T\lambda\,d\lambda / \int T\,d\lambda/\lambda}$ (µm)."""
        t, w = self.response, self.wave
        return float(np.sqrt(np.trapezoid(t * w, w) / np.trapezoid(t / w, w)))


def _trimmed(name: str, wave: np.ndarray, response: np.ndarray) -> Bandpass:
    """Keep the non-zero part of a response curve plus one zero sample on each side."""
    nz = np.flatnonzero(response > 0)
    lo, hi = max(nz[0] - 1, 0), min(nz[-1] + 2, wave.size)
    return Bandpass(name, wave[lo:hi], response[lo:hi])


def _read_effarea(path: Path) -> dict[str, np.ndarray]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    names = [n.strip() for n in lines[0].split(",")]
    values = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    return {n: values[:, i] for i, n in enumerate(names)}


def roman_bandpass(band: str, sca: int | None = None) -> Bandpass:
    """Roman WFI effective area (v8, 2024-03-01) of one filter.

    Parameters
    ----------
    band : str
        Filter name, e.g. ``"F158"``.
    sca : int, optional
        Detector 1 to 18; default the mean over the 18 detectors (as in a co-add).

    Returns
    -------
    Bandpass
        Effective area in m² as the response.

    Examples
    --------
    >>> bp = roman_bandpass("F158")  # doctest: +SKIP
    >>> round(bp.pivot, 3)  # doctest: +SKIP
    1.577

    """
    files = _listed("filters/roman_effarea_v8/")
    if sca is not None:
        files = [f for f in files if f"_SCA{sca:02d}_" in f]
    # the files' ECSV YAML header is malformed; the body is a plain CSV table with a header row
    tables = [_read_effarea(fetch(f)) for f in files]
    wave = tables[0]["Wave"]
    area = np.mean([t[band] for t in tables], axis=0)
    return _trimmed(band, wave, area)


def vista_bandpass(band: str) -> Bandpass:
    """VISTA/VIRCAM filter transmission from the SVO filter profile service.

    Parameters
    ----------
    band : {"Y", "J", "H", "Ks"}
        Filter name.

    Returns
    -------
    Bandpass
        Transmission as the response.

    """
    data = np.loadtxt(fetch(f"filters/vista/Paranal_VISTA.{band}.dat"))
    return _trimmed(f"VISTA {band}", data[:, 0] / 1e4, data[:, 1])


def ab_mag(wave: np.ndarray, flux: np.ndarray, bandpass: Bandpass, per: str = "lambda") -> float:
    r"""Photon-counting AB magnitude of a spectrum in a bandpass (up to a constant for relative fluxes).

    Parameters
    ----------
    wave : numpy.ndarray
        Wavelength in µm, increasing.
    flux : numpy.ndarray
        $f_\lambda$ (``per="lambda"``) or $f_\nu$ (``per="nu"``), arbitrary units.
    bandpass : Bandpass
        Response curve; must lie within ``wave``.
    per : {"lambda", "nu"}, optional
        Flux density convention of ``flux``.

    Returns
    -------
    float
        $-2.5\log_{10}$ of the band-averaged $f_\nu$ relative to a flat $f_\nu = 1$ spectrum.
        Colours between bands are AB colours.

    Examples
    --------
    A flat $f_\nu$ spectrum has zero colour in any pair of bands:

    >>> w = np.linspace(0.5, 3.0, 2501)
    >>> bp1 = Bandpass("a", np.linspace(1.0, 1.2, 50), np.ones(50))
    >>> bp2 = Bandpass("b", np.linspace(2.0, 2.4, 50), np.ones(50))
    >>> round(ab_mag(w, np.ones_like(w), bp1, per="nu") - ab_mag(w, np.ones_like(w), bp2, per="nu"), 6)
    0.0

    """
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    fnu = flux * wave**2 / C_UM_S if per == "lambda" else flux
    t = bandpass.response
    w = bandpass.wave
    if w[0] < wave[0] or w[-1] > wave[-1]:
        raise ValueError(f"{bandpass.name} extends beyond the spectrum ({wave[0]:.3f}-{wave[-1]:.3f} µm)")
    f = np.interp(w, wave, fnu)
    return float(-2.5 * np.log10(np.trapezoid(f * t / w, w) / np.trapezoid(t / w, w)))


C_ANGSTROM_S = 2.99792458e18
"""Speed of light in Å s⁻¹."""


def ab_mag_flam(wave: np.ndarray, flam: np.ndarray, bandpass: Bandpass) -> float:
    r"""Absolute photon-counting AB magnitude of a spectrum given in $f_\lambda$ (erg s⁻¹ cm⁻² Å⁻¹).

    $$m_\mathrm{AB} = -2.5\log_{10}\langle f_\nu \rangle - 48.60, \qquad
    \langle f_\nu \rangle = \frac{\int f_\nu T\,\mathrm{d}\lambda/\lambda}{\int T\,\mathrm{d}\lambda/\lambda},
    \qquad f_\nu = f_\lambda \lambda^2 / c.$$

    Parameters
    ----------
    wave : numpy.ndarray
        Wavelength in µm, increasing.
    flam : numpy.ndarray
        $f_\lambda$ in erg s⁻¹ cm⁻² Å⁻¹.
    bandpass : Bandpass
        Response curve; must lie within ``wave``.

    Returns
    -------
    float
        AB magnitude.

    Examples
    --------
    >>> import numpy as np
    >>> w = np.linspace(0.3, 3.0, 3000)
    >>> flat = 3631e-23 * C_ANGSTROM_S / (w * 1e4) ** 2  # f_nu = 3631 Jy everywhere
    >>> bp = Bandpass("box", np.array([1.0, 1.01, 1.4, 1.41]), np.array([0.0, 1.0, 1.0, 0.0]))
    >>> abs(ab_mag_flam(w, flat, bp)) < 1e-3  # 48.60 is the rounded zero point of 3631 Jy
    True

    """
    wave = np.asarray(wave, dtype=float)
    if bandpass.wave.min() < wave.min() or bandpass.wave.max() > wave.max():
        raise ValueError(f"bandpass {bandpass.name} extends beyond the spectrum")
    fnu = np.asarray(flam, dtype=float) * (wave * 1e4) ** 2 / C_ANGSTROM_S
    f = np.interp(bandpass.wave, wave, fnu)
    weight = bandpass.response / bandpass.wave
    mean_fnu = np.trapezoid(f * weight, bandpass.wave) / np.trapezoid(weight, bandpass.wave)
    return float(-2.5 * np.log10(mean_fnu) - 48.60)


def rebin_to_pixels(template: Template, wavelength: np.ndarray, psf_sigma: float = 1.0) -> np.ndarray:
    r"""Average a template over the wavelength range of each detector pixel, then blur by the PSF.

    Parameters
    ----------
    template : Template
        Spectrum to rebin ($f_\lambda$).
    wavelength : numpy.ndarray
        Central wavelength of each pixel along the dispersion (µm), increasing and evenly indexed (one entry
        per pixel row); pixel edges are the midpoints.
    psf_sigma : float, optional
        Gaussian σ of the line-spread function, in pixels.

    Returns
    -------
    numpy.ndarray
        Mean $f_\lambda$ of the template in each pixel, in the template's units.

    Examples
    --------
    >>> import numpy as np
    >>> t = Template("flat", np.linspace(0.5, 2.0, 100), np.ones(100))
    >>> np.allclose(rebin_to_pixels(t, np.linspace(0.8, 1.7, 50)), 1.0)
    True

    """
    from scipy.ndimage import gaussian_filter1d

    lam = np.asarray(wavelength, dtype=float)
    edges = np.r_[1.5 * lam[0] - 0.5 * lam[1], 0.5 * (lam[1:] + lam[:-1]), 1.5 * lam[-1] - 0.5 * lam[-2]]
    cum = np.r_[0.0, np.cumsum(0.5 * (template.flam[1:] + template.flam[:-1]) * np.diff(template.wave))]
    mean = np.diff(np.interp(edges, template.wave, cum)) / np.diff(edges)
    return gaussian_filter1d(mean, psf_sigma, mode="nearest") if psf_sigma > 0 else mean


@dataclass(frozen=True)
class Template:
    r"""A rest-frame spectral template.

    Parameters
    ----------
    name : str
        Label (spectral type or template file).
    wave : numpy.ndarray
        Wavelength in µm.
    flam : numpy.ndarray
        $f_\lambda$, arbitrary units.
    params : dict, optional
        Physical parameters when known (``teff`` K, ``logg`` dex cgs, ``mh`` dex), or ``sptype``.

    """

    name: str
    wave: np.ndarray
    flam: np.ndarray
    params: dict = field(default_factory=dict, compare=False)

    def redshifted(self, z: float) -> Template:
        r"""Observed-frame template at redshift ``z`` (no IGM absorption; irrelevant in the near-IR).

        Parameters
        ----------
        z : float
            Redshift.

        Returns
        -------
        Template
            Wavelengths times $1+z$, $f_\lambda$ divided by $1+z$.

        """
        return Template(f"{self.name} z={z:g}", self.wave * (1 + z), self.flam / (1 + z))


def pickles_library() -> list[Template]:
    """Pickles (1998) stellar library, 0.115 to 2.5 µm, 131 spectral types.

    Returns
    -------
    list of Template
        One template per star, named by spectral type.

    """
    from astropy.io import fits

    files = [f for f in _listed("templates/pickles_uk/") if f.endswith(".fits") and "uk_" in Path(f).name]
    index = {}
    if "templates/pickles_uk/pickles_uk.fits" in _manifest():
        idx = fits.getdata(fetch("templates/pickles_uk/pickles_uk.fits"), 1)
        index = {str(r["FILENAME"]).strip(): str(r["SPTYPE"]).strip() for r in idx}
    out = []
    for f in files:
        stem = Path(f).stem
        if stem == "pickles_uk":
            continue
        d = fits.getdata(fetch(f), 1)
        out.append(
            Template(
                index.get(stem, stem), np.asarray(d["WAVELENGTH"], float) / 1e4, np.asarray(d["FLUX"], float)
            )
        )
    order = np.argsort([int(Path(t).stem.split("_")[-1]) for t in files if Path(t).stem != "pickles_uk"])
    return [out[i] for i in order]


def irtf_library(classes: tuple[str, ...] = ("III", "IV", "V"), max_ebv: float = 0.05) -> list[Template]:
    """IRTF Spectral Library (Rayner, Cushing & Vacca 2009): F, G, K, M stars, 0.8 to 2.5 µm.

    The SpeX spectra (R ≈ 2000, flux-scaled to 2MASS) are not dereddened: the colour excess E(B-V) in the
    file headers is not reliable for nearby stars (0.12 for the G8 V star HD 75732 at 12 pc, 0.11 for
    Arcturus), so stars with a header E(B-V) above ``max_ebv`` are left out instead. Only the 0.8-2.5 µm
    files are used (not the ``_ext`` versions extended with models). Pixels without data (strong telluric
    bands) are interpolated over.

    Parameters
    ----------
    classes : tuple of str, optional
        Luminosity classes to keep, matched against the class part of the header ``SPTYPE`` (``"V"`` keeps
        ``"V"`` and ``"IV-V"``; supergiants are left out by default).
    max_ebv : float, optional
        Largest header E(B-V) kept (mag). Stars without a header value are kept (9 files).

    Returns
    -------
    list of Template
        One template per star, named ``<SPTYPE> <star>``, with ``params={"sptype": ...}``.

    """
    import io
    import re
    import tarfile

    from astropy.io import fits

    out = []
    for f in _listed("templates/irtf/"):
        with tarfile.open(fetch(f)) as tf:
            for m in sorted(tf.getmembers(), key=lambda m: m.name):
                if not m.name.endswith(".fits") or m.name.endswith("_ext.fits"):
                    continue
                handle = tf.extractfile(m)
                if handle is None:
                    continue
                with fits.open(io.BytesIO(handle.read())) as h:
                    head, data = h[0].header, np.asarray(h[0].data, dtype=float)
                sptype = str(head.get("SPTYPE", "")).strip()
                lum = re.sub(r"^[A-Z][0-9.]*\s*", "", sptype).split()[0] if sptype else ""
                if not any(c in re.split(r"[-/]", lum) for c in classes):
                    continue
                wave, flam = data[0], data[1]
                good = np.isfinite(wave) & np.isfinite(flam) & (flam > 0)
                wave, flam = wave[good], flam[good]
                order = np.argsort(wave)
                wave, flam = wave[order], flam[order]
                ebv = float(head.get("E(B-V)", 0.0) or 0.0)
                if np.isfinite(ebv) and ebv > max_ebv:
                    continue
                name = f"{sptype} {Path(m.name).stem.split('_', 1)[-1]}"
                out.append(Template(name, wave, flam, {"sptype": sptype, "ebv": ebv}))
    return out


def phoenix_grid(
    teff: tuple[int, ...] | None = None,
    logg: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5),
    metallicity: tuple[str, ...] = ("m00", "m05", "m10", "m15", "m20"),
    wave_range: tuple[float, float] = (0.6, 2.0),
) -> list[Template]:
    """BT-Settl model spectra (Allard et al.) from the STScI synphot ``grid/phoenix`` files.

    Parameters
    ----------
    teff : tuple of int, optional
        Effective temperatures (K); default: every file listed in ``refdata.tsv``.
    logg : tuple of float, optional
        Surface gravities (dex, cgs); models absent from a file (all-zero column) are skipped.
    metallicity : tuple of str, optional
        File metallicity codes: ``m00`` = 0.0, ``m05`` = -0.5, ..., ``p03`` = +0.3 dex.
    wave_range : tuple of float, optional
        Wavelength range kept (µm).

    Returns
    -------
    list of Template
        Named ``BT-Settl <teff>/<logg>/<[M/H]>``, with ``params`` ``teff``, ``logg`` and ``mh``.

    """
    from astropy.io import fits

    out = []
    for f in _listed("templates/phoenix/"):
        stem = Path(f).stem  # phoenixm05_3500
        code, t = stem.removeprefix("phoenix").split("_")
        if code not in metallicity or (teff is not None and int(t) not in teff):
            continue
        mh = (-1 if code[0] == "m" else 1) * int(code[1:]) / 10
        with fits.open(fetch(f)) as h:
            d = h[1].data
            wave = np.asarray(d["WAVELENGTH"], dtype=float) / 1e4
            keep = (wave >= wave_range[0]) & (wave <= wave_range[1])
            for g in logg:
                col = f"g{int(round(10 * g)):02d}"
                if col not in d.names:
                    continue
                flam = np.asarray(d[col], dtype=float)[keep]
                if not np.all(np.isfinite(flam)) or flam.max() <= 0:
                    continue
                out.append(
                    Template(
                        f"BT-Settl {int(t)}/{g:.1f}/{mh:+.1f}",
                        wave[keep],
                        flam,
                        {"teff": int(t), "logg": g, "mh": mh},
                    )
                )
    return out


def pixel_matrix(
    templates: list[Template], wavelength: np.ndarray, grid: np.ndarray, psf_sigma: float = 1.0
) -> np.ndarray:
    r"""Average many templates over detector pixels at once (vectorised :func:`rebin_to_pixels`).

    Parameters
    ----------
    templates : list of Template
        Spectra ($f_\lambda$); each must cover ``grid``.
    wavelength : numpy.ndarray
        Central wavelength of each pixel (µm), increasing; edges are the midpoints.
    grid : numpy.ndarray
        Fine common wavelength grid (µm) on which the templates are integrated; its step should be well
        below a pixel.
    psf_sigma : float, optional
        Gaussian σ of the line-spread function, in pixels.

    Returns
    -------
    numpy.ndarray
        Shape (number of templates, number of pixels).

    Examples
    --------
    >>> t = [Template("flat", np.linspace(0.5, 2.0, 100), np.ones(100))]
    >>> m = pixel_matrix(t, np.linspace(0.8, 1.7, 50), np.linspace(0.6, 1.9, 2000))
    >>> m.shape, bool(np.allclose(m, 1.0))
    ((1, 50), True)

    """
    cum = cumulative_on_grid(templates, grid)
    return pixel_matrix_from_cumulative(cum, grid, wavelength, psf_sigma)


def cumulative_on_grid(templates: list[Template], grid: np.ndarray) -> np.ndarray:
    r"""Integrate each template's $f_\lambda$ cumulatively on a common grid (µm × flux units).

    Parameters
    ----------
    templates : list of Template
        Spectra; each must cover ``grid``.
    grid : numpy.ndarray
        Common wavelength grid (µm), increasing.

    Returns
    -------
    numpy.ndarray
        Shape (number of templates, ``grid.size``), zero at ``grid[0]``.

    """
    out = np.empty((len(templates), grid.size))
    for i, t in enumerate(templates):
        if t.wave[0] > grid[0] or t.wave[-1] < grid[-1]:
            raise ValueError(f"{t.name} does not cover {grid[0]:.3f}-{grid[-1]:.3f} µm")
        c = np.r_[0.0, np.cumsum(0.5 * (t.flam[1:] + t.flam[:-1]) * np.diff(t.wave))]
        v = np.interp(grid, t.wave, c)
        out[i] = v - v[0]
    return out


def pixel_matrix_from_cumulative(
    cumulative: np.ndarray, grid: np.ndarray, wavelength: np.ndarray, psf_sigma: float = 1.0
) -> np.ndarray:
    """Pixel-averaged templates from :func:`cumulative_on_grid` (see :func:`pixel_matrix`).

    Parameters
    ----------
    cumulative : numpy.ndarray
        Output of :func:`cumulative_on_grid`.
    grid : numpy.ndarray
        Its wavelength grid (µm).
    wavelength : numpy.ndarray
        Central wavelength of each pixel (µm), increasing, inside ``grid``.
    psf_sigma : float, optional
        Gaussian σ of the line-spread function, in pixels.

    Returns
    -------
    numpy.ndarray
        Shape (number of templates, number of pixels).

    """
    from scipy.ndimage import gaussian_filter1d

    lam = np.asarray(wavelength, dtype=float)
    edges = np.r_[1.5 * lam[0] - 0.5 * lam[1], 0.5 * (lam[1:] + lam[:-1]), 1.5 * lam[-1] - 0.5 * lam[-2]]
    i = np.clip(np.searchsorted(grid, edges) - 1, 0, grid.size - 2)
    w = ((edges - grid[i]) / (grid[i + 1] - grid[i]))[None, :]
    at_edges = cumulative[:, i] * (1 - w) + cumulative[:, i + 1] * w
    mean = np.diff(at_edges, axis=1) / np.diff(edges)[None, :]
    return gaussian_filter1d(mean, psf_sigma, axis=1, mode="nearest") if psf_sigma > 0 else mean


def eazy_templates() -> list[Template]:
    """Load the 12 eazy ``fsps_QSF_12_v3`` galaxy templates (rest frame).

    Returns
    -------
    list of Template
        Templates named ``fsps_QSF_12_v3_001`` to ``_012``.

    """
    out = []
    for f in _listed("templates/eazy_fsps_QSF_12_v3/"):
        d = np.loadtxt(fetch(f))
        out.append(Template(Path(f).stem, d[:, 0] / 1e4, d[:, 1]))
    return out
