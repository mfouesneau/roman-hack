r"""Reference files of ``roman_disperser`` used here: the prism optical model and pre-flight sensitivities.

Files are downloaded on first use from the ``roman_disperser_data`` releases into ``DATA_DIR``
(``<data root>/roman-disperser``, see `roman_hack.paths`) and checked against their SHA-256. Needs only numpy,
astropy and the standard library.
"""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

from roman_hack.paths import DATA_ROOT

DATA_DIR: Path = DATA_ROOT / "roman-disperser"
"""Local cache for the roman_disperser reference files used here."""

_RELEASES = "https://github.com/roman-grs-pit/roman_disperser_data/releases/download"

PRISM_MODEL = (
    f"{_RELEASES}/optical-model-prism-v0.8/Roman_prism_OpticalModel_v0.8.yaml",
    "optical-model-prism-v0.8/Roman_prism_OpticalModel_v0.8.yaml",
    "e729a0837eeb489e677ff0920d040d0c03b6f5767540f300d1bcaa7d64789d90",
)
"""(URL, local path relative to DATA_DIR, SHA-256) of the prism optical model (ground, v0.8)."""

PRISM_SENSITIVITY = (
    f"{_RELEASES}/sensitivities-prism-v1/sensitivities-prism-v1.tar.gz",
    "sensitivities-prism-v1/sensitivities-prism-v1.tar.gz",
    "e3bc003cbec760afdaf42056dad5c62d29654cff0a40aeb2bb2d72a68c477dc7",
)
"""(URL, local path relative to DATA_DIR, SHA-256) of the per-SCA prism sensitivity curves."""


def _fetch(entry: tuple[str, str, str], data_dir: Path) -> Path:
    url, rel, sha = entry
    path = data_dir / rel
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)  # noqa: S310 (https only)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise OSError(f"{rel}: checksum mismatch after download")
    return path


def prism_model_path(data_dir: Path | str = DATA_DIR) -> Path:
    """Return the local path of the prism optical model, downloading it if needed.

    Parameters
    ----------
    data_dir : pathlib.Path or str, optional
        Cache directory (default ``DATA_DIR``).

    Returns
    -------
    pathlib.Path
        Path of ``Roman_prism_OpticalModel_v0.8.yaml`` (SHA-256 checked).

    """
    return _fetch(PRISM_MODEL, Path(data_dir))


def load_sensitivity(
    sca: int, data_dir: Path | str = DATA_DIR, normalise: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Load the pre-flight prism sensitivity curve of one detector.

    Parameters
    ----------
    sca : int
        Detector number, 1 to 18.
    data_dir : pathlib.Path or str, optional
        Cache directory (default ``DATA_DIR``).
    normalise : bool, optional
        Divide by the peak (default). Otherwise return the file's values, in the aXe convention:
        count rate per ångström of spectrum produced by a unit flux density,
        (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹, i.e. A_eff(λ) λ/(hc).
        The aXe convention often writes this unit loosely as (e⁻ s⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹).

    Returns
    -------
    wavelength : numpy.ndarray
        Wavelength in µm.
    sensitivity : numpy.ndarray
        Sensitivity, divided by its maximum (dimensionless) or in
        (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹.

    Examples
    --------
    >>> wl, s = load_sensitivity(1)  # doctest: +SKIP
    >>> float(s.max())  # doctest: +SKIP
    1.0

    """
    tarball = _fetch(PRISM_SENSITIVITY, Path(data_dir))
    folder = tarball.parent
    matches = sorted(folder.glob(f"SCA{sca}_prism_sens_*.fits"))
    if not matches:
        with tarfile.open(tarball) as tf:
            tf.extractall(folder, filter="data")
        matches = sorted(folder.glob(f"SCA{sca}_prism_sens_*.fits"))
    table = fits.getdata(matches[0], 1)
    wl = np.asarray(table["WAVELENGTH"], dtype=float) / 1e4
    s = np.asarray(table["SENSITIVITY"], dtype=float)
    return wl, s / s.max() if normalise else s
