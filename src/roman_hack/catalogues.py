"""Access to the roman-comm-cat v0.1 source catalogues (Roman WFI commissioning data).

The release (Tom Harvey, MPIA, 13 December 2026) is served over plain HTTPS from
the MPCDF S3 endpoint. Files are cached under ``data/roman-comm-cat/v0.1/`` and
checked against the SHA-256 sums in the release's ``MANIFEST.tsv``.

See ``docs/datasets/roman_comm_cat.md`` for the content, units and caveats.
"""

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from roman_hack.paths import DATA_ROOT

BASE_URL: str = "https://s3.nexus.mpcdf.mpg.de/roman-commissioning/catalogues/v0.1"
"""Root URL of the roman-comm-cat v0.1 release."""

VERSION: str = "v0.1"
"""Release version handled by this module."""

DEFAULT_CACHE: Path = DATA_ROOT / "roman-comm-cat" / VERSION
"""Default local cache directory (inside the project's gitignored ``data/``)."""


@dataclass(frozen=True)
class Field:
    r"""One field of the release.

    Parameters
    ----------
    name : str
        Field identifier used in file names, e.g. ``"cosmos_1049"``.
    target : str
        Human-readable target name.
    roman_bands : tuple of str
        Roman WFI bands with photometry, e.g. ``("F062", "F158")``.
    external_bands : tuple of str
        Ground-based bands photometered at Roman positions (column suffixes).
    area_deg2 : float
        Catalogue area in deg$^2$.
    depth_5sigma : dict of str to float
        Median $5\sigma$ point-source depth per Roman band (AB mag, 0.5 arcsec aperture).

    """

    name: str
    target: str
    roman_bands: tuple[str, ...]
    external_bands: tuple[str, ...]
    area_deg2: float
    depth_5sigma: dict[str, float]

    @property
    def catalogue_path(self) -> str:
        """Release-relative path of the Parquet catalogue."""
        return f"{self.name}/{self.name}_roman_comm_cat_{VERSION}.parquet"

    @property
    def columns_path(self) -> str:
        """Release-relative path of the column description CSV."""
        return f"{self.name}/{self.name}_columns.csv"


_HSC = ("hsc_g", "hsc_r", "hsc_i", "hsc_z", "hsc_y")
FIELDS: dict[str, Field] = {
    f.name: f
    for f in (
        Field(
            "a3128_1061",
            "Abell 3128",
            ("F062", "F106", "F146", "F158", "F213"),
            (),
            0.49,
            {"F062": 27.9, "F106": 27.1, "F146": 27.4, "F158": 26.9, "F213": 25.7},
        ),
        Field(
            "cosmos_1049",
            "COSMOS",
            ("F062", "F158"),
            ("megacam_u", "megacam_us", *_HSC, "vista_y", "vista_j", "vista_h", "vista_ks"),
            0.79,
            {"F062": 25.8, "F158": 25.3},
        ),
        Field(
            "edfn",
            "Euclid Deep Field North",
            ("F062", "F146", "F184"),
            ("megacam_u", *_HSC),
            1.43,
            {"F062": 26.3, "F146": 26.6, "F184": 25.2},
        ),
        Field(
            "edfs_1062",
            "Euclid Deep Field South",
            ("F062", "F087", "F106", "F129", "F158", "F184"),
            (),
            0.73,
            {"F062": 27.6, "F087": 27.3, "F106": 27.2, "F129": 27.2, "F158": 27.1, "F184": 26.8},
        ),
        Field(
            "pfac_1084",
            "PFAC deep field",
            ("F087", "F106", "F129", "F158", "F184"),
            (),
            2.15,
            {"F087": 27.5, "F106": 27.1, "F129": 27.3, "F158": 27.2, "F184": 27.0},
        ),
    )
}
"""The five fields of v0.1, keyed by name. Depths from the release README."""


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:  # noqa: S310 (https only)
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def read_manifest(cache_dir: Path | str = DEFAULT_CACHE) -> dict[str, tuple[int, str]]:
    """Read (and if needed download) the release ``MANIFEST.tsv``.

    Parameters
    ----------
    cache_dir : pathlib.Path or str, optional
        Local cache directory. Defaults to ``data/roman-comm-cat/v0.1``.

    Returns
    -------
    dict of str to (int, str)
        Release-relative path mapped to (size in bytes, SHA-256 hex digest).

    Examples
    --------
    >>> manifest = read_manifest()  # doctest: +SKIP
    >>> manifest["cosmos_1049/cosmos_1049_roman_comm_cat_v0.1.parquet"][0]  # doctest: +SKIP
    132...

    """
    path = Path(cache_dir) / "MANIFEST.tsv"
    if not path.exists():
        _download(f"{BASE_URL}/MANIFEST.tsv", path)
    out: dict[str, tuple[int, str]] = {}
    for line in path.read_text().splitlines()[1:]:
        if line.strip():
            rel, size, sha = line.split("\t")
            out[rel] = (int(size), sha)
    return out


def fetch_file(relpath: str, cache_dir: Path | str = DEFAULT_CACHE, verify: bool = True) -> Path:
    """Return the local path of a release file, downloading it if missing.

    Parameters
    ----------
    relpath : str
        Path relative to the release root, as listed in ``MANIFEST.tsv``.
    cache_dir : pathlib.Path or str, optional
        Local cache directory. Defaults to ``data/roman-comm-cat/v0.1``.
    verify : bool, optional
        Check size and SHA-256 against the manifest (default True). A cached file that
        fails the check is downloaded again once.

    Returns
    -------
    pathlib.Path
        Local path of the verified file.

    Raises
    ------
    KeyError
        If ``relpath`` is not in the manifest (only when ``verify`` is True).
    OSError
        If the file still fails verification after a fresh download.

    Examples
    --------
    >>> p = fetch_file("cosmos_1049/cosmos_1049_columns.csv")  # doctest: +SKIP

    """
    dest = Path(cache_dir) / relpath
    if not verify:
        if not dest.exists():
            _download(f"{BASE_URL}/{relpath}", dest)
        return dest
    size, sha = read_manifest(cache_dir)[relpath]

    def ok() -> bool:
        return dest.exists() and dest.stat().st_size == size and _sha256(dest) == sha

    if ok():
        return dest
    _download(f"{BASE_URL}/{relpath}", dest)
    if not ok():
        raise OSError(f"{relpath}: checksum mismatch after download")
    return dest


def load_catalogue(
    field: str,
    columns: list[str] | None = None,
    cache_dir: Path | str = DEFAULT_CACHE,
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """Load one field's catalogue with polars.

    Parameters
    ----------
    field : str
        Field name, one of ``FIELDS`` (e.g. ``"cosmos_1049"``).
    columns : list of str, optional
        Columns to read; all 105 to 146 when None. Fluxes are in nJy, ``ra``/``dec`` in deg.
    cache_dir : pathlib.Path or str, optional
        Local cache directory. Defaults to ``data/roman-comm-cat/v0.1``.
    lazy : bool, optional
        Return a ``polars.LazyFrame`` (``scan_parquet``) instead of reading eagerly.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        One row per source.

    Examples
    --------
    >>> df = load_catalogue("cosmos_1049", columns=["id", "ra", "dec"])  # doctest: +SKIP
    >>> df.height  # doctest: +SKIP
    283635

    """
    if field not in FIELDS:
        raise KeyError(f"unknown field {field!r}; choose from {sorted(FIELDS)}")
    path = fetch_file(FIELDS[field].catalogue_path, cache_dir)
    if lazy:
        lf = pl.scan_parquet(path)
        return lf.select(columns) if columns else lf
    return pl.read_parquet(path, columns=columns)
