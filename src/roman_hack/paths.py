"""Project and data paths, independent of the current working directory.

The data directory is resolved in this order:

1. the environment variable ``ROMAN_HACK_DATA``, if set;
2. ``data/`` in the repository, when the package runs from a checkout (``pyproject.toml`` next to ``src/``);
3. ``~/.cache/roman_hack`` otherwise (an installed package).

Examples
--------
>>> import os
>>> from roman_hack.paths import DATA_ROOT, data_root
>>> data_root({"ROMAN_HACK_DATA": "/tmp/x"}).as_posix()
'/tmp/x'

"""

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
"""Repository root (the folder holding ``pyproject.toml``) when running from a checkout."""


def data_root(environ=None) -> Path:
    """Directory of the local data cache (see the module docstring for the order).

    Parameters
    ----------
    environ : mapping, optional
        Environment to read ``ROMAN_HACK_DATA`` from (default ``os.environ``).

    Returns
    -------
    pathlib.Path

    """
    env = os.environ if environ is None else environ
    if env.get("ROMAN_HACK_DATA"):
        return Path(env["ROMAN_HACK_DATA"]).expanduser()
    if (PROJECT_ROOT / "pyproject.toml").exists() and (PROJECT_ROOT / "src" / "roman_hack").is_dir():
        return PROJECT_ROOT / "data"
    return Path.home() / ".cache" / "roman_hack"


DATA_ROOT: Path = data_root()
"""Local data cache (gitignored in the repository)."""

MAST_ROOT: Path = DATA_ROOT / "roman" / "mast"
"""MAST downloads, as ``<program>/L2/<file>``."""
