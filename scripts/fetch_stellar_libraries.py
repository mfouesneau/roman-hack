"""Download the near-infrared stellar libraries used to fit the prism spectra, and register their checksums.

Two libraries replace Pickles (1998), whose near-infrared part is smooth beyond about 1.05 µm for many
types (no water bands) and solar metallicity only:

- the IRTF Spectral Library (Rayner, Cushing & Vacca 2009; Cushing, Rayner & Vacca 2005): observed
  SpeX spectra of F, G, K and M stars of all luminosity classes, 0.8-2.5 µm, R ≈ 2000, flux-scaled to
  2MASS. One tarball of FITS files per spectral class, from the IRTF web site.
- the BT-Settl model atmospheres (Allard et al. 2003, 2007, 2009, 2012) as redistributed in synphot
  format by STScI (``grid/phoenix``): one FITS table per effective temperature and metallicity, with one
  flux column per surface gravity. We take Teff = 2400-7600 K and [M/H] = 0, -0.5, -1.0, -1.5, -2.0
  (about 3 GB).

Files go to ``data/templates/irtf/`` and ``data/templates/phoenix/``. A file not yet listed in
``src/roman_hack/refdata.tsv`` is downloaded and its SHA-256 appended there (first registration); a listed
file is checked against its listed SHA-256. Downloads use ``curl`` (system certificate store). Run with
``uv run python scripts/fetch_stellar_libraries.py [--dry-run]``.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess

from roman_hack.paths import DATA_ROOT
from roman_hack.synphot import MANIFEST, _manifest

IRTF_URL = "https://irtf.ifa.hawaii.edu/~spex/IRTF_Spectral_Library/Data/{c}_fits_091201.tar"
IRTF_CLASSES = ("F", "G", "K", "M")
PHOENIX_URL = (
    "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/phoenix/phoenix{m}/phoenix{m}_{t}.fits"
)
PHOENIX_METALLICITIES = ("m00", "m05", "m10", "m15", "m20")
PHOENIX_TEFF = tuple(range(2400, 7001, 100)) + (7200, 7400, 7600)


def wanted() -> list[tuple[str, str]]:
    """Return (path under ``data/``, URL) of every library file."""
    files = [(f"templates/irtf/{c}_fits_091201.tar", IRTF_URL.format(c=c)) for c in IRTF_CLASSES]
    files += [
        (f"templates/phoenix/phoenix{m}_{t}.fits", PHOENIX_URL.format(m=m, t=t))
        for m in PHOENIX_METALLICITIES
        for t in PHOENIX_TEFF
    ]
    return files


def main() -> None:
    """Fetch every file; register the ones not yet in the manifest."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    listed = _manifest()
    files = wanted()
    new = [(rel, url) for rel, url in files if rel not in listed]
    print(f"{len(files)} files, {len(files) - len(new)} registered, {len(new)} to register")
    if args.dry_run:
        return
    for rel, _ in files:
        if rel in listed and hashlib.sha256((DATA_ROOT / rel).read_bytes()).hexdigest() != listed[rel][0]:
            raise SystemExit(f"{rel}: checksum differs from refdata.tsv")
    for k, (rel, url) in enumerate(new, 1):
        path = DATA_ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        # curl uses the system trust store (Python's may lack a local proxy's root certificate)
        subprocess.run(["curl", "-fsSL", "-o", str(part), url], check=True)  # noqa: S603, S607
        part.rename(path)
        with MANIFEST.open("a") as f:  # one line per file, so an interrupted run keeps what it registered
            f.write(f"{rel}\t{hashlib.sha256(path.read_bytes()).hexdigest()}\t{url}\n")
        if k % 25 == 0 or k == len(new):
            print(f"  {k}/{len(new)} registered")


if __name__ == "__main__":
    main()
