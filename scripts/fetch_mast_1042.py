"""Download Roman WFI prism Level 2 files of program 1042 from MAST.

The full program has 90 prism exposures × 18 detectors (1,620 ``_cal`` files of ~215 MB, ~350 GB). This
script fetches a chosen subset into ``data/roman/mast/1042/L2/`` and records each file's size and SHA-256
in ``data/roman/mast/1042/L2/manifest.tsv``. Files already present are skipped. MAST's product ``size``
field does not match the served files (e.g. 32,290 listed against 34,810 bytes received for a ``_wcs`` file),
so each download is checked by opening it as ASDF instead.

Default subset (``--set default``):

- all 18 detectors of exposure ``r0104201001001001001`` (per-detector trace registration);
- detector 1 of four more exposures, for repeatability: ``r0104201001001019001`` (same night, another
  pointing), ``r0104201002001001003`` (4 days later), ``r0104202002001001001`` (repeat of ``…019001``,
  13 days later) and ``r0104205001001001001`` (repeat of ``…001001``, 22 days later).

``--set wcs-test``: the default subset plus detectors 7, 9, 16 and 18 of 16 exposures (the seven SCA 1
along-dispersion outliers and nine normal exposures), about 14 GB. ``--set sca1-all``: the default
subset plus detector 1 of every prism exposure of the program (90 exposures, MJD 61337-61375, all on
EDF-N), to follow the trace position over time and pointing. About 19 GB. ``--set all-scas``: the
``wcs-test`` exposures on all 18 detectors (17 exposures per detector, covering the 9 observing blocks), to
measure the time-dependent ripple of the sensitivity on every detector
(``docs/analysis/prism_ripple_1042.py``); about 45 GB more than ``wcs-test``.

Usage::

    uv run python scripts/fetch_mast_1042.py [--set default|sca1-all|wcs-test|all-scas] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from roman_hack.paths import MAST_ROOT

PROGRAM = "1042"
OUTDIR = MAST_ROOT / PROGRAM / "L2"
FULL_EXPOSURE = "r0104201001001001001"
REPEATS = (
    "r0104201001001019001",
    "r0104201002001001003",
    "r0104202002001001001",
    "r0104205001001001001",
)


def default_obs_ids() -> list[str]:
    """Return the observation IDs of the default subset.

    Returns
    -------
    list of str
        MAST ``obs_id`` values, e.g. ``r0104201001001001001_0001_wfi01_prism``.

    """
    ids = [f"{FULL_EXPOSURE}_0001_wfi{s:02d}_prism" for s in range(1, 19)]
    ids += [f"{e}_0001_wfi01_prism" for e in REPEATS]
    return ids


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Hex digest.

    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


WCS_TEST_SCAS = (7, 9, 16, 18)
"""Corner detectors of the focal plane: the longest lever arm to tell a shift from a rotation."""

WCS_TEST_EXPOSURES = (
    # the seven along-dispersion outliers on SCA 1 (docs/analysis/prism_trace_correction_fpa.py, §6)
    "r0104201001001006001",
    "r0104201001001011001",
    "r0104201001001013001",
    "r0104201001001016001",
    "r0104201001001017001",
    "r0104201001001019002",
    "r0104201002001001002",
    # normal exposures: the same guide star as two outliers (N4EL013317), and the first of each later block
    "r0104201001001019001",
    "r0104201002001001001",
    "r0104202001001001001",
    "r0104202002001001001",
    "r0104203002001001001",
    "r0104204002001001001",
    "r0104205001001001001",
    "r0104205002001001001",
    "r0104206003001001001",
)
"""Exposures for the WCS test: is the along-dispersion shift common to the whole focal plane?"""


def main() -> None:
    """Query MAST, download the missing ``_cal`` and ``_wcs`` files and update the manifest."""
    import asdf
    from astroquery.mast import Observations

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="default", choices=["default", "sca1-all", "wcs-test", "all-scas"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    wanted = set(default_obs_ids())
    obs = Observations.query_criteria(obs_collection="ROMAN", proposal_id=PROGRAM, filters="PRISM")
    if args.set == "sca1-all":
        wanted |= {str(o) for o in obs["obs_id"] if str(o).endswith("_wfi01_prism")}
    if args.set == "wcs-test":
        wanted |= {f"{e}_0001_wfi{s:02d}_prism" for e in WCS_TEST_EXPOSURES for s in WCS_TEST_SCAS}
    if args.set == "all-scas":
        wanted |= {f"{e}_0001_wfi{s:02d}_prism" for e in WCS_TEST_EXPOSURES for s in range(1, 19)}
    obs = obs[[o in wanted for o in obs["obs_id"]]]
    missing = wanted - set(obs["obs_id"])
    if missing:
        raise SystemExit(f"not found at MAST: {sorted(missing)}")
    products = Observations.get_product_list(obs)
    keep = [str(f).endswith(("_prism_cal.asdf", "_prism_wcs.asdf")) for f in products["productFilename"]]
    products = products[keep]

    OUTDIR.mkdir(parents=True, exist_ok=True)
    todo = []
    for row in products:
        target = OUTDIR / str(row["productFilename"])
        if target.exists():
            continue
        todo.append(row)
    total = sum(int(r["size"]) for r in todo) / 1e9
    print(f"{len(products)} products, {len(todo)} to download (about {total:.1f} GB)")
    if args.dry_run:
        return

    failed = []
    for row in todo:
        name = str(row["productFilename"])
        part = OUTDIR / (name + ".part")
        result = Observations.download_file(str(row["dataURI"]), local_path=str(part))
        if result[0] != "COMPLETE":  # e.g. a product listed by MAST but not served (HTTP 404): skip it
            print(f"download failed for {name}: {result}")
            part.unlink(missing_ok=True)
            failed.append(name)
            continue
        with asdf.open(part) as af:  # raises on a truncated or corrupt file
            if "roman" not in af.tree:
                raise SystemExit(f"{name}: not a Roman datamodel file")
        part.rename(OUTDIR / name)
        print("ok", name)

    lines = ["# filename\tsize_bytes\tsha256"]
    for path in sorted(OUTDIR.glob("*_prism_*.asdf")):
        lines.append(f"{path.name}\t{path.stat().st_size}\t{sha256(path)}")
    (OUTDIR / "manifest.tsv").write_text("\n".join(lines) + "\n")
    print("manifest:", OUTDIR / "manifest.tsv")
    if failed:
        raise SystemExit(f"{len(failed)} downloads failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
