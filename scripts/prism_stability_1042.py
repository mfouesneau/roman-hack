"""Measure the final prism trace model on every program 1042 exposure of chosen detectors (stability test).

Inputs: the detector-1 prism ``_cal`` files of all 90 program 1042 exposures (``scripts/fetch_mast_1042.py
--set sca1-all``), the EDF-N catalogue (roman-comm-cat v0.1) and the corrected model and correction record
written by ``scripts/build_prism_correction_fpa.py``.

For every exposure, the isolated stars are measured against the corrected model with the sub-pixel
estimators of :func:`build_prism_correction_fpa.measure_file`. Only one of the exposures was used to fit the
model, so the residuals show how the trace position changes with time and pointing.

By default, detector 1 (``--set sca1-all`` of the fetch script). With ``--scas 7 9 16 18``, every exposure
on disk for those detectors (``--set wcs-test``): the four focal-plane corners, to test whether the
along-dispersion shifts seen on detector 1 move the whole focal plane together.

Writes ``products/roman_disperser/prism_stability_1042.parquet`` (detector 1) or
``prism_stability_1042_sca<list>.parquet`` (other detectors): one row per star and exposure, with the
exposure's start time (MJD), block and pointing identifiers, and pointing (``ra_ref``, ``dec_ref``,
``roll_ref`` in degrees, from the exposure's metadata). Deterministic for fixed inputs. Run with
``uv run python scripts/prism_stability_1042.py [--scas 7 9 16 18]``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
import roman_datamodels as rdm

sys.path.insert(0, str(Path(__file__).parent))
import build_prism_correction_fpa as fpa  # noqa: E402

from roman_hack import load_catalogue, prism  # noqa: E402
from roman_hack import prism_correction as pc  # noqa: E402

OUT = fpa.OUT / "prism_stability_1042.parquet"


def exposure_meta(path) -> dict:
    """Return start time (MJD), visit identifier and pointing of one exposure.

    Parameters
    ----------
    path : pathlib.Path
        Prism ``_cal`` ASDF file.

    Returns
    -------
    dict
        ``mjd`` (start, days); ``block``, the first 11 characters of the exposure name, which group the
        exposures taken together (same day); ``pointing``, the rest of the name; ``ra_ref``, ``dec_ref`` and
        ``roll_ref`` (degrees, from ``meta.wcsinfo``); the guide star of the exposure, ``guide_star_id``,
        ``guide_window_x`` and ``guide_window_y`` (start of the guide window, pixels on the guiding
        detector) and ``jitter_major`` / ``jitter_minor`` (mas, from ``meta.guide_star``).

    """
    m = rdm.open(str(path)).meta
    info = m.wcsinfo
    gs = m.guide_star
    return {
        "mjd": float(m.exposure.start_time.mjd),
        "block": path.name[:11],
        "pointing": path.name[11:20],
        "ra_ref": float(info.ra_ref),
        "dec_ref": float(info.dec_ref),
        "roll_ref": float(info.roll_ref),
        "guide_star_id": str(gs.guide_star_id),
        "guide_window_x": int(gs.window_xstart),
        "guide_window_y": int(gs.window_ystart),
        "jitter_major": float(gs.jitter_major),
        "jitter_minor": float(gs.jitter_minor),
    }


def main() -> None:
    """Measure every exposure of the chosen detectors and write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scas", type=int, nargs="+", default=[1], help="detectors (default: 1)")
    scas = sorted(set(ap.parse_args().scas))
    files = sorted(p for s in scas for p in fpa.L2.glob(f"r01042*_0001_wfi{s:02d}_prism_cal.asdf"))
    if scas == [1] and len(files) < 90:
        print(f"warning: {len(files)} detector-1 exposures found (90 in the program)")
    out = OUT if scas == [1] else OUT.with_name(f"{OUT.stem}_sca{'-'.join(map(str, scas))}.parquet")
    catalogue = load_catalogue("edfn", columns=fpa.CATALOGUE_COLUMNS, lazy=True)
    model = fpa.OUT / (prism.prism_model_path().name.removesuffix(".yaml") + "_fpacorr.yaml")
    corr = pc.FocalPlaneCorrection.read(fpa.OUT / "prism_trace_correction_fpa.yaml")
    geo = fpa.Geometry()
    tabs = []
    for path in files:
        t = fpa.measure_file(path, catalogue, model, geo, corr).with_columns(
            **{k: pl.lit(v) for k, v in exposure_meta(path).items()}
        )
        print(
            f"  {path.name[:26]}: {t.height} stars, median residual across {t['res_dx'].median():+.2f} px, "
            f"along {t['res_red'].median():+.2f} px"
        )
        tabs.append(t)
    table = pl.concat(tabs, how="vertical").sort("mjd", "sca", "id")
    table.write_parquet(out)
    print(f"wrote {out.name}: {table.height} stars in {len(files)} files")


if __name__ == "__main__":
    main()
