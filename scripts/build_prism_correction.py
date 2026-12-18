"""Measure the prism trace correction on program 1042 and write it in roman_disperser format.

Writes, under ``products/roman_disperser/``:

- ``prism_trace_correction_sca01.yaml``: the correction record (pixel planes, equivalent
  ``xmap``/``ymap`` coefficient changes, provenance);
- ``Roman_prism_OpticalModel_v0.8_sca01corr.yaml``: the ground prism model with the correction
  folded in, loadable with ``roman_disperser.optical_model.RomanOpticalModel``.

The output is deterministic for fixed inputs (no dates or random numbers). Run with
``uv run python scripts/build_prism_correction.py``.
"""

import polars as pl
import roman_datamodels as rdm

from roman_hack import flux_to_abmag, load_catalogue, prism
from roman_hack import prism_correction as pc
from roman_hack.catalogues import VERSION as CATALOGUE_VERSION
from roman_hack.paths import MAST_ROOT, PROJECT_ROOT

EXPOSURE = MAST_ROOT / "1042" / "L2" / "r0104201001001001001_0001_wfi01_prism_cal.asdf"
OUT = PROJECT_ROOT / "products" / "roman_disperser"
SCA = 1
ROMAN_DISPERSER = "ivastar/roman_disperser@6d19a207f287544c509b3bce92a8e93ca40b3d28"


def main() -> None:
    """Run the registration and write the correction products."""
    exposure = rdm.open(str(EXPOSURE))
    image, _ = prism.prepare_image(exposure.data, exposure.dq)
    cols = ["id", "ra", "dec", "is_star", "flag_saturated", "flux_nat_tot_0p5_F146", "flux_tot_F146"]
    sources = prism.project_catalogue(load_catalogue("edfn", columns=cols, lazy=True), exposure.meta.wcs)
    sources = sources.with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")), mtot=flux_to_abmag(pl.col("flux_tot_F146"))
    )
    stars = prism.isolated_stars(sources)
    trace = prism.PrismTrace.from_model(sca=SCA)
    _, lam_red = prism.sensitivity_edges(*prism.load_sensitivity(SCA))
    reg = prism.register_traces(image, trace, stars["x"].to_numpy(), stars["y"].to_numpy(), lam_red)

    m = exposure.meta
    provenance = {
        "exposure": EXPOSURE.name,
        "program": int(m.observation.program),
        "exposure_start_utc": str(m.exposure.start_time),
        "detector": str(m.instrument.detector),
        "catalogue": f"roman-comm-cat {CATALOGUE_VERSION} edfn (positions, F146 magnitudes)",
        "stars": {
            "selection": "is_star, not saturated, F146 < 20.5, no source brighter than F146 + 2.5 "
            "within 12 px across / 260 px along the dispersion",
            "n": int(stars.height),
            "n_kept_dx": int(reg.keep_dx.sum()),
            "n_kept_dy": int(reg.keep_dy.sum()),
        },
        "method": {
            "dx": "per-star maximum of sum(tanh(I/s)) along the trace (0.85-1.7 um), plane fit, 3 sigma clip",
            "dy": f"offset of the red sensitivity cut-off ({lam_red:.3f} um, steepest rise of the "
            "7-column profile), plane fit, 3 sigma clip",
            "dq_mask": "DO_NOT_USE | GW_AFFECTED_DATA",
            "code": f"roman_hack.prism.register_traces; trace model via {ROMAN_DISPERSER}",
        },
        "residual_scatter_pix": {"dx": round(reg.dx_scatter, 3), "dy": round(reg.dy_scatter, 3)},
        "validation": "trace length (blue to red cut-off) matches the model to < 1 px; "
        "no blue-red difference in dx (see docs/analysis/prism_trace_correction.py)",
    }
    base = prism.prism_model_path()
    corr = pc.TraceCorrection.from_planes(base, SCA, reg.dx_plane, reg.dy_plane, provenance)
    record = corr.write(OUT / f"prism_trace_correction_sca{SCA:02d}.yaml")
    model = corr.write_model(base, OUT / pc.corrected_name(corr.base_model, SCA))
    print(f"dx plane {reg.dx_plane.round(3)} px (scatter {reg.dx_scatter:.2f})")
    print(f"dy plane {reg.dy_plane.round(3)} px (scatter {reg.dy_scatter:.2f})")
    print(f"wrote {record.relative_to(PROJECT_ROOT)} and {model.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
