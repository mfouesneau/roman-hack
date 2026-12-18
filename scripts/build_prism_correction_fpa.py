"""Register prism traces on every detector of a program 1042 exposure and fit one focal-plane correction.

Inputs: the prism ``_cal`` files fetched by ``scripts/fetch_mast_1042.py``, the EDF-N catalogue
(roman-comm-cat v0.1) and the ground prism optical model v0.8.

Stage 1 (coarse). Away from SCA 1 the ground model misplaces traces by hundreds of pixels, beyond the search
windows of :func:`roman_hack.prism.register_traces`. Each detector therefore starts from model-free planes
(:func:`roman_hack.prism.start_planes`); detectors that fail the quality cut get a second pass started from
the focal-plane fit to the others. An order-3 focal-plane polynomial fitted to these shifts is the stage-1
model (kept under ``data/``). Its per-star shifts are pixel-locked on nearly vertical traces and clipped by
the search windows at the detector corners.

Stage 2 (final). Against the stage-1 model the residuals are below ~1 px, so sub-pixel measurements without
window limits are possible: a Gaussian fit to the pooled cross-dispersion profile, and the red cut-off with
centroid refinement. Stage-1 shift plus residual is the total shift relative to the ground model. The
polynomial order is chosen by leave-one-detector-out cross-validation, and the final model is measured again.

Writes, under ``products/roman_disperser/``:

- ``prism_registration_1042.parquet``: stage-1 per-star shifts, planes, quality flags and start method;
- ``prism_residuals_1042.parquet``: sub-pixel residuals against the final model, per star (full range and
  per wavelength segment across; both cut-offs along), total shifts and leave-one-detector-out predictions;
- ``prism_trace_correction_fpa.yaml``: the correction record (``xmap``/``ymap`` coefficient changes,
  per-detector diagnostics, order selection, provenance);
- ``Roman_prism_OpticalModel_v0.8_fpacorr.yaml``: the ground model with the correction folded in;
- ``prism_registration_1042_validation.parquet``: every detector registered again against the final model
  with the default search windows of :func:`roman_hack.prism.register_traces`.

The two YAML files are also copied to ``docs/data/roman_disperser/`` for download from the site.

Deterministic for fixed inputs. Run with ``uv run python scripts/build_prism_correction_fpa.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import shutil
import sys
import time

import numpy as np
import polars as pl
import roman_datamodels as rdm

from roman_hack import flux_to_abmag, load_catalogue, prism
from roman_hack import prism_correction as pc
from roman_hack.catalogues import VERSION as CATALOGUE_VERSION
from roman_hack.paths import MAST_ROOT, PROJECT_ROOT

L2 = MAST_ROOT / "1042" / "L2"
OUT = PROJECT_ROOT / "products" / "roman_disperser"
FULL_EXPOSURE = "r0104201001001001001"
REPEATS = ("r0104201001001019001", "r0104201002001001003", "r0104202002001001001", "r0104205001001001001")
COARSE_ORDERS = (1, 2, 3)
COARSE_ORDER = 3  # stage 1 only: brings every trace within reach of the sub-pixel measurements
CV_ORDERS = (2, 3, 4, 5)
CV_TOLERANCE = 0.05  # pixels; choose the lowest order this close to the best cross-validated NMAD
SEGMENTS = (0.8, 0.9, 1.0, 1.15, 1.35, 1.55, 1.75)  # µm, wavelength segments of the cross-dispersion test
FULL_RANGE = (0.85, 1.7)  # µm
EDGE_WINDOW = 20.0  # pixels around the stage-1 model's cut-offs
STAGE1 = MAST_ROOT / "1042" / "derived"
DOWNLOADS = PROJECT_ROOT / "docs" / "data" / "roman_disperser"  # copies served by the documentation site
MAX_SCATTER = (4.0, 5.0)  # quality cut on the per-detector plane scatter, across / along (pixels)
ROMAN_DISPERSER = "ivastar/roman_disperser@6d19a207f287544c509b3bce92a8e93ca40b3d28"
CATALOGUE_COLUMNS = ["id", "ra", "dec", "is_star", "flag_saturated", "flux_nat_tot_0p5_F146", "flux_tot_F146"]


class Geometry:
    """Model configuration and per-detector focal-plane mapping."""

    def __init__(self) -> None:
        """Load the base model and its constants."""
        self.base = prism.prism_model_path()
        self.config = pc.load_config(self.base)
        self.shape = tuple(int(v) for v in self.config["roman"]["optical_model"]["dimen_map"].values())
        self.plate = float(self.config["roman"]["detector_model"]["plate_scale"])

    def fpa(self, sca: int, x, y):
        """Return focal-plane (xi, eta) in degrees of 0-based pixels on one detector."""
        return pc.pixel_to_fpa(x, y, pc.DetectorGeometry.from_config(self.config, sca))

    def shifts(self, dX, dY, sca: int, x, y):
        """Return the pixel shifts (dx, dy) implied by map changes dX, dY at pixels of one detector."""
        xi, eta = self.fpa(sca, np.asarray(x, float), np.asarray(y, float))
        pv = np.polynomial.polynomial.polyval2d
        return -self.plate * pv(xi, eta, dX), self.plate * pv(xi, eta, dY)

    def planes(self, dX, dY, sca: int):
        """Return the pixel planes that best match the map changes over one detector."""
        g = np.linspace(0.0, 4087.0, 9)
        x, y = (v.ravel() for v in np.meshgrid(g, g))
        sx, sy = self.shifts(dX, dY, sca, x, y)
        a = np.c_[np.ones_like(x), (x - 2043.5) / 2044.0, (y - 2043.5) / 2044.0]
        return np.linalg.lstsq(a, sx, rcond=None)[0], np.linalg.lstsq(a, sy, rcond=None)[0]


def register_file(path, catalogue, start=None) -> pl.DataFrame:
    """Register the traces of isolated stars in one prism exposure/detector.

    Parameters
    ----------
    path : pathlib.Path
        Prism ``_cal`` ASDF file.
    catalogue : polars.LazyFrame
        EDF-N catalogue with the columns of ``CATALOGUE_COLUMNS``.
    start : tuple of numpy.ndarray, optional
        Start planes (dx, dy); default: model-free :func:`roman_hack.prism.start_planes`.

    Returns
    -------
    polars.DataFrame
        One row per star: exposure, sca, id, x, y, m146, dx, dy, keep flags, planes, scatters, quality flag.

    """
    exposure = rdm.open(str(path))
    sca = int(str(exposure.meta.instrument.detector).removeprefix("WFI"))
    image, _ = prism.prepare_image(exposure.data, exposure.dq)
    sources = prism.project_catalogue(catalogue, exposure.meta.wcs).with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")), mtot=flux_to_abmag(pl.col("flux_tot_F146"))
    )
    stars = prism.isolated_stars(sources)
    trace = prism.PrismTrace.from_model(sca=sca)
    _, lam_red = prism.sensitivity_edges(*prism.load_sensitivity(sca))
    x, y = stars["x"].to_numpy(), stars["y"].to_numpy()
    if start is None:
        bright = prism.project_catalogue(catalogue, exposure.meta.wcs, margin=750.0).filter(
            flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")) < 20.5
        )
        sdx, sdy, _ = prism.start_planes(image, trace, bright["x"].to_numpy(), bright["y"].to_numpy())
        method = "model-free regional ridges"
    else:
        sdx, sdy = (np.asarray(v, float) for v in start)
        method = "focal-plane fit to the other detectors"
    reg = prism.register_traces(
        image,
        trace,
        x,
        y,
        lam_red,
        search=np.arange(-20.0, 20.01, 0.2),
        start_dx_plane=sdx,
        start_dy_plane=sdy,
        robust=True,
    )
    ok = reg.dx_scatter < MAX_SCATTER[0] and reg.dy_scatter < MAX_SCATTER[1]
    return stars.select("id", "x", "y", "m146").with_columns(
        exposure=pl.lit(path.name.split("_")[0]),
        start_utc=pl.lit(str(exposure.meta.exposure.start_time)),
        sca=pl.lit(sca),
        dx=pl.Series(reg.dx),
        dy=pl.Series(reg.dy),
        keep_dx=pl.Series(reg.keep_dx),
        keep_dy=pl.Series(reg.keep_dy),
        start_method=pl.lit(method),
        start_dx_plane=pl.lit(np.asarray(sdx).tolist()),
        start_dy_plane=pl.lit(np.asarray(sdy).tolist()),
        dx_plane=pl.lit(reg.dx_plane.tolist()),
        dy_plane=pl.lit(reg.dy_plane.tolist()),
        dx_scatter=pl.lit(reg.dx_scatter),
        dy_scatter=pl.lit(reg.dy_scatter),
        ok=pl.lit(ok),
    )


def fit(geo: Geometry, stars: pl.DataFrame, order: int):
    """Fit the focal-plane polynomial to kept stars of passing detectors; return dX, dY, scatters."""
    fx = stars.filter(pl.col("ok") & pl.col("keep_dx"))
    fy = stars.filter(pl.col("ok") & pl.col("keep_dy"))
    dX, _, sx, _ = pc.fit_focal_plane(
        fx["xi"], fx["eta"], fx["dx"], -1.0, geo.plate, order=order, shape=geo.shape
    )
    dY, _, sy, _ = pc.fit_focal_plane(
        fy["xi"], fy["eta"], fy["dy"], +1.0, geo.plate, order=order, shape=geo.shape
    )
    return dX, dY, sx, sy


def with_fpa(geo: Geometry, tab: pl.DataFrame) -> pl.DataFrame:
    """Add focal-plane coordinates (xi, eta) to a star table."""
    xi = np.empty(tab.height)
    eta = np.empty(tab.height)
    for sca in tab["sca"].unique().to_list():
        sel = (tab["sca"] == sca).to_numpy()
        xi[sel], eta[sel] = geo.fpa(sca, tab["x"].to_numpy()[sel], tab["y"].to_numpy()[sel])
    return tab.with_columns(xi=pl.Series(xi), eta=pl.Series(eta))


def _nmad(values) -> float:
    """Return 1.4826 times the median absolute deviation, ignoring NaN."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def measure_file(path, catalogue, model, geo: Geometry, corr: pc.FocalPlaneCorrection) -> pl.DataFrame:
    """Measure sub-pixel residuals of isolated stars against a corrected model, in one exposure/detector.

    Parameters
    ----------
    path : pathlib.Path
        Prism ``_cal`` ASDF file.
    catalogue : polars.LazyFrame
        EDF-N catalogue with the columns of ``CATALOGUE_COLUMNS``.
    model : pathlib.Path
        Corrected prism model.
    geo : Geometry
        Base-model geometry (focal-plane mapping).
    corr : roman_hack.prism_correction.FocalPlaneCorrection
        The correction contained in ``model``.

    Returns
    -------
    polars.DataFrame
        One row per star: identifiers, direct and focal-plane positions, the correction's shifts
        (``corr_dx``, ``corr_dy``), residuals across (``res_dx`` over 0.85-1.7 µm, ``res_dx_seg`` per
        wavelength segment, with errors, and the trace tilt ``tilt_deg`` in degrees) and of both cut-offs
        along (``res_blue``, ``res_red``), and the total
        shifts relative to the ground model (``dx = corr_dx + res_dx``, ``dy = corr_dy + res_red``), pixels.

    """
    exposure = rdm.open(str(path))
    sca = int(str(exposure.meta.instrument.detector).removeprefix("WFI"))
    image, _ = prism.prepare_image(exposure.data, exposure.dq)
    sources = prism.project_catalogue(catalogue, exposure.meta.wcs).with_columns(
        m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")), mtot=flux_to_abmag(pl.col("flux_tot_F146"))
    )
    stars = prism.isolated_stars(sources)
    x, y = stars["x"].to_numpy(), stars["y"].to_numpy()
    trace = prism.PrismTrace.from_model(sca=sca, model_file=model)
    lam_blue, lam_red = prism.sensitivity_edges(*prism.load_sensitivity(sca))
    full, full_err = prism.cross_dispersion_offsets(image, trace, x, y, FULL_RANGE)
    seg, seg_err = prism.cross_dispersion_offsets(image, trace, x, y, SEGMENTS)
    blue, red, length = prism.edge_offsets(
        image, trace, x, y, lam_blue, lam_red, window=EDGE_WINDOW, subpixel=True
    )
    xi, eta = geo.fpa(sca, x, y)
    sx, sy = geo.shifts(corr.dX, corr.dY, sca, x, y)
    return (
        stars.select("id", "x", "y", "m146")
        .with_columns(
            exposure=pl.lit(path.name.split("_")[0]),
            sca=pl.lit(sca),
            xi=pl.Series(xi),
            eta=pl.Series(eta),
            corr_dx=pl.Series(sx),
            corr_dy=pl.Series(sy),
            res_dx=pl.Series(full[:, 0]),
            res_dx_err=pl.Series(full_err[:, 0]),
            res_dx_seg=pl.Series(seg.tolist()),
            res_dx_seg_err=pl.Series(seg_err.tolist()),
            res_blue=pl.Series(blue),
            res_red=pl.Series(red),
            length_model=pl.Series(length),
            lam_blue=pl.lit(lam_blue),
            lam_red=pl.lit(lam_red),
            segment_edges_um=pl.lit(list(SEGMENTS)),
            tilt_deg=pl.Series(prism.trace_tilt(trace, x, y, SEGMENTS, seg)),
        )
        .with_columns(dx=pl.col("corr_dx") + pl.col("res_dx"), dy=pl.col("corr_dy") + pl.col("res_red"))
    )


def fit_total(geo: Geometry, tab: pl.DataFrame, order: int):
    """Fit the focal-plane polynomial to total shifts ``dx``, ``dy``; return dX, dY and the scatters."""
    fx = tab.filter(pl.col("dx").is_finite())
    fy = tab.filter(pl.col("dy").is_finite())
    dX, _, sx, _ = pc.fit_focal_plane(
        fx["xi"], fx["eta"], fx["dx"], -1.0, geo.plate, order=order, shape=geo.shape
    )
    dY, _, sy, _ = pc.fit_focal_plane(
        fy["xi"], fy["eta"], fy["dy"], +1.0, geo.plate, order=order, shape=geo.shape
    )
    return dX, dY, sx, sy


def leave_one_detector_out(geo: Geometry, tab: pl.DataFrame, order: int) -> tuple[float, float]:
    """Return the NMAD (dx, dy) of total shifts predicted for each detector from the other detectors."""
    rx, ry = [], []
    for sca in tab["sca"].unique().sort().to_list():
        lX, lY, _, _ = fit_total(geo, tab.filter(pl.col("sca") != sca), order)
        g = tab.filter(pl.col("sca") == sca)
        px, py = geo.shifts(lX, lY, sca, g["x"].to_numpy(), g["y"].to_numpy())
        rx.append(g["dx"].to_numpy() - px)
        ry.append(g["dy"].to_numpy() - py)
    return _nmad(np.concatenate(rx)), _nmad(np.concatenate(ry))


def main() -> None:
    """Run the registrations, fit the focal-plane correction and write the products."""
    catalogue = load_catalogue("edfn", columns=CATALOGUE_COLUMNS, lazy=True)
    full_files = {s: L2 / f"{FULL_EXPOSURE}_0001_wfi{s:02d}_prism_cal.asdf" for s in range(1, 19)}
    repeat_files = [L2 / f"{e}_0001_wfi01_prism_cal.asdf" for e in REPEATS]
    missing = [f.name for f in [*full_files.values(), *repeat_files] if not f.exists()]
    if missing:
        sys.exit(f"missing inputs (run scripts/fetch_mast_1042.py): {missing}")
    geo = Geometry()
    base_sha = hashlib.sha256(geo.base.read_bytes()).hexdigest()

    # pass 1: every detector from model-free start planes
    tabs = {}
    for sca, path in full_files.items():
        t0 = time.time()
        try:
            tabs[sca] = register_file(path, catalogue)
            t = tabs[sca]
            print(
                f"  pass 1 SCA{sca:02d}: {t.height} stars, scatter {t['dx_scatter'][0]:.2f} / "
                f"{t['dy_scatter'][0]:.2f} px, ok={t['ok'][0]} ({time.time() - t0:.0f} s)"
            )
        except ValueError as err:
            print(f"  pass 1 SCA{sca:02d}: {err}")
    full = with_fpa(geo, pl.concat(list(tabs.values()), how="vertical"))

    # pass 2: failed detectors, started from the focal-plane fit to the others
    dX, dY, _, _ = fit(geo, full, COARSE_ORDER)
    for sca, path in full_files.items():
        if sca in tabs and bool(tabs[sca]["ok"][0]):
            continue
        tabs[sca] = register_file(path, catalogue, start=geo.planes(dX, dY, sca))
        t = tabs[sca]
        print(
            f"  pass 2 SCA{sca:02d}: {t.height} stars, scatter {t['dx_scatter'][0]:.2f} / "
            f"{t['dy_scatter'][0]:.2f} px, ok={t['ok'][0]}"
        )
    full = with_fpa(geo, pl.concat([tabs[s] for s in sorted(tabs)], how="vertical"))

    # stage 1 fit (coarse): per-star shifts from register_traces, limited by its search windows
    for n in COARSE_ORDERS:
        print(
            f"stage 1, order {n}: scatter dx {fit(geo, full, n)[2]:.2f} px, dy {fit(geo, full, n)[3]:.2f} px"
        )
    dX1, dY1, sx1, sy1 = fit(geo, full, COARSE_ORDER)

    # repeat exposures of SCA 1, started from the stage-1 fit
    reps = []
    for path in repeat_files:
        t = register_file(path, catalogue, start=geo.planes(dX1, dY1, 1))
        print(f"  repeat {path.name.split('_')[0]}: {t.height} stars, ok={t['ok'][0]}")
        reps.append(t)
    coarse = with_fpa(geo, pl.concat([full.drop("xi", "eta"), *reps], how="vertical"))
    OUT.mkdir(parents=True, exist_ok=True)
    coarse.sort("exposure", "sca", "id").write_parquet(OUT / "prism_registration_1042.parquet")
    valid = tuple(sorted(int(s) for s in full.filter(pl.col("ok"))["sca"].unique().to_list()))
    stage1 = pc.FocalPlaneCorrection(
        geo.base.name, base_sha, "1", valid, COARSE_ORDER, dX1, dY1, {}, {"stage": "1 (coarse), intermediate"}
    )
    STAGE1.mkdir(parents=True, exist_ok=True)
    stage1_model = stage1.write_model(
        geo.base, STAGE1 / (geo.base.name.removesuffix(".yaml") + "_stage1.yaml")
    )

    # stage 2: sub-pixel residuals against the stage-1 model; total shifts relative to the ground model
    files = [*full_files.values(), *repeat_files]
    res1 = pl.concat([measure_file(f, catalogue, stage1_model, geo, stage1) for f in files], how="vertical")
    sub = res1.filter((pl.col("exposure") == FULL_EXPOSURE) & pl.col("sca").is_in(valid))
    cv = {}
    for n in CV_ORDERS:
        cv[n] = leave_one_detector_out(geo, sub, n)
        print(f"stage 2, order {n}: leave-one-detector-out NMAD dx {cv[n][0]:.3f} px, dy {cv[n][1]:.3f} px")
    best = (min(v[0] for v in cv.values()), min(v[1] for v in cv.values()))
    order = min(n for n, v in cv.items() if v[0] <= best[0] + CV_TOLERANCE and v[1] <= best[1] + CV_TOLERANCE)
    dX, dY, sx, sy = fit_total(geo, sub, order)
    print(f"chosen order {order}: scatter about the fit dx {sx:.3f} px, dy {sy:.3f} px")
    corr = pc.FocalPlaneCorrection(geo.base.name, base_sha, "1", valid, order, dX, dY, {}, {})
    model = corr.write_model(geo.base, OUT / (geo.base.name.removesuffix(".yaml") + "_fpacorr.yaml"))

    # final check: sub-pixel residuals against the final model, with leave-one-detector-out predictions
    res = pl.concat([measure_file(f, catalogue, model, geo, corr) for f in files], how="vertical")
    loo_dx = np.full(res.height, np.nan)
    loo_dy = np.full(res.height, np.nan)
    in_fit = ((res["exposure"] == FULL_EXPOSURE) & res["sca"].is_in(valid)).to_numpy()
    for sca in valid:
        lX, lY, _, _ = fit_total(geo, sub.filter(pl.col("sca") != sca), order)
        sel = in_fit & (res["sca"] == sca).to_numpy()
        loo_dx[sel], loo_dy[sel] = geo.shifts(lX, lY, sca, res["x"].to_numpy()[sel], res["y"].to_numpy()[sel])
    res = res.with_columns(loo_dx=pl.Series(loo_dx), loo_dy=pl.Series(loo_dy))
    res.sort("exposure", "sca", "id").write_parquet(OUT / "prism_residuals_1042.parquet")

    per_sca = {}
    for sca in sorted(tabs):
        g = coarse.filter((pl.col("exposure") == FULL_EXPOSURE) & (pl.col("sca") == sca))
        r = res.filter((pl.col("exposure") == FULL_EXPOSURE) & (pl.col("sca") == sca))
        per_sca[int(sca)] = {
            "n_stars": int(g.height),
            "passed_quality_cut": bool(g["ok"][0]),
            "start": str(g["start_method"][0]),
            "coarse_plane_scatter_pix": {
                "dx": round(float(g["dx_scatter"][0]), 3),
                "dy": round(float(g["dy_scatter"][0]), 3),
            },
            "residual_to_final_model_pix": {
                "dx_median": round(float(r["res_dx"].median()), 3),
                "dx_nmad": round(_nmad(r["res_dx"].to_numpy()), 3),
                "dy_median": round(float(r["res_red"].median()), 3),
                "dy_nmad": round(_nmad(r["res_red"].to_numpy()), 3),
            },
        }
    provenance = {
        "exposure": f"{FULL_EXPOSURE} (all 18 detectors), program 1042",
        "catalogue": f"roman-comm-cat {CATALOGUE_VERSION} edfn (positions, F146 magnitudes)",
        "stars": "is_star, not saturated, F146 < 20.5, no source brighter than F146 + 2.5 within 12 px "
        "across / 260 px along the dispersion",
        "method": "stage 1: per-star shifts from roman_hack.prism.register_traces started from model-free "
        "planes (roman_hack.prism.start_planes) or, for detectors failing the quality cut "
        f"(plane scatter < {MAX_SCATTER[0]} px across, < {MAX_SCATTER[1]} px along), from the focal-plane "
        f"fit to the others; focal-plane polynomial of order {COARSE_ORDER}. Stage 2: sub-pixel residuals "
        "against the stage-1 model (Gaussian fit to the pooled cross-dispersion profile over 0.85-1.7 um; "
        "red sensitivity cut-off with 3-point centroid refinement), added to the stage-1 shifts; "
        "polynomial of total order "
        f"{order} in (xfpa, yfpa) fitted with 3-sigma clipping; order = lowest whose "
        f"leave-one-detector-out NMAD is within {CV_TOLERANCE} px of the best in both axes",
        "order_selection_leave_one_detector_out_nmad_pix": {
            int(n): {"dx": round(v[0], 3), "dy": round(v[1], 3)} for n, v in cv.items()
        },
        "residual_scatter_pix": {"dx": round(sx, 3), "dy": round(sy, 3)},
        "code": f"scripts/build_prism_correction_fpa.py; trace model via {ROMAN_DISPERSER}",
    }
    corr = dataclasses.replace(corr, per_sca=per_sca, provenance=provenance)
    record = corr.write(OUT / "prism_trace_correction_fpa.yaml")
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for product in (record, model):
        shutil.copyfile(product, DOWNLOADS / product.name)
    print(f"wrote {record.relative_to(PROJECT_ROOT)}, {model.relative_to(PROJECT_ROOT)} and the star tables")

    # validation: the final model, read back through roman_disperser, registered with default windows
    rows = []
    for sca, path in full_files.items():
        exposure = rdm.open(str(path))
        image, _ = prism.prepare_image(exposure.data, exposure.dq)
        sources = prism.project_catalogue(catalogue, exposure.meta.wcs).with_columns(
            m146=flux_to_abmag(pl.col("flux_nat_tot_0p5_F146")), mtot=flux_to_abmag(pl.col("flux_tot_F146"))
        )
        stars = prism.isolated_stars(sources)
        trace = prism.PrismTrace.from_model(sca=sca, model_file=model)
        _, lam_red = prism.sensitivity_edges(*prism.load_sensitivity(sca))
        r = prism.register_traces(image, trace, stars["x"].to_numpy(), stars["y"].to_numpy(), lam_red)
        rows.append(
            {
                "sca": sca,
                "n_stars": stars.height,
                "dx_plane": r.dx_plane.tolist(),
                "dy_plane": r.dy_plane.tolist(),
                "dx_scatter": r.dx_scatter,
                "dy_scatter": r.dy_scatter,
            }
        )
    pl.DataFrame(rows).write_parquet(OUT / "prism_registration_1042_validation.parquet")


if __name__ == "__main__":
    main()
