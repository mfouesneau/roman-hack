r"""Time-dependent prism sensitivity (version 2 of the empirical calibration of program 1042).

One model gives the sensitivity of detector $d$ at time $t$:

$$S_d(\lambda, t) = G\,K_0(\lambda)\,S_\mathrm{pre}(\lambda)\,F_d(\lambda, t),$$

- $S_\mathrm{pre}$: the pre-flight sensitivity of the detector (``roman_disperser_data``, release
  ``sensitivities-prism-v1``), in (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹) = e⁻ cm² erg⁻¹;
- $K_0$: the shape correction, common to all detectors, mean 1 over 1.0 to 1.6 µm, fitted jointly with the
  ripple (each training spectrum divided by the ripple of its detector and date);
- $F_d$: the ripple caused by ice on the detector, $R/\langle R\rangle_{1.0-1.6\,\mu m}$ with
  $R = 1 + A_d(t)\cos(2\pi D/\lambda + \phi_d(t))$ (`roman_hack.calibration.RippleModel`);
- $G$: a grey factor tying the flux scale to the catalogue F146 magnitudes.

The time-averaged sensitivity of a detector is the same model averaged over the exposures of program 1042,
$\bar F_d = \langle F_d(\lambda, t_k)\rangle_k$, so the two versions agree by construction. An extraction with
a ±3-pixel box also divides by the aperture fraction $A_d(\lambda)$ (light within ±3 of ±10 pixels).

Everything is read from one YAML file, ``prism_sensitivity_1042_v2.yaml``
(``scripts/build_prism_sensitivity_v2.py``). Needs numpy, astropy and pyyaml.

Examples
--------
>>> from roman_hack.sensitivity import PrismSensitivity
>>> model = PrismSensitivity.read("prism_sensitivity_1042_v2.yaml")  # doctest: +SKIP
>>> flux_cal = model.apply(wavelength_um, flux, sca=7, mjd=61350.1)  # doctest: +SKIP
>>> model.write_disperser_dir("sens_61350", mjd=61350.1)  # doctest: +SKIP

"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from roman_hack.calibration import NORM_BAND, RippleModel

SENSITIVITY_MAP = "sensitivity_map.yaml"  # index read by roman_disperser.pipeline.load_sensitivities
FORMAT_VERSION = 2


@dataclass
class PrismSensitivity:
    r"""Time-dependent prism sensitivity model (version 2).

    Attributes
    ----------
    wavelength : numpy.ndarray
        Grid of the curves, µm.
    shape : numpy.ndarray
        $K_0(\lambda)$ on ``wavelength`` (dimensionless, mean 1 over 1.0 to 1.6 µm; NaN where not measured).
    shape_sigma : numpy.ndarray
        Statistical uncertainty of $K_0$ (dimensionless).
    aperture : dict of int to numpy.ndarray
        $A_d(\lambda)$ on ``wavelength`` for each detector.
    grey : float
        $G$ (dimensionless).
    ripple : RippleModel
        $F_d(\lambda, t)$.
    epochs : numpy.ndarray
        MJD (days) of the exposures over which the time average is taken.
    residual : dict of int to tuple of float
        Departure the ripple model leaves on each detector (rms, dimensionless), before and after the first
        removal of the ice: ``{sca: (segment 0, segment 1)}``.
    provenance : dict
        Inputs, fit and validation numbers.

    """

    wavelength: np.ndarray
    shape: np.ndarray
    shape_sigma: np.ndarray
    aperture: dict[int, np.ndarray]
    grey: float
    ripple: RippleModel
    epochs: np.ndarray
    residual: dict[int, tuple[float, float]] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ the model
    def ripple_factor(self, wavelength, sca: int, mjd: float | None = None) -> np.ndarray:
        r"""Ripple factor $F_d(\lambda, t)$, or its average $\bar F_d$ over ``epochs`` when ``mjd`` is None.

        Parameters
        ----------
        wavelength : array_like
            Wavelength, µm.
        sca : int
            Detector, 1 to 18.
        mjd : float, optional
            Time (MJD, days). None: the time average over the exposures of program 1042.

        Returns
        -------
        numpy.ndarray
            Dimensionless factor.

        """
        w = np.asarray(wavelength, dtype=float)
        if mjd is not None:
            return self.ripple.factor(w, mjd, sca)
        return np.mean([self.ripple.factor(w, t, sca) for t in self.epochs], axis=0)

    def factor(
        self,
        wavelength,
        sca: int,
        mjd: float | None = None,
        aperture: bool = True,
        grey: bool = True,
    ) -> np.ndarray:
        r"""Correction of a flux extracted with the pre-flight sensitivity: $A_d\,K_0\,F_d\,G$.

        Divide the extracted flux by it (`apply`). NaN outside the wavelength grid.

        Parameters
        ----------
        wavelength : array_like
            Wavelength, µm.
        sca : int
            Detector.
        mjd : float, optional
            Time of the exposure (MJD). None: the time-averaged sensitivity.
        aperture : bool, optional
            Include $A_d$ (for a ±3-pixel box extraction; leave out for the light within ±10 pixels).
        grey : bool, optional
            Include $G$.

        Returns
        -------
        numpy.ndarray
            Dimensionless factor.

        """
        w = np.asarray(wavelength, dtype=float)
        nan = {"left": np.nan, "right": np.nan}
        f = np.interp(w, self.wavelength, self.shape, **nan) * self.ripple_factor(w, sca, mjd)
        if aperture:
            f = f * np.interp(w, self.wavelength, self.aperture[sca], **nan)
        return f * self.grey if grey else f

    def apply(self, wavelength, flux, sca: int, mjd: float | None = None, **terms) -> np.ndarray:
        """Calibrated flux: ``flux`` divided by `factor` (same unit as ``flux``).

        Parameters
        ----------
        wavelength : array_like
            Wavelength, µm.
        flux : array_like
            Flux extracted with the pre-flight sensitivity (any flux-density unit).
        sca : int
            Detector.
        mjd : float, optional
            Time of the exposure (MJD). None: the time-averaged sensitivity.
        **terms
            ``aperture`` and ``grey`` switches of `factor`.

        Returns
        -------
        numpy.ndarray

        """
        return np.asarray(flux, dtype=float) / self.factor(wavelength, sca, mjd, **terms)

    def curve(
        self, sca: int, mjd: float | None = None, preflight: tuple[np.ndarray, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Sensitivity $S_d(\lambda, t)$ on the pre-flight grid, and its uncertainty.

        Outside the measured range of $K_0$ the shape is held at its edge value and the uncertainty includes
        the whole correction $|K_{0,\mathrm{edge}} - 1|$. The uncertainty combines the statistical error of
        $K_0$ with, for a date, the departure the ripple model leaves on the detector (``residual``), and for
        the time average, the scatter of the ripple between the exposures.

        Parameters
        ----------
        sca : int
            Detector.
        mjd : float, optional
            Time (MJD). None: the time-averaged sensitivity.
        preflight : tuple of numpy.ndarray, optional
            ``(wavelength µm, sensitivity)`` of the pre-flight curve; read with
            `roman_hack.disperser_data.load_sensitivity` (downloaded on first use) if not given.

        Returns
        -------
        wavelength : numpy.ndarray
            µm.
        sensitivity : numpy.ndarray
            Same unit as the pre-flight curve, (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹).
        error : numpy.ndarray
            1σ uncertainty, same unit.

        """
        if preflight is None:
            from roman_hack.disperser_data import load_sensitivity

            preflight = load_sensitivity(sca, normalise=False)
        w, s = (np.asarray(v, dtype=float) for v in preflight)
        ok = np.isfinite(self.shape)
        kw, kv, ks = self.wavelength[ok], self.shape[ok], self.shape_sigma[ok]
        k = np.interp(w, kw, kv)
        measured = (w >= kw[0]) & (w <= kw[-1])
        f = self.ripple_factor(w, sca, mjd)
        if mjd is None:
            spread = np.std([self.ripple.factor(w, t, sca) for t in self.epochs], axis=0) / f
        else:
            spread = np.full(w.shape, self.residual.get(sca, (0.0, 0.0))[self.ripple.segment(mjd) > 0])
        sigma = np.hypot(np.interp(w, kw, ks), spread)
        sigma = np.where(measured, sigma, np.hypot(sigma, k - 1.0))
        sens = self.grey * k * f * s
        return w, sens, self.grey * f * sigma * np.abs(s)

    # ------------------------------------------------------------------ files
    def write_disperser_dir(
        self, dest: Path | str, mjd: float | None = None, scas=range(1, 19), preflight=None
    ) -> Path:
        """Write a sensitivity folder that ``roman_disperser`` reads directly.

        One FITS table per detector (``WAVELENGTH`` in Å, ``SENSITIVITY`` and ``ERROR`` in
        (e⁻ s⁻¹ Å⁻¹) / (erg s⁻¹ cm⁻² Å⁻¹)), the layout of the pre-flight files, and the index
        ``sensitivity_map.yaml``. Pass the folder as ``sensitivity_dir`` to
        ``roman_disperser.pipeline.resolve_paths`` or ``load_sensitivities``.

        Parameters
        ----------
        dest : pathlib.Path or str
            Folder to create (its existing files of the same names are overwritten).
        mjd : float, optional
            Date (MJD). None: the time-averaged sensitivity.
        scas : iterable of int, optional
            Detectors to write.
        preflight : callable, optional
            ``preflight(sca) -> (wavelength µm, sensitivity)``; by default
            `roman_hack.disperser_data.load_sensitivity`.

        Returns
        -------
        pathlib.Path
            The folder.

        """
        import yaml
        from astropy.io import fits

        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        tag = "mean" if mjd is None else f"mjd{mjd:.3f}"
        index = {}
        for sca in scas:
            pre = preflight(sca) if preflight is not None else None
            w, s, e = self.curve(sca, mjd, pre)
            amp, phase, kind = (
                (np.nan, np.nan, "time-averaged") if mjd is None else self.ripple.parameters(mjd, sca)
            )
            head = fits.Header()
            head["SCA"] = (sca, "detector")
            head["ORIGIN"] = ("roman_hack prism sensitivity v2", "program 1042, EDF-N")
            head["MODELVER"] = (FORMAT_VERSION, "version of the sensitivity model")
            head["MJD"] = (-1.0 if mjd is None else round(float(mjd), 5), "date; -1: time-averaged")
            head["GREY"] = (round(self.grey, 5), "grey factor G")
            head["RIPMODEL"] = (kind, "ripple: per-detector, common or time-averaged")
            if mjd is not None:
                head["RIPAMP"] = (round(float(amp), 5), "ripple amplitude A")
                head["RIPPHASE"] = (round(float(phase), 4), "ripple phase phi (rad)")
            head["COMMENT"] = "SENSITIVITY = G * K0(lambda) * S_preflight(lambda) * F_d(lambda, t)"
            table = fits.BinTableHDU.from_columns(
                [
                    fits.Column("WAVELENGTH", "E", unit="Angstrom", array=(w * 1e4).astype(np.float32)),
                    fits.Column(
                        "SENSITIVITY", "E", unit="e/s/(erg/s/cm2/Angstrom)", array=s.astype(np.float32)
                    ),
                    fits.Column("ERROR", "E", unit="e/s/(erg/s/cm2/Angstrom)", array=e.astype(np.float32)),
                ]
            )
            name = f"SCA{sca}_prism_sens_v2_{tag}.fits"
            fits.HDUList([fits.PrimaryHDU(header=head), table]).writeto(dest / name, overwrite=True)
            index[f"SCA{sca}"] = {"1": name}
        header = (
            "# Prism sensitivity file mapping (roman_hack, model version 2, program 1042).\n"
            f"# {'Time-averaged over program 1042.' if mjd is None else f'Date: MJD {mjd:.5f}.'}\n"
            "# Maps each SCA to a sensitivity FITS file, relative to this directory.\n"
        )
        (dest / SENSITIVITY_MAP).write_text(header + yaml.safe_dump(index, sort_keys=False))
        return dest

    def write(self, path: Path | str, blocks: list[str] | None = None) -> None:
        """Write the model as YAML (read back with `read`).

        Parameters
        ----------
        path : pathlib.Path or str
            Output file.
        blocks : list of str, optional
            Names of the ripple's observing blocks.

        """
        import yaml

        def floats(a, nd=6):
            return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, dtype=float)]

        payload = {
            "prism_sensitivity_model": {
                "version": FORMAT_VERSION,
                "description": (
                    "S_d(lambda, t) = G K0(lambda) S_preflight(lambda) F_d(lambda, t); "
                    "time average = mean of F_d over epochs_mjd. Divide a flux extracted with the "
                    "pre-flight sensitivity in a +-3 px box by A_d K0 F_d G "
                    "(roman_hack.sensitivity.PrismSensitivity)."
                ),
                "wavelength_um": floats(self.wavelength),
                "shape_K0": floats(self.shape),
                "shape_K0_sigma": floats(self.shape_sigma),
                "aperture_A": {int(k): floats(a) for k, a in sorted(self.aperture.items())},
                "grey_G": round(float(self.grey), 6),
                "epochs_mjd": floats(self.epochs, 5),
                "residual_rms": {
                    int(k): [round(float(x), 5) for x in v] for k, v in sorted(self.residual.items())
                },
                "provenance": self.provenance,
            },
            "prism_sensitivity_ripple": self.ripple.to_record(blocks),
        }
        Path(path).write_text(yaml.safe_dump(payload, sort_keys=False))

    @classmethod
    def read(cls, path: Path | str) -> PrismSensitivity:
        """Read a model written by `write`.

        Parameters
        ----------
        path : pathlib.Path or str
            ``prism_sensitivity_1042_v2.yaml``.

        Returns
        -------
        PrismSensitivity

        """
        import yaml

        doc = yaml.safe_load(Path(path).read_text())
        m = doc["prism_sensitivity_model"]

        def arr(v):
            return np.array([np.nan if x is None else x for x in v], dtype=float)

        return cls(
            wavelength=arr(m["wavelength_um"]),
            shape=arr(m["shape_K0"]),
            shape_sigma=arr(m["shape_K0_sigma"]),
            aperture={int(k): arr(v) for k, v in m["aperture_A"].items()},
            grey=float(m["grey_G"]),
            ripple=RippleModel.from_record(doc["prism_sensitivity_ripple"]),
            epochs=arr(m["epochs_mjd"]),
            residual={int(k): (float(v[0]), float(v[1])) for k, v in m.get("residual_rms", {}).items()},
            provenance=m.get("provenance", {}),
        )


__all__ = ["NORM_BAND", "PrismSensitivity", "SENSITIVITY_MAP"]
