# Roman hack day 2026 (MPIA)

/// admonition | BLUF / TL;DR
    type: abstract

Notes and notebooks from the MPIA Roman hack day (14 to 16 December 2026), exploring the public Roman WFI
commissioning data that STScI released on 8 December 2026: the roman-comm-cat v0.1 source catalogues and the
program 1042 prism exposures of EDF-N. **Start with the [results recap](recap.md)**: what we found, the key
figures, the files to download and the open questions, with links to every analysis page. For the instrument,
see the [WFI overview](roman_wfi.md); for the data, the [catalogue](datasets/roman_comm_cat.md) and
[prism exposure](datasets/mast_l2_prism_1042.md) pages.
///

**Terms for new readers.** Roman's Wide Field Instrument (WFI) is its wide-field camera and spectrograph.
Commissioning observations are the early on-sky checks made before science operations begin. The prism gives
low-resolution slitless spectroscopy: with no slit to isolate sources, each source's sky position sets where
its wavelengths fall on the detector. EDF-N is the Euclid Deep Field North. A Level 2 exposure is one calibrated
exposure from the Roman pipeline. The pages linked above give details.

## Conventions

- One page per data source under *Datasets*; every page opens with a BLUF and states its inputs and units.
- Fluxes in nJy, AB magnitude $m = 31.4 - 2.5\log_{10}(f/\mathrm{nJy})$, coordinates ICRS in degrees.
  AB zero point 3631 Jy ([Oke & Gunn 1983](https://doi.org/10.1086/160817)), hence 31.4 in nJy; a source
  with flat $f_\nu$ has zero AB colours.
- Prism wavelengths are in µm (see [WFI overview](roman_wfi.md) and [prism, program 1042](datasets/mast_l2_prism_1042.md)).

## Data sources

![Public Roman data products and how this project uses them](images/data_sources.svg)

Read the diagram as a map from public inputs to analysis pages: the source catalogues supply positions and
photometry, and the Level 2 prism exposures supply the spectra.

*Figure source: `scripts/build_figures.py`.*

| source | content | page |
|---|---|---|
| [roman-comm-cat v0.1](https://s3.nexus.mpcdf.mpg.de/roman-commissioning/catalogues/v0.1/index.html) | multi-band catalogues of A3128, COSMOS, EDF-N, EDF-S, PFAC | [roman-comm-cat v0.1](datasets/roman_comm_cat.md) |
| MAST Level 2 exposures | calibrated single exposures, imaging and prism | [prism, program 1042](datasets/mast_l2_prism_1042.md) |

## How to use this repository

Start with the [results recap](recap.md), then open the analysis page that answers your question. Analysis
pages are marimo notebooks under `docs/analysis/`; two more notebooks sit in `notebooks/`. Shared code lives in
the `roman_hack` package under `src/roman_hack/`, with its API reference in the *API Reference* section. We keep
cached data in `data/` at the repository root, which is not versioned, and check the files against published
SHA-256 sums. The `uv` commands for editing notebooks and building the site are recorded in the comments of
`pyproject.toml` and in `AGENTS.md`.

## Related tools

- [roman_disperser](https://github.com/roman-grs-pit/roman_disperser) (JAX fork: [ivastar/roman_disperser](https://github.com/ivastar/roman_disperser)): grism and prism dispersion model for the prism trace model and sensitivity curves through `roman_hack.prism`.
- [GDPS optical model](https://github.com/RomanSpaceTelescope/GDPS_optical_model/tree/main): new optical model for the Grism/Prism Data Processing System. Reference only: its in-flight model covers the grism, while our spectra use the ground prism model.
- [roman-wfi-grizli](https://github.com/tHarvey303/roman-wfi-grizli): grizli adapted to Roman WFI. Comparison and next-step reference for prism registration.
- [Pixel Clarity](https://www.clarityorbital.com/pixel-clarity/python/index.html): Python tooling. Reference only; we do not use it in the analyses here.

## References

- Oke, J. B. & Gunn, J. E. 1983, ApJ 266, 713, secondary standard stars for absolute spectrophotometry (AB
  system) ([doi.org](https://doi.org/10.1086/160817))
