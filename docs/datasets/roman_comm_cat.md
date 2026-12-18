# roman-comm-cat v0.1: Roman WFI commissioning source catalogues

/// admonition | BLUF / TL;DR
    type: abstract

Five multi-band source catalogues (Parquet, 1.79 GB in total, about 5.2 million
sources) built by Tom Harvey (MPIA) from the Roman WFI commissioning data that STScI released on
8 December 2026. They give total and aperture fluxes in nJy for the 2 to 6 Roman bands in each field,
plus ground-based bands in COSMOS and EDF-N, flags and eazy-py photo-z
([Brammer et al. 2008](https://doi.org/10.1086/591786)). They are **not an official STScI
product**. Start any selection from `use_phot` and `use_<band>`, and read [Known problems](#known-problems)
before using them for science.
///

- Source: <https://s3.nexus.mpcdf.mpg.de/roman-commissioning/catalogues/v0.1/index.html>
- Upstream README (authoritative): `README.md` in the same folder; cached at `data/roman-comm-cat/v0.1/README.md`.
- Licence: CC BY 4.0 (external-band columns also carry the surveys' acknowledgement requirements).
- Analysis: [COSMOS first look](roman_comm_cat_cosmos.md) (notebook `docs/datasets/roman_comm_cat_cosmos.py`).

## Notation and units

| symbol / column | meaning | unit |
|---|---|---|
| `<b>` | Roman band: F062, F087, F106, F129, F146, F158, F184, F213 (name = central wavelength in 10 nm) | |
| `<e>` | external band, e.g. `hsc_g`, `megacam_u`, `vista_ks` (COSMOS, EDF-N only) | |
| `flux_*`, `err_*` | **observed** flux and 1σ error, *not* corrected for Galactic extinction | nJy |
| AB magnitude | $m_\mathrm{AB} = 31.4 - 2.5\log_{10}(f/\mathrm{nJy})$, zero point 3631 Jy ([Oke & Gunn 1983](https://doi.org/10.1086/160817)) | mag |
| `ra`, `dec` | ICRS, detection centroid, tied to Gaia DR3 ([Gaia Collaboration: Vallenari et al. 2023](https://doi.org/10.1051/0004-6361/202243940)) | deg (float64) |
| `ebv_sf11` | $E(B-V)$ at the source, SFD98 ([Schlegel, Finkbeiner & Davis 1998](https://doi.org/10.1086/305772)) × 0.86 ([Schlafly & Finkbeiner 2011](https://doi.org/10.1088/0004-637X/737/2/103)) | mag |
| NMAD | normalised median absolute deviation, $1.4826\times$ the median of $\lvert x - \mathrm{median}(x)\rvert$: equal to σ for a Gaussian, insensitive to outliers | as $x$ |
| `A_<b>` | *estimated* Galactic extinction in band $b$, given on the side and **not applied** to any flux; see [Galactic extinction](#galactic-extinction) | mag |

All other floats are float32.

## Access

```text
<base>/<field>/<field>_roman_comm_cat_v0.1.parquet   catalogue, one row per source
<base>/<field>/<field>_columns.csv                   column, unit, dtype, description
<base>/MANIFEST.tsv                                  path, size, SHA-256
<base>/coadd_urls.txt                                795 co-add ASDF tiles (3.5 TB, Globus HTTPS)
base = https://s3.nexus.mpcdf.mpg.de/roman-commissioning/catalogues/v0.1
```

Plain HTTPS, no authentication. We cache under `data/roman-comm-cat/v0.1/<field>/` and check SHA-256
against `MANIFEST.tsv`. Polars reads the files directly (`pl.read_parquet` / `pl.scan_parquet`);
`astropy.table.Table.read` also picks up units and descriptions from the Parquet metadata.

## Fields

| field | target | programs | Roman bands | external | median exp./band | area deg² | sources | PSF-matched to |
|---|---|---|---|---|---|---|---|---|
| a3128_1061 | Abell 3128 | 1061 | F062 F106 F146 F158 F213 | none | 24 (F062), 12 | 0.49 | 511,536 | F213 |
| cosmos_1049 | COSMOS | 1049 | F062 F158 | CFHT u u*, HSC grizy, UltraVISTA YJHKs | 6 | 0.79 | 283,635 | F158 |
| edfn | Euclid Deep Field N | 1042, 1043 | F062 F146 F184 | CFHT u, HSC grizy | 5 | 1.43 | 473,746 | F184 |
| edfs_1062 | Euclid Deep Field S | 1062 | F062 F087 F106 F129 F158 F184 | none | 6 | 0.73 | 1,085,141 | F184 |
| pfac_1084 | PFAC deep field | 1084, 1088 | F087 F106 F129 F158 F184 | none | 3 to 13 | 2.15 | 2,820,662 | F184 (F158) |

External surveys: COSMOS ([Scoville et al. 2007](https://doi.org/10.1086/516585)) with UltraVISTA
([McCracken et al. 2012](https://doi.org/10.1051/0004-6361/201219507)) on the VISTA telescope
([Sutherland et al. 2015](https://doi.org/10.1051/0004-6361/201424973)) and the Hyper Suprime-Cam
Subaru Strategic Program ([Aihara et al. 2018](https://doi.org/10.1093/pasj/psx066));
[Euclid Collaboration: Mellier et al. (2025)](https://doi.org/10.1051/0004-6361/202450810) describe the Euclid Deep Fields.
"PSF-matched to" names the band whose point-spread function (PSF) the other bands' images are degraded to
before aperture photometry, so that a fixed aperture collects the same fraction of a source's light in
every band.

5σ point-source depths (0.5″ native aperture / encircled energy, AB) range from 25.2 (EDF-N F184) to
27.9 (A3128 F062); COSMOS is the shallowest field (F062 25.8, F158 25.3). The depth is the magnitude of
a point source measured at S/N = 5 in a 0.5″ aperture, scaled to its total flux with the fraction of the
PSF that the aperture encloses (encircled energy). Extended galaxies spread their light over more pixels,
and so more noise, and reach S/N = 5 at brighter magnitudes. Depth varies with `nexp_<b>`: for
background-limited data the noise falls about as $1/\sqrt{N}$ with the number $N$ of exposures, so the 5σ
depth gains $1.25\log_{10}N$ mag.

## How the catalogues were made (summary)

![How roman-comm-cat v0.1 was built](./../images/comm_cat_pipeline.svg)

*Figure source: `scripts/build_figures.py`.*

The pipeline detects sources in two passes (`det_mode`): a "cold" pass with little deblending keeps bright
galaxies whole, and a "hot" pass with strong deblending finds faint sources and splits close neighbours.
The GEMS survey ([Rix et al. 2004](https://doi.org/10.1086/420885)), for example, used such cold/hot detection.
Total fluxes start from an elliptical aperture scaled to the Kron radius, the first moment of the light
profile ([Kron 1980](https://doi.org/10.1086/190669);
[Bertin & Arnouts 1996](https://doi.org/10.1051/aas:1996164)), which holds most of a galaxy's light.
`tot_corr` is the aperture correction: the factor that adds the light of a point source that falls outside
that aperture, computed from the PSF model. Because it is PSF-based, it does not recover a galaxy's own
light in extended wings beyond the aperture, so galaxy totals are biased low (see
[Known problems](#known-problems)).

Colours should come from the PSF-matched apertures (`flux_aper_0p5_<b>`, `flux_aper_1_<b>`), since
`tot_corr` is the same in every band. For stars and unresolved sources use the native point-source total
`flux_nat_tot_0p5_<b>`.

## Columns (main groups)

- Per source: `id`, `ra`, `dec`, `tile_id`, `det_mode` (cold/hot); flags `flags` + booleans
  (`flag_edge`, `flag_lowexp`, `flag_star_halo`, `flag_star_spike`, `flag_artefact`, `flag_saturated`,
  `flag_sharp`, `flag_bkg`, `flag_blend`), `use_phot`, `group_size`; stars `is_star`, `star_bits`,
  `conc_ref`; shape `flux_radius_50_K`, `kron_a`, `kron_b`, `det_theta`; `use_aper`, `use_circle`,
  `tot_corr`; `n_bands`, `nexp_det`, `ebv_sf11`.
- Per Roman band: `flux_tot_<b>`, `err_tot_<b>`, `flux_aper_{0p5,1}_<b>`, `err_aper_{0p5,1}_<b>`,
  `flux_nat_tot_0p5_<b>`, `err_nat_0p5_<b>` (raw-aperture error: divide by `ee_nat_0p5` from the file
  metadata), `A_<b>`, `nexp_<b>`, `flags_<b>`, `use_<b>`.
- Per external band: `flux_tot_<e>`, `err_tot_<e>`, `flux_pstot_<e>`, `err_pstot_<e>`, `tot_method_<e>`,
  `covfrac_<e>`, `blend_ext_<e>`.
- Photo-z: `pz_fitted`, `pz_z_phot`, `pz_z_phot_chi2`, percentiles `pz_z_p{2p5,16,50,84,97p5}`,
  `pz_nusefilt`, `pz_n_bands`, `pz_z_lowz`, `pz_z_highz`, `pz_delta_chi2_lowz`, `pz_p_z_gt_{4,6}`.

The full per-field list is in `<field>_columns.csv` (105 to 146 columns).

### Source flag bits (`flags`)

| bit | name | excludes from `use_phot` | meaning |
|---|---|---|---|
| 1 | edge | yes | within 0.5″ of the detection-coverage edge |
| 2 | lowexp | no | < 2 exposures at the centre in a detection band |
| 4 | star_halo | yes | in a Gaia bright-star halo mask |
| 8 | star_spike | yes | in a diffraction-spike mask |
| 16 | badpix | yes | aperture pixels not covered by any detection band |
| 32 | blend | no | hot detections inside the cold segment, or neighbour within one Kron radius |
| 64 | artefact | yes | near a small coverage hole |
| 128 | bkg | no | local background off by > 5 NMAD |
| 256 | kron | no | unphysical Kron radius / Kron flux not used |
| 512 | sharp | yes | more compact than the PSF (hot pixel, CR residual) |
| 1024 | manual | yes | manual mask |
| 2048 | nophot | yes | no band passes its band-level test |
| 4096 | ebv_high | no | E(B−V)_SFD > 0.3 |
| 8192 | truncated | yes | segment touches its tile's outer edge |
| 16384 | saturated | yes | saturated core in at least one band |

Per-band `flags_<b>`: 1 nocov, 2 lowexp, 4 edge, 8 badpix, 16 saturated, 32 outlier, 64 lossy, 128 nophot.

### A clean sample

```python
import polars as pl

clean = (
    pl.col("use_phot")
    & pl.col("use_F158")
    & ~pl.col("flag_lowexp")
    & ~pl.col("is_star")
    & (pl.col("flux_tot_F158") > 5 * pl.col("err_tot_F158"))
)
```

Also consider `nexp_<b>` ≥ 3, `flag_blend` / `group_size`, `flag_bkg`, and for external bands
`covfrac_<e>` ≈ 1, `~blend_ext_<e>`, `tot_method_<e>`.

## Galactic extinction

Dust in the Milky Way absorbs and scatters starlight more at short wavelengths, so it both dims and
reddens every extragalactic source behind it. The colour excess $E(B-V)$ measures the amount, and
the extinction in a band is $A_b = k_b\,E(B-V)$, where $k_b$ follows from the extinction curve; with
$R_V = A_V/E(B-V) = 3.1$, the average for diffuse Milky Way dust, $k_b$ falls from about 2.6 in F062 to
0.36 in F213 ([Fitzpatrick 1999](https://doi.org/10.1086/316293); table below).

**The catalogue fluxes are not corrected for Galactic extinction.** Every `flux_*` column, Roman and
external, is the observed flux. The release only *estimates* the extinction and gives it on the side, in
two columns that nothing in the catalogue applies:

- `ebv_sf11`: $E(B-V)$ at each source from the SFD98 map ([Schlegel, Finkbeiner & Davis 1998](https://doi.org/10.1086/305772)),
  which converts far-infrared dust emission into reddening, rescaled by 0.86 ([Schlafly & Finkbeiner 2011](https://doi.org/10.1088/0004-637X/737/2/103)).
- `A_<b>`: the extinction in Roman band $b$, $A_b = k_b \, E(B-V)$, with $k_b$ from the [Fitzpatrick (1999)](https://doi.org/10.1086/316293)
  curve with $R_V = 3.1$.

The one place the release itself corrects is its photo-z: it ran eazy-py on dereddened total fluxes,
so the `pz_*` columns already include it. Anything else is up to the user:

$$
m_{b,0} = m_b - A_b, \qquad f_{b,0} = f_b \, 10^{0.4 A_b}, \qquad
(m_{b_1} - m_{b_2})_0 = m_{b_1} - m_{b_2} - (A_{b_1} - A_{b_2}).
$$

```python
dereddened_F158 = pl.col("flux_tot_F158") * 10 ** (0.4 * pl.col("A_F158"))  # nJy
```

**Coefficients.** $k_b = A_b / E(B-V)$, measured as the median ratio of the two columns (the same in every field):

| band | F062 | F087 | F106 | F129 | F146 | F158 | F184 | F213 |
|---|---|---|---|---|---|---|---|---|
| $k_b$ | 2.598 | 1.502 | 1.067 | 0.771 | 0.740 | 0.554 | 0.438 | 0.355 |

**Size per field** (min / median / max over all sources, read from the v0.1 files):

| field | $E(B-V)$ | $A_{\rm F062}$ (or bluest band) | $A$ in the reddest band |
|---|---|---|---|
| a3128_1061 | 0.009 / 0.015 / 0.023 | F062: 0.024 to 0.059 | F213: 0.003 to 0.008 |
| cosmos_1049 | 0.014 / 0.016 / 0.019 | F062: 0.035 to 0.049 | F158: 0.008 to 0.010 |
| edfn | 0.027 / 0.031 / 0.039 | F062: 0.069 to 0.102 | F184: 0.012 to 0.017 |
| edfs_1062 | 0.004 / 0.006 / 0.010 | F062: 0.010 to 0.025 | F184: 0.002 to 0.004 |
| pfac_1084 | 0.027 / 0.032 / 0.044 | F087: 0.041 to 0.066 | F184: 0.012 to 0.019 |

Extinction is small in all five fields. It matters most for colours involving F062 in EDF-N
(up to 0.1 mag) and for the bluest bands in PFAC.

**Caveats.**

- **No extinction columns for the external bands.** COSMOS and EDF-N give no `A_<e>`; compute it
  from `ebv_sf11` and the band's own coefficient before comparing Roman with ground-based colours.
- **`A_<b>` = 0 means "no data", not "no dust".** In PFAC, `A_<b>` is exactly 0 for every source with
  no coverage in band $b$ (`nexp_<b>` = 0, `use_<b>` false): 1.4 million sources in F087, which covers
  only the core. Use `use_<b>`, or compute $k_b\,E(B-V)$, rather than reading those zeros as extinction values.
- `ebv_high` (flag bit 4096) marks $E(B-V)_\mathrm{SFD} > 0.3$; no source in v0.1 comes close.

## Known problems

Summary of the upstream list (read the original for numbers):

- **Provisional PSF model** (pre-flight core + model wing); aperture corrections and PSF matching depend on it.
- **Extended galaxies' totals biased low**: `tot_corr` adds PSF light outside the Kron ellipse, not galaxy light.
- **Faint external totals are point-source totals** (`tot_method_<e>` = 1; about half to two thirds of clean faint sources).
- **Star masks untuned** (4.6 to 10.2 % of sources flagged); **edge glints not flagged**.
- **A3128 F213 background** structure at detector edges; **EDF-S F184** possible sky offset near the field edge.
- **Spurious single-band sources** where nexp ≤ 2 (transients, asteroids, persistence); check `nexp_<b>`.
  With many exposures, the co-add rejects anything that appears in only one of them; with one or two, an
  asteroid moving through the field, or a persistence afterimage ([WFI overview](../roman_wfi.md),
  section 1), survives as a source.
- **Commissioning systematics**: ice film (throughput −10 to −15 % in F062/F087, weekly flats), pointing
  wobble, focus changes on 3, 8, 12 October; only one flux scale per epoch. A thin film of ice
  grows on the cold detectors between decontaminations and dryouts; its changing thickness causes
  "throughput variations that depend on wavelength and position on the detectors", as large as "10–15% in
  the bluest filters (F062 and F087)" ([STScI 2026, Commissioning Data Considerations](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/commissioning-data-considerations)).
- **Official STScI L3 co-adds differ** (signal-dependent weights: stars sharper but fainter by several %).
- **Photo-z**: no prior, no zero-point tuning, no star/brown-dwarf templates; far too many z > 6 solutions;
  **PFAC photo-z fail at z < 1** (median bias +0.70 in (1+z)). Use for selection only. Without a prior
  (for example on the magnitude distribution of galaxies at each redshift), template fits often cannot
  choose between low- and high-redshift solutions that fit the colours equally well
  ([Brammer et al. 2008](https://doi.org/10.1086/591786)); for example, a Balmer break at low z can mimic a
  Lyman break at high z. Zero-point tuning corrects small offsets between bands that bias the fits.

## References

- Aihara, H., et al. 2018, PASJ 70, S4, the Hyper Suprime-Cam SSP survey: overview and survey design ([doi.org](https://doi.org/10.1093/pasj/psx066))
- Bertin, E. & Arnouts, S. 1996, A&AS 117, 393, SExtractor ([doi.org](https://doi.org/10.1051/aas:1996164))
- Brammer, G. B., van Dokkum, P. G. & Coppi, P. 2008, ApJ 686, 1503, EAZY photometric redshift code ([doi.org](https://doi.org/10.1086/591786))
- Euclid Collaboration: Mellier, Y., et al. 2025, A&A 697, A1, *Euclid. I. Overview of the Euclid mission* ([doi.org](https://doi.org/10.1051/0004-6361/202450810))
- Fitzpatrick, E. L. 1999, PASP 111, 63, interstellar extinction curve ([doi.org](https://doi.org/10.1086/316293))
- Gaia Collaboration: Vallenari, A., et al. 2023, A&A 674, A1, *Gaia Data Release 3* ([doi.org](https://doi.org/10.1051/0004-6361/202243940))
- Kron, R. G. 1980, ApJS 43, 305, photometry of a complete sample of faint galaxies ([doi.org](https://doi.org/10.1086/190669))
- McCracken, H. J., et al. 2012, A&A 544, A156, UltraVISTA ([doi.org](https://doi.org/10.1051/0004-6361/201219507))
- Oke, J. B. & Gunn, J. E. 1983, ApJ 266, 713, the AB magnitude system ([doi.org](https://doi.org/10.1086/160817))
- Rix, H.-W., et al. 2004, ApJS 152, 163, GEMS ([doi.org](https://doi.org/10.1086/420885))
- Schlafly, E. F. & Finkbeiner, D. P. 2011, ApJ 737, 103, recalibration of the SFD dust map ([doi.org](https://doi.org/10.1088/0004-637X/737/2/103))
- Schlegel, D. J., Finkbeiner, D. P. & Davis, M. 1998, ApJ 500, 525, maps of dust infrared emission for reddening ([doi.org](https://doi.org/10.1086/305772))
- Scoville, N., et al. 2007, ApJS 172, 1, the Cosmic Evolution Survey (COSMOS): overview ([doi.org](https://doi.org/10.1086/516585))
- Sutherland, W., et al. 2015, A&A 575, A25, VISTA: design, technical overview and performance ([doi.org](https://doi.org/10.1051/0004-6361/201424973))
- STScI 2026, *Commissioning Data Considerations*, Roman documentation (RDox) ([roman-docs.stsci.edu](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/commissioning-data-considerations))
