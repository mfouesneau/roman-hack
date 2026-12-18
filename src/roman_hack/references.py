"""Literature references cited in the documentation, with links to the documents.

One table, `REFERENCES`, holds every reference. Pages never write a citation by hand: they call `cite`
(for "(Author year)" forms) or `citet` (for "Author (year)" forms), which return Markdown links to the
document, and `reference_list` for the References section, so the text and the list cannot disagree.

Examples
--------
>>> cite("mosby2020", "Section 2.2")
'[Mosby et al. 2020, Section 2.2](https://doi.org/10.1117/1.JATIS.6.4.046001)'
>>> citet("terry2026")
'[Terry et al. (2026)](https://arxiv.org/abs/2612.19240)'

"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["REFERENCES", "Reference", "cite", "citet", "reference_list"]


@dataclass(frozen=True)
class Reference:
    """One cited document.

    Parameters
    ----------
    key : str
        Identifier used by `cite`, e.g. ``"mosby2020"``.
    authors : str
        Author part of the in-text citation, e.g. ``"Mosby et al."``.
    year : str
        Year part of the in-text citation; may carry a letter, e.g. ``"2026a"``.
    entry : str
        Full entry for the reference list (Markdown), without the link.
    url : str
        Link to the document itself: DOI resolver, arXiv abstract or web page.

    """

    key: str
    authors: str
    year: str
    entry: str
    url: str


_RDOX = "https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/commissioning-data-considerations"

REFERENCES: dict[str, Reference] = {
    r.key: r
    for r in (
        Reference(
            "rdox_prism",
            "STScI",
            "2026m",
            "STScI 2026m, *Prism*, Roman documentation (RDox), "
            "on-axis laboratory values from Bray et al. 2024",
            "https://roman-docs.ipac.caltech.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/"
            "prism",
        ),
        Reference(
            "aihara2018",
            "Aihara et al.",
            "2018",
            "Aihara, H., et al. 2018, PASJ 70, S4, the Hyper Suprime-Cam SSP survey: overview and survey "
            "design",
            "https://doi.org/10.1093/pasj/psx066",
        ),
        Reference(
            "anderson2011",
            "Anderson & Gordon",
            "2011",
            "Anderson, R. E. & Gordon, K. D. 2011, PASP 123, 1237, optimal cosmic-ray detection for "
            "nondestructive "
            "read ramps",
            "https://doi.org/10.1086/662593",
        ),
        Reference(
            "bertin1996",
            "Bertin & Arnouts",
            "1996",
            "Bertin, E. & Arnouts, S. 1996, A&AS 117, 393, SExtractor: software for source extraction",
            "https://doi.org/10.1051/aas:1996164",
        ),
        Reference(
            "brammer2008",
            "Brammer, van Dokkum & Coppi",
            "2008",
            "Brammer, G. B., van Dokkum, P. G. & Coppi, P. 2008, ApJ 686, 1503, EAZY: a fast, public "
            "photometric "
            "redshift code",
            "https://doi.org/10.1086/591786",
        ),
        Reference(
            "cenarro2001",
            "Cenarro et al.",
            "2001",
            "Cenarro, A. J., et al. 2001, MNRAS 326, 959, empirical calibration of the near-infrared Ca II "
            "triplet. I.",
            "https://doi.org/10.1046/j.1365-8711.2001.04688.x",
        ),
        Reference(
            "conroy2009",
            "Conroy, Gunn & White",
            "2009",
            "Conroy, C., Gunn, J. E. & White, M. 2009, ApJ 699, 486, the propagation of uncertainties in "
            "stellar "
            "population synthesis modeling. I. (FSPS)",
            "https://doi.org/10.1088/0004-637X/699/1/486",
        ),
        Reference(
            "gaia2023",
            "Gaia Collaboration: Vallenari et al.",
            "2023",
            "Gaia Collaboration: Vallenari, A., et al. 2023, A&A 674, A1, *Gaia Data Release 3*",
            "https://doi.org/10.1051/0004-6361/202243940",
        ),
        Reference(
            "juric2008",
            "Jurić et al.",
            "2008",
            "Jurić, M., et al. 2008, ApJ 673, 864, the Milky Way tomography with SDSS. I. Stellar number "
            "density "
            "distribution",
            "https://doi.org/10.1086/523619",
        ),
        Reference(
            "kummel2009",
            "Kümmel et al.",
            "2009",
            "Kümmel, M., et al. 2009, PASP 121, 59, the slitless spectroscopy data extraction software aXe",
            "https://doi.org/10.1086/596715",
        ),
        Reference(
            "mccracken2012",
            "McCracken et al.",
            "2012",
            "McCracken, H. J., et al. 2012, A&A 544, A156, UltraVISTA: a new ultra-deep near-infrared "
            "survey in COSMOS",
            "https://doi.org/10.1051/0004-6361/201219507",
        ),
        Reference(
            "offenberg2001",
            "Offenberg et al.",
            "2001",
            "Offenberg, J. D., et al. 2001, PASP 113, 240, validation of up-the-ramp sampling with "
            "cosmic-ray "
            "rejection on infrared detectors",
            "https://doi.org/10.1086/318615",
        ),
        Reference(
            "rix2004",
            "Rix et al.",
            "2004",
            "Rix, H.-W., et al. 2004, ApJS 152, 163, GEMS: Galaxy Evolution from Morphologies and SEDs",
            "https://doi.org/10.1086/420885",
        ),
        Reference(
            "scoville2007",
            "Scoville et al.",
            "2007",
            "Scoville, N., et al. 2007, ApJS 172, 1, the Cosmic Evolution Survey (COSMOS): overview",
            "https://doi.org/10.1086/516585",
        ),
        Reference(
            "sutherland2015",
            "Sutherland et al.",
            "2015",
            "Sutherland, W., et al. 2015, A&A 575, A25, the Visible and Infrared Survey Telescope for "
            "Astronomy "
            "(VISTA): design, technical overview, and performance",
            "https://doi.org/10.1051/0004-6361/201424973",
        ),
        Reference(
            "tokunaga2005",
            "Tokunaga & Vacca",
            "2005",
            "Tokunaga, A. T. & Vacca, W. D. 2005, PASP 117, 421, the Mauna Kea Observatories near-infrared "
            "filter "
            "set. III. Isophotal wavelengths and absolute calibration",
            "https://doi.org/10.1086/429382",
        ),
        Reference(
            "bray2024",
            "Bray et al.",
            "2024",
            "Bray, E., et al. 2024, JATIS 10, 014003, spectral characterization of the Grism and Prism "
            "slitless spectrometers for the Roman Space Telescope",
            "https://doi.org/10.1117/1.JATIS.10.1.014003",
        ),
        Reference(
            "horne1986",
            "Horne",
            "1986",
            "Horne, K. 1986, PASP 98, 609, an optimal extraction algorithm for CCD spectroscopy",
            "https://doi.org/10.1086/131801",
        ),
        Reference(
            "fischler1981",
            "Fischler & Bolles",
            "1981",
            "Fischler, M. A. & Bolles, R. C. 1981, Commun. ACM 24, 381, random sample consensus (RANSAC)",
            "https://doi.org/10.1145/358669.358692",
        ),
        Reference(
            "okegunn1983",
            "Oke & Gunn",
            "1983",
            "Oke, J. B. & Gunn, J. E. 1983, ApJ 266, 713, "
            "secondary standard stars for absolute spectrophotometry (AB magnitude system)",
            "https://doi.org/10.1086/160817",
        ),
        Reference(
            "cushing2005",
            "Cushing, Rayner & Vacca",
            "2005",
            "Cushing, M. C., Rayner, J. T. & Vacca, W. D. 2005, ApJ 623, 1115, "
            "an infrared spectroscopic sequence of M, L, and T dwarfs",
            "https://doi.org/10.1086/428040",
        ),
        Reference(
            "rdox_wfi_elements",
            "STScI",
            "2026f",
            "STScI 2026f, *WFI Optical Elements*, Roman documentation (RDox)",
            "https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/"
            "observing-with-the-wfi/wfi-optical-elements",
        ),
        Reference(
            "rdox_wfi_description",
            "STScI",
            "2026g",
            "STScI 2026g, *Description of the WFI*, Roman documentation (RDox)",
            "https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/description-of-the-wfi",
        ),
        Reference(
            "rdox_coordinates",
            "STScI",
            "2026h",
            "STScI 2026h, *Coordinate Systems*, Roman documentation (RDox), Data Handbook",
            "https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/coordinate-systems",
        ),
        Reference(
            "romancal_flux",
            "STScI",
            "2026i",
            "STScI 2026i, romancal documentation, *Flux* step",
            "https://roman-pipeline.readthedocs.io/en/latest/roman/flux/main.html",
        ),
        Reference(
            "romancal_flatfield",
            "STScI",
            "2026j",
            "STScI 2026j, romancal documentation, *Flat Field* step",
            "https://roman-pipeline.readthedocs.io/en/latest/roman/flatfield/main.html",
        ),
        Reference(
            "romancal_assign_wcs",
            "STScI",
            "2026k",
            "STScI 2026k, romancal documentation, *Assign WCS* step",
            "https://roman-pipeline.readthedocs.io/en/latest/roman/assign_wcs/main.html",
        ),
        Reference(
            "romancal_photom",
            "STScI",
            "2026l",
            "STScI 2026l, romancal documentation, *Photom* step",
            "https://roman-pipeline.readthedocs.io/en/latest/roman/photom/description.html",
        ),
        Reference(
            "bohlin2014",
            "Bohlin, Gordon & Tremblay",
            "2014",
            "Bohlin, R. C., Gordon, K. D. & Tremblay, P.-E. 2014, PASP 126, 711, "
            "techniques and review of absolute flux calibration from the ultraviolet to the mid-infrared",
            "https://doi.org/10.1086/677655",
        ),
        Reference(
            "efron1979",
            "Efron",
            "1979",
            "Efron, B. 1979, Ann. Stat. 7, 1, bootstrap methods: another look at the jackknife",
            "https://doi.org/10.1214/aos/1176344552",
        ),
        Reference(
            "hastie2009",
            "Hastie, Tibshirani & Friedman",
            "2009",
            "Hastie, T., Tibshirani, R. & Friedman, J. 2009, "
            "*The Elements of Statistical Learning*, 2nd ed., Springer",
            "https://doi.org/10.1007/978-0-387-84858-7",
        ),
        Reference(
            "romangrspit2026",
            "Roman GRS PIT",
            "2026a",
            "Roman GRS PIT 2026, `roman_disperser_data` release `sensitivities-prism-v1`, "
            "*Prism sensitivity curves v1*, per-detector P127 prism sensitivity curves "
            "from the SSC prism configuration delivery",
            "https://github.com/roman-grs-pit/roman_disperser_data/releases/tag/sensitivities-prism-v1",
        ),
        Reference(
            "romangrspit2026b",
            "Roman GRS PIT",
            "2026b",
            "Roman GRS PIT 2026b, `roman_disperser_data` release `optical-model-prism-v0.8`, "
            "*Prism optical model v0.8* (`Roman_prism_OpticalModel_v0.8.yaml`), "
            "the ground trace model of the P127 prism",
            "https://github.com/roman-grs-pit/roman_disperser_data/releases/tag/optical-model-prism-v0.8",
        ),
        Reference(
            "padmanabhan2026",
            "Padmanabhan",
            "2026",
            "Padmanabhan, N. 2026, `roman_disperser` 0.16.0, *JAX-based optical model and disperser for "
            "Roman Space Telescope slitless spectroscopy (G150 grism and P127 prism)*, software, "
            "commit 6d19a20 (7 December 2026)",
            "https://github.com/ivastar/roman_disperser/tree/6d19a207f287544c509b3bce92a8e93ca40b3d28",
        ),
        Reference(
            "roman_effarea_v8",
            "Roman Project",
            "2024",
            "Roman Project 2024, `roman-technical-information`, *WFI imaging effective areas v8*, "
            "per-detector files `Roman_effarea_v8_SCA*_20240301.ecsv`, commit 14a9b0c",
            "https://github.com/RomanSpaceTelescope/roman-technical-information/tree/"
            "14a9b0c98b0da723d0f2e4c6277956183c1fdd06/roman_technical_information/data/WideFieldInstrument/"
            "Imaging/EffectiveAreas",
        ),
        Reference(
            "stetson1990",
            "Stetson",
            "1990",
            "Stetson, P. B. 1990, PASP 102, 932, "
            "on the growth-curve method for calibrating stellar photometry with CCDs",
            "https://doi.org/10.1086/132719",
        ),
        Reference(
            "stsci_crds",
            "STScI",
            "2026c",
            "STScI 2026c, *Roman Calibration Reference Data System (CRDS)*, web service",
            "https://roman-crds.stsci.edu/",
        ),
        Reference(
            "stsci_elp",
            "STScI",
            "2026d",
            "STScI 2026d, *Exposure Pipeline*, Roman documentation (RDox), Roman WFI data pipelines",
            "https://roman-docs.stsci.edu/data-handbook/roman-wfi-data-pipelines/exposure-pipeline",
        ),
        Reference(
            "stsci_wfi_quickref",
            "STScI",
            "2026e",
            "STScI 2026e, *WFI Quick Reference*, Roman documentation (RDox)",
            "https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/"
            "observing-with-the-wfi/wfi-quick-reference",
        ),
        Reference(
            "allard2012",
            "Allard, Homeier & Freytag",
            "2012",
            "Allard, F., Homeier, D. & Freytag, B. 2012, Phil. Trans. R. Soc. A 370, 2765, BT-Settl model "
            "atmospheres",
            "https://doi.org/10.1098/rsta.2011.0269",
        ),
        Reference(
            "daddi2004",
            "Daddi et al.",
            "2004",
            "Daddi, E., et al. 2004, ApJ 617, 746, the BzK selection of galaxies at $z > 1.4$",
            "https://doi.org/10.1086/425569",
        ),
        Reference(
            "fitzpatrick1999",
            "Fitzpatrick",
            "1999",
            "Fitzpatrick, E. L. 1999, PASP 111, 63, interstellar extinction curve",
            "https://doi.org/10.1086/316293",
        ),
        Reference(
            "pickles1998",
            "Pickles",
            "1998",
            "Pickles, A. J. 1998, PASP 110, 863, a stellar spectral flux library",
            "https://doi.org/10.1086/316197",
        ),
        Reference(
            "rayner2009",
            "Rayner, Cushing & Vacca",
            "2009",
            "Rayner, J. T., Cushing, M. C. & Vacca, W. D. 2009, ApJS 185, 289, the IRTF spectral library",
            "https://doi.org/10.1088/0067-0049/185/2/289",
        ),
        Reference(
            "schlafly2011",
            "Schlafly & Finkbeiner",
            "2011",
            "Schlafly, E. F. & Finkbeiner, D. P. 2011, ApJ 737, 103, recalibration of the SFD dust map",
            "https://doi.org/10.1088/0004-637X/737/2/103",
        ),
        Reference(
            "spergel2015",
            "Spergel et al.",
            "2015",
            "Spergel, D., et al. 2015, *Wide-Field InfrarRed Survey Telescope-Astrophysics Focused Telescope "
            "Assets WFIRST-AFTA 2015 Report*, arXiv:1503.03757",
            "https://arxiv.org/abs/1503.03757",
        ),
        Reference(
            "bornwolf1999",
            "Born & Wolf",
            "1999",
            "Born, M. & Wolf, E. 1999, *Principles of Optics*, 7th ed., Cambridge University Press",
            "https://doi.org/10.1017/CBO9781139644181",
        ),
        Reference(
            "dohnalek2003",
            "Dohnálek et al.",
            "2003",
            "Dohnálek, Z., et al. 2003, J. Chem. Phys. 118, 364, density and index of amorphous ice films",
            "https://doi.org/10.1063/1.1525805",
        ),
        Reference(
            "euclid2023",
            "Euclid Collaboration: Schirmer et al.",
            "2023",
            "Euclid Collaboration: Schirmer, M., et al. 2023, A&A 675, A142, "
            "*Euclid preparation XXIX. Water ice in spacecraft I*",
            "https://doi.org/10.1051/0004-6361/202346635",
        ),
        Reference(
            "euclid2026",
            "Euclid Collaboration: Schirmer et al.",
            "2026",
            "Euclid Collaboration: Schirmer, M., Paterson, K., et al. 2026, "
            "*Euclid Data Release 1 (DR1): Spacecraft performance in the L2 environment*, arXiv:2611.16548",
            "https://arxiv.org/abs/2611.16548",
        ),
        Reference(
            "gaia2016",
            "Gaia Collaboration: Prusti et al.",
            "2016",
            "Gaia Collaboration: Prusti, T., et al. 2016, A&A 595, A1, *The Gaia mission*",
            "https://doi.org/10.1051/0004-6361/201629272",
        ),
        Reference(
            "mastrapa2008",
            "Mastrapa et al.",
            "2008",
            "Mastrapa, R. M., et al. 2008, Icarus 197, 307, "
            "optical constants of amorphous and crystalline H$_2$O ice",
            "https://doi.org/10.1016/j.icarus.2008.04.008",
        ),
        Reference(
            "mosby2020",
            "Mosby et al.",
            "2020",
            "Mosby, G., Jr., et al. 2020, JATIS 6, 046001, the H4RG-10 detectors of the Roman WFI",
            "https://doi.org/10.1117/1.JATIS.6.4.046001",
        ),
        Reference(
            "stsci2026a",
            "STScI",
            "2026a",
            "STScI 2026a, Roman program 1042, *CAR-192 Ice Characterization – Trending WSM (Prism)*, program "
            "page; program description: "
            "[PDF](https://www.stsci.edu/roman-program-info/download/roman/pdf/1042/)",
            "https://www.stsci.edu/roman-program-info/program/?program=1042",
        ),
        Reference(
            "stsci2026b",
            "STScI",
            "2026b",
            "STScI 2026b, *Commissioning Data Considerations*, Roman documentation (RDox), 8 December 2026, "
            'section "Ice Accumulation and Characterization"',
            _RDOX,
        ),
        Reference(
            "terry2026",
            "Terry et al.",
            "2026",
            "Terry, S. K., Anderson, J., et al. 2026, *The Roman GBTDS Commissioning Catalog*, "
            "arXiv:2612.19240",
            "https://arxiv.org/abs/2612.19240",
        ),
        Reference(
            "warren2008",
            "Warren & Brandt",
            "2008",
            "Warren, S. G. & Brandt, R. E. 2008, J. Geophys. Res. 113, D14220, optical constants of ice from "
            "the ultraviolet to the microwave (tables: "
            "[atmos.uw.edu](https://atmos.uw.edu/ice_optical_constants/))",
            "https://doi.org/10.1029/2007JD009744",
        ),
    )
}


def _get(key: str) -> Reference:
    try:
        return REFERENCES[key]
    except KeyError:
        raise KeyError(f"unknown reference {key!r}; add it to roman_hack.references.REFERENCES") from None


def cite(key: str, where: str | None = None) -> str:
    """Linked citation in the "Author year" form, for use inside parentheses.

    Parameters
    ----------
    key : str
        Reference key in `REFERENCES`.
    where : str, optional
        Location in the document, e.g. ``"Section 4.2"``.

    Returns
    -------
    str
        Markdown link ``[Author year, where](url)``.

    Examples
    --------
    >>> cite("warren2008")
    '[Warren & Brandt 2008](https://doi.org/10.1029/2007JD009744)'

    """
    r = _get(key)
    text = f"{r.authors} {r.year}" + (f", {where}" if where else "")
    return f"[{text}]({r.url})"


def citet(key: str, where: str | None = None) -> str:
    """Linked citation in the "Author (year)" form, for use as a sentence subject.

    Parameters
    ----------
    key : str
        Reference key in `REFERENCES`.
    where : str, optional
        Location in the document, e.g. ``"Section 4.2"``.

    Returns
    -------
    str
        Markdown link ``[Author (year, where)](url)``.

    Examples
    --------
    >>> citet("terry2026", "Section 4.2")
    '[Terry et al. (2026, Section 4.2)](https://arxiv.org/abs/2612.19240)'

    """
    r = _get(key)
    text = f"{r.authors} ({r.year}" + (f", {where}" if where else "") + ")"
    return f"[{text}]({r.url})"


def reference_list(keys: Iterable[str]) -> str:
    """Markdown bullet list of references, sorted by entry, each linked to its document.

    Parameters
    ----------
    keys : iterable of str
        Reference keys in `REFERENCES`; duplicates are listed once.

    Returns
    -------
    str
        One ``- entry ([link](url))`` line per reference.

    Examples
    --------
    >>> print(reference_list(["mosby2020"]))
    - Mosby, G., Jr., et al. 2020, JATIS 6, 046001, the H4RG-10 detectors of the Roman WFI ([doi.org](https://doi.org/10.1117/1.JATIS.6.4.046001))

    """
    refs = sorted({_get(k) for k in keys}, key=lambda r: r.entry)
    lines = []
    for r in refs:
        host = r.url.split("/")[2].removeprefix("www.")
        lines.append(f"- {r.entry} ([{host}]({r.url}))")
    return "\n".join(lines)
