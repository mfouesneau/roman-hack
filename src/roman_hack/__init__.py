"""Roman hack day 2026 (MPIA): helpers to access and explore Roman WFI public data.

Modules
-------
catalogues
    Download, verify and load the roman-comm-cat v0.1 source catalogues.
photometry
    Flux and magnitude conversions (nJy, AB).
"""

from roman_hack.catalogues import FIELDS, fetch_file, load_catalogue, read_manifest
from roman_hack.photometry import abmag_to_flux, flux_to_abmag

__all__ = [
    "FIELDS",
    "abmag_to_flux",
    "fetch_file",
    "flux_to_abmag",
    "load_catalogue",
    "read_manifest",
]
