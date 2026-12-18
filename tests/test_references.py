"""Tests for the reference table and the citation helpers."""

import re

import pytest

from roman_hack.references import REFERENCES, cite, citet, reference_list


def test_every_reference_links_to_a_document():
    for key, ref in REFERENCES.items():
        assert ref.key == key
        assert ref.url.startswith("https://"), key
        assert ref.year[:4].isdigit(), key


def test_cite_forms_are_links():
    assert re.fullmatch(r"\[Mosby et al\. 2020\]\(https://doi\.org/[^)]+\)", cite("mosby2020"))
    assert citet("terry2026", "Section 4.2").startswith("[Terry et al. (2026, Section 4.2)](https://arxiv.org/")


def test_unknown_key_raises():
    with pytest.raises(KeyError, match="unknown reference"):
        cite("nobody1900")


def test_reference_list_dedups_and_sorts():
    out = reference_list(["warren2008", "mosby2020", "warren2008"]).splitlines()
    assert len(out) == 2
    assert out[0].startswith("- Mosby") and out[1].startswith("- Warren")
