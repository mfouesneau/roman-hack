"""Every literature citation in the documentation must be a link to the document.

Notebook pages build citations with `roman_hack.references.cite` / `citet`; plain Markdown pages write the
link directly. This test fails on an author-year citation that is neither.
"""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
SKIP = ("_site", "__marimo__", "cache")
# "Author et al. 2020", "Author & Other 2020", "Author (2020)", "A, B & C 2020"
CITATION = re.compile(
    r"\b[A-Z][a-zá\-]+(?:,? (?:et al\.|& [A-Z][a-z]+|[A-Z][a-z]+))*,?\s+\(?(?:19|20)\d\d[ab]?\)?"
)
NOT_AUTHORS = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December|Cycle|MJD|Day|"
    r"Data|Release|DR|Python|Since|In|The|From|Until|Before|After|On|As)\b"
)


def _unlinked(path: Path) -> list[str]:
    found = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip().startswith("#") and path.suffix == ".py" or "{cite" in line:
            continue
        for m in CITATION.finditer(line):
            text = m.group(0)
            if NOT_AUTHORS.match(text) or not re.search(r"et al|&|\(\d{4}|[A-Z][a-z]+ \d{4}", text):
                continue
            before = line[: m.start()]
            if before.count("[") > before.count("]"):  # inside a Markdown link text
                continue
            found.append(f"{path.relative_to(DOCS)}:{n}: {text}")
    return found


def test_citations_are_links():
    pages = [p for p in DOCS.rglob("*") if p.suffix in (".py", ".md") and not any(k in str(p) for k in SKIP)]
    problems = [f for p in sorted(pages) for f in _unlinked(p)]
    assert not problems, "unlinked citations (use roman_hack.references.cite):\n" + "\n".join(problems)
