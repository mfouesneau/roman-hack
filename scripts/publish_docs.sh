#!/usr/bin/env bash
# Build the documentation site locally and publish it to the gh-pages branch.
#
# The pages execute their analysis at build time and read data/ (MAST Level 2 files, catalogues) and
# products/ (outputs of scripts/build_*.py), which are not in the repository; a GitHub runner cannot render
# them. So the site is built here, with the data and the precomputed widgets, and only the static result is
# pushed. The workflow .github/workflows/docs.yml then deploys the gh-pages branch to GitHub Pages.
#
# Usage:
#   scripts/publish_docs.sh            # strict build, then push docs/_site to origin/gh-pages
#   scripts/publish_docs.sh --dry-run  # strict build and commit to the local gh-pages branch, no push
#
# The working tree must be clean (tracked files): the published site is tagged with the source commit.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

push=1
if [[ "${1:-}" == "--dry-run" ]]; then
    push=0
elif [[ -n "${1:-}" ]]; then
    echo "usage: $0 [--dry-run]" >&2
    exit 2
fi

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "error: uncommitted changes to tracked files; commit them first so the site matches a commit." >&2
    git status --short --untracked-files=no >&2
    exit 1
fi
sha="$(git rev-parse --short HEAD)"

# same command as in AGENTS.md; --strict fails on warnings, broken links and cell errors
NO_MKDOCS_2_WARNING=1 uv run --isolated --no-group editor --group docs \
    marimo-book build -b docs/book.yml --strict

# ghp-import (a dependency of mkdocs) commits docs/_site as the whole content of gh-pages;
# -n adds .nojekyll so GitHub serves folders starting with "_" as they are.
args=(-n -f -b gh-pages -m "Publish documentation built from ${sha}")
if [[ $push -eq 1 ]]; then
    args+=(-p -r origin)
fi
uv run --isolated --no-group editor --group docs ghp-import "${args[@]}" docs/_site

if [[ $push -eq 1 ]]; then
    echo "Pushed docs/_site (source ${sha}) to origin/gh-pages."
    # gh-pages holds only the site, so the push does not trigger the workflow: start its deploy job
    if command -v gh >/dev/null && gh workflow run docs.yml --ref main -f deploy=true; then
        echo "Started the docs workflow (deploy); follow it with: gh run watch"
    else
        echo "Start the deployment: GitHub > Actions > docs > Run workflow (deploy), or" \
            "gh workflow run docs.yml --ref main -f deploy=true"
    fi
else
    echo "Committed docs/_site (source ${sha}) to the local gh-pages branch; not pushed."
fi
