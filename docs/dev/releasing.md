# Releasing

This page is the release standard for brkraw-backup. It follows the brkraw
reference flow (see `docs/dev/releasing.md` in brkraw).

## Release flow

1. Prepare. Open a release pull request labelled `release`. Bump the version in
   `pyproject.toml` and `__version__` (kept equal), update `CITATION.cff`
   (version and date), the README citation block, `RELEASE_NOTES.md`, and
   refresh the contributor list. The target is a single command,
   `scripts/release_prep.py <version>`, with a dry-run mode, plus
   `scripts/update_contributors.py` for the contributor list.
2. Merge to `main`. `release_on_merge.yml` detects the version change, runs
   `scripts/verify_release_version.py` and starts the release.
3. `release.yml` runs by `workflow_dispatch` and the merge trigger only, never
   on a plain push or tag push. It creates the bare tag `X.Y.Z` or `X.Y.ZrcN`
   (no `v` prefix) and a GitHub Release, marked prerelease for a/b/rc versions.
   The text of the release page is the section `# Release vX.Y.Z` of that
   version from `RELEASE_NOTES.md`, followed by a link to the full file; when
   the section is missing, the release stops before the page is made.
4. `publish.yml` publishes with PyPI trusted publishing (OIDC, no API tokens).
5. Docs: `docs.yml` deploys to gh-pages only for a final release, never for a
   prerelease; `docs-check.yml` builds the docs on pull requests.
6. CI: `ci.yml` runs tests on pull requests and `main`. Jobs that publish or
   deploy carry the guard `if: github.repository == 'BrkRaw/brkraw-backup'`.

## Main keeps only final releases

`main` holds the last final release. New work goes to `release/X.Y.Z`.
Prereleases (`aN`, `bN`, `rcN`) are tags on `release/X.Y.Z` and never reach
`main`. After the final `X.Y.Z` is tagged on `release/X.Y.Z`, the branch is
merged to `main` by pull request and deleted.

- `scripts/check_release_ref.py` accepts a prerelease tag only on
  `origin/release/X.Y.Z` (the tag base version) and refuses it on `main`. A
  final tag is accepted on that release branch or on `main`.
- The CI job `main-final-only` runs on pull requests with base `main` and runs
  `scripts/check_main_version.py`, which fails when the package version is a
  prerelease.
- `release_on_merge.yml` runs on pushes to `main` and `release/**`. It finds
  the pull request of the pushed commit through the API, so a squash merge
  tags as well as a merge commit. It never tags a prerelease on `main`.

## TestPyPI and PyPI

| Release kind | Example tag | Target |
| --- | --- | --- |
| Prerelease (a/b/rc) | `0.3.0rc1` | TestPyPI only |
| Final | `0.3.0` | PyPI |

## Contributor list

The contributor list is refreshed by `scripts/update_contributors.py`, called
from `release_prep.py`, so each release PR carries a current list.

## One-time settings

- Register a trusted publisher on PyPI and TestPyPI for `brkraw-backup`,
  pointing to this repository and the workflow `publish.yml`.
- Create the GitHub environments `testpypi` and `pypi`.
- Never store secrets in files.

## Status in this repository

`ci.yml`, `release_on_merge.yml`, `release.yml`, `publish.yml` and
`scripts/verify_release_version.py` exist. `release_prep.py`,
`update_contributors.py`, `docs.yml` and `docs-check.yml` are still to be added
by a separate code item; this page defines the standard they follow.
