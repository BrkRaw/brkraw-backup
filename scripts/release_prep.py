#!/usr/bin/env python3
"""Prepare a release locally: bump the version files, keep the release notes.

Changes (only files that exist are touched):

- ``src/brkraw_backup/__init__.py``: ``__version__``
- ``pyproject.toml``: ``version`` (kept equal to ``__version__``); with ``--brkraw X.Y.Z`` the
  brkraw requirement becomes ``brkraw>=X.Y.Z,<X.(Y+1)``
- ``CITATION.cff``: ``version:`` and ``date-released:``
- ``README.md``: ``BrkRaw (vX)`` marker, if present
- ``docs/index.md``: the "current release" line, if present
- ``RELEASE_NOTES.md``: first heading, ``Date:`` line, ``## Unreleased`` heading

No Git command and no network. ``--dry-run`` prints a diff and writes nothing.
The contributor list is refreshed with ``scripts/update_contributors.py``
(``--skip-contributors`` leaves it alone).
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
INIT_REL = "src/brkraw_backup/__init__.py"
PYPROJECT_REL = "pyproject.toml"
CITATION_REL = "CITATION.cff"
README_REL = "README.md"
DOCS_INDEX_REL = "docs/index.md"
NOTES_REL = "RELEASE_NOTES.md"
CONTRIBUTORS_REL = "docs/dev/contributors.md"

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")
INIT_RE = r"^__version__(?:\s*:\s*[^=]+)?\s*=\s*['\"][^'\"]+['\"]\s*$"
PYPROJECT_RE = r"^version\s*=\s*['\"][^'\"]+['\"]\s*$"


class ReleasePrepError(Exception):
    pass


def _sub_once(pattern: str, repl: str, text: str, what: str) -> str:
    new_text, count = re.subn(pattern, lambda _m: repl, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise ReleasePrepError(f"Could not find {what}.")
    return new_text


def update_notes(text: str, version: str, previous: str, date: str) -> str:
    lines = text.splitlines(keepends=True)
    if not lines or not re.match(r"^# Release v\S+\s*$", lines[0]):
        raise ReleasePrepError(f"{NOTES_REL} must start with a '# Release vX' heading.")
    lines[0] = f"# Release v{version}\n"
    first = next((i for i, l in enumerate(lines) if l.startswith("## ")), len(lines))
    for i in range(1, first):
        if lines[i].startswith("Date:"):
            lines[i] = f"Date: {date}\n"
            break
    for i, l in enumerate(lines):
        if re.match(r"^## Unreleased\s*$", l, re.IGNORECASE):
            lines[i] = f"## Changes since {previous}\n"
    return "".join(lines)


BRKRAW_RE = re.compile(r"^\d+\.(\d+)\.\d+(?:(?:a|b|rc)\d+)?$")
BRKRAW_REQ_RE = re.compile(r"""(['"])brkraw(?![\w.\-])[^'"]*\1""")


def brkraw_range(brkraw: str) -> str:
    m = BRKRAW_RE.match(brkraw)
    if not m:
        raise ReleasePrepError(f"--brkraw {brkraw!r} is not X.Y.Z or X.Y.ZrcN.")
    major = brkraw.split(".")[0]
    return f">={brkraw},<{major}.{int(m.group(1)) + 1}"


def set_brkraw_requirement(pyproj: str, brkraw: str) -> str:
    rng = brkraw_range(brkraw)
    m = re.search(r"^dependencies\s*=\s*\[.*?\]", pyproj, re.MULTILINE | re.DOTALL)
    if not m or not BRKRAW_REQ_RE.search(m.group(0)):
        raise ReleasePrepError("No brkraw requirement in [project].dependencies.")
    block = BRKRAW_REQ_RE.sub(lambda q: f"{q.group(1)}brkraw{rng}{q.group(1)}", m.group(0), count=1)
    return pyproj[: m.start()] + block + pyproj[m.end():]


def add_requires_note(text: str, rng: str) -> str:
    line = f"Requires brkraw {rng}\n"
    lines = text.splitlines(keepends=True)
    for i, l in enumerate(lines):
        if l.startswith("Requires brkraw "):
            lines[i] = line
            return "".join(lines)
    at = 1
    while at < len(lines) and not lines[at].startswith("## "):
        at += 1
    return "".join(lines[:at] + [line, "\n"] + lines[at:])


def plan_release(root: Path, version: str, date: str, brkraw: Optional[str] = None) -> Tuple[str, Dict[str, Tuple[str, str]], List[str]]:
    if not VERSION_RE.match(version):
        raise ReleasePrepError(f"Version {version!r} is not X.Y.Z or X.Y.Z(a|b|rc)N (no leading 'v').")
    msgs: List[str] = []

    def read(rel: str, required: bool) -> Optional[str]:
        p = root / rel
        if not p.is_file():
            if required:
                raise ReleasePrepError(f"Missing {rel}.")
            msgs.append(f"Note: {rel} not present; skipped.")
            return None
        return p.read_text(encoding="utf-8")

    old: Dict[str, str] = {}
    new: Dict[str, str] = {}
    init = read(INIT_REL, True)
    pyproj = read(PYPROJECT_REL, True)
    assert init is not None and pyproj is not None
    m = re.search(r"^__version__(?:\s*:\s*[^=]+)?\s*=\s*['\"]([^'\"]+)['\"]", init, re.MULTILINE)
    if not m:
        raise ReleasePrepError(f"No __version__ in {INIT_REL}.")
    previous = m.group(1)
    if previous == version:
        raise ReleasePrepError(f"The version is already {version}.")
    old[INIT_REL], old[PYPROJECT_REL] = init, pyproj
    new[INIT_REL] = _sub_once(INIT_RE, f'__version__ = "{version}"', init, "__version__")
    new[PYPROJECT_REL] = _sub_once(PYPROJECT_RE, f'version = "{version}"', pyproj, "version in pyproject.toml")
    if brkraw:
        new[PYPROJECT_REL] = set_brkraw_requirement(new[PYPROJECT_REL], brkraw)

    cff = read(CITATION_REL, False)
    if cff is not None:
        old[CITATION_REL] = cff
        t = _sub_once(r"^version:\s*\"?[0-9A-Za-z.\-]+\"?\s*$", f'version: "{version}"', cff, "version in CITATION.cff")
        new[CITATION_REL] = re.sub(r"^date-released:.*$", f'date-released: "{date}"', t, count=1, flags=re.MULTILINE)
    readme = read(README_REL, False)
    if readme is not None:
        old[README_REL] = readme
        new[README_REL] = re.sub(r"BrkRaw\s+\(v[0-9A-Za-z.\-]+\)", f"BrkRaw (v{version})", readme, count=1)
    idx = read(DOCS_INDEX_REL, False)
    if idx is not None:
        old[DOCS_INDEX_REL] = idx
        kind = "pre-release" if re.search(r"(a|b|rc)\d+$", version) else "release"
        new[DOCS_INDEX_REL] = re.sub(
            r"\(current (?:pre-release|release): [^)]+\)", f"(current {kind}: {version})", idx, count=1
        )
    notes = read(NOTES_REL, False)
    if notes is not None:
        old[NOTES_REL] = notes
        new[NOTES_REL] = update_notes(notes, version, previous, date)
        if brkraw:
            new[NOTES_REL] = add_requires_note(new[NOTES_REL], brkraw_range(brkraw))
    changes = {r: (old[r], new[r]) for r in new if new[r] != old[r]}
    return previous, changes, msgs


def main(argv: Optional[List[str]] = None, root: Optional[Path] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", nargs="?", help="Release version, e.g. 0.3.0 or 0.3.0rc1 (no leading v)")
    ap.add_argument("--version", dest="version_opt", help="Same as the positional version")
    ap.add_argument("--date", default=None, help="Release date YYYY-MM-DD (default: today)")
    ap.add_argument("--brkraw", default=None, metavar="X.Y.Z",
                    help="Set the brkraw requirement to brkraw>=X.Y.Z,<X.(Y+1)")
    ap.add_argument("--skip-contributors", action="store_true", help="Do not refresh docs/dev/contributors.md")
    ap.add_argument("--dry-run", action="store_true", help="Print the changes as a diff; write nothing")
    args = ap.parse_args(argv)
    version = args.version_opt or args.version
    if not version:
        ap.error("a version is required")
    root = root or REPO_ROOT
    date = args.date or dt.date.today().isoformat()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        print(f"error: --date must be YYYY-MM-DD, got {date!r}", file=sys.stderr)
        return 2
    try:
        previous, changes, msgs = plan_release(root, version, date, args.brkraw)
    except ReleasePrepError as exc:
        print(f"error: {exc} Nothing was written.", file=sys.stderr)
        return 1
    for m in msgs:
        print(m)
    if args.dry_run:
        print(f"[dry-run] {previous} -> {version}; would update {len(changes)} file(s):")
        for rel, (o, n) in changes.items():
            sys.stdout.writelines(
                difflib.unified_diff(
                    o.splitlines(keepends=True), n.splitlines(keepends=True),
                    fromfile=f"a/{rel}", tofile=f"b/{rel}", n=0,
                )
            )
        if not args.skip_contributors:
            print(f"[dry-run] would refresh {CONTRIBUTORS_REL} with scripts/update_contributors.py")
        return 0
    for rel, (_o, n) in changes.items():
        (root / rel).write_text(n, encoding="utf-8")
        print(f"Updated {rel}")
    print(f"{previous} -> {version}")
    if not args.skip_contributors:
        cmd = [
            sys.executable, str(root / "scripts" / "update_contributors.py"),
            "--source", "git", "--output", str(root / CONTRIBUTORS_REL),
        ]
        if subprocess.run(cmd, cwd=str(root), check=False).returncode != 0:
            print("error: contributor refresh failed.", file=sys.stderr)
            return 1
        print(f"Updated {CONTRIBUTORS_REL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
