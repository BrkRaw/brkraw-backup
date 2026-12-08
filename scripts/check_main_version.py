#!/usr/bin/env python3
"""Refuse a prerelease package version on main (stdlib only).

main keeps only final releases (X.Y.Z). Exits 1 when the version read from
src/brkraw_backup/__init__.py is a prerelease, dev or post release.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INIT_REL = "src/brkraw_backup/__init__.py"
FINAL_RE = re.compile(r"^\d+(?:\.\d+)*$")


def read_version(root: Path = REPO_ROOT) -> str:
    text = (root / INIT_REL).read_text(encoding="utf-8").lstrip("﻿")
    m = re.search(r"^__version__(?:\s*:\s*[^=]+)?\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
    if not m:
        raise SystemExit(f"no __version__ in {INIT_REL}")
    return m.group(1)


def is_final(version: str) -> bool:
    return bool(FINAL_RE.match(version.strip()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default=None, help="Version to check instead of reading the package")
    a = ap.parse_args(argv)
    version = a.version if a.version is not None else read_version()
    if not is_final(version):
        print(
            f"check_main_version: FAIL: version {version!r} is not a final release; "
            "main keeps only final releases, prereleases belong on release/X.Y.Z",
            file=sys.stderr,
        )
        return 1
    print(f"check_main_version: OK {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
