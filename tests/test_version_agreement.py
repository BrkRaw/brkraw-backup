"""The package __version__ must agree with pyproject.toml."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _match(path, pattern):
    text = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(pattern, text, re.MULTILINE)
    assert m, f"no version found in {path}"
    return m.group(1)


def test_version_matches_pyproject():
    py = _match("pyproject.toml", r'^version\s*=\s*"([^"]+)"')
    mod = _match("src/brkraw_backup/__init__.py", r'^__version__\s*=\s*"([^"]+)"')
    assert py == mod, f"pyproject {py} != __version__ {mod}"
