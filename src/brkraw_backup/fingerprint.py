"""Raw folder fingerprint (status model v2).

sha256 over the sorted lines ``<relpath>\\t<size>\\t<mtime_ns>`` of every regular file under the
raw folder; a symbolic link is recorded as ``<relpath>\\tlink\\t<target>`` and never followed.
Nothing here writes anything.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import stat as _stat
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Fingerprint:
    value: str   # "sha256:<hex>"
    files: int   # regular files
    bytes: int   # their total size


def _raise(exc: OSError) -> None:
    raise exc


def raw_fingerprint(path: Path) -> Fingerprint:
    """Fingerprint of the folder at `path`. Raises OSError when a folder or file cannot be read."""
    root = Path(path)
    lines: List[str] = []
    files = 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise, followlinks=False):
        dirnames.sort()
        base = Path(dirpath)
        for name in dirnames:
            full = base / name
            if full.is_symlink():  # os.walk lists a link to a folder here but does not enter it
                lines.append("%s\tlink\t%s" % (full.relative_to(root).as_posix(), os.readlink(full)))
        for name in filenames:
            full = base / name
            rel = full.relative_to(root).as_posix()
            st = os.lstat(full)
            if _stat.S_ISLNK(st.st_mode):
                lines.append("%s\tlink\t%s" % (rel, os.readlink(full)))
            elif _stat.S_ISREG(st.st_mode):
                lines.append("%s\t%d\t%d" % (rel, st.st_size, st.st_mtime_ns))
                files += 1
                total += int(st.st_size)
    lines.sort()
    digest = hashlib.sha256("\n".join(lines).encode("utf-8", "surrogateescape")).hexdigest()
    return Fingerprint("sha256:" + digest, files, total)
