"""Status model v2 and registry v2 (pure functions; nothing here writes a file).

WHERE (presence), PROOF (what the archive was shown to hold) and NEXT (what to do) are computed
from the facts stored in a registry row. NEXT is never stored.

Registry v2 row::

    {"raw": {...}, "archive": {...}, "checks": {"list": {...}, "crc": {...}, "content": {...}},
     "history": [...], "backup": {...} | None, "issues": [...]}

`convert_v1_to_v2` turns a 0.1.x / 0.2.0 registry into v2 in memory.
"""
from __future__ import annotations

import copy
import datetime as _dt
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REGISTRY_VERSION = 2
HISTORY_MAX = 20
LEVELS = ("list", "crc", "content")

NEXT_TOKENS = ("BACKUP", "VERIFY", "SAFE_TO_DELETE_RAW", "DONE", "FIX", "LOST")

# Old STATUS names: no aliases, only a hint at the new name.
OLD_NAME_HINTS = {
    "TODO": "BACKUP",
    "NEED_BACKUP": "BACKUP",
    "MISSING": "BACKUP",
    "OK": "VERIFY or SAFE_TO_DELETE_RAW",
    "ARCHIVED": "DONE",
    "RAW_REMOVED": "DONE",
    "UNFINISHED": "FIX",
    "CORRUPT": "FIX",
    "INVALID": "FIX",
    "DUPLICATE": "FIX",
    "MISMATCH": "FIX",
    "UNKNOWN": "FIX",
}

# Scan-time issues that stay on a row after an action (the next scan recomputes all of them).
PERSISTENT_ISSUES = ("duplicate_archive", "raw_unreadable", "not_a_dataset")
_FIX_ORDER = ("partial_file", "duplicate_archive", "archive_unreadable", "raw_unreadable", "not_a_dataset")
_ISSUE_RENAMES = {"archive_corrupt": "archive_unreadable", "raw_invalid": "raw_unreadable"}


class RegistryError(Exception):
    """The registry cannot be used as it is (for example, written by a newer version)."""


def utcnow() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


_MIN_TS = _dt.datetime.min.replace(tzinfo=_dt.timezone.utc)


def parse_ts(value: Any) -> _dt.datetime:
    if not isinstance(value, str) or not value:
        return _MIN_TS
    try:
        dt = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return _MIN_TS
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt


# --- rows ----------------------------------------------------------------------------

def new_entry() -> Dict[str, Any]:
    return {
        "raw": {"present": False, "path": None, "bytes": None, "files": None, "fingerprint": None,
                "loadable": None, "scan_count": None, "seen_at": None},
        "archive": {"present": False, "paths": [], "bytes": None, "mtime_ns": None,
                    "loadable": None, "scan_count": None, "seen_at": None},
        "checks": {},
        "history": [],
        "backup": None,
        "issues": [],
    }


def ensure_entry(registry: Dict[str, Any], key: str) -> Dict[str, Any]:
    """The v2 row of `key` in `registry`, created (or completed) in place."""
    datasets = registry.get("datasets")
    if not isinstance(datasets, dict):
        datasets = {}
        registry["datasets"] = datasets
    entry = datasets.get(key)
    if not isinstance(entry, dict):
        entry = {}
    base = new_entry()
    for name, default in base.items():
        cur = entry.get(name)
        if isinstance(default, dict):
            merged = dict(default)
            if isinstance(cur, dict):
                merged.update(cur)
            entry[name] = merged
        elif name not in entry or (isinstance(default, list) and not isinstance(cur, list)):
            entry[name] = default
    datasets[key] = entry
    return entry


def empty_registry() -> Dict[str, Any]:
    now = utcnow()
    return {"version": REGISTRY_VERSION, "created_at": now, "updated_at": now, "raw_root": None,
            "archive_root": None, "last_scan": None, "datasets": {}}


def registry_version(data: Mapping[str, Any]) -> int:
    version = data.get("version")
    if isinstance(version, int) and not isinstance(version, bool):
        if version > REGISTRY_VERSION:
            raise RegistryError(
                "registry version %d is newer than this brkraw-backup understands (%d)" % (version, REGISTRY_VERSION)
            )
        if version == REGISTRY_VERSION:
            return 2
    return 1


# --- recording facts (callers hold the row) --------------------------------------------

def observe_raw(
    entry: Dict[str, Any],
    path: Optional[str],
    *,
    present: bool = True,
    fingerprint: Optional[Any] = None,
    loadable: Optional[bool] = None,
    scan_count: Optional[int] = None,
    now: Optional[str] = None,
) -> None:
    raw = entry["raw"]
    raw["present"] = bool(present)
    if path is not None:
        raw["path"] = path
    if present:
        raw["fingerprint"] = fingerprint.value if fingerprint is not None else raw.get("fingerprint")
        raw["bytes"] = fingerprint.bytes if fingerprint is not None else raw.get("bytes")
        raw["files"] = fingerprint.files if fingerprint is not None else raw.get("files")
        raw["loadable"] = loadable
        raw["scan_count"] = scan_count
    else:
        # raw.fingerprint is kept: it is the last fingerprint seen (CONTENT_PAST compares with it)
        for name in ("bytes", "files", "loadable", "scan_count"):
            raw[name] = None
    raw["seen_at"] = now or utcnow()


def archive_identity(path: str) -> Tuple[Optional[int], Optional[int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    return int(st.st_size), int(st.st_mtime_ns)


def observe_archive(
    entry: Dict[str, Any],
    paths: Sequence[str],
    *,
    loadable: Optional[bool] = None,
    scan_count: Optional[int] = None,
    now: Optional[str] = None,
) -> None:
    arc = entry["archive"]
    paths = [str(p) for p in paths]
    arc["present"] = bool(paths)
    arc["paths"] = paths
    if paths:
        size, mtime_ns = archive_identity(paths[0])
        arc["bytes"], arc["mtime_ns"] = size, mtime_ns
    else:
        arc["bytes"], arc["mtime_ns"] = None, None
    arc["loadable"] = loadable if paths else None
    arc["scan_count"] = scan_count if paths else None
    arc["seen_at"] = now or utcnow()


def add_history(entry: Dict[str, Any], record: Mapping[str, Any]) -> None:
    hist = entry.setdefault("history", [])
    hist.append(dict(record))
    if len(hist) > HISTORY_MAX:
        del hist[: len(hist) - HISTORY_MAX]


def record_check(entry: Dict[str, Any], record: Mapping[str, Any]) -> None:
    level = record.get("level")
    if level not in LEVELS:
        raise ValueError("unknown check level: %r" % (level,))
    entry.setdefault("checks", {})[level] = dict(record)
    add_history(entry, record)


def record_action(entry: Dict[str, Any], action: str, **fields: Any) -> None:
    rec: Dict[str, Any] = {"action": action, "at": utcnow()}
    rec.update(fields)
    add_history(entry, rec)


def record_backup(entry: Dict[str, Any], archive_path: str, by: str, **fields: Any) -> None:
    entry["backup"] = {"at": utcnow(), "by": by, "archive_path": str(archive_path)}
    record_action(entry, by, archive_path=str(archive_path), **fields)


def reset_issues(entry: Dict[str, Any]) -> None:
    entry["issues"] = [i for i in entry.get("issues", []) if i in PERSISTENT_ISSUES]


# --- WHERE / PROOF / NEXT ---------------------------------------------------------------

@dataclass(frozen=True)
class RowState:
    where: str
    proof: str
    next: str
    checked_at: Optional[str]
    backup_at: Optional[str]
    raw_bytes: Optional[int]
    archive_bytes: Optional[int]
    issues: Tuple[str, ...]

    @property
    def next_token(self) -> str:
        return self.next.split(":", 1)[0]


def compute_where(entry: Mapping[str, Any]) -> str:
    raw = bool((entry.get("raw") or {}).get("present"))
    arc = bool((entry.get("archive") or {}).get("present"))
    if raw and arc:
        return "BOTH"
    if raw:
        return "RAW_ONLY"
    if arc:
        return "ARCHIVE_ONLY"
    return "GONE"


def _same_path(a: Any, b: Any) -> bool:
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    if a == b:
        return True
    return os.path.realpath(a) == os.path.realpath(b)


def check_belongs(record: Mapping[str, Any], archive: Mapping[str, Any]) -> bool:
    """A check belongs to the current archive: same path, size and mtime_ns."""
    paths = archive.get("paths") or []
    if not archive.get("present") or not paths:
        return False
    if record.get("archive_bytes") is None or record.get("archive_mtime_ns") is None:
        return False
    return (
        _same_path(record.get("archive_path"), paths[0])
        and record.get("archive_bytes") == archive.get("bytes")
        and record.get("archive_mtime_ns") == archive.get("mtime_ns")
    )


def compute_proof(entry: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    """(PROOF, checked_at of the check behind it); first match wins (notes/G-0005/proof-order.md).

    1 NONE, 2 FAILED, 3 only passes after the last failure count, 4 content + raw present
    (CONTENT_OK / STALE), 5 content + raw gone (CONTENT_PAST / CONTENT_PAST_NOFP), 6 CRC_OK, 7 LIST_OK.
    """
    arc = entry.get("archive") or {}
    raw = entry.get("raw") or {}
    checks = entry.get("checks") or {}
    recs = [r for r in checks.values()
            if isinstance(r, Mapping) and r.get("level") in LEVELS and check_belongs(r, arc)]
    if not recs:
        return "NONE", None
    recs.sort(key=lambda r: parse_ts(r.get("checked_at")))
    last = recs[-1]
    if not last.get("ok"):
        return "FAILED:%s" % (last.get("reason") or "failed"), last.get("checked_at")
    fails = [parse_ts(r.get("checked_at")) for r in recs if not r.get("ok")]
    last_fail = max(fails) if fails else None
    passing = {r["level"]: r for r in recs
               if r.get("ok") and (last_fail is None or parse_ts(r.get("checked_at")) > last_fail)}
    content = passing.get("content")
    if content is not None:
        fp = content.get("raw_fingerprint")
        if raw.get("present"):
            if fp and fp == raw.get("fingerprint"):
                return "CONTENT_OK", content.get("checked_at")
            return "STALE", content.get("checked_at")
        last_seen = raw.get("fingerprint")
        if fp and (not last_seen or last_seen == fp):
            return "CONTENT_PAST", content.get("checked_at")
        return "CONTENT_PAST_NOFP", content.get("checked_at")
    if "crc" in passing:
        return "CRC_OK", passing["crc"].get("checked_at")
    if "list" in passing:
        return "LIST_OK", passing["list"].get("checked_at")
    return "NONE", None


def compute_next(where: str, proof: str, issues: Sequence[str]) -> str:
    """One value, first match wins (design: notes/G-0005/status-v2.md section 1)."""
    for issue in issues:
        if issue.startswith("unfinished:"):
            return "FIX:" + issue
    for name in _FIX_ORDER:
        if name in issues:
            return "FIX:" + name
    if proof.startswith("FAILED:"):
        return "FIX:" + proof[len("FAILED:"):]
    if where == "RAW_ONLY":
        return "BACKUP"
    if where == "BOTH":
        return "SAFE_TO_DELETE_RAW" if proof == "CONTENT_OK" else "VERIFY"
    if where == "ARCHIVE_ONLY":
        return "DONE" if proof in ("CONTENT_PAST", "CONTENT_PAST_NOFP", "CRC_OK") else "VERIFY"
    return "LOST"


def live_issues(
    stored: Sequence[str],
    journal: Optional[Mapping[str, Any]],
    partial: bool,
) -> List[str]:
    """Stored issues with unfinished work and partial files read live (they change between scans)."""
    out = [i for i in stored if not i.startswith("unfinished:") and i != "partial_file"]
    if journal is not None:
        out.append("unfinished:%s:%s" % (journal.get("op"), journal.get("step")))
    if partial:
        out.append("partial_file")
    return out


def row_state(entry: Mapping[str, Any], issues: Optional[Sequence[str]] = None) -> RowState:
    if issues is None:
        issues = [str(i) for i in (entry.get("issues") or [])]
    where = compute_where(entry)
    proof, checked_at = compute_proof(entry)
    raw = entry.get("raw") or {}
    arc = entry.get("archive") or {}
    backup = entry.get("backup")
    return RowState(
        where=where,
        proof=proof,
        next=compute_next(where, proof, issues),
        checked_at=checked_at,
        backup_at=backup.get("at") if isinstance(backup, Mapping) else None,
        raw_bytes=raw.get("bytes") if raw.get("present") else None,
        archive_bytes=arc.get("bytes") if arc.get("present") else None,
        issues=tuple(issues),
    )


def parse_status_filter(text: str) -> Tuple[List[str], List[str]]:
    """(tokens, messages). Messages are set when a token is not a NEXT value (empty tokens: unknown)."""
    tokens: List[str] = []
    problems: List[str] = []
    for raw_token in text.split(","):
        token = raw_token.strip().upper()
        if not token:
            continue
        if token in NEXT_TOKENS:
            tokens.append(token)
            continue
        hint = OLD_NAME_HINTS.get(token)
        if hint:
            problems.append("%s is an old status name; use %s" % (token, hint))
        else:
            problems.append("unknown status %s" % token)
    return tokens, problems


# --- v1 -> v2 ---------------------------------------------------------------------------

StatFn = Callable[[str], Tuple[Optional[int], Optional[int]]]


def v1_verify_label(entry: Any) -> str:
    """'crc:OK', 'content:FAIL' or '-' from a v1 row's single verify record."""
    if not isinstance(entry, Mapping):
        return "-"
    v = entry.get("verify")
    if not isinstance(v, Mapping) or not v.get("level"):
        return "-"
    return "%s:%s" % (v.get("level"), "OK" if v.get("ok") else "FAIL")


def _int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_legacy_row(key: str, entry: Mapping[str, Any]) -> bool:
    if "legacy_cache" not in entry:
        return False
    snapshot_fields = ("raw_present", "archive_present", "status", "verify", "last_backup", "last_scan")
    return not any(f in entry for f in snapshot_fields)


def _folder_name(key: str) -> str:
    return os.path.basename(str(key).replace("\\", "/").rstrip("/")).strip()


def _convert_row(entry: Mapping[str, Any], stat: StatFn) -> Dict[str, Any]:
    row = new_entry()
    seen = entry.get("last_scan")
    raw_present = bool(entry.get("raw_present"))
    arc_present = bool(entry.get("archive_present"))
    row["raw"].update(
        present=raw_present, path=entry.get("raw_path"), bytes=_int(entry.get("raw_bytes")),
        loadable=(bool(entry.get("raw_valid")) if raw_present else None),
        scan_count=_int(entry.get("raw_scan_count")), seen_at=seen,
    )
    arc_path = entry.get("archive_path")
    arc = row["archive"]
    arc.update(
        present=arc_present, paths=[arc_path] if isinstance(arc_path, str) and arc_path else [],
        bytes=_int(entry.get("archive_bytes")) if arc_present else None,
        loadable=(bool(entry.get("archive_valid")) if arc_present else None),
        scan_count=_int(entry.get("archive_scan_count")), seen_at=seen,
    )
    if arc_present and arc["paths"]:
        size, mtime_ns = stat(arc["paths"][0])
        if size is not None:
            arc["bytes"] = size
        arc["mtime_ns"] = mtime_ns

    history: List[Dict[str, Any]] = []
    lb = entry.get("last_backup")
    if lb:
        row["backup"] = {"at": lb, "by": "create", "archive_path": entry.get("last_backup_archive_path")}
        history.append({"action": "create", "at": lb, "archive_path": entry.get("last_backup_archive_path")})
    if entry.get("last_repair"):
        history.append({"action": "repair", "at": entry.get("last_repair"),
                        "trash_path": entry.get("last_repair_trash_path")})
    if entry.get("removed_at"):
        history.append({"action": "remove", "at": entry.get("removed_at"),
                        "trash_path": entry.get("removed_trash_path")})
    if entry.get("purged_at"):
        history.append({"action": "purge", "at": entry.get("purged_at")})
    v = entry.get("verify")
    if isinstance(v, Mapping) and v.get("level") in LEVELS:
        vpath = v.get("archive_path")
        size, mtime_ns = stat(vpath) if isinstance(vpath, str) and vpath else (None, None)
        rec: Dict[str, Any] = {
            "level": v.get("level"), "ok": bool(v.get("ok")), "reason": v.get("reason"),
            "checked_at": v.get("checked_at"), "archive_path": vpath,
            "archive_bytes": size, "archive_mtime_ns": mtime_ns,
        }
        if rec["level"] == "content":
            rec["raw_fingerprint"] = None   # v1 recorded none: STALE while raw is present, CONTENT_PAST_NOFP when gone
        row["checks"][rec["level"]] = rec
        history.append(dict(rec))
    history.sort(key=lambda r: parse_ts(r.get("at") or r.get("checked_at")))
    row["history"] = history[-HISTORY_MAX:]

    issues = entry.get("issues") or []
    if isinstance(issues, (list, tuple)):
        row["issues"] = [_ISSUE_RENAMES.get(str(i), str(i)) for i in issues]
    elif isinstance(issues, str):
        row["issues"] = [_ISSUE_RENAMES.get(issues, issues)]
    if "legacy_cache" in entry:
        row["legacy_cache"] = copy.deepcopy(entry["legacy_cache"])
    return row


def _default_stat(path: str) -> Tuple[Optional[int], Optional[int]]:
    return archive_identity(path)


def convert_v1_to_v2(old: Mapping[str, Any], *, stat: StatFn = _default_stat) -> Dict[str, Any]:
    """A v2 registry from a 0.1.x / 0.2.0 one. The input is not changed; v2 input comes back as a copy."""
    if registry_version(old) == 2:
        return copy.deepcopy(dict(old))
    now = utcnow()
    out: Dict[str, Any] = {
        "version": REGISTRY_VERSION,
        "created_at": old.get("created_at") or now,
        "updated_at": old.get("updated_at") or now,
        "raw_root": old.get("raw_root"),
        "archive_root": old.get("archive_root"),
        "last_scan": None,
        "datasets": {},
    }
    if isinstance(old.get("migrations"), list):
        out["migrations"] = copy.deepcopy(old["migrations"])
    datasets = old.get("datasets")
    if not isinstance(datasets, Mapping):
        return out
    legacy_rows: List[Tuple[str, Mapping[str, Any]]] = []
    scans: List[str] = []
    for key in sorted(datasets):
        entry = datasets[key]
        if not isinstance(entry, Mapping):
            continue
        if _is_legacy_row(key, entry):
            legacy_rows.append((key, entry))
            continue
        out["datasets"][key] = _convert_row(entry, stat)
        if isinstance(entry.get("last_scan"), str):
            scans.append(entry["last_scan"])
    for key, entry in legacy_rows:
        name = _folder_name(key)
        if not name:
            continue
        row = out["datasets"].get(name)
        if row is None:
            row = new_entry()
            out["datasets"][name] = row
        payload = copy.deepcopy(entry.get("legacy_cache"))
        if isinstance(payload, dict) and name != key:
            payload.setdefault("original_key", key)
        existing = row.get("legacy_cache")
        if isinstance(existing, dict):
            existing.setdefault("merged_from", []).append(payload)
        else:
            row["legacy_cache"] = payload
    out["last_scan"] = max(scans) if scans else None
    return out
