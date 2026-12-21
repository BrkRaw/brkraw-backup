"""Status scan, JSON registry (v2), status table and legacy-cache migration.

Nothing in this module writes to a raw folder or to an archive. The commands
that change files are in actions.py; verification is in verify.py; the status
model and the v1 -> v2 conversion are in model.py.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import json
import logging
import os
from pathlib import Path
import pickle
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Callable

from brkraw.core.formatter import format_data
from brkraw.dataclasses.study import Study

from . import layout, model
from .fingerprint import Fingerprint, raw_fingerprint
from .model import RowState

logger = logging.getLogger("brkraw")


DEFAULT_REGISTRY_NAME = ".brkraw-backup-registry.json"
ProgressReporter = Callable[[int, int, str], None]


@dataclass(frozen=True)
class DatasetSnapshot:
    """What one scan saw for one KEY."""
    key: str
    raw_path: Optional[str]
    raw_is_dataset: bool
    raw_present: bool
    raw_valid: bool
    raw_scan_count: Optional[int]
    raw_fingerprint: Optional[Fingerprint]
    archive_paths: Tuple[str, ...]
    archive_present: bool
    archive_valid: bool
    archive_scan_count: Optional[int]
    issues: Tuple[str, ...]


def _utcnow() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _load_loader(path: Path) -> Tuple[bool, Optional[int]]:
    try:
        study = Study.from_path(path)
    except Exception:
        return False, None
    try:
        scan_count = len(study.avail)
    except Exception:
        scan_count = None
    return True, scan_count


def scan_datasets(
    raw_root: Path,
    archive_root: Path,
    *,
    reporter: Optional[ProgressReporter] = None,
) -> List[DatasetSnapshot]:
    """Look at the raw and archive folders (names, a quick brkraw load, the raw fingerprint).

    This is not a verification: use verify.verify_archive for crc/content checks.
    """
    logger.info("Scan start: raw_root=%s archive_root=%s", raw_root, archive_root)
    raw_datasets = layout.raw_candidates(raw_root)
    raw_other = layout.raw_non_datasets(raw_root)
    archive_all = layout.archive_candidates(archive_root)
    journals = layout.list_journals(archive_root)
    partials = layout.partial_files(archive_root)
    logger.info("Discovered candidates: raw=%d archive=%d", len(raw_datasets), len(archive_all))

    keys = sorted(set(raw_datasets) | set(raw_other) | set(archive_all) | set(journals) | set(partials))
    snapshots: List[DatasetSnapshot] = []

    total = len(keys)
    for idx, key in enumerate(keys, start=1):
        if reporter:
            reporter(idx, total, "scan:datasets")
        is_dataset = key in raw_datasets
        raw_path = raw_datasets.get(key) or raw_other.get(key)
        arc_list = archive_all.get(key, [])
        arc_path = arc_list[0] if arc_list else None

        raw_present = raw_path is not None and raw_path.exists()
        arc_present = arc_path is not None and arc_path.exists()

        raw_valid, raw_scans = False, None
        fp: Optional[Fingerprint] = None
        fp_failed = False
        if raw_present and is_dataset and raw_path is not None:
            raw_valid, raw_scans = _load_loader(raw_path)
            try:
                fp = raw_fingerprint(raw_path)
            except OSError:
                fp_failed = True

        arc_valid, arc_scans = False, None
        if arc_present and arc_path is not None:
            arc_valid, arc_scans = _load_loader(arc_path)

        issues: List[str] = []
        if raw_present and is_dataset and (not raw_valid or fp_failed):
            issues.append("raw_unreadable")
        if raw_present and not is_dataset:
            issues.append("not_a_dataset")
        if arc_present and not arc_valid:
            issues.append("archive_unreadable")
        if raw_present and is_dataset and not arc_present:
            issues.append("archive_missing")
        if not raw_present and arc_present and not arc_valid:
            issues.append("raw_missing")
        if not raw_present and not arc_present and key not in journals:
            issues.append("both_missing")
        if len(arc_list) > 1:
            issues.append("duplicate_archive")
        if key in journals:
            j = journals[key]
            issues.append("unfinished:%s:%s" % (j.get("op"), j.get("step")))
        if key in partials:
            issues.append("partial_file")
        if raw_present and arc_present and raw_valid and arc_valid:
            if raw_scans is not None and arc_scans is not None and raw_scans != arc_scans:
                issues.append("scan_count_mismatch")
        if issues:
            logger.debug("Dataset issues: %s -> %s", key, ",".join(issues))
        snapshots.append(
            DatasetSnapshot(
                key=key,
                raw_path=str(raw_path.resolve(strict=False)) if raw_path else None,
                raw_is_dataset=is_dataset,
                raw_present=raw_present,
                raw_valid=raw_valid,
                raw_scan_count=_safe_int(raw_scans),
                raw_fingerprint=fp,
                archive_paths=tuple(str(p.resolve(strict=False)) for p in arc_list if p.exists()),
                archive_present=arc_present,
                archive_valid=arc_valid,
                archive_scan_count=_safe_int(arc_scans),
                issues=tuple(issues),
            )
        )

    if reporter:
        reporter(total, total, "scan:done")
    logger.info("Scan done: datasets=%d", len(snapshots))
    return snapshots


# --- registry file ---------------------------------------------------------------------------

def read_registry_json(path: Path) -> Tuple[bytes, Dict[str, Any]]:
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("registry must be a JSON object")
    return raw, data


def load_registry(path: Path) -> Dict[str, Any]:
    """The registry as a v2 dict. A v1 file is converted in memory; nothing is written here.

    A missing or unreadable file gives an empty registry (a later write keeps an unreadable
    file under a timestamped .bak name first). A registry from a newer version raises
    model.RegistryError.
    """
    if not path.exists():
        return model.empty_registry()
    try:
        _, data = read_registry_json(path)
    except (OSError, ValueError) as exc:
        logger.warning("Registry unreadable (%s): %s", path, exc)
        return model.empty_registry()
    if model.registry_version(data) == model.REGISTRY_VERSION:
        if not isinstance(data.get("datasets"), dict):
            data["datasets"] = {}
        data.setdefault("last_scan", None)
        return data
    return model.convert_v1_to_v2(data)


def _copy_aside(path: Path, content: bytes, names: Sequence[str]) -> Path:
    """Write `content` to the first of `names` (in path's folder) that does not exist yet."""
    for name in names:
        dest = path.with_name(name)
        try:
            fh = layout.create_exclusive(dest, "wb")
        except FileExistsError:
            continue
        with fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        return dest
    raise FileExistsError("no free name to keep the previous registry next to %s" % path)


def _keep_previous(path: Path) -> None:
    """Before the first write over a v1 or an unreadable file, keep a copy of it (never overwrite one)."""
    if not os.path.lexists(str(path)):
        return
    try:
        content, data = read_registry_json(path)
    except (OSError, ValueError):
        content = path.read_bytes()
        dest = _copy_aside(path, content, ["%s.%s.bak" % (path.name, layout.utc_stamp())])
        logger.warning("Registry unreadable (%s); kept a copy at %s", path, dest)
        return
    if model.registry_version(data) == model.REGISTRY_VERSION:
        return
    stem = path.name[: -len(".json")] if path.name.endswith(".json") else path.name
    names = ["%s.v1.json" % stem, "%s.v1.%s.json" % (stem, layout.utc_stamp())]
    dest = _copy_aside(path, content, names)
    logger.info("Registry v1 kept at %s before writing v2", dest)


def save_registry(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _keep_previous(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = dict(data)
    payload["version"] = model.REGISTRY_VERSION
    payload["updated_at"] = _utcnow()
    with layout.create_new(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)
    logger.debug("Saved registry: %s", path)


def update_registry(
    registry: Dict[str, Any],
    snapshots: Iterable[DatasetSnapshot],
    *,
    raw_root: Path,
    archive_root: Path,
) -> Dict[str, Any]:
    """Put a scan into the registry (in place; pass a copy to keep the original)."""
    registry["version"] = model.REGISTRY_VERSION
    registry.setdefault("created_at", _utcnow())
    registry["raw_root"] = str(raw_root.resolve(strict=False))
    registry["archive_root"] = str(archive_root.resolve(strict=False))
    now = _utcnow()
    registry["last_scan"] = now
    seen = set()
    for snap in snapshots:
        seen.add(snap.key)
        entry = model.ensure_entry(registry, snap.key)
        model.observe_raw(
            entry, snap.raw_path, present=snap.raw_present, fingerprint=snap.raw_fingerprint,
            loadable=snap.raw_valid if snap.raw_present and snap.raw_is_dataset else None,
            scan_count=snap.raw_scan_count, now=now,
        )
        if snap.raw_present and snap.raw_fingerprint is None:   # not a dataset or unreadable: no fingerprint
            for name in ("fingerprint", "bytes", "files"):
                entry["raw"][name] = None
        model.observe_archive(
            entry, snap.archive_paths if snap.archive_present else [],
            loadable=snap.archive_valid, scan_count=snap.archive_scan_count, now=now,
        )
        entry["issues"] = list(snap.issues)
    for key in list(registry.get("datasets", {})):
        if key in seen:
            continue
        entry = model.ensure_entry(registry, key)
        model.observe_raw(entry, None, present=False, now=now)
        model.observe_archive(entry, [], now=now)
        entry["issues"] = ["both_missing"]
    logger.debug("Updated registry entries: %d", len(registry.get("datasets", {})))
    return registry


# --- status rows and table ------------------------------------------------------------------

@dataclass(frozen=True)
class StatusRow:
    key: str
    state: RowState


def build_rows(
    registry: Mapping[str, Any],
    journals: Mapping[str, Mapping[str, Any]],
    partials: Iterable[str],
) -> List[StatusRow]:
    """One row per registry KEY (and per KEY with unfinished work or a partial file), NEXT computed now."""
    datasets = registry.get("datasets")
    if not isinstance(datasets, Mapping):
        datasets = {}
    partial_keys = set(partials)
    rows: List[StatusRow] = []
    for key in sorted(set(datasets) | set(journals) | partial_keys):
        entry = datasets.get(key)
        if not isinstance(entry, Mapping):
            entry = model.new_entry()
        stored = [str(i) for i in (entry.get("issues") or [])]
        issues = model.live_issues(stored, journals.get(key), key in partial_keys)
        rows.append(StatusRow(key, model.row_state(entry, issues)))
    return rows


STATUS_JSON_SCHEMA_VERSION = 1


def status_document(
    registry: Mapping[str, Any],
    journals: Mapping[str, Mapping[str, Any]],
    partials: Iterable[str],
    keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Read-only machine-readable status: WHERE and PROOF come from the same code as the text table."""
    datasets = registry.get("datasets")
    if not isinstance(datasets, Mapping):
        datasets = {}
    wanted = set(keys) if keys else None
    out_rows: Dict[str, Any] = {}
    for row in build_rows(registry, journals, partials):
        if wanted is not None and row.key not in wanted:
            continue
        entry = datasets.get(row.key)
        arc = entry.get("archive") if isinstance(entry, Mapping) else None
        arc = arc if isinstance(arc, Mapping) else {}
        paths = arc.get("paths") or []
        present = bool(arc.get("present")) and bool(paths)
        st = row.state
        out_rows[row.key] = {
            "where": st.where,
            "proof": st.proof,
            "checked_at": st.checked_at,
            "issues": list(st.issues),
            "archive_path": str(paths[0]) if present else None,
            "archive_bytes": arc.get("bytes") if present else None,
            "archive_mtime_ns": arc.get("mtime_ns") if present else None,
        }
    return {
        "schema_version": STATUS_JSON_SCHEMA_VERSION,
        "registry_version": model.REGISTRY_VERSION,
        "last_scan": registry.get("last_scan"),
        "datasets": out_rows,
    }


def _format_bytes(value: Optional[int]) -> str:
    if value is None:
        return "-"
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "?"
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    idx = 0
    while size >= 1024 and idx < len(units) - 1:
        size /= 1024.0
        idx += 1
    if units[idx] in {"B", "KB"}:
        return f"{int(size)}{units[idx]}"
    return f"{size:.1f}{units[idx]}"


def format_time(value: Optional[str], *, with_time: bool = False) -> str:
    if not value:
        return "-"
    try:
        dt = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return str(value)
    # Render in local time for operator friendliness.
    if dt.tzinfo is not None:
        dt = dt.astimezone()
    return dt.strftime("%Y-%m-%d %H:%M" if with_time else "%Y-%m-%d")


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    # Use ASCII dots to keep monospace width predictable across terminals.
    return text[: max_len - 3] + "..."


_NEXT_COLORS = {
    "BACKUP": "blue", "VERIFY": "yellow", "SAFE_TO_DELETE_RAW": "green",
    "DONE": "green", "FIX": "red", "LOST": "red",
}


def _proof_color(proof: str) -> str:
    if proof == "CONTENT_OK":
        return "green"
    if proof in ("CONTENT_PAST", "CONTENT_PAST_NOFP"):
        return "green" if proof == "CONTENT_PAST" else "cyan"
    if proof in ("CRC_OK", "LIST_OK"):
        return "cyan"
    if proof.startswith("FAILED"):
        return "red"
    if proof == "STALE":
        return "yellow"
    return "gray"


def render_status_table(
    rows: Sequence[StatusRow],
    *,
    max_width: Optional[int] = None,
    show_issue_details: bool = False,
) -> str:
    cells: List[Dict[str, Any]] = []
    KEY_CAP = 45   # very long names would blow up the alignment
    for r in rows:
        s = r.state
        cells.append({
            "key": r.key, "where": s.where, "proof": s.proof, "next": s.next,
            "rawsz": _format_bytes(s.raw_bytes), "arcsz": _format_bytes(s.archive_bytes),
            "bkp": format_time(s.backup_at), "cat": format_time(s.checked_at),
            "issues": ",".join(s.issues),
        })

    def width(title: str, col: str) -> int:
        return max(len(title), max((len(str(c[col])) for c in cells), default=1))

    gap = "  "
    where_w, proof_w, next_w = width("WHERE", "where"), width("PROOF", "proof"), width("NEXT", "next")
    rawsz_w, arcsz_w = width("RAW_SZ", "rawsz"), width("ARC_SZ", "arcsz")
    bkp_w, cat_w = width("BACKUP_AT", "bkp"), width("CHECKED_AT", "cat")
    key_w = min(max(max((len(c["key"]) for c in cells), default=0), len("KEY")), KEY_CAP)
    fixed = len(gap) * 7 + where_w + proof_w + next_w + rawsz_w + arcsz_w + bkp_w + cat_w
    if max_width is not None:
        key_w = min(key_w, max(20, max_width - fixed))

    for c in cells:
        token = str(c["next"]).split(":", 1)[0]
        c["key"] = {"value": _truncate(c["key"], key_w), "bold": True, "size": key_w, "align": "left"}
        c["proof"] = {"value": c["proof"], "color": _proof_color(c["proof"]), "size": proof_w, "align": "left"}
        c["next"] = {"value": c["next"], "color": _NEXT_COLORS.get(token, "gray"), "bold": True,
                     "size": next_w, "align": "left"}

    template = (
        f"{{key}}{gap}{{where: <{where_w}}}{gap}{{proof}}{gap}{{next}}{gap}"
        f"{{rawsz: >{rawsz_w}}}{gap}{{arcsz: >{arcsz_w}}}{gap}{{bkp: <{bkp_w}}}{gap}{{cat: <{cat_w}}}"
    )
    header = (
        f"{'KEY': <{key_w}}{gap}{'WHERE': <{where_w}}{gap}{'PROOF': <{proof_w}}{gap}{'NEXT': <{next_w}}{gap}"
        f"{'RAW_SZ': >{rawsz_w}}{gap}{'ARC_SZ': >{arcsz_w}}{gap}{'BACKUP_AT': <{bkp_w}}{gap}"
        f"{'CHECKED_AT': <{cat_w}}"
    )
    sep = "-" * len(header)
    body_lines: List[str] = []
    for c in cells:
        rendered = format_data(c, template, width=None, on_missing="placeholder")
        if rendered:
            body_lines.append(rendered)
        issues = str(c.get("issues") or "").strip()
        if show_issue_details and issues:
            if max_width is not None:
                issues = _truncate(issues, max(0, max_width - 4))
            issues_line = format_data(
                {"label": {"value": "ISSUES", "color": "red", "bold": True}, "text": issues},
                "{label}: {text}", indent=2, width=None, on_missing="placeholder",
            )
            if issues_line:
                body_lines.append(issues_line)
    body = "\n".join(body_lines)
    return "\n".join([header, sep, body]) if body else "\n".join([header, sep])


class _LegacyPlaceholder:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):  # noqa: D401
        # The legacy cache pickles objects from brkraw 0.3.x (e.g. brkraw.lib.backup.NamedTuple).
        # We don't import those modules; instead, hydrate them into a generic placeholder.
        return type(f"Legacy_{module.replace('.', '_')}_{name}", (_LegacyPlaceholder,), {})


def load_legacy_cache(path: Path) -> Optional[object]:
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return _LegacyUnpickler(f).load()
    except Exception:
        return None


def migrate_legacy_cache_to_registry(
    legacy_cache: object,
    registry: Dict[str, Any],
    *,
    archive_root: Path,
    source_path: Path,
    overwrite: bool = False,
    keep_logs: int = 50,
    reporter: Optional[ProgressReporter] = None,
) -> Tuple[Dict[str, Any], int]:
    try:
        raw_n = len(getattr(legacy_cache, "raw_data", []) or [])
        arc_n = len(getattr(legacy_cache, "arc_data", []) or [])
    except Exception:
        raw_n, arc_n = -1, -1
    logger.info("Legacy cache summary: raw_entries=%s archive_entries=%s", raw_n, arc_n)
    datasets = registry.setdefault("datasets", {})
    if not isinstance(datasets, dict):
        datasets = {}
        registry["datasets"] = datasets

    raw_data = getattr(legacy_cache, "raw_data", []) or []
    arc_data = getattr(legacy_cache, "arc_data", []) or []
    log_data = getattr(legacy_cache, "log_data", []) or []

    by_pid: Dict[int, Dict[str, Any]] = {}
    for raw in raw_data:
        try:
            pid = int(getattr(raw, "data_pid", -1))
        except Exception:
            continue
        by_pid.setdefault(pid, {})
        by_pid[pid]["raw"] = {
            "path": getattr(raw, "path", None),
            "garbage": getattr(raw, "garbage", None),
            "removed": getattr(raw, "removed", None),
            "backup": getattr(raw, "backup", None),
        }

    for arc in arc_data:
        try:
            pid = int(getattr(arc, "data_pid", -1))
        except Exception:
            continue
        by_pid.setdefault(pid, {})
        arcs = by_pid[pid].setdefault("archives", [])
        arc_fname = getattr(arc, "path", None)
        arcs.append(
            {
                "filename": arc_fname,
                "path": str((archive_root / arc_fname)) if arc_fname else None,
                "garbage": getattr(arc, "garbage", None),
                "crashed": getattr(arc, "crashed", None),
                "issued": getattr(arc, "issued", None),
            }
        )

    migrated = 0
    items = [item for _, item in sorted(by_pid.items(), key=lambda kv: kv[0])]
    total = len(items)
    if reporter and total:
        reporter(0, total, "migrate:datasets")
    for idx, item in enumerate(items, start=1):
        if reporter:
            reporter(idx, total, "migrate:datasets")
        raw = item.get("raw") or {}
        key = raw.get("path")
        if not isinstance(key, str) or not key.strip():
            continue
        key = os.path.basename(key.strip().replace("\\", "/").rstrip("/")).strip()   # the folder name
        if not key:
            continue

        entry = model.ensure_entry(registry, key)
        datasets = registry["datasets"]

        if "legacy_cache" in entry and not overwrite:
            continue

        legacy_payload: Dict[str, Any] = {
            "source": str(source_path),
            "migrated_at": _utcnow(),
            "raw": raw,
            "archives": item.get("archives", []),
        }
        if keep_logs:
            tail = log_data[-keep_logs:] if isinstance(log_data, list) else []
            legacy_payload["logs_tail"] = [
                {
                    "datetime": getattr(rec, "datetime", None),
                    "method": getattr(rec, "method", None),
                    "message": getattr(rec, "message", None),
                }
                for rec in tail
            ]

        entry["legacy_cache"] = legacy_payload
        migrated += 1

    registry["datasets"] = datasets
    if reporter and total:
        reporter(total, total, "migrate:done")
    registry.setdefault("migrations", [])
    migrations = registry["migrations"]
    if isinstance(migrations, list):
        migrations.append(
            {
                "type": "legacy_pickle_cache",
                "source": str(source_path),
                "migrated_at": _utcnow(),
                "datasets_migrated": migrated,
            }
        )
    return registry, migrated
