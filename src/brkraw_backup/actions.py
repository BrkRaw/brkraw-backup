"""Commands that change files (0.2.0): create, repair, remove, purge.

Safety rules (BRK-0053 (5)):
- Nothing here deletes or changes a raw folder. Raw is only read.
- `create` never touches an existing archive. It writes `<key>.zip.partial`,
  verifies it at `content` level and only then puts it in place (no overwrite).
- `repair KEY` keeps a journal, writes and verifies `<key>.zip.partial`, puts a
  copy of the old archive in the trash (hard link, or copy + byte compare), and
  only then swaps the new file in with `os.replace`. The archive path always holds
  a whole archive. It refuses without raw.
- `remove KEY` only moves the archive into the trash (one `os.replace`).
- `purge KEY` only deletes trash generations, after confirmation.
- Every KEY of a call is checked before anything changes; there is no
  "all archives" default for repair/remove/purge.

`_step_hook` lets tests stop a run right after any journal step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import filecmp
import os
from pathlib import Path
import shutil
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import layout, model
from .fingerprint import Fingerprint, raw_fingerprint
from .verify import VerifyResult, verify_archive

REPAIR_STEPS = layout.REPAIR_STEPS
REMOVE_STEPS = layout.REMOVE_STEPS

# Test hook: called as _step_hook(op, key, step) after each journal step is written.
_step_hook: Optional[Callable[[str, str, str], None]] = None

# record(key, update): update(entry) changes that KEY's registry row; the caller saves the registry.
Recorder = Callable[[str, Callable[[Dict[str, Any]], None]], None]
ProgressReporter = Callable[[int, int, str], None]


NOT_A_DATASET = "not_a_dataset (no subject file); create never archives it"


class TargetError(Exception):
    def __init__(self, problems: Sequence[str]):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


class OperationError(Exception):
    """A step failed in a way that leaves the journal for a later run."""


class RawFileError(Exception):
    """A raw file could not be read (broken symbolic link, permission, vanished)."""

    def __init__(self, rel: str):
        super().__init__("unreadable_raw_file:%s" % rel)
        self.rel = rel


@dataclass
class Target:
    key: str
    raw_path: Optional[Path] = None
    archive_path: Optional[Path] = None
    journal: Optional[Dict[str, Any]] = None
    skip: Optional[str] = None
    generations: List[Path] = field(default_factory=list)


@dataclass
class OpResult:
    key: str
    ok: bool
    message: str
    verify: Optional[VerifyResult] = None
    archive_path: Optional[Path] = None
    trash_path: Optional[Path] = None
    deleted: List[Path] = field(default_factory=list)


# --- target checks -----------------------------------------------------------

def _unique(keys: Sequence[str]) -> List[str]:
    out: List[str] = []
    for k in keys:
        if k not in out:
            out.append(k)
    return out


def _archive_problem(archive_root: Path, path: Path) -> Optional[str]:
    if path.is_symlink():
        return "archive is a symbolic link (%s)" % path.name
    try:
        parent = path.resolve(strict=True).parent
    except OSError:
        return "archive not found (%s)" % path.name
    if parent != archive_root.resolve(strict=False):
        return "archive is outside the archive folder (%s)" % path.name
    return None


def resolve_targets(
    op: str,
    keys: Sequence[str],
    *,
    raw_root: Optional[Path],
    archive_root: Path,
    path: Optional[str] = None,
) -> List[Target]:
    """Check every KEY for `op` before anything changes. Raise TargetError listing all problems."""
    problems: List[str] = []
    keys = _unique(list(keys))
    if not keys:
        raise TargetError(["name at least one KEY (there is no all-archives default for %s)" % op])
    if path is not None and len(keys) != 1:
        problems.append("--path needs exactly one KEY")
    raws = layout.raw_candidates(raw_root) if raw_root is not None else {}
    not_datasets = layout.raw_non_datasets(raw_root) if raw_root is not None else {}
    arcs = layout.archive_candidates(archive_root)
    targets: List[Target] = []

    for key in keys:
        bad = layout.check_key(key)
        if bad:
            problems.append("%s: %s" % (key, bad))
            continue
        t = Target(key=key, raw_path=raws.get(key))
        journal = layout.read_journal(archive_root, key)
        if journal is not None:
            jp = layout.journal_problem(archive_root, key, journal)
            if jp:
                problems.append(
                    "%s: %s; nothing was changed. Check %s by hand"
                    % (key, jp, layout.journal_path(archive_root, key))
                )
                continue
            if op == "purge" or journal.get("op") != op:
                problems.append(
                    "%s: unfinished %s (step %s); run `brkraw backup %s %s` first"
                    % (key, journal.get("op"), journal.get("step"), journal.get("op"), key)
                )
                continue
            t.journal = journal

        cands = list(arcs.get(key, []))
        if path is not None:
            chosen = Path(path).expanduser()
            if not chosen.is_absolute():
                chosen = archive_root / chosen
            match = [c for c in cands if c.resolve(strict=False) == chosen.resolve(strict=False)]
            if not match:
                problems.append("%s: --path is not an archive of this key: %s" % (key, path))
                continue
            cands = match
        if len(cands) > 1 and op != "purge":
            problems.append(
                "%s: duplicate_archive (%s); pass --path to choose one"
                % (key, ", ".join(c.name for c in cands))
            )
            continue
        if cands:
            t.archive_path = cands[0]
            if op in ("repair", "remove"):
                ap = _archive_problem(archive_root, t.archive_path)
                if ap:
                    problems.append("%s: %s" % (key, ap))
                    continue

        if op in ("repair", "remove", "purge"):
            tp = layout.trash_link_problem(archive_root, key)
            if tp:
                problems.append("%s: %s" % (key, tp))
                continue

        if op == "create":
            if t.raw_path is None and key in not_datasets:
                t.raw_path = not_datasets[key]
                t.skip = NOT_A_DATASET
            elif t.raw_path is None:
                problems.append("%s: no raw folder with this name" % key)
                continue
            elif t.archive_path is not None:
                t.skip = "archive exists (%s)" % t.archive_path.name
        elif op == "repair":
            if t.journal is None and t.archive_path is not None and t.archive_path.name.endswith("PvDatasets"):
                problems.append(
                    "%s: the only archive is a .PvDatasets export (%s); repair would write zip bytes under that name. "
                    "Nothing changed; use `brkraw backup create` after moving it away, or pass --path to a .zip"
                    % (key, t.archive_path.name)
                )
                continue
            swapped = t.journal is not None and layout.REPAIR_STEPS.index(str(t.journal.get("step"))) >= \
                layout.REPAIR_STEPS.index("replaced")
            if t.raw_path is None and not swapped:
                problems.append("%s: raw folder missing; repair needs raw (nothing changed)" % key)
                continue
            if t.archive_path is None and t.journal is None:
                problems.append("%s: no archive to repair; use `brkraw backup create %s`" % (key, key))
                continue
            if t.journal is not None:
                t.archive_path = Path(str(t.journal.get("archive_path")))
        elif op == "remove":
            if t.journal is not None:
                t.archive_path = Path(str(t.journal.get("archive_path")))
            elif t.archive_path is None:
                problems.append("%s: no archive with this name" % key)
                continue
        elif op == "purge":
            gens = layout.trash_generations(archive_root, key)
            links = [g.name for g in gens if g.is_symlink() or not g.is_dir()]
            if links:
                problems.append("%s: trash entries that are not plain folders: %s" % (key, ", ".join(links)))
                continue
            if not gens:
                problems.append("%s: nothing in the trash for this key" % key)
                continue
            t.generations = gens
        targets.append(t)

    if problems:
        raise TargetError(problems)
    return targets


def plan_create_all(raw_root: Path, archive_root: Path) -> List[Target]:
    """Every raw folder without any archive, partial-free and journal-free."""
    arcs = layout.archive_candidates(archive_root)
    journals = layout.list_journals(archive_root)
    out: List[Target] = []
    for key, raw in layout.raw_candidates(raw_root).items():
        if key in arcs:
            continue
        t = Target(key=key, raw_path=raw)
        if key in journals:
            t.skip = "unfinished %s" % journals[key].get("op")
        out.append(t)
    for key, raw in layout.raw_non_datasets(raw_root).items():
        if key not in arcs:
            out.append(Target(key=key, raw_path=raw, skip=NOT_A_DATASET))
    return sorted(out, key=lambda x: x.key)


# --- writing a zip -----------------------------------------------------------

def _walk_files(root: Path) -> List[tuple]:
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            files.append((full, full.relative_to(root).as_posix()))
    return files


_ZIP_MIN = (1980, 1, 1, 0, 0, 0)


def _zip_date(mtime: float) -> tuple:
    try:
        dt = tuple(time.localtime(mtime)[:6])
    except (OverflowError, OSError, ValueError):
        return _ZIP_MIN
    if dt[0] < 1980 or dt[0] > 2107:
        return _ZIP_MIN
    return dt


def _add_member(zf: zipfile.ZipFile, full: Path, arcname: str) -> None:
    st = os.stat(full)
    date = _zip_date(st.st_mtime)
    zi = zipfile.ZipInfo(arcname, date)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = (st.st_mode & 0xFFFF) << 16
    zi.file_size = st.st_size
    with open(full, "rb") as src, zf.open(zi, "w", force_zip64=st.st_size >= zipfile.ZIP64_LIMIT) as dst:
        shutil.copyfileobj(src, dst, 1 << 20)


def write_zip(raw_path: Path, dest: Path, *, root_name: str, reporter: Optional[ProgressReporter] = None) -> int:
    """Write a new zip of raw_path at dest (truncating dest), members under root_name/.

    Member dates before 1980 (or after 2107) are stored as the zip minimum date; the CRC is what
    verify compares. A raw file that cannot be read raises RawFileError.
    """
    files = _walk_files(raw_path)
    total = len(files)
    with layout.create_new(dest, "wb") as fh:
        with zipfile.ZipFile(fh, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, (full, rel) in enumerate(files, start=1):
                if reporter:
                    reporter(idx, total, "zip:write")
                try:
                    _add_member(zf, full, "%s/%s" % (root_name, rel))
                except OSError:
                    raise RawFileError(rel)
        fh.flush()
        os.fsync(fh.fileno())
    return total


def _place_new(partial: Path, dest: Path) -> None:
    """Move partial to dest without ever overwriting an existing dest.

    Preferred: hard-link partial as dest (fails if dest exists), then drop the
    partial name. Where hard links are not supported, first claim dest with an
    exclusive create (fails if any entry, even a dangling link, exists), then
    replace that empty placeholder with the partial.
    """
    appeared = OperationError("%s appeared while writing; left %s in place" % (dest.name, partial.name))
    try:
        os.link(partial, dest)
    except FileExistsError:
        raise appeared
    except OSError:
        try:
            fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            raise appeared
        os.close(fd)
        os.replace(partial, dest)
        layout.fsync_dir(dest.parent)
        return
    partial.unlink()
    layout.fsync_dir(dest.parent)


# --- registry rows -------------------------------------------------------------

def _note_backup(
    entry: Dict[str, Any], by: str, raw_path: Optional[Path], archive: Path, res: VerifyResult, fp: Optional[Fingerprint],
    **fields: Any,
) -> None:
    """A new archive is in place and was checked: update where, backup and the check."""
    now = layout.utcnow()
    if raw_path is not None:
        model.observe_raw(entry, str(raw_path), present=True, fingerprint=fp, now=now)
    model.observe_archive(entry, [str(archive)], now=now)
    fp_value = fp.value if (fp is not None and res.level == "content") else None
    model.record_check(entry, res.as_record(archive, raw_fingerprint=fp_value))
    model.record_backup(entry, str(archive), by, **fields)
    model.reset_issues(entry)


# --- create ------------------------------------------------------------------

def create_one(
    t: Target,
    archive_root: Path,
    record: Recorder,
    *,
    dry_run: bool,
    reporter: Optional[ProgressReporter] = None,
) -> OpResult:
    assert t.raw_path is not None
    dest = archive_root / ("%s.zip" % t.key)
    partial = layout.partial_path(archive_root, t.key)
    if t.skip:
        return OpResult(t.key, True, "skipped: %s" % t.skip)
    if dry_run:
        return OpResult(t.key, True, "would create %s (then verify content)" % dest.name, archive_path=dest)
    archive_root.mkdir(parents=True, exist_ok=True)
    try:
        fp = raw_fingerprint(t.raw_path)
    except OSError as exc:
        return OpResult(t.key, False, "raw folder could not be read (%s); nothing created" % type(exc).__name__)
    raw_path = t.raw_path
    try:
        write_zip(t.raw_path, partial, root_name=t.key, reporter=reporter)
        res = verify_archive(partial, t.raw_path, level="content")
        if not res.ok:
            partial.unlink()
            return OpResult(t.key, False, "new archive failed content verify: %s" % res.reason, verify=res)
        _place_new(partial, dest)

        def update(entry: Dict[str, Any]) -> None:
            _note_backup(entry, "create", raw_path, dest, res, fp)

        record(t.key, update)
    except Exception as exc:  # one KEY failing never stops the others; its .partial goes away
        try:
            partial.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
        if isinstance(exc, RawFileError):
            why = str(exc)
        else:
            why = "%s: %s" % (type(exc).__name__, exc)
        return OpResult(t.key, False, "create failed (%s); %s removed" % (why, partial.name))
    return OpResult(t.key, True, "created %s (content verified)" % dest.name, verify=res, archive_path=dest)


# --- repair ------------------------------------------------------------------

def _step(archive_root: Path, journal: Dict[str, Any], step: str) -> None:
    journal["step"] = step
    layout.write_journal(archive_root, journal)
    if _step_hook is not None:
        _step_hook(str(journal["op"]), str(journal["key"]), step)


def _reached(journal: Dict[str, Any], steps: Sequence[str], step: str) -> bool:
    cur = journal.get("step")
    if cur not in steps:
        return False
    return steps.index(cur) >= steps.index(step)


def _trash_copy(archive: Path, archive_root: Path, gen: Path) -> Path:
    gen = layout.make_generation(archive_root, gen)
    dest = gen / archive.name
    try:
        os.link(archive, dest)
    except OSError:
        shutil.copy2(archive, dest)
        if not filecmp.cmp(str(archive), str(dest), shallow=False):
            raise OperationError("trash copy of %s differs from the archive" % archive.name)
        with open(dest, "rb") as fh:
            os.fsync(fh.fileno())
    layout.fsync_dir(gen)
    return dest


def _holder(archive: Path, trash_copy: Any) -> str:
    """Which file is at the archive path after an interrupted swap: the OLD (same bytes as the trash copy) or the NEW one."""
    try:
        if trash_copy and Path(str(trash_copy)).is_file():
            return "OLD" if filecmp.cmp(str(archive), str(trash_copy), shallow=False) else "NEW"
    except OSError:
        pass
    return "unknown (old or new)"


def repair_one(
    t: Target,
    archive_root: Path,
    record: Recorder,
    *,
    dry_run: bool,
    reporter: Optional[ProgressReporter] = None,
) -> OpResult:
    assert t.archive_path is not None
    partial = layout.partial_path(archive_root, t.key)
    if dry_run:
        return OpResult(
            t.key, True,
            "would rebuild %s from raw into %s, verify content, keep the old archive in %s/%s/<UTC>/, then replace"
            % (t.archive_path.name, partial.name, layout.TRASH_DIR, t.key),
            archive_path=t.archive_path,
        )
    journal = t.journal
    if journal is None:
        journal = {
            "version": 1, "op": "repair", "key": t.key, "step": None,
            "archive_path": str(t.archive_path), "partial_path": str(partial),
            "trash_path": None, "started_at": layout.utcnow(),
        }
        _step(archive_root, journal, "started")
    archive = Path(str(journal["archive_path"]))
    partial = Path(str(journal["partial_path"]))
    res: Optional[VerifyResult] = None
    fp: Optional[Fingerprint] = None
    # Decide from the journal as it was read, before any step below rewrites it.
    old_trash = journal.get("trash_path")
    at_trash = _reached(journal, REPAIR_STEPS, "trash_copied")
    have_trash = bool(
        _reached(journal, REPAIR_STEPS, "trash_copied") and old_trash and Path(str(old_trash)).is_file()
    )

    if not _reached(journal, REPAIR_STEPS, "replaced"):
        assert t.raw_path is not None
        fp = raw_fingerprint(t.raw_path)
        write_zip(t.raw_path, partial, root_name=t.key, reporter=reporter)
        if not at_trash:  # never move a journal back from trash_copied
            _step(archive_root, journal, "partial_written")
        res = verify_archive(partial, t.raw_path, level="content")
        if not res.ok:
            partial.unlink()
            if at_trash:
                holder = _holder(archive, old_trash)
                return OpResult(
                    t.key, False,
                    "rebuilt archive failed content verify (%s); %s now holds the %s archive; journal kept "
                    "(the old archive is in the trash: %s). Fix the cause and run repair again"
                    % (res.reason, archive.name, holder, old_trash),
                    verify=res,
                )
            layout.drop_journal(archive_root, t.key)
            return OpResult(t.key, False, "rebuilt archive failed content verify (%s); old archive unchanged" % res.reason, verify=res)
        if not at_trash:
            _step(archive_root, journal, "partial_verified")
        if not have_trash:
            if not archive.is_file():
                raise OperationError("%s: archive missing before the trash copy; journal kept" % t.key)
            if not journal.get("trash_path"):
                # Record the generation folder in the journal before it is created.
                journal["trash_path"] = str(layout.plan_generation(archive_root, t.key) / archive.name)
                layout.write_journal(archive_root, journal)
            journal["trash_path"] = str(_trash_copy(archive, archive_root, Path(str(journal["trash_path"])).parent))
        _step(archive_root, journal, "trash_copied")
        os.replace(partial, archive)
        layout.fsync_dir(archive.parent)
        _step(archive_root, journal, "replaced")

    note = ""
    if res is None:
        # Resumed after the swap: the new archive was content-verified before it was
        # put in place. Raw may have changed since, so finish on a whole-archive (crc)
        # check instead of comparing with raw again, and say so.
        if t.raw_path is None:
            crc = verify_archive(archive, level="crc")
            if not crc.ok:
                raise OperationError("%s: archive after replace failed crc verify (%s); journal kept" % (t.key, crc.reason))
            note = "; raw folder not present: finished on a crc check of the archive"
            res = crc
        else:
            fp = raw_fingerprint(t.raw_path)
            res = verify_archive(archive, t.raw_path, level="content")
            if not res.ok:
                crc = verify_archive(archive, level="crc")
                if not crc.ok:
                    raise OperationError("%s: archive after replace failed crc verify (%s); journal kept" % (t.key, crc.reason))
                note = "; raw changed since the archive was rebuilt (%s): run repair again to include it" % res.reason
                res = crc
    if not _reached(journal, REPAIR_STEPS, "registry_updated"):
        final, raw_path, trash_path = res, t.raw_path, journal.get("trash_path")

        def update(entry: Dict[str, Any]) -> None:
            _note_backup(entry, "repair", raw_path, archive, final, fp, trash_path=trash_path)

        record(t.key, update)
        _step(archive_root, journal, "registry_updated")
    layout.drop_journal(archive_root, t.key)
    trash = journal.get("trash_path")
    return OpResult(t.key, True, "repaired %s (%s verified; old copy in trash)%s" % (archive.name, res.level, note),
                    verify=res, archive_path=archive, trash_path=Path(trash) if trash else None)


# --- remove ------------------------------------------------------------------

def remove_one(t: Target, archive_root: Path, record: Recorder, *, dry_run: bool) -> OpResult:
    assert t.archive_path is not None
    if dry_run:
        return OpResult(t.key, True, "would move %s into %s/%s/<UTC>/" % (t.archive_path.name, layout.TRASH_DIR, t.key),
                        archive_path=t.archive_path)
    journal = t.journal
    if journal is None:
        journal = {
            "version": 1, "op": "remove", "key": t.key, "step": None,
            "archive_path": str(t.archive_path), "trash_path": None, "started_at": layout.utcnow(),
        }
        gen = layout.plan_generation(archive_root, t.key)
        journal["trash_path"] = str(gen / t.archive_path.name)
        _step(archive_root, journal, "started")   # the generation folder is named in the journal first
        layout.make_generation(archive_root, gen)
    archive = Path(str(journal["archive_path"]))
    trash = Path(str(journal["trash_path"]))

    if not _reached(journal, REMOVE_STEPS, "moved"):
        if archive.exists() and not trash.exists():
            trash.parent.mkdir(parents=True, exist_ok=True)
            os.replace(archive, trash)
            layout.fsync_dir(archive.parent)
            layout.fsync_dir(trash.parent)
        elif archive.exists() and trash.exists():
            raise OperationError("%s: both the archive and its trash copy exist; journal kept" % t.key)
        elif not trash.exists():
            raise OperationError("%s: neither the archive nor its trash copy exists; journal kept" % t.key)
        _step(archive_root, journal, "moved")
    if not _reached(journal, REMOVE_STEPS, "registry_updated"):
        key = t.key

        def update(entry: Dict[str, Any]) -> None:
            remaining = [str(p) for p in layout.archive_candidates(archive_root).get(key, []) if p != archive]
            model.observe_archive(entry, remaining)
            model.record_action(entry, "remove", archive_path=str(archive), trash_path=str(trash))

        record(t.key, update)
        _step(archive_root, journal, "registry_updated")
    layout.drop_journal(archive_root, t.key)
    return OpResult(t.key, True, "moved %s to the trash" % archive.name, archive_path=archive, trash_path=trash)


# --- purge -------------------------------------------------------------------

def tree_bytes(path: Path) -> int:
    total = 0
    for dirpath, _d, filenames in os.walk(path):
        for n in filenames:
            try:
                total += (Path(dirpath) / n).lstat().st_size
            except OSError:
                pass
    return total


def purge_one(t: Target, archive_root: Path, record: Recorder, *, dry_run: bool) -> OpResult:
    kdir = layout.trash_key_dir(archive_root, t.key)
    if dry_run:
        return OpResult(t.key, True, "would delete %d trash generation(s)" % len(t.generations))
    deleted: List[Path] = []
    for gen in t.generations:
        if gen.is_symlink() or not gen.is_dir() or gen.parent != kdir:
            return OpResult(t.key, False, "refused: %s is not a plain trash folder" % gen, deleted=deleted)
        try:
            shutil.rmtree(gen)
        except OSError as exc:
            partly = " (partly deleted: some files inside it may be gone)" if gen.exists() else ""
            return OpResult(t.key, False, "stopped: could not delete %s%s (%s)" % (gen, partly, exc), deleted=deleted)
        deleted.append(gen)
    try:
        kdir.rmdir()
    except OSError:
        pass
    try:
        record(t.key, lambda entry: model.record_action(entry, "purge", generations=len(deleted)))
    except Exception as exc:  # the deletion is done; only the registry note is missing
        return OpResult(t.key, False, "deleted %d trash generation(s), but the registry was not updated (%s)"
                        % (len(deleted), exc), deleted=deleted)
    return OpResult(t.key, True, "deleted %d trash generation(s)" % len(deleted), deleted=deleted)
