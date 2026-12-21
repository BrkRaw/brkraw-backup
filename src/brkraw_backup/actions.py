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
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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


NOT_A_DATASET = "not_a_dataset (no subject file); archive never archives it"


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
                    "Nothing changed; use `brkraw backup archive` after moving it away, or pass --path to a .zip"
                    % (key, t.archive_path.name)
                )
                continue
            swapped = t.journal is not None and layout.REPAIR_STEPS.index(str(t.journal.get("step"))) >= \
                layout.REPAIR_STEPS.index("replaced")
            if t.raw_path is None and not swapped:
                problems.append("%s: raw folder missing; repair needs raw (nothing changed)" % key)
                continue
            if t.archive_path is None and t.journal is None:
                problems.append("%s: no archive to repair; use `brkraw backup archive %s`" % (key, key))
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
DEFAULT_COMPRESSLEVEL = 6
COPY_BLOCK = 8 << 20
DEFAULT_BWLIMIT = 5.0  # MB/s (1 MB = 2**20 bytes); 0 = unlimited
PACE_MAX_BLOCK = 128 << 10
PACE_MIN_BLOCK = 4 << 10
PACE_BLOCK_SECONDS = 0.02
STAGING_ENV = "BRKRAW_BACKUP_STAGING"
REMOTE_MODES = ("light", "full")


def _zip_date(mtime: float) -> tuple:
    try:
        dt = tuple(time.localtime(mtime)[:6])
    except (OverflowError, OSError, ValueError):
        return _ZIP_MIN
    if dt[0] < 1980 or dt[0] > 2107:
        return _ZIP_MIN
    return dt


def _add_member(zf: zipfile.ZipFile, full: Path, arcname: str, *, compresslevel: int = DEFAULT_COMPRESSLEVEL,
                store: bool = False) -> None:
    st = os.stat(full)
    date = _zip_date(st.st_mtime)
    zi = zipfile.ZipInfo(arcname, date)
    if store:
        zi.compress_type = zipfile.ZIP_STORED
    else:
        zi.compress_type = zipfile.ZIP_DEFLATED
        if compresslevel != DEFAULT_COMPRESSLEVEL:  # level 6 is zlib's default: leave it unset (same bytes as before)
            zi._compresslevel = compresslevel  # type: ignore[attr-defined]
    zi.external_attr = (st.st_mode & 0xFFFF) << 16
    zi.file_size = st.st_size
    with open(full, "rb") as src, zf.open(zi, "w", force_zip64=st.st_size >= zipfile.ZIP64_LIMIT) as dst:
        shutil.copyfileobj(src, dst, 1 << 20)


def write_zip(
    raw_path: Path,
    dest: Path,
    *,
    root_name: str,
    reporter: Optional[ProgressReporter] = None,
    compresslevel: int = DEFAULT_COMPRESSLEVEL,
    store: bool = False,
) -> int:
    """Write a new zip of raw_path at dest (truncating dest), members under root_name/.

    Member dates before 1980 (or after 2107) are stored as the zip minimum date; the CRC is what
    verify compares. A raw file that cannot be read raises RawFileError.
    """
    files = _walk_files(raw_path)
    total = len(files)
    with layout.create_new(dest, "wb") as fh:
        with zipfile.ZipFile(fh, "w", compression=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED) as zf:
            for idx, (full, rel) in enumerate(files, start=1):
                if reporter:
                    reporter(idx, total, "zip:write")
                try:
                    _add_member(zf, full, "%s/%s" % (root_name, rel), compresslevel=compresslevel, store=store)
                except OSError:
                    raise RawFileError(rel)
        fh.flush()
        os.fsync(fh.fileno())
    return total


# --- local staging and the one network copy (0.4.0) ---------------------------------------

@dataclass
class WriteOptions:
    """How a new archive reaches the archive root.

    staging: local folder for the zip (default: BRKRAW_BACKUP_STAGING, else the system temp folder).
    bwlimit: MB/s (1 MB = 2**20 bytes) for the network copy only (default 5; 0 = unlimited).
    compresslevel: deflate level 0..9 (6 = the default). store: no compression.
    remote_verify: 'light' (size + zip central directory) or 'full' (read the copy back, sha256).
    """
    staging: Optional[Path] = None
    bwlimit: float = DEFAULT_BWLIMIT
    pacer: Optional["Pacer"] = field(default=None, repr=False, compare=False)
    staging_source: str = "default"  # where the staging folder came from: 'command line', 'environment', 'config' or 'default'
    source: str = "default"  # where bwlimit came from: 'command line', 'config' or 'default'
    stats: "TransferStats" = field(default_factory=lambda: TransferStats(), repr=False, compare=False)
    compresslevel: int = DEFAULT_COMPRESSLEVEL
    store: bool = False
    remote_verify: str = "light"

    def check(self) -> None:
        if not 0 <= int(self.compresslevel) <= 9:
            raise ValueError("compresslevel must be 0..9")
        check_bwlimit(self.bwlimit)
        if self.remote_verify not in REMOTE_MODES:
            raise ValueError("remote_verify must be one of: %s" % ", ".join(REMOTE_MODES))


    def get_pacer(self) -> Optional["Pacer"]:
        """The one pacer of this run (created on first use); None when unlimited."""
        rate = float(self.bwlimit or 0)
        if rate <= 0:
            return None
        if self.pacer is None:
            self.pacer = Pacer(rate)
        return self.pacer


def check_bwlimit(value: Any) -> float:
    """Return value as a float, or raise ValueError when it is negative, NaN or infinite."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("bwlimit must be a number (MB/s); use 0 for unlimited")
    if math.isnan(v) or math.isinf(v) or v < 0:
        raise ValueError("bwlimit must be 0 (unlimited) or a finite number of MB/s, not %r" % (value,))
    return v


def check_mbps(value: Any, name: str = "bwlimit-mbps") -> float:
    """Return value (decimal megabits per second) as a float, or raise ValueError (negative, NaN, infinite, not a number)."""
    if isinstance(value, bool):
        raise ValueError("%s must be a number (Mbps); use 0 for unlimited" % name)
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number (Mbps); use 0 for unlimited" % name)
    if math.isnan(v) or math.isinf(v) or v < 0:
        raise ValueError("%s must be 0 (unlimited) or a finite number of Mbps, not %r" % (name, value))
    return v


def mbps_to_mb(mbps: float) -> float:
    """Decimal Mbps (1,000,000 bit/s) to MB/s with 1 MB = 2**20 bytes (the unit of bwlimit)."""
    return float(mbps) * 1_000_000 / 8 / (1 << 20)


def mb_to_mbps(mb: float) -> float:
    return float(mb) * (1 << 20) * 8 / 1_000_000


@dataclass
class TransferStats:
    """Totals of one run: bytes sent to the archive folder, read-back bytes apart. No names, no paths."""
    sent_bytes: int = 0
    send_seconds: float = 0.0
    read_bytes: int = 0
    wait_seconds: float = 0.0  # waits of sends only (not of read-backs)


class Pacer:
    """Smooth rate limit shared by every paced read and write of one run (monotonic clock).

    Before each block of n bytes the caller calls `acquire(n)`. The STARTS of blocks are spaced by n/rate:
    next start = max(now, previous start + n/rate), so the time a write and its fsync take is part of the
    block's slot and a slow drive still reaches the set rate. The first block of a run waits n/rate. Time lost
    in a stall is never made up (after it, blocks are spaced again), so in any window the bytes sent are at
    most rate * window + two blocks (a stalled block and the next one can arrive together), i.e. at most
    256 KiB over the budget with blocks of at most 128 KiB.
    """

    def __init__(self, mb_per_s: float):
        self.rate = float(mb_per_s) * (1 << 20)
        if not self.rate > 0:
            raise ValueError("a pacer needs a positive rate")
        self.block = int(min(PACE_MAX_BLOCK, max(PACE_MIN_BLOCK, self.rate * PACE_BLOCK_SECONDS)))
        self._t = None  # type: Optional[float]   # start of the previous block
        self.waited = 0.0                        # seconds spent waiting for the limit

    def acquire(self, nbytes: int) -> None:
        now = time.monotonic()
        slot = nbytes / self.rate
        start = now + slot if self._t is None else max(now, self._t + slot)
        self._t = start
        wait = start - now
        if wait > 0:
            self.waited += wait
            time.sleep(wait)


class StagingSpaceError(OperationError):
    """Not enough free space in the local staging folder; nothing was written."""


def staging_dir(options: Optional[WriteOptions] = None) -> Path:
    if options is not None and options.staging:
        return Path(options.staging).expanduser()
    env = os.environ.get(STAGING_ENV)
    if env:
        return Path(env).expanduser()
    return Path(tempfile.gettempdir())


def _copy_paced(src: Path, dest: Path, bwlimit: float, pacer: Optional[Pacer] = None) -> Tuple[str, int]:
    """Copy src to a new file dest; return (sha256 hex, bytes).

    Unlimited: 8 MiB blocks and one fsync at the end. Limited: blocks of at most 128 KiB, a wait before each
    write and a flush + fsync after each. `pacer` (shared by the run) wins over `bwlimit`.
    """
    if pacer is None and float(bwlimit or 0) > 0:
        pacer = Pacer(float(bwlimit))
    digest = hashlib.sha256()
    sent = 0
    with open(src, "rb") as fin, layout.create_new(dest, "wb") as fout:
        while True:
            block = fin.read(pacer.block if pacer is not None else COPY_BLOCK)
            if not block:
                break
            if pacer is not None:
                pacer.acquire(len(block))
            fout.write(block)
            digest.update(block)
            sent += len(block)
            if pacer is not None:
                fout.flush()
                os.fsync(fout.fileno())
        fout.flush()
        os.fsync(fout.fileno())
    return digest.hexdigest(), sent


def _members_of(path: Path) -> List[Tuple[str, int, int]]:
    with zipfile.ZipFile(path, "r") as zf:
        return [(i.filename, int(i.file_size), int(i.CRC)) for i in zf.infolist()]


def _sha256_file(path: Path, pacer: Optional[Pacer] = None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(pacer.block if pacer is not None else COPY_BLOCK)
            if not block:
                break
            if pacer is not None:
                pacer.acquire(len(block))
            digest.update(block)
    return digest.hexdigest()


def _remote_problem(staged: Path, remote: Path, mode: str, digest: str, pacer: Optional[Pacer] = None) -> Optional[str]:
    """None when the network copy matches the verified staging zip, else a fixed reason string."""
    try:
        if remote.stat().st_size != staged.stat().st_size:
            return "remote_size_mismatch"
        if mode == "full":
            if _sha256_file(remote, pacer) != digest:
                return "remote_digest_mismatch"
            return None
        try:
            members = _members_of(remote)
        except (zipfile.BadZipFile, EOFError, ValueError):
            return "remote_unreadable_zip"
        if members != _members_of(staged):
            return "remote_members_mismatch"
    except OSError:
        return "remote_unreadable_zip"
    return None


def stage_verify_copy(
    raw_path: Path,
    partial: Path,
    *,
    key: str,
    raw_bytes: int,
    options: Optional[WriteOptions] = None,
    reporter: Optional[ProgressReporter] = None,
) -> VerifyResult:
    """Build the zip in local staging, content-verify it there, then copy it once to `partial`.

    Nothing reaches the archive root before the local content verify passed. The staging file is always
    removed. On a failed local verify or a failed remote check the result is not ok; the caller removes
    `partial` (it exists only after a failed remote check). Raises StagingSpaceError (nothing written) when
    staging has less free space than the raw folder.
    """
    opts = options or WriteOptions()
    opts.check()
    sdir = staging_dir(opts)
    sdir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(sdir)).free
    if free < raw_bytes:
        raise StagingSpaceError(
            "not enough free space in the staging folder %s (need %d bytes, %d free); nothing was written; "
            "use --staging DIR, %s or the config setting backup.staging" % (sdir, raw_bytes, free, STAGING_ENV)
        )
    with tempfile.TemporaryDirectory(prefix="brkraw-backup-", dir=str(sdir)) as tmp:
        staged = Path(tmp) / ("%s.zip" % key)
        write_zip(raw_path, staged, root_name=key, reporter=reporter,
                  compresslevel=opts.compresslevel, store=opts.store)
        res = verify_archive(staged, raw_path, level="content")
        if not res.ok:
            return res
        if reporter:
            reporter(1, 1, "zip:copy")
        pacer = opts.get_pacer()
        t0 = time.monotonic()
        w0 = pacer.waited if pacer is not None else 0.0
        digest, sent = _copy_paced(staged, partial, opts.bwlimit, pacer=pacer)
        opts.stats.send_seconds += max(0.0, time.monotonic() - t0)
        if pacer is not None:
            opts.stats.wait_seconds += max(0.0, pacer.waited - w0)
        opts.stats.sent_bytes += int(sent)
        if opts.remote_verify == "full":
            opts.stats.read_bytes += int(sent)  # the copy is read back once
        bad = _remote_problem(staged, partial, opts.remote_verify, digest, pacer)
        if bad:
            return VerifyResult(ok=False, level="content", reasons=[bad], checked_at=res.checked_at)
        res.details["staged"] = True
        res.details["remote_verify"] = opts.remote_verify
        if opts.remote_verify == "full":
            res.details["sha256"] = digest  # the copy matched this digest (checked in _remote_problem)
        return res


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
    check = res.as_record(archive, raw_fingerprint=fp_value)
    if res.details.get("staged"):
        check["local"] = "content"
        check["remote"] = res.details.get("remote_verify")
        if res.details.get("sha256"):
            check["sha256"] = res.details["sha256"]
    model.record_check(entry, check)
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
    options: Optional[WriteOptions] = None,
) -> OpResult:
    assert t.raw_path is not None
    dest = archive_root / ("%s.zip" % t.key)
    partial = layout.partial_path(archive_root, t.key)
    if t.skip:
        return OpResult(t.key, True, "skipped: %s" % t.skip)
    if dry_run:
        return OpResult(t.key, True, "would archive %s (then verify content)" % dest.name, archive_path=dest)
    archive_root.mkdir(parents=True, exist_ok=True)
    try:
        fp = raw_fingerprint(t.raw_path)
    except OSError as exc:
        return OpResult(t.key, False, "raw folder could not be read (%s); nothing archived" % type(exc).__name__)
    raw_path = t.raw_path
    try:
        res = stage_verify_copy(t.raw_path, partial, key=t.key, raw_bytes=fp.bytes, options=options,
                                reporter=reporter)
        if not res.ok:
            if partial.exists():
                partial.unlink()
            what = "network copy failed its check" if res.reason and res.reason.startswith("remote_") \
                else "new archive failed content verify"
            return OpResult(t.key, False, "%s: %s" % (what, res.reason), verify=res)
        _place_new(partial, dest)

        def update(entry: Dict[str, Any]) -> None:
            _note_backup(entry, "create", raw_path, dest, res, fp)

        record(t.key, update)
    except StagingSpaceError as exc:
        return OpResult(t.key, False, "archive failed (%s)" % exc)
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
        return OpResult(t.key, False, "archive failed (%s); %s removed" % (why, partial.name))
    return OpResult(t.key, True, "archived %s (content verified locally; remote check: %s)"
                    % (dest.name, res.details.get("remote_verify", "light")), verify=res, archive_path=dest)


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


def _paced_same(a: Path, b: Path, pacer: Pacer, stats: Optional[TransferStats] = None) -> bool:
    """Byte-for-byte comparison whose reads (both files) obey the pacer; bytes read go to stats.read_bytes."""
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x = fa.read(pacer.block)
            if x:
                pacer.acquire(len(x))
                if stats is not None:
                    stats.read_bytes += len(x)
            y = fb.read(pacer.block)
            if y:
                pacer.acquire(len(y))
                if stats is not None:
                    stats.read_bytes += len(y)
            if x != y:
                return False
            if not x:
                return True


def _trash_copy(archive: Path, archive_root: Path, gen: Path, pacer: Optional[Pacer] = None,
                stats: Optional[TransferStats] = None) -> Path:
    gen = layout.make_generation(archive_root, gen)
    dest = gen / archive.name
    try:
        os.link(archive, dest)
    except OSError:
        t0 = time.monotonic()
        if pacer is None:
            shutil.copy2(archive, dest)
            if stats is not None:
                stats.sent_bytes += dest.stat().st_size
                stats.send_seconds += max(0.0, time.monotonic() - t0)
            same = filecmp.cmp(str(archive), str(dest), shallow=False)
            if stats is not None:
                stats.read_bytes += 2 * dest.stat().st_size
        else:
            w0 = pacer.waited
            copied = 0
            with open(archive, "rb") as fin, layout.create_new(dest, "wb") as fout:
                while True:
                    block = fin.read(pacer.block)
                    if not block:
                        break
                    pacer.acquire(len(block))
                    fout.write(block)
                    fout.flush()
                    os.fsync(fout.fileno())
                    copied += len(block)
            shutil.copystat(archive, dest)
            if stats is not None:  # only the copy counts as sending; the comparison below is read-back
                stats.sent_bytes += copied
                stats.send_seconds += max(0.0, time.monotonic() - t0)
                stats.wait_seconds += max(0.0, pacer.waited - w0)
            same = _paced_same(archive, dest, pacer, stats)
        if not same:
            raise OperationError("trash copy of %s differs from the archive" % archive.name)
        with open(dest, "rb") as fh:
            os.fsync(fh.fileno())
    layout.fsync_dir(gen)
    return dest


def _holder(archive: Path, trash_copy: Any, pacer: Optional[Pacer] = None,
            stats: Optional[TransferStats] = None) -> str:
    """Which file is at the archive path after an interrupted swap: the OLD (same bytes as the trash copy) or the NEW one.

    The comparison obeys the pacer (it reads the archive folder)."""
    try:
        if trash_copy and Path(str(trash_copy)).is_file():
            if pacer is not None:
                same = _paced_same(archive, Path(str(trash_copy)), pacer, stats)
            else:
                same = filecmp.cmp(str(archive), str(trash_copy), shallow=False)
            return "OLD" if same else "NEW"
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
    options: Optional[WriteOptions] = None,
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
        res = stage_verify_copy(t.raw_path, partial, key=t.key, raw_bytes=fp.bytes, options=options,
                                reporter=reporter)
        if res.ok and not at_trash:  # never move a journal back from trash_copied
            _step(archive_root, journal, "partial_written")
        if not res.ok:
            if partial.exists():
                partial.unlink()
            if at_trash:
                holder = _holder(archive, old_trash, options.get_pacer() if options is not None else Pacer(DEFAULT_BWLIMIT),
                                 options.stats if options is not None else None)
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
            gen_dir = Path(str(journal["trash_path"])).parent
            pacer = options.get_pacer() if options is not None else Pacer(DEFAULT_BWLIMIT)
            trash_dest = _trash_copy(archive, archive_root, gen_dir, pacer=pacer,
                                     stats=options.stats if options is not None else None)
            journal["trash_path"] = str(trash_dest)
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
