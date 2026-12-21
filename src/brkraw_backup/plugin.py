from __future__ import annotations

import argparse
import copy
import functools
import json
import logging
import os
import sys
import time
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, TextIO, Any, Tuple, cast

from brkraw.core import config as config_core

from . import __version__, actions, layout, model
from .core import (
    DEFAULT_REGISTRY_NAME,
    build_rows,
    format_time,
    load_registry,
    load_legacy_cache,
    migrate_legacy_cache_to_registry,
    read_registry_json,
    render_status_table,
    status_document,
    save_registry,
    scan_datasets,
    update_registry,
)
from .fingerprint import raw_fingerprint

from .verify import LEVELS, verify_archive

CONFIG_BWLIMIT_KEY = "bwlimit_mbps"
CONFIG_STAGING_KEY = "staging"

logger = logging.getLogger("brkraw")

_BANNER_PRINTED = False
_STDOUT: TextIO = cast(TextIO, sys.__stdout__)
_STDERR: TextIO = cast(TextIO, sys.__stderr__)


def _banner() -> None:
    global _BANNER_PRINTED
    if _BANNER_PRINTED:
        return
    _BANNER_PRINTED = True
    logger.info("brkraw-backup v%s", __version__)


def _make_progress(args: argparse.Namespace):
    def _pick_stream() -> TextIO:
        # Render progress to the same stream as the root logging handler when possible,
        # and clear the line before printing log output to avoid overwriting headers.
        root = logging.getLogger()
        for handler in root.handlers:
            if isinstance(handler, logging.StreamHandler):
                stream = getattr(handler, "stream", None)
                if stream is sys.stdout or stream is sys.__stdout__:
                    return _STDOUT
                if stream is sys.stderr or stream is sys.__stderr__:
                    return _STDERR
        return _STDERR

    stream = _pick_stream()
    enabled = (
        not bool(getattr(args, "no_progress", False))
        and stream.isatty()
        and logger.isEnabledFor(logging.INFO)
    )
    last_emit = 0.0
    last_line_len = 0
    start = time.time()

    def _label(step: str) -> str:
        return step.split(":", 1)[0] if ":" in step else step

    def reporter(current: int, total: int, step: str) -> None:
        nonlocal last_emit, last_line_len
        if total <= 0:
            return
        now = time.time()
        if now - last_emit < 0.1 and current < total:
            return
        last_emit = now

        label = _label(step)
        width = 24
        frac = min(1.0, max(0.0, current / total))
        filled = int(width * frac)
        bar = "#" * filled + "-" * (width - filled)
        elapsed = max(0.001, time.time() - start)
        rate = current / elapsed if current > 0 else 0.0
        remaining = max(0, total - current)
        eta = int(remaining / rate) if rate > 0 else -1
        eta_txt = f"{eta}s" if eta >= 0 else "?"
        line = f"{label} [{bar}] {current}/{total} ETA {eta_txt}"
        pad = " " * max(0, last_line_len - len(line))
        last_line_len = len(line)
        stream.write("\r" + line + pad)
        stream.flush()

    def done() -> None:
        if not enabled:
            return
        # Clear progress line to avoid leaving partial characters on screen.
        stream.write("\r" + (" " * last_line_len) + "\r\n")
        stream.flush()

    if not enabled:
        def reporter_noop(current: int, total: int, step: str) -> None:
            return

        def done_noop() -> None:
            return

        return reporter_noop, done_noop
    return reporter, done


def _get_backup_paths_from_config(*, root: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    cfg = config_core.resolve_config(root=root)
    backup_cfg = cfg.get("backup", {})
    if not isinstance(backup_cfg, dict):
        return None, None
    raw = backup_cfg.get("rawdata")
    arc = backup_cfg.get("archive")
    raw = raw.strip() if isinstance(raw, str) else None
    arc = arc.strip() if isinstance(arc, str) else None
    return raw or None, arc or None


def _configured_print_width(*, root: Optional[str]) -> Optional[int]:
    cfg = config_core.load_config(root=root)
    if not isinstance(cfg, dict):
        return None
    logging_cfg = cfg.get("logging", {})
    if not isinstance(logging_cfg, dict):
        return None
    value = logging_cfg.get("print_width")
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _effective_print_width(*, root: Optional[str]) -> Optional[int]:
    configured = _configured_print_width(root=root)
    if configured:
        return configured
    if _STDOUT.isatty() or _STDERR.isatty():
        cols: int = shutil.get_terminal_size(fallback=(80, 0)).columns
        return cols if cols > 0 else 80
    # Non-interactive fallback: still cap output to prevent wrapping in logs.
    return 80


def _resolve_paths(args: argparse.Namespace, *, need_raw: bool = True, need_archive: bool = True) -> tuple[Path, Path]:
    raw_cli = getattr(args, "raw_root", None) or getattr(args, "rawdata", None)
    arc_cli = getattr(args, "archive_root", None) or getattr(args, "archive", None)
    raw_cfg, arc_cfg = _get_backup_paths_from_config(root=getattr(args, "root", None))

    raw_value = raw_cli or raw_cfg
    arc_value = arc_cli or arc_cfg

    missing: list[str] = []
    if need_raw and not raw_value:
        missing.append("backup.rawdata (--rawdata)")
    if need_archive and not arc_value:
        missing.append("backup.archive (--archive)")
    if missing:
        hint = (
            "Pass --rawdata/--archive, "
            "or set them via: brkraw backup init <raw_root> <archive_root>."
        )
        raise ValueError(f"Missing required path(s): {', '.join(missing)}. {hint}")

    def _resolve(p: str) -> Path:
        # Use realpath-like resolution so symlinks are handled consistently.
        # strict=False allows resolution even if the directory doesn't exist yet.
        return Path(p).expanduser().resolve(strict=False)

    raw_path = _resolve(raw_value) if raw_value else Path()
    arc_path = _resolve(arc_value) if arc_value else Path()
    return raw_path, arc_path


def _paths(args: argparse.Namespace, *, need_raw: bool) -> Tuple[Optional[Path], Path]:
    """(raw_root or None, archive_root). Raw is resolved when configured even if not needed."""
    raw, arc = _resolve_paths(args, need_raw=need_raw, need_archive=True)
    raw_value = getattr(args, "rawdata", None) or _get_backup_paths_from_config(root=getattr(args, "root", None))[0]
    raw_root = raw if raw_value else None
    _check_write_places(args, raw_root, arc)
    return raw_root, arc


def _check_write_places(args: argparse.Namespace, raw_root: Optional[Path], archive_root: Path) -> None:
    """Everything brkraw-backup writes lives in the archive folder; keep that apart from raw."""
    bad = layout.check_file_name(getattr(args, "registry", DEFAULT_REGISTRY_NAME))
    if bad:
        raise ValueError("--registry %s" % bad)
    bad = layout.roots_problem(raw_root, archive_root)
    if bad:
        raise ValueError(bad)


def _maybe_prompt_save_backup_paths(
    args: argparse.Namespace,
    *,
    raw_root: Path,
    archive_root: Path,
) -> None:
    if getattr(args, "no_config_prompt", False):
        return
    if not sys.stdin.isatty():
        return

    raw_cli = getattr(args, "raw_root", None) or getattr(args, "rawdata", None)
    arc_cli = getattr(args, "archive_root", None) or getattr(args, "archive", None)
    if not raw_cli or not arc_cli:
        return

    config = config_core.load_config(root=getattr(args, "root", None))
    if config is None:
        return

    backup_cfg = config.get("backup")
    if not isinstance(backup_cfg, dict):
        backup_cfg = {}

    missing_keys: list[str] = []
    if not (isinstance(backup_cfg.get("rawdata"), str) and backup_cfg.get("rawdata", "").strip()):
        missing_keys.append("backup.rawdata")
    if not (isinstance(backup_cfg.get("archive"), str) and backup_cfg.get("archive", "").strip()):
        missing_keys.append("backup.archive")
    if not missing_keys:
        return

    raw_root = raw_root.resolve(strict=False)
    archive_root = archive_root.resolve(strict=False)

    prompt = (
        f"Config file exists but {', '.join(missing_keys)} not set.\n"
        f"Save current paths to config.yaml?\n"
        f"  rawdata : {raw_root}\n"
        f"  archive : {archive_root}\n"
        f"[y/N]: "
    )
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if answer not in {"y", "yes"}:
        return

    backup_cfg.setdefault("rawdata", str(raw_root))
    backup_cfg.setdefault("archive", str(archive_root))
    config["backup"] = backup_cfg
    config_core.write_config(config, root=getattr(args, "root", None))
    logger.info("Saved backup.rawdata/archive to config.yaml.")


# --- argument helpers ----------------------------------------------------------

_ROOT_HELP = "Override brkraw config root directory (default: BRKRAW_CONFIG_HOME or ~/.brkraw)."


def _add_init_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("raw_root", help="Directory containing raw datasets (subdirs).")
    parser.add_argument("archive_root", help="Directory to store dataset zip archives.")
    parser.add_argument("--root", help=_ROOT_HELP)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing config keys when present.",
    )


def _add_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rawdata", dest="rawdata", help="Raw folder for this command (default: config backup.rawdata).")
    parser.add_argument("--archive", dest="archive", help="Archive folder for this command (default: config backup.archive).")
    parser.add_argument(
        "--registry",
        default=DEFAULT_REGISTRY_NAME,
        help=f"Registry filename stored under the archive folder (default: {DEFAULT_REGISTRY_NAME}).",
    )
    parser.add_argument("--root", help=_ROOT_HELP)
    parser.add_argument(
        "--no-config-prompt",
        action="store_true",
        help="Disable interactive prompt to save missing backup paths into config.yaml.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar rendering.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen; change nothing.")


def _bwlimit_arg(text: str) -> float:
    try:
        return actions.check_bwlimit(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def _mbps_arg(text: str) -> float:
    try:
        return actions.check_mbps(text, "--bwlimit-mbps")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def _add_write_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("writing archives (network destinations)")
    g.add_argument(
        "--staging", metavar="DIR",
        help="Local folder where the zip is built and verified before one copy to the archive folder "
             "(order: this option, then $%s, then config backup.staging, then the system temp folder). "
             "Needs free space for the raw folder." % actions.STAGING_ENV,
    )
    lim = g.add_mutually_exclusive_group()
    lim.add_argument(
        "--bwlimit", type=_bwlimit_arg, default=None, metavar="MB/S",
        help="Limit the copy to the archive folder to this many MB/s, 1 MB = 2**20 bytes (default: config "
             "backup.bwlimit_mbps, else %g; 0 = unlimited)." % actions.DEFAULT_BWLIMIT,
    )
    lim.add_argument(
        "--bwlimit-mbps", dest="bwlimit_mbps", type=_mbps_arg, default=None, metavar="N",
        help="The same limit in megabits per second (1 Mbps = 1,000,000 bit/s; 0 = unlimited). "
             "Cannot be combined with --bwlimit.",
    )
    g.add_argument(
        "--compresslevel", type=int, default=actions.DEFAULT_COMPRESSLEVEL, choices=range(0, 10), metavar="0-9",
        help="Deflate level 0..9 (default: %d)." % actions.DEFAULT_COMPRESSLEVEL,
    )
    g.add_argument("--store", action="store_true", help="Store files without compression (overrides --compresslevel).")
    g.add_argument(
        "--remote-verify", choices=list(actions.REMOTE_MODES), default="light",
        help="Check of the copy in the archive folder: light = size and zip directory (default); "
             "full = read it back once and compare sha256. The zip content is always verified locally first.",
    )


def _config_limit(root: Optional[str]) -> Optional[float]:
    """backup.bwlimit_mbps of the config as MB/s (None when not set); ValueError naming the setting when invalid."""
    cfg = config_core.resolve_config(root=root)
    backup_cfg = cfg.get("backup") if isinstance(cfg, dict) else None
    if not isinstance(backup_cfg, dict):
        return None
    value = backup_cfg.get(CONFIG_BWLIMIT_KEY)
    if value is None:
        return None
    return actions.mbps_to_mb(actions.check_mbps(value, "backup." + CONFIG_BWLIMIT_KEY))


def _config_staging(root: Optional[str]) -> Optional[str]:
    """backup.staging of the config (None when not set); ValueError naming the setting when invalid."""
    cfg = config_core.resolve_config(root=root)
    backup_cfg = cfg.get("backup") if isinstance(cfg, dict) else None
    if not isinstance(backup_cfg, dict) or CONFIG_STAGING_KEY not in backup_cfg:
        return None
    value = backup_cfg.get(CONFIG_STAGING_KEY)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("backup.%s must be a non-empty folder path (string), not %r" % (CONFIG_STAGING_KEY, value))
    return value


def _resolve_staging(args: argparse.Namespace) -> "tuple[Optional[Path], str]":
    """Staging folder and its source: command line > environment > config backup.staging > system temp."""
    cli = getattr(args, "staging", None)
    cfg_value = _config_staging(getattr(args, "root", None))  # validated even when overridden
    if cli:
        return Path(cli), "command line"
    env_value = os.environ.get(actions.STAGING_ENV)
    if env_value:
        return Path(env_value), "environment"
    if cfg_value:
        return Path(cfg_value).expanduser(), "config"
    return None, "default"


def _write_options(args: argparse.Namespace) -> "actions.WriteOptions":
    """Options of this run. The limit: command line (zero included) > config backup.bwlimit_mbps > default.

    Raises ValueError (naming the setting) for a bad config value; call before anything is written.
    """
    staging, staging_source = _resolve_staging(args)
    cli_mb = getattr(args, "bwlimit", None)
    cli_mbps = getattr(args, "bwlimit_mbps", None)
    if cli_mb is not None and cli_mbps is not None:
        raise ValueError("--bwlimit and --bwlimit-mbps cannot be used together")
    if cli_mb is not None:
        limit, source = float(cli_mb), "command line"
    elif cli_mbps is not None:
        limit, source = actions.mbps_to_mb(float(cli_mbps)), "command line"
    else:
        cfg_limit = _config_limit(getattr(args, "root", None))
        if cfg_limit is not None:
            limit, source = cfg_limit, "config"
        else:
            limit, source = actions.DEFAULT_BWLIMIT, "default"
    return actions.WriteOptions(
        staging=staging,
        staging_source=staging_source,
        bwlimit=limit,
        source=source,
        compresslevel=int(getattr(args, "compresslevel", actions.DEFAULT_COMPRESSLEVEL)),
        store=bool(getattr(args, "store", False)),
        remote_verify=str(getattr(args, "remote_verify", "light")),
    )


def _rate_text(mb: float) -> str:
    if not float(mb or 0) > 0:
        return "unlimited"
    return "%.4g MB/s (%.1f Mbps)" % (mb, actions.mb_to_mbps(mb))


def _announce_limit(options: "actions.WriteOptions", args: argparse.Namespace) -> None:
    """One stderr line per run (also for a dry run): the effective rate and where it came from."""
    prefix = "Dry run: " if getattr(args, "dry_run", False) else ""
    sdir = actions.staging_dir(options)
    print("%sStaging folder: %s, set by %s (--staging DIR, $%s or config backup.staging)."
          % (prefix, sdir, options.staging_source, actions.STAGING_ENV), file=sys.stderr)
    hint = ("--bwlimit 0 or --bwlimit-mbps 0 = unlimited; the config setting is backup.bwlimit_mbps")
    if float(options.bwlimit or 0) > 0:
        print("%sCopy to the archive folder is limited to %s, set by %s (%s)."
              % (prefix, _rate_text(options.bwlimit), options.source, hint), file=sys.stderr)
    else:
        print("%sCopy to the archive folder is unlimited, set by %s (%s)." % (prefix, options.source, hint),
              file=sys.stderr)


def _print_summary(options: "actions.WriteOptions") -> None:
    """One stderr summary of what was sent. Totals only; nothing when nothing was sent (or a dry run)."""
    st = options.stats
    if st.sent_bytes <= 0:
        return
    secs = max(st.send_seconds, 1e-9)
    mb_s = st.sent_bytes / (1 << 20) / secs
    waited = st.wait_seconds
    line = ("Transfer summary: sent %d bytes (%.2f MB) in %.1f s = %.2f MB/s (%.1f Mbps); "
            "waiting for the limit %.1f s; configured limit: %s (%s)"
            % (st.sent_bytes, st.sent_bytes / (1 << 20), st.send_seconds, mb_s, actions.mb_to_mbps(mb_s),
               waited, _rate_text(options.bwlimit), options.source))
    if st.read_bytes > 0:
        line += "; read back for checks %d bytes (not counted as sent)" % st.read_bytes
    print(line + ".", file=sys.stderr)


def _add_migrate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("raw_root", nargs="?", help="Directory containing raw datasets (subdirs).")
    parser.add_argument("archive_root", nargs="?", help="Directory to store dataset zip archives.")
    parser.add_argument("--rawdata", dest="rawdata", help="Override config backup.rawdata for this command.")
    parser.add_argument("--archive", dest="archive", help="Override config backup.archive for this command.")
    parser.add_argument(
        "--registry",
        default=DEFAULT_REGISTRY_NAME,
        help=f"Registry filename stored under archive_root (default: {DEFAULT_REGISTRY_NAME}).",
    )
    parser.add_argument("--root", help=_ROOT_HELP)
    parser.add_argument(
        "--no-config-prompt",
        action="store_true",
        help="Disable interactive prompt to save missing backup paths into config.yaml.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar rendering.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be migrated; write nothing.")


def _recorder(
    registry: dict, registry_path: Path, *, dry_run: bool
) -> Callable[[str, Callable[[Dict[str, Any]], None]], None]:
    def record(key: str, update: Callable[[Dict[str, Any]], None]) -> None:
        if dry_run:
            return
        update(model.ensure_entry(registry, key))
        save_registry(registry_path, registry)

    return record


def _report_problems(problems: List[str]) -> int:
    for p in problems:
        logger.error("%s", p)
    logger.error("Nothing was changed.")
    return 2


def _log_verify(key: str, res) -> None:
    if res.ok:
        logger.info("%s: verify %s OK (%s files)", key, res.level, res.details.get("archive_files", "?"))
        return
    logger.error("%s: verify %s FAIL: %s", key, res.level, res.reason)
    for reason in res.reasons:
        names = res.details.get(reason)
        if isinstance(names, list) and names:
            logger.error("  %s: %s", reason, ", ".join(str(n) for n in names))


# --- commands --------------------------------------------------------------------

def cmd_init(args: argparse.Namespace) -> int:
    _banner()
    raw_root = str(Path(args.raw_root).expanduser().resolve(strict=False))
    archive_root = str(Path(args.archive_root).expanduser().resolve(strict=False))

    config_core.ensure_initialized(root=args.root, create_config=True, exist_ok=True)
    config = config_core.load_config(root=args.root) or {}

    backup_cfg = config.get("backup")
    if not isinstance(backup_cfg, dict):
        backup_cfg = {}

    changed = False
    for key, value in (("rawdata", raw_root), ("archive", archive_root)):
        existing = backup_cfg.get(key)
        if isinstance(existing, str) and existing.strip() and not args.force:
            continue
        backup_cfg[key] = value
        changed = True

    config["backup"] = backup_cfg
    if changed:
        config_core.write_config(config, root=args.root)
        logger.info("Saved backup paths to config.yaml (section: backup).")
    else:
        logger.info("Config already has backup paths; skipped (use --force to overwrite).")
    return 0


def _guard(fn: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """A registry this version cannot use stops the command before anything changes."""

    @functools.wraps(fn)
    def wrapper(args: argparse.Namespace) -> int:
        try:
            return fn(args)
        except model.RegistryError as exc:
            logger.error("%s. Nothing was changed.", exc)
            return 2

    return wrapper


def _status_json(args: argparse.Namespace) -> int:
    """`status --json`: one JSON document on stdout; reads only, writes nothing."""
    if args.scan:
        logger.error("--json cannot be combined with --scan (a scan writes the registry); run --scan first, then --json.")
        return 2
    try:
        _, archive_root = _paths(args, need_raw=False)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    registry = load_registry(archive_root / args.registry)
    doc = status_document(
        registry, layout.list_journals(archive_root), layout.partial_files(archive_root), keys=args.keys or None,
    )
    print(json.dumps(doc, indent=2, sort_keys=True))
    return 0


@_guard
def cmd_status(args: argparse.Namespace) -> int:
    if getattr(args, "json", False):
        return _status_json(args)
    _banner()
    try:
        raw_root, archive_root = _paths(args, need_raw=bool(args.scan))
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    wanted_next: Optional[List[str]] = None
    if args.status:
        wanted_next, problems = model.parse_status_filter(args.status)
        if problems or not wanted_next:
            for p in problems or ["no status given"]:
                logger.error("--status: %s", p)
            logger.error("Valid --status values (what to do next): %s", ", ".join(model.NEXT_TOKENS))
            return 2
    registry_path = archive_root / args.registry
    registry = load_registry(registry_path)

    if args.scan:
        assert raw_root is not None
        _maybe_prompt_save_backup_paths(args, raw_root=raw_root, archive_root=archive_root)
        reporter, done = _make_progress(args)
        snapshots = scan_datasets(raw_root, archive_root, reporter=reporter)
        done()
        # --dry-run shows the scan but writes nothing: work on a copy.
        registry = update_registry(
            copy.deepcopy(registry) if args.dry_run else registry, snapshots,
            raw_root=raw_root, archive_root=archive_root,
        )
        if not args.dry_run:
            save_registry(registry_path, registry)

    # Unfinished repair/remove work and partial files are read live, so they show without --scan.
    rows = build_rows(registry, layout.list_journals(archive_root), layout.partial_files(archive_root))
    if not rows and not args.scan:
        logger.info("Registry is empty: %s (run `brkraw backup status --scan`).", registry_path)
        return 0

    if args.keys:
        wanted = set(args.keys)
        for k in sorted(wanted - {r.key for r in rows}):
            logger.warning("%s: not found", k)
        rows = [r for r in rows if r.key in wanted]
    if args.issues:
        rows = [r for r in rows if r.state.next_token in ("FIX", "LOST")]
        if not rows:
            logger.info("No issues found.")
            return 0
    if wanted_next is not None:
        rows = [r for r in rows if r.state.next_token in wanted_next]

    width = _effective_print_width(root=args.root)
    table = render_status_table(
        rows,
        max_width=width,
        show_issue_details=bool(args.issues) or logger.isEnabledFor(logging.DEBUG),
    )
    scanned = registry.get("last_scan")
    as_of = format_time(scanned, with_time=True) if scanned else "never scanned"
    logger.info("as of %s\n%s", as_of, table)
    return 0


_CREATE_DEPRECATION = "brkraw backup: 'create' is renamed to 'archive'; 'create' will be removed in a future release."


def cmd_create_alias(args: argparse.Namespace) -> int:
    """Deprecated name of `archive`: one stderr line, then the same behaviour and exit codes."""
    print(_CREATE_DEPRECATION, file=sys.stderr)
    return cmd_archive(args)


@_guard
def cmd_archive(args: argparse.Namespace) -> int:
    _banner()
    try:
        raw_root, archive_root = _paths(args, need_raw=True)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    assert raw_root is not None
    _maybe_prompt_save_backup_paths(args, raw_root=raw_root, archive_root=archive_root)
    if args.keys:
        try:
            targets = actions.resolve_targets("create", args.keys, raw_root=raw_root, archive_root=archive_root)
        except actions.TargetError as exc:
            return _report_problems(exc.problems)
    else:
        targets = actions.plan_create_all(raw_root, archive_root)
    if not targets:
        logger.info("Nothing to archive: every raw dataset already has an archive.")
        return 0

    registry_path = archive_root / args.registry
    registry = load_registry(registry_path)
    record = _recorder(registry, registry_path, dry_run=args.dry_run)
    failed = 0
    reporter, done = _make_progress(args)
    try:
        options = _write_options(args)
        options.check()
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    _announce_limit(options, args)
    for t in targets:
        res = actions.create_one(t, archive_root, record, dry_run=args.dry_run, reporter=reporter, options=options)
        if res.ok and t.skip == actions.NOT_A_DATASET:
            logger.warning("%s: skipped, %s", t.key, t.skip)
        elif res.ok:
            logger.info("%s: %s", t.key, res.message)
        else:
            failed += 1
            logger.error("%s: %s", t.key, res.message)
            if res.verify is not None:
                _log_verify(t.key, res.verify)
    done()
    _print_summary(options)
    return 1 if failed else 0


@_guard
def cmd_verify(args: argparse.Namespace) -> int:
    _banner()
    needs_raw = args.level in ("list", "content")
    try:
        raw_root, archive_root = _paths(args, need_raw=needs_raw)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    if not args.keys and not args.all:
        logger.error("Name at least one KEY, or pass --all.")
        return 2
    if args.keys and args.all:
        logger.error("Pass KEY names or --all, not both.")
        return 2
    if args.path is not None and len(args.keys) != 1:
        logger.error("--path needs exactly one KEY.")
        return 2

    arcs = layout.archive_candidates(archive_root)
    raws = layout.raw_candidates(raw_root) if raw_root is not None else {}
    jobs: List[Tuple[str, Path, Optional[Path]]] = []
    problems: List[str] = []
    skipped: List[str] = []
    if args.all:
        for key, paths in arcs.items():
            raw = raws.get(key)
            if needs_raw and raw is None:
                skipped.append(key)
                continue
            for p in paths:
                jobs.append((key if len(paths) == 1 else "%s (%s)" % (key, p.name), p, raw))
    else:
        for key in dict.fromkeys(args.keys):
            bad = layout.check_key(key)
            if bad:
                problems.append("%s: %s" % (key, bad))
                continue
            paths = list(arcs.get(key, []))
            if args.path is not None:
                chosen = Path(args.path).expanduser()
                if not chosen.is_absolute():
                    chosen = archive_root / chosen
                paths = [p for p in paths if p.resolve(strict=False) == chosen.resolve(strict=False)]
                if not paths:
                    problems.append("%s: --path is not an archive of this key: %s" % (key, args.path))
                    continue
            if not paths:
                problems.append("%s: no archive with this name" % key)
                continue
            if len(paths) > 1:
                problems.append("%s: duplicate_archive (%s); pass --path to choose one" % (key, ", ".join(p.name for p in paths)))
                continue
            raw = raws.get(key)
            if needs_raw and raw is None:
                problems.append("%s: raw folder missing; level %s needs raw (use --level crc)" % (key, args.level))
                continue
            jobs.append((key, paths[0], raw))
    if problems:
        for p in problems:
            logger.error("%s", p)
        return 2
    for key in skipped:
        logger.warning("%s: skipped, raw folder missing (level %s needs raw)", key, args.level)
    if not jobs:
        logger.info("No archives to verify.")
        return 0

    registry_path = archive_root / args.registry
    registry = load_registry(registry_path)
    failed = 0
    for label, path, raw in jobs:
        fp = None
        if args.level == "content" and raw is not None:
            try:
                fp = raw_fingerprint(raw)   # taken before the check; stored with it
            except OSError:
                fp = None
        res = verify_archive(path, raw, level=args.level)
        _log_verify(label, res)
        if not res.ok:
            failed += 1
        if not args.dry_run and label in arcs:
            now = layout.utcnow()
            entry = model.ensure_entry(registry, label)
            model.observe_archive(entry, [str(p.resolve(strict=False)) for p in arcs[label]], now=now)
            if fp is not None and raw is not None:
                model.observe_raw(entry, str(raw.resolve(strict=False)), fingerprint=fp, now=now)
            model.record_check(
                entry, res.as_record(path.resolve(strict=False), raw_fingerprint=fp.value if fp else None)
            )
    if not args.dry_run and jobs:
        save_registry(registry_path, registry)
    return 1 if failed else 0


def _run_changes(args: argparse.Namespace, op: str) -> int:
    _banner()
    try:
        raw_root, archive_root = _paths(args, need_raw=(op == "repair"))
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    try:
        targets = actions.resolve_targets(
            op, args.keys, raw_root=raw_root, archive_root=archive_root, path=getattr(args, "path", None)
        )
    except actions.TargetError as exc:
        return _report_problems(exc.problems)

    registry_path = archive_root / args.registry
    registry = load_registry(registry_path)
    record = _recorder(registry, registry_path, dry_run=args.dry_run)
    reporter, done = _make_progress(args)
    if op == "repair":
        try:
            options = _write_options(args)
            options.check()
        except ValueError as exc:
            logger.error("%s", exc)
            return 2
        _announce_limit(options, args)
    else:  # remove sends nothing: it neither reads nor checks the limit
        options = actions.WriteOptions()
    for t in targets:
        if op == "remove" and t.raw_path is None and not args.dry_run:
            logger.warning("%s: raw folder is missing; the trash copy will be the only copy.", t.key)
        try:
            if op == "repair":
                res = actions.repair_one(t, archive_root, record, dry_run=args.dry_run, reporter=reporter, options=options)
            else:
                res = actions.remove_one(t, archive_root, record, dry_run=args.dry_run)
        except Exception as exc:  # the journal stays; the next run finishes the work
            done()
            _print_summary(options)
            logger.error("%s: %s stopped: %s", t.key, op, exc)
            logger.error("The journal was kept. Run `brkraw backup %s %s` again to finish.", op, t.key)
            rest = [x.key for x in targets[targets.index(t) + 1:]]
            if rest:
                logger.error("Not started: %s", ", ".join(rest))
            return 1
        if not res.ok:
            done()
            _print_summary(options)
            logger.error("%s: %s", t.key, res.message)
            if res.verify is not None:
                _log_verify(t.key, res.verify)
            rest = [x.key for x in targets[targets.index(t) + 1:]]
            if rest:
                logger.error("Not started: %s", ", ".join(rest))
            return 1
        logger.info("%s: %s", t.key, res.message)
    done()
    _print_summary(options)
    return 0


@_guard
def cmd_repair(args: argparse.Namespace) -> int:
    return _run_changes(args, "repair")


@_guard
def cmd_remove(args: argparse.Namespace) -> int:
    return _run_changes(args, "remove")


@_guard
def cmd_purge(args: argparse.Namespace) -> int:
    _banner()
    try:
        raw_root, archive_root = _paths(args, need_raw=False)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    try:
        targets = actions.resolve_targets("purge", args.keys, raw_root=None, archive_root=archive_root)
    except actions.TargetError as exc:
        return _report_problems(exc.problems)

    # The trash copy is the LAST COPY when the KEY has neither a raw folder nor a live archive.
    # Without a known raw folder we cannot tell, so that counts as no raw folder (the safe side).
    raws = layout.raw_candidates(raw_root) if raw_root is not None else {}
    others = layout.raw_non_datasets(raw_root) if raw_root is not None else {}
    live = layout.archive_candidates(archive_root)
    last = [t.key for t in targets if t.key not in raws and t.key not in others and not live.get(t.key)]
    total = 0
    for t in targets:
        for gen in t.generations:
            size = actions.tree_bytes(gen)
            total += size
            logger.info("%s: %s (%d bytes)%s", t.key, gen, size,
                        "  LAST COPY (no raw folder, no archive)" if t.key in last else "")
    logger.info("Total: %d trash generation(s), %d bytes.", sum(len(t.generations) for t in targets), total)
    if args.dry_run:
        logger.info("Dry run: nothing deleted.")
        return 0
    if last and args.yes and not getattr(args, "last_copy", False):
        logger.error(
            "LAST COPY: %s has no raw folder and no archive; its trash copy is the only copy. "
            "--yes is not enough: pass --last-copy as well, or run in a terminal and type the KEY. Nothing deleted.",
            ", ".join(last),
        )
        return 2
    if not args.yes:
        if not sys.stdin.isatty():
            logger.error("Permanent delete needs confirmation: pass --yes or run in a terminal. Nothing deleted.")
            return 2
        try:
            for key in last:
                typed = input("LAST COPY of %s. Type the KEY (%s) to delete it permanently: " % (key, key)).strip()
                if typed != key:
                    logger.info("Cancelled; nothing deleted.")
                    return 2
            if len(last) < len(targets):
                answer = input("Type 'yes' to delete these permanently: ").strip()
            else:
                answer = "yes"
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer != "yes":
            logger.info("Cancelled; nothing deleted.")
            return 2

    registry_path = archive_root / args.registry
    registry = load_registry(registry_path)
    record = _recorder(registry, registry_path, dry_run=False)
    for t in targets:
        res = actions.purge_one(t, archive_root, record, dry_run=False)
        for gen in res.deleted:
            logger.info("%s: deleted %s", t.key, gen)
        if not res.ok:
            logger.error("%s: %s", t.key, res.message)
            rest = [x.key for x in targets[targets.index(t) + 1:]]
            if rest:
                logger.error("Not started: %s", ", ".join(rest))
            return 1
        logger.info("%s: %s", t.key, res.message)
    return 0


def _unfinished_work(archive_root: Path) -> List[str]:
    """Why a registry conversion must wait: unfinished journals and partial files, one text each."""
    out: List[str] = []
    for key, j in layout.list_journals(archive_root).items():
        out.append("%s: unfinished %s (step %s); finish it first" % (key, j.get("op"), j.get("step")))
    for key, path in layout.partial_files(archive_root).items():
        out.append("%s: partial file %s; remove or finish it first" % (key, path.name))
    return out


def _v2_preview(old: Dict[str, Any], new: Dict[str, Any]) -> str:
    old_rows = old.get("datasets") if isinstance(old.get("datasets"), dict) else {}
    lines = ["%-30s %-12s %-12s -> %-12s %-12s %s" % ("KEY", "OLD_STATUS", "OLD_VERIFY", "WHERE", "PROOF", "NEXT")]
    counts: Dict[str, int] = {}
    for key in sorted(new.get("datasets", {})):
        entry = new["datasets"][key]
        old_entry = old_rows.get(key)
        old_status = str(old_entry.get("status", "-")) if isinstance(old_entry, dict) else "-"
        state = model.row_state(entry, model.live_issues([str(i) for i in entry.get("issues", [])], None, False))
        counts[state.next_token] = counts.get(state.next_token, 0) + 1
        lines.append("%-30s %-12s %-12s -> %-12s %-12s %s" % (
            key[:30], old_status, model.v1_verify_label(old_entry), state.where, state.proof, state.next))
    summary = ", ".join("%s=%d" % (t, counts[t]) for t in model.NEXT_TOKENS if t in counts) or "none"
    lines.append("%d KEY(s); NEXT: %s" % (len(new.get("datasets", {})), summary))
    return "\n".join(lines)


def _migrate_to_v2(args: argparse.Namespace) -> int:
    try:
        _, archive_root = _resolve_paths(args, need_raw=False, need_archive=True)
        _check_write_places(args, None, archive_root)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    registry_path = archive_root / args.registry
    waiting = _unfinished_work(archive_root)
    if waiting:
        for text in waiting:
            logger.error("%s", text)
        return _report_problems_none()
    if not registry_path.exists():
        logger.info("No registry at %s; nothing to convert.", registry_path)
        return 0
    try:
        _, old = read_registry_json(registry_path)
    except (OSError, ValueError) as exc:
        logger.error("Registry unreadable (%s): %s. Nothing was changed.", registry_path, exc)
        return 2
    if model.registry_version(old) == model.REGISTRY_VERSION:
        logger.info("Registry is already version 2; nothing changed.")
        return 0
    new = model.convert_v1_to_v2(old)
    logger.info("%s", _v2_preview(old, new))
    if args.dry_run:
        logger.info("Dry run: registry not written.")
        return 0
    save_registry(registry_path, new)
    logger.info("Registry converted to version 2: %s (the version 1 file was kept next to it).", registry_path)
    return 0


def _report_problems_none() -> int:
    logger.error("Nothing was changed.")
    return 2


@_guard
def cmd_migrate(args: argparse.Namespace) -> int:
    _banner()
    if getattr(args, "to_v2", False):
        return _migrate_to_v2(args)
    try:
        raw_root, archive_root = _resolve_paths(args, need_raw=not bool(args.no_scan), need_archive=True)
        _check_write_places(args, None if args.no_scan else raw_root, archive_root)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    registry_path = archive_root / args.registry

    if not args.no_scan:
        _maybe_prompt_save_backup_paths(args, raw_root=raw_root, archive_root=archive_root)
    legacy_path = Path(args.old_cache).expanduser()
    if not legacy_path.is_absolute():
        legacy_path = archive_root / legacy_path

    if args.old_cache == ".brk-backup_cache":
        logger.info("Using default legacy cache path (relative to archive_root).")
    logger.info("Archive root: %s", archive_root)
    logger.info("Command: brkraw backup migrate")
    logger.info("Migrating legacy cache -> registry")
    logger.info("Legacy cache: %s", legacy_path)
    logger.info("Registry: %s", registry_path)
    legacy = load_legacy_cache(legacy_path)
    if legacy is None:
        logger.error(
            "Legacy cache not found or unreadable: %s (tip: pass --old-cache /path/to/.brk-backup_cache)",
            legacy_path,
        )
        return 2

    registry = load_registry(registry_path)
    try:
        datasets = registry.get("datasets", {})
        existing = len(datasets) if isinstance(datasets, dict) else 0
    except Exception:
        existing = 0
    logger.info("Registry loaded: datasets=%d", existing)
    reporter, done = _make_progress(args)
    registry, migrated = migrate_legacy_cache_to_registry(
        legacy,
        registry,
        archive_root=archive_root,
        source_path=legacy_path,
        overwrite=bool(args.overwrite),
        keep_logs=int(args.keep_logs),
        reporter=reporter,
    )
    done()

    if not args.no_scan:
        reporter, done = _make_progress(args)
        snapshots = scan_datasets(raw_root, archive_root, reporter=reporter)
        done()
        registry = update_registry(registry, snapshots, raw_root=raw_root, archive_root=archive_root)
        width = _effective_print_width(root=args.root)
        logger.info(
            "%s",
            render_status_table(
                build_rows(registry, layout.list_journals(archive_root), layout.partial_files(archive_root)),
                max_width=width,
                show_issue_details=logger.isEnabledFor(logging.DEBUG),
            ),
        )

    if args.dry_run:
        logger.info("Dry run: registry not written (%d entries would migrate).", migrated)
        return 0
    save_registry(registry_path, registry)
    logger.info("Migrated %d dataset entries from %s", migrated, legacy_path.name)
    return 0


def cmd_about(args: argparse.Namespace) -> int:
    _banner()
    logger.info("python: %s", sys.executable)
    logger.info("brkraw_backup: %s", __file__)
    cfg_root = config_core.resolve_root(getattr(args, "root", None))
    logger.info("config root: %s", cfg_root)
    raw_cfg, arc_cfg = _get_backup_paths_from_config(root=getattr(args, "root", None))
    logger.info("config backup.rawdata: %s", raw_cfg or "-")
    logger.info("config backup.archive: %s", arc_cfg or "-")
    try:
        cfg_limit = _config_limit(getattr(args, "root", None))
        shown = "-" if cfg_limit is None else "%g Mbps" % actions.mb_to_mbps(cfg_limit)
    except ValueError as exc:
        shown = "invalid (%s)" % exc
    logger.info("config backup.%s: %s", CONFIG_BWLIMIT_KEY, shown)
    try:
        shown_staging = _config_staging(getattr(args, "root", None)) or "-"
    except ValueError as exc:
        shown_staging = "invalid (%s)" % exc
    logger.info("config backup.%s: %s", CONFIG_STAGING_KEY, shown_staging)
    return 0


_BACKUP_DESCRIPTION = """\
Archive raw ParaVision study folders as zip files and keep them verified.

main commands:
  status    show where each dataset is, what the archive was proven to hold and what to do next
            (--scan looks again, --issues shows what needs a fix)
  archive   zip, check and record raw folders that have no archive (never touches an existing archive)
  verify    check archives: --level list | crc (default) | content
  repair    rebuild one archive from raw, keeping the old one in the trash
  remove    move an archive into the trash
  purge     permanently delete trash copies (asks for confirmation)
  init      save the raw and archive folders in brkraw's config

advanced: migrate (--to-v2 converts the registry; or import a 0.3.x cache), about (versions and paths)

brkraw-backup never deletes raw folders.
"""


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[name-defined]
    backup_parser = subparsers.add_parser(
        "backup",
        help="Archive raw datasets as zip files and keep them verified.",
        description=_BACKUP_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = backup_parser.add_subparsers(dest="backup_command", metavar="command")

    st = sub.add_parser("status", help="Show recorded state; --scan looks again, --issues shows problems only.")
    st.add_argument("keys", nargs="*", metavar="KEY", help="Only these datasets.")
    _add_path_args(st)
    st.add_argument("--scan", action="store_true", help="Look at the raw and archive folders again and update the registry.")
    st.add_argument("--json", action="store_true", help="Print one JSON document (read-only, writes nothing; not with --scan).")
    st.add_argument("--issues", action="store_true", help="Show only datasets with NEXT = FIX or LOST (and the problem).")
    st.add_argument("--status", help="Filter by what to do next (comma-separated): %s." % ", ".join(model.NEXT_TOKENS))
    st.set_defaults(func=cmd_status, parser=st)

    cr = sub.add_parser("archive", help="Archive raw folders without an archive: zip, check and record them (never changes an existing archive).")
    cr.add_argument("keys", nargs="*", metavar="KEY", help="Only these raw folders (default: every raw folder without an archive).")
    _add_path_args(cr)
    _add_write_args(cr)
    cr.set_defaults(func=cmd_archive, parser=cr)

    # Deprecated alias of `archive`: callable, but without a help entry so it is not listed.
    ca = sub.add_parser("create")
    ca.add_argument("keys", nargs="*", metavar="KEY")
    _add_path_args(ca)
    _add_write_args(ca)
    ca.set_defaults(func=cmd_create_alias, parser=ca)

    ve = sub.add_parser("verify", help="Verify archives (list, crc or content).")
    ve.add_argument("keys", nargs="*", metavar="KEY", help="Archives to verify.")
    ve.add_argument("--all", action="store_true", help="Verify every archive in the archive folder.")
    ve.add_argument("--level", choices=list(LEVELS), default="crc",
                    help="list: names and sizes vs raw; crc: read every member (default, no raw needed); "
                         "content: crc plus raw file CRC-32 comparison.")
    ve.add_argument("--path", help="Which archive to use when a KEY has two (e.g. .zip and .PvDatasets).")
    _add_path_args(ve)
    ve.set_defaults(func=cmd_verify, parser=ve)

    rp = sub.add_parser("repair", help="Rebuild archives from raw; the old archive is kept in the trash.")
    rp.add_argument("keys", nargs="*", metavar="KEY", help="Archives to rebuild (at least one).")
    rp.add_argument("--path", help="Which archive to use when a KEY has two.")
    _add_path_args(rp)
    _add_write_args(rp)
    rp.set_defaults(func=cmd_repair, parser=rp)

    rm = sub.add_parser("remove", help="Move archives into the trash (nothing is deleted).")
    rm.add_argument("keys", nargs="*", metavar="KEY", help="Archives to move (at least one).")
    rm.add_argument("--path", help="Which archive to use when a KEY has two.")
    _add_path_args(rm)
    rm.set_defaults(func=cmd_remove, parser=rm)

    pg = sub.add_parser("purge", help="Permanently delete trash copies of the named keys.")
    pg.add_argument("keys", nargs="*", metavar="KEY", help="Keys whose trash copies to delete (at least one).")
    pg.add_argument("--yes", action="store_true", help="Do not ask for confirmation.")
    pg.add_argument("--last-copy", action="store_true",
                    help="With --yes: also delete a trash copy that is the last copy (no raw folder, no archive).")
    _add_path_args(pg)
    pg.set_defaults(func=cmd_purge, parser=pg)

    init_p = sub.add_parser("init", help="Register raw/archive paths into brkraw config.yaml.")
    _add_init_args(init_p)
    init_p.set_defaults(func=cmd_init, parser=init_p)

    mig_p = sub.add_parser(
        "migrate",
        help="(advanced) Convert the registry to version 2 (--to-v2), or import a legacy .brk-backup_cache.",
    )
    _add_migrate_args(mig_p)
    mig_p.add_argument(
        "--to-v2", dest="to_v2", action="store_true",
        help="Convert a version 1 registry to version 2 now (--dry-run previews it per KEY; the old file is kept).",
    )
    mig_p.add_argument(
        "--old-cache",
        default=".brk-backup_cache",
        help="Legacy pickle cache filename or path (default: .brk-backup_cache under archive_root).",
    )
    mig_p.add_argument("--overwrite", action="store_true", help="Overwrite existing legacy_cache entries.")
    mig_p.add_argument("--keep-logs", type=int, default=50, help="Keep last N legacy log records (default: 50).")
    mig_p.add_argument("--no-scan", action="store_true", help="Skip a post-migration scan/update.")
    mig_p.set_defaults(func=cmd_migrate, parser=mig_p)

    about_p = sub.add_parser("about", help="(advanced) Show plugin version and config paths.")
    about_p.add_argument("--root", help=_ROOT_HELP)
    about_p.set_defaults(func=cmd_about, parser=about_p)

    backup_parser.set_defaults(
        func=lambda args: (args.parser.print_help() or 2),  # type: ignore[attr-defined]
        parser=backup_parser,
    )
