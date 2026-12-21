# Release v0.4.2

Date: unreleased

Read-only status for programs, and the archive sha256 in the check record.

- New: `status --json` prints one JSON document with, per KEY, `where`, `proof`, `checked_at`, `issues`, `archive_path`, `archive_bytes` and `archive_mtime_ns`. It writes nothing and works on a read-only mount of the archive folder. It cannot be combined with `--scan`. PROOF comes from the same code as the text table.
- New: with `--remote-verify full`, the sha256 of the archive (already computed during the copy) is recorded as the optional `sha256` field of the check record.
- New: `docs/interface.md` documents the JSON schema, the registry replace in one step (temporary file, then `os.replace`: a reader sees the old or the new file, never half) and that registry format version 2 is stable for readers.
- Existing commands, exit codes and registry format version 2 files are unchanged; no migration is needed.

# Release v0.4.1

Date: 2026-12-19

Default bandwidth limit for archive writes.

- Change: the copy to the archive folder is now limited to 5 MB/s by default (it was unlimited), so a long copy does not stall the network. Use `--bwlimit 0` for the old unlimited behaviour (8 MiB blocks, one fsync at the end). With a limit, blocks are at most 128 KiB, paced without catch-up bursts, and fsynced after each block.
- New: `--bwlimit-mbps N` on `archive`, `create` and `repair` (decimal megabits per second; cannot be combined with `--bwlimit`; 0 = unlimited).
- New: config setting `backup.bwlimit_mbps`. Order: command line (zero included), then config, then the 5 MB/s default.
- New: the notice of the run and `--dry-run` show the rate in MB/s and Mbps and its source; a transfer summary (totals only) is printed after a run that sent data.
- The limit also applies to `--remote-verify full` and to the trash copy of `repair` on drives without hard links. The `verify` command is not limited.
- New: config setting `backup.staging` for the staging folder. Order: `--staging`, `BRKRAW_BACKUP_STAGING`, config, system temp folder.
- Archive bytes, checks, exit codes and the registry format are unchanged.

# Release v0.4.0

Date: 2026-12-14
Lighter archiving toward network folders, and `create` is renamed to `archive`.

- New: lighter `archive` and `repair` toward a network archive folder. The zip is built and content-checked in a local staging folder (`--staging`, `BRKRAW_BACKUP_STAGING`, free-space check), copied once sequentially (`--bwlimit`), and the copy is checked with `--remote-verify light|full`. New `--compresslevel 0-9` and `--store`. Defaults keep the archive members and CRCs unchanged. See "Network destinations" in the README.
- Change: `create` is renamed to `archive`. `create` stays as a deprecated alias with the same behaviour and exit codes; it prints one line to stderr and will be removed in a future release.
- No registry migration is needed: the registry stays at version 2 and 0.3.0 registries are read as they are.

# Release v0.3.0

Date: unreleased
First release on PyPI. Changes since 0.2.0 (the 0.3.0rc1 candidate was never published).

- New: status model version 2. Each KEY has three values: `WHERE` (where the data is), `PROOF` (what the current archive has been shown to hold) and `NEXT` (the one thing to do). `STATUS` is no longer stored; it is recomputed.
- New: registry format version 2 in `<archive>/.brkraw-backup-registry.json`, with per-KEY `raw`, `archive`, `checks`, `history`, `backup` and `issues` records. Content checks carry the raw fingerprint.
- Migration from 0.2.x (and 0.1.x): a version 1 registry is converted in memory when read. The first command that writes the registry first copies the old file to `.brkraw-backup-registry.v1.json` (never overwriting), then writes version 2. Read-only commands and `--dry-run` write nothing. Preview with `brkraw backup migrate --to-v2 --dry-run`.
- Migration: old content checks have no raw fingerprint, so `PROOF` becomes `STALE` while the raw folder exists (run `verify --level content` again) and `CONTENT_PAST_NOFP` once it is gone. Old `crc` and `list` checks keep their level.
- Decision order: `PROOF` and `NEXT` are each decided in one explicit order, the first matching rule wins, so every (`WHERE`, `PROOF`) pair gives exactly one value. `PROOF` after the raw folder is gone is `CONTENT_PAST` (raw fingerprint recorded and matching) or `CONTENT_PAST_NOFP` (no fingerprint recorded). The old names for these values are replaced.
- Fix (data safety): `create` cleans up after an error and no longer leaves a partial archive; a raw file with a modification date before 1980 is written with the zip minimum date; a broken symlink fails only that KEY.
- Fix (data safety): `repair` refuses a KEY whose only archive is a `.PvDatasets` export (it would write zip bytes under that name); an interrupted `repair` or `remove` is rerun safely; `purge` keeps the last copy of a dataset.
- Change: `status --status` filters on `NEXT`; `--issues` shows every row whose `NEXT` is a `FIX:<reason>`.
- Requires brkraw>=0.6.1.
