# brkraw-backup

CLI plugin that adds `brkraw backup`: archive raw Bruker ParaVision study folders
as zip files, check them, and repair or retire them safely.

**brkraw-backup never deletes a raw folder.** When an archive has passed
`verify --level content`, you delete the raw folder yourself.

## Getting started

Install the plugin:

```bash
pip install -U git+ssh://git@github.com/BrkRaw/brkraw-backup.git
```

Save the raw and archive folders in `~/.brkraw/config.yaml`:

```bash
brkraw backup init /path/to/raw_dir /path/to/archive_dir
```

Then:

```bash
brkraw backup status --scan        # look at both folders and record what is there
brkraw backup archive               # archive every raw folder that has no archive yet
brkraw backup verify --all         # read every archive and check its CRCs
```

Every command can take `--rawdata DIR` and `--archive DIR` instead of the saved
paths, and `--dry-run` to show what would happen without changing anything.

## Commands

| Command | What it does | Changes files? |
| --- | --- | --- |
| `status` | Shows the recorded state. `--scan` looks again, `--issues` shows only problems. | registry only (`--scan`) |
| `archive [KEY...]` | Makes `<KEY>.zip` for raw folders without an archive, then verifies it at `content` level. | new archives only |
| `verify KEY... \| --all` | Checks archives at `--level list`, `crc` (default) or `content`. | registry only |
| `repair KEY...` | Rebuilds archives from raw; the old archive is kept in the trash. | the named archives |
| `remove KEY...` | Moves archives into the trash. | the named archives |
| `purge KEY...` | Permanently deletes trash copies of the named keys, after confirmation. | the trash only |
| `init RAW ARCHIVE` | Saves the two folders in brkraw's config. | config only |
| `migrate --to-v2`, `migrate`, `about` | Advanced: convert the registry to version 2; import a legacy cache; show versions and paths. | registry (`migrate`) |

A *KEY* is the raw folder name; its archive is `<KEY>.zip` (or a ParaVision
`<KEY>.PvDatasets` export) in the archive folder.

`repair`, `remove` and `purge` need at least one KEY; there is no "all archives"
default. When several KEYs are given, every one is checked before anything
changes: an unknown name, a name with two archives, or a name with unfinished
work stops the whole call (exit code 2).

### `status`

```bash
brkraw backup status                  # from the registry (no folder scan)
brkraw backup status --scan           # look at raw and archive folders again
brkraw backup status --scan --issues  # only datasets with a problem, with the problem
brkraw backup status --status BACKUP,VERIFY,FIX
```

Columns: `KEY`, `WHERE`, `PROOF`, `NEXT`, raw size, archive size, `BACKUP_AT` and
`CHECKED_AT` (the time of the check behind `PROOF`). Without `--scan` the header
says "as of <last scan time>". Problems include
`duplicate_archive` (a KEY has both `.zip` and `.PvDatasets`),
`unfinished:<op>:<step>` (an interrupted `repair`/`remove`) and `partial_file`
(an interrupted `archive`). Unfinished work is shown even without `--scan`.

Each KEY has three values. `NEXT` is computed when `status` runs from the stored
facts; it is never stored.

**WHERE**: where the dataset was last seen (last scan, or the last action on that KEY).

| WHERE | Meaning |
| --- | --- |
| `RAW_ONLY` | raw folder only, no archive |
| `BOTH` | raw folder and archive |
| `ARCHIVE_ONLY` | archive only |
| `GONE` | neither; only a registry row is left |

**PROOF**: what the current archive has been shown to hold, from `verify`/`archive`/`repair` checks.

Only checks of the current archive count. A check belongs to an archive by
archive path plus size plus modification time. When the archive is removed,
replaced or changed, earlier checks stop counting for `PROOF` (they stay in the
history).

`PROOF` is decided in this order; the first matching rule wins, so each row gets
exactly one value:

1. `NONE`: no check of the current archive.
2. `FAILED:<reason>`: the most recent check of the current archive failed.
3. From here on only checks that passed after the most recent failure count.
4. A content check passed and the raw folder is present:
   - a. `CONTENT_OK`: the check recorded a raw fingerprint and it equals the current raw fingerprint.
   - b. `STALE`: otherwise (the fingerprint differs, or none was recorded).
5. A content check passed and the raw folder is gone:
   - a. `CONTENT_PAST`: the check recorded a raw fingerprint, and the last raw fingerprint seen in the registry (kept after the raw folder disappears) is missing or equal to it.
   - b. `CONTENT_PAST_NOFP`: otherwise (no fingerprint was recorded, as in checks migrated from version 1, or the raw folder changed after the check and before it disappeared).
6. `CRC_OK`: a crc check passed (and no content check passed).
7. `LIST_OK`: only a list check passed.

Strength, strongest first: `CONTENT_OK`, `CONTENT_PAST`, `CONTENT_PAST_NOFP`,
`CRC_OK`, `LIST_OK`, `STALE`, `NONE`. `FAILED:<reason>` is a fault, not a strength.

**Most complete backup.** Before raw deletion it is `WHERE=BOTH` with
`PROOF=CONTENT_OK` (`NEXT=SAFE_TO_DELETE_RAW`, as of the last scan: run
`status --scan` first). After deletion it is `ARCHIVE_ONLY` with `CONTENT_PAST`.

**NEXT**: the one thing to do. Decided in this order; the first match wins, so
every (`WHERE`, `PROOF`) pair gives exactly one value.

1. `FIX:<reason>`: for `unfinished:<op>:<step>`, `partial_file`, `duplicate_archive`, `archive_unreadable`, `raw_unreadable`, `not_a_dataset`, and for `PROOF=FAILED:<reason>`. Fix the cause first: rerun the interrupted `repair`/`remove`; delete or `remove` the extra archive; `repair KEY` for a bad archive; check the raw folder for an unreadable one.
2. `BACKUP`: `WHERE=RAW_ONLY`. Run `brkraw backup archive KEY`.
3. `WHERE=BOTH`: `SAFE_TO_DELETE_RAW` when `PROOF=CONTENT_OK` (the archive matches the raw folder; you may delete the raw folder yourself, brkraw-backup never does); otherwise `VERIFY` (`brkraw backup verify KEY --level content`).
4. `WHERE=ARCHIVE_ONLY`: `DONE` when `PROOF` is `CONTENT_PAST`, `CONTENT_PAST_NOFP` or `CRC_OK` (nothing more can be proven without the raw folder; `PROOF` shows how strong `DONE` is); `VERIFY` when `PROOF` is `NONE` or `LIST_OK` (`brkraw backup verify KEY`).
5. `LOST`: `WHERE=GONE`. Neither raw nor archive exists. Restore from elsewhere, or `purge` the trash copy only on purpose.

`--status` filters on `NEXT`. Valid tokens: `BACKUP`, `VERIFY`, `SAFE_TO_DELETE_RAW`,
`DONE`, `FIX`, `LOST` (comma-separated). An unknown token exits 2 and lists the
valid ones. There are no aliases; an old name such as `TODO` or `OK` gets a
one-line hint naming the new value. `--issues` shows every row whose `NEXT` is
`FIX` or `LOST`.

**STATUS vs checks and staleness.** `status` without `--scan` reads the registry; it
does not look at the disk again. Every action updates its own KEY's row (`archive`:
`WHERE`, backup and the content check; `repair`: the same; `verify`: the checks;
`remove`: `WHERE`; `purge`: trash only), so a plain `status` is current for keys
touched since the last scan. A passing content check is tied to the raw folder as
it was: a fingerprint (sha256 over every file's relative path, size and
modification time; symlinks by target) is stored with it. If the raw folder changes
afterwards, `PROOF` becomes `STALE` and `NEXT` goes back to `VERIFY`, so
`SAFE_TO_DELETE_RAW` never shows for a raw folder that changed after the check.
The fingerprint is computed by `status --scan`, `archive`, `repair` and
`verify --level content`.

**Raw dataset rule.** A raw dataset is a non-dot directory directly under the raw
folder that holds a `subject` file. A directory without it is listed with
`NEXT=FIX:not_a_dataset` and is never archived by `archive` (a warning; exit 0 if
nothing else failed). A directory whose name contains `import` is still excluded.

`status --scan` loads each folder with brkraw to count scans; it is a quick look,
not a verification. Use `verify` for that.

### `archive`

```bash
brkraw backup archive              # every raw folder without an archive
brkraw backup archive S1 S2        # only these
brkraw backup archive --dry-run
```

`create` is the deprecated alias of `archive` (renamed in 0.4.0): it behaves the same, prints `brkraw backup: 'create' is renamed to 'archive'; 'create' will be removed in a future release.` to stderr, and is not listed in `--help`.

Only raw datasets (see "Raw dataset rule" above) are archived. `archive` never touches an existing archive: a KEY that already has one is
skipped. It writes `<KEY>.zip.partial`, checks it at `content` level against the
raw folder, and only then puts it in place as `<KEY>.zip`. If the check fails (for
example the raw folder changed while it was being archived), nothing is left
behind and the exit code is 1. Any error while writing, checking or placing a KEY
removes that KEY's `.partial` file and reports the error; other KEYs continue, and
the exit code is 1 if any KEY failed. Files dated before 1980 are stored with the
zip minimum date (verify compares the stored CRC, not the date). A broken symlink
or an unreadable file fails that KEY with `unreadable_raw_file:<relpath>`.

### Network destinations

When the archive folder is on a network drive, `archive` (and `repair`, which also writes a new archive) does not build the zip on the drive. Each KEY goes through these steps:

1. Staging. The zip is built in a local staging folder: `--staging DIR`, else the environment variable `BRKRAW_BACKUP_STAGING`, else the config setting `backup.staging`, else the system temp folder. Before writing, the free space there is checked against the raw folder size; if it is too small that KEY fails with a clear message and nothing is written (there is no fallback to writing on the drive). The staging file is always removed, also after an error or Ctrl-C.
2. Local content check. The staging zip is checked at `content` level against the raw folder. A failed check leaves nothing on the network.
3. One sequential copy to `<KEY>.zip.partial` in the archive folder (paced by default, see "Bandwidth limit" below), then it is put in place as `<KEY>.zip`. An existing archive is never overwritten.
4. Remote check of the copy, `--remote-verify light|full` (default `light`). `light` compares the file size and the zip directory (members, sizes, CRCs) with the checked staging zip; it reads only the end of the file. `full` reads the copy back once and compares its sha256 with the one computed while copying. The registry check record stores what was done (local content check plus remote light or full), so `status` stays truthful.

Options (on `archive` and `repair`):

| Option | Meaning | Default |
| --- | --- | --- |
| `--staging DIR` | Local folder for building and checking the zip. Needs free space for the raw folder. | `$BRKRAW_BACKUP_STAGING`, else config `backup.staging`, else system temp |
| `--remote-verify light\|full` | Check of the copy in the archive folder. | `light` |
| `--bwlimit MB/S` | Limit the copy to the archive folder to this many MB/s (1 MB = 2**20 bytes; 0 = unlimited). | `5` |
| `--bwlimit-mbps N` | The same limit in decimal megabits per second (N * 1,000,000 / 8 bytes/s). Cannot be combined with `--bwlimit`. 0 = unlimited. | from config, else 5 MB/s |
| `--compresslevel 0-9` | Deflate level. | `6` (same members and CRCs as before) |
| `--store` | Store files without compression; overrides `--compresslevel`. | off |

```bash
brkraw backup archive --staging /scratch/stage --bwlimit 20 --remote-verify full
brkraw backup archive --bwlimit-mbps 40   # about 4.8 MB/s
brkraw backup archive --bwlimit 0         # unlimited
brkraw backup archive --store     # fast, larger archives
```

#### Bandwidth limit

Since 0.4.1 the copy to the archive folder is limited to 5 MB/s (about 42 Mbps) by default, so a long copy does not fill the network card and stall the network. `--bwlimit 0` (or `--bwlimit-mbps 0`) lifts the limit.

- Units: `--bwlimit MB/S` uses 1 MB = 2**20 bytes. `--bwlimit-mbps N` uses decimal megabits per second, so 50 Mbps is 6,250,000 bytes/s (about 5.96 MB/s). Give only one of the two; both together are refused. Negative, NaN and infinite values are refused before anything is written.
- Config setting: `backup.bwlimit_mbps` in brkraw's `config.yaml`, same unit and rules as `--bwlimit-mbps`. A value that is not a number is refused with the setting's name. `init` and the save-paths prompt keep it, and `about` shows it.

```yaml
backup:
  bwlimit_mbps: 40
  staging: ~/brkraw-staging
```

- Staging setting: `backup.staging` is a folder path (a string; `~` is expanded). Order: `--staging DIR`, then `BRKRAW_BACKUP_STAGING`, then the config, then the system temp folder. A value that is not a non-empty string is refused with the setting's name. The notice and `--dry-run` show the staging folder and its source. `init` and the save-paths prompt keep it, and `about` shows it.

- Order: command line (an explicit 0 included) beats the config setting, which beats the built-in 5 MB/s. A command-line `--bwlimit 0` therefore lifts a limit set in the config for one run.
- Notice: `archive` and `repair` print the rate in use once per run (not once per KEY), in MB/s and Mbps, with its source (command line, config or default), or "unlimited". `--dry-run` prints the same line.
- How it paces: with a limit, the copy is written in small blocks (at most 128 KiB; about 102 KiB at 5 MB/s). The run waits for its turn before each block, and each block is flushed and fsynced. The starts of blocks are spaced by block size / rate, so a slow drive still reaches the set rate. Time lost in a stall is not made up afterwards: in any time window the data sent stays within rate * window plus 256 KiB. One pacer serves every KEY of the run. With `--bwlimit 0` the old path is used: 8 MiB blocks and one fsync at the end.
- Which steps are limited: the copy to the archive folder, the read-back of `--remote-verify full`, the trash copy of `repair` on drives without hard links and its byte-for-byte comparison, and the comparison of an interrupted `repair`. Not limited: the `verify` command (it reads the archive at full speed), the local staging build and local checks, and `remove`. Two commands running at once each have their own limit.
- Summary: after an `archive` or `repair` run that sent data (also when some KEYs failed; not for a dry run or when nothing was sent) one line gives totals only: bytes sent, time spent sending, effective MB/s and Mbps, time waiting for the limit and the configured rate. Read-back bytes are counted apart from bytes sent. No KEY, path or patient identifier is printed.
- Example copy time: at 5 MB/s, 1 GiB takes about 3.4 minutes and 10 GiB about 34 minutes. At `--bwlimit-mbps 40` the same 10 GiB takes about 36 minutes. This is the time of the copy only; staging and the checks come on top.
- On a 100 Mbps link (at most about 12 MB/s) keep the limit at 40-50 Mbps.
- Limits of the limiter: it limits what this program writes. SMB caching, protocol overhead and retransmits can change the rate on the wire, so it is no hard ceiling for the network card.

Optional operator check (not run by us): on a disposable SMB folder, record one-second counters of the network card and the p50, p95 and maximum SSH round-trip time, once with the default limit and once with `--bwlimit 0`, and compare them.

### `verify`

```bash
brkraw backup verify S1                    # crc level
brkraw backup verify --all
brkraw backup verify S1 --level content    # also compare with the raw folder
brkraw backup verify S1 --path S1.PvDatasets
```

| Level | Checks | Needs raw | Reads |
| --- | --- | --- | --- |
| `list` | file names and sizes match the raw folder | yes | archive directory only |
| `crc` (default) | every member reads back and matches its stored CRC-32 | no | the whole archive |
| `content` | `crc`, plus a CRC-32 of every raw file compared with the archive's | yes | the whole archive and the whole raw folder |

Failure reasons: `unreadable_zip` (the zip directory cannot be read),
`crc_mismatch`, `bad_data` (compressed data cannot be decoded),
`duplicate_member`, `missing_files`, `extra_files`, `size_mismatch`,
`content_mismatch` (same size, different content), `raw_changed` (the raw folder
changed during the check: a file's size, modification time, change time or inode
differs between the start and the end, or the folder could not be read). `list` and `content` refuse a KEY without a raw folder
(exit code 2); with `--all` such keys are skipped with a warning.

`content` compares CRC-32 values, so two different files with the same CRC-32
(about 1 in 4.3 billion) would not be told apart. It protects against accidents,
not against deliberate tampering.

### `repair`

```bash
brkraw backup repair S1
brkraw backup repair S1 --dry-run
brkraw backup repair S1 --path S1.zip   # when S1 has two archives
```

For each KEY, in this order, with a journal in
`<archive>/.brkraw-backup-journal/<KEY>.json`:

1. build the zip in local staging (not on the archive drive) and check it there
   at `content` level; if the check fails, the staged file is removed and the
   old archive stays as it was;
2. copy the checked zip once to `<KEY>.zip.partial` in the archive folder and
   check that copy again (`--remote-verify`); if this fails, the partial file is
   removed and the old archive stays as it was;
3. put a copy of the old archive in `<archive>/.brkraw-backup-trash/<KEY>/<UTC time>/`
   (a hard link on the same disk, otherwise a copy that is compared byte by byte);
4. replace the archive with the new file in one step (`os.replace`).

The archive path always holds a whole archive: the old one before step 4, the
checked new one after it. If a run stops part way, `status` shows
`unfinished:repair:<step>` and running `repair KEY` again finishes it. If it
stopped after step 4 and the raw folder has changed since, the rerun finishes on a
`crc` check of the new archive and tells you to run `repair` again to include the
change. `repair`
refuses a KEY whose raw folder is missing (exit code 2); nothing is changed.
It also refuses (exit 2, nothing changed) a KEY whose only archive is a
`.PvDatasets` export, unless `--path` names a `.zip`; it never writes zip bytes
under a `.PvDatasets` name. If a rerun finds a journal at step 3 or later and the
content check fails, the journal is kept and the message says which file (old or
new) is now at the archive path. The trash generation directory is recorded in the
journal before it is created.

### `remove` and `purge`

```bash
brkraw backup remove S1          # move S1's archive into the trash
brkraw backup purge S1           # asks: type "yes" to delete permanently
brkraw backup purge S1 --yes
```

`remove` only moves the archive into `<archive>/.brkraw-backup-trash/<KEY>/<UTC time>/`
in one step; nothing is deleted. `purge` deletes only what is in the trash for the
named KEYs. It lists the paths and sizes first and needs `yes` (or `--yes`).
When a KEY has no raw folder and no live archive, its trash copy is the last copy:
`purge` lists it as `LAST COPY` and needs the KEY typed back, or `--yes --last-copy`
(`--yes` alone is not enough). If a
deletion fails it stops and tells you what was already deleted.

### Exit codes

`0` done, `1` a check or step failed (the message says what; unfinished work keeps
its journal), `2` nothing was done (bad name, missing raw for `repair`, unknown
command, refused confirmation).

## Registry version 2 and migration

0.3.0 writes registry format version 2 in `<archive>/.brkraw-backup-registry.json`.
Per KEY it holds `raw{}` (present, path, bytes, files, fingerprint, loadable, scan
count, seen time), `archive{}` (present, paths, bytes, mtime_ns, loadable, scan
count, seen time), `checks{}` (the latest `list`, `crc` and `content` check; the
content check carries the raw fingerprint), `history` (at most 20 check or action
records), `backup{}` (time, `create` or `repair`, archive path; `archive` records `create`) and `issues`.
`STATUS` is not stored; it is recomputed.

Migration from 0.1.x and 0.2.0 registries (version 1):

- Reading a version 1 registry converts it in memory; nothing is written.
- The first command that writes the registry first copies the old file to
  `.brkraw-backup-registry.v1.json` in the archive folder (never overwriting; if
  one exists the copy gets a UTC timestamp in its name), then writes version 2.
  Read-only commands and `--dry-run` never write anything.
- Preview the result without writing: `brkraw backup migrate --to-v2 --dry-run`
  prints, per KEY, old `STATUS` and `VERIFY` and the new `WHERE`/`PROOF`/`NEXT`,
  with counts. Without `--dry-run` it converts now.
- Old content checks carry no raw fingerprint: `PROOF` becomes `STALE` while the raw
  folder exists (`NEXT=VERIFY`: run `verify --level content` again) and
  `CONTENT_PAST_NOFP` when it is gone. Old `crc` and `list` checks keep their level. A
  check whose archive is gone does not count.
- Rows from the legacy cache `migrate` (key is a full raw path) are normalised to
  the folder name; `WHERE` comes from the next scan (`GONE` until then).
- Running it on a version 2 registry changes nothing. It is refused (exit 2,
  nothing written) while a journal or a `.partial` file exists.
- An unreadable registry is never overwritten from read-only paths; a write path
  keeps it as `.bak` with a UTC timestamp.

## Changes in 0.3.0

Summary: status model v2 (`WHERE`, `PROOF`, `NEXT`), registry version 2 with
automatic, backed-up migration from version 1, and safety fixes in `create`,
`repair`, `remove` and `purge` (checked `.partial` files, journals, last-copy
protection, no writes outside the archive folder).

The `STATUS` column was replaced by `WHERE`, `PROOF` and `NEXT`, without aliases.
`--status` takes only `NEXT` values:

| Removed status name | Use instead |
| --- | --- |
| `TODO`, `NEED_BACKUP`, `MISSING` | `BACKUP` |
| `OK` | `VERIFY` or `SAFE_TO_DELETE_RAW` (depends on `PROOF`) |
| `ARCHIVED`, `RAW_REMOVED` | `DONE` |
| `UNFINISHED`, `CORRUPT`, `INVALID`, `DUPLICATE`, `MISMATCH`, `UNKNOWN` | `FIX` (the reason follows: `FIX:<reason>`) |

Also new: registry version 2 with automatic migration (see above), the raw dataset
rule (`subject` file), `CHECKED_AT`, `STALE` proof after raw changes, the proof names `CONTENT_PAST` and
`CONTENT_PAST_NOFP` for a passing content check whose raw folder is gone (the
registry keeps the last raw fingerprint after the folder disappears), and the
data-safety behaviour in `create`, `repair` and `purge`. The `.bak` write on an
unreadable registry no longer happens on read-only paths. Rule unchanged:
brkraw-backup never deletes a raw folder.

## Changes in 0.2.0

The command set was replaced without aliases:

| Removed | Use instead |
| --- | --- |
| `info`, `registry` | `status` |
| `scan` | `status --scan` |
| `review` | `status --scan --issues` |
| `run` | `archive` (to rebuild an archive: `repair KEY`) |
| `run --delete-raw` | removed; delete raw folders yourself after `verify --level content` |
| `run --rebuild` | `repair KEY` |
| `--integrity` | `verify --level list` / `content` |

The old names no longer exist anywhere in the code: typing one gives argparse's
ordinary "invalid choice" error, exit code 2, and nothing is changed. `status`, `archive`, `verify`, `repair`, `remove` and
`purge` take the folders from the config or from `--rawdata`/`--archive` (not as
positional arguments). The registry keeps entries written by 0.1.x.

## Files in the archive folder

| Path | Written by |
| --- | --- |
| `<KEY>.zip` | `archive`, `repair` |
| `<KEY>.zip.partial` | `archive`, `repair` while writing |
| `.brkraw-backup-registry.v1.json` | the first write on a version 1 registry (copy of the old file) |
| `.brkraw-backup-registry.json` | `status --scan`, `archive`, `verify`, `repair`, `remove`, `purge`, `migrate` (not with `--dry-run`) |
| `.brkraw-backup-journal/<KEY>.json` | `repair`, `remove` while running |
| `.brkraw-backup-trash/<KEY>/<UTC time>/` | `repair`, `remove`; emptied by `purge` |

Everything brkraw-backup writes stays in the archive folder, so the archive
folder may not be the raw folder or inside it, and `--registry` must be a plain
file name (both refused with exit code 2). New files are created fresh: a stale
`.partial` or temporary file, or a link someone left under that name, is removed
by name first and never written through. A journal whose paths are not exactly
this key's own files is refused, and nothing is changed.

Running two brkraw-backup commands on the same archive folder at the same time is
not supported.
