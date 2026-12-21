# Interface for program readers

This page is for programs that read brkraw-backup state (for example an ingest). It describes two things: the machine-readable `status --json` output and the registry file. Everything here is additive: existing commands and registry format version 2 files keep working.

## `brkraw backup status --json`

```
brkraw backup status --json [KEY ...] [--archive PATH] [--registry NAME]
```

Prints one JSON document on stdout (keys sorted, indent 2) and exits 0. It reads the registry, the journal folder and the partial-file names in the archive folder, and computes WHERE and PROOF with the same code as the text table. It does not read the raw folder and needs no raw path.

- It writes nothing: no registry, no journal, no lock, no `.bak` copy. It works on a read-only mount of the archive folder.
- It cannot be combined with `--scan` (a scan writes the registry): that exits 2 with an error on stderr. Run `status --scan` first, then `status --json`.
- Positional `KEY` arguments limit `datasets` to those keys. A key is present in the output when it is in the registry, has a journal in the journal folder (an unreadable journal counts too), or has a partial file (`<KEY>.zip.partial`) in the archive folder. A requested key with none of these is absent. Without positional keys, every such key is listed.
- A registry file that does not exist is treated, silently, as an empty registry. A file that exists but cannot be read or parsed as a JSON object is also treated as an empty registry, and a warning is logged. In both cases `datasets` holds only keys that have a journal or a partial file, and is empty when there are none.
- A registry with a newer `version` than the installed brkraw-backup understands exits 2 with an error message and prints nothing on stdout.
- Exit 2 also when no archive folder is given or configured, or for a registry name or folder problem the other commands refuse too. Read stdout only when the exit code is 0.

### Document fields

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer | Version of this JSON document, currently `1`. |
| `registry_version` | integer | Registry format version the installed code writes, currently `2`. |
| `last_scan` | string or null | UTC time of the last `status --scan`, as stored in the registry. |
| `datasets` | object | One entry per KEY (the KEY is the object key). |

### Fields of each `datasets[KEY]`

| Field | Type | Meaning |
| --- | --- | --- |
| `where` | string | Where the data is: `BOTH`, `RAW_ONLY`, `ARCHIVE_ONLY` or `GONE`. |
| `proof` | string | What the current archive has been shown to hold: `NONE`, `FAILED:<reason>`, `CONTENT_OK`, `STALE`, `CONTENT_PAST`, `CONTENT_PAST_NOFP`, `CRC_OK` or `LIST_OK`. |
| `checked_at` | string or null | Time of the check behind `proof`; null when `proof` is `NONE`. |
| `issues` | array of strings | Issues of the KEY, including live ones from journals and partial files. Empty when none. |
| `archive_path` | string or null | Path of the archive file; null when the archive is not present. |
| `archive_bytes` | integer or null | Size of the archive file in bytes at the last scan or write; null when not present. |
| `archive_mtime_ns` | integer or null | Modification time of the archive file in nanoseconds; null when not present. |

A key with a journal or a partial file but no registry entry is reported as an empty entry: `where` is `GONE`, `proof` is `NONE`, `checked_at`, `archive_path`, `archive_bytes` and `archive_mtime_ns` are null, and `issues` holds `unfinished:<op>:<step>` (journal) and/or `partial_file`.

PROOF is computed from the stored check records every time; it is not stored. A check counts only while it belongs to the current archive (same path, size and mtime_ns). A reader must therefore use `proof` from this output and not copy the rule. `archive_bytes` and `archive_mtime_ns` let a reader compare the file it sees with what the check was made against.

### Example

```json
{
  "datasets": {
    "20240101_abc": {
      "archive_bytes": 123456789,
      "archive_mtime_ns": 1766000000000000000,
      "archive_path": "/archive/20240101_abc.zip",
      "checked_at": "2026-12-20T10:00:00+00:00",
      "issues": [],
      "proof": "CONTENT_OK",
      "where": "BOTH"
    }
  },
  "last_scan": "2026-12-20T09:55:00+00:00",
  "registry_version": 2,
  "schema_version": 1
}
```

## The registry file

The registry is `<archive>/.brkraw-backup-registry.json` (name set by `--registry`).

- **Format version 2 is stable for readers.** The top-level `version` is `2`. Fields are only added, not renamed or removed, within version 2. A reader should ignore fields it does not know. A version-1 file is converted in memory by brkraw-backup; the reader contract is version 2.
- **Replaced in one step.** A write goes to a temporary file in the same folder (the registry name plus `.tmp`), which is then moved over the registry with `os.replace`. A reader sees either the old file or the new file, never a half-written one. A reader needs no lock. The registry file does not disappear during a write; it is absent only before the first write, and a reader that cannot parse it can simply read it again later.
- Before the first write over an existing file that is unreadable or is version 1, brkraw-backup keeps a copy of it next to the registry and never overwrites an earlier copy: an unreadable file is kept as `<registry name>.<UTC stamp>.bak`, a version-1 file as the registry name without `.json` plus `.v1.json` (with a UTC stamp added if that name is taken). A stale temporary file left by an earlier crash is removed before the next write.

### Check record and the optional `sha256`

Each KEY has `checks` with records per level (`list`, `crc`, `content`). A record has `level`, `ok`, `reason`, `checked_at`, `archive_path`, `archive_bytes` and `archive_mtime_ns`; a `content` record also has `raw_fingerprint`. A record written for an archive that was copied through the staging folder also has `local` (`content`) and `remote` (`light` or `full`). A new check at a level replaces the stored record of that level.

`sha256` is an optional field of a check record. It is present only when the archive was written by `archive`, `create` or `repair` with `--remote-verify full`, where the copy was read back and compared with the digest computed while copying. It is a lowercase hex SHA-256 of the archive file as it was copied to the archive folder: an independent check made at the source. When the field is absent (for example `--remote-verify light`, or records written by older versions) nothing can be inferred from it.
