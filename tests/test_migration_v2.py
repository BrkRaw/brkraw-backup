"""Registry v1 -> v2: the in-memory read, the first-write copy and `migrate --to-v2`.

Synthetic registries and data only (tmp_path).
"""
import copy
import hashlib
import json
import logging
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

import fixtures as F
from brkraw.cli.main import main
from brkraw_backup import core, layout, model

REG = ".brkraw-backup-registry.json"
V1_COPY = ".brkraw-backup-registry.v1.json"


# --- helpers ---------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture
def env(tmp_path):
    raw = tmp_path / "raw"
    arc = tmp_path / "archive"
    raw.mkdir()
    arc.mkdir()
    return SimpleNamespace(tmp=tmp_path, raw=raw, arc=arc, cfg=tmp_path / "config")


def bk(env, cmd, *args):
    argv = ["backup", cmd, *[str(a) for a in args],
            "--rawdata", str(env.raw), "--archive", str(env.arc), "--root", str(env.cfg),
            "--no-config-prompt", "--no-progress"]
    return main(argv)


def state(root):
    root = Path(root)
    out = {}
    for dirpath, dirs, files in os.walk(root):
        for name in dirs + files:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                out[rel] = "link:" + os.readlink(p)
            elif p.is_dir():
                out[rel] = "dir"
            else:
                out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def v1_row(key, *, raw_present=True, arc_present=True, status="OK", verify=None, archive_path=None,
           raw_path=None, last_backup=None, issues=(), **extra):
    row = {
        "key": key, "raw_path": raw_path, "archive_path": archive_path if arc_present else None,
        "raw_present": raw_present, "archive_present": arc_present, "raw_valid": raw_present,
        "archive_valid": arc_present, "raw_scan_count": 1 if raw_present else None,
        "archive_scan_count": 1 if arc_present else None, "raw_sw_version": None, "archive_sw_version": None,
        "raw_bytes": 100 if raw_present else None, "archive_bytes": 50 if arc_present else None,
        "issues": list(issues), "status": status, "last_scan": "2026-11-01T10:00:00+00:00",
    }
    if verify is not None:
        row["verify"] = verify
    if last_backup:
        row["last_backup"] = last_backup
        row["last_backup_archive_path"] = archive_path
    row.update(extra)
    return row


def v1_registry(rows):
    return {"version": 1, "created_at": "2026-10-01T00:00:00+00:00", "updated_at": "2026-11-01T10:00:00+00:00",
            "raw_root": "/raw", "archive_root": "/archive", "datasets": rows}


def write_v1(env, data):
    path = env.arc / REG
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path


def verify_rec(level, ok, path, at="2026-11-02T10:00:00+00:00", reason=None):
    return {"level": level, "ok": ok, "reason": reason, "checked_at": at, "archive_path": str(path)}


def zip_file(env, key="S1"):
    """A real archive file for a v1 row to point at."""
    study = F.make_study(env.tmp / "src", key)
    return F.zip_study(study, env.arc / ("%s.zip" % key))


def next_of(entry):
    return model.row_state(entry).next


# --- the pure conversion -----------------------------------------------------------------------

def test_convert_0_1_x_registry_has_no_checks_and_drops_status(tmp_path):
    z = tmp_path / "S1.zip"
    z.write_bytes(b"zip")
    old = v1_registry({
        "S1": v1_row("S1", archive_path=str(z), raw_path="/raw/S1", status="OK"),
        "S2": v1_row("S2", arc_present=False, status="MISSING", raw_path="/raw/S2", issues=["archive_missing"]),
        "S3": v1_row("S3", raw_present=False, status="ARCHIVED", archive_path=str(z)),
    })
    before = copy.deepcopy(old)
    new = model.convert_v1_to_v2(old)
    assert old == before                                       # the input is not touched
    assert new["version"] == 2 and new["created_at"] == old["created_at"]
    assert new["raw_root"] == "/raw" and new["archive_root"] == "/archive"
    assert new["last_scan"] == "2026-11-01T10:00:00+00:00"
    s1 = new["datasets"]["S1"]
    assert "status" not in s1 and "verify" not in s1 and "key" not in s1
    assert s1["raw"]["present"] is True and s1["raw"]["path"] == "/raw/S1" and s1["raw"]["bytes"] == 100
    assert s1["raw"]["scan_count"] == 1 and s1["raw"]["fingerprint"] is None
    assert s1["archive"]["paths"] == [str(z)] and s1["archive"]["bytes"] == 3        # read from the disk
    assert s1["archive"]["mtime_ns"] == z.stat().st_mtime_ns
    assert s1["checks"] == {} and s1["backup"] is None
    assert [next_of(new["datasets"][k]) for k in ("S1", "S2", "S3")] == ["VERIFY", "BACKUP", "VERIFY"]
    assert model.row_state(new["datasets"]["S3"]).where == "ARCHIVE_ONLY"
    assert new["datasets"]["S2"]["issues"] == ["archive_missing"]


def test_convert_0_2_0_registry_maps_checks_backup_and_history(tmp_path):
    z = tmp_path / "S1.zip"
    z.write_bytes(b"zip-bytes")
    old = v1_registry({"S1": v1_row(
        "S1", archive_path=str(z), raw_path="/raw/S1", last_backup="2026-11-01T09:00:00+00:00",
        verify=verify_rec("content", True, z), last_repair="2026-11-03T09:00:00+00:00",
        last_repair_trash_path="/archive/.brkraw-backup-trash/S1/x/S1.zip",
        removed_at="2026-11-04T09:00:00+00:00", removed_trash_path="/t", purged_at="2026-11-05T09:00:00+00:00",
        legacy_cache={"source": "x"},
    )})
    s1 = model.convert_v1_to_v2(old)["datasets"]["S1"]
    assert s1["backup"] == {"at": "2026-11-01T09:00:00+00:00", "by": "create", "archive_path": str(z)}
    rec = s1["checks"]["content"]
    assert rec["ok"] is True and rec["archive_path"] == str(z)
    assert rec["archive_bytes"] == 9 and rec["archive_mtime_ns"] == z.stat().st_mtime_ns
    assert rec["raw_fingerprint"] is None
    actions = [h.get("action") or h.get("level") for h in s1["history"]]
    assert actions == ["create", "content", "repair", "remove", "purge"]
    assert s1["history"][2]["trash_path"].endswith("S1.zip")
    assert s1["legacy_cache"] == {"source": "x"}


def test_old_content_check_is_stale_with_raw_and_content_ok_without(tmp_path):
    z = tmp_path / "S1.zip"
    z.write_bytes(b"zip")
    old = v1_registry({
        "WITH_RAW": v1_row("WITH_RAW", archive_path=str(z), verify=verify_rec("content", True, z)),
        "NO_RAW": v1_row("NO_RAW", raw_present=False, status="ARCHIVED", archive_path=str(z),
                         verify=verify_rec("content", True, z)),
    })
    new = model.convert_v1_to_v2(old)["datasets"]
    st = model.row_state(new["WITH_RAW"])
    assert (st.where, st.proof, st.next) == ("BOTH", "STALE", "VERIFY")
    st = model.row_state(new["NO_RAW"])
    assert (st.where, st.proof, st.next) == ("ARCHIVE_ONLY", "CONTENT_PAST_NOFP", "DONE")


def test_old_crc_and_list_checks_keep_their_level(tmp_path):
    z = tmp_path / "S1.zip"
    z.write_bytes(b"zip")
    old = v1_registry({
        "CRC": v1_row("CRC", raw_present=False, status="ARCHIVED", archive_path=str(z),
                      verify=verify_rec("crc", True, z)),
        "LIST": v1_row("LIST", archive_path=str(z), verify=verify_rec("list", True, z)),
        "BAD": v1_row("BAD", archive_path=str(z), verify=verify_rec("crc", False, z, reason="crc_mismatch")),
    })
    new = model.convert_v1_to_v2(old)["datasets"]
    assert [model.row_state(new[k]).proof for k in ("CRC", "LIST", "BAD")] == ["CRC_OK", "LIST_OK", "FAILED:crc_mismatch"]
    assert next_of(new["CRC"]) == "DONE" and next_of(new["BAD"]) == "FIX:crc_mismatch"


def test_a_check_whose_archive_is_gone_does_not_count(tmp_path):
    gone = tmp_path / "gone.zip"
    old = v1_registry({"S1": v1_row("S1", archive_path=str(gone), verify=verify_rec("content", True, gone))})
    s1 = model.convert_v1_to_v2(old)["datasets"]["S1"]
    assert s1["checks"]["content"]["archive_bytes"] is None
    assert s1["archive"]["mtime_ns"] is None
    assert model.row_state(s1).proof == "NONE"


def test_old_issue_names_are_renamed(tmp_path):
    old = v1_registry({"S1": v1_row("S1", status="CORRUPT", issues=["archive_corrupt", "raw_invalid", "partial_file"])})
    assert model.convert_v1_to_v2(old)["datasets"]["S1"]["issues"] == ["archive_unreadable", "raw_unreadable", "partial_file"]


def test_legacy_pickle_rows_are_normalised_to_the_folder_name(tmp_path):
    old = v1_registry({
        "S1": v1_row("S1", raw_path="/raw/S1", archive_path=None, arc_present=False, status="MISSING"),
        "/old/data/raw/S1": {"key": "/old/data/raw/S1", "legacy_cache": {"source": "cache-a", "raw": {"path": "/old/data/raw/S1"}}},
        "/old/data/raw/S9/": {"key": "/old/data/raw/S9/", "legacy_cache": {"source": "cache-b"}},
        "S7": {"key": "S7", "legacy_cache": {"source": "cache-c"}},
    })
    new = model.convert_v1_to_v2(old)["datasets"]
    assert sorted(new) == ["S1", "S7", "S9"]
    assert new["S1"]["legacy_cache"]["source"] == "cache-a"       # kept under the existing row
    assert new["S1"]["raw"]["present"] is True                       # the real row is untouched
    for key, src in (("S9", "cache-b"), ("S7", "cache-c")):
        row = new[key]
        assert row["legacy_cache"]["source"] == src
        st = model.row_state(row)
        assert (st.where, st.next) == ("GONE", "LOST")                # WHERE comes from the next scan


def test_two_legacy_rows_for_one_name_are_both_kept(tmp_path):
    old = v1_registry({
        "/a/S9": {"key": "/a/S9", "legacy_cache": {"source": "one"}},
        "/b/S9": {"key": "/b/S9", "legacy_cache": {"source": "two"}},
    })
    row = model.convert_v1_to_v2(old)["datasets"]["S9"]
    assert row["legacy_cache"]["source"] == "one"
    assert row["legacy_cache"]["merged_from"][0]["source"] == "two"


def test_conversion_is_idempotent(tmp_path):
    z = tmp_path / "S1.zip"
    z.write_bytes(b"zip")
    old = v1_registry({"S1": v1_row("S1", archive_path=str(z), verify=verify_rec("crc", True, z)),
                       "/x/S2": {"key": "/x/S2", "legacy_cache": {"source": "c"}}})
    once = model.convert_v1_to_v2(old)
    assert model.convert_v1_to_v2(once) == once
    assert model.registry_version(once) == 2


def test_empty_and_odd_v1_registries_convert(tmp_path):
    assert model.convert_v1_to_v2({})["datasets"] == {}
    assert model.convert_v1_to_v2({"datasets": {"S1": "junk", "S2": None}})["datasets"] == {}
    assert model.convert_v1_to_v2({"version": 1, "datasets": []})["datasets"] == {}


def test_newer_registry_version_is_refused():
    with pytest.raises(model.RegistryError):
        model.registry_version({"version": 3})


# --- reading is in memory only ---------------------------------------------------------------------

def test_load_registry_converts_in_memory_and_writes_nothing(env):
    z = zip_file(env)
    path = write_v1(env, v1_registry({"S1": v1_row("S1", archive_path=str(z))}))
    before = state(env.tmp)
    reg = core.load_registry(path)
    assert reg["version"] == 2 and "S1" in reg["datasets"] and "raw" in reg["datasets"]["S1"]
    assert state(env.tmp) == before


def test_read_only_commands_leave_a_v1_registry_and_the_folder_alone(env):
    z = zip_file(env)
    F.make_study(env.raw, "S1")
    write_v1(env, v1_registry({"S1": v1_row("S1", archive_path=str(z))}))
    before = state(env.tmp)
    assert bk(env, "status") == 0
    assert bk(env, "status", "--issues") == 0
    assert bk(env, "status", "--status", "VERIFY") == 0
    assert bk(env, "status", "--scan", "--dry-run") == 0
    assert bk(env, "verify", "S1", "--dry-run") == 0
    assert bk(env, "migrate", "--to-v2", "--dry-run") == 0
    assert state(env.tmp) == before


def test_status_shows_a_v1_registry_with_the_new_columns(env, caplog):
    z = zip_file(env)
    write_v1(env, v1_registry({"S1": v1_row("S1", archive_path=str(z), verify=verify_rec("crc", True, z))}))
    with caplog.at_level(logging.INFO):
        assert bk(env, "status") == 0
    assert "WHERE" in caplog.text and "CRC_OK" in caplog.text and "VERIFY" in caplog.text


def test_unreadable_registry_gets_no_bak_from_read_only_commands(env):
    (env.arc / REG).write_text("{ not json")
    F.make_study(env.raw, "S1")
    before = state(env.tmp)
    assert bk(env, "status") == 0
    assert bk(env, "status", "--scan", "--dry-run") == 0
    assert state(env.tmp) == before
    assert not [p for p in env.arc.iterdir() if ".bak" in p.name]


def test_a_write_keeps_an_unreadable_registry_under_a_timestamped_bak_name(env):
    path = env.arc / REG
    path.write_text("{ not json")
    F.make_study(env.raw, "S1")
    assert bk(env, "status", "--scan") == 0
    baks = [p for p in env.arc.iterdir() if p.name.endswith(".bak")]
    assert len(baks) == 1 and baks[0].read_text() == "{ not json"
    assert baks[0].name.startswith(REG + ".") and baks[0].name != REG + ".bak"
    assert json.loads(path.read_text())["version"] == 2


# --- the first write keeps the v1 file ---------------------------------------------------------------

def test_first_write_copies_the_v1_file_then_writes_v2(env):
    z = zip_file(env)
    F.make_study(env.raw, "S1")
    path = write_v1(env, v1_registry({"S1": v1_row("S1", archive_path=str(z))}))
    original = path.read_bytes()
    assert bk(env, "status", "--scan") == 0
    assert (env.arc / V1_COPY).read_bytes() == original
    assert json.loads(path.read_text())["version"] == 2
    again = (env.arc / V1_COPY).read_bytes()
    assert bk(env, "status", "--scan") == 0                       # a v2 file is not copied again
    assert (env.arc / V1_COPY).read_bytes() == again
    assert sorted(p.name for p in env.arc.iterdir() if "v1" in p.name) == [V1_COPY]


def test_an_existing_v1_copy_is_never_overwritten(env):
    z = zip_file(env)
    F.make_study(env.raw, "S1")
    (env.arc / V1_COPY).write_text("precious earlier copy")
    path = write_v1(env, v1_registry({"S1": v1_row("S1", archive_path=str(z))}))
    original = path.read_bytes()
    assert bk(env, "status", "--scan") == 0
    assert (env.arc / V1_COPY).read_text() == "precious earlier copy"
    stamped = [p for p in env.arc.iterdir() if p.name.startswith(".brkraw-backup-registry.v1.") and p.name != V1_COPY]
    assert len(stamped) == 1 and stamped[0].read_bytes() == original


def test_an_action_on_one_key_also_converts(env):
    F.make_study(env.raw, "S1")
    path = write_v1(env, v1_registry({"OLD": v1_row("OLD", raw_present=False, arc_present=False, status="UNKNOWN")}))
    original = path.read_bytes()
    assert bk(env, "archive", "S1") == 0
    assert (env.arc / V1_COPY).read_bytes() == original
    reg = json.loads(path.read_text())
    assert reg["version"] == 2 and set(reg["datasets"]) == {"OLD", "S1"}


# --- migrate --to-v2 -----------------------------------------------------------------------------

def _two_row_v1(env):
    z = zip_file(env, "S1")
    F.make_study(env.raw, "S1")
    F.make_study(env.raw, "S2")
    return write_v1(env, v1_registry({
        "S1": v1_row("S1", archive_path=str(z), verify=verify_rec("content", True, z), status="OK"),
        "S2": v1_row("S2", arc_present=False, status="MISSING"),
    }))


def test_dry_run_previews_every_key_and_writes_nothing(env, caplog):
    _two_row_v1(env)
    before = state(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "migrate", "--to-v2", "--dry-run") == 0
    assert state(env.tmp) == before
    text = caplog.text
    for part in ("S1", "S2", "OK", "MISSING", "content:OK", "STALE", "BACKUP", "VERIFY", "RAW_ONLY", "BOTH"):
        assert part in text, part
    assert "2 KEY(s)" in text and "BACKUP=1" in text and "VERIFY=1" in text
    assert "Dry run" in text


def test_migrate_to_v2_converts_now_and_keeps_the_v1_file(env):
    path = _two_row_v1(env)
    original = path.read_bytes()
    assert bk(env, "migrate", "--to-v2") == 0
    assert (env.arc / V1_COPY).read_bytes() == original
    reg = json.loads(path.read_text())
    assert reg["version"] == 2 and set(reg["datasets"]) == {"S1", "S2"}
    assert reg["datasets"]["S1"]["checks"]["content"]["ok"] is True
    # the converted registry is what `status` computes from
    assert next_of(reg["datasets"]["S1"]) == "VERIFY" and next_of(reg["datasets"]["S2"]) == "BACKUP"


def test_migrate_to_v2_is_idempotent(env, caplog):
    _two_row_v1(env)
    assert bk(env, "migrate", "--to-v2") == 0
    after_first = state(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "migrate", "--to-v2") == 0
        assert bk(env, "migrate", "--to-v2", "--dry-run") == 0
    assert state(env.tmp) == after_first
    assert "already version 2" in caplog.text


def test_migrate_to_v2_without_a_registry_is_a_noop(env):
    before = state(env.tmp)
    assert bk(env, "migrate", "--to-v2") == 0
    assert state(env.tmp) == before


@pytest.mark.parametrize("dry_run", [False, True])
def test_refused_while_a_journal_exists(env, caplog, dry_run):
    path = _two_row_v1(env)
    layout.write_journal(env.arc, {"version": 1, "op": "remove", "key": "S1", "step": "started",
                                   "archive_path": str(env.arc / "S1.zip"), "trash_path": None})
    before = state(env.tmp)
    args = ["--dry-run"] if dry_run else []
    with caplog.at_level(logging.INFO):
        assert bk(env, "migrate", "--to-v2", *args) == 2
    assert "S1" in caplog.text and "unfinished remove" in caplog.text and "Nothing was changed" in caplog.text
    assert state(env.tmp) == before
    assert json.loads(path.read_text())["version"] == 1 and not (env.arc / V1_COPY).exists()


def test_refused_while_a_partial_file_exists(env, caplog):
    _two_row_v1(env)
    (env.arc / "S2.zip.partial").write_bytes(b"half")
    before = state(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "migrate", "--to-v2") == 2
    assert "S2.zip.partial" in caplog.text
    assert state(env.tmp) == before


def test_migrate_to_v2_of_an_unreadable_registry_changes_nothing(env):
    (env.arc / REG).write_text("{ not json")
    before = state(env.tmp)
    assert bk(env, "migrate", "--to-v2") == 2
    assert state(env.tmp) == before


def test_a_newer_registry_stops_every_command_without_changes(env):
    (env.arc / REG).write_text(json.dumps({"version": 3, "datasets": {}}))
    F.make_study(env.raw, "S1")
    before = state(env.tmp)
    assert bk(env, "status") == 2
    assert bk(env, "status", "--scan") == 2
    assert bk(env, "archive") == 2
    assert bk(env, "migrate", "--to-v2") == 2
    assert state(env.tmp) == before


def test_status_after_migrate_matches_status_before(env):
    """The v2 file reads back to the same computed rows the in-memory conversion gave."""
    path = _two_row_v1(env)
    before = core.build_rows(core.load_registry(path), {}, [])
    assert bk(env, "migrate", "--to-v2") == 0
    after = core.build_rows(core.load_registry(path), {}, [])
    assert [(r.key, r.state) for r in before] == [(r.key, r.state) for r in after]


def test_a_scan_after_migrate_fills_where_for_legacy_rows(env):
    F.make_study(env.raw, "S9")
    write_v1(env, v1_registry({"/old/raw/S9": {"key": "/old/raw/S9", "legacy_cache": {"source": "c"}}}))
    assert bk(env, "migrate", "--to-v2") == 0
    reg = json.loads((env.arc / REG).read_text())
    assert next_of(reg["datasets"]["S9"]) == "LOST"
    assert bk(env, "status", "--scan") == 0
    reg = json.loads((env.arc / REG).read_text())
    assert next_of(reg["datasets"]["S9"]) == "BACKUP" and reg["datasets"]["S9"]["legacy_cache"]["source"] == "c"


# --- the pickle migrate writes v2 rows named after the folder -----------------------------------------

def test_pickle_migrate_names_rows_after_the_folder(env):
    cache = SimpleNamespace(
        raw_data=[SimpleNamespace(data_pid=1, path="/old/raw/S5", garbage=False, removed=False, backup=True)],
        arc_data=[SimpleNamespace(data_pid=1, path="S5.zip", garbage=False, crashed=False, issued=None)],
        log_data=[],
    )
    (env.arc / ".brk-backup_cache").write_bytes(pickle.dumps(cache))
    assert bk(env, "migrate", "--no-scan") == 0
    reg = json.loads((env.arc / REG).read_text())
    assert reg["version"] == 2 and list(reg["datasets"]) == ["S5"]
    assert reg["datasets"]["S5"]["legacy_cache"]["raw"]["path"] == "/old/raw/S5"
    assert "raw" in reg["datasets"]["S5"] and "checks" in reg["datasets"]["S5"]
