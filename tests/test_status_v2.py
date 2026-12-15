"""Status model v2: WHERE / PROOF / NEXT, filters, the raw dataset rule and the raw fingerprint.

Synthetic data only (tmp_path).
"""
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import fixtures as F
from brkraw.cli.main import main
from brkraw_backup import layout, model
from brkraw_backup.fingerprint import raw_fingerprint

REG = ".brkraw-backup-registry.json"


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


def registry(env):
    return json.loads((env.arc / REG).read_text())


def row(env, key):
    """The computed state of one KEY from the stored registry (what a plain `status` shows)."""
    entry = registry(env)["datasets"][key]
    issues = model.live_issues(entry["issues"], layout.list_journals(env.arc).get(key),
                               key in layout.partial_files(env.arc))
    return model.row_state(entry, issues)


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


def made(env, key="S1"):
    F.make_study(env.raw, key)
    assert bk(env, "archive", key) == 0
    return env.raw / key, env.arc / ("%s.zip" % key)


def bump_mtime(path, seconds=100):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 10**9))


def make_entry(*, raw_present=True, raw_fp="sha256:aa", arc_present=True, arc_bytes=10, arc_mtime=5,
               arc_path="/a/S1.zip", checks=()):
    entry = model.new_entry()
    entry["raw"].update(present=raw_present, fingerprint=raw_fp if raw_present else None)
    entry["archive"].update(present=arc_present, paths=[arc_path] if arc_present else [],
                            bytes=arc_bytes if arc_present else None, mtime_ns=arc_mtime if arc_present else None)
    for rec in checks:
        model.record_check(entry, rec)
    return entry


def check(level, ok=True, at="2026-12-01T10:00:00+00:00", reason=None, fp=None, bytes_=10, mtime=5, path="/a/S1.zip"):
    rec = {"level": level, "ok": ok, "reason": reason, "checked_at": at, "archive_path": path,
           "archive_bytes": bytes_, "archive_mtime_ns": mtime}
    if level == "content":
        rec["raw_fingerprint"] = fp
    return rec


# --- NEXT table ------------------------------------------------------------------------------

@pytest.mark.parametrize("where,proof,issues,expected", [
    ("RAW_ONLY", "NONE", [], "BACKUP"),
    ("BOTH", "NONE", [], "VERIFY"),
    ("BOTH", "STALE", [], "VERIFY"),
    ("BOTH", "LIST_OK", [], "VERIFY"),
    ("BOTH", "CRC_OK", [], "VERIFY"),
    ("BOTH", "CONTENT_OK", [], "SAFE_TO_DELETE_RAW"),
    ("ARCHIVE_ONLY", "NONE", [], "VERIFY"),
    ("ARCHIVE_ONLY", "CRC_OK", [], "DONE"),
    ("ARCHIVE_ONLY", "CONTENT_PAST", [], "DONE"),
    ("ARCHIVE_ONLY", "CONTENT_PAST_NOFP", [], "DONE"),
    ("GONE", "NONE", [], "LOST"),
    # FIX comes first, in the documented order
    ("RAW_ONLY", "NONE", ["not_a_dataset"], "FIX:not_a_dataset"),
    ("RAW_ONLY", "NONE", ["raw_unreadable"], "FIX:raw_unreadable"),
    ("BOTH", "CONTENT_OK", ["duplicate_archive"], "FIX:duplicate_archive"),
    ("ARCHIVE_ONLY", "NONE", ["archive_unreadable"], "FIX:archive_unreadable"),
    ("BOTH", "CONTENT_OK", ["partial_file"], "FIX:partial_file"),
    ("BOTH", "CONTENT_OK", ["unfinished:repair:trash_copied"], "FIX:unfinished:repair:trash_copied"),
    ("GONE", "NONE", ["partial_file"], "FIX:partial_file"),
    ("BOTH", "FAILED:crc_mismatch", [], "FIX:crc_mismatch"),
    ("ARCHIVE_ONLY", "FAILED:unreadable_zip", [], "FIX:unreadable_zip"),
    ("BOTH", "FAILED:crc_mismatch", ["partial_file", "unfinished:remove:moved"], "FIX:unfinished:remove:moved"),
    ("BOTH", "NONE", ["partial_file", "duplicate_archive", "not_a_dataset"], "FIX:partial_file"),
    ("BOTH", "NONE", ["duplicate_archive", "archive_unreadable"], "FIX:duplicate_archive"),
    ("RAW_ONLY", "NONE", ["archive_missing"], "BACKUP"),   # informational issues do not block
])
def test_next_table(where, proof, issues, expected):
    assert model.compute_next(where, proof, issues) == expected


def test_next_is_never_stored(env):
    made(env)
    text = (env.arc / REG).read_text()
    assert "SAFE_TO_DELETE_RAW" not in text and "NEXT" not in text and '"where"' not in text.lower()


def test_where_values():
    both = make_entry()
    assert model.compute_where(both) == "BOTH"
    assert model.compute_where(make_entry(arc_present=False)) == "RAW_ONLY"
    assert model.compute_where(make_entry(raw_present=False)) == "ARCHIVE_ONLY"
    assert model.compute_where(make_entry(raw_present=False, arc_present=False)) == "GONE"


# --- PROOF -------------------------------------------------------------------------------------

def test_proof_none_without_a_check_for_the_current_archive():
    assert model.compute_proof(make_entry())[0] == "NONE"
    # a check of another archive state (size or mtime differ, or no identity) does not count
    assert model.compute_proof(make_entry(checks=[check("crc", bytes_=11)]))[0] == "NONE"
    assert model.compute_proof(make_entry(checks=[check("crc", mtime=6)]))[0] == "NONE"
    assert model.compute_proof(make_entry(checks=[check("crc", bytes_=None, mtime=None)]))[0] == "NONE"
    assert model.compute_proof(make_entry(checks=[check("crc", path="/a/other.zip")]))[0] == "NONE"
    # no archive at all
    assert model.compute_proof(make_entry(arc_present=False, checks=[check("crc")]))[0] == "NONE"


def test_proof_levels_best_passing_wins():
    assert model.compute_proof(make_entry(checks=[check("list")]))[0] == "LIST_OK"
    assert model.compute_proof(make_entry(checks=[check("list"), check("crc")]))[0] == "CRC_OK"
    entry = make_entry(checks=[check("crc"), check("content", fp="sha256:aa")])
    assert model.compute_proof(entry) == ("CONTENT_OK", "2026-12-01T10:00:00+00:00")


def test_proof_content_stale_when_fingerprint_changed_or_missing():
    assert model.compute_proof(make_entry(checks=[check("content", fp="sha256:bb")]))[0] == "STALE"
    assert model.compute_proof(make_entry(checks=[check("content", fp=None)]))[0] == "STALE"
    # stale wins over a passing crc
    entry = make_entry(checks=[check("crc"), check("content", fp="sha256:bb")])
    assert model.compute_proof(entry)[0] == "STALE"


def test_proof_raw_gone_no_fingerprint_is_past_nofp_never_content_ok():
    entry = make_entry(raw_present=False, checks=[check("content", fp=None)])
    assert model.compute_proof(entry)[0] == "CONTENT_PAST_NOFP"


def _gone(last_fp, check_fp):
    entry = make_entry(raw_present=False, checks=[check("content", fp=check_fp)])
    entry["raw"]["fingerprint"] = last_fp
    return model.compute_proof(entry)[0]


def test_proof_raw_gone_content_past_rules():
    assert _gone("sha256:aa", "sha256:aa") == "CONTENT_PAST"
    assert _gone(None, "sha256:aa") == "CONTENT_PAST"            # last seen fingerprint missing
    assert _gone("sha256:bb", "sha256:aa") == "CONTENT_PAST_NOFP"  # raw changed after the check
    assert _gone("sha256:aa", None) == "CONTENT_PAST_NOFP"


def test_proof_content_beats_crc_when_raw_gone():
    gone = make_entry(raw_present=False, checks=[check("crc"), check("content", fp=None)])
    assert model.compute_proof(gone)[0] == "CONTENT_PAST_NOFP"


def test_proof_pass_fail_pass_counts_only_last_pass():
    entry = make_entry(checks=[
        check("content", fp="sha256:aa", at="2026-12-01T08:00:00+00:00"),
        check("crc", ok=False, reason="crc_mismatch", at="2026-12-01T09:00:00+00:00"),
    ])
    assert model.compute_proof(entry)[0] == "FAILED:crc_mismatch"
    entry["checks"]["list"] = check("list", at="2026-12-01T10:00:00+00:00")
    assert model.compute_proof(entry)[0] == "LIST_OK"            # the older content pass does not count


def test_next_every_where_proof_pair_has_one_value():
    wheres = ("RAW_ONLY", "BOTH", "ARCHIVE_ONLY", "GONE")
    proofs = ("NONE", "FAILED:x", "CONTENT_OK", "STALE", "CONTENT_PAST", "CONTENT_PAST_NOFP", "CRC_OK", "LIST_OK")
    allowed = {"BACKUP", "VERIFY", "SAFE_TO_DELETE_RAW", "DONE", "LOST", "FIX:x"}
    for w in wheres:
        for p in proofs:
            assert model.compute_next(w, p, []) in allowed, (w, p)
    assert model.compute_next("ARCHIVE_ONLY", "LIST_OK", []) == "VERIFY"
    assert model.compute_next("ARCHIVE_ONLY", "STALE", []) == "VERIFY"


def test_observe_raw_keeps_fingerprint_when_raw_disappears():
    entry = model.new_entry()
    entry["raw"]["fingerprint"] = "sha256:aa"
    model.observe_raw(entry, "/r/S1", present=False)
    assert entry["raw"]["fingerprint"] == "sha256:aa" and entry["raw"]["present"] is False


def test_proof_failed_is_the_most_recent_check_and_survives_older_passes():
    entry = make_entry(checks=[
        check("content", fp="sha256:aa", at="2026-12-01T09:00:00+00:00"),
        check("crc", ok=False, reason="crc_mismatch", at="2026-12-01T10:00:00+00:00"),
    ])
    assert model.compute_proof(entry)[0] == "FAILED:crc_mismatch"
    # a later pass of another level replaces FAILED, but an older content pass stays discounted
    entry = make_entry(checks=[
        check("content", fp="sha256:aa", at="2026-12-01T09:00:00+00:00"),
        check("crc", ok=False, reason="crc_mismatch", at="2026-12-01T10:00:00+00:00"),
        check("list", at="2026-12-01T11:00:00+00:00"),
    ])
    assert model.compute_proof(entry)[0] == "LIST_OK"


def test_history_is_capped_at_20():
    entry = make_entry()
    for n in range(30):
        model.record_check(entry, check("crc", at="2026-12-01T10:%02d:00+00:00" % n))
    assert len(entry["history"]) == 20
    assert entry["history"][-1]["checked_at"].startswith("2026-12-01T10:29")


# --- end to end ------------------------------------------------------------------------------

def test_create_records_v2_facts_and_status_is_current_without_scan(env, caplog):
    study, z = made(env)
    reg = registry(env)
    assert reg["version"] == 2
    entry = reg["datasets"]["S1"]
    assert set(entry) >= {"raw", "archive", "checks", "history", "backup", "issues"}
    assert entry["raw"]["present"] and entry["raw"]["fingerprint"] == raw_fingerprint(study).value
    assert entry["archive"]["paths"] == [str(z)] and entry["archive"]["bytes"] == z.stat().st_size
    assert entry["archive"]["mtime_ns"] == z.stat().st_mtime_ns
    assert entry["checks"]["content"]["raw_fingerprint"] == entry["raw"]["fingerprint"]
    assert entry["backup"]["by"] == "create" and entry["backup"]["archive_path"] == str(z)
    st = row(env, "S1")
    assert (st.where, st.proof, st.next) == ("BOTH", "CONTENT_OK", "SAFE_TO_DELETE_RAW")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert bk(env, "status") == 0
    assert "as of" in caplog.text and "WHERE" in caplog.text and "SAFE_TO_DELETE_RAW" in caplog.text
    for col in ("KEY", "PROOF", "NEXT", "RAW_SZ", "ARC_SZ", "BACKUP_AT", "CHECKED_AT"):
        assert col in caplog.text


def test_raw_change_makes_proof_stale_until_content_verify_again(env):
    study, z = made(env)
    bump_mtime(study / "1" / "pdata" / "1" / "2dseq")
    assert bk(env, "status", "--scan") == 0
    st = row(env, "S1")
    assert (st.where, st.proof, st.next) == ("BOTH", "STALE", "VERIFY")
    assert bk(env, "verify", "S1", "--level", "content") == 0
    st = row(env, "S1")
    assert (st.proof, st.next) == ("CONTENT_OK", "SAFE_TO_DELETE_RAW")
    assert registry(env)["datasets"]["S1"]["checks"]["content"]["raw_fingerprint"] == raw_fingerprint(study).value


def test_crc_verify_alone_is_not_enough_to_delete_raw(env):
    study, z = made(env)
    bump_mtime(study / "subject")
    assert bk(env, "status", "--scan") == 0
    assert bk(env, "verify", "S1") == 0                       # crc
    st = row(env, "S1")
    assert st.next == "VERIFY"                               # stale content beats a passing crc


def test_archive_change_voids_earlier_checks(env):
    study, z = made(env)
    bump_mtime(z, 5)                                          # the archive file changed: size/mtime differ
    assert bk(env, "status", "--scan") == 0
    st = row(env, "S1")
    assert st.proof == "NONE" and st.next == "VERIFY"
    # the old check stays in history
    assert any(h.get("level") == "content" for h in registry(env)["datasets"]["S1"]["history"])


def test_raw_gone_after_content_ok_is_done(env):
    study, z = made(env)
    shutil.rmtree(study)                                      # the test removes raw, not brkraw-backup
    assert bk(env, "status", "--scan") == 0
    st = row(env, "S1")
    assert (st.where, st.proof, st.next) == ("ARCHIVE_ONLY", "CONTENT_PAST", "DONE")
    assert registry(env)["datasets"]["S1"]["raw"]["fingerprint"].startswith("sha256:")   # kept after raw is gone


def test_failed_check_is_a_fix(env, caplog):
    study, z = made(env)
    F.flip_byte_same_size(study / "1" / "pdata" / "1" / "2dseq", 3)
    assert bk(env, "status", "--scan") == 0
    assert bk(env, "verify", "S1", "--level", "content") == 1
    st = row(env, "S1")
    assert st.proof.startswith("FAILED:") and st.next.startswith("FIX:content_mismatch")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--issues") == 0
    assert "S1" in caplog.text and "FIX:content_mismatch" in caplog.text


def test_remove_updates_where_of_its_own_key(env):
    made(env, "ALPHA")
    made(env, "BRAVO")
    assert bk(env, "remove", "ALPHA") == 0
    assert (row(env, "ALPHA").where, row(env, "ALPHA").next) == ("RAW_ONLY", "BACKUP")
    assert row(env, "BRAVO").next == "SAFE_TO_DELETE_RAW"


def test_verify_updates_checks_of_its_own_key_only(env):
    made(env, "ALPHA")
    made(env, "BRAVO")
    before = registry(env)["datasets"]["BRAVO"]
    assert bk(env, "verify", "ALPHA", "--level", "crc") == 0
    after = registry(env)["datasets"]
    assert "crc" in after["ALPHA"]["checks"]
    assert after["BRAVO"] == before


# --- raw dataset rule --------------------------------------------------------------------------

def test_raw_dataset_is_a_folder_with_a_subject_file(env):
    F.make_study(env.raw, "GOOD")
    (env.raw / "NOSUBJECT" / "1").mkdir(parents=True)
    (env.raw / "NOSUBJECT" / "1" / "method").write_text("x")
    (env.raw / ".hidden").mkdir()
    (env.raw / "my_import_folder").mkdir()
    assert sorted(layout.raw_candidates(env.raw)) == ["GOOD"]
    assert sorted(layout.raw_non_datasets(env.raw)) == ["NOSUBJECT"]


def test_create_skips_a_folder_without_subject_with_a_warning(env, caplog):
    F.make_study(env.raw, "GOOD")
    (env.raw / "NOSUBJECT").mkdir()
    (env.raw / "NOSUBJECT" / "file.txt").write_text("x")
    with caplog.at_level(logging.WARNING):
        assert bk(env, "archive") == 0
    assert (env.arc / "GOOD.zip").is_file() and not (env.arc / "NOSUBJECT.zip").exists()
    assert "NOSUBJECT" in caplog.text and "not_a_dataset" in caplog.text
    # naming it explicitly does not archive it either
    assert bk(env, "archive", "NOSUBJECT") == 0
    assert not (env.arc / "NOSUBJECT.zip").exists()
    assert bk(env, "status", "--scan") == 0
    assert row(env, "NOSUBJECT").next == "FIX:not_a_dataset"
    assert row(env, "GOOD").next == "SAFE_TO_DELETE_RAW"


# --- filters -----------------------------------------------------------------------------------

def _mixed(env):
    made(env, "ALPHA")                                       # BOTH + CONTENT_OK -> SAFE_TO_DELETE_RAW
    F.make_study(env.raw, "BRAVO")                            # raw only -> BACKUP
    (env.raw / "CHARLIE").mkdir()                             # not a dataset -> FIX
    made(env, "DELTA")
    shutil.rmtree(env.raw / "DELTA")                          # archive only, content ok -> DONE
    made(env, "ECHO")
    assert bk(env, "remove", "ECHO") == 0
    shutil.rmtree(env.raw / "ECHO")                           # nothing left -> LOST
    assert bk(env, "status", "--scan") == 0
    assert row(env, "ALPHA").next == "SAFE_TO_DELETE_RAW"
    assert row(env, "BRAVO").next == "BACKUP"
    assert row(env, "CHARLIE").next == "FIX:not_a_dataset"
    assert row(env, "DELTA").next == "DONE"
    assert (row(env, "ECHO").where, row(env, "ECHO").next) == ("GONE", "LOST")


def _shown(caplog):
    return {k for k in ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO") if k in caplog.text}


@pytest.mark.parametrize("flt,expected", [
    ("BACKUP", {"BRAVO"}),
    ("SAFE_TO_DELETE_RAW", {"ALPHA"}),
    ("DONE", {"DELTA"}),
    ("FIX", {"CHARLIE"}),
    ("LOST", {"ECHO"}),
    ("backup,done", {"BRAVO", "DELTA"}),
    ("VERIFY", set()),
])
def test_status_filter_by_next(env, caplog, flt, expected):
    _mixed(env)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--status", flt) == 0
    assert _shown(caplog) == expected


def test_issues_shows_fix_and_lost_rows(env, caplog):
    _mixed(env)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--issues") == 0
    assert _shown(caplog) == {"CHARLIE", "ECHO"}


def test_issues_and_status_combine(env, caplog):
    _mixed(env)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--issues", "--status", "LOST") == 0
    assert _shown(caplog) == {"ECHO"}


@pytest.mark.parametrize("token,hint", [("TODO", "BACKUP"), ("OK", "SAFE_TO_DELETE_RAW"), ("ARCHIVED", "DONE"),
                                        ("UNFINISHED", "FIX"), ("CORRUPT", "FIX")])
def test_old_status_names_exit_2_with_a_hint(env, caplog, token, hint):
    made(env)
    before = state(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--status", token) == 2
    assert hint in caplog.text and "old status name" in caplog.text
    assert state(env.tmp) == before


def test_unknown_status_token_lists_the_valid_ones(env, caplog):
    made(env)
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--status", "BACKUP,BOGUS") == 2
    for token in model.NEXT_TOKENS:
        assert token in caplog.text
    assert "BOGUS" in caplog.text


# --- no writes from read-only commands ------------------------------------------------------------

def test_read_only_commands_write_nothing(env):
    made(env, "ALPHA")
    F.make_study(env.raw, "BRAVO")
    before = state(env.tmp)
    assert bk(env, "status") == 0
    assert bk(env, "status", "--issues") == 0
    assert bk(env, "status", "--scan", "--dry-run") == 0
    assert bk(env, "verify", "ALPHA", "--level", "content", "--dry-run") == 0
    assert bk(env, "archive", "--dry-run") == 0
    assert state(env.tmp) == before


def test_status_scan_dry_run_still_shows_the_scan(env, caplog):
    made(env, "ALPHA")
    bump_mtime(env.raw / "ALPHA" / "subject")
    before = state(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "status", "--scan", "--dry-run") == 0
    assert "STALE" in caplog.text and state(env.tmp) == before


# --- raw fingerprint ----------------------------------------------------------------------------

def test_fingerprint_is_stable_and_follows_size_and_mtime(tmp_path):
    study = F.make_study(tmp_path, "S1")
    first = raw_fingerprint(study)
    assert first.value.startswith("sha256:") and first == raw_fingerprint(study)
    assert first.files == sum(1 for p in study.rglob("*") if p.is_file())
    assert first.bytes == sum(p.stat().st_size for p in study.rglob("*") if p.is_file())
    bump_mtime(study / "subject", 1)
    assert raw_fingerprint(study).value != first.value
    # same bytes in another folder with the same mtimes: same relative lines, same value
    other = tmp_path / "copy"
    shutil.copytree(study, other, copy_function=shutil.copy2)
    assert raw_fingerprint(other).value == raw_fingerprint(study).value


def test_fingerprint_size_change_and_new_file_change_it(tmp_path):
    study = F.make_study(tmp_path, "S1")
    base = raw_fingerprint(study).value
    st = os.stat(study / "subject")
    with open(study / "subject", "ab") as fh:
        fh.write(b"x")
    os.utime(study / "subject", ns=(st.st_atime_ns, st.st_mtime_ns))     # size differs, mtime restored
    changed = raw_fingerprint(study).value
    assert changed != base
    (study / "new.txt").write_text("n")
    assert raw_fingerprint(study).value != changed


def test_fingerprint_records_links_and_does_not_follow_them(tmp_path):
    study = F.make_study(tmp_path, "S1")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 100)
    base = raw_fingerprint(study)
    (study / "dirlink").symlink_to(outside)
    (study / "filelink").symlink_to(outside / "big.bin")
    (study / "broken").symlink_to(tmp_path / "does-not-exist")
    fp = raw_fingerprint(study)
    assert fp.value != base.value
    assert fp.files == base.files and fp.bytes == base.bytes   # links are not regular files and not followed
    (outside / "big.bin").write_bytes(b"y" * 100)               # the target changes: the link line does not
    assert raw_fingerprint(study).value == fp.value
    (study / "filelink").unlink()
    (study / "filelink").symlink_to(outside)                    # another target: a different line
    assert raw_fingerprint(study).value != fp.value


def test_fingerprint_of_an_empty_folder_and_an_unreadable_one(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    fp = raw_fingerprint(empty)
    assert fp.files == 0 and fp.bytes == 0 and fp.value == "sha256:" + hashlib.sha256(b"").hexdigest()
    with pytest.raises(OSError):
        raw_fingerprint(tmp_path / "missing")
