"""brkraw-backup data-safety fixes (section 4 of the status v2 requirements). Synthetic data only."""
import json
import logging
import os
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import fixtures as F
from brkraw.cli.main import main
from brkraw_backup import actions, layout, plugin, verify


class Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(actions, "_step_hook", None)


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


def snapshot(root):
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
                out[rel] = p.read_bytes()
    return out


def make(env, key="S1", scans=(1,)):
    return F.make_study(env.raw, key, scans=scans)


def created(env, key="S1"):
    make(env, key)
    assert bk(env, "archive", key) == 0
    return env.arc / ("%s.zip" % key)


def failing_content(*a, **k):
    return verify.VerifyResult(ok=False, level="content", reasons=["content_mismatch"], checked_at="now")


def stop_at(monkeypatch, step):
    def hook(op, key, s):
        if s == step:
            raise Stop(s)

    monkeypatch.setattr(actions, "_step_hook", hook)


# --- create ------------------------------------------------------------------

def test_create_error_removes_partial_continues_and_exits_1(env, monkeypatch, caplog):
    make(env, "S1")
    make(env, "S2")
    real = actions._place_new

    def place(partial, dest):
        if dest.name == "S1.zip":
            raise OSError("disk full (simulated)")
        return real(partial, dest)

    monkeypatch.setattr(actions, "_place_new", place)
    with caplog.at_level(logging.INFO):
        assert bk(env, "archive") == 1
    assert "disk full" in caplog.text
    assert not (env.arc / "S1.zip").exists()
    assert not layout.partial_path(env.arc, "S1").exists()
    assert (env.arc / "S2.zip").is_file()
    assert not layout.partial_path(env.arc, "S2").exists()


def test_create_unexpected_error_removes_partial(env, monkeypatch):
    make(env, "S1")

    def boom(*a, **k):
        raise RuntimeError("unexpected (simulated)")

    monkeypatch.setattr(actions, "verify_archive", boom)
    assert bk(env, "archive", "S1") == 1
    assert not layout.partial_path(env.arc, "S1").exists()
    assert not (env.arc / "S1.zip").exists()


def test_create_pre_1980_mtime_is_written_with_the_zip_minimum_date(env):
    study = make(env)
    os.utime(study / "1/method", (0, 0))                       # 1970
    assert bk(env, "archive", "S1") == 0
    z = env.arc / "S1.zip"
    with zipfile.ZipFile(z) as zf:
        assert zf.getinfo("S1/1/method").date_time == (1980, 1, 1, 0, 0, 0)
    assert verify.verify_archive(z, study, level="content").ok
    assert bk(env, "verify", "S1", "--level", "content") == 0


def test_create_broken_symlink_fails_that_key_only(env, caplog):
    study = make(env, "S1")
    make(env, "S2")
    os.symlink(str(env.tmp / "nowhere"), study / "1" / "broken")
    with caplog.at_level(logging.INFO):
        assert bk(env, "archive") == 1
    assert "unreadable_raw_file:1/broken" in caplog.text
    assert not (env.arc / "S1.zip").exists()
    assert not layout.partial_path(env.arc, "S1").exists()
    assert (env.arc / "S2.zip").is_file()


# --- repair --------------------------------------------------------------------

def test_repair_refuses_a_pvdatasets_only_archive(env, caplog):
    make(env)
    (env.arc / "S1.PvDatasets").write_bytes(b"ParaVision export, not a zip")
    before = snapshot(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "repair", "S1") == 2
    assert ".PvDatasets" in caplog.text
    assert snapshot(env.tmp) == before
    assert bk(env, "repair", "S1", "--path", "S1.PvDatasets") == 2
    assert snapshot(env.tmp) == before


def test_repair_rerun_failure_after_trash_copy_keeps_journal_and_names_old(env, monkeypatch, caplog):
    z = created(env)
    old_bytes = z.read_bytes()
    stop_at(monkeypatch, "trash_copied")
    assert bk(env, "repair", "S1") == 1
    monkeypatch.setattr(actions, "_step_hook", None)
    monkeypatch.setattr(actions, "verify_archive", failing_content)
    with caplog.at_level(logging.INFO):
        assert bk(env, "repair", "S1") == 1
    j = layout.read_journal(env.arc, "S1")
    assert j is not None and j["step"] == "trash_copied"
    assert "OLD archive" in caplog.text and "old archive unchanged" not in caplog.text
    assert z.read_bytes() == old_bytes
    assert not layout.partial_path(env.arc, "S1").exists()


def test_repair_rerun_failure_after_swap_names_new(env, monkeypatch, caplog):
    z = created(env)
    stop_at(monkeypatch, "trash_copied")
    assert bk(env, "repair", "S1") == 1
    monkeypatch.setattr(actions, "_step_hook", None)
    # the swap happened before the crash: a different archive is at the archive path now
    other = F.make_study(env.tmp / "other", "S1", scans=(2,))
    F.zip_study(other, env.tmp / "new.zip")
    os.replace(env.tmp / "new.zip", z)
    monkeypatch.setattr(actions, "verify_archive", failing_content)
    with caplog.at_level(logging.INFO):
        assert bk(env, "repair", "S1") == 1
    assert layout.read_journal(env.arc, "S1")["step"] == "trash_copied"
    assert "NEW archive" in caplog.text and "old archive unchanged" not in caplog.text


def test_repair_rerun_after_step_4_without_raw_finishes_on_crc(env, monkeypatch, caplog):
    z = created(env)
    stop_at(monkeypatch, "replaced")
    assert bk(env, "repair", "S1") == 1
    monkeypatch.setattr(actions, "_step_hook", None)
    shutil.rmtree(env.raw / "S1")
    with caplog.at_level(logging.INFO):
        assert bk(env, "repair", "S1") == 0
    assert "crc check" in caplog.text
    assert layout.read_journal(env.arc, "S1") is None
    reg = json.loads((env.arc / ".brkraw-backup-registry.json").read_text())
    assert reg["datasets"]["S1"]["checks"]["crc"]["ok"] is True
    assert verify.verify_archive(z, level="crc").ok


def test_repair_without_raw_and_without_swap_is_still_refused(env):
    created(env)
    shutil.rmtree(env.raw / "S1")
    assert bk(env, "repair", "S1") == 2


# --- trash generation recorded before it is created ---------------------------------

def test_repair_names_the_trash_generation_in_the_journal_first(env, monkeypatch):
    created(env)
    F.make_study(env.raw, "S1", scans=(2,))
    real = actions._trash_copy
    seen = {}

    def spy(archive, archive_root, gen, **kw):
        j = layout.read_journal(archive_root, "S1")
        seen["journal"] = j["trash_path"]
        seen["existed"] = Path(j["trash_path"]).parent.exists()
        return real(archive, archive_root, gen, **kw)

    monkeypatch.setattr(actions, "_trash_copy", spy)
    assert bk(env, "repair", "S1") == 0
    assert seen["journal"] and seen["existed"] is False
    assert Path(seen["journal"]).is_file()


def test_remove_names_the_trash_generation_in_the_journal_first(env, monkeypatch):
    created(env)
    stop_at(monkeypatch, "started")
    assert bk(env, "remove", "S1") == 1
    j = layout.read_journal(env.arc, "S1")
    assert j["trash_path"] and not Path(j["trash_path"]).parent.exists()
    monkeypatch.setattr(actions, "_step_hook", None)
    assert bk(env, "remove", "S1") == 0
    assert Path(j["trash_path"]).is_file()


# --- purge LAST COPY -----------------------------------------------------------------

def _last_copy_setup(env):
    created(env)
    assert bk(env, "remove", "S1") == 0
    shutil.rmtree(env.raw / "S1")


def test_purge_last_copy_needs_more_than_yes(env, caplog):
    _last_copy_setup(env)
    before = snapshot(env.tmp)
    with caplog.at_level(logging.INFO):
        assert bk(env, "purge", "S1", "--dry-run") == 0
        assert "LAST COPY" in caplog.text
        assert bk(env, "purge", "S1", "--yes") == 2
    assert snapshot(env.tmp) == before
    assert bk(env, "purge", "S1", "--yes", "--last-copy") == 0
    assert not layout.trash_key_dir(env.arc, "S1").exists()


def test_purge_last_copy_typing_the_key(env, monkeypatch):
    _last_copy_setup(env)
    before = snapshot(env.tmp)
    monkeypatch.setattr(plugin.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")   # "yes" is not the KEY
    assert bk(env, "purge", "S1") == 2
    assert snapshot(env.tmp) == before
    monkeypatch.setattr("builtins.input", lambda prompt="": "S1")
    assert bk(env, "purge", "S1") == 0
    assert not layout.trash_key_dir(env.arc, "S1").exists()


def test_purge_with_raw_present_is_not_a_last_copy(env, caplog):
    created(env)
    assert bk(env, "remove", "S1") == 0
    with caplog.at_level(logging.INFO):
        assert bk(env, "purge", "S1", "--yes") == 0
    assert "LAST COPY" not in caplog.text
