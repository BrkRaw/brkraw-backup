"""Lightweight create toward a network destination: local staging, one paced copy, light remote check."""
import hashlib
import logging
import os
import shutil
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import fixtures as F
from brkraw.cli.main import main
from brkraw_backup import actions, layout, model, verify


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv(actions.STAGING_ENV, raising=False)
    monkeypatch.setattr(actions, "_step_hook", None)


@pytest.fixture
def env(tmp_path):
    raw = tmp_path / "raw"
    arc = tmp_path / "archive"
    stage = tmp_path / "stage"
    for d in (raw, arc, stage):
        d.mkdir()
    return SimpleNamespace(tmp=tmp_path, raw=raw, arc=arc, stage=stage, cfg=tmp_path / "config")


def bk(env, cmd, *args):
    argv = ["backup", cmd, *[str(a) for a in args],
            "--rawdata", str(env.raw), "--archive", str(env.arc), "--root", str(env.cfg),
            "--no-config-prompt", "--no-progress"]
    return main(argv)


def target(env, key="S1"):
    F.make_study(env.raw, key)
    return actions.Target(key=key, raw_path=env.raw / key)


def noop_record(key, update):
    update(model.new_entry())


def opts(env, **kw):
    return actions.WriteOptions(staging=env.stage, **kw)


def leftovers(root):
    return sorted(p.name for p in Path(root).iterdir())


# --- R1 / R2: staging ----------------------------------------------------------------------

def test_archive_root_untouched_until_local_verify_passed(env, monkeypatch):
    t = target(env)
    seen = {}
    real = actions.verify_archive

    def spy(path, raw=None, level="crc"):
        seen["arc"] = leftovers(env.arc)
        seen["where"] = Path(path).parent
        return real(path, raw, level=level)

    monkeypatch.setattr(actions, "verify_archive", spy)
    res = actions.create_one(t, env.arc, noop_record, dry_run=False, options=opts(env))
    assert res.ok, res.message
    assert seen["arc"] == []                       # nothing on the archive root during verify
    assert env.stage in seen["where"].parents      # verify ran on the local staging zip
    assert leftovers(env.arc) == ["S1.zip"]
    assert verify.verify_archive(env.arc / "S1.zip", env.raw / "S1", level="content").ok
    assert leftovers(env.stage) == []              # staging cleaned


def test_staging_from_environment_and_default(env, monkeypatch, tmp_path):
    monkeypatch.setenv(actions.STAGING_ENV, str(env.stage / "viaenv"))
    assert actions.staging_dir(None) == env.stage / "viaenv"
    assert actions.staging_dir(actions.WriteOptions(staging=env.stage)) == env.stage
    monkeypatch.delenv(actions.STAGING_ENV)
    import tempfile
    assert actions.staging_dir(None) == Path(tempfile.gettempdir())


def test_failed_local_verify_leaves_nothing_on_network(env, monkeypatch):
    t = target(env)
    monkeypatch.setattr(actions, "verify_archive", lambda *a, **k: verify.VerifyResult(
        ok=False, level="content", reasons=["content_mismatch"], checked_at="now"))
    res = actions.create_one(t, env.arc, noop_record, dry_run=False, options=opts(env))
    assert not res.ok and "content verify" in res.message
    assert leftovers(env.arc) == []
    assert leftovers(env.stage) == []


def test_exception_cleans_staging(env, monkeypatch):
    t = target(env)

    def boom(*a, **k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(actions, "_copy_paced", boom)
    with pytest.raises(KeyboardInterrupt):
        actions.create_one(t, env.arc, noop_record, dry_run=False, options=opts(env))
    assert leftovers(env.stage) == []
    assert leftovers(env.arc) == []


def test_insufficient_staging_space_fails_the_key(env, monkeypatch):
    t = target(env)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=10, used=10, free=1))
    res = actions.create_one(t, env.arc, noop_record, dry_run=False, options=opts(env))
    assert not res.ok and "staging" in res.message and "free space" in res.message
    assert leftovers(env.arc) == []
    assert leftovers(env.stage) == []


def test_cli_staging_flag_and_registry_records_checks(env):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    assert (env.arc / "S1.zip").is_file()
    import json
    reg = json.loads((env.arc / ".brkraw-backup-registry.json").read_text())
    text = json.dumps(reg)
    assert '"local": "content"' in text and '"remote": "light"' in text


# --- R3 / R4: copy and remote check ----------------------------------------------------------

def make_pair(env):
    t = target(env)
    staged = env.tmp / "staged.zip"
    actions.write_zip(t.raw_path, staged, root_name="S1")
    remote = env.tmp / "remote.zip"
    digest, n = actions._copy_paced(staged, remote, 0)
    assert n == staged.stat().st_size
    assert digest == hashlib.sha256(staged.read_bytes()).hexdigest()
    return staged, remote, digest


def test_copy_is_in_large_sequential_blocks(env, monkeypatch):
    t = target(env)
    staged = env.tmp / "staged.zip"
    actions.write_zip(t.raw_path, staged, root_name="S1")
    monkeypatch.setattr(actions, "COPY_BLOCK", 100)
    writes = []
    real_new = layout.create_new

    class Spy:
        def __init__(self, fh):
            self.fh = fh

        def write(self, b):
            writes.append(len(b))
            return self.fh.write(b)

        def __getattr__(self, name):
            return getattr(self.fh, name)

        def __enter__(self):
            self.fh.__enter__()
            return self

        def __exit__(self, *a):
            return self.fh.__exit__(*a)

    monkeypatch.setattr(layout, "create_new", lambda p, m="wb": Spy(real_new(p, m)))
    actions._copy_paced(staged, env.tmp / "copy.zip", 0)
    assert all(w <= 100 for w in writes) and sum(writes) == staged.stat().st_size
    assert (env.tmp / "copy.zip").read_bytes() == staged.read_bytes()


def test_light_check_passes_and_catches_truncated_or_corrupt_tail(env):
    staged, remote, digest = make_pair(env)
    assert actions._remote_problem(staged, remote, "light", digest) is None
    data = remote.read_bytes()
    remote.write_bytes(data[:-30])                                  # truncated
    assert actions._remote_problem(staged, remote, "light", digest) == "remote_size_mismatch"
    remote.write_bytes(data[:-22] + b"\x00" * 22)                   # same size, end record destroyed
    assert actions._remote_problem(staged, remote, "light", digest) == "remote_unreadable_zip"


def test_full_check_catches_flipped_member_byte_that_light_misses(env):
    staged, remote, digest = make_pair(env)
    data = bytearray(remote.read_bytes())
    data[len(data) // 4] ^= 0xFF                                    # inside member data
    remote.write_bytes(bytes(data))
    assert actions._remote_problem(staged, remote, "light", digest) is None
    assert actions._remote_problem(staged, remote, "full", digest) == "remote_digest_mismatch"


def test_failed_remote_check_removes_partial_and_creates_nothing(env, monkeypatch):
    t = target(env)
    real = actions._copy_paced

    def bad_copy(src, dest, bw):
        out = real(src, dest, bw)
        with open(dest, "r+b") as fh:       # test-only damage
            fh.truncate(os.path.getsize(dest) - 5)
        return out

    monkeypatch.setattr(actions, "_copy_paced", bad_copy)
    res = actions.create_one(t, env.arc, noop_record, dry_run=False, options=opts(env))
    assert not res.ok and "network copy" in res.message and "remote_size_mismatch" in res.message
    assert leftovers(env.arc) == []
    assert leftovers(env.stage) == []


def test_never_overwrites_an_archive_that_appeared(env):
    t = target(env)
    real_place = actions._place_new
    (env.arc / "S1.zip").write_bytes(b"someone else")
    res = actions.create_one(t, env.arc, noop_record, dry_run=False, options=opts(env))
    assert not res.ok
    assert (env.arc / "S1.zip").read_bytes() == b"someone else"
    assert real_place is actions._place_new


def test_full_mode_via_cli(env):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--remote-verify", "full") == 0
    assert verify.verify_archive(env.arc / "S1.zip", env.raw / "S1", level="content").ok


# --- R5: bandwidth ---------------------------------------------------------------------------

def test_bwlimit_paces_the_copy_and_keeps_the_bytes(env, monkeypatch):
    t = target(env)
    staged = env.tmp / "staged.zip"
    actions.write_zip(t.raw_path, staged, root_name="S1")
    monkeypatch.setattr(actions, "COPY_BLOCK", 200)
    sleeps = []
    clock = {"t": 0.0}
    monkeypatch.setattr(actions.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(actions.time, "sleep", lambda s: (sleeps.append(s), clock.__setitem__("t", clock["t"] + s)))
    unl, n1 = actions._copy_paced(staged, env.tmp / "u.zip", 0)
    assert sleeps == []                                             # unlimited: never sleeps
    lim, n2 = actions._copy_paced(staged, env.tmp / "l.zip", 0.0005)  # ~524 bytes/s
    assert sleeps and sum(sleeps) == pytest.approx(n2 / (0.0005 * (1 << 20)), rel=1e-6)
    assert (unl, n1) == (lim, n2)
    assert (env.tmp / "u.zip").read_bytes() == (env.tmp / "l.zip").read_bytes() == staged.read_bytes()


def test_cli_bwlimit_is_passed_to_the_copy(env, monkeypatch):
    F.make_study(env.raw, "S1")
    seen = []
    real = actions._copy_paced
    monkeypatch.setattr(actions, "_copy_paced", lambda s, d, bw: (seen.append(bw), real(s, d, bw))[1])
    assert bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit", "25") == 0
    assert seen == [25.0]


# --- R6: compression ---------------------------------------------------------------------------

def zip_info(path):
    with zipfile.ZipFile(path) as zf:
        return {i.filename: (i.compress_type, i.file_size, i.CRC) for i in zf.infolist()}


def test_store_and_compresslevel_pass_content_verify(env):
    F.make_study(env.raw, "S1")
    raw = env.raw / "S1"
    out = {}
    for name, kw in (("def", {}), ("l1", {"compresslevel": 1}), ("l9", {"compresslevel": 9}), ("store", {"store": True})):
        z = env.tmp / ("%s.zip" % name)
        actions.write_zip(raw, z, root_name="S1", **kw)
        assert verify.verify_archive(z, raw, level="content").ok
        out[name] = zip_info(z)
    stored = {c for c, _s, _crc in out["store"].values()}
    assert stored == {zipfile.ZIP_STORED}
    assert {c for c, _s, _crc in out["def"].values()} == {zipfile.ZIP_DEFLATED}
    strip = lambda d: {k: (s, crc) for k, (_c, s, crc) in d.items()}
    assert strip(out["def"]) == strip(out["store"]) == strip(out["l1"]) == strip(out["l9"])


def test_default_level_is_six_and_same_bytes_as_explicit(env):
    F.make_study(env.raw, "S1")
    a, b = env.tmp / "a.zip", env.tmp / "b.zip"
    actions.write_zip(env.raw / "S1", a, root_name="S1")
    actions.write_zip(env.raw / "S1", b, root_name="S1", compresslevel=6)
    assert zip_info(a) == zip_info(b)


def test_cli_store_and_compresslevel(env):
    F.make_study(env.raw, "S1")
    F.make_study(env.raw, "S2")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--store") == 0
    assert bk(env, "archive", "S2", "--staging", env.stage, "--compresslevel", "9") == 0
    assert {c for c, _s, _x in zip_info(env.arc / "S1.zip").values()} == {zipfile.ZIP_STORED}
    for k in ("S1", "S2"):
        assert verify.verify_archive(env.arc / (k + ".zip"), env.raw / k, level="content").ok


def test_invalid_options_are_refused(env, caplog):
    F.make_study(env.raw, "S1")
    with pytest.raises(SystemExit):
        bk(env, "archive", "S1", "--compresslevel", "12")
    with pytest.raises(ValueError):
        actions.WriteOptions(bwlimit=-1).check()
    with pytest.raises(ValueError):
        actions.WriteOptions(remote_verify="heavy").check()
    assert leftovers(env.arc) == []


# --- R7: repair goes through the same path -----------------------------------------------------

def test_repair_uses_staging_and_options(env, monkeypatch):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    F.flip_byte_same_size(env.arc / "S1.zip", 100)
    seen = {}
    real = actions.verify_archive

    def spy(path, raw=None, level="crc"):
        if level == "content":
            seen["arc"] = [n for n in leftovers(env.arc) if n.endswith(".partial")]
            seen["dir"] = Path(path).parent
        return real(path, raw, level=level)

    monkeypatch.setattr(actions, "verify_archive", spy)
    assert bk(env, "repair", "S1", "--staging", env.stage, "--store") == 0
    assert seen["arc"] == [] and env.stage in seen["dir"].parents
    assert {c for c, _s, _x in zip_info(env.arc / "S1.zip").values()} == {zipfile.ZIP_STORED}
    assert verify.verify_archive(env.arc / "S1.zip", env.raw / "S1", level="content").ok
    assert leftovers(env.stage) == []


def test_help_documents_the_new_options(capsys):
    for cmd in ("archive", "repair"):
        with pytest.raises(SystemExit):
            main(["backup", cmd, "--help"])
        out = capsys.readouterr().out
        for flag in ("--staging", "--bwlimit", "--compresslevel", "--store", "--remote-verify"):
            assert flag in out
