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

    def bad_copy(src, dest, bw, *a, **k):
        out = real(src, dest, bw, *a, **k)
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
    monkeypatch.setattr(actions, "_copy_paced", lambda s, d, bw, **k: (seen.append(bw), real(s, d, bw, **k))[1])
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


# --- WI-0582: default 5 MB/s limit and smooth pacing ---------------------------------------------

MB = 1 << 20
KEY_BUDGET = 256 << 10


class Clock:
    def __init__(self, monkeypatch):
        self.t = 0.0
        self.sleeps = []
        self.writes = []  # (time, bytes)
        self.fsyncs = 0
        self.stall = {}   # write number -> seconds lost inside that write
        monkeypatch.setattr(actions.time, "monotonic", lambda: self.t)
        monkeypatch.setattr(actions.time, "sleep", self.sleep)
        real_fsync = os.fsync

        def fsync(fd):
            self.fsyncs += 1
            return real_fsync(fd)

        monkeypatch.setattr(os, "fsync", fsync)
        real_new = layout.create_new
        clock = self

        class Spy:
            def __init__(self, fh):
                self.fh = fh

            def write(self, data):
                clock.writes.append((clock.t, len(data)))
                clock.t += clock.stall.get(len(clock.writes), 0.0)
                return self.fh.write(data)

            def __enter__(self):
                self.fh.__enter__()
                return self

            def __exit__(self, *a):
                return self.fh.__exit__(*a)

            def __getattr__(self, name):
                return getattr(self.fh, name)

        monkeypatch.setattr(layout, "create_new", lambda p, m="wb": Spy(real_new(p, m)))

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def clock(monkeypatch):
    return Clock(monkeypatch)


def big_file(env, size=3 * MB):
    p = env.tmp / "big.bin"
    p.write_bytes(os.urandom(size))
    return p


def over_budget(events, rate_mb, window):
    """Largest excess of bytes sent in any window over rate * window + 256 KiB (<= 0 means within budget)."""
    rate = rate_mb * MB
    worst = float("-inf")
    for t0, _ in events:
        sent = sum(n for t, n in events if t0 <= t <= t0 + window)
        worst = max(worst, sent - (rate * window + KEY_BUDGET))
    return worst


def test_default_limit_is_5_for_options_and_cli(env, monkeypatch):
    assert actions.DEFAULT_BWLIMIT == 5.0
    assert actions.WriteOptions().bwlimit == 5.0
    seen = []
    real = actions._copy_paced
    monkeypatch.setattr(actions, "_copy_paced", lambda s, d, bw, **k: (seen.append(bw), real(s, d, bw, **k))[1])
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    F.make_study(env.raw, "S2")
    assert bk(env, "create", "S2", "--staging", env.stage) == 0
    assert seen == [5.0, 5.0]
    F.make_study(env.raw, "S1", scans=(2,))
    assert bk(env, "repair", "S1", "--staging", env.stage) == 0
    assert seen == [5.0, 5.0, 5.0]


def test_bwlimit_zero_never_sleeps_and_keeps_the_old_path(env, clock):
    big = big_file(env, 2 * MB)
    digest, n = actions._copy_paced(big, env.tmp / "o.bin", 0)
    assert clock.sleeps == [] and clock.fsyncs == 1
    assert [w[1] for w in clock.writes] == [2 * MB]
    assert digest == hashlib.sha256(big.read_bytes()).hexdigest()
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit", "0") == 0
    assert clock.sleeps == []


@pytest.mark.parametrize("rate", [5.0, 0.25, 0.001])
def test_limited_copy_blocks_fsync_bytes_and_sha(env, clock, rate):
    big = big_file(env, 300 * 1024)
    pacer = actions.Pacer(rate)
    digest, n = actions._copy_paced(big, env.tmp / "o.bin", rate, pacer=pacer)
    sizes = [w[1] for w in clock.writes]
    assert max(sizes) <= KEY_BUDGET and max(sizes) == pacer.block
    assert pacer.block >= 4096
    if rate <= 0.001:
        assert pacer.block == 4096
    assert clock.fsyncs == len(sizes) + 1               # after each block, plus the final one
    assert n == big.stat().st_size and sum(sizes) == n
    assert (env.tmp / "o.bin").read_bytes() == big.read_bytes()
    assert digest == hashlib.sha256(big.read_bytes()).hexdigest()
    assert clock.writes[0][0] > 0                       # waited before the first write
    assert clock.t == pytest.approx(n / (rate * MB), rel=1e-6)


@pytest.mark.parametrize("window", [0.1, 1.0])
def test_sliding_windows_keep_the_budget_also_after_a_stall(env, clock, window):
    big = big_file(env)
    clock.stall = {20: 6.0}
    actions._copy_paced(big, env.tmp / "o.bin", 1.0)
    assert over_budget(clock.writes, 1.0, window) <= 0
    # the stalled second is not made up: after the stall blocks are spaced again
    after = [t for t, _ in clock.writes if t > 6.0]
    gaps = [b - a for a, b in zip(after, after[1:])]
    assert gaps and min(gaps) > 0


def test_one_pacer_spans_many_keys_in_one_run(env, clock):
    o = actions.WriteOptions(bwlimit=1.0)
    assert o.get_pacer() is o.get_pacer()
    for i in range(30):
        f = env.tmp / ("k%d.bin" % i)
        f.write_bytes(os.urandom(10 * 1024))
        actions._copy_paced(f, env.tmp / ("o%d.bin" % i), o.bwlimit, pacer=o.get_pacer())
    assert over_budget(clock.writes, 1.0, 0.1) <= 0
    assert over_budget(clock.writes, 1.0, 1.0) <= 0
    assert actions.WriteOptions(bwlimit=0).get_pacer() is None


def test_the_040_schedule_breaks_the_same_budget():
    rate, t, events, sent = 1.0 * MB, 0.0, [], 0
    for _ in range(4):                                   # 0.4.0: 8 MiB blocks, sleep after each write
        events.append((t, 8 * MB))
        sent += 8 * MB
        t = max(t, sent / rate)
    assert over_budget(events, 1.0, 0.1) > 0


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "-inf"])
def test_bad_bwlimit_is_refused_before_writing(env, bad, capsys):
    F.make_study(env.raw, "S1")
    with pytest.raises(SystemExit):
        bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit=" + bad)
    assert leftovers(env.arc) == [] and leftovers(env.stage) == []
    for v in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            actions.WriteOptions(bwlimit=v).check()


def test_full_remote_verify_reads_at_the_limit(env, clock):
    staged, remote, digest = make_pair(env)
    clock.sleeps.clear()
    assert actions._sha256_file(remote, None) == digest
    assert clock.sleeps == []
    pacer = actions.Pacer(0.01)
    assert actions._remote_problem(staged, remote, "full", digest, pacer) is None
    assert sum(clock.sleeps) == pytest.approx(remote.stat().st_size / (0.01 * MB), rel=1e-6)
    assert actions._remote_problem(staged, remote, "full", "0" * 64, pacer) == "remote_digest_mismatch"
    clock.sleeps.clear()
    assert bk(env, "archive", "S1", "--staging", env.stage, "--remote-verify", "full", "--bwlimit", "0.05") == 0
    assert len(clock.sleeps) >= 2


def hide_links(monkeypatch):
    real = os.link

    def link(src, dst, *a, **k):
        if "trash" in str(dst):
            raise OSError("no hard links here")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "link", link)


def test_trash_copy_without_hard_links_is_paced_and_exact(env, clock, monkeypatch):
    hide_links(monkeypatch)
    arc = env.arc / "S1.zip"
    arc.write_bytes(os.urandom(200 * 1024))
    os.utime(arc, ns=(1_000_000_000_000, 1_000_000_000_000))
    pacer = actions.Pacer(0.5)
    dest = actions._trash_copy(arc, env.arc, layout.plan_generation(env.arc, "S1"), pacer=pacer)
    assert dest.read_bytes() == arc.read_bytes()
    assert dest.stat().st_mtime_ns == arc.stat().st_mtime_ns
    n = arc.stat().st_size
    assert sum(clock.sleeps) >= 3 * n / (0.5 * MB) - 1e-6  # copy + two comparison reads


def test_trash_copy_replaces_a_leftover_partial_copy(env, clock, monkeypatch):
    hide_links(monkeypatch)
    arc = env.arc / "S1.zip"
    arc.write_bytes(os.urandom(100 * 1024))
    gen = layout.plan_generation(env.arc, "S1")
    gdir = layout.make_generation(env.arc, gen)
    (gdir / arc.name).write_bytes(b"partial leftover")
    dest = actions._trash_copy(arc, env.arc, gen, pacer=actions.Pacer(1.0))
    assert dest.read_bytes() == arc.read_bytes()


def test_trash_copy_still_detects_a_difference(env, clock, monkeypatch):
    hide_links(monkeypatch)
    arc = env.arc / "S1.zip"
    arc.write_bytes(b"\xff" * 50 * 1024)
    real = actions._paced_same
    pacer = actions.Pacer(1.0)

    def tamper(a, b, p, *x, **k):
        with open(b, "r+b") as fh:
            fh.seek(100)
            fh.write(b"\x00\x01\x02")
        return real(a, b, p, *x, **k)

    monkeypatch.setattr(actions, "_paced_same", tamper)
    with pytest.raises(actions.OperationError):
        actions._trash_copy(arc, env.arc, layout.plan_generation(env.arc, "S1"), pacer=pacer)


def test_repair_trash_copy_is_paced_on_a_drive_without_links(env, clock, monkeypatch):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    hide_links(monkeypatch)
    F.make_study(env.raw, "S1", scans=(2,))
    seen = []
    real = actions._trash_copy
    monkeypatch.setattr(actions, "_trash_copy",
                        lambda a, r, g, pacer=None, **k: (seen.append(pacer), real(a, r, g, pacer=pacer, **k))[1])
    assert bk(env, "repair", "S1", "--staging", env.stage) == 0
    assert len(seen) == 1 and seen[0] is not None and seen[0].rate == 5 * MB


def test_notice_once_per_run_and_not_when_unlimited(env, capsys):
    for k in ("S1", "S2", "S3"):
        F.make_study(env.raw, k)
    assert bk(env, "archive", "--staging", env.stage) == 0
    err = capsys.readouterr().err
    assert err.count("limited to 5 MB/s") == 1 and "--bwlimit 0" in err
    F.make_study(env.raw, "S1", scans=(2,))
    F.make_study(env.raw, "S2", scans=(2,))
    assert bk(env, "repair", "S1", "S2", "--staging", env.stage) == 0
    assert capsys.readouterr().err.count("limited to 5 MB/s") == 1
    F.make_study(env.raw, "S1", scans=(3,))
    assert bk(env, "repair", "S1", "--staging", env.stage, "--bwlimit", "0") == 0
    assert "limited to" not in capsys.readouterr().err


# --- WI-0584: Mbps option, config setting, dry-run rate, transfer summary, start-spaced pacer -----------------

from brkraw.core import config as config_core  # noqa: E402
from brkraw_backup import plugin  # noqa: E402


def set_cfg(env, _reset=False, **backup):
    config_core.ensure_initialized(root=str(env.cfg), create_config=True, exist_ok=True)
    cfg = config_core.load_config(root=str(env.cfg)) or {}
    section = cfg.get("backup")
    section = dict(section) if isinstance(section, dict) and not _reset else {}
    section.update(backup)
    cfg["backup"] = section
    config_core.write_config(cfg, root=str(env.cfg))


def ns(env, **kw):
    base = dict(root=str(env.cfg), bwlimit=None, bwlimit_mbps=None, staging=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_mbps_conversion_is_decimal_megabits():
    assert actions.mbps_to_mb(50) * MB == pytest.approx(6_250_000, rel=1e-12)
    assert actions.Pacer(actions.mbps_to_mb(50)).rate == pytest.approx(6_250_000, rel=1e-12)
    assert actions.mb_to_mbps(5.0) == pytest.approx(41.943, rel=1e-4)
    assert actions.mbps_to_mb(0) == 0


def test_both_limit_options_together_are_refused(env):
    F.make_study(env.raw, "S1")
    for cmd in ("archive", "create"):
        with pytest.raises(SystemExit):
            bk(env, cmd, "S1", "--staging", env.stage, "--bwlimit", "5", "--bwlimit-mbps", "40")
    with pytest.raises(ValueError):
        plugin._write_options(ns(env, bwlimit=5.0, bwlimit_mbps=40.0))
    assert leftovers(env.arc) == [] and leftovers(env.stage) == []


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "-inf", "fast"])
def test_bad_mbps_is_refused_before_writing(env, bad):
    F.make_study(env.raw, "S1")
    for cmd in ("archive", "repair"):
        with pytest.raises(SystemExit):
            bk(env, cmd, "S1", "--staging", env.stage, "--bwlimit-mbps=" + bad)
    assert leftovers(env.arc) == [] and leftovers(env.stage) == []


def test_limit_order_command_line_over_config_over_default(env):
    o = plugin._write_options(ns(env))
    assert (o.bwlimit, o.source) == (5.0, "default")
    set_cfg(env, bwlimit_mbps=50)
    o = plugin._write_options(ns(env))
    assert o.source == "config" and o.bwlimit * MB == pytest.approx(6_250_000)
    o = plugin._write_options(ns(env, bwlimit_mbps=80.0))
    assert o.source == "command line" and o.bwlimit * MB == pytest.approx(10_000_000)
    o = plugin._write_options(ns(env, bwlimit=2.0))
    assert (o.bwlimit, o.source) == (2.0, "command line")
    o = plugin._write_options(ns(env, bwlimit=0.0))           # an explicit zero beats the config value
    assert (o.bwlimit, o.source) == (0.0, "command line")
    o = plugin._write_options(ns(env, bwlimit_mbps=0.0))
    assert (o.bwlimit, o.source) == (0.0, "command line")
    set_cfg(env, bwlimit_mbps=0)                              # zero in the config = unlimited
    o = plugin._write_options(ns(env))
    assert (o.bwlimit, o.source) == (0.0, "config")


def test_config_limit_reaches_the_copy_and_cli_zero_overrides_it(env, monkeypatch):
    seen = []
    real = actions._copy_paced
    monkeypatch.setattr(actions, "_copy_paced", lambda s, d, bw, **k: (seen.append(bw), real(s, d, bw, **k))[1])
    set_cfg(env, bwlimit_mbps=400)
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    F.make_study(env.raw, "S2")
    assert bk(env, "archive", "S2", "--staging", env.stage, "--bwlimit", "0") == 0
    F.make_study(env.raw, "S3")
    assert bk(env, "archive", "S3", "--staging", env.stage, "--bwlimit-mbps", "800") == 0
    assert seen[0] * MB == pytest.approx(50_000_000)
    assert seen[1] == 0
    assert seen[2] * MB == pytest.approx(100_000_000)


@pytest.mark.parametrize("bad", ["fast", -5, float("nan"), float("inf"), True, [1]])
def test_invalid_config_value_is_refused_with_the_setting_name(env, caplog, bad):
    set_cfg(env, bwlimit_mbps=bad)
    F.make_study(env.raw, "S1")
    with caplog.at_level(logging.ERROR):
        assert bk(env, "archive", "S1", "--staging", env.stage) == 2
    assert "backup.bwlimit_mbps" in caplog.text
    assert leftovers(env.arc) == [] and leftovers(env.stage) == []
    with pytest.raises(ValueError, match="backup.bwlimit_mbps"):
        plugin._write_options(ns(env))


def test_init_and_the_save_paths_prompt_keep_the_setting(env, monkeypatch):
    set_cfg(env, bwlimit_mbps=40)
    assert main(["backup", "init", str(env.raw), str(env.arc), "--root", str(env.cfg)]) == 0
    section = config_core.load_config(root=str(env.cfg))["backup"]
    assert section["bwlimit_mbps"] == 40 and section["rawdata"] == str(env.raw.resolve())
    assert main(["backup", "init", str(env.raw), str(env.arc), "--root", str(env.cfg), "--force"]) == 0
    assert config_core.load_config(root=str(env.cfg))["backup"]["bwlimit_mbps"] == 40
    # the save-paths prompt: a config with the setting but no paths
    set_cfg(env, _reset=True, bwlimit_mbps=40)
    monkeypatch.setattr(plugin.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    args = SimpleNamespace(no_config_prompt=False, raw_root=str(env.raw), archive_root=str(env.arc), root=str(env.cfg))
    plugin._maybe_prompt_save_backup_paths(args, raw_root=env.raw, archive_root=env.arc)
    section = config_core.load_config(root=str(env.cfg))["backup"]
    assert section["bwlimit_mbps"] == 40 and section["archive"] == str(env.arc.resolve())


def test_about_shows_the_setting(env, caplog):
    with caplog.at_level(logging.INFO):
        assert main(["backup", "about", "--root", str(env.cfg)]) == 0
    assert "config backup.bwlimit_mbps: -" in caplog.text
    caplog.clear()
    set_cfg(env, bwlimit_mbps=40)
    with caplog.at_level(logging.INFO):
        assert main(["backup", "about", "--root", str(env.cfg)]) == 0
    assert "config backup.bwlimit_mbps: 40 Mbps" in caplog.text


def test_notice_names_rate_and_source(env, capsys, clock):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    err = capsys.readouterr().err
    assert "limited to 5 MB/s (41.9 Mbps), set by default" in err
    F.make_study(env.raw, "S2")
    assert bk(env, "archive", "S2", "--staging", env.stage, "--bwlimit-mbps", "50") == 0
    err = capsys.readouterr().err
    assert "(50.0 Mbps), set by command line" in err
    set_cfg(env, bwlimit_mbps=40)
    F.make_study(env.raw, "S3")
    assert bk(env, "archive", "S3", "--staging", env.stage) == 0
    err = capsys.readouterr().err
    assert "(40.0 Mbps), set by config" in err
    F.make_study(env.raw, "S4")
    assert bk(env, "archive", "S4", "--staging", env.stage, "--bwlimit", "0") == 0
    err = capsys.readouterr().err
    assert "unlimited, set by command line" in err and "limited to" not in err


def test_dry_run_shows_rate_and_source_and_writes_nothing(env, capsys):
    F.make_study(env.raw, "S1")
    set_cfg(env, bwlimit_mbps=40)
    assert bk(env, "archive", "S1", "--staging", env.stage, "--dry-run") == 0
    err = capsys.readouterr().err
    assert "Dry run:" in err and "(40.0 Mbps), set by config" in err and "Transfer summary" not in err
    assert bk(env, "archive", "S1", "--staging", env.stage, "--dry-run", "--bwlimit-mbps", "25") == 0
    assert "(25.0 Mbps), set by command line" in capsys.readouterr().err
    assert bk(env, "archive", "S1", "--staging", env.stage, "--dry-run", "--bwlimit", "0") == 0
    assert "unlimited, set by command line" in capsys.readouterr().err
    assert leftovers(env.arc) == [] and leftovers(env.stage) == []
    # repair dry run
    set_cfg(env, _reset=True)
    assert bk(env, "archive", "S1", "--staging", env.stage) == 0
    capsys.readouterr()
    assert bk(env, "repair", "S1", "--staging", env.stage, "--dry-run") == 0
    err = capsys.readouterr().err
    assert "Dry run:" in err and "set by default" in err and "Transfer summary" not in err


def summary_line(err):
    lines = [x for x in err.splitlines() if x.startswith("Transfer summary")]
    assert len(lines) == 1, err
    return lines[0]


def test_summary_numbers_and_one_line(env, capsys, clock):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit-mbps", "8") == 0
    line = summary_line(capsys.readouterr().err)
    size = (env.arc / "S1.zip").stat().st_size
    assert "sent %d bytes" % size in line
    assert "0.95 MB/s (8.0 Mbps)" in line                      # effective rate = the set rate on a fake clock
    assert "waiting for the limit" in line and "configured limit: 0.9537 MB/s (8.0 Mbps)" in line
    assert "read back" not in line
    assert clock.t == pytest.approx(size / (8_000_000 / 8), rel=1e-6)


def test_summary_counts_read_back_apart(env, capsys, clock):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit-mbps", "8", "--remote-verify", "full") == 0
    line = summary_line(capsys.readouterr().err)
    size = (env.arc / "S1.zip").stat().st_size
    assert "sent %d bytes" % size in line
    assert "read back for checks %d bytes (not counted as sent)" % size in line


def test_summary_when_unlimited_and_for_repair(env, capsys):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit", "0") == 0
    line = summary_line(capsys.readouterr().err)
    assert "configured limit: unlimited" in line and "waiting for the limit 0.0 s" in line
    F.make_study(env.raw, "S1", scans=(2,))
    assert bk(env, "repair", "S1", "--staging", env.stage, "--bwlimit", "0") == 0
    assert "sent " in summary_line(capsys.readouterr().err)


def test_summary_after_a_run_with_one_failed_key(env, capsys, monkeypatch):
    for k in ("S1", "S2"):
        F.make_study(env.raw, k)
    real = actions._remote_problem
    calls = []

    def second_fails(staged, remote, mode, digest, pacer=None):
        calls.append(remote.name)
        return "remote_size_mismatch" if len(calls) == 2 else real(staged, remote, mode, digest, pacer)

    monkeypatch.setattr(actions, "_remote_problem", second_fails)
    assert bk(env, "archive", "--staging", env.stage, "--bwlimit", "0") == 1
    line = summary_line(capsys.readouterr().err)
    assert "sent " in line
    sent = int(line.split("sent ")[1].split(" bytes")[0])
    done = [p for p in env.arc.glob("S?.zip")]
    assert len(done) == 1 and sent > done[0].stat().st_size   # the failed key's copy is counted too


def test_summary_has_no_identifiers_and_nothing_without_data(env, capsys):
    F.make_study(env.raw, "ZEBRA77")
    assert bk(env, "archive", "--staging", env.stage, "--bwlimit", "0") == 0
    line = summary_line(capsys.readouterr().err)
    for secret in ("ZEBRA", str(env.arc), str(env.raw), str(env.stage), ".zip"):
        assert secret not in line
    assert bk(env, "archive", "--staging", env.stage) == 0        # nothing left to archive
    assert "Transfer summary" not in capsys.readouterr().err


def test_pacer_reaches_the_rate_when_each_write_takes_half_a_slot(env, clock):
    big = big_file(env, 3 * MB)
    rate = 1.0
    block = actions.Pacer(rate).block
    clock.stall = {i: 0.5 * block / (rate * MB) for i in range(1, 1000)}
    _digest, n = actions._copy_paced(big, env.tmp / "o.bin", rate)
    assert n == 3 * MB
    achieved = n / clock.t / MB
    assert achieved == pytest.approx(rate, rel=0.02)


def test_pacer_starts_are_spaced_and_a_stall_gives_no_credit(monkeypatch):
    p = actions.Pacer(1.0)
    assert p.rate == MB
    # (a pure schedule check without the clock fixture: the first start is one slot after now)
    t = {"v": 100.0}
    monkeypatch.setattr(actions.time, "monotonic", lambda: t["v"])
    monkeypatch.setattr(actions.time, "sleep", lambda s: t.__setitem__("v", t["v"] + s))
    p.acquire(MB // 10)
    assert t["v"] == pytest.approx(100.1)
    t["v"] += 0.04                              # the write took 40 ms: still inside its slot
    p.acquire(MB // 10)
    assert t["v"] == pytest.approx(100.2)       # next start = previous start + slot
    t["v"] += 5.0                               # a stall
    now = t["v"]
    p.acquire(MB // 10)
    assert t["v"] == pytest.approx(now)         # starts at once, no credit for the lost time ...
    p.acquire(MB // 10)
    assert t["v"] == pytest.approx(now + 0.1)   # ... and blocks are spaced again


@pytest.mark.parametrize("window", [0.1, 1.0])
def test_windows_hold_also_counting_a_stalled_block_at_its_end(env, clock, window):
    big = big_file(env)
    clock.stall = {20: 6.0, 60: 2.0}
    actions._copy_paced(big, env.tmp / "o.bin", 1.0)
    ends = [(t + clock.stall.get(i + 1, 0.0), n) for i, (t, n) in enumerate(clock.writes)]
    assert over_budget(ends, 1.0, window) <= 0
    assert over_budget(clock.writes, 1.0, window) <= 0


def test_holder_comparison_obeys_the_limit(env, clock):
    a, b = env.arc / "S1.zip", env.tmp / "trash.zip"
    data = os.urandom(200 * 1024)
    a.write_bytes(data)
    b.write_bytes(data)
    assert actions._holder(a, b) == "OLD" and clock.sleeps == []
    pacer = actions.Pacer(0.5)
    assert actions._holder(a, b, pacer) == "OLD"
    assert sum(clock.sleeps) >= 2 * len(data) / (0.5 * MB) - 1e-6
    b.write_bytes(data[:-1] + b"\x00" if data[-1] != 0 else data[:-1] + b"\x01")
    assert actions._holder(a, b, actions.Pacer(0.5)) == "NEW"


# --- WI-0584 rework: summary scope, window after a stall, remove ignores the limit ---------------------------

def _capture_options(monkeypatch):
    seen = []
    real = plugin._write_options

    def spy(args):
        o = real(args)
        seen.append(o)
        return o

    monkeypatch.setattr(plugin, "_write_options", spy)
    return seen


def test_repair_without_hard_links_counts_only_the_copy_as_sending(env, capsys, clock, monkeypatch):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--bwlimit", "0") == 0
    old_size = (env.arc / "S1.zip").stat().st_size
    F.make_study(env.raw, "S1", scans=(2,))

    def no_link(*a, **k):
        raise OSError("no hard links here")

    monkeypatch.setattr(actions.os, "link", no_link)
    seen = _capture_options(monkeypatch)
    capsys.readouterr()
    clock.t = 0.0
    assert bk(env, "repair", "S1", "--staging", env.stage, "--bwlimit-mbps", "8", "--remote-verify", "full") == 0
    new_size = (env.arc / "S1.zip").stat().st_size
    st = seen[0].stats
    rate = 8_000_000 / 8
    assert st.sent_bytes == new_size + old_size                      # new copy + trash copy
    assert st.read_bytes == new_size + 2 * old_size                  # full remote check + comparison reads both files
    assert st.send_seconds == pytest.approx((new_size + old_size) / rate, rel=1e-6)   # read-backs are not sending time
    assert st.wait_seconds == pytest.approx((new_size + old_size) / rate, rel=1e-6)   # waits of sends only
    assert st.wait_seconds <= st.send_seconds + 1e-9
    assert clock.t == pytest.approx((new_size + 2 * old_size + new_size + old_size) / rate, rel=1e-6)  # all reads paced
    line = summary_line(capsys.readouterr().err)
    assert "sent %d bytes" % (new_size + old_size) in line
    assert "read back for checks %d bytes" % (new_size + 2 * old_size) in line
    assert "8.0 Mbps)" in line


def test_holder_counts_the_bytes_it_compares(env, clock):
    a, b = env.arc / "S1.zip", env.tmp / "trash.zip"
    data = os.urandom(150 * 1024)
    a.write_bytes(data)
    b.write_bytes(data)
    stats = actions.TransferStats()
    assert actions._holder(a, b, actions.Pacer(0.5), stats) == "OLD"
    assert stats.read_bytes == 2 * len(data) and stats.sent_bytes == 0 and stats.wait_seconds == 0.0


@pytest.mark.parametrize("window", [0.01, 0.1, 1.0])
def test_window_budget_at_50_mb_s_after_a_stall(env, clock, window):
    assert actions.PACE_MAX_BLOCK == 128 << 10
    big = big_file(env, 8 * MB)
    clock.stall = {20: 0.5, 40: 0.3}
    actions._copy_paced(big, env.tmp / "o.bin", 50.0)
    assert max(w[1] for w in clock.writes) <= 128 << 10
    ends = [(t + clock.stall.get(i + 1, 0.0), n) for i, (t, n) in enumerate(clock.writes)]
    assert over_budget(ends, 50.0, window) <= 0
    assert over_budget(clock.writes, 50.0, window) <= 0


def test_remove_does_not_read_or_check_the_limit(env, monkeypatch):
    F.make_study(env.raw, "S1")
    F.make_study(env.raw, "S2")
    assert bk(env, "archive", "--staging", env.stage, "--bwlimit", "0") == 0
    set_cfg(env, bwlimit_mbps="fast")

    def boom(root):
        raise AssertionError("remove must not read the limit")

    with monkeypatch.context() as m:
        m.setattr(plugin, "_config_limit", boom)
        assert bk(env, "remove", "S1") == 0
    # archive and repair still refuse the bad setting
    assert bk(env, "repair", "S2", "--staging", env.stage) == 2
    assert bk(env, "archive", "S1", "--staging", env.stage) == 2



# --- WI-0602: backup.staging -----------------------------------------------------------------

def test_staging_each_source_and_default(env, monkeypatch):
    import tempfile
    o = plugin._write_options(ns(env))
    assert o.staging is None and o.staging_source == "default"
    assert actions.staging_dir(o) == Path(tempfile.gettempdir())
    set_cfg(env, staging=str(env.tmp / "fromcfg"))
    o = plugin._write_options(ns(env))
    assert (o.staging, o.staging_source) == (env.tmp / "fromcfg", "config")
    monkeypatch.setenv(actions.STAGING_ENV, str(env.tmp / "fromenv"))
    o = plugin._write_options(ns(env))
    assert (o.staging, o.staging_source) == (env.tmp / "fromenv", "environment")
    o = plugin._write_options(ns(env, staging=str(env.tmp / "fromcli")))
    assert (o.staging, o.staging_source) == (env.tmp / "fromcli", "command line")


def test_staging_config_expands_tilde(env, monkeypatch):
    monkeypatch.setenv("HOME", str(env.tmp))
    set_cfg(env, staging="~/stg")
    o = plugin._write_options(ns(env))
    assert o.staging == Path(os.path.expanduser("~/stg")) and o.staging_source == "config"


def test_staging_order_between_sources(env, monkeypatch):
    set_cfg(env, staging=str(env.tmp / "cfg"))
    monkeypatch.setenv(actions.STAGING_ENV, str(env.tmp / "env"))
    assert plugin._write_options(ns(env, staging=str(env.tmp / "cli"))).staging_source == "command line"
    assert plugin._write_options(ns(env)).staging_source == "environment"
    monkeypatch.delenv(actions.STAGING_ENV)
    assert plugin._write_options(ns(env)).staging_source == "config"


@pytest.mark.parametrize("bad", [5, "", "   ", ["x"], True])
def test_invalid_config_staging_is_refused_with_the_setting_name(env, caplog, bad):
    set_cfg(env, staging=bad)
    F.make_study(env.raw, "S1")
    with caplog.at_level(logging.ERROR):
        assert bk(env, "archive", "S1") == 2
    assert "backup.staging" in caplog.text
    assert leftovers(env.arc) == []
    with pytest.raises(ValueError, match="backup.staging"):
        plugin._write_options(ns(env))


def test_config_staging_is_used_by_archive_and_create(env, monkeypatch):
    set_cfg(env, staging=str(env.stage / "cfgdir"))
    F.make_study(env.raw, "S1")
    seen = []
    real = actions.staging_dir
    monkeypatch.setattr(actions, "staging_dir", lambda o=None: (seen.append(real(o)), real(o))[1])
    assert bk(env, "archive", "S1") == 0
    F.make_study(env.raw, "S2")
    assert bk(env, "create", "S2") == 0
    assert seen and all(p == env.stage / "cfgdir" for p in seen)
    assert leftovers(env.stage / "cfgdir") == []


def test_notice_and_dry_run_name_folder_and_source(env, capsys):
    set_cfg(env, staging=str(env.stage))
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1") == 0
    err = capsys.readouterr().err
    assert "Staging folder: %s, set by config" % env.stage in err
    F.make_study(env.raw, "S2")
    assert bk(env, "archive", "S2", "--dry-run", "--staging", env.tmp / "x") == 0
    err = capsys.readouterr().err
    assert "Dry run: Staging folder: %s, set by command line" % (env.tmp / "x") in err


def test_config_staging_without_space_fails_the_key_and_cleans(env, monkeypatch):
    set_cfg(env, staging=str(env.stage))
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=10, used=10, free=1))
    res = actions.create_one(target(env, "S3"), env.arc, noop_record, dry_run=False,
                             options=plugin._write_options(ns(env)))
    assert not res.ok and "backup.staging" in res.message
    assert leftovers(env.arc) == []
    assert leftovers(env.stage) == []


def test_config_staging_is_removed_after_an_error(env, monkeypatch):
    set_cfg(env, staging=str(env.stage))
    t = target(env)

    def boom(*a, **k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(actions, "_copy_paced", boom)
    with pytest.raises(KeyboardInterrupt):
        actions.create_one(t, env.arc, noop_record, dry_run=False, options=plugin._write_options(ns(env)))
    assert leftovers(env.stage) == []


def test_init_keeps_staging_and_about_shows_it(env, caplog):
    set_cfg(env, staging=str(env.stage))
    assert main(["backup", "init", str(env.raw), str(env.arc), "--root", str(env.cfg), "--force"]) == 0
    assert config_core.load_config(root=str(env.cfg))["backup"]["staging"] == str(env.stage)
    with caplog.at_level(logging.INFO):
        assert main(["backup", "about", "--root", str(env.cfg)]) == 0
    assert "config backup.staging: %s" % env.stage in caplog.text
    caplog.clear()
    set_cfg(env, _reset=True)
    with caplog.at_level(logging.INFO):
        assert main(["backup", "about", "--root", str(env.cfg)]) == 0
    assert "config backup.staging: -" in caplog.text


def test_staging_help_names_the_order(capsys):
    with pytest.raises(SystemExit):
        main(["backup", "archive", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "backup.staging" in out and "system temp folder" in out
