"""status --json: one read-only JSON document, same WHERE/PROOF as the text status. Synthetic data only."""
import json
import os
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

import fixtures as F
from brkraw.cli.main import main
from brkraw_backup import core, layout, model

REG = ".brkraw-backup-registry.json"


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


def snapshot(root):
    out = {}
    for dirpath, dirs, files in os.walk(root):
        for name in dirs + files:
            p = Path(dirpath) / name
            st = p.lstat()
            out[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns, stat.S_IMODE(st.st_mode))
    return out


def run_json(env, capsys, *args):
    capsys.readouterr()
    rc = bk(env, "status", "--json", *args)
    cap = capsys.readouterr()
    return rc, cap.out


def populate(env):
    F.make_study(env.raw, "S1")
    F.make_study(env.raw, "S2")
    assert bk(env, "archive", "S1") == 0
    assert bk(env, "status", "--scan") == 0


def test_json_document_fields(env, capsys):
    populate(env)
    rc, out = run_json(env, capsys)
    assert rc == 0
    doc = json.loads(out)
    assert doc["schema_version"] == 1
    assert set(doc["datasets"]) == {"S1", "S2"}
    s1 = doc["datasets"]["S1"]
    reg = json.loads((env.arc / REG).read_text())["datasets"]["S1"]
    for f in ("where", "proof", "checked_at", "issues", "archive_path", "archive_bytes", "archive_mtime_ns"):
        assert f in s1
    zp = env.arc / "S1.zip"
    assert Path(s1["archive_path"]) == zp
    assert s1["archive_bytes"] == zp.stat().st_size
    assert s1["archive_mtime_ns"] == zp.stat().st_mtime_ns
    assert s1["where"] == "BOTH"
    assert s1["checked_at"] == model.compute_proof(reg)[1]
    s2 = doc["datasets"]["S2"]
    assert s2["where"] == "RAW_ONLY" and s2["archive_path"] is None


def _text_columns(text):
    """Parse the text table: KEY, WHERE, PROOF per row (columns are separated by 2+ spaces)."""
    rows, header = {}, False
    for ln in text.splitlines():
        parts = re.split(r"\s{2,}", ln.strip())
        if parts[:3] == ["KEY", "WHERE", "PROOF"]:
            header = True
            continue
        if header and len(parts) >= 3 and not set(ln.strip()) <= {"-"}:
            rows[parts[0]] = (parts[1], parts[2])
    return rows


def test_json_matches_text_status(env, capsys):
    populate(env)
    rc, out = run_json(env, capsys)
    doc = json.loads(out)
    # The text status logs its table (not captured by capsys), so render it with the same
    # function cmd_status uses, from the same rows.
    registry = json.loads((env.arc / REG).read_text())
    rows = core.build_rows(registry, layout.list_journals(env.arc), layout.partial_files(env.arc))
    table = re.sub(r"\x1b\[[0-9;]*m", "", core.render_status_table(rows))
    cols = _text_columns(table)
    assert set(cols) == set(doc["datasets"]) == {"S1", "S2"}
    for key, row in doc["datasets"].items():
        assert cols[key] == (row["where"], row["proof"]), key
    # and with the shared row function the text status is rendered from
    for r in rows:
        assert doc["datasets"][r.key]["where"] == r.state.where
        assert doc["datasets"][r.key]["proof"] == r.state.proof


def test_json_key_filter_and_scan_refused(env, capsys):
    populate(env)
    rc, out = run_json(env, capsys, "S1")
    assert rc == 0 and set(json.loads(out)["datasets"]) == {"S1"}
    before = snapshot(env.arc)
    rc, out = run_json(env, capsys, "--scan")
    assert rc == 2 and out == ""
    assert snapshot(env.arc) == before


def test_json_writes_nothing_on_read_only_tree(env, capsys):
    populate(env)
    expected = json.loads(run_json(env, capsys)[1])
    before = snapshot(env.arc)
    paths = [env.arc] + [Path(d) / n for d, ds, fs in os.walk(env.arc) for n in ds + fs]
    modes = {p: stat.S_IMODE(p.lstat().st_mode) for p in paths}
    for p in paths:
        p.chmod(modes[p] & ~0o222)
    try:
        if os.access(env.arc, os.W_OK):
            pytest.skip("read-only mode is not enforced (running as root)")
        rc, out = run_json(env, capsys)
        assert rc == 0
        assert json.loads(out) == expected
    finally:
        for p in paths:
            p.chmod(modes[p])
    assert snapshot(env.arc) == before
    assert not [n for n in os.listdir(env.arc) if "lock" in n or n.endswith(".tmp")]
