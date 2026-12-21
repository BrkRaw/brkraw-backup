"""The archive sha256 goes into the check record for --remote-verify full only. Synthetic data only."""
import hashlib
import json
from types import SimpleNamespace

import pytest

import fixtures as F
from brkraw.cli.main import main
from brkraw_backup import model

REG = ".brkraw-backup-registry.json"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture
def env(tmp_path):
    d = {n: tmp_path / n for n in ("raw", "archive", "stage")}
    for p in d.values():
        p.mkdir()
    return SimpleNamespace(tmp=tmp_path, raw=d["raw"], arc=d["archive"], stage=d["stage"], cfg=tmp_path / "config")


def bk(env, *args):
    argv = ["backup", *[str(a) for a in args],
            "--rawdata", str(env.raw), "--archive", str(env.arc), "--root", str(env.cfg),
            "--no-config-prompt", "--no-progress"]
    return main(argv)


def checks(env, key="S1"):
    return json.loads((env.arc / REG).read_text())["datasets"][key]["checks"]


def test_full_records_sha256(env):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--remote-verify", "full") == 0
    rec = checks(env)["content"]
    assert rec["sha256"] == hashlib.sha256((env.arc / "S1.zip").read_bytes()).hexdigest()
    reg = json.loads((env.arc / REG).read_text())
    assert model.registry_version(reg) == model.REGISTRY_VERSION == 2


def test_light_leaves_sha256_absent(env):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--remote-verify", "light") == 0
    assert "sha256" not in checks(env)["content"]


def test_old_v2_record_without_sha256_still_works(env, capsys):
    F.make_study(env.raw, "S1")
    assert bk(env, "archive", "S1", "--staging", env.stage, "--remote-verify", "full") == 0
    path = env.arc / REG
    reg = json.loads(path.read_text())
    del reg["datasets"]["S1"]["checks"]["content"]["sha256"]
    path.write_text(json.dumps(reg))
    capsys.readouterr()
    assert bk(env, "status", "--json") == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["datasets"]["S1"]["proof"].startswith("CONTENT")
