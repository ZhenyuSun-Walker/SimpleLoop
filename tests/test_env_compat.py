"""The environment variables' former names (simpleloop/_env_compat.py): read for now, with one warning."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

import pytest

from simpleloop import _env_compat
from simpleloop.tuning import bootstrap

OLD, NEW = "SGLANG_LOOP_SMALL_M_GEMM", "SIMPLELOOP_SMALL_M_GEMM"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def caplog_compat(monkeypatch, caplog):
    """Warnings of the bridge, with the process's record of names already warned about emptied."""
    monkeypatch.setattr(_env_compat, "_warned", set())
    caplog.set_level(logging.WARNING, logger=_env_compat.__name__)
    return caplog


def test_old_name_is_read_when_the_new_one_is_unset(caplog_compat):
    env = {OLD: "0", "SGLANG_LOOP_CONV_MIX": "1", "SGLANG_AUTO_NUMA_BIND": "1", "PATH": "/bin"}
    assert _env_compat.bridge(env) == {"SGLANG_LOOP_CONV_MIX": "SIMPLELOOP_CONV_MIX", OLD: NEW}
    assert env[NEW] == "0" and env["SIMPLELOOP_CONV_MIX"] == "1"
    assert env[OLD] == "0"  # kept: a child process running a tree from before the rename still reads it
    assert sorted(env) == sorted([OLD, NEW, "SGLANG_LOOP_CONV_MIX", "SIMPLELOOP_CONV_MIX", "SGLANG_AUTO_NUMA_BIND",
                                  "PATH"])  # SGLang's own variables are not ours
    assert len(caplog_compat.records) == 1 and OLD in caplog_compat.text and NEW in caplog_compat.text


def test_new_name_wins_and_the_warning_comes_once(caplog_compat):
    env = {OLD: "0", NEW: "1"}
    assert _env_compat.bridge(env) == {} and env[NEW] == "1" and not caplog_compat.records
    for _ in range(2):
        _env_compat.bridge({OLD: "0"})
    assert len(caplog_compat.records) == 1


def test_profile_written_before_the_rename_sets_the_new_name(tmp_path, monkeypatch, caplog_compat):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"settings": {"args": {}, "env": {OLD: "0"}}}))
    saved = dict(bootstrap.state())
    bootstrap.state().update(path=None, profile=None, env_applied={}, env_kept={})
    monkeypatch.setenv(bootstrap.PROFILE_ENV, str(path))
    monkeypatch.delenv(NEW, raising=False)
    monkeypatch.delenv(OLD, raising=False)
    try:
        bootstrap.load()
        assert os.environ[NEW] == "0" and OLD not in os.environ
        assert bootstrap.state()["env_applied"] == {NEW: "0"}
        assert OLD in caplog_compat.text and str(path) in caplog_compat.text
    finally:
        os.environ.pop(NEW, None)
        bootstrap.state().update(saved)


def test_import_reads_an_old_name_with_one_warning(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SGLANG_LOOP_", "SIMPLELOOP_"))}
    env["SGLANG_LOOP_CACHE_DIR"] = str(tmp_path / "cache")
    env["PYTHONPATH"] = os.pathsep.join([ROOT] + [p for p in [env.get("PYTHONPATH")] if p])
    code = "import simpleloop.tuning.cache as c; print(c.cache_dir())"
    r = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == str(tmp_path / "cache")
    assert r.stderr.count("SGLANG_LOOP_CACHE_DIR") == 1 and "SIMPLELOOP_CACHE_DIR" in r.stderr
