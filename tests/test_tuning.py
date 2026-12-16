"""Tuning profiles and calibration (simpleloop/tuning, scripts/autotune.py), on the CPU.

What is checked: a profile's environment switches are exported before the kernels are imported and
its server arguments fill only what the caller left unset; a profile for another machine or model
is refused; the registry offers each tunable only where its switch exists and is exact; the
decision rule keeps a default unless a candidate beats it by the margin and twice the spread; the
measurement worker runs the repository's benchmark with a candidate's settings.
"""

import json
import os
import subprocess
import sys

import pytest

from conftest import ouro_config
from simpleloop import Engine
from simpleloop.tuning import bootstrap
from simpleloop.tuning import calibrate as cal
from simpleloop.tuning.probe import family, machine_key, model_signature, probe
from simpleloop.tuning.profile import apply_overrides, save
from simpleloop.tuning.tunables import REGISTRY, applicable, as_settings
from simpleloop.utils.hf_config import HFConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H200 = {"gpu": {"capability": [9, 0], "sms": 132}, "libs": {"has_trtllm_gen": False, "fa3": False, "fa4": False}}
B200 = {"gpu": {"capability": [10, 0], "sms": 148}, "libs": {"has_trtllm_gen": True, "fa3": False, "fa4": False}}


@pytest.fixture
def fresh_bootstrap(monkeypatch):
    saved = dict(bootstrap.state())
    bootstrap.state().update(path=None, profile=None, env_applied={}, env_kept={})
    yield monkeypatch
    bootstrap.state().update(saved)


def _engine(**kw):
    base = dict(model_path="dummy", load_format="dummy", skip_tokenizer_init=True, device="cpu", dtype="float32",
                max_total_tokens=2048, max_running_requests=8)
    return Engine(hf_config=HFConfig(ouro_config()), **{**base, **kw})


def _profile(tmp_path, key=None, args=None, env=None):
    key = key or machine_key(probe(), model_signature("dummy"))
    path = tmp_path / "profile.json"
    save(str(path), {"key": key, "machine": probe(), "objective": "balanced",
                     "settings": {"args": args or {}, "env": env or {}}})
    return str(path)


def test_profile_environment_is_exported_and_the_users_wins(tmp_path, fresh_bootstrap):
    path = _profile(tmp_path, env={"SIMPLELOOP_SMALL_M_GEMM": "0", "SIMPLELOOP_CONV_MIX": "0"})
    fresh_bootstrap.setenv(bootstrap.PROFILE_ENV, path)
    fresh_bootstrap.setenv("SIMPLELOOP_CONV_MIX", "1")  # the user's own setting
    fresh_bootstrap.delenv("SIMPLELOOP_SMALL_M_GEMM", raising=False)
    try:
        assert bootstrap.load()["settings"]["env"]["SIMPLELOOP_SMALL_M_GEMM"] == "0"
        assert os.environ["SIMPLELOOP_SMALL_M_GEMM"] == "0" and os.environ["SIMPLELOOP_CONV_MIX"] == "1"
        assert bootstrap.state()["env_applied"] == {"SIMPLELOOP_SMALL_M_GEMM": "0"}
        assert bootstrap.state()["env_kept"] == {"SIMPLELOOP_CONV_MIX": "1"}
    finally:
        os.environ.pop("SIMPLELOOP_SMALL_M_GEMM", None)


def test_unreadable_profile_is_an_error(tmp_path, fresh_bootstrap):
    fresh_bootstrap.setenv(bootstrap.PROFILE_ENV, str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="cannot read the tuning profile"):
        bootstrap.load()


def test_engine_fills_unset_arguments_and_explicit_ones_win(tmp_path, fresh_bootstrap):
    path = _profile(tmp_path, args={"prefill_interleave_waiting": 2, "chunked_prefill_size": 4096})
    fresh_bootstrap.setenv(bootstrap.PROFILE_ENV, path)
    eng = _engine(chunked_prefill_size=1024)  # given by the caller: stays
    assert eng.args.prefill_interleave_waiting == 2 and eng.args.chunked_prefill_size == 1024
    assert eng.tuning["args_applied"] == {"prefill_interleave_waiting": 2}
    assert eng.tuning["args_kept"] == {"chunked_prefill_size": 1024}
    out = eng.generate(input_ids=[[5, 6, 7, 8]], sampling_params={"max_new_tokens": 4, "temperature": 0.0})
    assert len(out[0]["output_ids"]) == 4
    fresh_bootstrap.delenv(bootstrap.PROFILE_ENV)
    plain = _engine()
    assert plain.args.prefill_interleave_waiting == 4 and plain.tuning["profile"] is None


def test_profile_of_another_machine_is_refused(tmp_path, fresh_bootstrap):
    path = _profile(tmp_path, key="0123456789abcdef", args={"prefill_interleave_waiting": 2})
    fresh_bootstrap.setenv(bootstrap.PROFILE_ENV, path)
    with pytest.raises(RuntimeError, match="calibrated for another machine"):
        _engine()


def test_key_changes_with_gpu_driver_and_model():
    env = {"engine": "0.0.1", "torch": "2", "libs": {}, "gpu": {"name": "NVIDIA H200", "capability": [9, 0], "sms": 132,
                                                                 "memory_gib": 140.4, "driver": "595.91"}}
    key = machine_key(env, {"config_sha": "a"})
    assert key == machine_key(json.loads(json.dumps(env)), {"config_sha": "a"})
    assert key != machine_key(env, {"config_sha": "b"})
    for field, value in (("name", "NVIDIA H20"), ("driver", "600.1"), ("sms", 66), ("mps_thread_percentage", "25")):
        assert key != machine_key({**env, "gpu": {**env["gpu"], field: value}}, {"config_sha": "a"}), field


def test_registry_offers_a_tunable_only_where_its_switch_exists_and_is_exact():
    names = lambda env, fam, wl=None: {t.name for t in applicable(env, fam, wl)}  # noqa: E731
    assert {"pdl_preload", "trtllm_moe", "fused_route", "bias_prefetch"} <= names(B200, "inkling")
    assert not {"pdl_preload", "trtllm_moe", "fused_route", "bias_prefetch"} & names(H200, "inkling")
    assert {"hopper_nib4", "hopper_pack4", "hopper_c8"} <= names(H200, "inkling")
    assert not {"hopper_nib4", "hopper_c8"} & names(B200, "inkling")
    assert "sandwich_norm" in names(B200, "ouro") and "sandwich_norm" not in names(B200, "dory")
    assert "page_size" in names(B200, "dory") and "page_size" not in names(H200, "dory")
    assert "prefill_side_stream" in names(H200, "nanbeige", "online") and "prefill_side_stream" not in names(H200, "inkling")
    assert names(H200, None) == set() and names({"gpu": None, "libs": {}}, "ouro") == set()
    by = {t.name: t for t in REGISTRY}
    assert by["attention_backend"].candidates(B200, "dory") == ["trtllm", "flashinfer"]
    assert by["attention_backend"].candidates(H200, "dory") == ["flashinfer"]
    # the default comes first: the side stream is on by default from capability 10.0
    assert by["prefill_side_stream"].candidates(B200, "dory")[0] is True
    assert by["prefill_side_stream"].candidates(H200, "dory")[0] is False
    with pytest.raises(ValueError, match="unknown tunables"):
        applicable(B200, "ouro", only=["no_such"])
    s = as_settings({"page_size": 32, "small_m_gemm": "0", "sandwich_norm_max_rows": 64})
    assert s == {"args": {"page_size": 32}, "env": {"SIMPLELOOP_SMALL_M_GEMM": "0"},
                 "overrides": {"simpleloop.layers.basic:SANDWICH_MAX_ROWS": 64}}


def test_family_names_follow_the_model_registry():
    assert family("OuroForCausalLM") == "ouro" and family("IQuestLoopCoderForCausalLM") == "iquest"
    assert family("Inkling2LoopForConditionalGeneration") == "inkling" and family("Unknown") is None and family(None) is None


def test_a_default_stays_unless_beaten_by_the_margin_and_twice_the_spread():
    base = {"decode_tok_s@1": 200.0, "decode_tok_s@16": 2000.0, "prefill_tok_s@1": 40000.0, "prefill_tok_s@16": 50000.0}
    noisy = {k: v * 1.01 for k, v in base.items()}  # the default's second run: 1% spread
    better = {k: v * 1.06 for k, v in base.items()}
    slightly = {k: v * 1.015 for k, v in base.items()}
    d = cal.decide([base, noisy], {"a": better, "b": slightly}, "balanced", "fixed", margin=0.02)
    assert d["chosen"] == "a" and 0.05 < d["gain"] < 0.06 and abs(d["spread"] - 0.00995) < 1e-4
    # a third run of the defaults that landed elsewhere widens the spread: the same candidate no longer passes
    drifted = {k: v * 1.035 for k, v in base.items()}
    d3 = cal.decide([base, noisy, drifted], {"a": better}, "balanced", "fixed", margin=0.02)
    assert d3["chosen"] is None and abs(d3["spread"] - 0.0344) < 1e-3
    assert cal.decide([base, noisy], {"b": slightly}, "balanced", "fixed", 0.02)["chosen"] is None
    wide = {k: v * 1.05 for k, v in base.items()}  # 5% spread: a 6% gain is no longer enough
    assert cal.decide([base, wide], {"a": better}, "balanced", "fixed", 0.02)["chosen"] is None
    # objectives weigh metrics differently: faster at batch 1, slower at batch 16
    lat = {**base, "decode_tok_s@1": 230.0, "decode_tok_s@16": 1800.0}
    assert cal.score(lat, base, "latency", "fixed") > 0 > cal.score(lat, base, "throughput", "fixed")
    online = {"ttft_p50_ms": 40.0, "ttft_p99_ms": 150.0, "itl_p50_ms": 10.0, "itl_p99_ms": 40.0, "e2e_p50_ms": 4000.0}
    tails = {**online, "ttft_p99_ms": 100.0, "itl_p99_ms": 30.0, "itl_p50_ms": 10.4, "e2e_p50_ms": 4100.0}
    assert cal.score(tails, online, "latency", "online") > 0 > cal.score(tails, online, "throughput", "online")


class _FakeRunner(cal.Runner):
    """Metrics as a function of the choices: page 32 is 8% faster, the GEMM switch off 10% slower,
    64 norm rows 5% faster, everything else within the 0.5% noise."""

    def __init__(self):
        self.workloads, self.runs, self.log_dir, self.n = {"fixed": []}, [], "", 0

    def measure(self, label, workload, choices):
        self.n += 1
        f = 1.0 + 0.005 * (self.n % 2)
        f *= 1.08 if choices.get("page_size") == 32 else 1.0
        f *= 0.90 if choices.get("small_m_gemm") == "0" else 1.0
        f *= 1.05 if choices.get("sandwich_norm_max_rows") == 64 else 1.0
        self.runs.append({"label": label, "choices": choices})
        return {"decode_tok_s@1": 200.0 * f, "decode_tok_s@16": 2000.0 * f, "prefill_tok_s@1": 40000.0 * f}


def test_calibration_picks_measured_winners_and_reports_what_needs_a_hook():
    r = _FakeRunner()
    out = cal.calibrate(r, B200, "ouro", only=["page_size", "small_m_gemm", "sandwich_norm_max_rows", "prefill_graph"])
    assert out["picked"] == {"page_size": 32, "sandwich_norm_max_rows": 64}
    # a profile carries what a start-up can apply; the constant without a switch is reported apart
    assert out["settings"] == {"args": {"page_size": 32}, "env": {}} and out["needs_hook"] == {"sandwich_norm_max_rows": 64}
    by = {c["tunable"]: c for c in out["choices"]}
    assert by["small_m_gemm"]["chosen"] == "1" and by["small_m_gemm"]["scores"]['"0"'] < -0.09
    assert by["prefill_graph"]["chosen"] is False
    assert 0.11 < out["confirm"]["fixed"]["gain"] < 0.14  # both winners together, measured once more
    labels = [x["label"] for x in r.runs]
    assert labels[:2] == ["fixed:default#1", "fixed:default#2"]
    # the defaults run again after every four candidates and at the end, then the confirmation pair
    assert [i for i, x in enumerate(labels) if x.startswith("fixed:default#") and "confirm" not in x] == [0, 1, 6, 11]
    assert by["page_size"]["default_runs"] == 4 and labels[-2:] == ["fixed:default#confirm", "fixed:tuned#confirm"]


def test_overrides_set_module_constants_and_reject_unknown_ones():
    import simpleloop.layers.basic as basic

    old = basic.SANDWICH_MAX_ROWS
    try:
        assert apply_overrides({"simpleloop.layers.basic:SANDWICH_MAX_ROWS": 64}) and basic.SANDWICH_MAX_ROWS == 64
        with pytest.raises(AttributeError):
            apply_overrides({"simpleloop.layers.basic:NO_SUCH": 1})
    finally:
        basic.SANDWICH_MAX_ROWS = old


def test_measure_worker_runs_the_benchmark_with_a_candidates_settings(tmp_path):
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(ouro_config()))
    out = tmp_path / "rows.jsonl"
    args = {"load_format": "dummy", "device": "cpu", "dtype": "float32", "max_total_tokens": 4096, "chunked_prefill_size": 64}
    cmd = [sys.executable, "-m", "simpleloop.tuning.measure", "--bench", "throughput", "--args", json.dumps(args),
           "--set", "simpleloop.layers.basic:SANDWICH_MAX_ROWS=8", "--out", str(out), "--", str(model),
           "--batch-sizes", "1,2", "--input-len", "48", "--output-len", "4"]
    env = {**os.environ, "PYTHONPATH": ROOT, "SIMPLELOOP_SANDWICH_NORM": "0"}
    env.pop(bootstrap.PROFILE_ENV, None)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env, cwd=ROOT)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "'chunked_prefill_size': 64" in res.stdout and "SANDWICH_MAX_ROWS': 8" in res.stdout
    assert "SIMPLELOOP_SANDWICH_NORM': '0'" in res.stdout
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["batch"] for r in rows] == [1, 2]
    m = cal.metrics_of(rows, "fixed")
    assert set(m) == {"prefill_tok_s@1", "decode_tok_s@1", "prefill_tok_s@2", "decode_tok_s@2"} and min(m.values()) > 0
