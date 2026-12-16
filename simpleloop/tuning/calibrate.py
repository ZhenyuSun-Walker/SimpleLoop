"""Measured calibration: one tunable at a time against the defaults, through the engine itself.

For every applicable tunable each candidate is measured in a process of its own
(``tuning.measure``: the repository's benchmark scripts with the candidate's switches). The
defaults run twice at the start, again after every few candidates and at the end, so their
spread over the whole calibration is known. A candidate replaces the default only if its score
beats the pooled defaults by more than ``margin`` and by more than twice that spread. The chosen
values are then measured together against the defaults once more, and a profile is written with
every number that led to it.

Score of a candidate against the default: the weighted mean of log ratios over the workload's
metrics (positive = better), with weights from the objective:

* ``throughput``: prefill tok/s and decode tok/s at the larger batches, offline output tok/s;
* ``latency``: per-token latency at batch 1, first-token and inter-token times of the online load;
* ``balanced``: every metric with the same weight.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time

from simpleloop.tuning.tunables import Tunable, applicable, as_settings

# metric -> (higher is better, weight under throughput / latency / balanced); fixed: per batch size
FIXED_METRICS = {"prefill_tok_s": (True, (1.0, 0.5, 1.0)), "decode_tok_s": (True, (1.0, 1.0, 1.0))}
ONLINE_METRICS = {
    "ttft_p50_ms": (False, (0.0, 1.0, 1.0)), "ttft_p99_ms": (False, (0.0, 1.0, 1.0)),
    "itl_p50_ms": (False, (0.5, 1.0, 1.0)), "itl_p99_ms": (False, (0.0, 1.0, 1.0)),
    "e2e_p50_ms": (False, (1.0, 0.5, 1.0)),
}
OBJECTIVES = ("throughput", "latency", "balanced")


def metrics_of(rows: list[dict], workload: str) -> dict:
    """The benchmark's rows as {metric: value}."""
    out = {}
    if workload == "fixed":
        for r in rows:
            for name in FIXED_METRICS:
                out[f"{name}@{r['batch']}"] = r[name]
    else:
        for r in rows:
            for name in ONLINE_METRICS:
                if name in r:
                    out[name] = r[name]
            if "output_tok_s" in r and r.get("mode") != "online":  # online: set by the arrival rate
                out["output_tok_s"] = r["output_tok_s"]
    return out


def score(candidate: dict, base: dict, objective: str, workload: str) -> float:
    """Weighted mean log ratio of ``candidate`` over ``base`` (positive: the candidate is better)."""
    col = OBJECTIVES.index(objective)
    total = weight_sum = 0.0
    batches = sorted({int(k.split("@")[1]) for k in base if "@" in k})
    for key, value in base.items():
        if key not in candidate or value <= 0 or candidate[key] <= 0:
            continue
        name = key.split("@")[0]
        if name in FIXED_METRICS:
            higher, weights = FIXED_METRICS[name]
            w = weights[col]
            batch = int(key.split("@")[1])
            if name == "decode_tok_s" and len(batches) > 1:  # throughput looks at big batches, latency at batch 1
                if objective == "throughput" and batch == batches[0]:
                    w *= 0.5
                if objective == "latency" and batch != batches[0]:
                    w *= 0.5
        elif name in ONLINE_METRICS:
            higher, weights = ONLINE_METRICS[name]
            w = weights[col]
        elif name == "output_tok_s":
            higher, w = True, (1.0, 0.0, 1.0)[col]
        else:
            continue
        if w == 0:
            continue
        ratio = candidate[key] / value if higher else value / candidate[key]
        total += w * math.log(ratio)
        weight_sum += w
    return total / weight_sum if weight_sum else 0.0


def pooled(default_runs: list[dict]) -> dict:
    """The defaults' runs as one baseline: the geometric mean of each metric."""
    keys = set(default_runs[0]).intersection(*default_runs[1:])
    return {k: math.exp(sum(math.log(r[k]) for r in default_runs) / len(default_runs)) for k in keys if
            all(r[k] > 0 for r in default_runs)}


def spread_of(default_runs: list[dict], objective: str, workload: str) -> float:
    """Run-to-run spread of the score: the largest difference between two runs of the defaults.
    The defaults are measured again through the calibration, because the same configuration
    moves between starts (batch-1 decode by up to 3% on a shared node, with the kernel choices
    unchanged): two runs back to back can agree and still not bound it."""
    return max((abs(score(a, b, objective, workload)) for i, a in enumerate(default_runs) for b in default_runs[i + 1:]),
               default=0.0)


def decide(default_runs: list[dict], candidates: dict, objective: str, workload: str, margin: float) -> dict:
    """Pick among ``candidates`` ({value repr: metrics}) against the defaults' runs.
    Returns {"chosen", "gain", "spread", "scores"}: ``chosen`` is None when the default stays."""
    base = pooled(default_runs)
    spread = spread_of(default_runs, objective, workload)
    scores = {name: score(m, base, objective, workload) for name, m in candidates.items()}
    best = max(scores, key=scores.get) if scores else None
    need = max(margin, 2 * spread)
    chosen = best if best is not None and scores[best] > need else None
    return {"chosen": chosen, "gain": scores.get(best, 0.0) if chosen is not None else 0.0, "spread": spread,
            "scores": scores, "needed": need}


class Runner:
    """Runs measurements as subprocesses (one engine per process) and keeps their rows."""

    def __init__(self, model: str, workloads: dict, log_dir: str, python: str | None = None, timeout: int = 1800):
        self.model, self.workloads, self.log_dir = model, workloads, log_dir
        self.python, self.timeout = python or sys.executable, timeout
        self.runs: list[dict] = []
        os.makedirs(log_dir, exist_ok=True)

    def measure(self, label: str, workload: str, choices: dict) -> dict | None:
        """Metrics of the configuration ``choices`` ({tunable name: value}; the rest at defaults)."""
        settings = as_settings(choices)
        out = tempfile.NamedTemporaryFile(prefix="tune_", suffix=".jsonl", dir=self.log_dir, delete=False).name
        bench = "throughput" if workload == "fixed" else "serving"
        cmd = [self.python, "-m", "simpleloop.tuning.measure", "--bench", bench, "--args", json.dumps(settings["args"]),
               "--out", out]
        for target, value in settings["overrides"].items():
            cmd += ["--set", f"{target}={json.dumps(value)}"]
        cmd += ["--", self.model, *self.workloads[workload]]
        env = {**os.environ, **{k: str(v) for k, v in settings["env"].items()}}
        env.pop("SIMPLELOOP_TUNING_PROFILE", None)  # measure candidates against the plain defaults
        log = os.path.join(self.log_dir, f"{len(self.runs):03d}_{label}.log")
        t0 = time.time()
        with open(log, "w") as f:
            try:
                rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=self.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        rows = []
        if rc == 0 and os.path.getsize(out):
            with open(out) as f:
                rows = [json.loads(line) for line in f if line.strip()]
        os.unlink(out)
        metrics = metrics_of(rows, workload) if rows else None
        self.runs.append({"label": label, "workload": workload, "choices": choices, "seconds": round(time.time() - t0, 1),
                          "returncode": rc, "metrics": metrics, "log": log})
        state = "failed" if metrics is None else " ".join(f"{k}={v:.4g}" for k, v in sorted(metrics.items()))
        print(f"  run {len(self.runs) - 1:3d} {label:44s} {self.runs[-1]['seconds']:6.0f}s  {state}", flush=True)
        return metrics


def calibrate(runner: Runner, env: dict, fam: str | None, objective: str = "balanced", margin: float = 0.02,
              only: list[str] | None = None, confirm: bool = True, default_every: int = 4) -> dict:
    """Coordinate search from the defaults. The defaults run twice first, again after every
    ``default_every`` candidate runs and once at the end; every candidate is then judged against
    all of them. Returns {"choices": [...], "settings": {...}, "confirm": {...}}."""
    choices, picked = [], {}
    for workload in runner.workloads:
        tunables: list[Tunable] = applicable(env, fam, workload, only)
        if not tunables:
            continue
        defaults = [runner.measure(f"{workload}:default#{i}", workload, {}) for i in (1, 2)]
        defaults = [d for d in defaults if d is not None]
        if not defaults:
            raise RuntimeError(f"the default configuration failed on workload {workload!r}: see {runner.log_dir}")
        measured: dict[str, dict] = {}
        since = 0
        for t in tunables:
            values = t.candidates(env, fam)
            measured[t.name] = {}
            for value in values[1:]:
                m = runner.measure(f"{workload}:{t.name}={value}", workload, {t.name: value})
                if m is not None:
                    measured[t.name][json.dumps(value)] = m
                since += 1
                if default_every and since >= default_every:
                    d = runner.measure(f"{workload}:default#{len(defaults) + 1}", workload, {})
                    defaults += [d] if d is not None else []
                    since = 0
        if default_every and since:
            d = runner.measure(f"{workload}:default#{len(defaults) + 1}", workload, {})
            defaults += [d] if d is not None else []
        for t in tunables:
            values = t.candidates(env, fam)
            d = decide(defaults, measured[t.name], objective, workload, margin)
            chosen = json.loads(d["chosen"]) if d["chosen"] is not None else values[0]
            if d["chosen"] is not None:
                picked[t.name] = chosen
            choices.append({"tunable": t.name, "kind": t.kind, "target": t.target, "default": values[0], "chosen": chosen,
                            "gain": round(d["gain"], 4), "spread": round(d["spread"], 4), "needed": round(d["needed"], 4),
                            "scores": {k: round(v, 4) for k, v in d["scores"].items()}, "workload": workload,
                            "needs_hook": t.needs_hook, "decided_by": t.decided_by, "default_runs": len(defaults)})
            state = f"-> {chosen!r} (+{100 * d['gain']:.1f}%)" if d["chosen"] is not None else "default stays"
            print(f"  {t.name}: scores " + ", ".join(f"{k}: {100 * v:+.1f}%" for k, v in d["scores"].items())
                  + f"; spread {100 * d['spread']:.1f}% over {len(defaults)} default runs  {state}", flush=True)
    result = {"choices": choices, "picked": picked, "confirm": None}
    if confirm and picked:
        result["confirm"] = {}
        for workload in runner.workloads:
            mine = {n: v for n, v in picked.items() if any(c["tunable"] == n and c["workload"] == workload for c in choices)}
            if not mine:
                continue
            a = runner.measure(f"{workload}:default#confirm", workload, {})
            b = runner.measure(f"{workload}:tuned#confirm", workload, mine)
            if a is not None and b is not None:
                result["confirm"][workload] = {"gain": round(score(b, a, objective, workload), 4), "default": a, "tuned": b}
                print(f"  confirm {workload}: tuned against default {100 * result['confirm'][workload]['gain']:+.1f}%", flush=True)
    # a profile carries only what a start-up can apply: arguments and environment switches
    servable = {n: v for n, v in picked.items() if not next(c for c in choices if c["tunable"] == n)["needs_hook"]}
    result["settings"] = {k: v for k, v in as_settings(servable).items() if k != "overrides"}
    result["needs_hook"] = {n: v for n, v in picked.items() if n not in servable}
    return result
