"""The settings search: which machine-dependent settings serve one model best on this machine, for a goal.

``python -m simpleloop.profile MODEL --goal throughput|latency|balanced [--thorough]`` runs it. Everything
is measured through the engine (``tuning/trial.py``: the scheduler stepping real requests, as the HTTP
server does); proxies (bare forwards, a prefill beside decode graphs) did not predict the engine in rounds
3 and 4. The search is a sequence of *stages*, each one engine process:

1. ``default``: an engine as a plain start makes it. Its baseline runs come first, after every two
   variants and last (their spread is the noise a choice must beat); in between, *variants*: the
   scheduler arguments that switch inside one engine (queue rules, the side stream's and mixed steps'
   bounds, the tokens per prefill forward, the refill gate, a running bound the KV pool fits).
2. ``bound`` (throughput, balanced): where the KV pool holds more requests of the workload than the
   bound of 256, an engine with graphs for a larger bound, its runs at 256 and above alternating.
3. ``memory``: where the chosen bound is limited by KV, a larger memory fraction.
4. ``layout`` (latency, balanced): the other prefill layout (the side stream where mixed steps are the
   rule, mixed steps where the side stream is), with its queue-rule variants.
5. ``backend`` (thorough, on a machine the rules were not validated on): the other attention backend.
6. With several GPUs: tensor parallelism and the layer split over them, each a stage of its own.

The hardware profile (``tuning/hardware.py``) prunes and orders them: on a machine that counts as a
B200 or an H200 (the rules were measured there) the quick mode leaves out what the rules settled with
a margin (the prefill layout, B200's 16384-token chunks, the attention backend); the online load's
rate is set from the capacity the default engine measures (60%); running bounds come from the KV
pool's size; tensor parallelism needs peer access.

A choice is taken from a stage when its score against that stage's baseline beats ``MARGIN`` and twice
the baseline's spread. The choices together are then **confirmed**: engines with the defaults and
with the choices, in fresh processes, alternating (quick once, thorough twice). Only a confirmed gain
changes a setting; otherwise every setting keeps its rule's value. The record (``tuning/tuned.py``)
holds the confirmed changes (with the settings they depend on) and the numbers behind every setting
measured; what the search kept is left to its rule, or to an older ``scripts/measure_settings.py``
measurement, which the trial engines see too (only earlier searches' records are off in them).
Arguments given with ``--set`` (``engine_args``) are held fixed: no stage or variant changes them,
and the record applies only to engines started with the same values.

Scores are mean log ratios (positive: better than the baseline): ``throughput`` the offline
backlog's output tokens per second; ``latency`` the online load's TTFT p50 / p90, ITL p50 / p99 and
end-to-end p50, equally weighted; ``balanced`` the mean of the two.

Resumable: each stage's results are kept in a journal in the work directory as they come; a search
started again with the same arguments goes on from the first run not made. The journal records what its
measurements depend on beyond the arguments (``Search._ident``): the model's files (its config and tokenizer
files by content, its weight files by name and size), the prompts file's content, and the GPU, driver, libraries
and engine build the trials ran on. A journal that differs in any of them is another search's: the search starts
afresh rather than keep its numbers as this model's or this machine's.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time

GOALS = ("throughput", "latency", "balanced")
MARGIN = {"throughput": 0.01, "latency": 0.02, "balanced": 0.015}
LAT_METRICS = ("ttft_p50_ms", "ttft_p90_ms", "itl_p50_ms", "itl_p99_ms", "e2e_p50_ms")
JOURNAL_VERSION = 2  # (2: the journal's identity holds the files' contents and the machine)
MODES = {
    # online seconds, offline requests per running-bound unit, rounds per stage, confirmation rounds
    # online seconds, offline backlog (requests), rounds per stage, confirmation rounds, knobs and values per knob
    "quick": {"online_s": 15.0, "offline_n": 768, "rounds": 1, "confirm": 1, "variants": 3, "alts": 1},
    "thorough": {"online_s": 20.0, "offline_n": 1024, "rounds": 2, "confirm": 2, "variants": 99, "alts": 9},
}
RATE_FRACTION = 0.6  # the online load's rate, as a share of the default engine's measured capacity
# memory fraction: at most this much, leaving at least HEADROOM_GIB free at the default engine's peak, plus what
# the larger KV pool takes (measured: a B200 at 0.92 with graphs to 512 ran out of memory in a 16384-token prefill)
MEM_FRACTION_MAX = 0.95
HEADROOM_GIB = 4.0


# ------------------------------------------------------------------------ scores
def _geo(rows: list[dict]) -> dict:
    keys = set(rows[0]).intersection(*rows[1:]) if rows else set()
    return {k: math.exp(statistics.fmean(math.log(r[k]) for r in rows)) for k in keys
            if all(isinstance(r[k], (int, float)) and r[k] > 0 for r in rows)}


def score(cand: dict, base: dict, goal: str) -> float:
    """``cand`` against ``base`` ({"offline": metrics, "online": metrics}; a workload a candidate was not
    measured on counts as equal). Positive: the candidate is better."""
    parts = []
    if goal in ("throughput", "balanced"):
        c, b = cand.get("offline"), base.get("offline")
        parts.append(math.log(c["output_tok_s"] / b["output_tok_s"]) if c and b else 0.0)
    if goal in ("latency", "balanced"):
        c, b = cand.get("online"), base.get("online")
        if c and b:
            logs = [math.log(b[m] / c[m]) for m in LAT_METRICS if b.get(m, 0) > 0 and c.get(m, 0) > 0]
            parts.append(statistics.fmean(logs) if logs else 0.0)
        else:
            parts.append(0.0)
    return statistics.fmean(parts) if parts else 0.0


def pooled(points: list[dict]) -> dict:
    """Runs of one configuration ({workload: metrics} each) as one point: the geometric mean per metric."""
    out = {}
    for wl in {k for p in points for k in p}:
        rows = [p[wl] for p in points if wl in p]
        out[wl] = _geo(rows)
    return out


def spread(points: list[dict], goal: str) -> float:
    """The largest score between two runs of one configuration (the noise a choice must beat)."""
    return max((abs(score(a, b, goal)) for i, a in enumerate(points) for b in points[i + 1:]), default=0.0)


def _positive(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def missing_metrics(cand: list[dict], base: list[dict], goal: str) -> list[str]:
    """What the measured points of a confirmation ({workload: metrics} each; the chosen engine's and the default's)
    lack of the goal's score: every point needs the offline output rate and online latencies, and both sides the
    same latencies. ``score`` counts a workload not measured as no change, which suits screening variants, not the
    decision that changes a setting: a workload that failed may be the one the change breaks."""
    lack = []
    for who, points in (("chosen", cand), ("default", base)):
        if not points:
            lack.append(f"{who}: no runs")
        for p in points:
            if goal in ("throughput", "balanced") and not _positive((p.get("offline") or {}).get("output_tok_s")):
                lack.append(f"{who}: offline output_tok_s")
            if goal in ("latency", "balanced") and not any(_positive((p.get("online") or {}).get(m)) for m in LAT_METRICS):
                lack.append(f"{who}: online latencies")
    if goal in ("latency", "balanced") and not lack:
        have = [{m for m in LAT_METRICS if _positive(pooled(pts).get("online", {}).get(m))} for pts in (cand, base)]
        if have[0] != have[1]:
            lack.append(f"online {', '.join(sorted(have[0] ^ have[1]))} on one side only")
    return sorted(set(lack))


def describe_change(cand: dict, base: dict, goal: str) -> str:
    """The metrics behind a score, e.g. ``output 10520 vs 10380 tok/s`` / ``TTFT p50 15.1 vs 16.0 ms``."""
    out = []
    if goal in ("throughput", "balanced") and cand.get("offline") and base.get("offline"):
        out.append(f"output {cand['offline']['output_tok_s']:.0f} vs {base['offline']['output_tok_s']:.0f} tok/s")
    if goal in ("latency", "balanced") and cand.get("online") and base.get("online"):
        c, b = cand["online"], base["online"]
        out.append(", ".join(f"{m.replace('_ms', '').replace('_', ' ').upper().replace('E2E', 'e2e')} "
                             f"{c[m]:.1f} vs {b[m]:.1f} ms" for m in LAT_METRICS if m in c and m in b))
    return "; ".join(out)


# ------------------------------------------------------------------- knobs
def _alts_interleave(b):
    return [2, 8] if b == 4 else [4, 1] if b == 2 else [max(0, b // 2), b * 2]


RUNTIME_KNOBS = {
    # per prefill layout: (setting, workload, alternatives to the engine's value, most promising first)
    "side": [("prefill_side_max_running", "online", lambda b: [64, 16] if b == 32 else [b * 2, max(1, b // 2)]),
             ("prefill_interleave_waiting", "online", _alts_interleave),
             ("prefill_drain_tokens", "online", lambda b: [8192, 2048] if b == 4096 else [4096, 8192]),
             ("prefill_side_gate", "online", lambda b: [3.0, 0.75])],
    "mixed": [("prefill_mixed_max_running", "online", lambda b: [64, 16] if b == 32 else [b * 2, max(1, b // 2)]),
              ("prefill_mixed_burst", "online", lambda b: [0, 3] if b == 2 else [2, 3]),
              ("prefill_interleave_waiting", "online", _alts_interleave),
              ("prefill_mixed_tokens", "online", lambda b: [0, 512] if b == 896 else [896, 512]),
              ("prefill_drain_tokens", "online", lambda b: [8192, 2048] if b == 4096 else [4096, 8192])],
    "slots": [("prefill_interleave_waiting", "online", _alts_interleave),
              ("prefill_drain_tokens", "online", lambda b: [8192, 2048] if b == 4096 else [4096, 8192])],
}
# H200's queue rules (compute capability 9) and the others', to try with the layout they were set for
QUEUE_RULES = {9: {"prefill_interleave_waiting": 2, "prefill_drain_tokens": 4096, "prefill_mixed_burst": 2,
                   "prefill_mixed_tokens": 896},
               0: {"prefill_interleave_waiting": 4, "prefill_drain_tokens": 4096, "prefill_mixed_burst": 0,
                   "prefill_mixed_tokens": 0}}
LAYOUTS = {"side": {"prefill_side_stream": True, "prefill_mixed_step": False},
           "mixed": {"prefill_side_stream": False, "prefill_mixed_step": True},
           "slots": {"prefill_side_stream": False, "prefill_mixed_step": False}}


def layout_of(facts: dict) -> str:
    return "side" if facts.get("side_stream") else "mixed" if facts.get("mixed_steps") else "slots"


def plan_runs(workloads: list[str], variants: list, rounds: int) -> list[tuple[str, str, str, dict]]:
    """A stage's runs, (id, label, workload, scheduler arguments): per round the baseline on every workload,
    then the variants with the baseline again after every two, and the baseline once more at the end. Ids
    are stable, so a resumed stage skips what it measured."""
    plan = []
    mine = [tuple(v) for v in variants if v[1] in workloads]
    for r in range(rounds):
        for wl in workloads:
            plan.append((f"base:{wl}:{r}", "base", wl, {}))
        for i, (label, wl, var) in enumerate(mine):
            plan.append((f"{label}:{wl}:{r}", label, wl, dict(var)))
            if i % 2 == 1 and i + 1 < len(mine):
                plan.append((f"base:{wl}:{r}.{i}", "base", wl, {}))
    for wl in workloads:
        plan.append((f"base:{wl}:end", "base", wl, {}))
    return plan


def knob_variants(layout: str, cap: int, n_knobs: int, n_alts: int) -> list[tuple[str, str, dict]]:
    """The queue knobs of a prefill layout as variants, from the rule's values on this compute capability."""
    base = {**QUEUE_RULES[9 if cap == 9 else 0], "prefill_side_max_running": 32, "prefill_mixed_max_running": 32,
            "prefill_side_gate": 1.5}
    out = []
    for setting, wl, alts in RUNTIME_KNOBS[layout][:n_knobs]:
        for alt in alts(base[setting])[:n_alts]:
            out.append((f"{setting}={alt}", wl, {setting: alt}))
    return out


# ------------------------------------------------------------------- the search
class Search:
    def __init__(self, model: str, goal: str = "balanced", mode: str = "quick", hw: dict | None = None,
                 engine_args: dict | None = None, gpus: int = 1, input_len: int = 1024, output_len: int = 256,
                 range_ratio: float = 1.0, rate: float | None = None, prompts_file: str | None = None,
                 work_dir: str | None = None, python: str | None = None, log=print, store: bool = True,
                 trial_timeout: float = 1800.0):
        assert goal in GOALS and mode in MODES, (goal, mode)
        self.model, self.goal, self.mode, self.hw = model, goal, mode, hw or {}
        self.p = MODES[mode]
        self.engine_args = dict(engine_args or {})
        self.gpus = gpus
        self.input_len, self.output_len, self.range_ratio = input_len, output_len, range_ratio
        self.rate, self.prompts_file = rate, prompts_file
        self.python = python or sys.executable
        self.log, self.store_result, self.trial_timeout = log, store, trial_timeout
        self.validated = ((self.hw.get("compare") or {}).get("validated_as"))
        self.work_dir = work_dir or self._default_work_dir()
        os.makedirs(self.work_dir, exist_ok=True)
        self.jpath = os.path.join(self.work_dir, "journal.json")
        self.j = self._load_journal()

    # --------------------------------------------------------------- journal
    def _ident(self) -> dict:
        """What the journal's measurements belong to: the arguments, and what they depend on beyond the paths
        (the model's and the prompts file's contents, the machine and build of the trials)."""
        if getattr(self, "_identity", None) is None:
            self._identity = {
                "version": JOURNAL_VERSION, "model": os.path.abspath(self.model), "goal": self.goal, "mode": self.mode,
                "engine_args": self.engine_args, "gpus": self.gpus, "input_len": self.input_len,
                "output_len": self.output_len, "range_ratio": self.range_ratio, "rate": self.rate,
                "prompts_file": self.prompts_file, "model_files": model_fingerprint(self.model),
                "prompts_digest": file_digest(self.prompts_file), "machine": self._machine()}
        return self._identity

    def _machine(self) -> dict | None:
        """The identity the result is kept under (``config/settings.measured_file``: the trials' home GPU, its
        driver, the libraries and the engine's source); None without CUDA."""
        import torch

        if not torch.cuda.is_available():
            return None
        from types import SimpleNamespace

        from simpleloop.config.server_args import ServerArgs
        from simpleloop.tuning import cache, tuned

        fields = ServerArgs.__dataclass_fields__
        args = SimpleNamespace(**{k: self.engine_args.get(k, fields[k].default)
                                  for k in ("device", "tp_size", "tp_devices", "device_map")})
        index = tuned._device_index(args)
        if index is None:
            return None
        return {**cache.device_identity(index), **cache.library_versions(), "engine": cache.engine_digest()}

    def _default_work_dir(self) -> str:
        from simpleloop.tuning import cache

        root = cache.cache_dir()
        name = f"{os.path.basename(os.path.abspath(self.model))}-{self.goal}-{self.mode}-{cache.digest(self._ident())}"
        if root is None:  # (no cache: a fixed place, so a search started again resumes, and runs do not pile up)
            return os.path.join(tempfile.gettempdir(), "simpleloop-search", name)
        try:
            from simpleloop.config.settings import measured_file

            f = measured_file(0)  # (the machine and build: a search on another one starts afresh)
            name += f"-{f.key}" if f is not None else ""
        except Exception:  # noqa: BLE001
            pass
        return os.path.join(root, "search", name)

    def _load_journal(self) -> dict:
        ident = self._ident()
        try:
            with open(self.jpath) as f:
                j = json.load(f)
            if j.get("ident") == ident:
                return j
            old = j.get("ident") if isinstance(j.get("ident"), dict) else {}
            differ = sorted(k for k in set(old) | set(ident) if old.get(k) != ident.get(k))
            self.log(f"   the journal in {self.work_dir} is another search's ({', '.join(differ)} differ): "
                     "starting afresh")
        except (OSError, ValueError):
            pass
        return {"ident": ident, "stages": {}, "seconds": 0.0, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _save(self) -> None:
        tmp = self.jpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.j, f, indent=1)
        os.replace(tmp, self.jpath)

    # --------------------------------------------------------------- workloads
    def _bound(self) -> int:
        return int(self.engine_args.get("max_running_requests", 256))

    def _offline_n(self) -> int:
        """The backlog: a few times the running bound (larger bounds are tried up to two thirds of it)."""
        return max(self.p["offline_n"], 3 * self._bound())

    def workloads(self) -> dict:
        """The goal's workloads; the online rate and count are resolved by the first stage (``auto``)."""
        out = {}
        common = {"input_len": self.input_len, "output_len": self.output_len, "range_ratio": self.range_ratio,
                  "prompts_file": self.prompts_file, "stop_at_eos": bool(self.prompts_file)}
        if self.goal in ("throughput", "balanced"):
            out["offline"] = {"kind": "offline", "num_prompts": self._offline_n(), **common}
        if self.goal in ("latency", "balanced"):
            resolved = self.j.get("online")
            if resolved:
                out["online"] = resolved
            else:
                out["online"] = {"kind": "online", **common,
                                 "rate": self.rate if self.rate else f"auto:{RATE_FRACTION}",
                                 "num_prompts": f"auto:{self.p['online_s']}"}
        return out

    # --------------------------------------------------------------- stages
    def stage(self, name: str, engine: dict, variants, env: dict | None = None, rounds: int | None = None) -> dict | None:
        """Run (or resume) one stage: an engine with ``engine`` arguments, its baseline and ``variants``
        ((label, workload, scheduler arguments); or a dict of such lists by prefill layout, the engine's own
        taken) alternating (``plan_runs``). Returns the stage's journal entry, or None when its engine could
        not be started."""
        rounds = rounds or self.p["rounds"]
        wls = self.workloads()
        fixed = [k for k in engine if k in self.engine_args and engine[k] != self.engine_args[k]]
        if fixed:  # (the caller fixed these with --set: never changed by a stage)
            self.log(f"-- stage {name}: skipped, {', '.join(fixed)} fixed by the caller")
            return None
        variants = self._unfixed(variants)
        st = self.j["stages"].setdefault(name, {"engine": engine, "env": env or {}, "runs": {}, "skipped": {},
                                                "labels": {}, "seconds": 0.0})
        if st.get("failed"):
            return None
        if st.get("complete"):
            return st
        key = "layout_variants" if isinstance(variants, dict) else "variants"
        spec = {"model": self.model, "engine": {"skip_tokenizer_init": True, **engine, **self.engine_args},
                "workloads": wls, "warmup_prompts": 64, key: variants, "rounds": rounds,
                "done": sorted(set(st["runs"]) | set(st["skipped"])), "out": os.path.join(self.work_dir, f"{name}.jsonl")}
        path = os.path.join(self.work_dir, f"{name}.spec.json")
        with open(path, "w") as f:
            json.dump(spec, f, indent=1)
        done = len(spec["done"])
        self.log(f"-- stage {name}: engine {engine or 'defaults'}" + (f" (resumed, {done} runs kept)" if done else ""))
        t = time.time()
        lines = self._run_trial(path, spec["out"], name, env or {})
        st["seconds"] += time.time() - t
        self.j["seconds"] += time.time() - t
        for ln in lines:
            if ln["type"] == "engine":
                st["facts"] = {k: v for k, v in ln.items() if k != "type"}
            elif ln["type"] == "resolved":
                if "online" in ln["workloads"] and not self.j.get("online"):
                    self.j["online"] = ln["workloads"]["online"]
                    self.j["capacity_rps"] = ln["workloads"].get("online.capacity_rps")
            elif ln["type"] == "run":
                st["runs"][ln["id"]] = {"metrics": ln["metrics"], "variant": ln.get("variant", {})}
                st["labels"][ln["id"]] = ln["label"]
            elif ln["type"] == "skipped":
                st["skipped"][ln["id"]] = ln["why"]
                st["labels"][ln["id"]] = ln["label"]
            elif ln["type"] == "end":
                st["complete"] = True
            elif ln["type"] == "error":
                st.setdefault("errors", []).append(ln["error"])
                if ln.get("stage") == "start":
                    st["failed"] = ln["error"]
        if not st.get("complete") and not st.get("failed") and st["runs"]:
            st["attempts"] = st.get("attempts", 0) + 1
            if st["attempts"] >= 2:  # (twice cut short: what it measured is what there is)
                st["complete"] = True
                st["cut_short"] = True  # (enough to screen variants, not to confirm: ``_confirm``)
        self._save()
        if st.get("failed"):
            self.log(f"   stage {name}: the engine did not start ({st['failed'][:200]}): dropped")
            return None
        if st.get("errors"):
            self.log(f"   stage {name}: {st['errors'][-1][:200]}")
        return st

    def _unfixed(self, variants):
        """``variants`` without those that would change an argument the caller fixed (``--set``)."""
        if isinstance(variants, dict):
            return {k: self._unfixed(v) for k, v in variants.items()}
        return [v for v in variants if not any(k in self.engine_args for k in v[2])]

    def _run_trial(self, spec_path: str, out: str, name: str, env: dict) -> list[dict]:
        import simpleloop

        if os.path.exists(out):
            os.unlink(out)  # (a stage's journal entry keeps what earlier attempts measured)
        # earlier searches' records off (the baseline is the engine as it runs without them); measure_settings.py's
        # measured settings stay on, as they are for every engine
        e = {**os.environ, **{k: str(v) for k, v in env.items()}, "SIMPLELOOP_TUNED": "0"}
        e.pop("SIMPLELOOP_TUNED_GOAL", None)
        e.pop("SIMPLELOOP_TUNING_PROFILE", None)
        root = os.path.dirname(os.path.dirname(os.path.abspath(simpleloop.__file__)))
        e["PYTHONPATH"] = root + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
        log = os.path.join(self.work_dir, f"{name}.log")
        with open(log, "a") as f:
            try:
                subprocess.run([self.python, "-m", "simpleloop.tuning.trial", spec_path], env=e, stdout=f,
                               stderr=subprocess.STDOUT, timeout=self.trial_timeout)
            except subprocess.TimeoutExpired:
                f.write("\n== timed out\n")
        lines = []
        if os.path.exists(out):
            with open(out) as f:
                for line in f:
                    try:
                        lines.append(json.loads(line))
                    except ValueError:
                        pass
        if not any(ln["type"] == "engine" for ln in lines) and not any(ln["type"] == "error" for ln in lines):
            lines.append({"type": "error", "stage": "start", "error": f"the trial process ended early: see {log}"})
        return lines

    # ------------------------------------------------------------- analysis
    @staticmethod
    def points(st: dict, label: str) -> list[dict]:
        """The runs of ``label`` in a stage as points {workload: metrics}, a point per round (the workloads
        of one round together)."""
        by_round: dict[str, dict] = {}
        for rid, run in st["runs"].items():
            if st["labels"].get(rid) != label:
                continue
            parts = rid.split(":")
            wl, rnd = parts[-2], parts[-1]
            by_round.setdefault(rnd, {})[wl] = run["metrics"]
        return list(by_round.values())

    def judge(self, st: dict, label: str) -> dict:
        """``label`` against the stage's baseline."""
        base = self.points(st, "base")
        cand = self.points(st, label)
        if not base or not cand:
            return {"score": None}
        s = score(pooled(cand), pooled(base), self.goal)
        sp = spread(base, self.goal)
        need = max(MARGIN[self.goal], 2 * sp)
        return {"score": s, "spread": sp, "need": need, "take": s > need,
                "change": describe_change(pooled(cand), pooled(base), self.goal)}

    # ------------------------------------------------------------- the plan
    def run(self) -> dict:
        t_start = time.time()
        self.log(f"== settings search: {os.path.basename(self.model.rstrip('/'))}, goal {self.goal}, {self.mode} mode"
                 f"{', machine counts as a ' + self.validated if self.validated else ', machine not validated by the rules'}"
                 f"; work dir {self.work_dir}")
        choices: dict[str, dict] = {}  # setting -> {"value", "default", "evidence", "stage"}
        parallel = self._parallel_stages() if self.gpus > 1 else None
        base_engine = parallel["engine"] if parallel else {}
        s0 = self.stage("default", base_engine, self._default_variants())
        if s0 is None:
            raise RuntimeError(f"the default engine did not start: see {self.work_dir}/default.log")
        facts = s0["facts"]
        layout = layout_of(facts)
        self.log(f"   default engine: {layout} layout, {facts['kv_tokens']} KV tokens, bound "
                 f"{facts['args']['max_running_requests']}, chunk {facts['args']['chunked_prefill_size']}, "
                 f"start-up {facts['startup_s']} s" + (f"; online load {self.j['online']['rate']}/s "
                                                       f"({self.j.get('capacity_rps')} req/s capacity)" if self.j.get("online") else ""))
        defaults = self._defaults(facts)
        # 1. scheduler arguments in the default engine
        self._take_runtime(s0, choices, "default", defaults)
        # 2. a larger running bound, 3. memory
        if self.goal in ("throughput", "balanced") and not parallel:
            self._bound_stage(s0, facts, choices, defaults)
            self._memory_stage(facts, choices, defaults)
        # 4. the other prefill layout
        if self.goal in ("latency", "balanced") and not parallel:
            self._layout_stage(s0, facts, layout, choices, defaults)
        # 5. the attention backend (thorough, machines the rules were not validated on)
        if self.mode == "thorough" and not self.validated and not parallel:
            self._backend_stage(s0, facts, choices, defaults)
        # 6. chunk graphs (thorough, one GPU: short prompts or a slow host make eager prefills launch-bound)
        if self.mode == "thorough" and not parallel:
            self._chunk_graph_stage(s0, facts, choices, defaults)
        result = self._confirm(choices, defaults, base_engine)
        result["base_values"] = {k: v for k, v in defaults.items() if v is not None}
        result["seconds"] = round(self.j["seconds"], 1)
        result["wall_seconds_this_run"] = round(time.time() - t_start, 1)
        if parallel:
            result["parallel"] = parallel
        self.j["result"] = result
        self._save()
        return result

    def _defaults(self, facts: dict) -> dict:
        a = dict(facts["args"])
        st = facts.get("settings", {})
        a["prefill_side_stream"] = bool(st.get("prefill_side_stream", {}).get("value"))
        a["prefill_mixed_step"] = bool(st.get("prefill_mixed_step", {}).get("value"))
        a["attention_backend"] = facts.get("backend")
        a["page_size"] = facts.get("page_size")
        if a.get("prefill_refill_min") is None:  # (unset: the rule's value, as the runner resolved it)
            a["prefill_refill_min"] = st.get("prefill_refill_min", {}).get("value")
        return a

    def _default_variants(self) -> dict:
        """Variants for the default engine, by the prefill layout it turns out to have (the trial takes its own):
        that layout's queue knobs, and the offline knobs."""
        cap = ((self.hw.get("gpu") or {}).get("capability") or [0])[0]
        offline = []
        if self.goal in ("throughput", "balanced"):
            # tokens per prefill forward: settled with a margin on B200 (16384, 1.5-3%); a close call on H200
            if self.mode == "thorough" or not self.validated or cap == 9:
                rule = 16384 if cap >= 10 else 8192
                other = 8192 if rule == 16384 else 16384
                offline.append((f"chunked_prefill_size={other}", "offline", {"chunked_prefill_size": other}))
            offline.append(("max_running_requests=fit", "offline", {"max_running_requests": "fit"}))
            if self.mode == "thorough":
                b = self._bound()
                for g in (max(1, b // 16), b // 4):
                    offline.append((f"prefill_refill_min={g}", "offline", {"prefill_refill_min": g}))
        out = {}
        for layout in ("side", "mixed", "slots"):
            online = knob_variants(layout, cap, self.p["variants"], self.p["alts"]) if self.goal != "throughput" else []
            # (balanced: the two workloads' variants interleaved)
            mixed_list, a, b = [], list(online), list(offline)
            while a or b:
                if a:
                    mixed_list.append(a.pop(0))
                if b:
                    mixed_list.append(b.pop(0))
            out[layout] = mixed_list
        return out

    def _take_runtime(self, st: dict, choices: dict, stage: str, defaults: dict) -> None:
        """Per setting, the best variant of the stage if it beats the baseline by the margin."""
        by_setting: dict[str, list] = {}
        for rid, run in st["runs"].items():
            label = st["labels"].get(rid)
            if label == "base":
                continue
            setting = label.split("=")[0]
            by_setting.setdefault(setting, [])
            if label not in [x[0] for x in by_setting[setting]]:
                by_setting[setting].append((label, run["variant"]))
        for setting, labels in by_setting.items():
            judged = [(lab, var, self.judge(st, lab)) for lab, var in labels]
            judged = [x for x in judged if x[2]["score"] is not None]
            if not judged:
                continue
            lab, var, best = max(judged, key=lambda x: x[2]["score"])
            others = ", ".join(f"{l.split('=', 1)[1]} {100 * j['score']:+.1f}%" for l, _, j in judged)
            default = defaults.get(setting)
            if best["take"]:
                value = var[setting]
                ev = (f"{value} (default {default}): {100 * best['score']:+.1f}% {self.goal} score in one engine, "
                      f"needed +{100 * best['need']:.1f}% ({best['change']})")
            else:
                value = default
                ev = f"kept {default}: alternatives {others}, needed +{100 * best['need']:.1f}%"
            choices[setting] = {"value": value, "default": default, "evidence": ev, "stage": stage,
                                "screen": best["score"] if best["take"] else 0.0}
            self.log(f"   {setting}: {ev}")

    def _bound_stage(self, s0: dict, facts: dict, choices: dict, defaults: dict) -> None:
        b = facts["args"]["max_running_requests"]
        per = self.input_len + self.output_len
        fit = facts["kv_tokens"] // per
        cands = [x for x in (b + b // 2, 2 * b) if x <= min(fit, 1024, self._offline_n() * 2 // 3)]
        if "max_running_requests" in self.engine_args or "cuda_graph_max_bs" in self.engine_args:
            return
        # a larger bound only where the bound is the limit: every default run reached it without retractions. A batch
        # the KV pool limits (requests retracted, or fewer running than the bound) does not grow with a larger bound,
        # and its tables need memory too: one int64 row per request and position per KV family (round 8: Inkling 2
        # Mini, 1M positions, 3 families: a bound of 512 ran out of memory at start-up; Dory: 52-158 retractions at
        # 256 and larger bounds -3.5 to -14%)
        offs = [p["offline"] for p in self.points(s0, "base") if "offline" in p]
        limited = [m for m in offs if m.get("retractions", 0) > 0 or m.get("peak_running", b) < min(b, self._offline_n())]
        if limited:
            if "max_running_requests" not in choices:
                m = limited[0]
                ev = (f"kept {b}: the KV pool limits the batch at {b} already (at most {m.get('peak_running')} running, "
                      f"{m.get('retractions', 0)} retractions)")
                choices["max_running_requests"] = {"value": b, "default": b, "stage": "bound", "screen": 0.0, "evidence": ev}
                self.log(f"   max_running_requests: {ev}")
            return
        if not cands:
            if "max_running_requests" not in choices:
                ev = f"kept {b}: the KV pool holds {fit} requests of {per} tokens, not {b + b // 2}"
                choices["max_running_requests"] = {"value": b, "default": b, "stage": "bound", "screen": 0.0, "evidence": ev}
                self.log(f"   max_running_requests: {ev}")
            return
        top = cands[-1]
        variants = [(f"max_running_requests={x}", "offline", {"max_running_requests": x}) for x in [b] + cands[:-1]]
        # (two rounds in either mode: the bound is the backlog's main lever, its gains near offline runs' noise)
        st = self.stage("bound", {"max_running_requests": top, "cuda_graph_max_bs": top}, variants,
                        rounds=max(2, self.p["rounds"]))
        if st is None:
            if "max_running_requests" not in choices:
                choices["max_running_requests"] = {"value": b, "default": b, "stage": "bound", "screen": 0.0,
                                                   "evidence": f"kept {b}: an engine with a bound of {top} did not start"}
            return
        ref = self.points(st, f"max_running_requests={b}")  # the default bound in this engine
        # the noise: the stage's repeated runs (its baseline, the engine's own bound ``top``, and the default bound's)
        sp = max(spread(ref, self.goal), spread(self.points(st, "base"), self.goal))
        need = max(MARGIN[self.goal], 2 * sp)
        best = None
        for x in cands:
            # (the engine's own bound, ``top``, is its baseline)
            pts = self.points(st, "base") if x == top else self.points(st, f"max_running_requests={x}")
            if not pts or not ref:
                continue
            s = score(pooled(pts), pooled(ref), self.goal)
            self.log(f"   running bound {x}: {100 * s:+.1f}% against {b} in one engine (needed +{100 * need:.1f}%; "
                     f"{describe_change(pooled(pts), pooled(ref), self.goal)})")
            if s > need and (best is None or s > best[1]):
                best = (x, s, need, describe_change(pooled(pts), pooled(ref), self.goal))
        prev = choices.get("max_running_requests")
        if best is not None:
            x, s, need, change = best
            choices["max_running_requests"] = {
                "value": x, "default": b, "stage": "bound", "screen": s,
                "evidence": f"{x} (default {b}): {100 * s:+.1f}% {self.goal} score, needed +{100 * need:.1f}% ({change})"}
            choices["cuda_graph_max_bs"] = {"value": x, "default": facts["graph_max_bs"], "stage": "bound", "screen": 0.0,
                                            "evidence": f"decode graphs up to the chosen bound {x}"}
        elif prev is None or prev["value"] == b:
            choices["max_running_requests"] = {"value": b, "default": b, "stage": "bound", "screen": 0.0,
                                               "evidence": f"kept {b}: " + ", ".join(
                                                   f"{x} not better by the margin" for x in cands)}

    def _bound_points(self, bound: int) -> list[dict]:
        """Offline runs at running bound ``bound`` so far (the default engine, or the bound stage's)."""
        s0, sb = self.j["stages"]["default"], self.j["stages"].get("bound")
        if bound == s0["facts"]["args"]["max_running_requests"]:
            return self.points(s0, "base")
        if sb and not sb.get("failed"):
            if bound == sb["engine"].get("max_running_requests"):
                return self.points(sb, "base")
            return self.points(sb, f"max_running_requests={bound}")
        return []

    def _memory_stage(self, facts: dict, choices: dict, defaults: dict) -> None:
        """A larger memory fraction where the chosen bound's requests do not all fit the KV pool (fewer ran at
        once than the bound and the backlog allow, or some were retracted), as large as the default engine's
        measured headroom allows (``HEADROOM_GIB`` left at its peak once the KV pool has grown)."""
        frac = facts["args"]["mem_fraction_static"]
        if "mem_fraction_static" in self.engine_args or "max_total_tokens" in self.engine_args:
            return
        bound = (choices.get("max_running_requests") or {}).get("value", facts["args"]["max_running_requests"])
        want = min(bound, self._offline_n())
        ref = self._bound_points(bound)
        offs = [p["offline"] for p in ref if "offline" in p]
        if offs:
            peak, retr = max(m["peak_running"] for m in offs), sum(m["retractions"] for m in offs)
            bound_by_kv = peak < 0.95 * want or retr > 0
            why = f"at most {peak} of {want} running, {retr} retractions"
        else:
            bound_by_kv = facts["kv_tokens"] < want * (self.input_len + self.output_len)
            why = f"{facts['kv_tokens']} KV tokens for {want} requests of {self.input_len + self.output_len}"
        if not bound_by_kv:
            choices["mem_fraction_static"] = {"value": frac, "default": frac, "stage": "memory", "screen": 0.0,
                                              "evidence": f"kept {frac}: the KV pool is not what limits the batch ({why})"}
            self.log(f"   mem_fraction_static: {choices['mem_fraction_static']['evidence']}")
            return
        # the memory a larger pool may take: the default engine's free memory at its peak, less the headroom
        s0 = self.j["stages"]["default"]
        free = [r["metrics"].get("free_gib_after") for r in s0["runs"].values() if r["metrics"].get("free_gib_after")]
        kv_gib = (facts.get("kv_bytes_per_token") or 0) * facts["kv_tokens"] / 2**30
        if facts.get("families", 1) > 1 or not free or not kv_gib:
            choices["mem_fraction_static"] = {"value": frac, "default": frac, "stage": "memory", "screen": 0.0,
                                              "evidence": f"kept {frac}: KV-bound ({why}) but no measured headroom "
                                                          f"for a larger pool (windowed KV pools or no peak memory)"}
            self.log(f"   mem_fraction_static: {choices['mem_fraction_static']['evidence']}")
            return
        pool_base = kv_gib / frac  # (the memory the fraction is taken of)
        cand = min(MEM_FRACTION_MAX, frac + (min(free) - HEADROOM_GIB) / pool_base)
        cand = math.floor(cand * 100) / 100
        if cand < frac + 0.02:
            choices["mem_fraction_static"] = {"value": frac, "default": frac, "stage": "memory", "screen": 0.0,
                                              "evidence": f"kept {frac}: KV-bound ({why}) but only {min(free):.1f} GiB free "
                                                          f"at the default engine's peak"}
            self.log(f"   mem_fraction_static: {choices['mem_fraction_static']['evidence']}")
            return
        engine = {"mem_fraction_static": cand}
        if bound != facts["args"]["max_running_requests"]:
            engine.update(max_running_requests=bound, cuda_graph_max_bs=bound)
        st = self.stage("memory", engine, [])
        if st is None or not self.points(st, "base"):
            choices["mem_fraction_static"] = {"value": frac, "default": frac, "stage": "memory", "screen": 0.0,
                                              "evidence": f"kept {frac}: an engine at {cand} did not start or ran out of "
                                                          f"memory ({((st or {}).get('errors') or ['?'])[-1][:80]})"}
            self.log(f"   mem_fraction_static: {choices['mem_fraction_static']['evidence']}")
            return
        pts = self.points(st, "base")
        if not ref:
            return
        s = score(pooled(pts), pooled(ref), self.goal)
        sp = max(spread(ref, self.goal), spread(pts, self.goal))
        need = max(MARGIN[self.goal], 2 * sp) * 1.5  # (across engines: start-to-start levels)
        left = min((r["metrics"].get("free_gib_after", 0) for r in st["runs"].values()), default=0)
        ok = s > need and left >= HEADROOM_GIB / 2 and not st.get("errors")
        detail = (f"KV {st['facts']['kv_tokens']} against {facts['kv_tokens']} tokens ({why}), {100 * s:+.1f}% "
                  f"{self.goal} score across engines, needed +{100 * need:.1f}%, {left:.1f} GiB free at its peak "
                  f"({describe_change(pooled(pts), pooled(ref), self.goal)})")
        choices["mem_fraction_static"] = {
            "value": cand if ok else frac, "default": frac, "stage": "memory", "screen": s if ok else 0.0,
            "evidence": f"{cand} (default {frac}): {detail}" if ok else f"kept {frac}: {cand}: {detail}"}
        self.log(f"   mem_fraction_static: {choices['mem_fraction_static']['evidence']}")

    def _layout_stage(self, s0: dict, facts: dict, layout: str, choices: dict, defaults: dict) -> None:
        cap = ((self.hw.get("gpu") or {}).get("capability") or [0])[0]
        if cap < 9 or any(k in self.engine_args for k in LAYOUTS["side"]):
            return
        if facts.get("state_slots"):
            alts = ["slots"] if self.mode == "thorough" else []
        else:
            alts = [x for x in ("side", "mixed") if x != layout] + (["slots"] if self.mode == "thorough" and layout != "slots" else [])
        if self.mode == "quick" and self.validated:
            if alts:
                self.log(f"   prefill layout: kept {layout} without measuring (quick mode, a {self.validated}: "
                         f"measured by the rules' A/Bs)")
            return
        best = None
        base0 = self.points(s0, "base")
        for alt in alts:
            rules = QUEUE_RULES[9] if alt == "mixed" else QUEUE_RULES[0]
            own = QUEUE_RULES[9 if cap == 9 else 0]
            variants = [] if rules == own else [(f"queue_rules={'h200' if rules is QUEUE_RULES[9] else 'b200'}", "online", rules)]
            if self.mode == "thorough":
                variants += knob_variants(alt, cap, 2, 1)
            st = self.stage(f"layout-{alt}", LAYOUTS[alt], variants)
            if st is None:
                continue
            for label in ["base"] + [v[0] for v in variants]:
                pts = self.points(st, label)
                if not pts or not base0:
                    continue
                s = score(pooled(pts), pooled(base0), self.goal)
                sp = max(spread(base0, self.goal), spread(self.points(st, "base"), self.goal))
                need = max(MARGIN[self.goal], 2 * sp) * 1.5  # (across engines)
                var = dict(st["runs"][next(r for r in st["runs"] if st["labels"].get(r) == label)]["variant"])
                self.log(f"   layout {alt}{'' if label == 'base' else ' + ' + label}: {100 * s:+.1f}% against {layout} "
                         f"(needed +{100 * need:.1f}%; {describe_change(pooled(pts), pooled(base0), self.goal)})")
                if s > need and (best is None or s > best[1]):
                    best = (alt, s, need, var, describe_change(pooled(pts), pooled(base0), self.goal))
        if best is None:
            ev = f"kept {layout}: " + (", ".join(alts) + " not better by the margin" if alts else "nothing else applies")
            for k, v in LAYOUTS[layout].items():
                choices[k] = {"value": v, "default": v, "stage": "layout", "screen": 0.0, "evidence": ev}
            return
        alt, s, need, var, change = best
        for k, v in LAYOUTS[alt].items():
            choices[k] = {"value": v, "default": LAYOUTS[layout][k], "stage": "layout", "screen": s,
                          "evidence": f"{alt} layout (default {layout}): {100 * s:+.1f}% {self.goal} score across engines, "
                                      f"needed +{100 * need:.1f}% ({change})"}
        # the default layout's queue choices do not carry over: the new layout's engine decided its own
        for k in [k for k, c in choices.items() if c["stage"] == "default" and k.startswith("prefill_") and
                  k not in ("prefill_refill_min",)]:
            choices.pop(k)
        for k, v in var.items():
            choices[k] = {"value": v, "default": defaults.get(k), "stage": "layout", "screen": 0.0,
                          "evidence": f"{v} with the {alt} layout (default {defaults.get(k)})"}

    def _backend_stage(self, s0: dict, facts: dict, choices: dict, defaults: dict) -> None:
        backend = facts.get("backend")
        alt = {"trtllm": "flashinfer", "flashinfer": None}.get(backend)
        if alt is None or "attention_backend" in self.engine_args or "page_size" in self.engine_args:
            return
        st = self.stage("backend", {"attention_backend": alt}, [])
        if st is None:
            return
        base0, pts = self.points(s0, "base"), self.points(st, "base")
        s = score(pooled(pts), pooled(base0), self.goal)
        need = max(MARGIN[self.goal], 2 * max(spread(base0, self.goal), spread(pts, self.goal))) * 1.5
        ok = s > need
        ev = (f"{alt if ok else backend} (default {backend}): {alt} {100 * s:+.1f}% {self.goal} score across engines, "
              f"needed +{100 * need:.1f}%")
        choices["attention_backend"] = {"value": alt if ok else backend, "default": backend, "stage": "backend",
                                        "screen": s if ok else 0.0, "evidence": ev}
        self.log(f"   attention_backend: {ev}")
        if ok:
            choices["page_size"] = {"value": st["facts"]["page_size"], "default": facts["page_size"], "stage": "backend",
                                    "screen": 0.0, "evidence": f"{alt}'s pages"}

    def _chunk_graph_stage(self, s0: dict, facts: dict, choices: dict, defaults: dict) -> None:
        """Multi-request prefills as CUDA graphs where the rule leaves them eager: a prefill of several short prompts
        is bound by the host's launches (``hardware.compare``'s host-to-graph-kernel ratio says how much)."""
        on = bool(facts.get("settings", {}).get("prefill_chunk_graph", {}).get("value"))
        ratio = (self.hw.get("compare") or {}).get("host_vs_graph_kernel") or 0
        short = bool(self.prompts_file) or self.input_len * self.range_ratio <= 512
        if on or "prefill_chunk_graph" in self.engine_args or not (short or ratio > 6):
            return
        st = self.stage("chunk-graphs", {"prefill_chunk_graph": True}, [])
        if st is None or not st.get("facts", {}).get("chunk_graphs"):
            choices["prefill_chunk_graph"] = {"value": False, "default": False, "stage": "chunk-graphs", "screen": 0.0,
                                              "evidence": "kept off: not available with this backend or model"}
            return
        base0, pts = self.points(s0, "base"), self.points(st, "base")
        s = score(pooled(pts), pooled(base0), self.goal)
        need = max(MARGIN[self.goal], 2 * max(spread(base0, self.goal), spread(pts, self.goal))) * 1.5
        ok = s > need
        ev = (f"{'on' if ok else 'kept off'}: chunk graphs {100 * s:+.1f}% {self.goal} score across engines, needed "
              f"+{100 * need:.1f}% ({describe_change(pooled(pts), pooled(base0), self.goal)})")
        choices["prefill_chunk_graph"] = {"value": ok, "default": False, "stage": "chunk-graphs", "screen": s if ok else 0.0,
                                          "evidence": ev}
        self.log(f"   prefill_chunk_graph: {ev}")

    def _parallel_stages(self) -> dict | None:
        """Several GPUs: tensor parallelism against the layer split over ``gpus`` devices; returns the engine
        arguments of the better one (and the numbers)."""
        if "tp_size" in self.engine_args or "device_map" in self.engine_args:
            self.log("   parallel: the layout was fixed by the caller: not searched")
            return None
        peers = (self.hw.get("peers") or {}).get("pairs") or []
        p2p = all(p.get("peer_access") for p in peers if p["from"] < self.gpus and p["to"] < self.gpus) if peers else True
        # (the layer split first: its engine resolves the online load's rate from its capacity, one device's, which
        # tensor parallelism also sustains; from tensor parallelism's, the split would be measured overloaded)
        cands = {"split": {"device_map": f"auto:{self.gpus}"}, "tp": {"tp_size": self.gpus}}
        if not p2p and self.mode == "quick":
            self.log("   parallel: no peer access between the GPUs (tensor parallelism's all-reduce would run on the host): "
                     "layer split, not measured")
            return {"engine": cands["split"], "choice": "split", "evidence": "no peer access"}
        res = {}
        for name, eng in cands.items():
            st = self.stage(f"parallel-{name}", eng, [])
            if st is not None:
                res[name] = st
        if len(res) < 2:
            name = next(iter(res), "split")
            return {"engine": cands[name], "choice": name, "evidence": "the other layout did not start"}
        a, b = self.points(res["tp"], "base"), self.points(res["split"], "base")
        s = score(pooled(a), pooled(b), self.goal)
        name = "tp" if s >= 0 else "split"
        ev = (f"tensor parallelism {100 * s:+.1f}% {self.goal} score against the layer split over {self.gpus} GPUs "
              f"({describe_change(pooled(a), pooled(b), self.goal)})")
        self.log(f"   parallel: {ev} -> {name}")
        # the chosen layout's stage is the default stage of the rest of the search
        self.j["stages"]["default"] = res[name]
        return {"engine": cands[name], "choice": name, "evidence": ev, "score_tp_vs_split": s}

    # ------------------------------------------------------------- confirmation
    def _unconfirmable(self, pair: dict, r: int) -> str | None:
        """Why confirmation round ``r`` (the stages of its two engines) cannot count, None if it can: an engine
        that did not start, runs that ended before the plan did (in this attempt, or in two: ``cut_short``), or a
        metric of the goal's score missing."""
        for which in ("default", "chosen"):
            st = pair.get(which)
            if st is None:
                why = (self.j["stages"].get(f"confirm-{which}-{r}") or {}).get("failed") or "skipped"
                return f"the {which} engine did not start ({why[:160]})"
            if not st.get("complete") or st.get("cut_short"):
                last = (st.get("errors") or ["interrupted"])[-1]
                return f"the {which} engine's runs ended early ({last[:160]})"
        lack = missing_metrics(self.points(pair["chosen"], "base"), self.points(pair["default"], "base"), self.goal)
        return f"not measured: {', '.join(lack)}" if lack else None

    def _confirm(self, choices: dict, defaults: dict, base_engine: dict) -> dict:
        changed = {k: c for k, c in choices.items() if c["value"] != c["default"]}
        settings = {k: c["value"] for k, c in choices.items() if c["value"] is not None}
        evidence = {k: c["evidence"] for k, c in choices.items()}
        out = {"goal": self.goal, "mode": self.mode, "defaults": {k: c["default"] for k, c in choices.items()},
               "changed": sorted(changed), "workloads": self.workloads(), "capacity_rps": self.j.get("capacity_rps"),
               "hardware": _hw_summary(self.hw), "searched": sorted(choices)}
        if not changed:
            out.update(settings=settings, evidence=evidence, confirmation=None,
                       summary="the rules' values kept: no alternative beat them by the margin")
            self.log("== confirmation: nothing to confirm, the defaults stay")
            return out
        engine = {k: v for k, v in settings.items() if k in changed}
        self.log(f"== confirmation: {engine} against the defaults, {self.p['confirm']} round(s) in fresh engines")
        rounds = []
        for r in range(self.p["confirm"]):
            pair = {}
            for which, eng in (("default", {}), ("chosen", engine)) if r % 2 == 0 else (("chosen", engine), ("default", {})):
                st = self.stage(f"confirm-{which}-{r}", {**base_engine, **eng}, [], rounds=1)
                pair[which] = st
            why = self._unconfirmable(pair, r)
            if why is not None:  # (the round does not count, and without every round nothing is confirmed)
                rounds.append({"score": None, "error": why})
                self.log(f"   round {r + 1}: {why}")
                continue
            a, b = self.points(pair["chosen"], "base"), self.points(pair["default"], "base")
            s = score(pooled(a), pooled(b), self.goal)
            rounds.append({"score": round(s, 4), "change": describe_change(pooled(a), pooled(b), self.goal),
                           "chosen": pooled(a), "default": pooled(b)})
            self.log(f"   round {r + 1}: chosen {100 * s:+.1f}% ({rounds[-1]['change']})")
        scores = [x["score"] for x in rounds if x.get("score") is not None]
        failed = [f"round {i + 1}: {x['error']}" for i, x in enumerate(rounds) if x.get("score") is None]
        gain = statistics.fmean(scores) if scores else None
        ok = (not failed and gain is not None and gain > MARGIN[self.goal] / 2
              and all(x > -MARGIN[self.goal] / 2 for x in scores))
        out["confirmation"] = {"rounds": rounds, "gain": gain, "accepted": ok}
        # (built outside the f-strings below: reusing their quote character inside them needs Python 3.12)
        listed = ", ".join(f"{k}={changed[k]['value']}" for k in sorted(changed))
        if ok:
            out.update(settings=settings, evidence={k: (v + f"; confirmed {100 * gain:+.1f}% in fresh engines"
                                                        if k in changed else v) for k, v in evidence.items()},
                       summary=f"{listed}: {100 * gain:+.1f}% {self.goal} score against the defaults, confirmed")
            self.log(f"== confirmed: {100 * gain:+.1f}%")
        else:
            measured = "n/a" if gain is None else f"{100 * gain:+.1f}%"
            reason = f"screening {listed}, confirmation {measured}"
            if failed:
                reason += f", incomplete ({'; '.join(failed)})"
            out.update(settings={k: c["default"] for k, c in choices.items() if c["default"] is not None},
                       evidence={k: f"kept {c['default']}: {reason}" for k, c in choices.items()},
                       summary=f"the rules' values kept: {reason} (not confirmed)", changed=[])
            self.log(f"== not confirmed ({reason}): the defaults stay")
        return out


# the model files a fingerprint covers (what an engine reads: ``utils/hf_config.resolve_model_path``'s patterns); the
# small ones by content, the weights by name and size (reading 10-100 GB at every start of a search would cost minutes)
_MODEL_FILES = (".json", ".safetensors", ".model", ".txt", ".tiktoken", ".jinja")
_BY_SIZE = (".safetensors",)


def file_digest(path: str | None) -> str | None:
    """16 hex digits of a file's content (None: no file)."""
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def model_fingerprint(model: str) -> dict | None:
    """The model's files as its measurements depend on them: ``{name: content digest}`` for its config and
    tokenizer files, ``{name: size}`` for its weights. None when there is no local copy to look at (a Hub id the
    cache does not hold yet: its path, the repository id, is all the identity there is)."""
    path = model if os.path.isdir(model) else None
    if path is None and not os.path.isabs(model) and model.count("/") == 1:
        try:  # (a Hub id: the snapshot the engine will load, if cached; never the network)
            from huggingface_hub import snapshot_download

            path = snapshot_download(model, local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached (or not a repository id)
            path = None
    if path is None:
        return None
    out = {}
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if name.endswith(_MODEL_FILES) and os.path.isfile(full):
            out[name] = os.path.getsize(full) if name.endswith(_BY_SIZE) else file_digest(full)
    return out


def _hw_summary(hw: dict) -> dict:
    g, m = hw.get("gpu") or {}, hw.get("measured") or {}
    return {"gpu": g.get("name"), "sms": g.get("sms"), "mps": g.get("mps_thread_percentage"),
            "bf16_tflops": m.get("bf16_tflops"), "read_gb_s": m.get("read_gb_s"),
            "validated_as": (hw.get("compare") or {}).get("validated_as")}


def stored_settings(search: Search, result: dict) -> dict:
    """What a record keeps: the confirmed changes, with the settings they depend on (``tuned.LINKED``: the value
    the confirmed engines ran with), never an argument the caller fixed."""
    from simpleloop.tuning import tuned

    out = {k: result["settings"][k] for k in result.get("changed") or () if k in result["settings"]}
    for k in list(out):
        for d in tuned.LINKED.get(k, ()):
            if d not in out:
                v = result["settings"].get(d, (result.get("base_values") or {}).get(d))
                if v is not None:
                    out[d] = v
    return {k: v for k, v in out.items() if k in tuned.SETTINGS and k not in search.engine_args}


def store(search: Search, result: dict) -> str | None:
    """Keep the search's result for later engines (``tuning/tuned.py``); None: not kept (``tuned.LAST_STORE_FAILURE``)."""
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.tuning import tuned
    from simpleloop.utils.hf_config import load_hf_config

    engine = dict(search.engine_args)
    if result.get("parallel"):
        engine.update(result["parallel"]["engine"])
    args = ServerArgs(model_path=search.model, **{k: v for k, v in engine.items() if k in ServerArgs.__dataclass_fields__})
    settings = stored_settings(search, result)
    fixed = {k: v for k, v in search.engine_args.items() if k in ServerArgs.__dataclass_fields__ and k not in tuned.KEY_ARGS}
    record = {"goal": result["goal"], "mode": result["mode"], "settings": settings, "fixed": fixed,
              "evidence": {k: v for k, v in result["evidence"].items() if k in tuned.SETTINGS},
              "defaults": result["defaults"], "changed": result["changed"], "summary": result["summary"],
              "confirmation": {k: v for k, v in (result.get("confirmation") or {}).items() if k != "rounds"} or None,
              "seconds": result["seconds"], "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "workloads": result["workloads"], "hardware": result["hardware"]}
    return tuned.store(args, load_hf_config(search.model), record)
