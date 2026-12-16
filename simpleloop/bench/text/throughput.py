"""Offline throughput benchmark (random prompts, fixed lengths, greedy, ignore_eos).

For each batch size B: one untimed warm-up at that batch size (max_new_tokens=8: engines
may compile, autotune or capture per batch shape on first use), two prefill-only runs
(max_new_tokens=1; the faster one counts) and one full run (max_new_tokens=OUT). A one-time
cost left in either timed run would skew decode, which is derived by subtraction. Reports
  prefill tok/s  = B*IN / t_prefill
  decode  tok/s  = B*(OUT-1) / (t_full - t_prefill)
  output  tok/s  = B*OUT / t_full          (what an offline job sees)
  ITL ms         = (t_full - t_prefill) / (OUT-1)
Decode and ITL are null (not measured) when OUT < 2 or the full run was not slower than the prefill-only one.

With --decode-by-slope also each engine's decode with best-of-N walls at both ends (no internals
needed): N prefill-only runs and N full runs (--slope-reps, default 3), decode per step =
(best full - best prefill-only) / (OUT-1). The default protocol subtracts the best of two
prefill-only runs from one full run, so when that run's own prefill is slower than the best
(B200 runs prefill at its power limit; its clock varies between runs) the excess counts as
decode time; both rates are reported, from the same runs (the first two prefill-only runs and
the first full run are the default protocol's).

Usage:
  python -m simpleloop.bench text speed throughput MODEL_DIR [--engine simpleloop|vllm|sglang]
      [--batch-sizes 1,16,64] [--input-len 1024] [--output-len 256] [--num-loops N] [--dtype bfloat16]
      [--decode-by-slope]
  (python scripts/bench_throughput.py takes the same arguments)
vllm / sglang are reference points only (same token prompts, same lengths, checkpoint
default depth, prefix caching off). They are imported only when selected.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .. import schema
from ..common import OURS, conv as _conv, int_list
from ..engines import ours, sglang, vllm
from ..stats import decode_rate, decode_rates
from ..workloads import make_prompts

SimpleLoopRunner, VllmRunner, SglangRunner = ours.Throughput, vllm.Throughput, sglang.Throughput
RUNNERS = {OURS: SimpleLoopRunner, "vllm": VllmRunner, "sglang": SglangRunner}
SUITE = dict(track="text", kind="speed", suite="throughput")

__all__ = ["RUNNERS", "SimpleLoopRunner", "VllmRunner", "SglangRunner", "make_prompts", "decode_rates", "_conv",
           "parser", "main", "SUITE"]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--engine", default=OURS, choices=sorted(RUNNERS))
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-sizes", default="1,16,64", type=int_list)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--num-loops", type=int, default=None)
    p.add_argument("--max-total-tokens", type=int, default=None)
    p.add_argument("--vllm-eager", action="store_true")
    p.add_argument("--vllm-text-only", action="store_true")
    p.add_argument("--vllm-load-tokenizer", action="store_true", help="models whose vLLM processor needs it")
    p.add_argument("--attention-backend", default="auto", help="simpleloop only")
    p.add_argument("--disable-cuda-graph", action="store_true", help="simpleloop only")
    p.add_argument("--device-map", default=None, help="simpleloop only: a layer split over several devices (ServerArgs.device_map)")
    p.add_argument("--tp-size", type=int, default=1, help="tensor-parallel ranks (every engine)")
    p.add_argument("--tp-devices", default=None, help="simpleloop only: the ranks' devices (ServerArgs.tp_devices)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="simpleloop only: any other ServerArgs field, e.g. --set max_context_len=131072 (repeatable)")
    p.add_argument("--save-outputs", default=None, help="simpleloop only: append every timed run's output ids as JSON lines")
    p.add_argument("--json-out", default=None, help="append one result record per batch size (JSON lines)")
    p.add_argument("--decode-by-slope", action="store_true",
                   help="also decode from the best of --slope-reps prefill-only and full runs (see the module doc)")
    p.add_argument("--slope-reps", type=int, default=3)
    return p


def main(argv=None):
    a = parser().parse_args(argv)

    t0 = time.perf_counter()
    runner = RUNNERS[a.engine](a)
    print(f"== {a.engine}  {os.path.basename(a.model.rstrip('/'))}  dtype={a.dtype}  in={a.input_len} out={a.output_len}  "
          f"init={time.perf_counter() - t0:.0f}s  {runner.info}", flush=True)
    # warm up at the measured lengths too, so lazily compiled kernel variants (Triton
    # block sizes picked by token count) are not timed
    runner.run(make_prompts(2, 64, runner.vocab, seed=123), 8)
    runner.run(make_prompts(1, a.input_len, runner.vocab, seed=124), 8)

    rows = []
    for b in a.batch_sizes:
        prompts = make_prompts(b, a.input_len, runner.vocab, seed=b)
        runner.run(prompts, 8)
        t_pre_runs = [runner.run(prompts, 1) for _ in range(2)]
        t_full_runs = [runner.run(prompts, a.output_len)]
        if a.save_outputs and getattr(runner, "last", None) is not None:  # the default protocol's full run
            with open(a.save_outputs, "a") as f:
                f.write(json.dumps({"batch": b, "outputs": runner.last}) + "\n")
        if a.decode_by_slope:  # (after the default protocol's runs, which stay first)
            t_pre_runs += [runner.run(prompts, 1) for _ in range(max(0, a.slope_reps - 2))]
            t_full_runs += [runner.run(prompts, a.output_len) for _ in range(max(0, a.slope_reps - 1))]
        t_pre, t_full = min(t_pre_runs[:2]), t_full_runs[0]
        decode = decode_rate(b, a.output_len, t_pre, t_full)  # (None: no decode measured, see the module doc)
        row = dict(engine=a.engine, model=os.path.basename(a.model.rstrip("/")), batch=b, input_len=a.input_len,
                   output_len=a.output_len, t_prefill=t_pre, t_full=t_full,
                   prefill_tok_s=b * a.input_len / t_pre, decode_tok_s=decode,
                   output_tok_s=b * a.output_len / t_full,
                   itl_ms=1000 * (t_full - t_pre) / (a.output_len - 1) if decode is not None else None)
        if a.decode_by_slope:
            row.update(decode_tok_s_best=decode_rates(b, a.output_len, t_pre_runs, t_full_runs)[1],
                       t_prefill_runs=t_pre_runs, t_full_runs=t_full_runs)
        rows.append(row)
        print(f"  B={b:<4d} prefill {row['prefill_tok_s']:9.0f} tok/s ({t_pre:6.2f}s) | "
              f"decode {_num(row['decode_tok_s'], 8)} tok/s ITL {_num(row['itl_ms'], 7)} ms | "
              f"output {row['output_tok_s']:8.1f} tok/s ({t_full:6.1f}s)", flush=True)
        if a.decode_by_slope:
            print(f"         best of {len(t_full_runs)}: decode {_num(row['decode_tok_s_best'], 8)} tok/s | "
                  "prefill-only walls "
                  + " ".join(f"{t:.3f}" for t in t_pre_runs) + " s | full walls " + " ".join(f"{t:.3f}" for t in t_full_runs) + " s",
                  flush=True)
    if a.save_outputs and a.engine == OURS:
        # the small-M GEMM kernels this process chose by timing: two runs whose outputs differ may differ here
        import importlib

        gemm = importlib.import_module(f"{__package__.split('.')[0]}.kernels.gemm")
        with open(a.save_outputs, "a") as f:
            f.write(json.dumps({"gemm_choices": {"x".join(map(str, k[:3])): v for k, v in sorted(gemm.tuned_choices().items())}}) + "\n")
    schema.append(a.json_out, [schema.stamp(r, **SUITE, settings=a) for r in rows])


def _num(v, width: int) -> str:
    """A rate or latency for the printed line ("n/a": not measured)."""
    return f"{v:{width}.1f}" if v is not None else f"{'n/a':>{width}s}"


if __name__ == "__main__":
    main()
