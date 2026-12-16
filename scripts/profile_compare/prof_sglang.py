"""SGLang decode step (same settings as bench_throughput's SglangRunner). The scheduler runs
in a subprocess, so kernels come from SGLang's own torch-profiler traces (GPU activity
only): decode step = (trace of generate 1+N tokens - trace of generate 1) / N. With
--prefill-batch N also N fresh prompts to their first token (the trace of generate 1).

  python prof_sglang.py MODEL_DIR --trace-dir DIR [--batch-sizes 1,64] [--prefill-batch 1,16] [--json-out FILE]
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("REPO", os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "scripts")]
from bench_throughput import make_prompts  # noqa: E402
from prof_common import exclusive_times, report, sequence  # noqa: E402


class _Span:
    """A kernel of a chrome trace with torch.profiler's event interface (prof_common)."""

    def __init__(self, name, start, dur):
        self.name = name
        self.time_range = self
        self.start, self.end = start, start + dur


def load_kernels(path):
    """(launches by name, span us by name, critical-path us by name, kernels in start order)."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    names, times, spans = collections.Counter(), collections.Counter(), []
    for e in ev:
        if e.get("ph") == "X" and str(e.get("cat", "")).lower() == "kernel":
            names[e["name"]] += 1
            times[e["name"]] += float(e.get("dur", 0.0))
            spans.append(_Span(e["name"], float(e["ts"]), float(e.get("dur", 0.0))))
    return names, times, exclusive_times(spans, 1), spans


def traced(eng, d, fn):
    os.makedirs(d, exist_ok=True)
    before = set(glob.glob(os.path.join(d, "**", "*.json*"), recursive=True))
    eng.start_profile(output_dir=d, activities=["GPU"])
    fn()
    eng.stop_profile()
    for _ in range(120):  # the scheduler exports asynchronously on some versions
        new = sorted(set(glob.glob(os.path.join(d, "**", "*.json*"), recursive=True)) - before, key=os.path.getmtime)
        if new:
            time.sleep(2)
            return load_kernels(new[-1])
        time.sleep(1)
    raise RuntimeError(f"no trace written under {d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--trace-dir", required=True)
    p.add_argument("--batch-sizes", default="1,64", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--decode-steps", type=int, default=32)
    p.add_argument("--decode-from", type=int, default=0,
                   help="profile decode steps K+1..K+N: (trace of 1+K+N tokens - trace of 1+K) / N (K = 96: past the "
                        "clock throttling a prefill leaves)")
    p.add_argument("--prefill-batch", default=[], type=lambda s: [int(x) for x in s.split(",") if int(x)],
                   help="also profile N x input_len prompts to their first token (a list: 1,16)")
    p.add_argument("--json-out", default=None, help="append every kernel of each profile as a JSON line (kernel_table.py)")
    a = p.parse_args()
    import sglang as sgl
    import torch

    eng = sgl.Engine(model_path=a.model, dtype="bfloat16", random_seed=0, disable_radix_cache=True,
                     skip_tokenizer_init=True, mem_fraction_static=0.85, max_running_requests=max(a.batch_sizes),
                     trust_remote_code=False)
    sa = eng.server_args
    keys = ["attention_backend", "prefill_attention_backend", "decode_attention_backend", "page_size",
            "cuda_graph_max_bs", "disable_overlap_schedule", "chunked_prefill_size", "enable_torch_compile"]
    print(f"== sglang {os.path.basename(a.model.rstrip('/'))}  {torch.cuda.get_device_name()}  "
          + "  ".join(f"{k}={getattr(sa, k, None)}" for k in keys), flush=True)
    vocab = json.load(open(os.path.join(a.model, "config.json")))["vocab_size"]
    s = a.decode_steps

    def gen(prompts, n):
        sp = {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True}
        t = time.perf_counter()
        outs = eng.generate(input_ids=prompts, sampling_params=sp)
        assert all(len(o["output_ids"]) == n for o in outs)
        return time.perf_counter() - t

    for b in a.batch_sizes:
        prompts = make_prompts(b, a.input_len, vocab, b)
        k = a.decode_from
        gen(prompts, 1 + k + s)  # warm this batch size
        w1 = min(gen(prompts, 1 + k) for _ in range(2))
        w2 = min(gen(prompts, 1 + k + s) for _ in range(2 if k else 1))
        n1, t1, e1, _ = traced(eng, os.path.join(a.trace_dir, f"b{b}_1"), lambda: gen(prompts, 1 + k))
        n2, t2, e2, _ = traced(eng, os.path.join(a.trace_dir, f"b{b}_n"), lambda: gen(prompts, 1 + k + s))
        keys = set(n1) | set(n2)  # a kernel seen only in the 1-token run must be subtracted too
        names = {k: (n2.get(k, 0) - n1.get(k, 0)) / s for k in keys}
        times = {k: (t2.get(k, 0) - t1.get(k, 0)) / s for k in keys}
        excl = {k: (e2.get(k, 0) - e1.get(k, 0)) / s for k in keys}
        report(f"sglang B={b}", (w2 - w1) / s * 1e3, names, times, excl_us=excl, dump=a.json_out)
    for n in a.prefill_batch:
        prompts = make_prompts(n, a.input_len, vocab, 1000)
        gen(prompts, 1)  # warm the shapes
        wall = min(gen(make_prompts(n, a.input_len, vocab, 1001 + i), 1) for i in range(2))
        names, times, excl, spans = traced(eng, os.path.join(a.trace_dir, f"pf{n}"),
                                           lambda: gen(make_prompts(n, a.input_len, vocab, 1003), 1))
        print(f"\n  prefill {n}x{a.input_len}: {n * a.input_len / (sum(excl.values()) / 1e6):.0f} tok/s on the critical "
              f"path, {n * a.input_len / wall:.0f} tok/s by the wall of generate (unprofiled)", flush=True)
        report(f"sglang prefill {n}x{a.input_len}", wall * 1e3, names, times, top=24, excl_us=excl, dump=a.json_out,
               seq=sequence(spans, 1) if a.json_out else None)
    eng.shutdown()
    print("\n== done", flush=True)


if __name__ == "__main__":
    main()
