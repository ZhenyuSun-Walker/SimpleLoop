"""SimpleLoop decode step, as benchmarked (CUDA graphs): wall vs kernel time by category;
with --prefill-batch N also one prefill of N x input_len tokens (as benchmarked: one
forward when it fits the chunk budget).

  python prof_ours.py MODEL_DIR [--batch-sizes 1,64] [--attention-backend auto] [--prefill-batch 1,16]
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("REPO", os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "scripts")]

from bench_throughput import make_prompts  # noqa: E402
from prof_common import exclusive_times, report, sequence  # noqa: E402

from simpleloop import Engine  # noqa: E402
from simpleloop.managers.io_struct import SamplingParams  # noqa: E402
from simpleloop.managers.schedule_batch import Req  # noqa: E402

CUDA = torch.autograd.DeviceType.CUDA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--batch-sizes", default="1,64", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--warm-steps", type=int, default=3,
                   help="decode steps before the measured ones (e.g. 96: past the clock throttling a prefill leaves)")
    p.add_argument("--attention-backend", default="auto")
    p.add_argument("--prefill-batch", default=[], type=lambda s: [int(x) for x in s.split(",") if int(x)],
                   help="also profile prefills of N x input_len tokens (a list: 1,16)")
    p.add_argument("--json-out", default=None, help="append every kernel of each profile as a JSON line (kernel_table.py)")
    p.add_argument("--trace-out", default=None, help="decode profiles: also write a chrome trace per batch size (FILE.b<B>.json)")
    a = p.parse_args()
    eng = Engine(model_path=a.model, dtype="bfloat16", skip_tokenizer_init=True, disable_radix_cache=True,
                 attention_backend=a.attention_backend, cuda_graph_max_bs=max(a.batch_sizes))
    r, sch = eng.runner, eng.scheduler
    print(f"== ours {os.path.basename(a.model.rstrip('/'))}  {torch.cuda.get_device_name()}  depth={r.default_loops}  "
          f"attn={r.attn_backend_name}  {r.cache_layout.summary()}  max_context_len={r.max_context_len}  "
          f"page={r.page_size}  graph_max_seq_len={getattr(r.attn_backend, 'graph_max_seq_len', None)}", flush=True)
    for b in a.batch_sizes:
        # enough tokens for the steps below: requests that cannot stop early (ignore_eos) reserve KV
        # for all of max_new_tokens, so a needlessly large value admits fewer than b of them
        sp = SamplingParams(max_new_tokens=max(512, a.warm_steps + 2 * a.steps + 8), temperature=0.0, ignore_eos=True)
        reqs = [Req(rid=f"{b}-{i}", origin_input_ids=ids, sampling_params=sp, num_loops=r.default_loops,
                    kv_policy=r.runtime.kv_policy) for i, ids in enumerate(make_prompts(b, a.input_len, r.vocab_size, b))]
        for q in reqs:
            sch.add_request(q)
        while any(len(q.output_ids) == 0 for q in reqs):
            sch.step()
        for _ in range(a.warm_steps):
            sch.step()
        if len(sch.running) != b:
            raise RuntimeError(f"{len(sch.running)} of {b} requests running: the KV pool holds fewer")
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(a.steps):
            sch.step()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) / a.steps * 1e3
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(a.steps):
                sch.step()
            torch.cuda.synchronize()
        if a.trace_out:
            prof.export_chrome_trace(f"{a.trace_out}.b{b}.json")
        names, times = collections.Counter(), collections.Counter()
        kernels = [e for e in prof.events() if e.device_type == CUDA]
        for e in kernels:
            names[e.name] += 1 / a.steps
            times[e.name] += e.time_range.elapsed_us() / a.steps
        report(f"ours B={b}", wall, names, times, excl_us=exclusive_times(kernels, a.steps), dump=a.json_out,
               seq=sequence(kernels, a.steps) if a.json_out else None)
        sch.abort(reqs)
    for n in a.prefill_batch:
        prefill(a, r, sch, n)
    print("\n== done", flush=True)


def prefill(a, r, sch, n):
    """n fresh prompts to their first token, twice (the first run warms the shapes)."""
    sp = SamplingParams(max_new_tokens=1, temperature=0.0, ignore_eos=True)
    for it in range(2):
        reqs = [Req(rid=f"pf{it}-{i}", origin_input_ids=ids, sampling_params=sp, num_loops=r.default_loops,
                    kv_policy=r.runtime.kv_policy) for i, ids in enumerate(make_prompts(n, a.input_len, r.vocab_size, 1000 + it))]
        for q in reqs:
            sch.add_request(q)
        torch.cuda.synchronize()
        ctx = profile(activities=[ProfilerActivity.CUDA]) if it == 1 else contextlib.nullcontext()
        t, steps = time.perf_counter(), 0
        with ctx as prof:
            while any(len(q.output_ids) == 0 for q in reqs):
                sch.step()
                steps += 1
            torch.cuda.synchronize()
        wall = (time.perf_counter() - t) * 1e3
        if it == 1:
            names, times = collections.Counter(), collections.Counter()
            kernels = [e for e in prof.events() if e.device_type == CUDA]
            for e in kernels:
                names[e.name] += 1
                times[e.name] += e.time_range.elapsed_us()
            excl = exclusive_times(kernels, 1)
            print(f"\n  prefill {n}x{a.input_len}: {steps} step(s), {n * a.input_len / (sum(excl.values()) / 1e6):.0f} tok/s "
                  "on the critical path (profiled wall below)", flush=True)
            report(f"ours prefill {n}x{a.input_len}", wall, names, times, top=24, excl_us=excl, dump=a.json_out,
                   seq=sequence(kernels, 1) if a.json_out else None)
        sch.abort(reqs)


if __name__ == "__main__":
    main()
