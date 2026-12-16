"""Where does a decode step go? GPU busy time vs wall time, kernel count, top ops.

  python scripts/profile_decode.py MODEL_DIR [--batch-sizes 1,64] [--input-len 1024] [--steps 8]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from bench_throughput import make_prompts  # noqa: E402

from simpleloop import Engine  # noqa: E402
from simpleloop.managers.io_struct import SamplingParams  # noqa: E402
from simpleloop.managers.schedule_batch import Req  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-sizes", default="1,64", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=8)
    a = p.parse_args()

    eng = Engine(model_path=a.model, dtype=a.dtype, skip_tokenizer_init=True, disable_radix_cache=True)
    r, sch = eng.runner, eng.scheduler
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    print(f"== {os.path.basename(a.model.rstrip('/'))}  depth={r.default_loops}  {r.cache_layout.summary()}")
    for b in a.batch_sizes:
        # enough tokens for the steps below: requests that cannot stop early (ignore_eos) reserve KV
        # for all of max_new_tokens, so a needlessly large value admits fewer than b of them
        sp = SamplingParams(max_new_tokens=512, temperature=0.0, ignore_eos=True)
        reqs = [Req(rid=f"{b}-{i}", origin_input_ids=ids, sampling_params=sp, num_loops=r.default_loops,
                    kv_policy=r.runtime.kv_policy) for i, ids in enumerate(make_prompts(b, a.input_len, r.vocab_size, b))]
        for q in reqs:
            sch.add_request(q)
        while any(len(q.output_ids) == 0 for q in reqs):
            sch.step()
        for _ in range(2):  # warm decode shapes
            sch.step()
        if len(sch.running) != b:
            raise RuntimeError(f"{len(sch.running)} of {b} requests running: the KV pool holds fewer")
        sync()
        t = time.perf_counter()
        for _ in range(a.steps):  # wall time without profiler overhead
            sch.step()
        sync()
        wall = (time.perf_counter() - t) / a.steps
        with profile(activities=acts) as prof:
            for _ in range(a.steps):
                sch.step()
            sync()
        kern = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        avgs = prof.key_averages()
        gpu = sum(getattr(e, "self_device_time_total", 0) for e in avgs) / 1e3 / a.steps  # ms of kernel time
        n = len(kern) / a.steps
        print(f"  B={b:<3d} wall {1e3 * wall:7.1f} ms/step | GPU busy {gpu:6.1f} ms ({100 * gpu / (1e3 * wall):4.1f}%) | "
              f"{n:7.0f} kernels/step ({1e3 * wall * 1e3 / max(n, 1):5.1f} us wall per kernel)")
        top = sorted(avgs, key=lambda e: e.self_cpu_time_total, reverse=True)[:6]
        print("        top CPU ops: " + ", ".join(f"{e.key}({e.self_cpu_time_total / 1e3 / a.steps:.1f}ms)" for e in top))
        gpu_top = sorted(avgs, key=lambda e: getattr(e, "self_device_time_total", 0), reverse=True)[:10]
        print("        top GPU ops: " + ", ".join(
            f"{e.key[:48]}({getattr(e, 'self_device_time_total', 0) / 1e3 / a.steps:.2f}ms x{e.count // a.steps})" for e in gpu_top))
        sch.abort(reqs)  # drain


if __name__ == "__main__":
    main()
