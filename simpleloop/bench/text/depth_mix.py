"""Decode steps of batches that mix per-request depths, against the same requests at one depth.

For every batch size B and depth configuration, B requests (random token prompts of --input-len)
are prefilled, then --steps decode steps of the whole batch are timed (wall clock per step, after
--warm steps), and with --profile as many more under the PyTorch profiler (GPU kernel time per
step, kernels per step):

  mix     depths 1..max_loops (--mix), equal shares, in an interleaved submission order
  allD    every request at depth D (--uniform, e.g. 4,2)
  gD      the B / len(mix) requests of depth D alone (each depth group of ``mix`` run by itself)

``mix`` against ``all{max}`` is what a mixed batch costs over a uniform one; the sum of the groups'
step times is what one step per depth group would cost.

  python -m simpleloop.bench text speed depth-mix MODEL_DIR [--batch-sizes 16,64,256] [--input-len 1024]
      [--input-len-256 512] [--mix 1,2,3,4] [--uniform 4,2] [--groups] [--profile] [--eager]
      [--set KEY=VALUE ...] [--json-out FILE]
  (python scripts/bench_depth_mix.py takes the same arguments)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .. import schema
from ..common import OURS, conv as _conv, int_list
from ..workloads import make_prompts

SUITE = dict(track="text", kind="speed", suite="depth_mix")

__all__ = ["configs", "make_prompts", "_conv", "parser", "main", "SUITE"]


def configs(b: int, mix: list[int], uniform: list[int], groups: bool) -> list[tuple[str, list[int]]]:
    k = len(mix)
    out = [("mix", [mix[i % k] for i in range(b)])]
    out += [(f"all{d}", [d] * b) for d in uniform]
    if groups and b % k == 0:
        out += [(f"g{d}", [d] * (b // k)) for d in mix]
    return out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-sizes", default="16,64,256", type=int_list)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--input-len-256", type=int, default=512, help="prompt length from batch 256 on (KV memory)")
    p.add_argument("--mix", default="1,2,3,4", type=int_list)
    p.add_argument("--uniform", default="4,2", type=int_list)
    p.add_argument("--groups", action="store_true", help="also each depth group of the mix alone")
    p.add_argument("--only", default=None, help="comma-separated config names to run (default: all)")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--reps", type=int, default=2, help="timed passes per cell (the best counts)")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--eager", action="store_true", help="disable_cuda_graph=True")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--json-out", default=None, help="append one result record per cell (JSON lines)")
    return p


def main(argv=None) -> None:
    a = parser().parse_args(argv)

    import torch

    from simpleloop import Engine
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    max_b = max(a.batch_sizes)
    kw = dict(model_path=a.model, dtype=a.dtype, skip_tokenizer_init=True, disable_radix_cache=True,
              max_loops=max(a.mix + a.uniform), max_running_requests=max_b, cuda_graph_max_bs=max_b,
              disable_cuda_graph=a.eager)
    for s in a.set:
        k, v = s.split("=", 1)
        kw[k] = _conv(v)
    t0 = time.perf_counter()
    eng = Engine(**kw)
    startup = time.perf_counter() - t0
    eng.runner.bind_device()  # (this process only steps this engine: its device for good, e.g. --set device=cuda:1)
    r, sch = eng.runner, eng.scheduler
    gr = r.graph_runner
    print(f"== {OURS} from {sys.modules[OURS].__file__}")
    print(f"== {os.path.basename(a.model.rstrip('/'))}  default depth {r.default_loops}  max {r.max_loops}  "
          f"{r.cache_layout.summary()}  kv_tokens={r.max_total_tokens}  attn={r.attn_backend_name}  "
          f"graphs={gr is not None}  start-up {startup:.1f}s  extra={kw if a.set else ''}", flush=True)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    results = []
    seed = 0
    for b in a.batch_sizes:
        in_len = a.input_len if b < 256 else a.input_len_256
        for name, depths in configs(b, a.mix, a.uniform, a.groups):
            if a.only and name not in a.only.split(","):
                continue
            seed += 1
            n = len(depths)
            total = a.warm + a.reps * a.steps * (2 if a.profile else 1) + 8
            sp = SamplingParams(max_new_tokens=total, temperature=0.0, ignore_eos=True)
            prompts = make_prompts(n, in_len, r.vocab_size, seed)
            reqs = [Req(rid=f"{b}-{name}-{i}", origin_input_ids=ids, sampling_params=sp, num_loops=d,
                        kv_policy=r.runtime.kv_policy) for i, (ids, d) in enumerate(zip(prompts, depths))]
            for q in reqs:
                sch.add_request(q)
            while any(len(q.output_ids) == 0 for q in reqs):
                sch.step()
            for _ in range(a.warm):
                sch.step()
            if len(sch.running) != n:
                raise RuntimeError(f"{len(sch.running)} of {n} requests running: the KV pool holds fewer")
            walls = []
            for _ in range(a.reps):
                sync()
                t = time.perf_counter()
                for _ in range(a.steps):
                    sch.step()
                sync()
                walls.append((time.perf_counter() - t) / a.steps)
            wall = min(walls)
            res = dict(batch=b, config=name, n=n, depths=sorted(set(depths)), input_len=in_len,
                       wall_ms=1e3 * wall, walls_ms=[round(1e3 * w, 3) for w in walls], eager=a.eager)
            if a.profile:
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(a.steps):
                        sch.step()
                    sync()
                kern = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
                avgs = prof.key_averages()
                gpu = sum(getattr(e, "self_device_time_total", 0) for e in avgs) / 1e3 / a.steps
                res.update(gpu_ms=gpu, kernels=len(kern) / a.steps)
                top = sorted(avgs, key=lambda e: getattr(e, "self_device_time_total", 0), reverse=True)[:8]
                res["gpu_top"] = [(e.key[:60], round(getattr(e, "self_device_time_total", 0) / 1e3 / a.steps, 3),
                                   e.count // a.steps) for e in top]
                ctop = sorted(avgs, key=lambda e: e.self_cpu_time_total, reverse=True)[:6]
                res["cpu_top"] = [(e.key[:60], round(e.self_cpu_time_total / 1e3 / a.steps, 3)) for e in ctop]
            sch.abort(reqs)
            while sch.has_work():
                sch.step()
            tok_s = n / wall
            prof_txt = (f" | GPU {res['gpu_ms']:.2f} ms ({100 * res['gpu_ms'] / res['wall_ms']:.0f}%), "
                        f"{res['kernels']:.0f} kernels" if a.profile else "")
            print(f"  B={b:<3d} {name:<5s} n={n:<3d} step {res['wall_ms']:7.2f} ms ({tok_s:8.0f} tok/s) "
                  f"[{' '.join(f'{w:.2f}' for w in res['walls_ms'])}]{prof_txt}", flush=True)
            print("RESULT " + json.dumps(res), flush=True)
            results.append(res)
    if gr is not None:
        print(f"== graphs: decode {len(gr.graphs)} {sorted(gr.graphs)}", flush=True)
    schema.append(a.json_out, [schema.stamp(res, **SUITE, engine=OURS, model=a.model, settings=a) for res in results])
    summary = {}
    for res in results:
        summary.setdefault(res["batch"], {})[res["config"]] = res["wall_ms"]
    for b, cells in summary.items():
        groups = [v for k, v in cells.items() if k.startswith("g")]
        extra = f"  groups summed {sum(groups):.2f} ms" if groups else ""
        top = f"all{max(a.mix)}"
        rel = f"  mix / {top} = {cells['mix'] / cells[top]:.2f}" if "mix" in cells and top in cells else ""
        print(f"SUMMARY B={b}: " + "  ".join(f"{k} {v:.2f}" for k, v in cells.items()) + extra + rel, flush=True)


if __name__ == "__main__":
    main()
