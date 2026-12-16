"""vLLM decode step (same engine settings as bench_throughput's VllmRunner), measured like
ours: requests are added to the engine, it is stepped until every prefill is done, then
a window of pure decode steps is timed and profiled; with --prefill-batch N also N fresh
prompts to their first token. The engine core runs in-process so torch.profiler sees
the kernels.

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python prof_vllm.py MODEL_DIR [--batch-sizes 1,64] [--prefill-batch 1,16]
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("REPO", os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "scripts")]
from bench_throughput import make_prompts  # noqa: E402
from prof_common import exclusive_times, report, sequence  # noqa: E402

CUDA = torch.autograd.DeviceType.CUDA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--batch-sizes", default="1,64", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--text-only", action="store_true", help="multimodal checkpoints: no image budget")
    p.add_argument("--load-tokenizer", action="store_true", help="models whose vLLM processor needs it")
    p.add_argument("--prefill-batch", default=[], type=lambda s: [int(x) for x in s.split(",") if int(x)],
                   help="also profile N x input_len prompts to their first token (a list: 1,16)")
    p.add_argument("--json-out", default=None, help="append every kernel of each profile as a JSON line (kernel_table.py)")
    a = p.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kw = {"limit_mm_per_prompt": {"image": 0}} if a.text_only else {}
    llm = LLM(model=a.model, dtype="bfloat16", seed=0, enable_prefix_caching=False, gpu_memory_utilization=0.85,
              max_model_len=a.input_len + a.output_len + 16, max_num_seqs=max(a.batch_sizes),
              trust_remote_code=False, skip_tokenizer_init=not a.load_tokenizer, **kw)
    cfg = llm.llm_engine.vllm_config
    cc = cfg.compilation_config
    print(f"== vllm {os.path.basename(a.model.rstrip('/'))}  {torch.cuda.get_device_name()}  "
          f"compile mode={getattr(cc, 'mode', getattr(cc, 'level', None))}  cudagraph_mode={getattr(cc, 'cudagraph_mode', None)}  "
          f"block_size={cfg.cache_config.block_size}  async_scheduling={getattr(cfg.scheduler_config, 'async_scheduling', None)}",
          flush=True)
    eng = llm.llm_engine
    vocab = eng.model_config.get_vocab_size()
    sp = SamplingParams(max_tokens=a.output_len, min_tokens=a.output_len, temperature=0.0, ignore_eos=True)
    for b in a.batch_sizes:
        prompts = make_prompts(b, a.input_len, vocab, b)
        # warm this batch size once through the normal path (compiles / autotunes per shape)
        llm.generate([TokensPrompt(prompt_token_ids=q) for q in prompts],
                     SamplingParams(max_tokens=8, min_tokens=8, temperature=0.0, ignore_eos=True), use_tqdm=False)
        ids = [f"p{b}-{i}" for i in range(b)]
        for rid, q in zip(ids, prompts):
            eng.add_request(rid, TokensPrompt(prompt_token_ids=q), sp)
        started: set[str] = set()
        while len(started) < b:  # every prefill done, every request has its first token
            for out in eng.step():
                if out.outputs and len(out.outputs[0].token_ids) > 0:
                    started.add(out.request_id)
        for _ in range(4):
            eng.step()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(a.steps):
            eng.step()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) / a.steps * 1e3
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            for _ in range(a.steps):
                eng.step()
            torch.cuda.synchronize()
        names, times = collections.Counter(), collections.Counter()
        kernels = [e for e in pr.events() if e.device_type == CUDA]
        for e in kernels:
            names[e.name] += 1 / a.steps
            times[e.name] += e.time_range.elapsed_us() / a.steps
        report(f"vllm B={b}", wall, names, times, excl_us=exclusive_times(kernels, a.steps), dump=a.json_out,
               seq=sequence(kernels, a.steps) if a.json_out else None)
        eng.abort_request(ids)
        while eng.has_unfinished_requests():
            eng.step()
    for n in a.prefill_batch:
        sp1 = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
        for it in range(2):  # the first run warms the shapes
            ids = [f"pf{it}-{i}" for i in range(n)]
            for rid, q in zip(ids, make_prompts(n, a.input_len, vocab, 1000 + it)):
                eng.add_request(rid, TokensPrompt(prompt_token_ids=q), sp1)
            torch.cuda.synchronize()
            ctx = profile(activities=[ProfilerActivity.CUDA]) if it == 1 else contextlib.nullcontext()
            t, steps, started = time.perf_counter(), 0, set()
            with ctx as pr:
                while len(started) < n:
                    for out in eng.step():
                        if out.outputs and len(out.outputs[0].token_ids) > 0:
                            started.add(out.request_id)
                    steps += 1
                torch.cuda.synchronize()
            wall = (time.perf_counter() - t) * 1e3
            if it == 1:
                names, times = collections.Counter(), collections.Counter()
                kernels = [e for e in pr.events() if e.device_type == CUDA]
                for e in kernels:
                    names[e.name] += 1
                    times[e.name] += e.time_range.elapsed_us()
                excl = exclusive_times(kernels, 1)
                print(f"\n  prefill {n}x{a.input_len}: {steps} step(s), "
                      f"{n * a.input_len / (sum(excl.values()) / 1e6):.0f} tok/s on the critical path", flush=True)
                report(f"vllm prefill {n}x{a.input_len}", wall, names, times, top=24, excl_us=excl, dump=a.json_out,
                   seq=sequence(kernels, 1) if a.json_out else None)
            while eng.has_unfinished_requests():
                eng.step()
    print("\n== done", flush=True)


if __name__ == "__main__":
    main()
