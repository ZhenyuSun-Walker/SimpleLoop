"""Long-context benchmark: first-token latency and decode speed at long prompts, one engine per process.

For every prompt length L of ``--contexts`` and batch size B of ``--batches``, B requests of L random tokens
arrive at once (no prefix-cache hits, greedy, ``ignore_eos``, ``--output-len`` tokens each) and every token is
timed when it reaches the caller (the serving suite's online drivers: SimpleLoop's scheduler stepped in
process, vLLM's ``AsyncLLM``, SGLang's ``Engine.async_generate``). Before the first batch of a length, one
untimed request of that length (kernels specialized by length compile there). Reports per (L, B):

  ttft_first / ttft_p50 / ttft_max   first-token latency of the first, median and last request (B = 1: a single
                                     request's TTFT; B > 1: the queue a burst of long prompts makes)
  itl_steady                         median gap between tokens once every request decodes (after the last first
                                     token): the decode step at batch B and context ~L
  decode_tok_s                       B / itl_steady, only when concurrent = B (else null: B requests did not
                                     decode together, and window_tokens / window_s, the tokens that arrived
                                     between the last first token and the last token, are what was observed)
  prefill_tok_s                      B * L / ttft_max
  concurrent                         requests decoding when the last first token arrives (< B: the engine did not
                                     hold all B at once, its KV pool or bound was too small)

A cell whose B requests cannot be held at once by the engine's KV pool (``kv_tokens`` < B * (L + output)) is
reported as not fitting and skipped. ``RESULT`` lines, and JSON lines with ``--json-out``.

  python -m simpleloop.bench text speed long-context MODEL_DIR --engine simpleloop|vllm|sglang --contexts 8192,32768
      [--batches 1,8,32] [--output-len 256] [--max-context N] [--set KEY=VALUE ...]
  (python scripts/bench_long_context.py takes the same arguments)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import time

from .. import schema
from ..common import OURS, int_list
from ..stats import cell_stats
from . import serving as bs  # (the engines' online drivers)

SUITE = dict(track="text", kind="speed", suite="long_context")

__all__ = ["cell_stats", "Ours", "Sglang", "run_vllm", "parser", "main", "bs", "SUITE"]


class Ours:
    def __init__(self, a):
        a.mode = "online"
        self.r = bs.SimpleLoopRunner(a)
        self.vocab, self.kv_tokens = self.r.vocab, self.r.kv_tokens
        run = self.r.engine.runner
        self.max_context = run.max_context_len
        self.info = self.r.info + f"  max_context_len={run.max_context_len}"

    def burst(self, prompts, out_len):
        _, times = self.r.online(prompts, [out_len] * len(prompts), 0.0, [0.0] * len(prompts))
        return times


class Sglang:
    def __init__(self, a):
        a.mode = "online"
        if a.max_context:
            import sglang as sgl

            orig = sgl.Engine

            def engine(**kw):  # the context window asked for (default: the checkpoint's)
                return orig(**kw, context_length=a.max_context)

            sgl.Engine = engine
        self.r = bs.SglangRunner(a)
        self.vocab, self.kv_tokens = self.r.vocab, self.r.kv_tokens
        self.max_context = a.max_context
        self.info = self.r.info

    def burst(self, prompts, out_len):
        _, times = self.r.online(prompts, [out_len] * len(prompts), 0.0, [0.0] * len(prompts))
        return times


def run_vllm(a, cells):
    """vLLM: one AsyncLLM for every cell, inside one event loop."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    a.mode = "online"
    runner = bs.VllmRunner(a)  # (online: only the arguments; the engine is built here)

    async def go():
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**runner._engine_kw(a)))
        try:
            cc = engine.vllm_config.cache_config
            kv = (cc.num_gpu_blocks or 0) * cc.block_size or None
            vocab = engine.model_config.get_vocab_size()

            async def burst(prompts, out_len):
                _, times = await runner._online(engine, prompts, [out_len] * len(prompts), 0.0, [0.0] * len(prompts))
                return times

            await cells(burst, vocab, kv, f"vllm kv_tokens={kv} max_model_len={a.max_model_len}")
        finally:
            engine.shutdown()

    asyncio.run(go())


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--engine", default=OURS, choices=[OURS, "vllm", "sglang"])
    p.add_argument("--contexts", default="8192,32768", type=int_list)
    p.add_argument("--batches", default="1,8,32", type=int_list)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--max-context", type=int, default=None,
                   help="context window: SimpleLoop max_context_len, vLLM max_model_len (default: longest + output + 16), "
                        "SGLang context_length")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-running", type=int, default=None, help="running bound of every engine (default: largest batch)")
    p.add_argument("--mem-fraction", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", default=None, help="append one result record per cell (JSON lines)")
    p.add_argument("--tag", default="")
    p.add_argument("--no-skip", action="store_true", help="run cells that do not fit the KV pool too")
    # simpleloop
    p.add_argument("--num-loops", type=int, default=None)
    p.add_argument("--kv-policy", default=None)
    p.add_argument("--chunked-prefill-size", type=int, default=None)
    p.add_argument("--max-total-tokens", type=int, default=None)
    p.add_argument("--page-size", type=int, default=None)
    p.add_argument("--attention-backend", default="auto")
    p.add_argument("--disable-cuda-graph", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--load-format", default=None, help="simpleloop: 'dummy' for random weights (smoke tests)")
    p.add_argument("--device", default=None)
    # vllm
    p.add_argument("--vllm-text-only", action="store_true")
    p.add_argument("--vllm-load-tokenizer", action="store_true")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    out_len = a.output_len
    settings = schema.jsonable(a)  # (as given, before the drivers' fields below)
    # the fields the serving suite's drivers read
    a.max_running = a.max_running or max(a.batches)
    a.cuda_graph_max_bs = None
    a.max_model_len = a.max_context or max(a.contexts) + out_len + 16
    if a.engine == OURS and a.max_context:
        a.set = [*a.set, f"max_context_len={a.max_context}"]
    for k in ("prefill_interleave_waiting", "prefill_refill_min", "schedule_conservativeness",
              "device_map", "tp_devices", "depth_mix"):
        setattr(a, k, None)
    for k in ("enable_mixed_chunk", "disable_windowed_kv", "trace_gc", "no_arrival_hook"):
        setattr(a, k, False)
    a.stop_ids, a.slow_steps, a.tp_size = None, 0, 1
    model = os.path.basename(a.model.rstrip("/"))

    async def cells(burst, vocab, kv, info):
        print(f"== {a.engine}  {model}  {a.tag}  {info}", flush=True)
        for L in a.contexts:
            rng = random.Random(a.seed + L)
            t = time.perf_counter()
            await burst([bs._tokens(rng, L, vocab)], 8)  # warm-up at this length
            print(f"  warm-up L={L}: {time.perf_counter() - t:.1f}s", flush=True)
            for B in a.batches:
                row = dict(engine=a.engine, model=model, tag=a.tag, context=L, batch=B, output_len=out_len, kv_tokens=kv)
                fits = kv is None or B * (L + out_len) <= kv
                if not fits and not a.no_skip:
                    row.update(fits=False)
                    print(f"  RESULT L={L} B={B} does not fit: kv_tokens={kv} < {B * (L + out_len)}", flush=True)
                else:
                    rng = random.Random(a.seed + 7919 * L + B)
                    prompts = [bs._tokens(rng, L, vocab) for _ in range(B)]
                    t = time.perf_counter()
                    times = await burst(prompts, out_len)
                    # (decode_tok_s: B / itl_steady when all B decoded together, else None; see cell_stats)
                    row.update(fits=fits, seconds=time.perf_counter() - t, **cell_stats(times, out_len))
                    row["prefill_tok_s"] = B * L / (row["ttft_max_ms"] / 1000)
                    decode = (f"{row['decode_tok_s']:.0f} tok/s" if row["decode_tok_s"] is not None else
                              f"n/a ({row['window_tokens']} tokens in {row['window_s']:.2f}s after the last first)")
                    print(f"  RESULT L={L} B={B} ttft_first={row['ttft_first_ms']:.0f} ttft_p50={row['ttft_p50_ms']:.0f} "
                          f"ttft_max={row['ttft_max_ms']:.0f} ms  itl_steady={row['itl_steady_ms']:.2f} ms "
                          f"(p50 {row['itl_p50_ms']:.2f}, p99 {row['itl_p99_ms']:.1f}, {row['steady_gaps']} gaps)  "
                          f"decode={decode}  prefill={row['prefill_tok_s']:.0f} tok/s  "
                          f"concurrent={row['concurrent']}/{B}", flush=True)
                schema.append(a.json_out, schema.stamp(row, **SUITE, settings=settings))

    if a.engine == "vllm":
        run_vllm(a, cells)
        return
    if a.engine == "sglang":
        _sglang_cells(cells, Sglang(a))
        return
    runner = Ours(a)

    async def sync_burst(prompts, n):
        return runner.burst(prompts, n)

    asyncio.run(cells(sync_burst, runner.vocab, runner.kv_tokens, runner.info))


def _sglang_cells(cells, runner):
    """SGLang answers on the event loop that served its first request: run the cells on that one."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    async def burst(prompts, n):  # (its online driver runs the loop itself; we are inside it)
        return await _sglang_burst(runner.r, prompts, n)

    loop.run_until_complete(cells(burst, runner.vocab, runner.kv_tokens, runner.info))


async def _sglang_burst(r, prompts, out_len):
    """``serving.SglangRunner.online`` without running the loop itself (we are inside it)."""
    times = [[] for _ in prompts]
    t0 = time.perf_counter()

    async def one(i):
        gen = await r.llm.async_generate(input_ids=prompts[i], sampling_params=r._sp(out_len, 0.0), stream=True)
        async for chunk in gen:
            now = time.perf_counter() - t0
            n = chunk["meta_info"]["completion_tokens"]
            if n > len(times[i]):
                times[i].extend([now] * (n - len(times[i])))

    await asyncio.gather(*(one(i) for i in range(len(prompts))))
    assert all(len(ts) == out_len for ts in times), [len(ts) for ts in times][:8]
    return times


if __name__ == "__main__":
    main()
