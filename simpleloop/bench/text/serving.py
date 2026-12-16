"""High-concurrency benchmark: many requests, shared prefixes, Poisson arrivals.

Modes (random token prompts, ignore_eos, fixed lengths unless --range-ratio < 1; see below for
real text):
  offline  all --num-prompts requests are submitted at once; the engine keeps up to
           --max-running of them in flight. Reports output and total tok/s.
  prefix   --num-groups groups of --group-size requests; the requests of a group share
           a --prefix-len prompt prefix, followed by a --suffix-len unique suffix (0: the
           same prompt n times, as RL rollouts sample a prompt). Prefix caching is on.
  online   requests arrive as a Poisson process of --request-rate req/s. Reports TTFT,
           ITL (time between consecutive output tokens of a request) and end-to-end
           latency percentiles, plus throughput.

  python -m simpleloop.bench text speed serving MODEL_DIR --engine simpleloop|vllm|sglang --mode offline
      [--num-prompts 1024] [--input-len 1024] [--output-len 256] [--max-running 256]
  (python scripts/bench_serving.py takes the same arguments)

Real text: --prompts-file takes token prompts made once with the model's own tokenizer
(scripts/make_prompts_file.py) in place of the random ones (offline and online), and
--stop-at-eos lets a request end at the file's EOS / stop tokens, passed to every engine as
stop token ids. --output-len is then a cap: output lengths, and so the token counts behind
tok/s, are each engine's own (RESULT prints output_tokens and how many requests stopped early).

Every engine gets the same token prompts and lengths, the same --max-running bound and a
untimed warm-up of the same shapes on other prompts. vllm / sglang are imported only
when selected and run with their own defaults otherwise (prefix caching only in
``prefix`` mode, no checkpoint remote code).
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .. import schema
from ..common import OURS, conv as _conv, int_list
from ..engines import ours, sglang, vllm
from ..stats import latency_stats, pct
from ..workloads import (_len, _tokens, file_workload, lengths_ok, load_prompts_file, make_workload,  # noqa: F401
                         overlap, poisson_arrivals)

SimpleLoopRunner, VllmRunner, SglangRunner = ours.Serving, vllm.Serving, sglang.Serving
RUNNERS = {OURS: SimpleLoopRunner, "vllm": VllmRunner, "sglang": SglangRunner}
SUITE = dict(track="text", kind="speed", suite="serving")

__all__ = ["RUNNERS", "SimpleLoopRunner", "VllmRunner", "SglangRunner", "make_workload", "file_workload",
           "load_prompts_file", "lengths_ok", "overlap", "poisson_arrivals", "pct", "latency_stats", "_tokens", "_len",
           "_conv", "parser", "main", "SUITE"]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--engine", default=OURS, choices=sorted(RUNNERS))
    p.add_argument("--mode", default="offline", choices=["offline", "prefix", "online"])
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--num-prompts", type=int, default=1024)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--range-ratio", type=float, default=1.0, help="lengths uniform in [ratio*len, len]")
    p.add_argument("--prompts-file", default=None,
                   help="offline / online: token prompts of scripts/make_prompts_file.py (real text) instead of "
                        "random tokens; prompts over --input-len are skipped, --output-len caps the outputs")
    p.add_argument("--stop-at-eos", action="store_true",
                   help="requests end at an EOS / stop token (the prompts file's eos_token_ids or --stop-token-ids), "
                        "passed to every engine as stop token ids; default: ignore_eos, exactly --output-len tokens")
    p.add_argument("--stop-token-ids", default=None, type=int_list,
                   help="with --stop-at-eos: comma-separated token ids instead of the prompts file's")
    p.add_argument("--prefix-len", type=int, default=1024)
    p.add_argument("--suffix-len", type=int, default=0)
    p.add_argument("--num-groups", type=int, default=64)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--request-rate", type=float, default=8.0, help="online: requests per second")
    p.add_argument("--slow-steps", type=int, default=0, help="online, simpleloop: print the N slowest steps")
    p.add_argument("--trace-gc", action="store_true", help="online, simpleloop: print Python GC pauses over 20 ms")
    p.add_argument("--temperature", type=float, default=None, help="default: 0 (greedy), 1 in prefix mode")
    p.add_argument("--max-running", type=int, default=256)
    p.add_argument("--mem-fraction", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=None, help="vllm: default input+output+16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-prompts", type=int, default=None,
                   help="requests of the untimed warm-up (default: 2 x --max-running, at least 64; long prompts: fewer)")
    p.add_argument("--json-out", default=None, help="append the result record (JSON lines)")
    p.add_argument("--times-out", default=None, help="online: append every request's arrival and token times (JSON)")
    p.add_argument("--tag", default="")
    # simpleloop
    p.add_argument("--num-loops", type=int, default=None)
    p.add_argument("--depth-mix", default=None, type=int_list,
                   help="simpleloop only: each request's depth drawn uniformly from this list (e.g. 1,2,3,4); "
                        "max_loops is the largest")
    p.add_argument("--kv-policy", default=None)
    p.add_argument("--chunked-prefill-size", type=int, default=None)
    p.add_argument("--max-total-tokens", type=int, default=None)
    p.add_argument("--page-size", type=int, default=None)
    p.add_argument("--cuda-graph-max-bs", type=int, default=None, help="default: --max-running (simpleloop, sglang)")
    p.add_argument("--attention-backend", default="auto")
    p.add_argument("--disable-cuda-graph", action="store_true")
    p.add_argument("--enable-mixed-chunk", action="store_true")
    p.add_argument("--prefill-interleave-waiting", type=int, default=None, help="simpleloop: 0 = prefill always first")
    p.add_argument("--prefill-refill-min", type=int, default=None, help="simpleloop: 1 = refill freed slots at once")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="simpleloop: any other ServerArgs field, e.g. --set prefill_mixed_step=False (repeatable)")
    p.add_argument("--no-arrival-hook", action="store_true",
                   help="online, simpleloop: hand arrivals over between steps only (no late commit)")
    p.add_argument("--disable-windowed-kv", action="store_true")
    p.add_argument("--schedule-conservativeness", type=float, default=None)
    p.add_argument("--load-format", default=None, help="simpleloop: 'dummy' for random weights (smoke tests)")
    p.add_argument("--device", default=None)
    p.add_argument("--tp-size", type=int, default=1, help="tensor-parallel ranks (every engine)")
    p.add_argument("--tp-devices", default=None, help="simpleloop: the ranks' devices (ServerArgs.tp_devices)")
    p.add_argument("--device-map", default=None, help="simpleloop: a layer split over several devices (ServerArgs.device_map)")
    # vllm
    p.add_argument("--vllm-text-only", action="store_true")
    p.add_argument("--vllm-load-tokenizer", action="store_true")
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.slow_steps:  # also show the engine's INFO lines (graphs captured on first use)
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s.%(msecs)03d %(name)s: %(message)s", datefmt="%H:%M:%S")
    if a.temperature is None:
        a.temperature = 1.0 if a.mode == "prefix" else 0.0
    if a.prompts_file and a.mode == "prefix":
        p.error("--prompts-file: offline and online modes only")
    a.stop_ids = None  # no early stops: ignore_eos, fixed output lengths
    if a.stop_at_eos:
        a.stop_ids = a.stop_token_ids or (load_prompts_file(a.prompts_file).get("eos_token_ids") if a.prompts_file else None)
        if not a.stop_ids:
            p.error("--stop-at-eos needs stop token ids: a prompts file with eos_token_ids, or --stop-token-ids")
    longest = (a.prefix_len + a.suffix_len) if a.mode == "prefix" else a.input_len
    if a.max_model_len is None:
        a.max_model_len = longest + a.output_len + 16

    def workload(vocab, seed):
        prompts, out_lens = make_workload(a, vocab, seed)
        return prompts, out_lens

    def warm_set(vocab):  # same shapes, other prompts (no prefix-cache hits on the measured set)
        prompts, out_lens = workload(vocab, a.seed + 1000)
        n = min(len(prompts), a.warmup_prompts or max(2 * a.max_running, 64))
        return prompts[:n], [min(8, m) for m in out_lens[:n]], a.temperature, [0.0] * n

    def main_set(vocab):
        prompts, out_lens = workload(vocab, a.seed)
        arrivals = poisson_arrivals(len(prompts), a.request_rate, a.seed)
        return prompts, out_lens, a.temperature, arrivals

    t0 = time.perf_counter()
    runner = RUNNERS[a.engine](a)
    model = os.path.basename(a.model.rstrip("/"))
    row = dict(engine=a.engine, model=model, mode=a.mode, tag=a.tag, max_running=a.max_running,
               temperature=a.temperature, init_s=round(time.perf_counter() - t0, 1))
    if a.mode == "online" and a.engine == "vllm":
        (_, _), (dt, times) = runner.online_run(lambda v: warm_set(v), lambda v: main_set(v))
        prompts, out_lens, _, arrivals = main_set(runner.vocab)
        info = "vllm (AsyncLLM)"
    else:
        info = runner.info
        wp, wo, wt, wa = warm_set(runner.vocab)
        if a.mode == "online":
            runner.online(wp, wo, wt, wa)
        else:
            runner.offline(wp, wo, wt)
        prompts, out_lens, temp, arrivals = main_set(runner.vocab)
        if a.mode == "online":
            dt, times = runner.online(prompts, out_lens, temp, arrivals)
        else:
            dt, extra = runner.offline(prompts, out_lens, temp)
            row.update(extra)
    # the tokens each request produced (its requested length unless it may stop at EOS)
    got = [len(ts) for ts in times] if a.mode == "online" else row.pop("out_tokens", out_lens)
    n_in, n_out = sum(len(x) for x in prompts), sum(got)
    if a.stop_ids is not None:
        row.update(eos_stopped=sum(m < n for m, n in zip(got, out_lens)), stop_token_ids=list(a.stop_ids))
    if a.prompts_file:
        lens = sorted(len(x) for x in prompts)
        row.update(prompts_file=os.path.basename(a.prompts_file), input_len_p50=lens[len(lens) // 2],
                   input_len_max=lens[-1], **overlap(warm_set(runner.vocab)[0], prompts))
    row.update(num_requests=len(prompts), input_tokens=n_in, output_tokens=n_out, seconds=round(dt, 3),
               output_tok_s=n_out / dt, total_tok_s=(n_in + n_out) / dt, req_s=len(prompts) / dt,
               kv_tokens=getattr(runner, "kv_tokens", None))
    if a.mode == "prefix":
        row.update(prefix_len=a.prefix_len, suffix_len=a.suffix_len, group_size=a.group_size, num_groups=a.num_groups)
    else:
        row.update(input_len=a.input_len, output_len=a.output_len, range_ratio=a.range_ratio)
    if a.mode == "online":
        row.update(request_rate=a.request_rate, **latency_stats(arrivals, times))
        if a.times_out:  # every request's arrival, prompt length and token times (seconds from the run's start)
            with open(a.times_out, "a") as f:
                f.write(json.dumps(dict(engine=a.engine, model=model, tag=a.tag, arrivals=arrivals,
                                        input_lens=[len(x) for x in prompts], token_times=times)) + "\n")
    print(f"== {a.engine}  {model}  mode={a.mode} {a.tag}  {info}", flush=True)
    keys = ["num_requests", "seconds", "output_tok_s", "total_tok_s", "req_s", "peak_running", "mean_running",
            "retractions", "cached_tokens", "steps", "pipelined", "prefill_steps", "prefill_s", "prefill_tok_per_step", "prefill_tok_max",
            "ttft_p50_ms", "ttft_p99_ms", "itl_p50_ms", "itl_p99_ms", "e2e_p50_ms"]
    if a.prompts_file or a.stop_ids is not None:
        keys += ["input_tokens", "output_tokens", "eos_stopped", "warmup_overlap", "duplicate_prompts"]
    print("  RESULT " + "  ".join(f"{k}={row[k]:.1f}" if isinstance(row[k], float) else f"{k}={row[k]}"
                                  for k in keys if k in row), flush=True)
    schema.append(a.json_out, schema.stamp(row, **SUITE, settings=a))


if __name__ == "__main__":
    main()
