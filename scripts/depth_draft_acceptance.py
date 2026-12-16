"""Depth-draft acceptance on real checkpoints.

Question: on the trajectory the depth-R model generates, how often does the *same
weights run at depth d < R* predict the same next token (greedy) / how much probability
mass do the two distributions share (speculative sampling at T=1)?

Everything is teacher-forced: one uncached prefill of prompt+continuation per depth, so
the numbers are the per-position acceptance probabilities of a depth-d self-draft.

  python scripts/depth_draft_acceptance.py MODEL_DIR --targets 4 [--new-tokens 192]

Results (2026-11-26, H200) are in docs/user_guide/speculative_decoding.md, "Depth-draft acceptance".
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

REPO = os.environ.get("REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from simpleloop import Engine  # noqa: E402
from simpleloop.managers.io_struct import SamplingParams  # noqa: E402
from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv  # noqa: E402
from simpleloop.model_executor.forward_batch import ForwardMode  # noqa: E402

PROMPTS = [
    # prose
    "The history of the Roman Empire began when",
    "In a small village at the edge of the forest, there lived",
    "The main differences between supervised and unsupervised learning are",
    "Once upon a time, a curious robot discovered",
    # code
    'def quicksort(arr):\n    """Sort a list using quicksort."""\n',
    "import numpy as np\n\ndef softmax(x):\n",
    "class LinkedList:\n    def __init__(self):\n",
    "// C program to reverse a string\n#include <stdio.h>\n",
    # math / reasoning
    "Question: A rectangle has a perimeter of 30 cm and its length is twice its width. What is its area?\nAnswer: Let the width be w.",
    "Question: What is the sum of the first 20 positive odd numbers?\nAnswer:",
    "To solve the equation 3x + 7 = 25, we first",
    "Question: If 5 machines make 5 widgets in 5 minutes, how long do 100 machines need to make 100 widgets?\nAnswer:",
    # explanations / Q&A
    "Q: Why is the sky blue?\nA:",
    "Explain how a hash table works in simple terms:",
    "Summarize the plot of Romeo and Juliet in three sentences:",
    "List three benefits of regular exercise:\n1.",
]


@torch.no_grad()
def logits_at(engine, ids: list[int], depth: int) -> torch.Tensor:
    """[T, V] float logits of one uncached prefill at the given depth."""
    runner = engine.runner
    req = Req("probe", list(ids), SamplingParams(), depth, runner.runtime.kv_policy)
    req.req_pool_idx = runner.req_to_token_pool.alloc()
    fb = build_forward_batch(runner, ForwardMode.EXTEND, [req], [list(ids)], logits_mode="all")
    try:
        runner.attn_backend.init_forward_metadata(fb)
        hidden = runner.loop_runner.run(runner.model, fb)
        return runner.model.compute_logits(hidden).float()[:, : runner.vocab_size]
    finally:
        release_req_kv(runner, req, fb.out_cache_loc, fb)
        runner.req_to_token_pool.free(req.req_pool_idx)


def step_ms(engine, depth: int, n1: int = 8, n2: int = 72, reps: int = 3) -> float:
    """Batch-1 decode latency per token at this depth (CUDA graph replay + scheduler)."""

    def sp(n):
        return {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True, "num_loops": depth}

    prompt = "The history of"
    engine.generate(prompt, sp(n1))  # captures the graph for this depth
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        engine.generate(prompt, sp(n1))
        torch.cuda.synchronize()
        a = time.perf_counter() - t
        t = time.perf_counter()
        engine.generate(prompt, sp(n2))
        torch.cuda.synchronize()
        b = time.perf_counter() - t
        best = min(best, (b - a) / (n2 - n1))
    return best * 1e3


def runs_from(match: list[bool]) -> list[int]:
    """run[s] = number of consecutive matches starting at position s."""
    run = [0] * len(match)
    nxt = 0
    for s in range(len(match) - 1, -1, -1):
        nxt = nxt + 1 if match[s] else 0
        run[s] = nxt
    return run


def fit_cost(t_by_depth: dict[int, float]) -> tuple[float, float]:
    """T(d) = f + c*d by least squares."""
    ds = sorted(t_by_depth)
    n = len(ds)
    sx = sum(ds)
    sy = sum(t_by_depth[d] for d in ds)
    sxx = sum(d * d for d in ds)
    sxy = sum(d * t_by_depth[d] for d in ds)
    c = (n * sxy - sx * sy) / (n * sxx - sx * sx) if n > 1 else t_by_depth[ds[0]] / ds[0]
    f = (sy - c * sx) / n
    return f, c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--targets", default="4", help="comma-separated target depths R")
    ap.add_argument("--new-tokens", type=int, default=192)
    ap.add_argument("--temperature", type=float, default=0.8, help="for the sampled-trajectory pass")
    ap.add_argument("--max-k", type=int, default=5)
    args = ap.parse_args()
    targets = [int(x) for x in args.targets.split(",")]

    engine = Engine(model_path=args.model, device="cuda", dtype="bfloat16", max_loops=max(targets),
                    disable_radix_cache=True, max_total_tokens=65536, max_running_requests=32,
                    cuda_graph_max_bs=16, allow_untrained_loop_config=True)
    r = engine.runner
    print(f"== {os.path.basename(args.model.rstrip('/'))}  {torch.cuda.get_device_name()}  kv_policy={r.runtime.kv_policy}  "
          f"default_loops={r.default_loops}  spec={r.loop_spec}", flush=True)
    prompt_ids = [engine.tokenizer.encode(p) for p in PROMPTS]

    # --- batch-1 decode latency per depth: T(d) = f + c*d
    t_step = {d: step_ms(engine, d) for d in range(1, max(targets) + 1)}
    f, c = fit_cost(t_step)
    print("  decode ms/token at batch 1: " + "  ".join(f"d={d}: {t:.2f}" for d, t in t_step.items())
          + f"   fit: fixed={f:.2f} ms + {c:.2f} ms/loop", flush=True)

    for R in targets:
        for traj, temp in (("greedy", 0.0), ("sampled", args.temperature)):
            outs = engine.generate(
                PROMPTS,
                [{"max_new_tokens": args.new_tokens, "temperature": temp, "ignore_eos": True, "num_loops": R}] * len(PROMPTS),
            )
            conts = [o["output_ids"] for o in outs]
            depths = list(range(1, R))
            acc = {d: {"match": [], "alpha": [], "runs": []} for d in depths}
            for ids, cont in zip(prompt_ids, conts):
                full = ids + cont
                p0, n = len(ids), len(cont)
                lg_r = logits_at(engine, full, R)[p0 - 1 : p0 - 1 + n]
                a_r = lg_r.argmax(-1)
                p_r = torch.softmax(lg_r, -1)
                for d in depths:
                    lg_d = logits_at(engine, full, d)[p0 - 1 : p0 - 1 + n]
                    m = (lg_d.argmax(-1) == a_r)
                    alpha = torch.minimum(torch.softmax(lg_d, -1), p_r).sum(-1)
                    acc[d]["match"] += m.tolist()
                    acc[d]["alpha"] += alpha.tolist()
                    acc[d]["runs"] += runs_from(m.tolist())
                del lg_r, p_r
            print(f"\n  target depth R={R}, {traj} trajectory ({len(PROMPTS)} prompts x {args.new_tokens} tokens)", flush=True)
            hdr = "    d | top-1 agree | spec-sampling accept (T=1) |"
            if traj == "greedy":
                hdr += "  E[accepted tokens | k=1..%d]  | speedup est. (best k): resume / classic" % args.max_k
            print(hdr)
            for d in depths:
                a = acc[d]
                ag = sum(a["match"]) / len(a["match"])
                al = sum(a["alpha"]) / len(a["alpha"])
                line = f"    {d} |    {ag:6.1%}   |          {al:6.1%}            |"
                if traj == "greedy":
                    runs = a["runs"]
                    ek = [sum(min(k, x) for x in runs) / len(runs) for k in range(1, args.max_k + 1)]
                    line += "  " + " ".join(f"{e:.2f}" for e in ek) + "  |"
                    base = t_step[R]
                    best_res = best_cls = (0.0, 0)
                    for k in range(1, args.max_k + 1):
                        e = ek[k - 1]
                        p_short = sum(1 for x in runs if x < k) / len(runs)
                        t_draft = k * t_step[d]
                        # classic: verify at full depth, +1 bonus token
                        cls = ((1 + e) * base / (t_draft + t_step[R]), k)
                        # resume: verify only loops d..R-1 from the draft's stored states; no bonus token
                        res = ((e + p_short) * base / (t_draft + f + c * (R - d)), k)
                        best_cls = max(best_cls, cls)
                        best_res = max(best_res, res)
                    line += f" {best_res[0]:.2f}x (k={best_res[1]}) / {best_cls[0]:.2f}x (k={best_cls[1]})"
                print(line, flush=True)
    print("\n== done", flush=True)


if __name__ == "__main__":
    main()
