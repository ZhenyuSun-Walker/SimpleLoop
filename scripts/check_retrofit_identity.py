"""The retrofit's identity at initialisation on real weights: the converted checkpoint (gates at 0)
served by the engine at depth 1, 2 and 3 gives the dense base model's prefill logits and greedy
generations bit for bit (same process, same kernels: bf16, the default attention backend, CUDA graphs).
The dense engine runs first and is freed before the converted one starts (a 61 GB MoE fits one GPU twice
over only barely). ``--long-tokens N`` adds a prompt of N tokens (longer than a Mistral's sliding window).

    python scripts/check_retrofit_identity.py /models/Qwen3-1.7B-Base /ckpt/Qwen3-1.7B-loop-11-17
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?\nAnswer:",
    "def quicksort(arr):\n    \"\"\"Sort a list with quicksort.\"\"\"\n",
    "Photosynthesis is the process by which green plants",
    "The three laws of thermodynamics state that",
    "In machine learning, overfitting happens when",
    "import numpy as np\n\n# compute the eigenvalues of a symmetric matrix\n",
    "Once upon a time, in a village at the edge of a forest,",
]


def report(out: dict) -> int:
    """Print the machine-readable result (one ``IDENTITY`` JSON line); the exit status: 0 when the check passed, 1
    when it did not (a release script that reads only the status must not take a failed check for a pass)."""
    print("IDENTITY " + json.dumps(out), flush=True)
    return 0 if bool(out.get("pass", False)) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dense")
    ap.add_argument("converted")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--attention-backend", default="auto")
    ap.add_argument("--long-tokens", type=int, default=0, help="add a prompt of this many tokens")
    ap.add_argument("--max-total-tokens", type=int, default=32768)
    args = ap.parse_args()
    from simpleloop import Engine, ServerArgs
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode

    def full(engine, ids, depth):
        r = engine.runner
        req = Req(rid="p", origin_input_ids=list(ids), sampling_params=SamplingParams(), num_loops=depth,
                  kv_policy=r.runtime.kv_policy)
        req.req_pool_idx = r.req_to_token_pool.alloc()
        fb = build_forward_batch(r, ForwardMode.EXTEND, [req], [list(ids)], logits_mode="all")
        try:
            return r.forward(fb).float().cpu()
        finally:
            release_req_kv(r, req, fb.out_cache_loc, fb)
            r.req_to_token_pool.free(req.req_pool_idx)

    kw = dict(device="cuda", dtype="bfloat16", attention_backend=args.attention_backend,
              max_total_tokens=args.max_total_tokens, max_running_requests=16, mem_fraction_static=0.3)
    dense = Engine(ServerArgs(model_path=args.dense, **kw))
    ids = [dense.tokenizer.encode(p) for p in PROMPTS]
    if args.long_tokens:
        text = " ".join(PROMPTS)
        long = []
        while len(long) < args.long_tokens:
            long += dense.tokenizer.encode(text)
        ids.append(long[: args.long_tokens])
    sp = {"max_new_tokens": args.max_new_tokens, "temperature": 0.0}
    out = {"backend": dense.runner.attn_backend_name, "cuda_graphs": dense.runner.graph_runner is not None,
           "architecture": dense.runner.hf_config.get("architectures"), "prompt_tokens": [len(x) for x in ids],
           "depths": {}}
    ref_logits = [full(dense, x, 1) for x in ids]
    ref_gen = [o["output_ids"] for o in dense.generate(input_ids=ids, sampling_params=sp)]
    sample = dense.tokenizer.decode(ref_gen[1])[:200]
    del dense
    gc.collect()
    torch.cuda.empty_cache()
    conv = Engine(ServerArgs(model_path=args.converted, max_loops=3, **kw))
    out["loop_range"] = conv.runner.hf_config.get("loop_config")["loop_range"]
    out["converted_architecture"] = conv.runner.hf_config.get("architectures")
    ok = True
    for depth in (1, 2, 3):
        same_logits = all(torch.equal(full(conv, x, depth), r) for x, r in zip(ids, ref_logits))
        gen = [o["output_ids"] for o in conv.generate(input_ids=ids, sampling_params={**sp, "num_loops": depth})]
        same_gen = gen == ref_gen
        out["depths"][depth] = {"prefill_logits_bitwise": same_logits, "greedy_tokens_equal": same_gen,
                                "tokens_compared": sum(len(g) for g in gen)}
        ok &= same_logits and same_gen
    out["pass"] = ok
    out["sample"] = sample
    return report(out)


if __name__ == "__main__":
    sys.exit(main())
