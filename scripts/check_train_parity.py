"""Real-checkpoint parity of the trainer's forward with the engine's prefill (bf16 envelope rule).

For each depth: the engine in float32 (reference backend) is the oracle; the engine's bf16 prefill
(default kernels) and the trainer's bf16 training forward (autograd on, so the reference ops, plus the
training attention) are both measured against it, and the training forward must be no further from it
than the engine is (KL and mean |d logprob| <= 1.5 x the engine's + a small floor), the rule of
tests/test_cuda.py::test_flashinfer_engine_error_within_bf16_envelope.

    python scripts/check_train_parity.py /models/Ouro-1.4B --depths 1,2,4
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

TEXTS = [
    "The mitochondrion is an organelle found in the cells of most eukaryotes. It uses aerobic respiration to "
    "generate adenosine triphosphate, which is used throughout the cell as a source of chemical energy.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n"
    "        a, b = b, a + b\n    return a\n\nprint([fibonacci(i) for i in range(10)])\n",
    "Question: A train travels 120 kilometres in 1.5 hours. What is its average speed in kilometres per hour? "
    "Answer: The average speed is distance divided by time, so 120 / 1.5 = 80 kilometres per hour.",
    "In 1905 Albert Einstein published four papers that changed physics: on the photoelectric effect, on "
    "Brownian motion, on special relativity, and on the equivalence of mass and energy.",
]


def _err(ref, got):
    r, g = torch.log_softmax(ref.double(), -1), torch.log_softmax(got.double(), -1)
    return float((r.exp() * (r - g)).sum(-1).mean()), float((r - g).abs().mean()), float((r.argmax(-1) == g.argmax(-1)).double().mean())


def report(out: dict) -> int:
    """Print the machine-readable result (one ``PARITY`` JSON line); the exit status: 0 when the check passed, 1
    when it did not (a release script that reads only the status must not take a failed check for a pass)."""
    print("PARITY " + json.dumps(out), flush=True)
    return 0 if bool(out.get("pass", False)) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--depths", default="")
    ap.add_argument("--repeat", type=int, default=3, help="copies of the texts per prompt (longer prompts)")
    ap.add_argument("--attention", default="auto")
    args = ap.parse_args()
    from simpleloop import Engine, ServerArgs
    from simpleloop.loop.runner import LoopRunner
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode
    from simpleloop.train.batch import TrainAttention, TrainBatch, needs_kv_reads, resolve_kernel
    from simpleloop.train.model_io import build_model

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

    def engine(dtype, **kw):
        return Engine(ServerArgs(model_path=args.model, device="cuda", dtype=dtype, max_total_tokens=16384,
                                 max_running_requests=4, max_loops=max_depth, disable_cuda_graph=True, **kw))

    from simpleloop.models.registry import get_model_class
    from simpleloop.utils.hf_config import load_hf_config
    from simpleloop.utils.tokenizer import load_tokenizer

    cfg = load_hf_config(args.model)
    spec = get_model_class(cfg.get("architectures")).get_loop_spec(cfg)
    depths = [int(x) for x in args.depths.split(",") if x] or sorted({spec.min_loops, spec.default_loops, spec.max_loops})
    max_depth = max(depths)
    tok = load_tokenizer(args.model)
    prompts = [tok.encode(" ".join([t] * args.repeat)) for t in TEXTS]
    e32 = engine("float32", attention_backend="torch_native")
    ref = {d: [full(e32, p, d) for p in prompts] for d in depths}
    del e32
    gc.collect()
    torch.cuda.empty_cache()
    e16 = engine("bfloat16")
    eng = {d: [full(e16, p, d) for p in prompts] for d in depths}
    backend = e16.runner.attn_backend_name
    del e16
    gc.collect()
    torch.cuda.empty_cache()
    model, _, _ = build_model(args.model, device="cuda", dtype=torch.bfloat16, max_loops=max_depth)
    head_dim = next(m for m in model.modules() if type(m).__name__ == "LoopAttention").head_dim
    kernel = resolve_kernel(args.attention, torch.device("cuda"), torch.bfloat16, head_dim)
    out = {"model": args.model, "engine_backend": backend, "train_kernel": kernel, "prompt_tokens": [len(p) for p in prompts],
           "depths": {}}
    ok = True
    for d in depths:
        b = TrainBatch.from_sequences(prompts, model.cache_layout, TrainAttention(kernel), device="cuda")
        b.keep_kv = needs_kv_reads(model.cache_layout)
        with torch.enable_grad():
            states = LoopRunner().run_train(model, b, d)
            logits = model.compute_logits(model.coda(states[-1], b)).float().detach().cpu()
        ours = logits.split(b.seq_lens)
        r_all, e_all, t_all = torch.cat(ref[d]), torch.cat(eng[d]), torch.cat(list(ours))
        kl_e, mean_e, agree_e = _err(r_all, e_all)
        kl_t, mean_t, agree_t = _err(r_all, t_all)
        kl_te, mean_te, agree_te = _err(e_all, t_all)
        passed = kl_t <= 1.5 * kl_e + 1e-4 and mean_t <= 1.5 * mean_e + 1e-3
        ok &= passed
        out["depths"][d] = {"engine_vs_fp32": {"kl": kl_e, "mean_abs_dlogp": mean_e, "argmax_agree": agree_e},
                            "train_vs_fp32": {"kl": kl_t, "mean_abs_dlogp": mean_t, "argmax_agree": agree_t},
                            "train_vs_engine_bf16": {"kl": kl_te, "mean_abs_dlogp": mean_te, "argmax_agree": agree_te},
                            "pass": passed}
        del states, logits
    out["pass"] = ok
    return report(out)


if __name__ == "__main__":
    sys.exit(main())
