"""Validate a real looped checkpoint: strict load, generation at each depth, and
prefill logits against an independent implementation.

Oracle per architecture:
* dory           -> HF transformers' native DoryForCausalLM (fp32)
* inkling        -> HF transformers' native Inkling2LoopForConditionalGeneration (bf16); with
  --images DIR also the vision path: image rows against HF's vision tower in fp32 (and bf16),
  and the logits of chat prompts with an image against HF fed our image rows (the language model
  and the merge) and HF with its own tower
* ouro/nanbeige/iquest -> the dense references in tests/reference_models.py, fed
  the raw checkpoint (or, with --ref-from-engine, views of the engine's weights so a
  40B model does not need a second copy on the GPU)

Usage:
  python scripts/check_real_model.py MODEL_DIR --arch ouro [--dtype float32] [--depths 1,2,4]
  python scripts/check_real_model.py MODEL_DIR --arch inkling --dtype bfloat16 --expert-precision dequantized \
      --images DIR [--max-images 6]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from conftest import full_logits  # noqa: E402
from reference_models import REFERENCES  # noqa: E402

from simpleloop import Engine  # noqa: E402
from simpleloop.model_executor.weight_utils import iterate_safetensors  # noqa: E402
from simpleloop.models.registry import get_model_class  # noqa: E402
from simpleloop.utils.hf_config import load_hf_config  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Question: If a train travels 60 km in 1.5 hours, what is its average speed?\nAnswer:",
]


def engine_views(model) -> dict[str, torch.Tensor]:
    """HF-named views of the engine's (fused) parameters; no copies."""
    sd = {}
    for name, p in model.named_parameters():
        if ".qkv_proj." in name:
            mod = model.get_submodule(name.split(".qkv_proj.")[0] + ".qkv_proj")
            for part, t in zip("qkv", p.split([mod.q_size, mod.kv_size, mod.kv_size], 0)):
                sd[name.replace(".qkv_proj.", f".{part}_proj.")] = t
        elif ".gate_up_proj." in name:
            g, u = p.chunk(2, 0)
            sd[name.replace(".gate_up_proj.", ".gate_proj.")] = g
            sd[name.replace(".gate_up_proj.", ".up_proj.")] = u
        else:
            sd[name] = p
    if "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return sd


def compare(tag: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    """Distribution-level agreement; max|dlogit| alone over-weights tokens with ~0 mass."""
    got, ref = got.double().cpu(), ref.double().cpu()
    lp_g, lp_r = torch.log_softmax(got, -1), torch.log_softmax(ref, -1)
    kl = torch.sum(lp_r.exp() * (lp_r - lp_g), -1)  # per position
    top = ref.argmax(-1, keepdim=True)
    d_top = (lp_g.gather(-1, top) - lp_r.gather(-1, top)).abs()
    agree = (got.argmax(-1) == ref.argmax(-1)).double().mean().item()
    print(
        f"  [{tag}] argmax agree={agree:.4f}  KL mean={kl.mean():.1e} max={kl.max():.1e}  "
        f"max|dlogp(top1)|={d_top.max():.1e}  max|dlogit|={(got - ref).abs().max():.1e}"
    )


@torch.no_grad()
def full_hidden(engine, ids: list[int], depth: int) -> torch.Tensor:
    """Final hidden states (input of the LM head) from one uncached prefill."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode

    runner = engine.runner
    req = Req("probe", list(ids), SamplingParams(), depth, runner.runtime.kv_policy)
    req.req_pool_idx = runner.req_to_token_pool.alloc()
    fb = build_forward_batch(runner, ForwardMode.EXTEND, [req], [list(ids)], logits_mode="all")
    try:
        runner.attn_backend.init_forward_metadata(fb)
        return runner.loop_runner.run(runner.model, fb).cpu()
    finally:
        release_req_kv(runner, req, fb.out_cache_loc, fb)
        runner.req_to_token_pool.free(req.req_pool_idx)


def _kl(got: torch.Tensor, ref: torch.Tensor) -> str:
    got, ref = got.double().cpu(), ref.double().cpu()
    lp_g, lp_r = torch.log_softmax(got, -1), torch.log_softmax(ref, -1)
    kl = torch.sum(lp_r.exp() * (lp_r - lp_g), -1)
    return f"KL mean {kl.mean():.1e} max {kl.max():.1e}, argmax {(got.argmax(-1) == ref.argmax(-1)).double().mean():.3f}"


@torch.no_grad()
def check_images(engine, hf, args) -> None:
    """Inkling 2 Mini's vision path against HF's native model (``--images``): image rows against HF's
    tower in fp32 (the oracle: both fed our pixels) next to HF's tower in bf16; the logits of a chat
    prompt with an image against HF fed our image rows (the language model and the merge), against HF
    with its own tower, and HF's tower against our rows (what a bf16-level change of the image rows
    moves); a greedy generation per image."""
    import copy

    from transformers.modeling_outputs import BaseModelOutputWithPooling

    from simpleloop.models.inkling2_vision import normalize_pixels
    from simpleloop.multimodal import PAD_BASE, expand_prompt, make_item

    tower = engine.runner.model.model.visual
    spec = engine.image_spec
    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    files = files[: args.max_images]
    hf32 = copy.deepcopy(hf.model.vision_tower).float()
    print(f"  vision: {len(files)} images from {args.images}; HF's tower in fp32 is the oracle (our pixels)")
    for f in files:
        item = make_item(os.path.join(args.images, f), spec)
        rows, cols = item.grid
        c = spec.cell
        px = normalize_pixels(tower._pixels(item, torch.device("cuda")))
        pv = px.view(rows, c, cols, c, 3).permute(0, 2, 1, 3, 4).reshape(rows * cols, c, c, 3)
        grid = torch.tensor([[1, rows, cols]])
        oracle = hf32(pixel_values=pv.float(), image_grid_thw=grid).pooler_output.double()
        h16 = hf.model.vision_tower(pixel_values=pv, image_grid_thw=grid).pooler_output.double()
        ours = tower.encode([item])[0].double()

        def rel(a):
            return f"{float((a - oracle).norm() / oracle.norm()):.2e}"

        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in detail."}]}]
        ids = list(engine.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False))
        placed = make_item(item, spec)
        full = expand_prompt(ids, [placed], spec)
        got = _image_logits(engine, full, [placed])
        hf_ids = torch.tensor([[spec.image_token_id if t >= PAD_BASE else t for t in full]], device="cuda")
        mm = {"image": BaseModelOutputWithPooling(pooler_output=(ours.to(hf.dtype),))}
        ref_ours = hf(input_ids=hf_ids, mm_encoder_outputs=mm).logits[0].float()
        ref_hf = hf(input_ids=hf_ids, pixel_values=pv, image_grid_thw=grid).logits[0].float()
        after = full.index(placed.pad_id) + placed.length
        out = engine.generate(input_ids=ids, image_data=item, sampling_params={"max_new_tokens": 48, "temperature": 0.0})
        print(f"  [{f}: {cols * c}x{rows * c} cells {rows}x{cols}, {len(full)} tokens]\n"
              f"    image rows vs fp32 oracle: ours rel {rel(ours)}, HF bf16 rel {rel(h16)}\n"
              f"    logits after the image, ours vs HF fed our rows: {_kl(got[after:], ref_ours[after:])}\n"
              f"    logits after the image, ours vs HF's own tower:  {_kl(got[after:], ref_hf[after:])}\n"
              f"    HF's own tower vs HF fed our rows (envelope):    {_kl(ref_ours[after:], ref_hf[after:])}\n"
              f"    -> {out['text'][:160]!r}")


def _image_logits(engine, ids: list[int], items) -> torch.Tensor:
    """Logits at every position of one uncached prefill of an expanded prompt with images."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode

    runner = engine.runner
    req = Req("probe", list(ids), SamplingParams(), runner.default_loops, runner.runtime.kv_policy, mm_items=items)
    req.req_pool_idx = runner.req_to_token_pool.alloc()
    fb = build_forward_batch(runner, ForwardMode.EXTEND, [req], [list(ids)], logits_mode="all")
    try:
        return runner.forward(fb).cpu()
    finally:
        release_req_kv(runner, req, fb.out_cache_loc, fb)
        runner.req_to_token_pool.free(req.req_pool_idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--arch", required=True, choices=["ouro", "nanbeige", "iquest", "dory", "inkling"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--depths", default=None, help="comma-separated; default: checkpoint default only")
    ap.add_argument("--max-total-tokens", type=int, default=32768)
    ap.add_argument("--ref-from-engine", action="store_true")
    ap.add_argument("--chat", action="store_true", help="wrap prompts in the ChatML template")
    ap.add_argument("--long-prompt-tokens", type=int, default=1500, help="prefill length for the logits check")
    ap.add_argument("--attention-backend", default="auto")
    ap.add_argument("--disable-cuda-graph", action="store_true")
    ap.add_argument("--disable-fused-kernels", action="store_true", help="reference PyTorch ops (no Triton/FlashInfer)")
    ap.add_argument("--expert-precision", default="checkpoint", choices=["checkpoint", "dequantized"],
                    help="Inkling's NVFP4 / MXFP8 experts (see ServerArgs.expert_precision)")
    ap.add_argument("--images", default=None, help="inkling: a folder of images for the vision checks")
    ap.add_argument("--max-images", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    hf_config = load_hf_config(args.model)
    spec = get_model_class(hf_config.get("architectures")).get_loop_spec(hf_config)
    depths = [int(x) for x in args.depths.split(",")] if args.depths else [spec.default_loops]
    engine = Engine(model_path=args.model, device="cuda", dtype=args.dtype, max_loops=max(depths),
                    attention_backend=args.attention_backend, disable_cuda_graph=args.disable_cuda_graph,
                    disable_fused_kernels=args.disable_fused_kernels, expert_precision=args.expert_precision,
                    max_total_tokens=args.max_total_tokens, max_running_requests=32)
    print(f"== {args.model}\n  {engine.runner.cache_layout.summary()}  attn={engine.runner.attn_backend_name}  "
          f"cuda_graph={engine.runner.graph_runner is not None}  spec={spec}  load={time.time() - t0:.1f}s  "
          f"gpu mem={torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    prompts = PROMPTS
    if args.chat and getattr(engine.tokenizer, "chat_template", None):
        questions = ["What is the capital of France?", "Write a Python function that returns the n-th Fibonacci number.",
                     "If a train travels 60 km in 1.5 hours, what is its average speed?"]
        prompts = [engine.tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                        add_generation_prompt=True) for q in questions]
    elif args.chat:  # ChatML (IQuest / Qwen-style instruct checkpoints)
        system = "<|im_start|>system\nYou are LoopCoder, a helpful assistant developed by IQuest.<|im_end|>\n"
        prompts = [
            f"{system}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
            for q in ["What is the capital of France?", "Write a Python function that returns the n-th Fibonacci number.",
                      "If a train travels 60 km in 1.5 hours, what is its average speed?"]
        ]
    for d in depths:
        t = time.time()
        outs = engine.generate(prompts, [{"max_new_tokens": 48, "temperature": 0.0, "num_loops": d}] * len(prompts))
        n = sum(len(o["output_ids"]) for o in outs)
        print(f"  --- num_loops={d}  ({n} tokens in {time.time() - t:.1f}s)")
        for p, o in zip(prompts, outs):
            print(f"    {p[-60:]!r} -> {o['text']!r}")

    # Long prompt so sliding-window layers are exercised (Dory window = 1024).
    text = " ".join(f"Item {i}: the value of item {i} is {i * 7 % 13}." for i in range(400))
    ids = engine.tokenizer.encode(text)[: args.long_prompt_tokens]
    print(f"  logits check on a {len(ids)}-token prompt")
    ref_dtype = torch.float64 if args.dtype == "float64" else torch.float32
    if args.arch == "dory":
        from transformers import DoryForCausalLM

        hf = DoryForCausalLM.from_pretrained(args.model, dtype=ref_dtype).cuda().eval()
        for d in depths:
            hf.config.n_recurrent_loops = d
            with torch.no_grad():
                out = hf(torch.tensor([ids], device="cuda"), output_hidden_states=True)
            compare(f"depth {d} vs HF native", full_logits(engine, ids, d), out.logits[0])
            # Unit-sphere hidden states before Dory's per-token logit scale.
            h_ref = out.hidden_states[-1][0].double().cpu()
            h_got = full_hidden(engine, ids, d).double()
            cos = torch.nn.functional.cosine_similarity(h_got, h_ref, dim=-1)
            print(f"    final hidden: max|dh|={(h_got - h_ref).abs().max():.1e}  min cos={cos.min():.8f}  "
                  f"|h| ref={h_ref.norm(dim=-1).mean():.4f} ours={h_got.norm(dim=-1).mean():.4f}")
            scale = (hf.lm_head.logit_scale.double().abs() / hf.config.initializer_range)
            print(f"    lm_head logit scale: median={scale.median():.2f} max={scale.max():.2f}")
        return
    if args.arch == "inkling":
        # HF native in the engine's dtype (26B: an fp32 copy does not fit next to ours)
        from transformers import Inkling2LoopForConditionalGeneration

        hf = Inkling2LoopForConditionalGeneration.from_pretrained(args.model, dtype=engine.runner.dtype, device_map="cuda").eval()
        with torch.no_grad():
            ref = hf(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
        if args.images:
            check_images(engine, hf, args)
        del hf
        torch.cuda.empty_cache()
        got = full_logits(engine, ids, depths[0])
        tag = "" if args.expert_precision == "dequantized" else ", HF dequantizes the experts and skips activation quantization"
        compare(f"depth {depths[0]} vs HF native ({args.dtype}{tag})", got, ref)
        if args.expert_precision == "checkpoint":
            # the same numerics on the PyTorch reference ops (layers/block_quant.py), eager
            from simpleloop.kernels import set_fused_kernels

            graphs, engine.runner.graph_runner = engine.runner.graph_runner, None
            set_fused_kernels(False)
            try:
                oracle = full_logits(engine, ids, depths[0])
            finally:
                set_fused_kernels(not args.disable_fused_kernels)
                engine.runner.graph_runner = graphs
            compare(f"depth {depths[0]} vs reference ops at checkpoint precision ({args.dtype})", got, oracle)
        return
    if args.ref_from_engine:
        sd = engine_views(engine.runner.model)
    else:
        sd = {k: v.to("cuda", ref_dtype) for k, v in iterate_safetensors(args.model)}
        if "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    cfg = engine.runner.hf_config.to_dict()
    cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    cfg.setdefault("rope_theta", 10000.0)
    for d in depths:
        with torch.no_grad():
            ref = REFERENCES[args.arch](sd, cfg, ids, d)
        compare(f"depth {d} vs dense reference", full_logits(engine, ids, d), ref)


if __name__ == "__main__":
    main()
