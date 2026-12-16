"""Convert a dense checkpoint into a gated shallow-loop checkpoint (``Qwen3LoopForCausalLM`` and its siblings).

    python -m simpleloop.train.retrofit --base /models/Qwen3-1.7B-Base --loop-layers 11:17 --loops 2 \\
        --max-loops 3 --out /ckpt/qwen3-1.7b-loop

Source architectures (``ARCHS``): ``Qwen3ForCausalLM``, ``LlamaForCausalLM``, ``Qwen2ForCausalLM`` (Qwen2 /
Qwen2.5), ``MistralForCausalLM`` and ``Qwen3MoeForCausalLM``, each written as its ``<Family>LoopForCausalLM``
(all served by ``models/qwen3_loop.py``, whose ``ArchSpec`` holds what they differ in: q/k norm, projection biases,
sliding windows, sparse-MoE MLPs). A sliding-window layer keeps its window in every pass.

Layers [a, b) become a loop block that runs 1..max_loops times (``--loops``: the default depth); passes
2+ write into the residual stream through gates initialised at ``--gate-init`` (0: the converted model
computes exactly what the base computes, at every depth). Every base tensor is copied under its own
name; the new tensors are ``model.layers.{i}.loop_gate_attn`` / ``loop_gate_mlp`` [max_loops - 1, hidden]
for i in [a, b). ``config.json`` gets ``architectures: [Qwen3LoopForCausalLM]`` and a ``loop_config``
(loop range, depth range, KV policy, gate init, provenance). Without ``--loop-layers`` the block is
centred at half depth over ~21% of the layers (Qwen3-1.7B: [11, 17)).

Per-pass parameters for passes 2+ (optional): ``--pass-lora-rank R`` adds a LoRA delta of rank R to the block's
projections in those passes (``--pass-lora-targets``, default qkv,o,gate_up,down; A uniform in +-1/sqrt(in), B = 0),
``--pass-norms`` gives them their own RMSNorm weights (copies of the base's: input and post-attention norms, and
the q / k norms of the families that have them). Both start as no-ops, so the identity at initialisation holds as
without them. Sparse-MoE layers take LoRA on the attention projections only (the default targets of a block with
such layers: qkv,o).

Loop mechanics of passes 2+ (``models/retrofit_loop.py``), each starting as the base model exactly:

* ``--token-gates``: a per-token scalar gate ``sigmoid(x . w + b)`` (GLM-5.4) on every gated residual write, besides
  the vector gate (``model.layers.{i}.loop_token_gate_{attn,mlp}`` [max_loops - 1, hidden] = 0 and ``..._bias``
  [max_loops - 1] = ``--token-gate-bias``); the vector gate at 0 keeps the identity exact.
* ``--kv-policy``: ``per_loop`` (default), ``share_prev`` / ``share_prev(k)`` (passes after k read pass k's KV and
  write none: KV bytes as the base for k 1), ``first_global_window(w)`` (passes 2+ attend to pass 1's KV and to their
  own w-token window, mixed per head by ``sigmoid(q . w_h + b_h)``: ``self_attn.loop_window_gate`` [max_loops - 1,
  heads, head_dim] = 0 and ``..._bias`` [max_loops - 1, heads] = ``--window-gate-bias``).
* ``--topology restart`` (Inkling 2 Mini): every pass restarts from the prelude output; passes 2+ take gated rank-r
  messages from the previous pass into the inputs of q / k / v and the MLP (``--message-rank``,
  ``--message-targets``): ``model.layers.{i}.loop_messages.{t}.down_weight`` [r, 2 hidden] (uniform in
  +-1/sqrt(2 hidden)), ``forget_weight`` / ``gain_weight`` [hidden, r] = 0 (closed). No residual gates; per_loop KV.

Train it with ``python -m simpleloop.train --model <out> --loss retrofit --teacher <base> ...`` (the
twin control: the same command with ``--twin``); serve it with ``--model-path <out>``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import torch

from simpleloop.model_executor.weight_utils import iterate_safetensors
from simpleloop.train.model_io import AUX_FILES, checkpoint_tensor_dtypes, save_hf_checkpoint, source_name, staging_dir
from simpleloop.utils.hf_config import resolve_model_path

# source architecture -> the converted checkpoint's architecture (models/qwen3_loop.py serves both)
ARCHS = {
    "Qwen3ForCausalLM": "Qwen3LoopForCausalLM",
    "LlamaForCausalLM": "LlamaLoopForCausalLM",
    "Qwen2ForCausalLM": "Qwen2LoopForCausalLM",
    "MistralForCausalLM": "MistralLoopForCausalLM",
    "Qwen3MoeForCausalLM": "Qwen3MoeLoopForCausalLM",
}
DENSE_ARCHS = tuple(ARCHS)
GATE_SUFFIXES = ("loop_gate_attn", "loop_gate_mlp")


def default_loop_layers(num_layers: int, center: float = 0.5, width: float = 0.21) -> tuple[int, int]:
    """A contiguous middle block: ``width`` of the layers centred at ``center`` of the depth."""
    k = max(1, round(num_layers * width))
    a = max(1, round(num_layers * center - k / 2))
    return a, min(a + k, num_layers)


def _pass_tensors(config: dict, tensors: dict, a: int, b: int, rows: int, dtype: torch.dtype, rank: int,
                  targets: tuple[str, ...], norms: bool, seed: int, qk_norm: bool = True) -> dict[str, torch.Tensor]:
    """The per-pass LoRA factors (A uniform in +-1/sqrt(in), B = 0) and norm copies of layers [a, b) (the q / k
    norms only where the family has them)."""
    H, I = int(config["hidden_size"]), int(config["intermediate_size"])
    d = int(config.get("head_dim") or H // int(config["num_attention_heads"]))
    q, kv = int(config["num_attention_heads"]) * d, int(config["num_key_value_heads"]) * d
    shapes = {"qkv": ("self_attn", H, q + 2 * kv), "o": ("self_attn", q, H), "gate_up": ("mlp", H, 2 * I),
              "down": ("mlp", I, H)}
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for i in range(a, b):
        p = f"model.layers.{i}"
        for t in targets:
            mod, d_in, d_out = shapes[t]
            bound = d_in ** -0.5
            out[f"{p}.{mod}.loop_lora_{t}_a"] = ((torch.rand(rows, rank, d_in, generator=gen) * 2 - 1) * bound).to(dtype)
            out[f"{p}.{mod}.loop_lora_{t}_b"] = torch.zeros(rows, d_out, rank, dtype=dtype)
        if norms:
            pairs = [("input_layernorm", "loop_input_layernorm"),
                     ("post_attention_layernorm", "loop_post_attention_layernorm")]
            if qk_norm:
                pairs += [("self_attn.q_norm", "self_attn.loop_q_norm"), ("self_attn.k_norm", "self_attn.loop_k_norm")]
            for src, dst in pairs:
                w = tensors[f"{p}.{src}.weight"]
                for r in range(rows):
                    out[f"{p}.{dst}.{r}.weight"] = w.clone()
    return out


def _loop_tensors(config: dict, a: int, b: int, rows: int, dtype: torch.dtype, kv: tuple[str, int | None],
                  token_gates: bool, token_gate_bias: float, window_gate_bias: float, topology: str, rank: int,
                  targets: tuple[str, ...], seed: int) -> dict[str, torch.Tensor]:
    """The tensors of the loop mechanics (``models/retrofit_loop.py``) of layers [a, b): per-token gates, window
    gates, message gates; each starting as a no-op (see the module docstring)."""
    from simpleloop.loop.spec import FIRST_GLOBAL_WINDOW

    H = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    d = int(config.get("head_dim") or H // heads)
    gen = torch.Generator().manual_seed(seed + 1)
    out = {}
    for i in range(a, b):
        p = f"model.layers.{i}"
        if token_gates:
            for branch in ("attn", "mlp"):
                out[f"{p}.loop_token_gate_{branch}"] = torch.zeros(rows, H, dtype=dtype)
                out[f"{p}.loop_token_gate_{branch}_bias"] = torch.full((rows,), token_gate_bias, dtype=dtype)
        if kv[0] == FIRST_GLOBAL_WINDOW:
            out[f"{p}.self_attn.loop_window_gate"] = torch.zeros(rows, heads, d, dtype=dtype)
            out[f"{p}.self_attn.loop_window_gate_bias"] = torch.full((rows, heads), window_gate_bias, dtype=dtype)
        if topology == "restart":
            bound = (2 * H) ** -0.5
            for t in targets:
                out[f"{p}.loop_messages.{t}.down_weight"] = \
                    ((torch.rand(rank, 2 * H, generator=gen) * 2 - 1) * bound).to(dtype)
                out[f"{p}.loop_messages.{t}.forget_weight"] = torch.zeros(H, rank, dtype=dtype)
                out[f"{p}.loop_messages.{t}.gain_weight"] = torch.zeros(H, rank, dtype=dtype)
    return out


def retrofit(base: str, out: str, loop_layers: tuple[int, int] | None = None, loops: int = 2, max_loops: int = 3,
             min_loops: int = 1, gate_init: float = 0.0, kv_policy: str = "per_loop", pass_lora_rank: int = 0,
             pass_lora_targets: tuple[str, ...] | None = None, pass_lora_scale: float = 1.0,
             pass_norms: bool = False, seed: int = 0, token_gates: bool = False, token_gate_bias: float = 0.0,
             window_gate_bias: float = 0.0, topology: str = "chain", message_rank: int = 64,
             message_targets: tuple[str, ...] | None = None) -> dict:
    base_dir = resolve_model_path(base)
    # the output is a new directory: the base (out == base) or files already there (an earlier conversion, a depth
    # head, an adapter) are never deleted or overwritten; it is written beside it and renamed into place when complete
    if os.path.realpath(out) == os.path.realpath(base_dir):
        raise ValueError(f"--out {out} is the base checkpoint itself: convert into a new directory")
    if os.path.lexists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise ValueError(f"--out {out} exists and is not an empty directory: convert into a new one")
    with open(os.path.join(base_dir, "config.json")) as f:
        config = json.load(f)
    arch = (config.get("architectures") or [None])[0]
    if arch not in ARCHS:
        raise ValueError(f"retrofit converts {sorted(ARCHS)} checkpoints, not {arch}")
    from simpleloop.models.qwen3_loop import LORA_TARGETS, arch_spec
    from simpleloop.utils.hf_config import HFConfig

    spec = arch_spec(HFConfig(config))
    L = int(config["num_hidden_layers"])
    a, b = loop_layers or default_loop_layers(L)
    if not (1 <= a < b <= L):
        raise ValueError(f"--loop-layers {a}:{b} must satisfy 1 <= a < b <= {L}")
    if max_loops < 2:  # (no pass 2: no gates, and gate tensors with no rows the model would not load)
        raise ValueError(f"--max-loops {max_loops}: a loop block runs at least 2 passes at its deepest")
    from simpleloop.loop.spec import SHARE_PREV
    from simpleloop.models import retrofit_loop as RL

    if topology not in RL.TOPOLOGIES:
        raise ValueError(f"--topology {topology!r}: one of {RL.TOPOLOGIES}")
    # (last_loop shares one KV slot among the passes of a looped layer: pass 1 of a new token then reads earlier
    # tokens' last-pass K/V, so with gates at 0 decoding at depth >= 2 is no longer the dense model)
    kv = RL.check_kv_policy(kv_policy, topology)
    if kv[0] == SHARE_PREV and (kv[1] or 1) >= max_loops:
        raise ValueError(f"--kv-policy {kv_policy}: every one of the {max_loops} passes would own its KV (per_loop)")
    own = [w for w in (spec.window(i) for i in range(a, b)) if w is not None]
    if kv[0] == RL.FIRST_GLOBAL_WINDOW and own and kv[1] >= min(own):
        raise ValueError(f"--kv-policy {kv_policy}: the looped layers have sliding windows of {min(own)} tokens; the "
                         "window of passes 2+ must be narrower (pass 1's KV, the wider read, keeps the layer's window)")
    if not (1 <= min_loops <= loops <= max_loops):
        raise ValueError(f"need 1 <= min_loops ({min_loops}) <= loops ({loops}) <= max_loops ({max_loops})")
    targets_msg = tuple(message_targets or RL.MESSAGE_TARGETS) if topology == "restart" else ()
    if topology == "restart":
        RL.check_message_targets(targets_msg)
        if message_rank < 1:
            raise ValueError(f"--message-rank {message_rank} must be >= 1")
        if token_gates or gate_init != 0.0 or pass_lora_rank or pass_norms:
            raise ValueError("--topology restart has no residual gates (no --token-gates / --gate-init) and no "
                             "per-pass LoRA / norms: passes 2+ recompute the block from the prelude output")
    moe_in_block = bool(spec.moe_layers & set(range(a, b)))
    default_targets = ("qkv", "o") if moe_in_block else LORA_TARGETS
    targets = tuple(pass_lora_targets or default_targets) if pass_lora_rank else ()
    if set(targets) - set(LORA_TARGETS) or pass_lora_rank < 0:
        raise ValueError(f"--pass-lora-targets {targets}: known {LORA_TARGETS}; rank {pass_lora_rank} must be >= 0")
    if moe_in_block and set(targets) & {"gate_up", "down"}:
        raise ValueError(f"--pass-lora-targets {targets}: the block has sparse-MoE layers, whose experts take no "
                         "per-pass LoRA (use qkv,o)")
    hidden = int(config["hidden_size"])
    dtypes = checkpoint_tensor_dtypes(base_dir)
    gate_dtype = dtypes.get("model.norm.weight", torch.bfloat16)
    tensors = dict(iterate_safetensors(base_dir))
    rows = max_loops - 1
    n_base = len(tensors)
    if topology == "chain":
        for i in range(a, b):
            for suffix in GATE_SUFFIXES:
                tensors[f"model.layers.{i}.{suffix}"] = torch.full((rows, hidden), gate_init, dtype=gate_dtype)
    n_gate_and_base = len(tensors)
    tensors.update(_pass_tensors(config, tensors, a, b, rows, gate_dtype, pass_lora_rank, targets, pass_norms, seed,
                                 spec.qk_norm))
    n_pass = len(tensors)
    tensors.update(_loop_tensors(config, a, b, rows, gate_dtype, kv, token_gates, token_gate_bias, window_gate_bias,
                                 topology, message_rank, targets_msg, seed))
    new_config = dict(config)
    new_config["architectures"] = [ARCHS[arch]]
    # (not the plain family: HF tooling must not load it as one)
    new_config["model_type"] = f"{config.get('model_type') or spec.family}_loop"
    gates = ("vector per (layer, pass >= 2, branch): model.layers.{i}.loop_gate_attn / loop_gate_mlp [max_loops-1, hidden]"
             if topology == "chain" else "none (restart topology: message gates model.layers.{i}.loop_messages.*)")
    new_config["loop_config"] = {
        "loop_range": [a, b], "num_loops": loops, "min_loops": min_loops, "max_loops": max_loops,
        "kv_policies": [kv_policy], "gate_init": gate_init, "gates": gates,
        # (the Hub id, or the local directory's name: no path of this machine goes into the checkpoint)
        "base_model": source_name(base), "base_architecture": arch,
        "pass1_is_base": True,
    }
    if token_gates:
        new_config["loop_config"].update(token_gates=True, token_gate_bias=token_gate_bias)
    if topology == "restart":
        new_config["loop_config"].update(topology="restart", message_rank=message_rank,
                                         message_targets=list(targets_msg))
    if pass_lora_rank:
        new_config["loop_config"].update(pass_lora_rank=pass_lora_rank, pass_lora_targets=list(targets),
                                         pass_lora_scale=pass_lora_scale)
    if pass_norms:
        new_config["loop_config"]["pass_norms"] = True
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = staging_dir(os.path.dirname(out), os.path.basename(out))
    try:
        report = save_hf_checkpoint(tmp, tensors, new_config, base_dir, allow_new=("model.layers.",),
                                    info={"retrofit": new_config["loop_config"]})
        os.replace(tmp, out)  # (out: absent or an empty directory)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    report["gate_tensors"] = n_gate_and_base - n_base
    report["pass_tensors"] = n_pass - n_gate_and_base
    report["loop_tensors"] = len(tensors) - n_pass
    report["loop_range"] = [a, b]
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train.retrofit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="dense checkpoint directory (or HF hub id)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--loop-layers", default=None, help="a:b, the looped block [a, b) (default: centred, ~21%%)")
    ap.add_argument("--loops", type=int, default=2, help="default depth (passes of the block)")
    ap.add_argument("--min-loops", type=int, default=1)
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--gate-init", type=float, default=0.0)
    ap.add_argument("--kv-policy", default="per_loop",
                    help="KV of passes 2+: per_loop | share_prev | share_prev(k) | first_global_window(w)")
    ap.add_argument("--token-gates", action="store_true", help="per-token scalar gates sigmoid(x.w + b) on the "
                    "gated residual writes (besides the vector gates)")
    ap.add_argument("--token-gate-bias", type=float, default=0.0, help="initial b of the per-token gates")
    ap.add_argument("--window-gate-bias", type=float, default=0.0,
                    help="first_global_window: initial bias of the per-head gate (share of pass 1's KV)")
    ap.add_argument("--topology", default="chain", choices=["chain", "restart"],
                    help="restart: every pass starts from the prelude output (Inkling-style messages)")
    ap.add_argument("--message-rank", type=int, default=64, help="restart: rank of the message gates")
    ap.add_argument("--message-targets", default="q,k,v,mlp",
                    help="restart: inputs that take messages (q,k,v,mlp; or attn,mlp: one gate for q / k / v)")
    ap.add_argument("--pass-lora-rank", type=int, default=0, help="LoRA rank of passes 2+ on the block (0: none)")
    ap.add_argument("--pass-lora-targets", default=None,
                    help="projections with a per-pass LoRA (default qkv,o,gate_up,down; qkv,o on sparse-MoE blocks)")
    ap.add_argument("--pass-lora-scale", type=float, default=1.0, help="LoRA scale (alpha / rank)")
    ap.add_argument("--pass-norms", action="store_true", help="passes 2+ get their own RMSNorm weights")
    ap.add_argument("--seed", type=int, default=0, help="seed of the LoRA A initialisation")
    args = ap.parse_args(argv)
    rng = tuple(int(x) for x in args.loop_layers.split(":")) if args.loop_layers else None
    targets = tuple(t for t in args.pass_lora_targets.split(",") if t) if args.pass_lora_targets else None
    rep = retrofit(args.base, args.out, rng, args.loops, args.max_loops, args.min_loops, args.gate_init, args.kv_policy,
                   args.pass_lora_rank, targets, args.pass_lora_scale, args.pass_norms, args.seed,
                   token_gates=args.token_gates, token_gate_bias=args.token_gate_bias,
                   window_gate_bias=args.window_gate_bias, topology=args.topology, message_rank=args.message_rank,
                   message_targets=tuple(t for t in args.message_targets.split(",") if t))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

__all__ = ["retrofit", "default_loop_layers", "AUX_FILES", "ARCHS"]
