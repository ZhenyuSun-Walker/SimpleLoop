"""Independent dense references written in the HF modeling-file style (no paging,
no fused residuals, no cache layout, no LoopRunner), plus random HF-format
checkpoints. Engine outputs are compared against these, so the model files, the
KV layout and the loader mapping are all checked against a second implementation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------- weights
def _shapes(cfg: dict, arch: str) -> dict[str, tuple[int, ...]]:
    H, I, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    s = {"model.embed_tokens.weight": (V, H), "model.norm.weight": (H,), "lm_head.weight": (V, H)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        s.update({
            f"{p}.self_attn.q_proj.weight": (nh * d, H),
            f"{p}.self_attn.k_proj.weight": (nkv * d, H),
            f"{p}.self_attn.v_proj.weight": (nkv * d, H),
            f"{p}.self_attn.o_proj.weight": (H, nh * d),
            f"{p}.mlp.gate_proj.weight": (I, H),
            f"{p}.mlp.up_proj.weight": (I, H),
            f"{p}.mlp.down_proj.weight": (H, I),
            f"{p}.input_layernorm.weight": (H,),
            f"{p}.post_attention_layernorm.weight": (H,),
        })
        if arch == "ouro":
            s[f"{p}.input_layernorm_2.weight"] = (H,)
            s[f"{p}.post_attention_layernorm_2.weight"] = (H,)
        if arch == "iquest":
            s[f"model.gate_projections.{i}.weight"] = (nh, d)
            s[f"model.gate_projections.{i}.bias"] = (nh,)
    if arch == "ouro":
        s["model.early_exit_gate.weight"] = (1, H)
        s["model.early_exit_gate.bias"] = (1,)
    return s


def random_hf_state_dict(cfg: dict, arch: str, seed: int = 0) -> dict[str, torch.Tensor]:
    """Weights large enough that attention, every loop and every gate matter."""
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for name, shape in _shapes(cfg, arch).items():
        if "norm" in name:
            t = 1.0 + 0.1 * torch.randn(shape, generator=g)
        elif name.endswith("bias"):
            t = 0.5 * torch.randn(shape, generator=g)
        elif "embed_tokens" in name:
            t = torch.randn(shape, generator=g)
        else:
            t = 0.15 * torch.randn(shape, generator=g)
        sd[name] = t
    return sd


# ----------------------------------------------------------------------- blocks
class _F32:
    """Read weights as float32 (bf16 checkpoints get an fp32 reference)."""

    def __init__(self, sd):
        self.sd = sd

    def __getitem__(self, name):
        return self.sd[name].float()


def rms(x, w, eps):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def rope(x, pos, theta):
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    f = pos[:, None].double() * inv.to(pos.device)[None]
    cos, sin = f.cos().float()[:, None, :], f.sin().float()[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def attend(q, k, v, window=None):
    """q [T,H,D], k/v [T,Hkv,D]; causal (optionally sliding window incl. self)."""
    T = q.shape[0]
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    i = torch.arange(T, device=q.device)[:, None]
    j = torch.arange(T, device=q.device)[None, :]
    mask = j <= i
    if window is not None:
        mask &= j > i - window
    scores = torch.einsum("thd,shd->hts", q, k) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("hts,shd->thd", scores.softmax(-1), v)


def qkv(sd, p, x, cfg, pos):
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    T = x.shape[0]
    q = (x @ sd[f"{p}.q_proj.weight"].T).view(T, nh, d)
    k = (x @ sd[f"{p}.k_proj.weight"].T).view(T, nkv, d)
    v = (x @ sd[f"{p}.v_proj.weight"].T).view(T, nkv, d)
    return rope(q, pos, cfg["rope_theta"]), rope(k, pos, cfg["rope_theta"]), v


def mlp(sd, p, x):
    return (F.silu(x @ sd[f"{p}.gate_proj.weight"].T) * (x @ sd[f"{p}.up_proj.weight"].T)) @ sd[f"{p}.down_proj.weight"].T


# ----------------------------------------------------------------------- models
@torch.no_grad()
def ouro_logits(sd, cfg, ids, loops):
    sd = _F32(sd)
    eps, T = cfg["rms_norm_eps"], len(ids)
    dev = sd["model.embed_tokens.weight"].device
    pos = torch.arange(T, device=dev)
    h = sd["model.embed_tokens.weight"][torch.tensor(ids, device=dev)]
    for _ in range(loops):
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            q, k, v = qkv(sd, f"{p}.self_attn", rms(h, sd[f"{p}.input_layernorm.weight"], eps), cfg, pos)
            a = attend(q, k, v).reshape(T, -1) @ sd[f"{p}.self_attn.o_proj.weight"].T
            h = h + rms(a, sd[f"{p}.input_layernorm_2.weight"], eps)
            m = mlp(sd, f"{p}.mlp", rms(h, sd[f"{p}.post_attention_layernorm.weight"], eps))
            h = h + rms(m, sd[f"{p}.post_attention_layernorm_2.weight"], eps)
        h = rms(h, sd["model.norm.weight"], eps)
    return h @ sd["lm_head.weight"].T


def attend_cached(q, k, v, q_pos0):
    """Causal attention of a block of queries at positions q_pos0.. over keys 0..len(k)-1."""
    T, S = q.shape[0], k.shape[0]
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    mask = torch.arange(S, device=q.device)[None, :] <= (q_pos0 + torch.arange(T, device=q.device))[:, None]
    scores = torch.einsum("thd,shd->hts", q, k) / q.shape[-1] ** 0.5
    return torch.einsum("hts,shd->thd", scores.masked_fill(~mask, float("-inf")).softmax(-1), v)


@torch.no_grad()
def ouro_shared_kv_logits(sd, cfg, ids, loops, blocks):
    """Ouro with one KV per layer shared by all steps (decode-time last-step reuse).

    ``ids`` is processed as consecutive ``blocks`` (e.g. the prompt, then one token per
    decode step). Inside a block every step attends to the block's own current-step K/V;
    earlier blocks are visible only through the K/V of their last step."""
    sd = _F32(sd)
    eps, L = cfg["rms_norm_eps"], cfg["num_hidden_layers"]
    dev = sd["model.embed_tokens.weight"].device
    cache = {i: (None, None) for i in range(L)}
    out, s = [], 0
    for n in blocks:
        pos = torch.arange(s, s + n, device=dev)
        h = sd["model.embed_tokens.weight"][torch.tensor(ids[s : s + n], device=dev)]
        last = {}
        for _ in range(loops):
            for i in range(L):
                p = f"model.layers.{i}"
                q, k, v = qkv(sd, f"{p}.self_attn", rms(h, sd[f"{p}.input_layernorm.weight"], eps), cfg, pos)
                ck, cv = cache[i]
                kk = k if ck is None else torch.cat([ck, k])
                vv = v if cv is None else torch.cat([cv, v])
                a = attend_cached(q, kk, vv, s).reshape(n, -1) @ sd[f"{p}.self_attn.o_proj.weight"].T
                last[i] = (k, v)
                h = h + rms(a, sd[f"{p}.input_layernorm_2.weight"], eps)
                m = mlp(sd, f"{p}.mlp", rms(h, sd[f"{p}.post_attention_layernorm.weight"], eps))
                h = h + rms(m, sd[f"{p}.post_attention_layernorm_2.weight"], eps)
            h = rms(h, sd["model.norm.weight"], eps)
        for i in range(L):
            ck, cv = cache[i]
            k, v = last[i]
            cache[i] = (k if ck is None else torch.cat([ck, k]), v if cv is None else torch.cat([cv, v]))
        out.append(h @ sd["lm_head.weight"].T)
        s += n
    return torch.cat(out)


@torch.no_grad()
def nanbeige_logits(sd, cfg, ids, loops):
    sd = _F32(sd)
    eps, T = cfg["rms_norm_eps"], len(ids)
    dev = sd["model.embed_tokens.weight"].device
    pos = torch.arange(T, device=dev)
    h = sd["model.embed_tokens.weight"][torch.tensor(ids, device=dev)]
    for r in range(loops):
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            q, k, v = qkv(sd, f"{p}.self_attn", rms(h, sd[f"{p}.input_layernorm.weight"], eps), cfg, pos)
            h = h + attend(q, k, v).reshape(T, -1) @ sd[f"{p}.self_attn.o_proj.weight"].T
            h = h + mlp(sd, f"{p}.mlp", rms(h, sd[f"{p}.post_attention_layernorm.weight"], eps))
        if r < loops - 1 and not cfg.get("skip_loop_final_norm", False):
            h = rms(h, sd["model.norm.weight"], eps)
    return rms(h, sd["model.norm.weight"], eps) @ sd["lm_head.weight"].T


@torch.no_grad()
def iquest_logits(sd, cfg, ids, loops):
    sd = _F32(sd)
    eps, T = cfg["rms_norm_eps"], len(ids)
    dev = sd["model.embed_tokens.weight"].device
    pos = torch.arange(T, device=dev)
    window = cfg["loop_window_size"]
    h = sd["model.embed_tokens.weight"][torch.tensor(ids, device=dev)]
    global_kv = {}
    for r in range(loops):
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            q, k, v = qkv(sd, f"{p}.self_attn", rms(h, sd[f"{p}.input_layernorm.weight"], eps), cfg, pos)
            if r == 0:
                global_kv[i] = (k, v)
                a = attend(q, k, v)
            else:
                gk, gv = global_kv[i]
                gate = torch.sigmoid(
                    torch.einsum("thd,hd->th", q, sd[f"model.gate_projections.{i}.weight"])
                    + sd[f"model.gate_projections.{i}.bias"]
                )[..., None]
                a = gate * attend(q, gk, gv) + (1 - gate) * attend(q, k, v, window)
            h = h + a.reshape(T, -1) @ sd[f"{p}.self_attn.o_proj.weight"].T
            h = h + mlp(sd, f"{p}.mlp", rms(h, sd[f"{p}.post_attention_layernorm.weight"], eps))
    return rms(h, sd["model.norm.weight"], eps) @ sd["lm_head.weight"].T


REFERENCES = {"ouro": ouro_logits, "nanbeige": nanbeige_logits, "iquest": iquest_logits}
