"""The two retrofit features combined: each source family (Llama with biases, Qwen2 with sliding windows on some
layers, Mistral, Qwen3 with windows, Qwen3-MoE with a dense layer in the block) x the loop mechanics of passes 2+
(token gates, share_prev, first_global_window, restart). Identity at initialisation (depths 1-3, greedy decoding),
trained-looking checkpoints against an independent unrolled reference, and a batch of mixed depths against each
request alone. CPU, float32 (the bf16 kernels on real weights: B200 checks of the integration)."""
from __future__ import annotations

import json
import os

import pytest
import torch
import torch.nn.functional as F
from conftest import full_logits, random_prompts
from reference_models import attend, rms
from test_retrofit_arch import _engine, _inv_freq, _windows, _write, family_config, hf_model, hf_to_checkpoint
from test_retrofit_loop import CASES, _move

from simpleloop.loop.spec import parse_kv_policy
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.train.retrofit import retrofit

FAMS = {
    "llama": ("llama", {}),
    "qwen2_swa": ("qwen2", dict(use_sliding_window=True, sliding_window=5, max_window_layers=3)),
    "mistral": ("mistral", {}),
    "qwen3_swa": ("qwen3_swa", {}),
    "qwen3_moe": ("qwen3_moe", {}),
}


def _unorm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def combo_reference(sd, cfg, ids, family, inv_freq, lc, loops):
    sd = {k: v.float() for k, v in sd.items()}
    eps, T = cfg["rms_norm_eps"], len(ids)
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    windows = _windows(cfg, "qwen2" if family == "qwen2_swa" else family)
    qk_norm = family in ("qwen3_swa", "qwen3_moe")
    f = torch.arange(T).double()[:, None] * inv_freq.double()[None]
    cos, sin = f.cos().float()[:, None, :], f.sin().float()[:, None, :]

    def rope(x):
        x1, x2 = x.chunk(2, -1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    a, b = lc["loop_range"]
    kv_name, kv_arg = parse_kv_policy(lc["kv_policies"][0])
    restart = lc.get("topology") == "restart"
    targets = lc.get("message_targets", [])
    kv_store = {}

    def lin(x, name):
        y = x @ sd[name + ".weight"].T
        if name + ".bias" in sd:
            y = y + sd[name + ".bias"]
        return y

    def delta(p, t, x, m):
        g = torch.cat([_unorm(x, eps), _unorm(m, eps)], -1) @ sd[f"{p}.loop_messages.{t}.down_weight"].T
        forget = torch.tanh(g @ sd[f"{p}.loop_messages.{t}.forget_weight"].T)
        gain = torch.tanh(g @ sd[f"{p}.loop_messages.{t}.gain_weight"].T)
        return gain * m - forget * x

    def moe(x, p):
        logits = x @ sd[f"{p}.mlp.gate.weight"].T
        probs = logits.softmax(-1)
        w, sel = probs.topk(cfg["num_experts_per_tok"], -1)
        if cfg.get("norm_topk_prob"):
            w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(sel.shape[1]):
                e = int(sel[t, j])
                q = f"{p}.mlp.experts.{e}"
                y = F.silu(x[t] @ sd[f"{q}.gate_proj.weight"].T) * (x[t] @ sd[f"{q}.up_proj.weight"].T)
                out[t] = out[t] + w[t, j] * (y @ sd[f"{q}.down_proj.weight"].T)
        return out

    def layer(h, i, r=0, message=None):
        p = f"model.layers.{i}"
        looped = a <= i < b
        gated = r > 0 and not restart and looped
        row = r - 1
        w_in, w_post = sd[f"{p}.input_layernorm.weight"], sd[f"{p}.post_attention_layernorm.weight"]
        x = rms(h, w_in, eps)
        xs = {t: x for t in "qkv"}
        if message is not None:
            m = message * w_in
            if "attn" in targets:
                xs = {t: x + delta(p, "attn", x, m) for t in "qkv"}
            else:
                xs = {t: x + delta(p, t, x, m) if t in targets else x for t in "qkv"}
        q = lin(xs["q"], f"{p}.self_attn.q_proj").reshape(T, nh, d)
        k = lin(xs["k"], f"{p}.self_attn.k_proj").reshape(T, nkv, d)
        v = lin(xs["v"], f"{p}.self_attn.v_proj").reshape(T, nkv, d)
        if qk_norm:
            q = rms(q, sd[f"{p}.self_attn.q_norm.weight"], eps)
            k = rms(k, sd[f"{p}.self_attn.k_norm.weight"], eps)
        q, k = rope(q), rope(k)
        W = windows[i]
        if r == 0 or not looped or kv_name == "per_loop":
            kv_store[(i, r)] = (k, v)
            o = attend(q, k, v, W)
        elif kv_name == "share_prev":
            own = kv_arg or 1
            if r < own:
                kv_store[(i, r)] = (k, v)
                o = attend(q, k, v, W)
            else:
                o = attend(q, *kv_store[(i, own - 1)], W)
        else:
            gate = torch.sigmoid(torch.einsum("thd,hd->th", q, sd[f"{p}.self_attn.loop_window_gate"][row])
                                 + sd[f"{p}.self_attn.loop_window_gate_bias"][row])[..., None]
            o = gate * attend(q, *kv_store[(i, 0)], W) + (1 - gate) * attend(q, k, v, kv_arg if W is None else min(kv_arg, W))
        o = lin(o.reshape(T, -1), f"{p}.self_attn.o_proj")
        if gated:
            if lc.get("token_gates"):
                o = o * torch.sigmoid(x @ sd[f"{p}.loop_token_gate_attn"][row] + sd[f"{p}.loop_token_gate_attn_bias"][row])[:, None]
            o = sd[f"{p}.loop_gate_attn"][row] * o
        h = h + o
        x = rms(h, w_post, eps)
        if message is not None and "mlp" in targets:
            x = x + delta(p, "mlp", x, message * w_post)
        if f"{p}.mlp.gate.weight" in sd:
            y = moe(x, p)
        else:
            g_, u_ = lin(x, f"{p}.mlp.gate_proj"), lin(x, f"{p}.mlp.up_proj")
            y = lin(F.silu(g_) * u_, f"{p}.mlp.down_proj")
        if gated:
            if lc.get("token_gates"):
                y = y * torch.sigmoid(x @ sd[f"{p}.loop_token_gate_mlp"][row] + sd[f"{p}.loop_token_gate_mlp_bias"][row])[:, None]
            y = sd[f"{p}.loop_gate_mlp"][row] * y
        return h + y

    h = sd["model.embed_tokens.weight"][torch.tensor(ids)]
    for i in range(a):
        h = layer(h, i)
    pre, prev = h, None
    for r in range(loops):
        if restart:
            message = None if r == 0 else _unorm(prev, eps)
            h = pre
            for i in range(a, b):
                h = layer(h, i, r, message)
            prev = h
        else:
            for i in range(a, b):
                h = layer(h, i, r)
    for i in range(b, cfg["num_hidden_layers"]):
        h = layer(h, i)
    head = sd["model.embed_tokens.weight"] if cfg.get("tie_word_embeddings") else sd["lm_head.weight"]
    return rms(h, sd["model.norm.weight"], eps) @ head.T


def _rel(got, ref):
    return float((got - ref).abs().max()) / float(ref.abs().max())


def run(fam, case, root, loop=(2, 5), checks=("identity", "moved", "mixed")):
    family, kw = FAMS[fam]
    cfg = family_config(family, **kw)
    hf = hf_model(family, cfg)
    sd = hf_to_checkpoint(hf.state_dict())
    if cfg.get("tie_word_embeddings"):
        sd.pop("lm_head.weight", None)
    dense = _write(os.path.join(root, f"dense-{fam}"), cfg, sd)
    out = os.path.join(root, f"loop-{fam}-{case}")
    retrofit(dense, out, loop, loops=2, max_loops=3, **CASES[case])
    lc = json.load(open(os.path.join(out, "config.json")))["loop_config"]
    res = {}
    prompts = random_prompts(3, 8, 20, seed=3)
    if "identity" in checks:
        d_eng, c_eng = _engine(dense), _engine(out, max_loops=3)
        ok = True
        for ids in prompts:
            ref = full_logits(d_eng, ids)
            for depth in (1, 2, 3):
                if not torch.equal(full_logits(c_eng, ids, depth), ref):
                    ok = False
        sp = dict(max_new_tokens=8, temperature=0.0)
        want = [o["output_ids"] for o in d_eng.generate(input_ids=prompts, sampling_params=sp)]
        for depth in (1, 2, 3):
            got = c_eng.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})
            if [o["output_ids"] for o in got] != want:
                ok = False
        res["identity"] = ok
        del c_eng, d_eng
    if "moved" in checks or "mixed" in checks:
        sdm = _move(out)
        eng = _engine(out, max_loops=3)
        if "moved" in checks:
            errs = []
            for ids in random_prompts(2, 9, 16, seed=4):
                for depth in (1, 2, 3):
                    got = full_logits(eng, ids, depth)
                    errs.append(_rel(got, combo_reference(sdm, cfg, ids, fam, _inv_freq(hf), lc, depth)))
            res["moved_max_rel"] = max(errs)
        if "mixed" in checks:
            ps = random_prompts(3, 7, 12, seed=6)
            sps = [SamplingParams(max_new_tokens=6, temperature=0.0, num_loops=dd) for dd in (1, 2, 3)]
            mixed = [o["output_ids"] for o in eng.generate(input_ids=ps, sampling_params=sps)]
            solo = [eng.generate(input_ids=p, sampling_params=s)["output_ids"] for p, s in zip(ps, sps)]
            res["mixed_eq_solo"] = mixed == solo
    return res



MATRIX = [(fam, case) for fam in FAMS for case in ("share_prev2", "window_token", "restart_attn")] + [
    ("llama", "restart"), ("mistral", "window"), ("qwen3_moe", "restart"), ("qwen3_moe", "token_gates")]


@pytest.mark.parametrize("fam,case", MATRIX)
def test_family_x_loop_mechanics(fam, case, tmp_path):
    res = run(fam, case, str(tmp_path))
    assert res["identity"], res
    assert res["moved_max_rel"] < 1e-4, res
    assert res["mixed_eq_solo"], res


def test_first_global_window_stays_inside_the_layers_own_window(tmp_path):
    """A sliding-window layer keeps its window in every pass: the converter refuses a pass-2+ window not narrower
    than a looped layer's own (Mistral: 6 on every layer), and the layout clamps one it is handed."""
    from simpleloop.loop.cache_layout import KVSlotSpec, build_layout

    cfg = family_config("mistral")
    sd = hf_to_checkpoint(hf_model("mistral", cfg).state_dict())
    if cfg.get("tie_word_embeddings"):
        sd.pop("lm_head.weight", None)
    dense = _write(str(tmp_path / "dense"), cfg, sd)
    W = _windows(cfg, "mistral")[2]
    with pytest.raises(ValueError, match="window"):
        retrofit(dense, str(tmp_path / "wide"), (2, 5), loops=2, max_loops=3, kv_policy=f"first_global_window({W})")
    lay = build_layout(f"first_global_window({W + 10})", {0: KVSlotSpec(2, 8, sliding_window=W)}, [0], 3)
    assert [s.sliding_window for s in lay.slots] == [W, W, W]


def test_flash_attention_4_takes_other_head_sizes_on_sm100_only(monkeypatch):
    """``auto`` gives a head size FlashInfer has no kernel for (80) to FA4 only where that was validated (B200)."""
    import simpleloop.attention.base as AB

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert not AB._fa4_runs(torch.device("cuda", 0), {80})
