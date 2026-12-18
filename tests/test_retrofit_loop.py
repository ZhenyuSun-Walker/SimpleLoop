"""Loop mechanics of converted dense checkpoints (models/retrofit_loop.py, train/retrofit.py): per-token gates, the
KV layouts share_prev / first_global_window for passes 2+, and the restart (Inkling-style) topology. For each: the
converted checkpoint equals the dense model at every depth at initialisation (bit for bit, also through chunked
prefill and the prefix cache), trained-looking checkpoints match an independent unrolled reference (prefill logits,
gradients of every checkpoint tensor), mixed depths in one batch equal each request alone, the serving paths
(chunked prefill, prefix cache, windowed KV pools) equal full recompute, and train -> export -> serve round trips.
CPU, float32 (the bf16 kernels and CUDA graphs: test_retrofit_loop_gpu.py)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import VOCAB, full_logits, random_prompts
from reference_models import attend, rms, rope
from simpleloop.loop.cache_layout import KVSlotSpec, build_layout, kv_families
from simpleloop.loop.spec import parse_kv_policy
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.train.retrofit import retrofit
from test_retrofit import _engine, _write, qwen3_checkpoint, qwen3_config

LOOP = (2, 5)
# option name -> retrofit keywords
CASES = {
    "token_gates": dict(token_gates=True),
    "share_prev": dict(kv_policy="share_prev"),
    "share_prev2": dict(kv_policy="share_prev(2)"),
    "window": dict(kv_policy="first_global_window(4)"),
    "window_token": dict(kv_policy="first_global_window(4)", token_gates=True),
    "restart": dict(topology="restart", message_rank=8),
    "restart_attn": dict(topology="restart", message_rank=8, message_targets=("attn", "mlp")),
}


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    cfg = qwen3_config()
    sd = qwen3_checkpoint(cfg)
    return cfg, sd, _write(tmp_path_factory.mktemp("dense"), cfg, sd)


def _convert(dense, out, case, loop=LOOP, **kw):
    retrofit(dense[2], str(out), loop, loops=2, max_loops=3, **{**CASES[case], **kw})
    return json.load(open(os.path.join(out, "config.json")))["loop_config"]


def _move(out, seed=3, scale=1.0):
    """Random values for every loop tensor of a converted checkpoint (a trained-looking model; ``scale`` multiplies
    the default magnitudes)."""
    from safetensors.torch import load_file, save_file

    sd = load_file(os.path.join(out, "model.safetensors"))
    g = torch.Generator().manual_seed(seed)
    for k in sd:
        size = 0.0
        if "loop_gate_" in k or "loop_window_gate" in k or k.endswith(("forget_weight", "gain_weight")):
            size = 0.5
        elif "loop_token_gate" in k:
            size = 0.3 if k.endswith("_bias") else 0.2
        if s0 := scale * size:
            sd[k] = (s0 * torch.randn(sd[k].shape, generator=g)).to(sd[k].dtype)
    save_file(sd, os.path.join(out, "model.safetensors"))
    return sd


# ------------------------------------------------------------------ the independent reference
def _unorm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def loop_reference(sd, cfg, ids, lc, loops):
    """Unrolled Qwen3 retrofit on the hidden state (no delta / residual pair, no cache, no layout): layers
    ``lc["loop_range"]`` run ``loops`` times with the mechanics ``lc`` declares (topology, token gates, messages,
    the KV policy of passes 2+)."""
    sd = {k: v.float() for k, v in sd.items()}
    eps, T = cfg["rms_norm_eps"], len(ids)
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    theta = cfg["rope_theta"]
    pos = torch.arange(T)
    a, b = lc["loop_range"]
    kv_name, kv_arg = parse_kv_policy(lc["kv_policies"][0])
    restart = lc.get("topology") == "restart"
    targets = lc.get("message_targets", [])
    kv_store = {}  # (layer, pass) -> rotated (k, v)

    def delta(p, t, x, m):
        g = torch.cat([_unorm(x, eps), _unorm(m, eps)], -1) @ sd[f"{p}.loop_messages.{t}.down_weight"].T
        forget = torch.tanh(g @ sd[f"{p}.loop_messages.{t}.forget_weight"].T)
        gain = torch.tanh(g @ sd[f"{p}.loop_messages.{t}.gain_weight"].T)
        return gain * m - forget * x

    def layer(h, i, r=0, message=None):
        p = f"model.layers.{i}"
        gated = r > 0 and not restart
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
        q = (xs["q"] @ sd[f"{p}.self_attn.q_proj.weight"].T).reshape(T, nh, d)
        k = (xs["k"] @ sd[f"{p}.self_attn.k_proj.weight"].T).reshape(T, nkv, d)
        v = (xs["v"] @ sd[f"{p}.self_attn.v_proj.weight"].T).reshape(T, nkv, d)
        q = rope(rms(q, sd[f"{p}.self_attn.q_norm.weight"], eps), pos, theta)
        k = rope(rms(k, sd[f"{p}.self_attn.k_norm.weight"], eps), pos, theta)
        if r == 0 or i < a or i >= b or kv_name == "per_loop":
            kv_store[(i, r)] = (k, v)
            o = attend(q, k, v)
        elif kv_name == "share_prev":
            own = kv_arg or 1
            if r < own:
                kv_store[(i, r)] = (k, v)
                o = attend(q, k, v)
            else:
                o = attend(q, *kv_store[(i, own - 1)])
        else:  # first_global_window(w)
            gate = torch.sigmoid(torch.einsum("thd,hd->th", q, sd[f"{p}.self_attn.loop_window_gate"][row])
                                 + sd[f"{p}.self_attn.loop_window_gate_bias"][row])[..., None]
            o = gate * attend(q, *kv_store[(i, 0)]) + (1 - gate) * attend(q, k, v, kv_arg)
        o = o.reshape(T, -1) @ sd[f"{p}.self_attn.o_proj.weight"].T
        if gated:
            if lc.get("token_gates"):
                o = o * torch.sigmoid(x @ sd[f"{p}.loop_token_gate_attn"][row] + sd[f"{p}.loop_token_gate_attn_bias"][row])[:, None]
            o = sd[f"{p}.loop_gate_attn"][row] * o
        h = h + o
        x = rms(h, w_post, eps)
        if message is not None and "mlp" in targets:
            x = x + delta(p, "mlp", x, message * w_post)
        gu = x @ torch.cat([sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]]).T
        g_, u_ = gu.chunk(2, -1)
        y = (F.silu(g_) * u_) @ sd[f"{p}.mlp.down_proj.weight"].T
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
    return rms(h, sd["model.norm.weight"], eps) @ sd["model.embed_tokens.weight"].T


def _rel(got, ref):
    return float((got - ref).abs().max()) / float(ref.abs().max())


# ------------------------------------------------------------------ identity at initialisation
@pytest.mark.parametrize("case", sorted(CASES))
def test_converted_model_is_the_dense_model_at_every_depth(dense, tmp_path, case):
    """As converted, every option gives the dense model's prefill logits and greedy tokens bit for bit at depths
    1-3, also with chunked prefill and prefix-cache hits on both sides."""
    _convert(dense, tmp_path / "c", case)
    d_eng, c_eng = _engine(dense[2]), _engine(tmp_path / "c", max_loops=3)
    prompts = random_prompts(3, 6, 18, seed=2)
    for ids in prompts:
        ref = full_logits(d_eng, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c_eng, ids, depth), ref), depth
    sp = dict(max_new_tokens=8, temperature=0.0)
    want = [o["output_ids"] for o in d_eng.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        got = c_eng.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})
        assert [o["output_ids"] for o in got] == want, depth
    system = random_prompts(1, 20, 20, seed=9)[0]
    shared = [system + q for q in random_prompts(4, 3, 9, seed=10)]
    d_chunk = _engine(dense[2], chunked_prefill_size=7)
    c_chunk = _engine(tmp_path / "c", max_loops=3, chunked_prefill_size=7)
    want = [o["output_ids"] for o in d_chunk.generate(input_ids=shared, sampling_params=sp)]
    for depth in (3, 2):
        first = c_chunk.generate(input_ids=shared[:1], sampling_params={**sp, "num_loops": depth})
        rest = c_chunk.generate(input_ids=shared[1:], sampling_params={**sp, "num_loops": depth})
        assert [o["output_ids"] for o in first + rest] == want, depth
        assert all(o["meta_info"]["cached_tokens"] > 0 for o in rest)


# ------------------------------------------------------------------ trained-looking checkpoints
@pytest.mark.parametrize("case", sorted(CASES))
def test_moved_loop_tensors_match_the_reference(dense, tmp_path, case):
    """Random gates / window gates / message gates: the engine's prefill equals the unrolled reference at depths
    1-3 (depth 1 is the dense model), and passes 2+ do change the output."""
    cfg = dense[0]
    lc = _convert(dense, tmp_path / "c", case)
    sd = _move(tmp_path / "c")
    eng = _engine(tmp_path / "c", max_loops=3)
    for ids in random_prompts(2, 7, 15, seed=4):
        base = full_logits(eng, ids, 1)
        assert _rel(base, loop_reference(sd, cfg, ids, lc, 1)) < 1e-4
        for depth in (2, 3):
            got = full_logits(eng, ids, depth)
            assert _rel(got, loop_reference(sd, cfg, ids, lc, depth)) < 1e-4, depth
            assert not torch.allclose(got, base, atol=1e-3), depth


@pytest.mark.parametrize("case", ["token_gates", "share_prev2", "window", "restart"])
def test_per_request_depths_in_one_batch(dense, tmp_path, case):
    _convert(dense, tmp_path / "c", case)
    _move(tmp_path / "c")
    eng = _engine(tmp_path / "c", max_loops=3)
    prompts = random_prompts(3, 5, 12, seed=5)
    sps = [SamplingParams(max_new_tokens=6, temperature=0.0, num_loops=d) for d in (1, 2, 3)]
    mixed = [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=sps)]
    solo = [eng.generate(input_ids=p, sampling_params=s)["output_ids"] for p, s in zip(prompts, sps)]
    assert mixed == solo


@pytest.mark.parametrize("case", ["share_prev", "window", "restart"])
@pytest.mark.parametrize("depth", [2, 3])
def test_serving_paths_match_full_recompute(dense, tmp_path, case, depth):
    """Chunked prefill, prefix-cache hits and (first_global_window) the windowed KV pool with rows freed out of the
    window: every generated token and log-probability equals an uncached recompute of the whole sequence."""
    _convert(dense, tmp_path / "c", case)
    _move(tmp_path / "c")
    eng = _engine(tmp_path / "c", max_loops=3, chunked_prefill_size=5)
    if case == "window":
        assert len(eng.runner.families) == 2 and eng.runner.families[1].window == 4
    system = random_prompts(1, 18, 18, seed=11)[0]
    prompts = [system + q for q in random_prompts(4, 2, 9, seed=12)]
    sp = {"max_new_tokens": 10, "temperature": 0.0, "return_logprob": True, "num_loops": depth}
    outs = eng.generate(input_ids=prompts[:1], sampling_params=sp)
    outs += eng.generate(input_ids=prompts[1:], sampling_params=sp)
    assert all(o["meta_info"]["cached_tokens"] > 0 for o in outs[1:])
    for prompt, out in zip(prompts, outs):
        gen = out["output_ids"]
        logp = torch.log_softmax(full_logits(eng, prompt + gen, depth), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(logp[row].argmax()) == tok, (t, case)
            assert abs(float(logp[row, tok]) - out["meta_info"]["output_token_logprobs"][t]) < 1e-4


# ------------------------------------------------------------------ layouts and KV bytes
def test_layouts_bind_visits_and_count_kv_bytes():
    """share_prev / first_global_window as CacheLayout bindings, and their KV bytes per token (Qwen3-1.7B shapes:
    28 layers of 8 KV heads x 128, loop [11, 17), 3 passes, bf16)."""
    slots = {i: KVSlotSpec(8, 128) for i in range(28)}
    looped = range(11, 17)
    per_tok = 8 * 256 * 2  # bytes of one slot per token
    per = build_layout("per_loop", slots, looped, 3)
    assert per.bytes_per_token(2) == (28 + 12) * per_tok
    sp = build_layout("share_prev", slots, looped, 3)
    assert sp.num_slots == 28 and sp.bytes_per_token(2) == 28 * per_tok
    assert sp.slot(11, 2) == sp.slot(11, 1) == sp.slot(11, 0) and not sp.writes(11, 1) and sp.writes(11, 0)
    sp2 = build_layout("share_prev(2)", slots, looped, 3)
    assert sp2.num_slots == 34 and sp2.slot(12, 2) == sp2.slot(12, 1) != sp2.slot(12, 0)
    assert sp2.writes(12, 1) and not sp2.writes(12, 2)
    win = build_layout("first_global_window(64)", slots, looped, 3)
    fams = kv_families(win)
    assert [f.window for f in fams] == [None, 64] and len(fams[1].kv_slots) == 12
    assert fams[0].bytes_per_token(win, 2) == 28 * per_tok  # what grows with the context
    assert win.extra_reads(11, 2) == (win.slot(11, 0),) and win.extra_reads(11, 0) == () and win.writes(11, 1)
    for policy in ("last_loop(2)", "first_global_window", "share_prev(0)", "share_prev(x)"):
        with pytest.raises(ValueError):
            parse_kv_policy(policy)


def test_engine_pools_follow_the_layout(dense, tmp_path):
    """The KV pools size themselves from the layout: share_prev keeps the dense model's bytes per token (more tokens
    than per_loop in the same memory); first_global_window keeps them too, plus a second family of window rows
    (per running request, not per token of context)."""
    def pools(path, **kw):
        r = _engine(path, **kw).runner
        return [(f.window, f.bytes_per_token(r.cache_layout, 4)) for f in r.families], r.family_capacity

    (dense_fam,), _ = pools(dense[2])
    for case in ("share_prev", "window"):
        _convert(dense, tmp_path / case, case)
    fams, _ = pools(tmp_path / "share_prev", max_loops=3)
    assert fams == [dense_fam]
    fams, cap = pools(tmp_path / "window", max_loops=3, chunked_prefill_size=16)
    assert fams == [dense_fam, (4, dense_fam[1] * 6 // 6)]  # 3 looped layers x 2 window passes = 6 slots of 6
    assert cap[1] < cap[0]
    retrofit(dense[2], str(tmp_path / "per"), LOOP, loops=2, max_loops=3)
    assert pools(tmp_path / "per", max_loops=3)[0] == [(None, dense_fam[1] * 12 // 6)]


# ------------------------------------------------------------------ gradients
def _ckpt_grads(model):
    from simpleloop.train.model_io import export_hf_state_dict

    return export_hf_state_dict(model, {n: p.grad for n, p in model.named_parameters() if p.grad is not None})


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("case", sorted(CASES))
def test_gradients_match_the_reference(dense, tmp_path, case, recompute):
    """d(loss)/d(every checkpoint tensor) of the training forward (packed sequences, the training attention) =
    autograd through the unrolled reference, at depth 3, with and without per-layer recomputation."""
    from simpleloop.loop.runner import LoopRunner
    from simpleloop.train.batch import TrainAttention, TrainBatch
    from simpleloop.train.model_io import build_model
    from simpleloop.train.trainer import install_recompute

    if recompute and case not in ("token_gates", "window", "restart"):
        pytest.skip("recomputation: one case per mechanism")
    cfg = dense[0]
    lc = _convert(dense, tmp_path / "c", case)
    sd = _move(tmp_path / "c")
    seqs = random_prompts(2, 9, 13, seed=7)
    ck = {k: v.clone().requires_grad_(True) for k, v in sd.items()}
    loss_ref = 0.0
    for ids in seqs:
        logits = loop_reference(ck, cfg, ids, lc, 3)
        loss_ref = loss_ref + F.cross_entropy(logits, torch.tensor(ids[1:] + [-100]), ignore_index=-100, reduction="sum")
    loss_ref.backward()
    model, _, _ = build_model(str(tmp_path / "c"), dtype=torch.float32)
    if recompute:
        from simpleloop.train.model_io import decoder_layers

        install_recompute(decoder_layers(model))
    b = TrainBatch.from_sequences(seqs, model.cache_layout, TrainAttention("sdpa"))
    states = LoopRunner().run_train(model, b, 3)
    logits = model.compute_logits(model.coda(states[-1], b)).float()
    loss = F.cross_entropy(logits, b.labels, ignore_index=-100, reduction="sum")
    assert abs(float(loss) - float(loss_ref)) < 1e-4 * float(loss_ref)
    loss.backward()
    got = _ckpt_grads(model)
    new = [k for k in got if "loop_" in k]
    assert new, "no loop tensor got a gradient"
    for k, g in got.items():
        r = ck[k].grad
        assert float((g - r).abs().max()) <= 1e-4 * max(float(r.abs().max()), 1e-6), (k, float((g - r).abs().max()))


# ------------------------------------------------------------------ train -> export -> serve
def _data(path, n=4000):
    g = np.random.default_rng(0)
    toks = g.integers(1, VOCAB, n).astype(np.uint32)
    toks[g.random(n) < 0.06] = 0
    toks.tofile(path)
    return str(path)


@pytest.mark.parametrize("case", ["token_gates", "window_token", "share_prev", "restart"])
def test_train_export_and_serve(dense, tmp_path, case):
    """Step 0 starts at the base (KL 0 at the pass-1 exit, final exit equal to it); the loop tensors of pass 2 get
    updates and those of pass 3 none at depth 2; the step logs the gates' activation statistics; the export is served
    with prefill logits equal to the trained model's training forward, and mixed depths in one batch equal each
    request alone."""
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_train import _close, _forward

    from simpleloop.train.trainer import LoopTrainer, TrainConfig

    _convert(dense, tmp_path / "c", case)
    common = dict(model_path=str(tmp_path / "c"), data=_data(tmp_path / "t.bin"), eos_id=0, tokens_per_micro=96,
                  max_seq_len=48, steps=2, lr=1e-2, warmup_steps=1, dtype="float32", loss="retrofit", teacher=dense[2],
                  lr_mults={"loop_": 10.0}, no_decay=("loop_",), device="cpu")
    tr = LoopTrainer(TrainConfig(out_dir=str(tmp_path / "run"), depth="fixed:2", **common))
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    m = tr.train_step()
    # (the two exits' CE run apart, the final one through the fused CE: equal to float32 rounding)
    assert m["kl_exit1"] < 1e-9 and m["ce_final"] == pytest.approx(m["ce_exit1"], rel=1e-6), m
    # (step 1 opens the vector gates / message gains; the per-token and window gates, and the message down
    # projections, get non-zero gradients from step 2 on)
    tr.train_step()
    after = dict(tr.model.named_parameters())
    loop_names = [n for n in before if ".loop_" in n]
    assert loop_names
    for n in loop_names:
        new = after[n].detach()
        if "loop_messages" in n:  # (shared by passes 2+)
            assert not torch.equal(before[n], new), n
        else:  # rows per pass: pass 2 moved, pass 3 never ran
            assert not torch.equal(before[n][0], new[0]), n
            assert torch.equal(before[n][1], new[1]), n
    acts = {k for k in m if k.startswith(("token_gate_", "msg_", "window_gate_"))}
    want = {"token_gates": "token_gate_attn_p2_mean", "window_token": "window_gate_p2_mean", "share_prev": None,
            "restart": "msg_q_p2_gain_mean"}[case]
    assert want is None or want in acts, sorted(m)
    stats = tr.gate_stats()
    if case == "token_gates":
        assert "tgate_attn_w_p2_absmean" in stats and "gate_attn_p2_absmean" in stats
    if case == "restart":
        assert "msg_mlp_gain_absmean" in stats and not any(k.startswith("gate_") for k in stats)
    tr.train()
    eng = _engine(tmp_path / "run" / "hf", max_loops=3)
    prompts = random_prompts(3, 6, 10, seed=3)
    for d in (1, 2, 3):
        with torch.no_grad():
            b, states = _forward(tr.model, prompts, d)
            ours = tr.model.compute_logits(tr.model.coda(states[-1], b)).float().split(b.seq_lens)
        for p, o in zip(prompts, ours):
            assert _close(full_logits(eng, p, d), o, 1e-5), d
    sps = [SamplingParams(max_new_tokens=5, temperature=0.0, num_loops=d) for d in (1, 2, 3)]
    mixed = [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=sps)]
    solo = [eng.generate(input_ids=p, sampling_params=s)["output_ids"] for p, s in zip(prompts, sps)]
    assert mixed == solo


# ------------------------------------------------------------------ converter
def test_converter_writes_the_declared_tensors(dense, tmp_path):
    lc = _convert(dense, tmp_path / "w", "window_token")
    assert lc["kv_policies"] == ["first_global_window(4)"] and lc["token_gates"]
    from safetensors.torch import load_file

    sd = load_file(os.path.join(tmp_path / "w", "model.safetensors"))
    assert sd["model.layers.2.self_attn.loop_window_gate"].shape == (2, 4, 16)
    assert sd["model.layers.4.loop_token_gate_mlp_bias"].shape == (2,)
    assert not any(k.startswith("model.layers.5.loop") for k in sd)
    lc = _convert(dense, tmp_path / "r", "restart")
    sd = load_file(os.path.join(tmp_path / "r", "model.safetensors"))
    assert lc["topology"] == "restart" and lc["message_targets"] == ["q", "k", "v", "mlp"]
    assert not any("loop_gate_" in k for k in sd)
    assert sd["model.layers.3.loop_messages.v.down_weight"].shape == (8, 128)
    assert not sd["model.layers.3.loop_messages.v.gain_weight"].any()


@pytest.mark.parametrize("kw,match", [
    (dict(kv_policy="last_loop"), "per_loop"),
    (dict(kv_policy="share_prev(3)"), "per_loop"),
    (dict(kv_policy="first_global_window(4)", topology="restart"), "restart"),
    (dict(kv_policy="share_prev", topology="restart"), "restart"),
    (dict(topology="restart", token_gates=True), "restart"),
    (dict(topology="restart", gate_init=0.1), "restart"),
    (dict(topology="restart", pass_lora_rank=4), "restart"),
    (dict(topology="restart", message_targets=("attn", "q")), "attn"),
    (dict(topology="loopy"), "topology"),
])
def test_converter_refuses(dense, tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        retrofit(dense[2], str(tmp_path / "x"), LOOP, loops=2, max_loops=3, **kw)
    assert not os.path.exists(tmp_path / "x")


@pytest.mark.parametrize("case", ["restart", "share_prev", "window_token"])
def test_loop_block_at_the_edges(dense, tmp_path, case):
    """A loop block right after the first layer or ending at the last layer (no coda): identity at depths 1-3,
    and the moved checkpoint against the reference."""
    cfg = dense[0]
    L = cfg["num_hidden_layers"]
    for loop in ((1, 3), (L - 2, L)):
        out = tmp_path / f"c{loop[0]}"
        lc = _convert(dense, out, case, loop=loop)
        d_eng, c_eng = _engine(dense[2]), _engine(out, max_loops=3)
        ids = random_prompts(1, 11, 11, seed=8)[0]
        ref = full_logits(d_eng, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c_eng, ids, depth), ref), (loop, depth)
        sd = _move(out)
        c_eng = _engine(out, max_loops=3)
        for depth in (2, 3):
            assert _rel(full_logits(c_eng, ids, depth), loop_reference(sd, cfg, ids, lc, depth)) < 1e-4, (loop, depth)


@pytest.mark.parametrize("case", ["window_token", "restart"])
def test_fsdp_and_unsharded_training_agree(dense, tmp_path, case):
    """FSDP2 on a one-rank gloo group against unsharded training, retrofit loss at depth 3, gates moved: the same
    losses and parameters after two steps. Restart passes go through the layer's ``forward`` (message keyword), so
    FSDP's unit hooks and recomputation wrap them like every other visit."""
    from test_train import _trainer

    _convert(dense, tmp_path / "c", case)
    _move(tmp_path / "c", scale=0.4)
    data = _data(tmp_path / "t.bin")
    out = {}
    for fsdp in (False, True):
        tr = _trainer(tmp_path, str(tmp_path / "c"), data, f"out{fsdp}", depth="fixed:3", fsdp=fsdp, loss="retrofit",
                      teacher=dense[2])
        try:
            assert tr.fsdp == fsdp
            losses = [tr.train_step()["loss"] for _ in range(2)]
            out[fsdp] = losses, {k: v.detach().clone() for k, v in tr.full_state_dict().items() if "loop_" in k}
        finally:
            tr.close()
    assert out[True][0] == pytest.approx(out[False][0], rel=1e-5)
    for k, v in out[False][1].items():
        assert torch.allclose(out[True][1][k], v, rtol=1e-4, atol=1e-6), k
