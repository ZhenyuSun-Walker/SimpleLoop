"""Dense Qwen3 and the gated shallow-loop retrofit (models/qwen3_loop.py, train/retrofit.py): the dense
model against an independent reference, the converted checkpoint equal to the dense model at every depth
at initialisation (bit for bit), the gated passes against a reference once the gates move, per-request
depth in one batch, and the retrofit loss at initialisation. CPU, float32 (bf16 kernels: test_train_gpu.py)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import VOCAB, full_logits, random_prompts
from reference_models import _F32, attend, mlp, rms, rope
from simpleloop import Engine, ServerArgs
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.train.retrofit import default_loop_layers, retrofit
from simpleloop.train.trainer import LoopTrainer, TrainConfig

L = 6


def qwen3_config(**kw) -> dict:
    return {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": 64,
        "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "num_hidden_layers": L, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 512,
        "tie_word_embeddings": True, "eos_token_id": VOCAB + 1, "torch_dtype": "float32", **kw,
    }


def qwen3_checkpoint(cfg, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    H, I, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    sd = {"model.embed_tokens.weight": torch.randn(V, H, generator=g), "model.norm.weight": 1 + 0.1 * torch.randn(H, generator=g)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        for n, shape in [("self_attn.q_proj", (nh * d, H)), ("self_attn.k_proj", (nkv * d, H)), ("self_attn.v_proj", (nkv * d, H)),
                         ("self_attn.o_proj", (H, nh * d)), ("mlp.gate_proj", (I, H)), ("mlp.up_proj", (I, H)), ("mlp.down_proj", (H, I))]:
            sd[f"{p}.{n}.weight"] = 0.15 * torch.randn(shape, generator=g)
        for n, size in [("input_layernorm", H), ("post_attention_layernorm", H), ("self_attn.q_norm", d), ("self_attn.k_norm", d)]:
            sd[f"{p}.{n}.weight"] = 1 + 0.1 * torch.randn(size, generator=g)
    return sd


def qwen3_reference(sd, cfg, ids, loop=None, loops=1, lora_scale=1.0):
    """Unrolled Qwen3 on the hidden state (no delta / residual pair); ``loop=(a, b)``: layers [a, b) run
    ``loops`` times, pass p >= 2 adding ``loop_gate_*[p - 2] * f`` to the hidden state, ``f`` with that pass's
    LoRA deltas and norms where ``sd`` has them (``loop_lora_*`` / ``loop_*norm*``)."""
    sd, eps, T = {k: v.float() for k, v in sd.items()}, cfg["rms_norm_eps"], len(ids)
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    pos = torch.arange(T)
    h = sd["model.embed_tokens.weight"][torch.tensor(ids)]

    def lin(x, p, mod, name, weights, r):
        """x @ [weights].T, plus pass r's LoRA delta of the fused projection ``name``."""
        y = x @ torch.cat([sd[f"{p}.{mod}.{w}.weight"] for w in weights]).T
        a = sd.get(f"{p}.{mod}.loop_lora_{name}_a")
        if r is not None and a is not None:
            y = y + lora_scale * (x @ a[r].T) @ sd[f"{p}.{mod}.loop_lora_{name}_b"][r].T
        return y

    def norm_w(p, base, own, r):
        return sd.get(f"{p}.{own}.{r}.weight", sd[f"{p}.{base}.weight"]) if r is not None else sd[f"{p}.{base}.weight"]

    def layer(h, i, gate_row=None):
        p, r = f"model.layers.{i}", gate_row
        x = rms(h, norm_w(p, "input_layernorm", "loop_input_layernorm", r), eps)
        q, k, v = lin(x, p, "self_attn", "qkv", ["q_proj", "k_proj", "v_proj"], r).split([nh * d, nkv * d, nkv * d], -1)
        q = rms(q.reshape(T, nh, d), norm_w(p, "self_attn.q_norm", "self_attn.loop_q_norm", r), eps)
        k = rms(k.reshape(T, nkv, d), norm_w(p, "self_attn.k_norm", "self_attn.loop_k_norm", r), eps)
        a = attend(rope(q, pos, cfg["rope_theta"]), rope(k, pos, cfg["rope_theta"]), v.reshape(T, nkv, d)).reshape(T, -1)
        a = lin(a, p, "self_attn", "o", ["o_proj"], r)
        h = h + (a if gate_row is None else sd[f"{p}.loop_gate_attn"][gate_row] * a)
        x = rms(h, norm_w(p, "post_attention_layernorm", "loop_post_attention_layernorm", r), eps)
        g, u = lin(x, p, "mlp", "gate_up", ["gate_proj", "up_proj"], r).chunk(2, -1)
        y = F.silu(g) * u
        m = lin(y, p, "mlp", "down", ["down_proj"], r)
        return h + (m if gate_row is None else sd[f"{p}.loop_gate_mlp"][gate_row] * m)

    a, b = loop or (cfg["num_hidden_layers"], cfg["num_hidden_layers"])
    for i in range(a):
        h = layer(h, i)
    for r in range(loops if loop else 0):
        for i in range(a, b):
            h = layer(h, i, None if r == 0 else r - 1)
    for i in range(b, cfg["num_hidden_layers"]):
        h = layer(h, i)
    return rms(h, sd["model.norm.weight"], eps) @ sd["model.embed_tokens.weight"].T


def write_tokenizer(path, swap=None):
    """A word-level ``tokenizer.json`` over the tiny models' VOCAB ids (``swap``: two ids exchanged). A teacher other
    than the trained checkpoint must have the same tokenizer files (LoopTrainer refuses one it cannot compare)."""
    from tokenizers import Tokenizer, models

    vocab = {f"t{i}": i for i in range(VOCAB)}
    if swap:
        a, b = swap
        vocab[f"t{a}"], vocab[f"t{b}"] = b, a
    Tokenizer(models.WordLevel(vocab, unk_token="t0")).save(os.path.join(path, "tokenizer.json"))


def _write(path, cfg, sd):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f)
    write_tokenizer(path)
    return str(path)


def _engine(path, **kw):
    return Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cpu", dtype="float32",
                             max_total_tokens=4096, max_running_requests=8, **kw))


@pytest.fixture
def dense(tmp_path):
    cfg = qwen3_config()
    sd = qwen3_checkpoint(cfg)
    return cfg, sd, _write(tmp_path / "dense", cfg, sd)


def test_dense_qwen3_matches_reference(dense):
    cfg, sd, path = dense
    eng = _engine(path)
    for ids in random_prompts(3, 5, 20, seed=1):
        ref = qwen3_reference(sd, cfg, ids)
        got = full_logits(eng, ids)
        assert float((got - ref).abs().max()) < 1e-4 * float(ref.abs().max())


def test_default_loop_layers():
    assert default_loop_layers(28) == (11, 17)  # Qwen3-1.7B: the report's [11, 17)
    assert default_loop_layers(36) == (14, 22)  # Qwen3-4B: [14, 22)


def test_converted_model_is_the_dense_model_at_every_depth(dense, tmp_path):
    """Gates at 0: logits and greedy generations at depth 1, 2 and 3 equal the dense model's bit for bit."""
    cfg, sd, path = dense
    out = tmp_path / "loop"
    rep = retrofit(path, str(out), (2, 4), loops=2, max_loops=3)
    assert rep["names_match"] and rep["gate_tensors"] == 4
    conv = json.load(open(out / "config.json"))
    assert conv["architectures"] == ["Qwen3LoopForCausalLM"] and conv["loop_config"]["loop_range"] == [2, 4]
    d_eng, c_eng = _engine(path), _engine(out, max_loops=3)
    assert c_eng.runner.loop_spec.max_loops == 3 and c_eng.runner.default_loops == 2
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


def _moved_gates(path, out, seed=3):
    """The converted checkpoint with random gates (a trained-looking model)."""
    from safetensors.torch import load_file, save_file

    sd = load_file(os.path.join(out, "model.safetensors"))
    g = torch.Generator().manual_seed(seed)
    for k in sd:
        if "loop_gate" in k:
            sd[k] = 0.5 * torch.randn(sd[k].shape, generator=g)
    save_file(sd, os.path.join(out, "model.safetensors"))
    return sd


def test_gated_passes_match_the_hidden_state_reference(dense, tmp_path):
    cfg, _, path = dense
    out = tmp_path / "loop"
    retrofit(path, str(out), (2, 5), loops=2, max_loops=3)
    sd = _moved_gates(path, out)
    eng = _engine(out, max_loops=3)
    for ids in random_prompts(2, 7, 15, seed=4):
        base = full_logits(eng, ids, 1)
        for depth in (2, 3):
            ref = qwen3_reference(sd, cfg, ids, loop=(2, 5), loops=depth)
            got = full_logits(eng, ids, depth)
            assert float((got - ref).abs().max()) < 1e-4 * float(ref.abs().max()), depth
            assert not torch.allclose(got, base)


def test_per_request_depths_in_one_batch(dense, tmp_path):
    cfg, _, path = dense
    out = tmp_path / "loop"
    retrofit(path, str(out), (2, 4), loops=2, max_loops=3)
    _moved_gates(path, out)
    eng = _engine(out, max_loops=3)
    prompts = random_prompts(3, 5, 12, seed=5)
    sps = [SamplingParams(max_new_tokens=6, temperature=0.0, num_loops=d) for d in (1, 2, 3)]
    mixed = [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=sps)]
    solo = [eng.generate(input_ids=p, sampling_params=s)["output_ids"] for p, s in zip(prompts, sps)]
    assert mixed == solo


def _data(path, n=4000):
    g = np.random.default_rng(0)
    toks = g.integers(1, VOCAB, n).astype(np.uint32)
    toks[g.random(n) < 0.06] = 0
    toks.tofile(path)
    return str(path)


def test_retrofit_training_starts_at_the_base_and_moves_the_gates(dense, tmp_path):
    """Step 0 of the retrofit recipe: the pass-1 exit is the teacher (KL 0), the final exit equals it
    (gates 0), and the gates get gradients; the twin run (looping off) never touches them."""
    cfg, _, path = dense
    out = tmp_path / "loop"
    retrofit(path, str(out), (2, 4), loops=2, max_loops=3)
    common = dict(model_path=str(out), data=_data(tmp_path / "t.bin"), eos_id=0, tokens_per_micro=96,
                  max_seq_len=48, steps=3, lr=1e-3, warmup_steps=1, dtype="float32", loss="retrofit",
                  teacher=path, lr_mults={"loop_gate": 10.0}, no_decay=("loop_gate",), device="cpu")
    tr = LoopTrainer(TrainConfig(out_dir=str(tmp_path / "run"), depth="fixed:2", **common))
    assert tr.teacher is not None and tr.teacher_depth == 1
    m = tr.train_step()
    # (the two exits' CE run apart, the final one through the fused CE: equal to float32 rounding)
    assert m["kl_exit1"] < 1e-9 and m["ce_final"] == pytest.approx(m["ce_exit1"], rel=1e-6), m
    gates = {n: p for n, p in tr.model.named_parameters() if "loop_gate" in n}
    assert gates and all(float(p[0].abs().max()) > 0 for p in gates.values())  # pass-2 rows moved
    assert all(float(p[1].abs().max()) == 0 for p in gates.values())  # pass 3 never ran
    twin = LoopTrainer(TrainConfig(out_dir=str(tmp_path / "twin"), twin=True, **common))
    m = twin.train_step()
    assert "ce_exit1" not in m and twin.depth.describe() == {"policy": "fixed", "depth": 1}
    assert all(float(p.abs().max()) == 0 for n, p in twin.model.named_parameters() if "loop_gate" in n)


def test_retrofit_refuses_shared_kv(dense, tmp_path):
    """last_loop shares a looped layer's KV among its passes: decoding at depth >= 2 then reads earlier
    tokens' last-pass K/V, so the converted model would not be the dense model at initialisation."""
    cfg, _, path = dense
    with pytest.raises(ValueError, match="per_loop"):
        retrofit(path, str(tmp_path / "x"), (2, 4), loops=2, max_loops=3, kv_policy="last_loop")
    assert not os.path.exists(tmp_path / "x")


# ------------------------------------------------------------------ per-pass parameters (LoRA, norms)
def _with_pass_params(path, out, seed, rank=4, norms=True, targets=None, gates=0.5):
    """Retrofit [2, 5) with per-pass LoRA / norms; then random gates and (``seed``) random B factors and norms
    (a trained-looking model). Returns the checkpoint's tensors."""
    from safetensors.torch import load_file, save_file

    retrofit(path, str(out), (2, 5), loops=2, max_loops=3, pass_lora_rank=rank, pass_norms=norms,
             pass_lora_targets=targets, pass_lora_scale=0.5)
    sd = load_file(os.path.join(out, "model.safetensors"))
    g = torch.Generator().manual_seed(seed)
    for k in sd:
        if "loop_gate" in k:
            sd[k] = gates * torch.randn(sd[k].shape, generator=g)
        elif k.endswith("_b") and "loop_lora" in k:
            sd[k] = 0.3 * torch.randn(sd[k].shape, generator=g)
        elif "loop_" in k and k.endswith(".weight"):
            sd[k] = 1 + 0.2 * torch.randn(sd[k].shape, generator=g)
    save_file(sd, os.path.join(out, "model.safetensors"))
    return sd


def test_per_pass_parameters_start_as_no_ops(dense, tmp_path):
    """The retrofit's LoRA factors (B = 0) and norm copies change nothing: at gates 0 the converted model is the
    dense model bit for bit; with the same moved gates it equals the plain converted checkpoint bit for bit."""
    from safetensors.torch import load_file, save_file

    cfg, sd, path = dense
    plain, lora = tmp_path / "plain", tmp_path / "lora"
    retrofit(path, str(plain), (2, 5), loops=2, max_loops=3)
    rep = retrofit(path, str(lora), (2, 5), loops=2, max_loops=3, pass_lora_rank=4, pass_norms=True)
    lc = json.load(open(lora / "config.json"))["loop_config"]
    assert lc["pass_lora_rank"] == 4 and lc["pass_norms"] and lc["pass_lora_targets"] == ["qkv", "o", "gate_up", "down"]
    assert rep["pass_tensors"] == 3 * (4 * 2 + 4 * 2)  # 3 layers x (4 targets x A, B + 4 norms x 2 passes)
    d_eng, l_eng = _engine(path), _engine(lora, max_loops=3)
    prompts = random_prompts(2, 6, 14, seed=7)
    for ids in prompts:
        ref = full_logits(d_eng, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(l_eng, ids, depth), ref), depth
    gates = _moved_gates(path, plain)
    lsd = load_file(os.path.join(lora, "model.safetensors"))
    lsd.update({k: v for k, v in gates.items() if "loop_gate" in k})
    save_file(lsd, os.path.join(lora, "model.safetensors"))
    p_eng, l_eng = _engine(plain, max_loops=3), _engine(lora, max_loops=3)
    for ids in prompts:
        for depth in (2, 3):
            assert torch.equal(full_logits(l_eng, ids, depth), full_logits(p_eng, ids, depth)), depth
    sp = dict(max_new_tokens=6, temperature=0.0, num_loops=3)
    assert [o["output_ids"] for o in l_eng.generate(input_ids=prompts, sampling_params=sp)] == \
        [o["output_ids"] for o in p_eng.generate(input_ids=prompts, sampling_params=sp)]


def test_dummy_weights_start_per_pass_parameters_as_no_ops(dense, tmp_path):
    """``--load-format dummy`` on a config with per-pass parameters: their norms at 1 as the shared norms, the LoRA
    B factors at 0 (random ones made passes 2+ another model: near-uniform attention, active deltas); A random."""
    _, _, path = dense
    out = tmp_path / "lora"
    retrofit(path, str(out), (2, 5), loops=2, max_loops=3, pass_lora_rank=4, pass_norms=True)
    params = dict(_engine(out, load_format="dummy", max_loops=3).runner.model.named_parameters())
    norms = [n for n in params if ".loop_" in n and "norm" in n]
    b = [n for n in params if "loop_lora_" in n and n.endswith("_b")]
    a = [n for n in params if "loop_lora_" in n and n.endswith("_a")]
    assert len(norms) == 3 * 4 * 2 and len(b) == len(a) == 3 * 4  # 3 layers x (4 norms x 2 passes; 4 targets)
    assert all(torch.all(params[n] == 1) for n in norms)
    assert all(not params[n].any() for n in b) and all(params[n].std() > 0 for n in a)


@pytest.mark.parametrize("targets,norms", [(None, True), (("qkv", "down"), False), ((), True)])
def test_per_pass_parameters_match_the_reference(dense, tmp_path, targets, norms):
    """Trained-looking per-pass LoRA deltas / norms: the engine's prefill equals the unrolled reference at
    depths 2 and 3 (pass 2 and pass 3 each with their own parameters), and depth 1 ignores them."""
    cfg, _, path = dense
    out = tmp_path / "lora"
    rank = 4 if targets != () else 0
    sd = _with_pass_params(path, out, seed=11, rank=rank, norms=norms, targets=targets)
    eng = _engine(out, max_loops=3)
    for ids in random_prompts(2, 7, 15, seed=8):
        assert torch.allclose(full_logits(eng, ids, 1), qwen3_reference(sd, cfg, ids), atol=1e-4, rtol=1e-4)
        for depth in (2, 3):
            ref = qwen3_reference(sd, cfg, ids, loop=(2, 5), loops=depth, lora_scale=0.5)
            got = full_logits(eng, ids, depth)
            assert float((got - ref).abs().max()) < 1e-4 * float(ref.abs().max()), depth
            plain = qwen3_reference({k: v for k, v in sd.items() if "loop_" not in k or "loop_gate" in k},
                                    cfg, ids, loop=(2, 5), loops=depth)
            assert not torch.allclose(got, plain, atol=1e-3)  # (the per-pass parameters matter)


def test_per_pass_parameters_train_export_and_serve(dense, tmp_path):
    """The trainer reaches the per-pass parameters (gradients only for the passes that ran; none at depth 1),
    exports them under the checkpoint's names, and the engine serves the export with prefill logits equal to
    the trained model's training forward; mixed depths in one batch equal each request alone."""
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_train import _close, _forward

    cfg, _, path = dense
    out = tmp_path / "lora"
    _with_pass_params(path, out, seed=12, gates=0.3)
    common = dict(model_path=str(out), data=_data(tmp_path / "t.bin"), eos_id=0, tokens_per_micro=96,
                  max_seq_len=48, steps=2, lr=1e-3, warmup_steps=1, dtype="float32", loss="retrofit", teacher=path,
                  lr_mults={"loop_gate": 10.0, "loop_lora|loop_.*norm": 10.0}, no_decay=("loop_gate", "loop_lora"),
                  device="cpu")
    tr = LoopTrainer(TrainConfig(out_dir=str(tmp_path / "run"), depth="fixed:2", **common))
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    tr.train_step()
    moved = {n for n, p in tr.model.named_parameters() if not torch.equal(before[n], p.detach())}
    pass2 = [n for n in before if "loop_lora" in n or "loop_" in n and n.endswith("norm.0.weight")]
    assert len(pass2) == 3 * (8 + 4) and all(n in moved for n in pass2), sorted(set(pass2) - moved)[:4]
    # pass 3 never ran: its rows did not move
    for n, p in tr.model.named_parameters():
        if "loop_lora" in n:
            assert torch.equal(p.detach()[1], before[n][1]), n
        elif n.split(".")[-2] == "1" and "loop_" in n:  # loop_*norm.1.weight = pass 3
            assert torch.equal(p.detach(), before[n]), n
    tr.train()
    hf = tmp_path / "run" / "hf"
    eng = _engine(hf, max_loops=3)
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
    tw = LoopTrainer(TrainConfig(out_dir=str(tmp_path / "twin"), twin=True, **common))
    b4 = {n: p.detach().clone() for n, p in tw.model.named_parameters() if "loop_" in n}
    tw.train_step()
    assert all(torch.equal(p.detach(), b4[n]) for n, p in tw.model.named_parameters() if "loop_" in n)


def test_retrofit_refuses_unknown_lora_targets(dense, tmp_path):
    cfg, _, path = dense
    with pytest.raises(ValueError, match="targets"):
        retrofit(path, str(tmp_path / "x"), (2, 4), pass_lora_rank=4, pass_lora_targets=("qkv", "lm_head"))


def _digests(path) -> dict:
    import hashlib

    return {n: hashlib.sha256(open(os.path.join(path, n), "rb").read()).hexdigest() for n in sorted(os.listdir(path))}


def test_retrofit_never_writes_over_the_base_or_other_files(dense, tmp_path, monkeypatch):
    """T02: ``--out`` equal to the base (or a link to it) deleted its weights before writing the new ones, and an
    ``--out`` with files in it lost every ``.safetensors`` file there. Each is refused before anything is written;
    a failed write leaves neither ``--out`` nor a temporary directory, and the base as it was."""
    import safetensors.torch

    cfg, _, path = dense
    base = _digests(path)
    os.symlink(path, tmp_path / "link")
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "adapter.safetensors").write_bytes(b"x")
    for out, match in ((path, "base checkpoint itself"), (str(tmp_path / "link"), "base checkpoint itself"),
                       (path + "/", "base checkpoint itself"), (str(tmp_path / "taken"), "not an empty directory")):
        with pytest.raises(ValueError, match=match):
            retrofit(path, out, (2, 4), loops=2, max_loops=3)
    assert _digests(path) == base and os.listdir(tmp_path / "taken") == ["adapter.safetensors"]

    def failing(*a, **kw):
        raise OSError("simulated: disk full")

    monkeypatch.setattr(safetensors.torch, "save_file", failing)
    with pytest.raises(OSError, match="disk full"):
        retrofit(path, str(tmp_path / "loop"), (2, 4), loops=2, max_loops=3)
    monkeypatch.undo()
    assert sorted(os.listdir(tmp_path)) == ["dense", "link", "taken"] and _digests(path) == base
    (tmp_path / "empty").mkdir()
    rep = retrofit(path, str(tmp_path / "empty"), (2, 4), loops=2, max_loops=3)  # (an empty directory is fine)
    assert rep["gate_tensors"] > 0 and _digests(path) == base


def test_retrofit_and_the_model_refuse_a_single_pass_block(dense, tmp_path):
    """T11: ``--max-loops 1`` wrote gate tensors with no rows, a checkpoint the model then failed to load with a
    shape error; the conversion refuses it, and so does the model on such a config."""
    from simpleloop.loop.spec import LoopRuntime
    from simpleloop.models.qwen3_loop import Qwen3LoopForCausalLM
    from simpleloop.utils.hf_config import HFConfig

    cfg, _, path = dense
    with pytest.raises(ValueError, match="at least 2 passes"):
        retrofit(path, str(tmp_path / "loop"), (2, 4), loops=1, max_loops=1)
    assert not (tmp_path / "loop").exists()
    out = tmp_path / "ok"
    retrofit(path, str(out), (2, 4), loops=2, max_loops=3)
    c = json.loads((out / "config.json").read_text())
    c["loop_config"].update(max_loops=1, num_loops=1)
    with pytest.raises(ValueError, match="at least 2 passes"):
        Qwen3LoopForCausalLM(HFConfig(c), LoopRuntime(max_loops=1, kv_policy="per_loop"))


def test_retrofit_names_the_base_and_carries_only_known_files(dense, tmp_path):
    """R04: the converted config recorded the base's absolute path, and every non-weight file of the base came
    along (notes, hidden files). The base is named by its directory's name (a Hub id as given); the copy holds the
    tokenizer-type files and the config's remote-code modules only."""
    cfg, _, path = dense
    for fn in ("notes.md", ".env", "generation_config.json", "special_tokens_map.json"):
        with open(os.path.join(path, fn), "w") as f:
            f.write("{}")
    out = tmp_path / "loop"
    retrofit(path, str(out), (2, 4), loops=2, max_loops=3)
    lc = json.loads((out / "config.json").read_text())["loop_config"]
    assert lc["base_model"] == "dense"
    assert sorted(os.listdir(out)) == ["config.json", "generation_config.json", "model.safetensors",
                                       "special_tokens_map.json", "tokenizer.json", "training_info.json"]
    for fn in ("config.json", "training_info.json"):
        assert str(tmp_path) not in (out / fn).read_text()
