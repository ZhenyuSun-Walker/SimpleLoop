"""LoRA training (simpleloop/train/lora.py): PEFT's LoRA on the checkpoint's projections (one delta per projection,
also inside the engine's fused q/k/v and gate/up modules; PEFT's initialisation, scaling and defaults), the fused
variant, deltas that start as the base exactly, merged weights equal to the trained deltas on every architecture the
trainer covers (looped layers included), only the deltas training, checkpoints holding the deltas alone and resuming
bit for bit, FSDP agreeing with unsharded training, and exports: the merged checkpoint serves in the engine, the
adapter is PEFT's format (PEFT on transformers' Dory gives the trained model's logits) and merges to the same weights.
CPU, float32."""

from __future__ import annotations

import json
import math
import os

import pytest
import torch
import torch.nn.functional as F

from conftest import CONFIGS, full_logits, hf_dory, random_prompts
from test_train import _close, _forward, _local, _model, _trainer, _write_checkpoint, _write_data
from simpleloop.train.lora import (PEFT_PREFIX, PROJECTIONS, LoraConfig, apply_lora, freeze_base, is_lora_param,
                                   load_adapter, lora_modules, merge_adapter, merge_state, peft_tensors, resolve_targets,
                                   save_adapter)
from simpleloop.train.model_io import build_model, export_hf_state_dict


def _logits(model, prompts, loops):
    with torch.no_grad():
        b, states = _forward(model, prompts, loops)
        return model.compute_logits(model.coda(states[-1], b)).float()


def _randomize_deltas(model, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".lora.b." in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)


def _merged_model(model, cfg):
    """A fresh model of ``cfg`` loaded with ``model``'s deltas merged into its weights (through the export names)."""
    merged = merge_state(model, {n: p.detach() for n, p in model.named_parameters()})
    fresh, _, _ = build_model(config=cfg, load=False)
    fresh.load_weights(export_hf_state_dict(fresh, merged).items())
    return fresh


def _retrofit_checkpoint(tmp_path, **kw):
    from test_retrofit import _write, qwen3_checkpoint, qwen3_config

    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config()
    dense = _write(tmp_path / "dense", cfg, qwen3_checkpoint(cfg))
    out = str(tmp_path / "loop")
    kw.setdefault("gate_init", 0.0 if kw.get("topology") == "restart" else 0.1)  # (restart has no residual gates)
    retrofit(dense, out, (2, 4), loops=2, max_loops=3, **kw)
    return out


def test_peft_structure_initialisation_and_function():
    """Inside the fused qkv / gate_up modules every checkpoint projection has its own (A, B), initialised as PEFT
    initialises its LoraLayer (A: kaiming_uniform_(a=sqrt(5)) = U(+-1/sqrt(in)), B = 0); the module computes, per
    projection, W_s x + scale * B_s A_s x: what PEFT's separate q_proj / k_proj / v_proj modules compute."""
    model, _ = _model("ouro", CONFIGS["ouro"]())
    lora = LoraConfig(rank=4, alpha=16)
    paths = apply_lora(model, lora)
    assert lora.scale == 4.0 and {p.rpartition(".")[2] for p in paths} == {"q_proj", "k_proj", "v_proj", "o_proj",
                                                                           "gate_proj", "up_proj", "down_proj"}
    name, delta = next((n, d) for n, d in lora_modules(model).items() if n.endswith("qkv_proj"))
    mod = model.get_submodule(name)
    assert [g.key for g in delta.groups] == ["q_proj", "k_proj", "v_proj"]
    d_in = mod.weight.shape[1]
    for k in ("q_proj", "k_proj", "v_proj"):
        a, b = delta.a[k], delta.b[k]
        assert a.shape == (4, d_in) and float(a.abs().max()) <= 1 / math.sqrt(d_in)
        assert float(a.std()) > 0.3 / math.sqrt(d_in) and torch.count_nonzero(b) == 0
    assert not torch.equal(delta.a["q_proj"], delta.a["k_proj"])  # (independent, as separate modules)
    _randomize_deltas(model)
    x = torch.randn(5, d_in)
    with torch.no_grad():
        got = mod(x)
        ref = []
        for g in delta.groups:
            w = mod.weight[g.start : g.start + g.size]
            ref.append(x @ w.T + lora.scale * (x @ delta.a[g.key].T) @ delta.b[g.key].T)
        assert torch.allclose(got, torch.cat(ref, dim=-1), atol=1e-5)


def test_config_targets_and_defaults():
    for bad in ({"rank": 0}, {"rank": 4, "dropout": 1.0}, {"rank": 4, "targets": ("qkv", "lm_head")},
                {"rank": 4, "alpha": -1.0}, {"rank": 4, "targets": ()}, {"rank": 4, "variant": "dora"}):
        with pytest.raises(ValueError):
            LoraConfig(**bad)
    assert LoraConfig(rank=8).scale == 1.0 and LoraConfig(rank=8).alpha == 8.0  # (PEFT's defaults: alpha 8)
    assert LoraConfig(rank=16, alpha=8, rslora=True).scale == pytest.approx(2.0)
    assert resolve_targets(("qkv", "o")) == ("q_proj", "k_proj", "v_proj", "o_proj")
    assert resolve_targets("all-linear") == PROJECTIONS
    model, _ = _model("ouro", CONFIGS["ouro"]())
    with pytest.raises(ValueError, match="no such projection"):  # (Ouro has no output gate)
        apply_lora(model, LoraConfig(rank=4, targets=("q_proj", "g_proj")))
    apply_lora(model, LoraConfig(rank=4, targets=("q_proj", "v_proj")))  # (PEFT's usual Llama targets)
    delta = next(d for n, d in lora_modules(model).items() if n.endswith("qkv_proj"))
    assert [g.key for g in delta.groups] == ["q_proj", "v_proj"]
    with pytest.raises(ValueError, match="already"):
        apply_lora(model, LoraConfig(rank=4))
    fused, _ = _model("ouro", CONFIGS["ouro"]())
    with pytest.raises(ValueError, match="fused variant"):
        apply_lora(fused, LoraConfig(rank=4, targets=("q_proj",), variant="fused"))
    also = freeze_base(model, ["input_layernorm"])
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert also and trainable and all(is_lora_param(n) or n in also for n in trainable)


@pytest.mark.parametrize("variant", ["peft", "fused"])
@pytest.mark.parametrize("arch", ["ouro", "nanbeige", "iquest", "dory"])
def test_deltas_start_as_the_base_and_merge_exactly(arch, variant):
    cfg = CONFIGS[arch]()
    model, spec = _model(arch, cfg)
    prompts = random_prompts(3, 5, 12, seed=1)
    loops = max(spec.max_loops, 2)
    base = _logits(model, prompts, loops)
    lora = LoraConfig(rank=4, variant=variant)
    paths = apply_lora(model, lora)
    assert (arch == "dory") == any(p.endswith("g_proj") for p in paths)  # (all-linear takes Dory's output gate)
    assert torch.equal(_logits(model, prompts, loops), base)  # (B = 0: exactly the base)
    _randomize_deltas(model)
    trained = _logits(model, prompts, loops)
    assert not torch.allclose(trained, base, atol=1e-4)
    merged = _logits(_merged_model(model, cfg), prompts, loops)
    assert _close(merged, trained, 1e-5), float((merged - trained).abs().max())  # (float32 reassociation)


@pytest.mark.parametrize("kw", [{}, {"pass_lora_rank": 2, "kv_policy": "share_prev"},
                                {"topology": "restart", "message_rank": 4, "message_targets": ("q", "mlp")}],
                         ids=["chain", "pass_lora_share_prev", "restart"])
def test_retrofitted_models_merge_exactly(tmp_path, kw):
    ckpt = _retrofit_checkpoint(tmp_path, **kw)
    model, cfg, _ = build_model(ckpt)
    prompts = random_prompts(2, 5, 10, seed=4)
    targets = ("all-linear",)
    if kw.get("topology") == "restart":  # (its q messages multiply the q rows of the qkv weight: q_proj refused)
        with pytest.raises(ValueError, match="restart topology"):
            apply_lora(build_model(ckpt)[0], LoraConfig(rank=2))
        targets = ("k_proj", "v_proj", "o", "gate_up", "down")
    lora = LoraConfig(rank=2, targets=targets)
    apply_lora(model, lora)
    _randomize_deltas(model)
    for loops in (1, 3):
        trained = _logits(model, prompts, loops)
        merged = _logits(_merged_model(model, cfg.to_dict()), prompts, loops)
        assert _close(merged, trained, 1e-5), (loops, float((merged - trained).abs().max()))


LAYOUTS = {"one": (40, [(0, 40)]), "contiguous": (40, [(0, 16), (16, 12), (28, 12)]), "gaps": (40, [(0, 16), (28, 12)])}


def _reference_delta(x, a, b, s, rows, spans):
    parts, at = [], 0
    for ai, bi, (start, size) in zip(a, b, spans):
        if start > at:
            parts.append(x.new_zeros(x.shape[0], start - at))
        parts.append(s * F.linear(F.linear(x, ai), bi))
        at = start + size
    if at < rows:
        parts.append(x.new_zeros(x.shape[0], rows - at))
    return torch.cat(parts, dim=-1)


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("trained", [(), ("weight",), ("weight", "bias")], ids=["fixed", "w", "w_bias"])
def test_fused_delta_gives_the_reference_products_and_gradients(trained, layout):
    """``lora_linear`` (every group's A in one GEMM, their B as one block matrix, the delta's add folded into GEMMs
    forward and backward) = autograd over ``W x + bias`` plus each group's ``s B_g (A_g x)`` on its rows, zero on rows
    no group covers: outputs and the gradients of x, every A and B (and of W / bias when they train), float64; one
    group over every row (the fused variant), contiguous groups (q / k / v) and groups with rows between them
    (q / v only)."""
    from simpleloop.train.lora import lora_linear

    g = torch.Generator().manual_seed(0)
    rows, spans = LAYOUTS[layout]
    T, i, r, s = 37, 24, 4, 1.5

    def make(*shape, grad=True):
        return torch.randn(*shape, generator=g, dtype=torch.float64).requires_grad_(grad)

    x, w, bias = make(T, i), make(rows, i, grad="weight" in trained), make(rows, grad="bias" in trained)
    a, b = [make(r, i) for _ in spans], [make(n, r) for _, n in spans]
    lay = (rows, r, tuple(spans))
    gy = torch.randn(T, rows, generator=g, dtype=torch.float64)
    leaves = [t for t in (x, w, bias, *a, *b) if t.requires_grad]
    ref = F.linear(x, w, bias) + _reference_delta(x, a, b, s, rows, spans)
    want = torch.autograd.grad(ref, leaves, gy)
    got_y = lora_linear(x, w, bias, a, b, s, lay)
    got = torch.autograd.grad(got_y, leaves, gy)
    assert torch.allclose(got_y, ref, rtol=1e-12, atol=1e-12)
    for gw, gg in zip(want, got):
        assert gg.shape == gw.shape and torch.allclose(gg, gw, rtol=1e-12, atol=1e-12)
    n = len(spans)
    assert torch.autograd.gradcheck(lambda xx, *t: lora_linear(xx, w, bias, list(t[:n]), list(t[n:]), s, lay),
                                    (x, *a, *b))
    # [..., in] inputs, no bias, no autograd
    x3 = x.detach().view(1, T, i)
    with torch.no_grad():
        want3 = F.linear(x3, w) + _reference_delta(x3[0], a, b, s, rows, spans)[None]
        assert torch.allclose(lora_linear(x3, w, None, a, b, s, lay), want3, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("variant", ["peft", "fused"])
def test_lora_projection_forward_takes_the_fused_path_and_dropout_the_reference_one(variant):
    """A target projection runs ``lora_linear``: ``W x`` plus each group's ``s B_g (A_g x)`` on its rows (q and v of
    the qkv module here, k's rows unchanged); with delta dropout in training it adds ``LoraDelta`` computed apart
    (each projection its own mask), as the module's forward did before."""
    import simpleloop.train.lora as L

    model, _ = _model("ouro", CONFIGS["ouro"]())
    targets = ("q_proj", "v_proj") if variant == "peft" else ("qkv",)
    apply_lora(model, LoraConfig(rank=4, alpha=6.0, dropout=0.5, targets=targets, variant=variant))
    _randomize_deltas(model)
    mod = model.model.layers[0].self_attn.qkv_proj
    d = mod.lora
    x = torch.randn(5, mod.weight.shape[1])
    calls = []
    orig = L.lora_linear
    try:
        L.lora_linear = lambda *t: calls.append(1) or orig(*t)
        torch.set_grad_enabled(False)
        d.eval()
        want = F.linear(x, mod.weight) + d(x)
        rows = [s for g in d.groups for s in range(g.start, g.start + g.size)]
        assert torch.equal(mod(x)[:, [k for k in range(d.rows) if k not in rows]],
                           F.linear(x, mod.weight)[:, [k for k in range(d.rows) if k not in rows]])
        assert _close(mod(x), want, 1e-6) and len(calls) == 2
        d.train()
        torch.manual_seed(0)
        y = mod(x)
        torch.manual_seed(0)
        assert len(calls) == 2 and torch.equal(y, F.linear(x, mod.weight) + d(x))
    finally:
        L.lora_linear = orig
        torch.set_grad_enabled(True)


def test_delta_dropout_under_recomputation_gives_the_gradients_of_its_forward():
    """With delta dropout, recomputing a layer visit in backward replays its dropout masks (the trainer sets
    ``preserve_rng_state`` then): the gradients equal those without recomputation, from the same seed. Without the
    replay the recomputed visits draw other masks, and the gradients are not those of the loss."""
    from test_train import _loss

    from simpleloop.train.trainer import install_recompute

    cfg = CONFIGS["ouro"]()
    ids = random_prompts(2, 7, 13, seed=5)
    grads = {}
    for mode in ("none", "replay", "redraw"):
        model, _ = _model("ouro", cfg)
        apply_lora(model, LoraConfig(rank=4, dropout=0.3))
        _randomize_deltas(model)
        freeze_base(model)
        model.train()
        if mode != "none":
            install_recompute(list(model.model.layers), preserve_rng_state=mode == "replay")
        torch.manual_seed(7)
        _loss(model, ids, 3).backward()
        grads[mode] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert grads["none"] and grads["none"].keys() == grads["replay"].keys()
    assert all(torch.equal(grads["none"][n], grads["replay"][n]) for n in grads["none"])
    assert not all(torch.allclose(grads["none"][n], grads["redraw"][n]) for n in grads["none"])


def test_trainer_config_checks(tmp_path):
    from simpleloop.train.trainer import TrainConfig, check_train_config

    for bad in ({"lora_rank": -1}, {"lora_rank": 4, "lora_export": "zip"}, {"lora_train_also": ["norm"]},
                {"lora_rank": 4, "lora_targets": ("nope",)}, {"packing": "rows"}, {"lora_rank": 4, "lora_variant": "x"}):
        with pytest.raises(ValueError):
            check_train_config(TrainConfig(model_path="x", **bad))


def test_only_the_deltas_train_and_checkpoints_hold_them_alone(tmp_path):
    import torch.distributed.checkpoint as dcp

    cfg = CONFIGS["ouro"](tie_word_embeddings=True)
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "train.bin")
    kw = dict(lora_rank=4, lr=1e-2, depth="uniform:2-3")
    straight = _trainer(tmp_path, ckpt, data, "a", **kw)
    base = {n: p.detach().clone() for n, p in straight.model.named_parameters() if not is_lora_param(n)}
    for _ in range(4):
        straight.train_step()
    for n, p in straight.model.named_parameters():
        if is_lora_param(n):
            assert p.requires_grad
        else:
            assert not p.requires_grad and torch.equal(p, base[n]), n
    assert any(torch.count_nonzero(p) for n, p in straight.model.named_parameters() if ".lora.b." in n)
    trainable = [p for p in straight.model.parameters() if p.requires_grad]
    assert len(straight.optimizer.state) == len(trainable)
    first = _trainer(tmp_path, ckpt, data, "b", **kw)
    for _ in range(2):
        first.train_step()
    path = first.save_checkpoint()
    keys = set(dcp.FileSystemReader(path).read_metadata().state_dict_metadata)
    model_keys = {k for k in keys if k.startswith("model.")}
    assert model_keys and all(".lora." in k for k in model_keys), sorted(model_keys)[:5]
    assert json.load(open(os.path.join(path, "trainer_state.json")))["lora"]["rank"] == 4
    resumed = _trainer(tmp_path, ckpt, data, "b", **kw)
    assert resumed.step == 2
    for _ in range(2):
        resumed.train_step()
    for (n, p), (_, q) in zip(straight.model.named_parameters(), resumed.model.named_parameters()):
        assert torch.equal(p, q), n
    with pytest.raises(ValueError, match="LoRA settings"):
        _trainer(tmp_path, ckpt, data, "b", **{**kw, "lora_rank": 8})


def test_train_also_and_the_flop_count(tmp_path):
    cfg = CONFIGS["nanbeige"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "nanbeige", cfg)
    data = _write_data(tmp_path / "train.bin")
    full = _trainer(tmp_path, ckpt, data, "full", depth="fixed:2")
    lora = _trainer(tmp_path, ckpt, data, "lora", depth="fixed:2", lora_rank=4, lora_train_also=["norm"])
    assert full._trainable_count == full._param_count and full._head_mult == 6.0
    assert all(lora._trainable_count[i] < lora._param_count[i] for i in lora._param_count) and lora._head_mult == 4.0
    norms = {n: p.detach().clone() for n, p in lora.model.named_parameters() if "norm" in n}
    assert norms and all(lora.model.get_parameter(n).requires_grad for n in norms)
    m = lora.train_step()
    assert any(not torch.equal(lora.model.get_parameter(n), t) for n, t in norms.items())
    assert m["tokens"] == 96 * 2  # (stream packing: every token of the two micro-batches is real)


def test_fsdp_and_unsharded_lora_training_agree(tmp_path):
    cfg = CONFIGS["iquest"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "iquest", cfg)
    data = _write_data(tmp_path / "train.bin")
    losses, deltas = {}, {}
    for fsdp in (False, True):
        tr = _trainer(tmp_path, ckpt, data, f"o{fsdp}", depth="fixed:2", fsdp=fsdp, lora_rank=4, lr=1e-2)
        try:
            losses[fsdp] = [tr.train_step()["loss"] for _ in range(3)]
            deltas[fsdp] = {n: _local(p).clone() for n, p in tr.model.named_parameters() if is_lora_param(n)}
        finally:
            tr.close()
    assert losses[True] == pytest.approx(losses[False], rel=1e-5)
    for n in deltas[False]:
        assert float((deltas[True][n] - deltas[False][n]).abs().max()) <= 2 * 1e-2 * 3, n


@pytest.mark.parametrize("arch,variant,also", [("ouro", "peft", []), ("dory", "peft", []), ("ouro", "fused", []),
                                               ("nanbeige", "peft", ["norm"])])
def test_exports_serve_in_the_engine_and_the_adapter_merges_to_the_same_weights(tmp_path, arch, variant, also):
    from safetensors.torch import load_file

    from simpleloop import Engine, ServerArgs

    cfg = CONFIGS[arch]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", arch, cfg)
    data = _write_data(tmp_path / "train.bin")
    tr = _trainer(tmp_path, ckpt, data, "out", depth="fixed:2", steps=3, lora_rank=4, lr=1e-2, lora_variant=variant,
                  lora_train_also=also)
    tr.train()
    hf, adapter = tmp_path / "out" / "hf", tmp_path / "out" / "adapter"
    info = json.load(open(hf / "training_info.json"))
    assert info["lora"]["rank"] == 4 and info["lora"]["merged"] and info["lora"]["variant"] == variant
    pc = json.load(open(adapter / "adapter_config.json"))
    assert pc["peft_type"] == "LORA" and pc["r"] == 4 and pc["lora_alpha"] == 8.0
    assert pc["base_model_name_or_path"] == "ckpt"
    lcfg, tensors, meta = load_adapter(str(adapter))
    assert lcfg.rank == 4 and meta["base_model"] == "ckpt"
    assert sorted(meta["trained_also"]) == sorted(meta["trained_params"]) and bool(also) == bool(meta["trained_also"])
    assert tensors and all(k.startswith(PEFT_PREFIX) and k.endswith((".lora_A.weight", ".lora_B.weight")) for k in tensors)
    eng = Engine(ServerArgs(model_path=str(hf), skip_tokenizer_init=True, device="cpu", dtype="float32",
                            max_total_tokens=2048, max_running_requests=4))
    prompts = random_prompts(2, 6, 10, seed=2)
    ours = _logits(tr.model, prompts, 2).split([len(p) for p in prompts])
    for p, o in zip(prompts, ours):
        assert _close(full_logits(eng, p, 2), o, 1e-5)
    merge_adapter(ckpt, str(adapter), str(tmp_path / "merged"))  # (a fused adapter loads per projection: the same)
    a, b = load_file(str(hf / "model.safetensors")), load_file(str(tmp_path / "merged" / "model.safetensors"))
    assert a.keys() == b.keys()
    for k in a:
        assert _close(b[k], a[k], 1e-6), k
    with pytest.raises(ValueError, match="not an empty directory|exists"):
        merge_adapter(ckpt, str(adapter), str(tmp_path / "merged"))


def test_fsdp_holds_the_fixed_base_in_the_compute_dtype_outside_fsdp(tmp_path):
    """Under FSDP the fixed base stays out of FSDP (no shards, no all-gathers), in the compute dtype when its values
    are numbers of that dtype: the same losses, deltas and merged export as with the base kept as FSDP's fp32 master
    weights (cast to the compute dtype per all-gather). A base the compute dtype does not hold exactly stays FSDP's.
    (CPU: float16 compute, a checkpoint of float16 numbers, like a bf16 checkpoint on CUDA.)"""
    from safetensors.torch import load_file, save_file

    from simpleloop.train.trainer import LoopTrainer

    cfg = CONFIGS["ouro"](tie_word_embeddings=True)
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    path = os.path.join(ckpt, "model.safetensors")
    exact = {k: v.half().float() for k, v in load_file(path).items()}
    save_file(exact, path)
    data = _write_data(tmp_path / "train.bin")
    kw = dict(depth="fixed:2", fsdp=True, dtype="float16", lora_rank=4, lr=1e-2, steps=3, lora_export="both")
    runs = {}
    orig = LoopTrainer._fixed_outside_fsdp
    for mode in ("held", "fsdp"):
        if mode == "fsdp":
            LoopTrainer._fixed_outside_fsdp = lambda self: set()
        try:
            tr = _trainer(tmp_path, ckpt, data, mode, **kw)
            fixed = [p for p in tr.model.parameters() if not p.requires_grad]
            if mode == "held":
                assert fixed and all(p.dtype == torch.float16 and not hasattr(p, "full_tensor") for p in fixed)
                assert all(hasattr(p, "full_tensor") and p.dtype == torch.float32
                           for n, p in tr.model.named_parameters() if is_lora_param(n))
            losses = [tr.train_step()["loss"] for _ in range(3)]
            tr.export_hf(str(tmp_path / mode / "hf"), adapter_dir=str(tmp_path / mode / "adapter"))
            runs[mode] = losses, load_file(str(tmp_path / mode / "hf" / "model.safetensors")), \
                load_file(str(tmp_path / mode / "adapter" / "adapter_model.safetensors"))
        finally:
            LoopTrainer._fixed_outside_fsdp = orig
            tr.close()
    assert runs["held"][0] == runs["fsdp"][0]
    for i in (1, 2):
        a, b = runs["held"][i], runs["fsdp"][i]
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    # values float16 does not hold: kept as FSDP's float32 master weights
    save_file({k: v + 1e-4 * torch.rand_like(v) for k, v in exact.items()}, path)
    tr = _trainer(tmp_path, ckpt, data, "inexact", **kw)
    try:
        assert all(hasattr(p, "full_tensor") and p.dtype == torch.float32 for p in tr.model.parameters())
    finally:
        tr.close()


def test_peft_loads_the_adapter_on_transformers_dory(tmp_path):
    """The adapter is PEFT's own format under transformers' module names (Dory's checkpoint names differ from them:
    model.peft_module_name): PeftModel.from_pretrained on transformers' DoryForCausalLM computes the logits of the
    trained LoRA model."""
    pytest.importorskip("peft")
    from peft import PeftModel

    cfg = CONFIGS["dory"]()
    model, _ = _model("dory", cfg)
    lora = LoraConfig(rank=4, alpha=8.0)
    apply_lora(model, lora)
    _randomize_deltas(model)
    state = {n: p.detach() for n, p in model.named_parameters()}
    save_adapter(str(tmp_path / "adapter"), model, state, lora, cfg, "dory-tiny")
    ids = random_prompts(1, 12, 12, seed=5)[0]
    ours = _logits(model, [ids], cfg["n_recurrent_loops"])
    hf = PeftModel.from_pretrained(hf_dory(cfg), str(tmp_path / "adapter")).eval()
    with torch.no_grad():
        theirs = hf(torch.tensor([ids])).logits[0].float()
    assert _close(theirs, ours, 2e-4), float((theirs - ours).abs().max())
    names = {k[len(PEFT_PREFIX):] for k in peft_tensors(model, state)}
    assert "model.layers.0.self_attn.gate_proj.lora_A.weight" in names  # (Dory's g_proj, transformers' gate_proj)


def test_adapter_only_export_and_cli_flags(tmp_path):
    from simpleloop.train.__main__ import build_parser, config_from_args

    args = build_parser().parse_args(["--model", "m", "--out", "o", "--data", "d", "--lora-rank", "16",
                                      "--lora-alpha", "16", "--lora-targets", "q_proj,v_proj", "--lora-train-also",
                                      "norm", "--lora-export", "adapter", "--packing", "docs", "--lora-rslora",
                                      "--lora-variant", "fused"])
    c = config_from_args(args)
    assert (c.lora_rank, c.lora_alpha, c.lora_targets, c.lora_train_also, c.lora_export, c.packing, c.lora_rslora,
            c.lora_variant) == (16, 16.0, ("q_proj", "v_proj"), ["norm"], "adapter", "docs", True, "fused")
    assert config_from_args(build_parser().parse_args(["--model", "m", "--out", "o", "--data", "d"])).lora_alpha == 8.0
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "train.bin")
    tr = _trainer(tmp_path, ckpt, data, "out", depth="fixed:2", steps=1, lora_rank=2, lora_export="adapter")
    tr.train()
    assert (tmp_path / "out" / "adapter" / "adapter_config.json").exists()
    assert not (tmp_path / "out" / "hf").exists()
