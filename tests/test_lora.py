"""LoRA training (simpleloop/train/lora.py): a delta starts as the base exactly, the merged weights equal the trained
deltas on every architecture the trainer covers (looped layers included), only the deltas train, checkpoints hold the
deltas alone and resume bit for bit, FSDP agrees with unsharded training, and the merged export (and an adapter merged
afterwards) serves in the engine. CPU, float32."""

from __future__ import annotations

import json
import os

import pytest
import torch

from conftest import CONFIGS, full_logits, random_prompts
from test_train import _close, _forward, _local, _model, _trainer, _write_checkpoint, _write_data
from simpleloop.train.lora import (LoraConfig, apply_lora, freeze_base, is_lora_param, load_adapter, merge_adapter,
                                   merge_state)
from simpleloop.train.model_io import build_model, export_hf_state_dict


def _logits(model, prompts, loops):
    with torch.no_grad():
        b, states = _forward(model, prompts, loops)
        return model.compute_logits(model.coda(states[-1], b)).float()


def _randomize_deltas(model, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".lora.b"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)


def _merged_model(model, cfg, scale):
    """A fresh model of ``cfg`` loaded with ``model``'s deltas merged into its weights (through the export names)."""
    merged = merge_state({n: p.detach() for n, p in model.named_parameters()}, scale)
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


@pytest.mark.parametrize("arch", ["ouro", "nanbeige", "iquest", "dory"])
def test_deltas_start_as_the_base_and_merge_exactly(arch):
    cfg = CONFIGS[arch]()
    model, spec = _model(arch, cfg)
    prompts = random_prompts(3, 5, 12, seed=1)
    loops = max(spec.max_loops, 2)
    base = _logits(model, prompts, loops)
    lora = LoraConfig(rank=4, targets=("qkv", "o", "gate_up", "down") + (("g",) if arch == "dory" else ()))
    names = apply_lora(model, lora)
    assert names and all(n.endswith(("qkv_proj", "o_proj", "gate_up_proj", "down_proj", "g_proj")) for n in names)
    assert torch.equal(_logits(model, prompts, loops), base)  # (B = 0: exactly the base)
    _randomize_deltas(model)
    trained = _logits(model, prompts, loops)
    assert not torch.allclose(trained, base, atol=1e-4)
    merged = _logits(_merged_model(model, cfg, lora.scale), prompts, loops)
    assert _close(merged, trained, 1e-5), float((merged - trained).abs().max())  # (float32 reassociation)


@pytest.mark.parametrize("kw", [{}, {"pass_lora_rank": 2, "kv_policy": "share_prev"},
                                {"topology": "restart", "message_rank": 4, "message_targets": ("q", "mlp")}],
                         ids=["chain", "pass_lora_share_prev", "restart"])
def test_retrofitted_models_merge_exactly(tmp_path, kw):
    ckpt = _retrofit_checkpoint(tmp_path, **kw)
    model, cfg, _ = build_model(ckpt)
    prompts = random_prompts(2, 5, 10, seed=4)
    targets = ("o", "gate_up", "down") if kw.get("topology") == "restart" else ("qkv", "o", "gate_up", "down")
    if kw.get("topology") == "restart":  # (its q messages multiply the qkv weight itself: refused there)
        with pytest.raises(ValueError, match="restart topology"):
            apply_lora(build_model(ckpt)[0], LoraConfig(rank=2))
    lora = LoraConfig(rank=2, targets=targets)
    apply_lora(model, lora)
    _randomize_deltas(model)
    for loops in (1, 3):
        trained = _logits(model, prompts, loops)
        merged = _logits(_merged_model(model, cfg.to_dict(), lora.scale), prompts, loops)
        assert _close(merged, trained, 1e-5), (loops, float((merged - trained).abs().max()))


def test_config_and_targets_are_checked():
    for bad in ({"rank": 0}, {"rank": 4, "dropout": 1.0}, {"rank": 4, "targets": ("qkv", "lm_head")},
                {"rank": 4, "alpha": -1.0}, {"rank": 4, "targets": ()}):
        with pytest.raises(ValueError):
            LoraConfig(**bad)
    assert LoraConfig(rank=8).scale == 2.0 and LoraConfig(rank=8, alpha=8).scale == 1.0
    model, _ = _model("ouro", CONFIGS["ouro"]())
    with pytest.raises(ValueError, match="no such projection"):  # (Ouro has no output gate)
        apply_lora(model, LoraConfig(rank=4, targets=("g",)))
    apply_lora(model, LoraConfig(rank=4))
    with pytest.raises(ValueError, match="already"):
        apply_lora(model, LoraConfig(rank=4))
    freeze_base(model, ["input_layernorm"])
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(is_lora_param(n) or "input_layernorm" in n for n in trainable)


def test_trainer_config_checks(tmp_path):
    from simpleloop.train.trainer import TrainConfig, check_train_config

    for bad in ({"lora_rank": -1}, {"lora_rank": 4, "lora_export": "zip"}, {"lora_train_also": ["norm"]},
                {"lora_rank": 4, "lora_targets": ("nope",)}, {"packing": "rows"}):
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
    assert any(not torch.equal(p, torch.zeros_like(p)) for n, p in straight.model.named_parameters() if n.endswith(".lora.b"))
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


@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_exports_serve_in_the_engine_and_the_adapter_merges_to_the_same_weights(tmp_path, arch):
    from safetensors.torch import load_file

    from simpleloop import Engine, ServerArgs

    cfg = CONFIGS[arch]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", arch, cfg)
    data = _write_data(tmp_path / "train.bin")
    tr = _trainer(tmp_path, ckpt, data, "out", depth="fixed:2", steps=3, lora_rank=4, lr=1e-2)
    tr.train()
    hf, adapter = tmp_path / "out" / "hf", tmp_path / "out" / "adapter"
    info = json.load(open(hf / "training_info.json"))
    assert info["lora"]["rank"] == 4 and info["lora"]["merged"]
    lcfg, tensors, meta = load_adapter(str(adapter))
    assert lcfg.rank == 4 and meta["base_model"] == "ckpt" and tensors and all(is_lora_param(n) for n in tensors)
    eng = Engine(ServerArgs(model_path=str(hf), skip_tokenizer_init=True, device="cpu", dtype="float32",
                            max_total_tokens=2048, max_running_requests=4))
    prompts = random_prompts(2, 6, 10, seed=2)
    ours = _logits(tr.model, prompts, 2).split([len(p) for p in prompts])
    for p, o in zip(prompts, ours):
        assert _close(full_logits(eng, p, 2), o, 1e-5)
    merge_adapter(ckpt, str(adapter), str(tmp_path / "merged"))
    a, b = load_file(str(hf / "model.safetensors")), load_file(str(tmp_path / "merged" / "model.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match="not an empty directory|exists"):
        merge_adapter(ckpt, str(adapter), str(tmp_path / "merged"))


def test_adapter_only_export_and_cli_flags(tmp_path):
    from simpleloop.train.__main__ import build_parser, config_from_args

    args = build_parser().parse_args(["--model", "m", "--out", "o", "--data", "d", "--lora-rank", "16",
                                      "--lora-alpha", "16", "--lora-targets", "qkv,o", "--lora-train-also", "norm",
                                      "--lora-export", "adapter", "--packing", "docs"])
    c = config_from_args(args)
    assert (c.lora_rank, c.lora_alpha, c.lora_targets, c.lora_train_also, c.lora_export, c.packing) == \
        (16, 16.0, ("qkv", "o"), ["norm"], "adapter", "docs")
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "train.bin")
    tr = _trainer(tmp_path, ckpt, data, "out", depth="fixed:2", steps=1, lora_rank=2, lora_export="adapter")
    tr.train()
    assert (tmp_path / "out" / "adapter" / "adapter_config.json").exists()
    assert not (tmp_path / "out" / "hf").exists()
