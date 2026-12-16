"""Strict weight loading refuses malformed checkpoints before any forward (CPU, no checkpoint files).

* Fused parameters (q/k/v, gate/up) count their parts: one missing or one twice is an error naming the parameter
  and the checkpoint tensor; so is any other tensor that comes twice.
* Every checkpoint tensor is checked whole against the shape the module was built for before a rank's slice is
  taken of it: an extra row or column, or a width-1 tensor that ``copy_`` would broadcast, is an error on one rank
  and on each of two logical tensor-parallel ranks.
* A complete checkpoint loads as before: the same tensors, bit for bit.
* Inkling 2's quantized expert stacks: the scale table, the per-expert amax and the denominator against the
  stack's shape and format (``check_expert_parts``; the loader-level cases are in test_inkling.py).
* The RoPE cos / sin a forward batch shares between layers is keyed by the frequencies, not by base and type.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from conftest import CONFIGS, checkpoint_for
from simpleloop.distributed import parallel_state
from simpleloop.loop.spec import LoopRuntime
from simpleloop.models.registry import get_model_class
from simpleloop.utils.hf_config import HFConfig


def _build(cfg: dict, rank: int = 0, tp: int = 1):
    hf = HFConfig(cfg)
    cls = get_model_class(hf.architectures)
    spec = cls.get_loop_spec(hf)
    ctx = parallel_state.building_rank(rank, tp) if tp > 1 else contextlib.nullcontext()
    with torch.device("cpu"), ctx:
        model = cls(hf, LoopRuntime(max_loops=spec.default_loops, kv_policy=spec.default_kv_policy))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(float("nan"))  # (a part left unwritten would show)
    return model


def _load(model, sd):
    with torch.no_grad():
        return model.load_weights(list(sd))


# ------------------------------------------------------------------ complete checkpoints
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_a_complete_checkpoint_loads_bit_for_bit(arch):
    from simpleloop.train.model_io import export_hf_state_dict

    cfg = CONFIGS[arch]()
    sd = checkpoint_for(arch, cfg)
    model = _build(cfg)
    _load(model, sd.items())
    assert not any(torch.isnan(p).any() for p in model.parameters())
    out = export_hf_state_dict(model)
    common = set(out) & set(sd)
    assert len(common) >= len(out) - 1  # (a tied LM head is exported under the embedding's name only)
    for k in common:
        assert torch.equal(out[k], sd[k].to(out[k].dtype)), k


@pytest.mark.parametrize("rank", [0, 1])
def test_a_complete_checkpoint_loads_each_rank_its_rows(rank):
    cfg = CONFIGS["ouro"]()  # 4 heads over 2 KV heads: each of two ranks takes 2 and 1
    sd = checkpoint_for("ouro", cfg)
    model = _build(cfg, rank, 2)
    _load(model, sd.items())
    attn = model.model.layers[0].self_attn
    q, k, v = attn.qkv_proj.split(attn.qkv_proj.weight.T)
    p = "model.layers.0.self_attn."
    assert torch.equal(q.T, sd[p + "q_proj.weight"].chunk(2)[rank])
    assert torch.equal(k.T, sd[p + "k_proj.weight"].chunk(2)[rank])
    assert torch.equal(v.T, sd[p + "v_proj.weight"].chunk(2)[rank])
    assert torch.equal(attn.o_proj.weight, sd[p + "o_proj.weight"].chunk(2, dim=1)[rank])


# ------------------------------------------------------------------ W01: parts of fused parameters
def _ouro():
    cfg = CONFIGS["ouro"]()
    return cfg, checkpoint_for("ouro", cfg)


@pytest.mark.parametrize("drop, fused", [("model.layers.1.self_attn.k_proj.weight", "self_attn.qkv_proj.weight"),
                                         ("model.layers.0.mlp.up_proj.weight", "mlp.gate_up_proj.weight")])
def test_a_fused_parameter_with_a_part_missing_is_refused(drop, fused):
    cfg, sd = _ouro()
    del sd[drop]
    with pytest.raises(KeyError, match=fr"{fused}.*{drop}"):
        _load(_build(cfg), sd.items())


@pytest.mark.parametrize("name", ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight",
                                  "model.layers.0.input_layernorm.weight", "model.norm.weight"])
def test_a_tensor_twice_is_refused(name):
    cfg, sd = _ouro()
    items = list(sd.items()) + [(name, sd[name].clone())]
    with pytest.raises(KeyError, match="twice"):
        _load(_build(cfg), items)


# ------------------------------------------------------------------ W03: whole shapes before slicing
def _malformed(sd: dict, case: str) -> dict:
    sd = dict(sd)
    p = "model.layers.0."
    if case == "q extra row":
        t = sd[p + "self_attn.q_proj.weight"]
        sd[p + "self_attn.q_proj.weight"] = torch.cat([t, t[:1]])
    elif case == "k one column":  # (copy_ would broadcast it over the hidden size)
        sd[p + "self_attn.k_proj.weight"] = sd[p + "self_attn.k_proj.weight"][:, :1].contiguous()
    elif case == "v extra rows":
        t = sd[p + "self_attn.v_proj.weight"]
        sd[p + "self_attn.v_proj.weight"] = torch.cat([t, t])
    elif case == "gate one column":
        sd[p + "mlp.gate_proj.weight"] = sd[p + "mlp.gate_proj.weight"][:, :1].contiguous()
    elif case == "up extra row":
        t = sd[p + "mlp.up_proj.weight"]
        sd[p + "mlp.up_proj.weight"] = torch.cat([t, t[:1]])
    elif case == "o_proj extra column":
        t = sd[p + "self_attn.o_proj.weight"]
        sd[p + "self_attn.o_proj.weight"] = torch.cat([t, t[:, :1]], dim=1)
    elif case == "down_proj extra column":
        t = sd[p + "mlp.down_proj.weight"]
        sd[p + "mlp.down_proj.weight"] = torch.cat([t, t[:, :1]], dim=1)
    return sd


CASES = ["q extra row", "k one column", "v extra rows", "gate one column", "up extra row", "o_proj extra column",
         "down_proj extra column"]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("rank, tp", [(0, 1), (0, 2), (1, 2)])
def test_a_tensor_of_another_shape_is_refused_on_every_rank(case, rank, tp):
    cfg, sd = _ouro()
    with pytest.raises(ValueError, match="shape mismatch"):
        _load(_build(cfg, rank, tp), _malformed(sd, case).items())


def test_the_loaders_check_the_whole_tensor():
    from simpleloop.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear

    with parallel_state.building_rank(0, 2):
        col, row = ColumnParallelLinear(4, 8), RowParallelLinear(8, 4)
        merged = MergedColumnParallelLinear(4, [2, 6], bias=True)
        with pytest.raises(ValueError, match="cannot be shared out"):
            MergedColumnParallelLinear(4, [3, 3])  # (each part cut in two: a row of each would stay unwritten)
    col.weight_loader(col.weight, torch.ones(8, 4))
    for bad in (torch.ones(9, 4), torch.ones(8, 1), torch.ones(16, 4)):
        with pytest.raises(ValueError, match="shape mismatch"):
            col.weight_loader(col.weight, bad)
    row.weight_loader(row.weight, torch.ones(4, 8))
    for bad in (torch.ones(4, 9), torch.ones(4, 1), torch.ones(5, 8)):
        with pytest.raises(ValueError, match="shape mismatch"):
            row.weight_loader(row.weight, bad)
    merged.weight_loader(merged.bias, torch.arange(6.0), 1)
    assert merged.bias[1:].tolist() == [0.0, 1.0, 2.0]
    for bad, sid in ((torch.ones(1), 1), (torch.ones(3), 0), (torch.ones(2), 2), (torch.ones(2), None)):
        with pytest.raises(ValueError):
            merged.weight_loader(merged.bias, bad, sid)


# ------------------------------------------------------------------ W04: quantized expert stacks
def _nvfp4(e=4, rows=8, cols=32):
    return {"weight": torch.zeros(e, rows, cols // 2, dtype=torch.uint8),
            "scale": torch.zeros(e, rows, cols // 16, dtype=torch.float8_e4m3fn),
            "amax": torch.ones(e), "outer_scale_denominator": torch.tensor([2.5])}


def _mxfp8(e=4, rows=8, cols=32):
    return {"weight": torch.zeros(e, rows, cols, dtype=torch.float8_e4m3fn),
            "scale": torch.full((e, rows, cols // 32), 127, dtype=torch.uint8)}


def test_well_formed_expert_stacks_pass():
    from simpleloop.models.inkling2 import check_expert_parts

    check_expert_parts("x", _nvfp4(), (4, 8, 32))
    check_expert_parts("x", {**_nvfp4(), "outer_scale_denominator": torch.tensor(2.5)}, (4, 8, 32))
    check_expert_parts("x", _mxfp8(), (4, 8, 32))
    check_expert_parts("x", {"weight": torch.zeros(4, 8, 32, dtype=torch.bfloat16)}, (4, 8, 32))


@pytest.mark.parametrize("fmt, part, value", [
    ("nvfp4", "scale", torch.zeros(4, 8, 1, dtype=torch.float8_e4m3fn)),  # a block short
    ("nvfp4", "scale", torch.zeros(4, 8, 3, dtype=torch.float8_e4m3fn)),  # a block long
    ("nvfp4", "scale", torch.zeros(4, 8, 2, dtype=torch.uint8)),  # MXFP8's exponents
    ("nvfp4", "scale", torch.zeros(3, 8, 2, dtype=torch.float8_e4m3fn)),  # an expert short
    ("nvfp4", "amax", torch.ones(3)),
    ("nvfp4", "amax", torch.ones(4, 1)),
    ("nvfp4", "amax", torch.ones(4, dtype=torch.int32)),
    ("nvfp4", "outer_scale_denominator", torch.ones(4)),
    ("nvfp4", "weight", torch.zeros(4, 8, 8, dtype=torch.uint8)),  # half the columns
    ("mxfp8", "scale", torch.zeros(4, 8, 2, dtype=torch.uint8)),
    ("mxfp8", "scale", torch.zeros(4, 8, 1, dtype=torch.float8_e4m3fn)),  # NVFP4's scale type
    ("mxfp8", "amax", torch.ones(4)),  # (no amax in MXFP8)
    ("mxfp8", "weight", torch.zeros(4, 9, 32, dtype=torch.float8_e4m3fn)),
])
def test_malformed_expert_stacks_are_refused(fmt, part, value):
    from simpleloop.models.inkling2 import check_expert_parts

    parts = {**(_nvfp4() if fmt == "nvfp4" else _mxfp8()), part: value}
    with pytest.raises(ValueError, match="experts.w13"):
        check_expert_parts("model.llm.layers.0.mlp.experts.w13", parts, (4, 8, 32))


def test_expert_columns_must_be_whole_blocks():
    from simpleloop.models.inkling2 import check_expert_parts

    with pytest.raises(ValueError, match="whole NVFP4 blocks"):
        check_expert_parts("x", _nvfp4(cols=24), (4, 8, 24))
    with pytest.raises(ValueError, match="unexpected scale"):
        check_expert_parts("x", {"weight": torch.zeros(4, 8, 32), "scale": torch.zeros(4, 8, 1)}, (4, 8, 32))


# ------------------------------------------------------------------ W02: the batch's RoPE cache
def test_rope_cache_is_keyed_by_the_frequencies():
    from simpleloop.layers.rotary import RotaryEmbedding

    plain = RotaryEmbedding(16, base=10000.0, scaling={"rope_type": "linear", "factor": 1.0})
    scaled = RotaryEmbedding(16, base=10000.0, scaling={"rope_type": "linear", "factor": 2.0})
    pos = torch.arange(3, 11)
    q, k = torch.randn(8, 2 * 16), torch.randn(8, 16)
    own = [m(pos, q, k, {}) for m in (plain, scaled)]
    assert not torch.equal(own[0][0], own[1][0])
    for order in ((0, 1), (1, 0)):  # one dict shared by the layers of a batch, in either order
        shared = {}
        for i in order:
            out = (plain, scaled)[i](pos, q, k, shared)
            assert torch.equal(out[0], own[i][0]) and torch.equal(out[1], own[i][1])
    # equal frequencies still share one entry
    again = RotaryEmbedding(16, base=10000.0)
    shared = {}
    plain(pos, q, k, shared)
    again(pos, q, k, shared)
    assert len(shared) == 1
