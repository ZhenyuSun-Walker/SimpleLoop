"""LoRA for loop models, equivalent to PEFT's: low-rank deltas on the decoder layers' projections, the base fixed.

Each target projection of the checkpoint (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``gate_proj``, ``up_proj``,
``down_proj``, Dory's ``g_proj``) gets its own delta, as PEFT's ``LoraLayer`` gives it to the HF module of that name:

    y = W x (+ bias) + scale * B (A dropout(x)),   scale = alpha / rank   (rsLoRA: alpha / sqrt(rank))

with ``A`` [rank, in] initialised as ``nn.init.kaiming_uniform_(a=sqrt(5))`` (uniform in +-1/sqrt(in)) and ``B``
[out, rank] at zero, so training starts from the checkpoint exactly (PEFT 0.22 ``init_lora_weights=True``). The engine
fuses ``q/k/v_proj`` into ``qkv_proj`` and ``gate/up_proj`` into ``gate_up_proj``; a fused projection carries one
independent (A, B) per checkpoint projection, its rows of the output (``LoraDelta``), so the parameters, their
initialisation and the function are those of PEFT on the unfused model. Defaults are PEFT's: alpha 8, dropout 0,
no bias, no DoRA. ``targets``: checkpoint projection names, ``all-linear`` (every one above), or the engine's aliases
(``qkv``, ``gate_up``, ``q``, ``o``, ...).

Variants (``LoraConfig.variant``; one interface, to compare them): ``peft`` (the default) as above; ``fused``: one
(A, B) per engine module, a fused projection's shards sharing A (its rank spans q, k and v together: fewer
parameters, another function class). A ``fused`` adapter is still saved in PEFT's format: each shard gets the shared A
and its rows of B, which computes the same function.

The model files are not changed: a forward hook adds the delta wherever the module is called. A looped layer runs its
projections once per loop, and one delta serves every loop, as the weight it adds to does; so ``W + scale B A`` is the
trained model exactly (``merge_state``), and the engine serves the merged checkpoint as it serves any other.

An adapter directory is PEFT's format: ``adapter_model.safetensors`` with ``base_model.model.<checkpoint module>.
lora_A.weight`` / ``lora_B.weight`` (named as transformers' model names the module: the checkpoint's own name, or
the model file's ``peft_module_name`` where transformers renames it) and ``adapter_config.json`` (``peft_type: LORA``),
loadable by ``PeftModel.from_pretrained`` on the HF model of the checkpoint; ``simpleloop_adapter.json`` adds what PEFT has no field
for (the base's config hash, the training run), and ``trained_params.safetensors`` the base parameters trained along
(``train_also``; SimpleLoop-only). ``load_adapter`` reads adapters PEFT wrote as well. ``python -m
simpleloop.train.lora merge --base MODEL --adapter DIR --out DIR`` writes base + adapter as an HF checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shutil
import zlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.layers.linear import (ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear,
                                      ReplicatedLinear, RowParallelLinear)

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "g_proj")
ALIASES = {"all-linear": PROJECTIONS, "qkv": ("q_proj", "k_proj", "v_proj"), "gate_up": ("gate_proj", "up_proj"),
           **{p[: -len("_proj")]: (p,) for p in PROJECTIONS}}
DEFAULT_TARGETS = ("all-linear",)
VARIANTS = ("peft", "fused")
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
EXTRA_CONFIG = "simpleloop_adapter.json"
TRAINED_PARAMS = "trained_params.safetensors"
PEFT_PREFIX = "base_model.model."
_LINEARS = (ReplicatedLinear, ColumnParallelLinear, RowParallelLinear)


def resolve_targets(targets) -> tuple[str, ...]:
    """Checkpoint projection names of ``targets`` (names, ``all-linear`` and aliases), in ``PROJECTIONS`` order."""
    targets = (targets,) if isinstance(targets, str) else tuple(targets)
    out = set()
    for t in targets:
        if t in ALIASES:
            out.update(ALIASES[t])
        elif t in PROJECTIONS:
            out.add(t)
        else:
            raise ValueError(f"LoRA target {t!r}: one of {list(PROJECTIONS)} or {sorted(ALIASES)}")
    if not out:
        raise ValueError("LoRA targets: none given")
    return tuple(p for p in PROJECTIONS if p in out)


@dataclass(frozen=True)
class LoraConfig:
    rank: int
    alpha: float = 8.0  # PEFT's default lora_alpha
    dropout: float = 0.0  # on the delta's input, in training (one mask per projection, as PEFT's modules)
    targets: tuple[str, ...] = DEFAULT_TARGETS
    rslora: bool = False  # scale alpha / sqrt(rank) (PEFT's use_rslora)
    seed: int = 0  # A's initialisation (per projection: seed and its checkpoint name)
    variant: str = "peft"  # peft: one (A, B) per checkpoint projection; fused: one per engine module (module docstring)

    def __post_init__(self):
        if isinstance(self.rank, bool) or int(self.rank) != self.rank or int(self.rank) < 1:
            raise ValueError(f"LoRA rank {self.rank}: must be an integer >= 1")
        if not (math.isfinite(float(self.alpha)) and float(self.alpha) > 0):
            raise ValueError(f"LoRA alpha {self.alpha}: must be a positive number")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"LoRA dropout {self.dropout}: must be in [0, 1)")
        if self.variant not in VARIANTS:
            raise ValueError(f"LoRA variant {self.variant!r}: one of {VARIANTS}")
        targets = (self.targets,) if isinstance(self.targets, str) else tuple(self.targets)
        resolve_targets(targets)
        object.__setattr__(self, "targets", targets)

    @property
    def projections(self) -> tuple[str, ...]:
        return resolve_targets(self.targets)

    @property
    def scale(self) -> float:
        return float(self.alpha) / (math.sqrt(self.rank) if self.rslora else self.rank)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.update(targets=list(self.targets), projections=list(self.projections), scale=self.scale)
        return d


@dataclass(frozen=True)
class Shard:
    """One checkpoint projection inside an engine module: its name (``q_proj``), its module path in the checkpoint
    (``model.layers.0.self_attn.q_proj``), the path transformers' model gives it (``peft``: what PEFT adapters name)
    and its rows of the module's output."""

    key: str
    path: str
    peft: str
    start: int
    size: int


@dataclass(frozen=True)
class Group:
    """One (A, B) pair of a module's delta: the rows ``[start, start + size)`` of its output, covering ``shards``
    (one checkpoint projection, or all of a module's under the fused variant). ``key`` names its parameters."""

    key: str
    start: int
    size: int
    shards: tuple[Shard, ...]


def module_shards(model: nn.Module, name: str, mod: nn.Module) -> list[Shard]:
    """The checkpoint projections a linear module of ``model`` holds (one, or the shards of a fused one), named as
    the export names them (``stacked_params``, ``export_weight_name``)."""
    stacked = getattr(model, "stacked_params", [])
    rename = getattr(model, "export_weight_name", None)
    to_peft = getattr(model, "peft_module_name", None)
    tensor = name + ".weight"
    if isinstance(mod, QKVParallelLinear):
        parts = list(zip(["q", "k", "v"], [mod.q_size, mod.kv_size, mod.kv_size]))
    elif isinstance(mod, MergedColumnParallelLinear):
        parts = list(zip(range(len(mod.output_sizes)), mod.output_sizes))
    else:
        parts = [(None, mod.weight.shape[0])]
    out, start = [], 0
    for sid, size in parts:
        ckpt = tensor
        if sid is not None:
            entry = next(((f, p) for f, p, s in stacked if s == sid and f in tensor), None)
            if entry is None:
                raise KeyError(f"{tensor}: no stacked_params entry for shard {sid!r}")
            ckpt = tensor.replace(entry[0], entry[1])
        if rename is not None:
            ckpt = rename(ckpt)
        if ckpt is not None and ckpt.endswith(".weight"):
            path = ckpt[: -len(".weight")]
            out.append(Shard(path.rpartition(".")[2], path, to_peft(path) if to_peft else path, start, int(size)))
        start += int(size)
    return out


class LoraDelta(nn.Module):
    """The deltas of one engine module: ``scale * B_g (A_g dropout_g(x))`` on the rows of each group ``g`` (a
    trained checkpoint projection, or the whole module under the fused variant), zero on the others. Parameters
    ``a.<group>`` [rank, in] and ``b.<group>`` [rows, rank]."""

    def __init__(self, in_features: int, rows: int, groups: list[Group], cfg: LoraConfig, *, seed_names: list[str],
                 dtype, device):
        super().__init__()
        self.rows, self.groups = int(rows), list(groups)
        self.a, self.b = nn.ParameterDict(), nn.ParameterDict()
        bound = 1.0 / math.sqrt(in_features)  # (kaiming_uniform_(a=sqrt(5)), as nn.Linear and PEFT)
        for g, sname in zip(self.groups, seed_names):
            gen = torch.Generator().manual_seed((cfg.seed * 1_000_003 + zlib.crc32(sname.encode())) % (2**63))
            a = (torch.rand(cfg.rank, in_features, generator=gen, dtype=torch.float64) * 2 - 1) * bound
            self.a[g.key] = nn.Parameter(a.to(device=device, dtype=dtype))
            self.b[g.key] = nn.Parameter(torch.zeros(g.size, cfg.rank, device=device, dtype=dtype))
        self.rank, self.scale, self.dropout = cfg.rank, cfg.scale, float(cfg.dropout)

    @property
    def shards(self) -> list[Shard]:
        return [s for g in self.groups for s in g.shards]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keys = [g.key for g in self.groups]
        if self.dropout and self.training:  # (each projection its own mask, as PEFT's separate modules)
            xa = [F.linear(F.dropout(x, self.dropout), self.a[k]) for k in keys]
        elif len(keys) == 1:
            xa = [F.linear(x, self.a[keys[0]])]
        else:  # (one GEMM for every A of the module)
            xa = F.linear(x, torch.cat([self.a[k] for k in keys])).split(self.rank, dim=-1)
        parts, at = [], 0
        for g, h in zip(self.groups, xa):
            if g.start > at:
                parts.append(x.new_zeros(*x.shape[:-1], g.start - at))
            parts.append(F.linear(h, self.b[g.key]))
            at = g.start + g.size
        if at < self.rows:
            parts.append(x.new_zeros(*x.shape[:-1], self.rows - at))
        delta = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return delta * self.scale

    def delta_weight(self, a: dict, b: dict) -> torch.Tensor:
        """``scale * B A`` over the module's rows (float32), from tensors ``a`` / ``b`` keyed by group."""
        w = torch.zeros(self.rows, next(iter(a.values())).shape[1], dtype=torch.float32)
        for g in self.groups:
            w[g.start : g.start + g.size] = b[g.key].detach().float().cpu() @ a[g.key].detach().float().cpu()
        return w * self.scale


def _add_delta(module: nn.Module, args, out: torch.Tensor) -> torch.Tensor:
    return out + module.lora(args[0]).to(out.dtype)


def _layer_prefixes(model: nn.Module) -> list[str]:
    from simpleloop.train.model_io import decoder_layers

    ids = {id(m) for m in decoder_layers(model)}
    return [name + "." for name, m in model.named_modules() if id(m) in ids]


def lora_modules(model: nn.Module) -> dict[str, LoraDelta]:
    return {name: mod.lora for name, mod in model.named_modules() if isinstance(getattr(mod, "lora", None), LoraDelta)}


def apply_lora(model: nn.Module, cfg: LoraConfig, only: set[str] | None = None) -> list[str]:
    """Give the decoder layers' target projections their deltas and hooks (see the module docstring); ``only``:
    the projections to train instead, by their PEFT names (an adapter's). The base parameters are not touched
    (``freeze_base`` fixes them). Returns the trained projections' checkpoint paths (PEFT names with ``only``)."""
    want = set(cfg.projections)
    prefixes = _layer_prefixes(model)
    done, plan = [], []  # (every check before the first delta is attached: a refusal leaves the model as it was)
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, _LINEARS) or not any(name.startswith(p) for p in prefixes):
            continue
        every = module_shards(model, name, mod)
        shards = [s for s in every if (s.peft in only if only is not None else s.key in want)]
        if not shards:
            continue
        if cfg.variant == "fused":
            if len(shards) != len(every):
                raise ValueError(f"{name}: the fused variant trains a module whole, and LoRA targets "
                                 f"{[s.key for s in shards]} are only part of it ({[s.key for s in every]})")
            attr = name.rpartition(".")[2]
            groups, seeds = [Group(attr, 0, mod.weight.shape[0], tuple(every))], [name]
        else:
            groups, seeds = [Group(s.key, s.start, s.size, (s,)) for s in shards], [s.path for s in shards]
        if getattr(mod, "tp_size", 1) != 1:
            raise NotImplementedError(f"{name}: LoRA on tensor-parallel shards")
        if hasattr(mod, "lora"):
            raise ValueError(f"{name} has a LoRA delta already")
        parent = model.get_submodule(name.rpartition(".")[0]) if "." in name else model
        msgs = set(getattr(parent, "msg_qkv", ()) or ())
        if isinstance(mod, QKVParallelLinear) and {s.key[0] for s in shards} & msgs:
            # (the restart topology's q / k / v messages multiply the weight itself: models/qwen3_loop.py)
            raise ValueError(f"{name}: the restart topology's {'/'.join(sorted(msgs))} messages read this weight "
                             "directly, so a delta added to the module's output would not reach them; leave "
                             f"{', '.join(m + '_proj' for m in sorted(msgs))} out of the LoRA targets")
        plan.append((mod, groups, seeds))
        done += [s.peft if only is not None else s.path for s in shards]
    if only is not None and set(only) - set(done):
        raise KeyError(f"no such projection in {type(model).__name__}'s decoder layers: {sorted(set(only) - set(done))[:4]}")
    if not done:
        raise ValueError(f"LoRA targets {list(cfg.targets)}: no such projection in {type(model).__name__}'s decoder "
                         "layers")
    found = {s.key for _, groups, _ in plan for g in groups for s in g.shards}
    # (every projection named must exist; all-linear takes those the model has)
    missing = [] if only is not None or "all-linear" in cfg.targets else [p for p in cfg.projections if p not in found]
    if missing:
        raise ValueError(f"LoRA targets {missing}: no such projection in {type(model).__name__}'s decoder layers "
                         f"(it has {sorted(found)})")
    for mod, groups, seeds in plan:
        w = mod.weight
        mod.lora = LoraDelta(w.shape[1], w.shape[0], groups, cfg, seed_names=seeds, dtype=w.dtype, device=w.device)
        mod._lora_hook = mod.register_forward_hook(_add_delta)
    return sorted(done)


def is_lora_param(name: str) -> bool:
    return ".lora.a." in name or ".lora.b." in name


def freeze_base(model: nn.Module, train_also=()) -> list[str]:
    """Every parameter fixed but the LoRA deltas and those a regex of ``train_also`` matches (their names)."""
    import re

    pats = [re.compile(p) for p in train_also]
    also = []
    for name, p in model.named_parameters():
        extra = not is_lora_param(name) and any(r.search(name) for r in pats)
        p.requires_grad_(is_lora_param(name) or extra)
        if extra:
            also.append(name)
    return also


def merge_state(model: nn.Module, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``state`` (``model``'s parameters by name, LoRA deltas included) with every delta folded into its weight,
    ``W + scale B A`` (computed in float32, stored in W's dtype), and the delta tensors removed."""
    out = {n: t for n, t in state.items() if not is_lora_param(n)}
    for name, delta in lora_modules(model).items():
        keys = [g.key for g in delta.groups]
        a = {k: state[f"{name}.lora.a.{k}"] for k in keys}
        b = {k: state[f"{name}.lora.b.{k}"] for k in keys}
        w = out[name + ".weight"]
        out[name + ".weight"] = (w.detach().float().cpu() + delta.delta_weight(a, b)).to(w.dtype)
    return out


def peft_tensors(model: nn.Module, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The deltas in ``state`` under PEFT's names (``base_model.model.<checkpoint module>.lora_A.weight``, ...)."""
    out = {}
    for name, delta in lora_modules(model).items():
        for g in delta.groups:
            a, b = state[f"{name}.lora.a.{g.key}"], state[f"{name}.lora.b.{g.key}"]
            for s in g.shards:  # (fused: every shard the group's A and its rows of B: the same function)
                out[f"{PEFT_PREFIX}{s.peft}.lora_A.weight"] = a
                out[f"{PEFT_PREFIX}{s.peft}.lora_B.weight"] = b[s.start - g.start : s.start - g.start + s.size]
    return out


def config_fingerprint(config: dict) -> str:
    """A hash of the base's config (minus fields that do not change its tensors' meaning)."""
    skip = {"_name_or_path", "transformers_version", "torch_dtype", "dtype", "use_cache"}
    blob = json.dumps({k: v for k, v in config.items() if k not in skip}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def peft_config(cfg: LoraConfig, projections: list[str], base_name: str) -> dict:
    """``adapter_config.json`` in PEFT's ``LoraConfig`` fields."""
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_name, "r": cfg.rank,
            "lora_alpha": cfg.alpha, "lora_dropout": cfg.dropout, "use_rslora": cfg.rslora,
            "target_modules": sorted(projections), "bias": "none", "fan_in_fan_out": False, "init_lora_weights": True,
            "inference_mode": True, "modules_to_save": None, "lora_bias": False, "use_dora": False,
            "layers_to_transform": None, "layers_pattern": None, "rank_pattern": {}, "alpha_pattern": {}}


def save_adapter(out_dir: str, model: nn.Module, state: dict[str, torch.Tensor], cfg: LoraConfig, base_config: dict,
                 base_name: str, train_also: list[str] = (), info: dict | None = None) -> None:
    """Write an adapter directory (see the module docstring) from ``state`` (``model``'s parameters by name).
    ``out_dir`` is replaced only if it is an earlier adapter (it holds ``adapter_config.json``) or empty; written
    beside it and renamed into place."""
    import tempfile

    from safetensors.torch import save_file

    from simpleloop.train.model_io import staging_dir

    tensors = peft_tensors(model, state)
    if not tensors:
        raise ValueError("no LoRA tensors to save")
    out_dir = os.path.abspath(out_dir)
    replace = os.path.isdir(out_dir) and bool(os.listdir(out_dir))
    if replace and not os.path.isfile(os.path.join(out_dir, ADAPTER_CONFIG)):
        raise ValueError(f"{out_dir} holds files and is not an adapter (no {ADAPTER_CONFIG}): refusing to replace it")
    projections = sorted({k[len(PEFT_PREFIX):].rsplit(".", 2)[0].rpartition(".")[2] for k in tensors})
    extra = {"format": "simpleloop-lora", "lora": cfg.to_dict(), "base_model": base_name,
             "base_architectures": base_config.get("architectures"),
             "base_config_sha256": config_fingerprint(base_config), "trained_also": sorted(train_also),
             **({"training": info} if info else {})}
    parent, name = os.path.split(out_dir)
    os.makedirs(parent, exist_ok=True)
    tmp = staging_dir(parent, name)
    try:
        # (copies: the fused variant's shards share their module's A)
        cpu = {n: t.detach().to("cpu", torch.float32).clone().contiguous() for n, t in sorted(tensors.items())}
        save_file(cpu, os.path.join(tmp, ADAPTER_WEIGHTS), metadata={"format": "pt"})
        if train_also:
            save_file({n: state[n].detach().to("cpu").contiguous() for n in sorted(train_also)},
                      os.path.join(tmp, TRAINED_PARAMS), metadata={"format": "pt"})
        with open(os.path.join(tmp, ADAPTER_CONFIG), "w") as f:
            json.dump(peft_config(cfg, projections, base_name), f, indent=1)
        with open(os.path.join(tmp, EXTRA_CONFIG), "w") as f:
            json.dump(extra, f, indent=1, default=str)
        if replace:
            old = tempfile.mkdtemp(prefix=f"{name}.old-", dir=parent)
            os.replace(out_dir, old)
            try:
                os.replace(tmp, out_dir)
            except BaseException:
                os.replace(old, out_dir)
                raise
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_adapter(adapter_dir: str) -> tuple[LoraConfig, dict[str, torch.Tensor], dict]:
    """(config, PEFT-named tensors, metadata) of an adapter directory: one ``save_adapter`` wrote, or a PEFT LoRA
    adapter of the same projections (no rank / alpha patterns, DoRA, LoRA bias or modules_to_save). The metadata is
    ``simpleloop_adapter.json`` (empty for PEFT's adapters) plus ``trained_params`` (tensors, or {})."""
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, ADAPTER_CONFIG)) as f:
        pc = json.load(f)
    if pc.get("peft_type") != "LORA":
        raise ValueError(f"{adapter_dir}: not a LoRA adapter (peft_type {pc.get('peft_type')!r})")
    unsupported = {k: pc.get(k) for k in ("rank_pattern", "alpha_pattern", "modules_to_save") if pc.get(k)}
    unsupported.update({k: pc[k] for k in ("use_dora", "lora_bias", "fan_in_fan_out") if pc.get(k)})
    if pc.get("bias", "none") != "none":
        unsupported["bias"] = pc["bias"]
    if unsupported:
        raise ValueError(f"{adapter_dir}: unsupported PEFT options {unsupported}")
    tensors = load_file(os.path.join(adapter_dir, ADAPTER_WEIGHTS))
    tensors = {k.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B."): v
               for k, v in tensors.items()}
    meta = {}
    p = os.path.join(adapter_dir, EXTRA_CONFIG)
    if os.path.exists(p):
        with open(p) as f:
            meta = json.load(f)
    tp = os.path.join(adapter_dir, TRAINED_PARAMS)
    meta["trained_params"] = load_file(tp) if os.path.exists(tp) else {}
    projections = sorted({k[len(PEFT_PREFIX):].rsplit(".", 2)[0].rpartition(".")[2] for k in tensors
                          if k.startswith(PEFT_PREFIX)})
    seed = int((meta.get("lora") or {}).get("seed", 0))
    # (an adapter of the fused variant is saved per projection too: it loads as peft, the same function)
    cfg = LoraConfig(rank=int(pc["r"]), alpha=float(pc["lora_alpha"]), dropout=float(pc.get("lora_dropout") or 0.0),
                     targets=DEFAULT_TARGETS, rslora=bool(pc.get("use_rslora")), seed=seed)
    meta["peft_projections"] = projections
    return cfg, tensors, meta


def adapter_paths(tensors: dict[str, torch.Tensor]) -> set[str]:
    """The checkpoint module paths an adapter's tensors cover."""
    return {k[len(PEFT_PREFIX):].rsplit(".", 2)[0] for k in tensors if k.startswith(PEFT_PREFIX)}


def load_into(model: nn.Module, tensors: dict[str, torch.Tensor]) -> None:
    """Copy PEFT-named adapter tensors into the deltas ``apply_lora`` gave ``model`` (every delta, nothing else)."""
    want = {}
    for name, delta in lora_modules(model).items():
        for g in delta.groups:
            if len(g.shards) != 1:
                raise ValueError(f"{name}: adapters load into the peft variant (one delta per projection)")
            s = g.shards[0]
            want[f"{PEFT_PREFIX}{s.peft}.lora_A.weight"] = delta.a[g.key]
            want[f"{PEFT_PREFIX}{s.peft}.lora_B.weight"] = delta.b[g.key]
    missing, extra = sorted(set(want) - set(tensors)), sorted(set(tensors) - set(want))
    if missing or extra:
        raise KeyError(f"adapter and model differ: missing {missing[:4]}, extra {extra[:4]}")
    with torch.no_grad():
        for n, p in want.items():
            if tuple(tensors[n].shape) != tuple(p.shape):
                raise ValueError(f"{n}: adapter {tuple(tensors[n].shape)}, model {tuple(p.shape)}")
            p.copy_(tensors[n].to(p.dtype))


def merge_adapter(base: str, adapter_dir: str, out_dir: str, *, force: bool = False) -> dict:
    """Write base + adapter as an HF checkpoint of the base's format (names, dtypes, config, tokenizer files)."""
    from simpleloop.train.model_io import build_model, export_hf_state_dict, save_hf_checkpoint, source_name
    from simpleloop.utils.hf_config import resolve_model_path

    cfg, tensors, meta = load_adapter(adapter_dir)
    model_dir = resolve_model_path(base)
    model, hf_config, _ = build_model(model_dir, dtype=torch.float32)
    config = hf_config.to_dict()
    if meta.get("base_config_sha256") not in (None, config_fingerprint(config)) and not force:
        raise ValueError(f"{adapter_dir} was trained on {meta.get('base_model')!r}, whose config differs from "
                         f"{base}'s (pass force to merge anyway)")
    apply_lora(model, cfg, only=adapter_paths(tensors))
    load_into(model, tensors)
    state = {n: p.detach() for n, p in model.named_parameters()}
    trained = meta.get("trained_params") or {}
    unknown = sorted(set(trained) - set(state))
    if unknown:
        raise KeyError(f"{adapter_dir}: trained parameters the model does not have: {unknown[:4]}")
    state.update({n: t.to(state[n].dtype) for n, t in trained.items()})
    merged = merge_state(model, state)
    info = {"base": source_name(base), "lora": cfg.to_dict(), "adapter": os.path.basename(os.path.normpath(adapter_dir)),
            **({"training": meta["training"]} if "training" in meta else {})}
    return save_hf_checkpoint(out_dir, export_hf_state_dict(model, merged), config, model_dir, info=info)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train.lora")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="base + adapter -> an HF checkpoint the engine serves")
    m.add_argument("--base", required=True, help="the checkpoint the adapter was trained on")
    m.add_argument("--adapter", required=True, help="adapter directory (PEFT format: adapter_config.json, "
                                                    "adapter_model.safetensors)")
    m.add_argument("--out", required=True, help="a new or empty directory")
    m.add_argument("--force", action="store_true", help="merge although the base's config differs from the adapter's")
    a = ap.parse_args(argv)
    print(json.dumps(merge_adapter(a.base, a.adapter, a.out, force=a.force), indent=1))


if __name__ == "__main__":
    main()
