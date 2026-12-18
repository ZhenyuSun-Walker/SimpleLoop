"""LoRA for loop models: low-rank deltas on the decoder layers' projections, the base kept fixed.

``apply_lora(model, LoraConfig(rank=16))`` gives each target projection of every decoder layer a child module
``lora`` (``a`` [rank, in], ``b`` [out, rank]) and a forward hook, so the projection computes

    y = W x (+ bias) + (alpha / rank) * B (A dropout(x))

``A`` starts uniform in +-1/sqrt(in) (PEFT's initialisation), ``B`` at zero: the model starts as the base exactly.
The model files are not changed: the hook adds the delta wherever the module is called. A looped layer runs its
projections once per loop, and one delta serves every loop, as the weight it adds to does; so
``W + (alpha / rank) B A`` is the trained model exactly (``merge_state``), and the engine serves the merged checkpoint
as it serves any other.

An adapter directory (``save_adapter``) holds ``adapter_model.safetensors`` (the ``lora.a`` / ``lora.b`` tensors under
the model's module names, float32) and ``adapter_config.json`` (rank, alpha, targets, the base). ``python -m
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

from simpleloop.layers.linear import ColumnParallelLinear, ReplicatedLinear, RowParallelLinear

# short target names -> the projection's attribute name in the model files
TARGETS = {"qkv": "qkv_proj", "o": "o_proj", "gate_up": "gate_up_proj", "down": "down_proj", "g": "g_proj"}
DEFAULT_TARGETS = ("qkv", "o", "gate_up", "down")
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
FORMAT = "simpleloop-lora"
_LINEARS = (ReplicatedLinear, ColumnParallelLinear, RowParallelLinear)


@dataclass(frozen=True)
class LoraConfig:
    rank: int
    alpha: float | None = None  # None: 2 x rank (a scale of 2)
    dropout: float = 0.0  # on the delta's input, in training
    targets: tuple[str, ...] = DEFAULT_TARGETS
    seed: int = 0  # A's initialisation (per module: seed and module name)

    def __post_init__(self):
        if int(self.rank) < 1:
            raise ValueError(f"LoRA rank {self.rank}: must be >= 1")
        if self.alpha is not None and not (math.isfinite(self.alpha) and self.alpha > 0):
            raise ValueError(f"LoRA alpha {self.alpha}: must be a positive number")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"LoRA dropout {self.dropout}: must be in [0, 1)")
        targets = tuple(self.targets)
        unknown = [t for t in targets if t not in TARGETS]
        if unknown or not targets:
            raise ValueError(f"LoRA targets {list(targets)}: known {list(TARGETS)}")
        object.__setattr__(self, "targets", tuple(dict.fromkeys(targets)))

    @property
    def scale(self) -> float:
        return (self.alpha if self.alpha is not None else 2.0 * self.rank) / self.rank

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["targets"] = list(self.targets)
        d["scale"] = self.scale
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LoraConfig":
        return cls(rank=int(d["rank"]), alpha=d.get("alpha"), dropout=float(d.get("dropout", 0.0)),
                   targets=tuple(d.get("targets", DEFAULT_TARGETS)), seed=int(d.get("seed", 0)))


class LoraDelta(nn.Module):
    """``scale * B (A dropout(x))`` for a projection of ``in_features`` -> ``out_features``."""

    def __init__(self, in_features: int, out_features: int, cfg: LoraConfig, init_seed: int, *, dtype, device):
        super().__init__()
        gen = torch.Generator().manual_seed(init_seed)
        bound = 1.0 / math.sqrt(in_features)  # (kaiming_uniform_(a=sqrt(5)), as nn.Linear and PEFT)
        a = (torch.rand(cfg.rank, in_features, generator=gen, dtype=torch.float64) * 2 - 1) * bound
        self.a = nn.Parameter(a.to(device=device, dtype=dtype))
        self.b = nn.Parameter(torch.zeros(out_features, cfg.rank, device=device, dtype=dtype))
        self.scale = cfg.scale
        self.dropout = float(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout and self.training:
            x = F.dropout(x, self.dropout)
        return F.linear(F.linear(x, self.a), self.b) * self.scale


def _add_delta(module: nn.Module, args, out: torch.Tensor) -> torch.Tensor:
    return out + module.lora(args[0]).to(out.dtype)


def _layer_prefixes(model: nn.Module) -> list[str]:
    from simpleloop.train.model_io import decoder_layers

    ids = {id(m) for m in decoder_layers(model)}
    return [name + "." for name, m in model.named_modules() if id(m) in ids]


def target_modules(model: nn.Module, cfg: LoraConfig) -> dict[str, nn.Module]:
    """{module name: projection} of the decoder layers' projections ``cfg.targets`` names (refusing what the
    delta could not follow exactly)."""
    attrs = {TARGETS[t] for t in cfg.targets}
    prefixes = _layer_prefixes(model)
    out = {}
    for name, mod in model.named_modules():
        parent, _, attr = name.rpartition(".")
        if attr not in attrs or not isinstance(mod, _LINEARS) or not any(name.startswith(p) for p in prefixes):
            continue
        if getattr(mod, "tp_size", 1) != 1:
            raise NotImplementedError(f"{name}: LoRA on tensor-parallel shards")
        if attr == "qkv_proj" and getattr(model.get_submodule(parent), "msg_qkv", ()):
            # (the restart topology's q / k / v messages multiply the weight itself: models/qwen3_loop.py)
            raise ValueError(f"{name}: the restart topology's q/k/v messages read this weight directly, so a delta "
                             "added to the module's output would not reach them; leave qkv out of the LoRA targets")
        out[name] = mod
    found = {n.rpartition(".")[2] for n in out}
    missing = [t for t in cfg.targets if TARGETS[t] not in found]
    if missing:
        have = sorted({n.rpartition(".")[2] for n, m in model.named_modules() if isinstance(m, _LINEARS)
                       and any(n.startswith(p) for p in prefixes)})
        raise ValueError(f"LoRA targets {missing}: no such projection in {type(model).__name__}'s decoder layers "
                         f"(it has {have})")
    return out


def apply_lora(model: nn.Module, cfg: LoraConfig) -> list[str]:
    """Give every target projection its delta and hook (see the module docstring); the base parameters are not
    touched (``freeze_base`` fixes them). Returns the module names, sorted."""
    mods = target_modules(model, cfg)
    for name, mod in mods.items():
        if hasattr(mod, "lora"):
            raise ValueError(f"{name} has a LoRA delta already")
        w = mod.weight
        seed = (cfg.seed * 1_000_003 + zlib.crc32(name.encode())) % (2**63)
        mod.lora = LoraDelta(w.shape[1], w.shape[0], cfg, seed, dtype=w.dtype, device=w.device)
        mod._lora_hook = mod.register_forward_hook(_add_delta)
    return sorted(mods)


def is_lora_param(name: str) -> bool:
    return name.endswith((".lora.a", ".lora.b"))


def freeze_base(model: nn.Module, train_also=()) -> None:
    """Every parameter fixed but the LoRA deltas and those a regex of ``train_also`` matches."""
    import re

    pats = [re.compile(p) for p in train_also]
    for name, p in model.named_parameters():
        p.requires_grad_(is_lora_param(name) or any(r.search(name) for r in pats))


def merge_state(state: dict[str, torch.Tensor], scale: float) -> dict[str, torch.Tensor]:
    """``state`` (the model's parameters by name, LoRA deltas included) with every delta folded into its weight,
    ``W + scale * B A`` (computed in float32, stored in W's dtype), and the delta tensors removed."""
    out = {n: t for n, t in state.items() if not is_lora_param(n)}
    for name in sorted(n for n in state if n.endswith(".lora.a")):
        mod = name[: -len(".lora.a")]
        w = out.get(mod + ".weight")
        b = state.get(mod + ".lora.b")
        if w is None or b is None:
            raise KeyError(f"{name}: no {mod}.weight or {mod}.lora.b to merge with")
        delta = b.detach().float().cpu() @ state[name].detach().float().cpu()
        if tuple(delta.shape) != tuple(w.shape):
            raise ValueError(f"{mod}: LoRA delta {tuple(delta.shape)} does not match its weight {tuple(w.shape)}")
        out[mod + ".weight"] = (w.detach().float().cpu() + scale * delta).to(w.dtype)
    return out


def lora_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {n: t for n, t in state.items() if is_lora_param(n)}


def config_fingerprint(config: dict) -> str:
    """A hash of the base's config (minus fields that do not change its tensors' meaning)."""
    skip = {"_name_or_path", "transformers_version", "torch_dtype", "dtype", "use_cache"}
    blob = json.dumps({k: v for k, v in config.items() if k not in skip}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def save_adapter(out_dir: str, tensors: dict[str, torch.Tensor], cfg: LoraConfig, base_config: dict,
                 base_name: str, info: dict | None = None) -> None:
    """Write an adapter directory (see the module docstring). ``out_dir`` is replaced only if it is an earlier adapter
    (it holds ``adapter_config.json``) or empty; written beside it and renamed into place."""
    import tempfile

    from safetensors.torch import save_file

    from simpleloop.train.model_io import staging_dir

    lora = lora_state(tensors)
    if not lora:
        raise ValueError("no LoRA tensors to save")
    out_dir = os.path.abspath(out_dir)
    replace = os.path.isdir(out_dir) and bool(os.listdir(out_dir))
    if replace and not os.path.isfile(os.path.join(out_dir, ADAPTER_CONFIG)):
        raise ValueError(f"{out_dir} holds files and is not an adapter (no {ADAPTER_CONFIG}): refusing to replace it")
    meta = {"format": FORMAT, **cfg.to_dict(), "modules": sorted({n.rsplit(".", 2)[0] for n in lora}),
            "base_model": base_name, "base_architectures": base_config.get("architectures"),
            "base_config_sha256": config_fingerprint(base_config), **({"training": info} if info else {})}
    parent, name = os.path.split(out_dir)
    os.makedirs(parent, exist_ok=True)
    tmp = staging_dir(parent, name)
    try:
        save_file({n: t.detach().to("cpu", torch.float32).contiguous() for n, t in sorted(lora.items())},
                  os.path.join(tmp, ADAPTER_WEIGHTS), metadata={"format": "pt"})
        with open(os.path.join(tmp, ADAPTER_CONFIG), "w") as f:
            json.dump(meta, f, indent=1, default=str)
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
    """(config, tensors, the adapter_config.json) of an adapter directory."""
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, ADAPTER_CONFIG)) as f:
        meta = json.load(f)
    if meta.get("format") != FORMAT:
        raise ValueError(f"{adapter_dir}: not a SimpleLoop LoRA adapter (format {meta.get('format')!r})")
    return LoraConfig.from_dict(meta), load_file(os.path.join(adapter_dir, ADAPTER_WEIGHTS)), meta


def load_into(model: nn.Module, tensors: dict[str, torch.Tensor]) -> None:
    """Copy an adapter's tensors into the deltas ``apply_lora`` gave ``model`` (every delta, nothing else)."""
    params = {n: p for n, p in model.named_parameters() if is_lora_param(n)}
    missing, extra = sorted(set(params) - set(tensors)), sorted(set(tensors) - set(params))
    if missing or extra:
        raise KeyError(f"adapter and model differ: missing {missing[:4]}, extra {extra[:4]}")
    with torch.no_grad():
        for n, p in params.items():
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
    apply_lora(model, cfg)
    load_into(model, tensors)
    merged = merge_state({n: p.detach() for n, p in model.named_parameters()}, cfg.scale)
    info = {"base": source_name(base), "lora": cfg.to_dict(), "adapter": os.path.basename(os.path.normpath(adapter_dir)),
            **({"training": meta["training"]} if "training" in meta else {})}
    return save_hf_checkpoint(out_dir, export_hf_state_dict(model, merged), config, model_dir, info=info)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simpleloop.train.lora")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="base + adapter -> an HF checkpoint the engine serves")
    m.add_argument("--base", required=True, help="the checkpoint the adapter was trained on")
    m.add_argument("--adapter", required=True, help="adapter directory (adapter_config.json, adapter_model.safetensors)")
    m.add_argument("--out", required=True, help="a new or empty directory")
    m.add_argument("--force", action="store_true", help="merge although the base's config differs from the adapter's")
    a = ap.parse_args(argv)
    print(json.dumps(merge_adapter(a.base, a.adapter, a.out, force=a.force), indent=1))


if __name__ == "__main__":
    main()
