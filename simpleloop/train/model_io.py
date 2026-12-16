"""Build engine model files for training, and write trained weights back as an HF checkpoint.

Weights go out under the checkpoint's own names: the engine fuses ``q/k/v_proj`` into ``qkv_proj``
and ``gate/up_proj`` into ``gate_up_proj`` when it loads (``LoopCausalLM.stacked_params``), and
``export_hf_state_dict`` splits them back, so a saved checkpoint has the tensor names, shapes and
dtypes of the one training started from and the engine (or HF tooling) loads it directly.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil

import torch
from torch import nn

from simpleloop.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from simpleloop.loop.spec import LoopRuntime
from simpleloop.model_executor.weight_utils import iterate_safetensors
from simpleloop.models.registry import get_model_class
from simpleloop.utils.hf_config import HFConfig, load_hf_config, resolve_model_path

# files copied from the source checkpoint next to the trained weights (with the remote-code modules its auto_map
# names: ``aux_files``); nothing else of the source directory (notes, hidden files, other weights) is carried over
AUX_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
             "added_tokens.json", "tokenizer.model", "generation_config.json", "chat_template.jinja",
             "chat_template.json", "LICENSE", "README.md")
_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
              "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8, "BOOL": torch.bool}
_NAME_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
SHARD_BYTES = 5 << 30


def staging_dir(parent: str, name: str) -> str:
    """An empty directory in ``parent`` to write an export ``name`` into before it is renamed over the target. Made by
    ``os.mkdir`` as ``os.makedirs`` makes a directory in place: the kernel applies the umask, a setgid parent's group and
    default ACLs, so the renamed export is as readable (by the group, by a server running as another user) as one made
    there. (``mkdtemp`` makes 0700, and a chmod after it would clear the setgid bit and race other threads' umask.)"""
    for _ in range(100):
        tmp = os.path.join(parent, f"{name}.tmp-{secrets.token_hex(4)}")
        try:
            os.mkdir(tmp, 0o777)
            return tmp
        except FileExistsError:
            continue
    raise FileExistsError(f"no free staging directory name for {name!r} in {parent}")


def source_name(path_or_id: str) -> str:
    """How a checkpoint is named in files that may leave this machine (an export's ``config.json`` and
    ``training_info.json``): a Hub id as it is, a local directory by its own name only (not its path)."""
    if os.path.exists(path_or_id):
        return os.path.basename(os.path.normpath(os.path.abspath(path_or_id)))
    return path_or_id


def aux_files(source_dir: str) -> list[str]:
    """The files of ``source_dir`` an export carries next to its weights: those of ``AUX_FILES`` it has, and the
    remote-code modules its ``config.json`` / ``tokenizer_config.json`` ``auto_map`` names (Hugging Face tooling
    loads the checkpoint with them; the engine never runs them)."""
    names = [fn for fn in AUX_FILES if os.path.isfile(os.path.join(source_dir, fn))]
    for cfg_name in ("config.json", "tokenizer_config.json"):
        try:
            with open(os.path.join(source_dir, cfg_name)) as f:
                auto = json.load(f).get("auto_map") or {}
        except (OSError, ValueError, AttributeError):
            continue
        refs = [r for v in auto.values() for r in (v if isinstance(v, list) else [v]) if isinstance(r, str)]
        for ref in refs:  # "module.Class" (a "repo--module.Class" lives in another repository)
            fn = ref.rsplit(".", 1)[0] + ".py"
            if "--" not in ref and "/" not in fn and fn not in names and os.path.isfile(os.path.join(source_dir, fn)):
                names.append(fn)
    return names


def build_model(model_path: str | None = None, config: HFConfig | dict | None = None, *, device="cpu",
                dtype: torch.dtype = torch.float32, max_loops: int | None = None, kv_policy: str | None = None,
                load: bool = True, allow_untrained: bool = False):
    """The engine's model class for a checkpoint, built in ``dtype`` on ``device`` and loaded (strict).
    Returns ``(model, config, loop_spec)``; ``max_loops`` defaults to the checkpoint's trained maximum."""
    if config is None:
        config = load_hf_config(model_path)
    elif isinstance(config, dict):
        config = HFConfig(config)
    cls = get_model_class(config.get("architectures"))
    spec = cls.get_loop_spec(config)
    max_loops = spec.check_loops(max_loops or spec.max_loops, allow_untrained)
    policy = spec.check_kv_policy(kv_policy or spec.default_kv_policy, allow_untrained)
    runtime = LoopRuntime(max_loops=max_loops, kv_policy=policy, vision=False, cuda_graph=False)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = cls(config, runtime)
    finally:
        torch.set_default_dtype(prev)
    if model.cache_layout.state_slots:
        raise NotImplementedError(f"{cls.__name__}: training models with state slots (short convolutions) is "
                                  "not supported yet")
    if load:
        from simpleloop.loop.depth_head import PREFIX

        with torch.no_grad():  # (a depth head's tensors are not the model's: loop/depth_head.py)
            model.load_weights(kv for kv in iterate_safetensors(resolve_model_path(model_path))
                               if not kv[0].startswith(PREFIX))
    return model, config, spec


def decoder_layers(model: nn.Module) -> list[nn.Module]:
    """The model's physical layers (the units of recomputation and of FSDP sharding)."""
    for path in ("model.layers", "backbone.layers", "layers", "language_model.model.layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList) and len(obj):
            return list(obj)
    lists = [m for m in model.modules() if isinstance(m, nn.ModuleList)]
    if not lists:
        raise ValueError(f"{type(model).__name__}: no layer list found")
    return list(max(lists, key=len))


def _fused_modules(model: nn.Module) -> dict[str, tuple[list[int], list]]:
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, QKVParallelLinear):
            if mod.tp_size != 1:
                raise NotImplementedError("export of tensor-parallel shards")
            out[name] = ([mod.q_size, mod.kv_size, mod.kv_size], ["q", "k", "v"])
        elif isinstance(mod, MergedColumnParallelLinear):
            if mod.tp_size != 1:
                raise NotImplementedError("export of tensor-parallel shards")
            out[name] = (list(mod.output_sizes), list(range(len(mod.output_sizes))))
    return out


def export_hf_state_dict(model: nn.Module, state: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """The model's parameters (or ``state``, keyed by the model's parameter names) under checkpoint
    names: fused projections split back into their checkpoint tensors (``stacked_params``), parameters the
    model's ``export_split`` names (stacked experts: ``{checkpoint name: tensor}``) into theirs, then the
    model's ``export_weight_name`` (the inverse of ``remap_weight_name``) if it has one."""
    if state is None:
        state = {n: p.detach() for n, p in model.named_parameters()}
    fused = _fused_modules(model)
    stacked = getattr(model, "stacked_params", [])
    rename = getattr(model, "export_weight_name", None)
    split = getattr(model, "export_split", None)
    out: dict[str, torch.Tensor] = {}
    for name, t in state.items():
        mod_name, _, _ = name.rpartition(".")
        pieces = split(name, t) if split is not None else None
        if pieces is not None:
            out.update(pieces)
        elif mod_name in fused:
            sizes, ids = fused[mod_name]
            for piece, sid in zip(t.split(sizes, dim=0), ids):
                entry = next(((f, p) for f, p, s in stacked if s == sid and f in name), None)
                if entry is None:
                    raise KeyError(f"{name}: no stacked_params entry for shard {sid!r}")
                out[name.replace(entry[0], entry[1])] = piece
        else:
            out[name] = t
    if rename is not None:
        out = {n2: t for n, t in out.items() if (n2 := rename(n)) is not None}
    return out


def checkpoint_tensor_dtypes(model_dir: str) -> dict[str, torch.dtype]:
    """Name -> dtype of every tensor in a checkpoint directory (headers only)."""
    from safetensors import safe_open

    out = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                for k in f.keys():
                    out[k] = _ST_DTYPES.get(f.get_slice(k).get_dtype(), torch.bfloat16)
    return out


def save_hf_checkpoint(out_dir: str, tensors: dict[str, torch.Tensor], config: dict, source_dir: str | None = None,
                       *, allow_new: tuple[str, ...] = (), info: dict | None = None,
                       ignored_suffixes: tuple[str, ...] = ("rotary_emb.inv_freq",)) -> dict:
    """Write ``tensors`` as safetensors (5 GB shards + index), ``config.json``, the tokenizer and other files of
    ``source_dir`` an export carries (``aux_files``: tokenizer files, generation config, chat template, licence,
    the remote-code ``*.py`` its ``auto_map`` names, which the engine never runs) and ``training_info.json``, into
    ``out_dir``: a new or empty directory (this never deletes or replaces a file). With a source checkpoint the
    names must match it (a tied ``lm_head.weight`` it carries is written as a copy of the embeddings), each tensor
    takes the source's dtype, and new names are refused unless they start with one of ``allow_new``. The written
    shards are read back (their headers) before it returns. Returns the check."""
    from safetensors.torch import save_file

    if source_dir and os.path.realpath(out_dir) == os.path.realpath(source_dir):
        raise ValueError(f"{out_dir} is the source checkpoint itself: write the export into a new directory")
    if os.path.lexists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
        raise ValueError(f"{out_dir} exists and is not an empty directory: write the export into a new one")
    default = _NAME_DTYPES.get(str(config.get("torch_dtype") or config.get("dtype") or "bfloat16"), torch.bfloat16)
    src = checkpoint_tensor_dtypes(source_dir) if source_dir else {}
    # (a depth head of the source is not carried over: it was trained on the source's weights)
    src = {k: v for k, v in src.items() if not k.endswith(ignored_suffixes) and not k.startswith("depth_head.")}
    tensors = dict(tensors)
    report = {}
    if src:
        if "lm_head.weight" in src and "lm_head.weight" not in tensors and config.get("tie_word_embeddings"):
            emb = next((k for k in tensors if k.endswith("embed_tokens.weight")), None)
            if emb is not None:  # (a copy: two names on one storage are refused by safetensors)
                tensors["lm_head.weight"] = tensors[emb].clone()
        missing = sorted(set(src) - set(tensors))
        extra = sorted(n for n in set(tensors) - set(src) if not n.startswith(allow_new))
        if missing or extra:
            raise KeyError(f"exported names differ from {source_dir}: missing {missing[:5]}, extra {extra[:5]}")
        report = {"source": os.path.abspath(source_dir), "names_match": True,
                  "new": sorted(set(tensors) - set(src))}
    shards, cur, size = [], {}, 0
    for name in sorted(tensors):
        t = tensors[name].detach().to("cpu", src.get(name, default)).contiguous()
        nbytes = t.numel() * t.element_size()
        if cur and size + nbytes > SHARD_BYTES:
            shards.append(cur)
            cur, size = {}, 0
        cur[name] = t
        size += nbytes
    if cur:
        shards.append(cur)
    os.makedirs(out_dir, exist_ok=True)
    weight_map, total = {}, 0
    for i, shard in enumerate(shards):
        fn = "model.safetensors" if len(shards) == 1 else f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(out_dir, fn), metadata={"format": "pt"})
        for k, t in shard.items():
            weight_map[k] = fn
            total += t.numel() * t.element_size()
    if len(shards) > 1:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=1)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    if source_dir:
        for fn in aux_files(source_dir):
            shutil.copyfile(os.path.join(source_dir, fn), os.path.join(out_dir, fn))
    if info is not None:
        with open(os.path.join(out_dir, "training_info.json"), "w") as f:
            json.dump(info, f, indent=1, default=str)
    written = checkpoint_tensor_dtypes(out_dir)  # (headers only: every tensor is there, under its name)
    if set(written) != set(tensors):
        raise OSError(f"{out_dir}: the written shards hold {len(written)} tensors, {len(tensors)} were saved")
    report.update(tensors=len(tensors), bytes=total, shards=len(shards))
    return report
