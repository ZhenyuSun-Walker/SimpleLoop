from __future__ import annotations

import glob
import json
import os
from typing import Iterator

import torch
from safetensors import safe_open


def _safetensors_files(model_dir: str) -> list[str]:
    """The checkpoint's weight files: those its index names, else every ``*.safetensors`` in the directory."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        files = [os.path.join(model_dir, f) for f in files]
    else:
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no *.safetensors found in {model_dir}")
    return files


def iterate_safetensors(model_dir: str) -> Iterator[tuple[str, torch.Tensor]]:
    for path in _safetensors_files(model_dir):
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                yield name, f.get_tensor(name)


def safetensors_headers(model_dir: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``{name: (dtype, shape)}`` of the checkpoint's tensors (safetensors dtype names: ``"BF16"``, ``"U8"``,
    ``"F8_E4M3"``, ...), from the files' headers alone: no tensor data is read."""
    out = {}
    for path in _safetensors_files(model_dir):
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                s = f.get_slice(name)
                out[name] = (s.get_dtype(), tuple(s.get_shape()))
    return out


# bytes per element of the safetensors dtype names
_DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
                "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8}


def tensor_bytes(dtype: str, shape: tuple[int, ...]) -> int:
    """Bytes of a tensor of ``safetensors_headers``."""
    n = _DTYPE_BYTES[dtype]
    for d in shape:
        n *= d
    return n
