"""Plain attribute view over a Hugging Face ``config.json``.

Most looped checkpoints ship custom ``configuration_*.py`` files that would require
``trust_remote_code``. We never execute them: every model file in
``simpleloop.models`` reads the fields it needs (with defaults) from this view.
"""

from __future__ import annotations

import json
import os
from typing import Any


class HFConfig:
    def __init__(self, data: dict[str, Any]):
        self.__dict__.update(data)

    def get(self, key: str, default: Any = None) -> Any:
        return self.__dict__.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def __repr__(self) -> str:
        arch = self.get("architectures")
        return f"HFConfig(architectures={arch}, model_type={self.get('model_type')})"


def resolve_model_path(model_path: str) -> str:
    """Return a local directory for ``model_path``; download from the Hub if needed.

    Only configs, tokenizer files (chat templates included), and safetensors are fetched (never ``*.py``).
    """
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_path,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.jinja"],
    )


def load_hf_config(model_path: str) -> HFConfig:
    path = os.path.join(resolve_model_path(model_path), "config.json")
    with open(path) as f:
        return HFConfig(json.load(f))
