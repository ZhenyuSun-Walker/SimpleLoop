"""HF ``architectures`` name -> model class.

Adding a model = one file in ``simpleloop/models`` + one line here (or call
``register_model`` from an out-of-tree plugin).
"""

from __future__ import annotations

import importlib

_MODELS: dict[str, tuple[str, str]] = {
    "OuroForCausalLM": ("ouro", "OuroForCausalLM"),
    "NanbeigeForCausalLM": ("nanbeige", "NanbeigeForCausalLM"),
    "DoryForCausalLM": ("dory", "DoryForCausalLM"),
    "IQuestLoopCoderForCausalLM": ("iquest_loopcoder", "IQuestLoopCoderForCausalLM"),
    # text tower of the multimodal checkpoint, and HF's text-only variant
    "Inkling2LoopForConditionalGeneration": ("inkling2", "Inkling2LoopForConditionalGeneration"),
    "Inkling2LoopForCausalLM": ("inkling2", "Inkling2LoopForConditionalGeneration"),
    # SenseTime's Qwen3.5-based loop (text path; Gated DeltaNet state in per-visit state rows)
    "SenseNovaLoopForConditionalGeneration": ("sensenova_loop", "SenseNovaLoopForConditionalGeneration"),
    # dense Qwen3 / Llama / Qwen2 / Mistral / Qwen3-MoE, and each retrofitted into a gated shallow loop
    # (python -m simpleloop.train.retrofit): one model file for the families (models/qwen3_loop.py: ArchSpec)
    "Qwen3ForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "Qwen3LoopForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "LlamaForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "LlamaLoopForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "Qwen2ForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "Qwen2LoopForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "MistralForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "MistralLoopForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "Qwen3MoeForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
    "Qwen3MoeLoopForCausalLM": ("qwen3_loop", "Qwen3LoopForCausalLM"),
}
_EXTRA: dict[str, type] = {}


def register_model(architecture: str, cls: type) -> None:
    _EXTRA[architecture] = cls


def get_model_class(architectures: list[str] | None) -> type:
    for arch in architectures or []:
        if arch in _EXTRA:
            return _EXTRA[arch]
        if arch in _MODELS:
            module, name = _MODELS[arch]
            return getattr(importlib.import_module(f"simpleloop.models.{module}"), name)
    raise ValueError(
        f"unsupported architectures {architectures}; supported: {sorted(_MODELS) + sorted(_EXTRA)}"
    )


def supported_architectures() -> list[str]:
    return sorted(set(_MODELS) | set(_EXTRA))
