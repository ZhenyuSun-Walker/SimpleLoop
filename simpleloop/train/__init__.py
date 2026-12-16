"""Training of looped models on the engine's own model files (see docs/user_guide/training.md).

    from simpleloop.train import LoopTrainer, TrainConfig, DepthSampler

Submodules: ``batch`` (training forward batch + attention), ``depth`` (depth policies), ``losses``
(pluggable losses), ``data`` (tokenized packed data), ``model_io`` (build / load / export HF
checkpoints), ``trainer`` (the training loop, FSDP2), ``retrofit`` (dense -> gated loop conversion).
"""

from __future__ import annotations

_EXPORTS = {
    "LoopTrainer": "trainer",
    "TrainConfig": "trainer",
    "DepthSampler": "depth",
    "DepthPolicy": "depth",
    "LossFn": "losses",
    "FinalCE": "losses",
    "PerLoopCE": "losses",
    "RetrofitLoss": "losses",
    "TrainBatch": "batch",
}


def __getattr__(name):  # lazy: ``python -m simpleloop.train.data`` needs no torch.distributed
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(f"simpleloop.train.{_EXPORTS[name]}"), name)
    raise AttributeError(name)


__all__ = sorted(_EXPORTS)
