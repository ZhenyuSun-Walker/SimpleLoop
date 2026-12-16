"""Engine adapters: ``ours`` (this engine, driven in process), ``vllm`` and ``sglang`` (baselines).

Each module groups the adapters of one engine by suite: ``Throughput`` (fixed batches), ``Serving``
(offline / prefix / online drivers), ``Images`` (fixed batches of image prompts) and ``Accuracy`` (generation
and log-likelihoods for the accuracy tasks). A module imports its engine only inside the adapters, so
selecting an engine imports nothing of the others; baselines run with ``trust_remote_code=False``.
"""

from __future__ import annotations

from ..common import OURS

ENGINES = (OURS, "vllm", "sglang")


def module(engine: str):
    """The adapter module of ``engine`` (``simpleloop``, ``vllm`` or ``sglang``)."""
    import importlib

    name = {OURS: "ours", "vllm": "vllm", "sglang": "sglang"}.get(engine)
    if name is None:
        raise ValueError(f"unknown engine {engine!r} (one of {', '.join(ENGINES)})")
    return importlib.import_module(f"{__name__}.{name}")
