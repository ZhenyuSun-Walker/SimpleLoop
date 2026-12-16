"""Speculative decoding plug-in point.

A ``SpecWorker`` only *proposes* draft tokens. The scheduler verifies every draft in
one ``TARGET_VERIFY`` forward of the target model (an extend over ``[last_token,
*draft]`` with logits at every position), accepts a prefix per request, and frees the
KV of rejected tokens. Chain drafts are supported today; tree drafts need a tree
mask in the attention backend and ``ForwardBatch`` (planned).

Loop-specific algorithms fit the same interface because a worker has the target
``ModelRunner`` and per-request depth is a first-class batch field, e.g.:
* depth-draft self-speculation: draft with the same weights at fewer loops
  (``num_loops=d``) and verify at full depth; with per-loop KV the draft's loop-0..d-1
  KV equals what the target would write, so it can be reused instead of recomputed
* EAGLE/DFlash-style heads reading hidden states captured at (layer, loop) points
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.managers.schedule_batch import Req
    from simpleloop.model_executor.model_runner import ModelRunner


class SpecWorker(ABC):
    def __init__(self, runner: "ModelRunner", args: "ServerArgs"):
        self.runner = runner
        self.args = args
        self.num_draft_tokens = args.speculative_num_draft_tokens

    @abstractmethod
    def propose(self, reqs: list["Req"]) -> list[list[int]]:
        """One draft chain per request (may be empty; at most ``num_draft_tokens``)."""

    def on_verified(self, reqs: list["Req"], accepted: list[list[int]]) -> None:
        """Called after acceptance, e.g. to advance a draft model's own KV."""

    def draft_and_verify(self, scheduler, reqs: list["Req"], prefill=None):
        """Optional: a worker that runs the target itself (several forwards per round, e.g.
        verification split by depth). Returns ``(drafts, logits)``: one draft chain per
        request and the target's logits rows for ``[last_token, *draft]`` of every request
        (as one ``TARGET_VERIFY`` forward would give them), with that many KV rows written
        after each request's committed prefix; the scheduler accepts, commits and frees
        as usual. ``None``: the scheduler calls ``propose`` and verifies in one forward.

        ``prefill``: ``(requests, tokens of each)`` just admitted, which ``folds_prefill``
        accepted: their prompts ride in the round's verification forward, and the result is
        ``(drafts, logits, prompt_logits)``, the last a row per admitted request (the logits
        after its prompt). ``None`` again hands everything back: the scheduler then runs
        the prefill as a forward of its own."""
        return None

    def folds_prefill(self, scheduler, reqs: list["Req"], new_reqs: list["Req"], chunks: list[int]) -> bool:
        """Whether a round of ``reqs`` can carry the prefill of ``new_reqs`` (``chunks[i]``
        tokens each) in its verification forward (``draft_and_verify`` with ``prefill``)."""
        return False

    def max_draft_len(self, req: "Req") -> int:
        p = req.sampling_params
        remaining = p.max_new_tokens - len(req.output_ids) - 1
        room = self.runner.max_context_len - len(req.fill_ids) - 1
        return max(0, min(self.num_draft_tokens, remaining, room))


_REGISTRY: dict[str, type[SpecWorker]] = {}


def register_spec_algorithm(name: str):
    def deco(cls: type[SpecWorker]) -> type[SpecWorker]:
        _REGISTRY[name] = cls
        return cls

    return deco


def create_spec_worker(runner: "ModelRunner", args: "ServerArgs") -> SpecWorker | None:
    name = args.speculative_algorithm
    if not name:
        return None
    import simpleloop.speculative.lflash  # noqa: F401  (registers built-ins)
    import simpleloop.speculative.ngram  # noqa: F401

    if name not in _REGISTRY:
        raise ValueError(f"unknown speculative algorithm {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](runner, args)
