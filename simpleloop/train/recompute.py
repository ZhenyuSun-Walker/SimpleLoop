"""Activation recomputation of training forwards: which layer visits recompute their activations in backward.

A layer visit that is kept holds its saved tensors (the inputs of its matmuls, norms, attention and activation)
from its forward to its backward: on Ouro-1.4B about 1.15 GB per visit at 16k tokens, 96 visits at depth 4. A
recomputed visit holds its inputs only and runs its forward again in backward (a non-reentrant checkpoint): a third
more matmul work for the parameters that train, a half more for a fixed (LoRA) base.

Modes (``TrainConfig.recompute``):

* ``layer``: every visit is recomputed (the least memory);
* ``none``: no visit is (the fastest, while it fits);
* ``auto`` (the default): as few visits as fit the memory budget. The first optimizer step recomputes every visit
  and measures, as each visit is recomputed in backward, the bytes its saved tensors take; at the end of that step
  the plan sets how many visits of every forward keep their activations (the first ones in forward order), from
  what the step measured (its peak, the AdamW state it created, each visit's saved tensors and outputs) and the
  budget: ``budget`` x the GPU's memory, less what other processes and the CUDA context hold. A deeper forward than
  the first step's (the depth policy's deepest) and a larger micro-batch than the measured one are planned for.
  With several ranks the smallest count of all ranks applies. Without memory statistics (no GPU) ``auto``
  recomputes every visit, as ``layer``.

Kept and recomputed visits compute the same thing: the forward runs again on the same inputs (with the same random
numbers when dropout is on), so gradients agree up to kernels whose results vary from run to run anyway (an attention
backward that accumulates with atomics).
"""

from __future__ import annotations

import logging
import math
import sys

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

logger = logging.getLogger(__name__)

MODES = ("auto", "layer", "none")
_ALL = sys.maxsize


class CudaMemory:
    """The caching allocator's statistics on one GPU (``RecomputePlan``'s measurements; tests pass a stand-in)."""

    def __init__(self, device: torch.device):
        self.device = device

    def allocated(self) -> int:
        return torch.cuda.memory_allocated(self.device)

    def peak(self) -> int:
        return torch.cuda.max_memory_allocated(self.device)

    def limit(self, fraction: float) -> int:
        """Bytes this process may plan to allocate: ``fraction`` of the GPU's memory, less what is held outside this
        process's caching allocator (other processes, the CUDA context, communication buffers)."""
        free, total = torch.cuda.mem_get_info(self.device)
        outside = max(total - free - torch.cuda.memory_reserved(self.device), 0)
        return int(fraction * total) - outside


def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _tensors(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _tensors(y)


def _new_bytes(out, inputs) -> int:
    """Bytes of a call's output tensors that are not storage of its inputs (what it allocated for its outputs)."""
    seen = {t.untyped_storage().data_ptr() for t in _tensors(inputs)}
    n = 0
    for t in _tensors(out):
        s = t.untyped_storage()
        if s.data_ptr() not in seen:
            seen.add(s.data_ptr())
            n += s.nbytes()
    return n


class RecomputePlan:
    """Which layer visits of each training forward are recomputed (see the module docstring).

    The trainer calls ``start_forward`` before each training forward and ``before_optimizer`` / ``after_step`` around
    each optimizer step; ``install_recompute(layers, plan)`` routes the layers' visits under autograd through
    ``visit_forward``. ``keep``: visits per forward that keep their activations (the first ones); None while ``auto``
    has not decided. ``preserve_rng``: replay the random numbers of a recomputed visit (dropout in the visit)."""

    def __init__(self, mode: str = "layer", budget: float = 0.85, memory: CudaMemory | None = None, world: int = 1,
                 device: torch.device | None = None, preserve_rng: bool = False):
        if mode not in MODES:
            raise ValueError(f"recompute {mode!r}: one of {', '.join(MODES)}")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 0.0 < budget <= 1.0:
            raise ValueError(f"recompute budget {budget!r}: a fraction of the GPU's memory in (0, 1]")
        self.requested = mode
        self.mode = "layer" if mode == "auto" and memory is None else mode
        self.budget, self.memory, self.world, self.device = float(budget), memory, world, device
        self.preserve_rng = preserve_rng
        self.keep: int | None = {"layer": 0, "none": _ALL, "auto": None}[self.mode]
        self.visit = 0  # visits of the current forward so far
        self.tokens = 0
        self.depth = 1
        self.recomputed = 0  # visits recomputed in the current optimizer step
        self.forwards = 0  # training forwards in the current optimizer step
        self.last_recomputed = 0.0  # visits recomputed per forward in the last optimizer step
        self.decision: dict | None = None
        # auto's measurements in its first optimizer step
        self._saved: dict[int, int] = {}  # visit -> bytes of its saved tensors (measured as it is recomputed)
        self._out = 0  # bytes of a visit's outputs (the most of any visit)
        self._tokens = 0  # tokens of the measured forwards (the most)
        self._first_visits = 0  # most visits of a forward in the first step
        self._visits_per_loop = 0.0
        self._step_start: int | None = None  # allocated bytes when the first step began
        self._fb_peak: int | None = None  # peak bytes before the first optimizer step

    # ------------------------------------------------------------ trainer hooks
    def start_forward(self, tokens: int, depth: int) -> None:
        self._end_forward()
        if self.keep is None and self._step_start is None:
            self._step_start = self.memory.allocated()
        self.tokens, self.depth = int(tokens), max(int(depth), 1)
        if self.keep is None:
            self._tokens = max(self._tokens, self.tokens)
        self.forwards += 1

    def _end_forward(self) -> None:
        if self.visit and self.keep is None:
            self._first_visits = max(self._first_visits, self.visit)
            self._visits_per_loop = max(self._visits_per_loop, self.visit / self.depth)
        self.visit = 0

    def before_optimizer(self) -> None:
        self._end_forward()
        if self.keep is None and self._fb_peak is None and self._saved:
            self._fb_peak = self.memory.peak()

    def after_step(self, max_depth: int) -> None:
        """The end of an optimizer step (gradients and activations freed): ``auto`` decides after its first one."""
        self.last_recomputed = self.recomputed / max(self.forwards, 1)
        self.recomputed = self.forwards = 0
        if self.keep is None and self._fb_peak is not None:
            self.keep = self._decide(max_depth)

    def _decide(self, max_depth: int) -> int:
        visits = max(math.ceil(self._visits_per_loop * max_depth - 1e-9), self._first_visits, 1)
        most = max(self._saved.values())
        saved = [self._saved.get(v, most) for v in range(visits)]  # (a deeper forward's visits: the largest)
        state = self.memory.allocated() - self._step_start  # (what the step left: the AdamW state)
        limit = self.memory.limit(self.budget)
        # the first step's peak (every visit recomputed: their outputs, the transient of recomputing the last one in
        # backward) + the optimizer state + the outputs of the visits a deeper forward adds + the kept visits' saved
        # tensors, all held when backward begins
        base = self._fb_peak + state + max(visits - self._first_visits, 0) * self._out
        keep, held = 0, 0
        while keep < visits and base + held + saved[keep] <= limit:
            held += saved[keep]
            keep += 1
        if self.world > 1 and dist.is_initialized():
            t = torch.tensor([keep], dtype=torch.int64, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            keep = int(t.item())
            held = sum(saved[:keep])
        self.decision = {"keep": keep, "visits": visits, "saved_gb": sum(saved) / 2**30, "tokens": self._tokens,
                         "predicted_peak_gb": (base + held) / 2**30, "limit_gb": limit / 2**30}
        logger.info("recompute auto: %d of %d layer visits per forward keep their activations (%.1f GB for all at %d "
                    "tokens), %d recomputed; predicted peak %.1f GB, budget %.1f GB", keep, visits,
                    sum(saved) / 2**30, self._tokens, visits - keep, (base + held) / 2**30, limit / 2**30)
        return keep

    def _recomputing(self) -> bool:
        """Whether a checkpointed function runs again in backward (not in the forward)."""
        return torch._C._current_autograd_node() is not None

    # ---------------------------------------------------------------- per visit
    def visit_forward(self, fn, args, kwargs):
        """One layer visit under autograd: kept, or recomputed in backward."""
        v = self.visit
        self.visit += 1
        keep = self.keep
        if keep is None:  # auto's first step: every visit recomputed, and measured
            self.recomputed += 1
            # (early stopping off: the whole visit is recomputed, and its saved tensors are all held when it returns)
            with set_checkpoint_early_stop(False):
                return checkpoint(self._measured(fn, v), *args, use_reentrant=False,
                                  preserve_rng_state=self.preserve_rng, **kwargs)
        if 0 < keep < _ALL and self.tokens > self._tokens > 0:
            keep = keep * self._tokens // self.tokens  # (a larger micro-batch than measured: fewer)
        if v < keep:
            return fn(*args, **kwargs)
        self.recomputed += 1
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=self.preserve_rng, **kwargs)

    def _measured(self, fn, v: int):
        def run(*args, **kwargs):
            if not self._recomputing():  # the forward: the bytes of the visit's outputs
                out = fn(*args, **kwargs)
                self._out = max(self._out, _new_bytes(out, (args, kwargs)))
                return out
            before = self.memory.allocated()  # recomputed in backward: what stays allocated is its saved tensors
            out = fn(*args, **kwargs)
            held = self.memory.allocated() - before - _new_bytes(out, (args, kwargs))
            self._saved[v] = max(self._saved.get(v, 0), held)
            return out

        return run


def install_recompute(layers: list[nn.Module], plan: RecomputePlan | None = None,
                      preserve_rng_state: bool = False) -> None:
    """Route every visit of these layers under autograd through ``plan``. None: recompute every visit (activation
    checkpointing per layer visit: a looped layer's activations then cost one hidden state per visit instead of all its
    intermediates), replaying each visit's random draws with ``preserve_rng_state`` (LoRA's delta dropout; else the
    recomputed forward, whose activations backward uses, draws other masks than the forward that gave the loss)."""
    plan = plan if plan is not None else RecomputePlan("layer", preserve_rng=preserve_rng_state)
    for layer in layers:
        fwd = layer.forward

        def ck(*args, _f=fwd, **kwargs):
            if torch.is_grad_enabled():
                return plan.visit_forward(_f, args, kwargs)
            return _f(*args, **kwargs)

        layer.forward = ck
