"""Pluggable training losses over the exits of a loop program (metrics are detached tensors).

A loss is a callable ``loss(ctx) -> (scalar tensor, {name: float})`` (``LossFn``). ``LossContext`` gives
it what the training forward produced: the state after every loop (``LoopRunner.run_train``), the
exit after loop r (``ctx.exit_hidden(r)``: the coda applied to that state, computed once), the labels,
the depth of this micro-batch, the step, and the frozen teacher's hidden states when the trainer has
a teacher. Cross-entropy and KL are computed in chunks of tokens with recomputation in backward, so
the [tokens, vocab] logits never exist in full.

Built in: ``FinalCE`` (the LM loss at the final depth), ``PerLoopCE`` (weighted CE at every exit),
``RetrofitLoss`` (final CE + weighted CE at earlier exits + KL to the teacher at one exit; the gated
retrofit recipe). Adaptive-depth objectives (an exit distribution, an exit-gate loss) plug in as
further ``LossFn`` classes reading the same context; ``loss_from_spec`` maps CLI names to classes.
``router_load_balancing_loss`` is the sparse-MoE models' auxiliary term (the trainer adds it to any loss:
``TrainConfig.router_aux_loss_coef``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class TeacherOutput:
    hidden: torch.Tensor  # [T, H] the teacher's LM-head input at its exit
    logits_fn: Callable[[torch.Tensor], torch.Tensor]


@dataclass
class LossContext:
    model: object  # LoopCausalLM
    batch: object  # TrainBatch
    states: list  # LoopState after loop 1..num_loops
    num_loops: int
    step: int
    teacher: TeacherOutput | None = None
    chunk: int = 8192
    _exits: dict = field(default_factory=dict)

    def exit_hidden(self, r: int) -> torch.Tensor:
        """The LM head's input after loop ``r`` (1-based): the coda on that loop's state."""
        if not 1 <= r <= self.num_loops:
            raise ValueError(f"exit {r} outside 1..{self.num_loops}")
        if r not in self._exits:
            self._exits[r] = self.model.coda(self.states[r - 1], self.batch)
        return self._exits[r]

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.compute_logits(hidden).float()

    def ce(self, r: int) -> torch.Tensor:
        """Mean next-token cross-entropy at exit ``r`` over the labelled tokens."""
        return chunked_ce(self.exit_hidden(r), self.batch.labels, self.logits, self.chunk)

    def ce_and_kl(self, r: int) -> tuple[torch.Tensor, torch.Tensor]:
        """CE and KL(teacher || model) at exit ``r`` from one evaluation of its logits per chunk."""
        if self.teacher is None:
            raise ValueError("this loss needs a teacher (TrainConfig.teacher)")
        both = _chunked(lambda h, th, lab: _ce_kl_sum(h, th, lab, self.logits, lambda x: self.teacher.logits_fn(x).float()),
                        self.chunk, self.batch.labels, self.exit_hidden(r), self.teacher.hidden)
        return both[0], both[1]

    def kl_to_teacher(self, r: int) -> torch.Tensor:
        """Mean forward KL(teacher || model) at exit ``r`` over the labelled tokens."""
        if self.teacher is None:
            raise ValueError("this loss needs a teacher (TrainConfig.teacher)")
        return chunked_kl(self.exit_hidden(r), self.teacher.hidden, self.batch.labels, self.logits,
                          lambda h: self.teacher.logits_fn(h).float(), self.chunk)


class LossFn(Protocol):
    needs_teacher: bool

    def __call__(self, ctx: LossContext) -> tuple[torch.Tensor, dict[str, float]]: ...


# --------------------------------------------------------------------------- kernels
def _ce_sum(hidden, labels, logits_fn):
    return F.cross_entropy(logits_fn(hidden), labels, ignore_index=-100, reduction="sum")


def _kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logp = F.log_softmax(logits_fn(hidden), -1)
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return (kl * (labels != -100)).sum()


def _ce_kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logits = logits_fn(hidden)
    logp = F.log_softmax(logits, -1)
    ce = F.nll_loss(logp, labels, ignore_index=-100, reduction="sum")
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return torch.stack([ce, (kl * (labels != -100)).sum()])


def _chunked(fn, chunk, labels, *tensors):
    n = (labels != -100).sum().clamp(min=1)
    total = None
    for s in range(0, labels.shape[0], chunk):
        args = [t[s : s + chunk] for t in tensors] + [labels[s : s + chunk]]
        part = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
        total = part if total is None else total + part
    return total / n


def chunked_ce(hidden, labels, logits_fn, chunk: int = 8192) -> torch.Tensor:
    return _chunked(lambda h, lab: _ce_sum(h, lab, logits_fn), chunk, labels, hidden)


def chunked_kl(hidden, t_hidden, labels, logits_fn, t_logits_fn, chunk: int = 8192) -> torch.Tensor:
    return _chunked(lambda h, th, lab: _kl_sum(h, th, lab, logits_fn, t_logits_fn), chunk, labels, hidden, t_hidden)


# ---------------------------------------------------------------------------- losses
def _weight(name: str, value) -> float:
    """A loss weight: a finite number >= 0 (a negative weight maximises its term; nan / inf poison the loss)."""
    try:
        w = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"loss weight {name}={value!r} is not a number") from None
    if not math.isfinite(w) or w < 0:
        raise ValueError(f"loss weight {name}={value!r}: a finite number >= 0 is needed")
    return w


class FinalCE:
    """Cross-entropy at the final exit."""

    needs_teacher = False

    def __call__(self, ctx):
        loss = ctx.ce(ctx.num_loops)
        return loss, {"ce_final": loss.detach()}

    def describe(self):
        return {"loss": "final"}


class PerLoopCE:
    """``sum_r w_r * CE(exit r)`` over the loops this micro-batch runs; ``weights[r-1]`` for exit r
    (missing entries: 0; the final exit always gets at least ``final``). Nanbeige's config names such
    weights ``loop_loss_weights``."""

    needs_teacher = False

    def __init__(self, weights: list[float], final: float = 1.0):
        self.weights = [_weight(f"w{r + 1}", w) for r, w in enumerate(weights)]
        self.final = _weight("final", final)

    def __call__(self, ctx):
        R = ctx.num_loops
        total, metrics = None, {}
        for r in range(1, R + 1):
            w = self.weights[r - 1] if r - 1 < len(self.weights) else 0.0
            if r == R:
                w = max(w, self.final)
            if w == 0:
                continue
            ce = ctx.ce(r)
            metrics[f"ce_exit{r}"] = ce.detach()
            total = w * ce if total is None else total + w * ce
        metrics["ce_final"] = metrics[f"ce_exit{R}"]
        return total, metrics

    def describe(self):
        return {"loss": "per_loop", "weights": self.weights, "final": self.final}


class RetrofitLoss:
    """``final * CE(final exit) + sum_{r < R} exits[r] * CE(exit r) + kd * KL(teacher || exit kd_exit)``.

    The gated retrofit recipe (docs/user_guide/training.md): CE at the final exit, 0.3 x CE at the
    pass-1 exit when the micro-batch loops (at depth 1 the pass-1 exit is the final exit and is not
    counted twice), and a small forward KL to the frozen base model at the pass-1 exit. With
    ``kd=0`` or no teacher the KL term is left out."""

    def __init__(self, final: float = 1.0, exits: dict[int, float] | None = None, kd: float = 0.1, kd_exit: int = 1):
        exits = dict(exits if exits is not None else {1: 0.3})
        if any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in exits):
            raise ValueError(f"retrofit loss exits {sorted(exits, key=str)}: exit numbers are integers >= 1")
        if isinstance(kd_exit, bool) or not isinstance(kd_exit, int) or kd_exit < 1:
            raise ValueError(f"retrofit loss kd_exit={kd_exit!r}: an integer >= 1 is needed")
        self.final, self.kd, self.kd_exit = _weight("final", final), _weight("kd", kd), kd_exit
        self.exits = {r: _weight(f"exit{r}", w) for r, w in exits.items()}

    @property
    def needs_teacher(self) -> bool:
        return self.kd > 0

    def __call__(self, ctx):
        R = ctx.num_loops
        kd_r = min(self.kd_exit, R) if self.kd and ctx.teacher is not None else None
        ces, kl = {}, None
        for r in sorted({R} | {r for r, w in self.exits.items() if r < R and w}):
            if r == kd_r:  # CE and KL from one evaluation of the exit's logits
                ces[r], kl = ctx.ce_and_kl(r)
            else:
                ces[r] = ctx.ce(r)
        if kd_r is not None and kl is None:
            kl = ctx.kl_to_teacher(kd_r)
        total = self.final * ces[R]
        metrics = {"ce_final": ces[R].detach()}
        for r, c in ces.items():
            if r != R:
                metrics[f"ce_exit{r}"] = c.detach()
                total = total + self.exits[r] * c
        if kl is not None:
            metrics[f"kl_exit{kd_r}"] = kl.detach()
            total = total + self.kd * kl
        return total, metrics

    def describe(self):
        return {"loss": "retrofit", "final": self.final, "exits": self.exits, "kd": self.kd, "kd_exit": self.kd_exit}


def router_load_balancing_loss(logits: list[torch.Tensor], num_experts: int, top_k: int) -> torch.Tensor:
    """Switch-Transformer load balancing over every router visit of a forward, as HF transformers'
    ``load_balancing_loss_func`` computes it over a model's layers (Qwen3-MoE): with p = softmax(logits) per token
    and visit, ``num_experts * sum_e f_e * P_e``, f_e the top-k assignments to expert e per token-visit (summing to
    top_k over the experts), P_e the mean probability of e, both over all token-visits. Gradients reach the routers
    through P only."""
    counts = torch.zeros(num_experts, dtype=torch.float32, device=logits[0].device)
    probs = torch.zeros(num_experts, dtype=torch.float32, device=logits[0].device)
    rows = 0
    for lg in logits:
        p = torch.softmax(lg.float(), dim=-1)
        with torch.no_grad():
            ids = torch.topk(p, top_k, dim=-1).indices.reshape(-1)
            counts += torch.bincount(ids, minlength=num_experts).float()
        probs = probs + p.sum(0)
        rows += p.shape[0]
    return num_experts * torch.sum((counts / rows) * (probs / rows))


def loss_from_spec(spec: str):
    """CLI names: ``final``, ``per_loop:w1,w2,...``, ``retrofit[:exit1=0.3,kd=0.1]`` (retrofit fields: ``final``,
    ``exit<N>``, ``kd``, ``kd_exit``). A misspelt, repeated or unusable field is refused: it would otherwise change
    the objective without a word (``retrofit:kd=0,finla=0`` trained with final = 1)."""
    kind, _, arg = spec.partition(":")
    if kind == "final":
        if arg:
            raise ValueError(f"loss {spec!r}: final takes no parameters")
        return FinalCE()
    if kind == "per_loop":
        return PerLoopCE([_weight(f"w{r + 1}", x) for r, x in enumerate(arg.split(","))] if arg else [1.0])
    if kind == "retrofit":
        kw: dict[str, str] = {}
        for item in arg.split(",") if arg else []:
            key, eq, value = (x.strip() for x in item.partition("="))
            if not eq or not key:
                raise ValueError(f"loss {spec!r}: {item!r} is not key=value")
            if key in kw:
                raise ValueError(f"loss {spec!r}: {key} is given twice")
            kw[key] = value
        exits = {int(k[4:]): _weight(k, kw.pop(k)) for k in list(kw) if re.fullmatch(r"exit[1-9][0-9]*", k)}
        kd_exit = kw.pop("kd_exit", "1")
        if not re.fullmatch(r"[1-9][0-9]*", kd_exit):
            raise ValueError(f"loss {spec!r}: kd_exit={kd_exit!r} must be an integer >= 1")
        final, kd = _weight("final", kw.pop("final", 1.0)), _weight("kd", kw.pop("kd", 0.1))
        if kw:
            raise ValueError(f"loss {spec!r}: unknown fields {sorted(kw)} (final, exit<N>, kd, kd_exit)")
        return RetrofitLoss(final=final, exits=exits or None, kd=kd, kd_exit=int(kd_exit))
    raise ValueError(f"unknown loss {spec!r} (final, per_loop:w1,w2,..., retrofit[:exit1=0.3,kd=0.1])")
