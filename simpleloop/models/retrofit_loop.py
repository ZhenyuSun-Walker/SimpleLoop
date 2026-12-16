"""Loop mechanics of converted dense checkpoints (``train/retrofit.py``, served by ``models/qwen3_loop.py``).

A dense model converted into a loop block [a, b) runs the block 1..max_loops times. Pass 1 is the dense
computation; the options below decide what passes 2+ do. Every option starts as the base model exactly (the
retrofit's identity at initialisation, bit for bit in the engine at every depth):

* **topology** ``chain`` (default): pass p starts from pass p - 1's output and writes into the residual stream
  through gates, ``h <- h + g[layer, p, branch] * f(h)`` (a vector per hidden unit, at 0 when converted).
  ``token_gates`` adds a per-token scalar (GLM-5.4's per-token, per-iteration gates):
  ``h <- h + g * sigmoid(x . w + b) * f(x)``, ``x`` the branch's normed input, ``w`` [hidden] and ``b`` per (layer,
  pass, branch); converted with ``w = 0, b = 0`` (``sigmoid = 0.5`` for every token) and the vector gate at 0, so
  the write is exactly 0 until the vector gate opens, and both factors train from the first step (the vector gate's
  gradient is ``sigmoid * f``; ``w`` and ``b`` follow once it is non-zero).
* **topology** ``restart`` (Inkling 2 Mini's loop): every pass restarts from the prelude output (the block's input);
  passes 2+ see the previous pass only through gated low-rank *messages* into the inputs of the block's q / k / v
  projections and MLP (``message_targets``; ``attn`` is one gate on the attention input shared by q / k / v):
  ``x' = (1 - tanh(W_f g)) * x + tanh(W_g g) * m``, ``g = W_down [n(x); n(m)]`` (rank r, ``n`` the unweighted RMS
  norm), ``x`` the branch's normed input and ``m`` the layer's norm of the previous pass's output (its input norm
  for q / k / v, its post-attention norm for the MLP). Converted with ``W_f = W_g = 0`` (gates closed): pass p
  recomputes pass 1 bit for bit. Separate q / k / v messages enter as ``W_t (x'_t - x)`` added to the fused
  projection of ``x`` (pass 1's product), so the closed gates add exact zeros.
* **KV** for passes 2+ (``loop_config.kv_policies``, the engine's ``CacheLayout``): ``per_loop`` (own KV per pass),
  ``share_prev(k)`` (passes after k read pass k's KV and write none), ``first_global_window(w)`` (passes 2+ attend
  to pass 1's KV and to their own KV in a w-token window, mixed per head by IQuest's gate
  ``sigmoid(q . w_h + b_h)``, its weight and bias per (layer, pass)).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.kernels import use_triton
from simpleloop.loop.spec import FIRST_GLOBAL_WINDOW, LAST_LOOP, PER_LOOP, SHARE_PREV, parse_kv_policy

CHAIN, RESTART = "chain", "restart"
TOPOLOGIES = (CHAIN, RESTART)
MESSAGE_TARGETS = ("q", "k", "v", "mlp")  # Inkling's four; "attn": one gate for the attention input
KV_POLICIES = (PER_LOOP, SHARE_PREV, FIRST_GLOBAL_WINDOW)


@dataclass(frozen=True)
class LoopOptions:
    token_gates: bool = False
    topology: str = CHAIN
    message_rank: int = 0
    message_targets: tuple[str, ...] = ()


def loop_options(config) -> LoopOptions:
    """The loop mechanics a converted checkpoint declares (``loop_config``): see the module docstring."""
    lc = config.get("loop_config") or {}
    topology = lc.get("topology", CHAIN)
    if topology not in TOPOLOGIES:
        raise ValueError(f"loop_config.topology {topology!r}: one of {TOPOLOGIES}")
    token_gates = bool(lc.get("token_gates", False))
    rank, targets = 0, ()
    if topology == RESTART:
        rank = int(lc.get("message_rank", 64))
        targets = tuple(lc.get("message_targets") or MESSAGE_TARGETS)
        check_message_targets(targets)
        if rank < 1:
            raise ValueError(f"loop_config.message_rank {rank} must be >= 1")
        if token_gates:
            raise ValueError("token gates gate the residual writes of chained passes: not with topology 'restart'")
    return LoopOptions(token_gates, topology, rank, targets)


def check_message_targets(targets) -> None:
    known = (*MESSAGE_TARGETS, "attn")
    bad = set(targets) - set(known)
    if bad or not targets or len(set(targets)) != len(targets):
        raise ValueError(f"message targets {list(targets)}: distinct names from {known}")
    if "attn" in targets and set(targets) & {"q", "k", "v"}:
        raise ValueError(f"message targets {list(targets)}: 'attn' (one gate shared by q / k / v) or q / k / v")


def check_kv_policy(policy: str, topology: str = CHAIN) -> tuple[str, int | None]:
    """A KV policy a converted checkpoint may declare (-> ``parse_kv_policy``). ``last_loop`` is refused (pass 1 of a
    new token would read earlier tokens' last-pass K/V: not the dense model at depth >= 2); with ``restart``
    only ``per_loop``: a pass that recomputes pass 1 must attend as pass 1 does (a window would not; a read-only
    visit rotates its queries on another kernel than pass 1's fused rope + KV write)."""
    name, arg = parse_kv_policy(policy)
    if name == LAST_LOOP or name not in KV_POLICIES:
        raise ValueError(f"KV policy {policy!r}: a converted checkpoint takes one of {KV_POLICIES} "
                         "(last_loop: decoding at depth >= 2 would not be the dense model at initialisation)")
    if topology == RESTART and name != PER_LOOP:
        raise ValueError(f"KV policy {policy!r} with topology 'restart': per_loop only (passes 2+ recompute pass 1 "
                         "at initialisation, which needs pass 1's attention)")
    return name, arg


# ------------------------------------------------------------------ activation statistics (training)
_STATS: dict | None = None


@contextlib.contextmanager
def collect_stats():
    """Within this context, training forwards (autograd on) record the per-token gates' activations: yields a dict
    ``name -> [T]-mean tensors`` (one per layer visit), summarised by ``summarise``. Recomputation in backward runs
    outside it and records nothing."""
    global _STATS
    prev, _STATS = _STATS, {}
    try:
        yield _STATS
    finally:
        _STATS = prev


def record(name: str, x: torch.Tensor) -> None:
    if _STATS is not None and torch.is_grad_enabled():
        x = x.detach().float()
        _STATS.setdefault(name + "_mean", []).append(x.mean())
        _STATS.setdefault(name + "_std", []).append(x.std(unbiased=False) if x.numel() > 1 else x.new_zeros(()))


def summarise(stats: dict) -> dict[str, torch.Tensor]:
    """Mean over the layer visits of each recorded statistic."""
    return {k: torch.stack(v).mean() for k, v in stats.items() if v}


# ------------------------------------------------------------------ per-token gates
def token_scale(x: torch.Tensor, f: torch.Tensor, w: torch.Tensor, b: torch.Tensor, stat: str | None = None):
    """``sigmoid(x . w + b) * f`` per token (fp32 gate, product rounded once to f's dtype)."""
    s = torch.sigmoid(x.float() @ w.float() + b.float())
    if stat is not None:
        record(stat, s)
    return (f.float() * s[:, None]).to(f.dtype)


# ------------------------------------------------------------------ messages (restart topology)
def unweighted_rmsnorm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 ``x / rms(x)``."""
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


class MessageGate(nn.Module):
    """Inkling 2 Mini's message gate as an additive delta: ``x' - x = tanh(W_g g) * m - tanh(W_f g) * x`` with
    ``g = W_down [n(x); n(m)]`` (``models/inkling2.py`` ``MessageGate``: ``(1 - forget) * x + gain * m``)."""

    def __init__(self, hidden: int, rank: int, eps: float):
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * hidden))
        self.forget_weight = nn.Parameter(torch.zeros(hidden, rank))
        self.gain_weight = nn.Parameter(torch.zeros(hidden, rank))
        self.eps = eps

    def delta(self, x: torch.Tensor, m: torch.Tensor, stat: str | None = None) -> torch.Tensor:
        """fp32 [T, H]: what the gate adds to ``x`` (exactly 0 with W_f = W_g = 0)."""
        xf, mf = x.float(), m.float()
        g = torch.cat([unweighted_rmsnorm(xf, self.eps), unweighted_rmsnorm(mf, self.eps)], dim=-1)
        g = F.linear(g.to(self.down_weight.dtype), self.down_weight).float()
        forget = torch.tanh(F.linear(g, self.forget_weight.float()))
        gain = torch.tanh(F.linear(g, self.gain_weight.float()))
        if stat is not None:
            record(stat + "_gain", gain.abs())
            record(stat + "_forget", forget)
        return gain * mf - forget * xf


def with_delta(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """``x + delta`` rounded to x's dtype (x itself, bit for bit, where delta is 0)."""
    return (x.float() + delta).to(x.dtype)


# ------------------------------------------------------------------ first_global_window
def window_mix(q: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, global_out: torch.Tensor,
               local_out: torch.Tensor, stat: str | None = None) -> torch.Tensor:
    """IQuest's per-head mix ``g * global + (1 - g) * local``, ``g = sigmoid(q_h . w_h + b_h)`` (q rotated; weight
    [heads, head_dim], bias [heads]); one Triton launch on the fused path (``triton_ops.gate_mix``)."""
    if use_triton(q):  # (inference only: no statistics to record)
        from simpleloop.kernels.triton_ops import gate_mix

        return gate_mix(q, weight, bias, global_out, local_out)
    t = q.shape[0]
    h, d = weight.shape
    gate = torch.sigmoid(torch.einsum("thd,hd->th", q.reshape(t, h, d).float(), weight.float()) + bias.float())
    if stat is not None:
        record(stat, gate)
    gate = gate[:, :, None].expand(t, h, d).reshape(t, -1).to(q.dtype)
    return global_out * gate + local_out * (1 - gate)
