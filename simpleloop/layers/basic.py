"""Norms, activations, embeddings and the LM head.

Each op is written in plain PyTorch (autograd-safe, used by tests and, later, by the
trainer). On CUDA fp16/bf16 inference the same modules dispatch to FlashInfer's fused
kernels (see ``simpleloop/kernels``) without changing model files.
"""

from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.kernels import has_triton, use_flashinfer, use_triton
from simpleloop.kernels.gemm import linear
from simpleloop.layers.linear import PendingSum, default_weight_loader


class RMSNorm(nn.Module):
    """RMSNorm; with ``residual`` it is the fused "add then norm" used by vLLM/SGLang.

    ``forward(x, residual)`` returns ``(norm(x + residual), x + residual)``. The fused
    kernel computes this in place, so callers must not reuse ``x`` or ``residual``.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, residual_ready: bool = False):
        """``residual_ready``: the caller guarantees that between the residual's writer and this call runs a kernel
        that waits for its predecessor before it lets its own dependent launch (our Triton kernels' ``_pdl_wait``,
        FlashInfer's SiLU-and-mul), so the residual may be loaded before the PDL wait (``kernels/norm_cute.py``)."""
        if type(x) is PendingSum:  # a tensor-parallel partial: all-reduce, add and norm in one kernel
            if residual is not None:
                return x.add_norm(residual, self)
            x = x.materialize()
        if x.dim() == 2 and use_flashinfer(x):
            from flashinfer.norm import fused_add_rmsnorm, rmsnorm

            x = x.contiguous()
            if residual is None:
                return rmsnorm(x, self.weight, self.eps)
            residual = residual.contiguous()
            if residual_ready:
                from simpleloop.kernels import norm_cute

                if norm_cute.usable(x, residual, self.weight):
                    norm_cute.fused_add_rmsnorm(x, residual, self.weight, self.eps)
                    return x, residual
            fused_add_rmsnorm(x, residual, self.weight, self.eps)
            return x, residual
        if residual is None:
            return self._norm(x)
        x = x + residual
        return self._norm(x), x


# Sandwich norms (``second(first(x), residual)``) as one kernel: SIMPLELOOP_SANDWICH_NORM=0
# keeps the two FlashInfer launches.
_SANDWICH = os.environ.get("SIMPLELOOP_SANDWICH_NORM", "1") != "0"
# The one-kernel form runs a program per row and pays up to this many rows: B200, Ouro-2.6B,
# graphs of 1 / 4 / 16 rows 0 / -5 / -5% (decode) and 16 rows -4% (verification), but 64 rows
# +0.5% and 256 rows +13% (FlashInfer's kernels take four rows per CTA).
SANDWICH_MAX_ROWS = 32


def norm_add_norm(x: torch.Tensor, residual: torch.Tensor, first: RMSNorm, second: RMSNorm):
    """``second(first(x), residual)``: the inner norm of a sandwich, the residual add and the
    norm after it. Returns ``(second(first(x) + residual), first(x) + residual)``; on the
    fused path x and residual are written in place, as ``RMSNorm.forward`` does.

    A model with sandwich norms (Ouro) runs this pair twice per layer visit, and at decode
    sizes each launch costs about as much as the norm itself: one Triton kernel
    (``kernels/triton_ops.rms_add_rms``) replaces the two FlashInfer ones, with their
    operations and roundings (the row sums are taken in another order)."""
    if type(x) is PendingSum:  # a tensor-parallel partial: the all-reduce and the three steps in one kernel
        return x.add_norm2(residual, first, second)
    if (_SANDWICH and x.dim() == 2 and x.shape[0] <= SANDWICH_MAX_ROWS and use_flashinfer(x) and has_triton()
            and x.dtype == residual.dtype):
        from simpleloop.kernels.triton_ops import rms_add_rms

        if x.stride(-1) != 1:
            x = x.contiguous()
        if residual.stride(-1) != 1:
            residual = residual.contiguous()
        return rms_add_rms(x, residual, first.weight, first.eps, second.weight, second.eps)
    return second(first(x), residual)


# Decode-size SiLU x mul on sm_100 and sm_90 runs the Triton kernel that issues FlashInfer's instructions
# (``kernels/triton_ops.silu_and_mul``: bit-identical, every bf16 gate checked) up to this many
# rows, where FlashInfer's row-split launch is slower (B200, back to back in a graph: 64 x 10752
# outputs 1.55 against 1.86 us, 64 x 27648 2.17 against 2.48), and above 64 rows on sm_100 only
# (SILU_TRITON_WIDE_ARCHS: measured there) up to SILU_TRITON_MAX_OUTPUTS outputs: round 15
# (internal sweep), every benchmarked model's width (1152 to 27648) at
# 72 to 256 rows, Triton 0.59-0.98 of FlashInfer's time (128 x 13824 2.22 against 2.86 us, 256 x 13824
# 4.00 against 4.35, 256 x 6912 2.20 against 2.86) up to 160 x 27648 (4.73 against 5.07); from
# 192 x 27648 FlashInfer's is faster (5.62 against 5.22). Decode, alternating twice: IQuest-40B TP=2
# batch 128 / 256 +0.5 / +0.7%, +0.9 / +0.4% over the round's GEMM table;
# Nanbeige4.2-3B batch 128 / 256 +1.0 / +0.8%, IQuest-40B batch 128 +0.8%.
SILU_TRITON_MAX_ROWS = int(os.environ.get("SIMPLELOOP_SILU_TRITON_ROWS", "256"))
SILU_TRITON_MAX_OUTPUTS = 160 * 27648
SILU_TRITON_ARCHS = (9, 10)  # compute capability majors (up to 64 rows)
SILU_TRITON_WIDE_ARCHS = (10,)  # ... and those that run it above 64 rows too


def norm_ready(ready: bool) -> dict:
    """``RMSNorm`` keyword arguments for a caller's ``residual_ready``: none when False, so that a wrapped norm
    (training's fused norm, ``train/fused.py``) sees the call it always saw."""
    return {"residual_ready": True} if ready else {}


@functools.cache
def _embed_rows_max() -> int:
    from simpleloop.kernels.triton_ops import EMBED_ROWS_MAX

    return EMBED_ROWS_MAX


@functools.cache
def _silu_triton_arch(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] in SILU_TRITON_ARCHS


@functools.cache
def _silu_triton_wide(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] in SILU_TRITON_WIDE_ARCHS


class SiluAndMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if use_flashinfer(x):
            if (x.dim() == 2 and x.shape[0] <= SILU_TRITON_MAX_ROWS and x.dtype == torch.bfloat16 and has_triton()
                    and _silu_triton_arch(x.device.index or 0)
                    and (x.shape[0] <= 64 or (x.shape[0] * (x.shape[1] // 2) <= SILU_TRITON_MAX_OUTPUTS
                                              and _silu_triton_wide(x.device.index or 0)))):
                from simpleloop.kernels.triton_ops import silu_and_mul as triton_silu_and_mul

                return triton_silu_and_mul(x.contiguous())
            from flashinfer.activation import silu_and_mul

            return silu_and_mul(x.contiguous())
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


class VocabEmbedding(nn.Module):
    """Replicated token embedding (vocab-parallel sharding is a TODO for TP > 1)."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))
        self.weight.weight_loader = default_weight_loader  # type: ignore[attr-defined]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (input_ids.dim() == 1 and input_ids.is_cuda and input_ids.numel() <= _embed_rows_max() and use_triton(input_ids)
                and self.weight.stride(-1) == 1):
            from simpleloop.kernels.triton_ops import embed_rows

            return embed_rows(input_ids, self.weight)  # (decode sizes: PyTorch's small-index kernel is slow)
        return F.embedding(input_ids, self.weight)


class LMHead(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))
        self.weight.weight_loader = default_weight_loader  # type: ignore[attr-defined]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return linear(hidden, self.weight)
