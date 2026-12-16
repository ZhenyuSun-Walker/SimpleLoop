"""The last layer of a prefill forward on the rows the LM head reads.

A prefill forward needs the LM head on one row per request (its last token), but the last layer of the last loop
pass computes its output projection, MLP and residual for every token: nothing else reads those rows (their K/V
were written by that layer's attention, which still runs over every token). In a model that supports it
(``LoopCausalLM.prunes_final_layer``), such a forward runs that layer's o_proj, post-attention norm, MLP, the
residual and the final norm on the kept rows only: Nanbeige4.2-3B (two passes of 22 layers) skips ~1.9% of its
prefill GEMM work, IQuest-40B (two of 80) ~0.6%. Dory (attention and MLP blocks as layers of their own) prunes its
output section's last attention block after the attention (output gate, o_proj, residual) and the MLP blocks after
it: Dory-4B ~1.5% of its GEMM work.

Bits: the kept rows' products run the tiled cuBLASLt algorithm without split K that the heuristic picks for a
prefill-sized product (``rows_product``, ``kernels/cublaslt.py``), which gives every row the bits of cuBLAS's
product over the whole forward as long as that one does not split K either (for one row the heuristic itself would
pick a GEMV-like algorithm with another summation order); the norms and the
activation run FlashInfer's kernels as the full forward does, whose per-row results do not depend on the row count
(Dory: its Triton row kernels, one program per row).
``check`` tests all of it for the model's shapes on this GPU (random operands, forwards of ``MIN_TOKENS`` and
``CHECK_TOKENS`` tokens) when the engine starts; the engine prunes only if every comparison is bit-equal, and only
forwards of at least ``MIN_TOKENS`` tokens (prefill-sized products, where cuBLAS's kernels do not split K; fewer
rows could take a split-K kernel in the full product). ``SIMPLELOOP_PRUNE_FINAL=0`` turns it off.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SIMPLELOOP_PRUNE_FINAL", "1") == "1"
MIN_TOKENS = int(os.environ.get("SIMPLELOOP_PRUNE_MIN_TOKENS", "2048"))
# The pruned layer's attention on the kept rows' queries alone (the trtllm backend's ``forward_kept``; elsewhere it
# attends for every row and keeps those rows): checked at start-up (``ModelRunner._check_prune_attention``).
ATTENTION = os.environ.get("SIMPLELOOP_PRUNE_ATTN", "1") == "1"
CHECK_TOKENS = (MIN_TOKENS, 8192, 16384)  # forward sizes the check compares at (the default chunks: 8192, 16384)
KEPT = (1, 7, 40, 129)  # kept row counts the check compares (requests per forward)
# The kept rows' products run the algorithm cuBLASLt's heuristic picks without split K for this many rows (a tiled
# kernel, as cuBLAS runs for a prefill), whatever the kept row count: for one row the heuristic picks a GEMV-like
# algorithm (B200: id 13) that sums over K in another order (B200, Nanbeige's o_proj: other bits).
ROW_PLAN_M = 4096


def rows_product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, w)`` over a few rows of a prefill forward, with those rows' bits in a prefill-sized product:
    the tiled algorithm without split K that cuBLASLt picks for ``ROW_PLAN_M`` rows."""
    from simpleloop.kernels import cublaslt

    x = x.contiguous()
    cfg = cublaslt.plan(x.device.index or 0, ROW_PLAN_M, w.shape[0], w.shape[1]).config
    return cublaslt.linear(x, w, cfg)


def rows_linear(x: torch.Tensor, module) -> torch.Tensor:
    """``module`` (a linear layer of one rank) over a few rows: ``rows_product`` with its weight (and bias)."""
    out = rows_product(x, module.weight)
    return out if getattr(module, "bias", None) is None else out + module.bias


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """The activation of a prefill-sized forward (FlashInfer's kernel; ``SiluAndMul`` takes a Triton kernel for
    a few rows on B200, which a prefill forward does not)."""
    from flashinfer.activation import silu_and_mul as fi_silu_and_mul

    return fi_silu_and_mul(x.contiguous())


def _equal_rows(full: torch.Tensor, part: torch.Tensor, rows: torch.Tensor) -> bool:
    return bool(torch.equal(full.index_select(0, rows), part))


def check(shapes: list[tuple[int, int]], hidden: int | None, inter: int | None, eps: float, device: torch.device,
          tokens: tuple[int, ...] = CHECK_TOKENS, row_ops=()) -> tuple[bool, str]:
    """Whether a pruned final layer gives the full forward's bits on ``device``: for each (N, K) of ``shapes``
    (the layer's o_proj, gate_up and down weights) and each forward size of ``tokens``, a few rows' product without
    split K against those rows of ``F.linear`` over the whole forward; FlashInfer's fused add + RMSNorm and RMSNorm
    over hidden size ``hidden`` (None: none) and its SiLU-and-mul over ``inter`` on a few rows against the whole
    forward's; and each of ``row_ops`` (name, input widths, function of bf16 [rows, width] inputs returning a
    tensor: the model's own row kernels, ``LoopCausalLM.prune_row_ops``) the same way. Returns (ok, why not)."""
    from flashinfer.norm import fused_add_rmsnorm, rmsnorm

    gen = torch.Generator(device=device).manual_seed(1234)
    bf16 = torch.bfloat16
    try:
        for m in tokens:
            rows = torch.randperm(m, generator=gen, device=device)[:KEPT[-1]].sort().values
            for n, k in shapes:
                x = torch.randn(m, k, generator=gen, device=device, dtype=torch.float32).to(bf16)
                w = (torch.randn(n, k, generator=gen, device=device, dtype=torch.float32) * 0.02).to(bf16)
                full = F.linear(x, w)
                for r in KEPT:
                    part = rows_product(x.index_select(0, rows[:r]), w)
                    if not _equal_rows(full, part, rows[:r]):
                        return False, f"GEMM N={n} K={k}: {r} rows of a {m}-token product differ without split K"
                del x, w, full, part
            rows = rows[:7]
            for name, widths, fn in row_ops:
                xs = [torch.randn(m, w, generator=gen, device=device, dtype=torch.float32).to(bf16) for w in widths]
                if not _equal_rows(fn(*xs), fn(*[x.index_select(0, rows).contiguous() for x in xs]), rows):
                    return False, f"{name} rows differ"
                del xs
            if hidden is None:
                continue
            x = torch.randn(m, hidden, generator=gen, device=device, dtype=torch.float32).to(bf16)
            r = torch.randn(m, hidden, generator=gen, device=device, dtype=torch.float32).to(bf16)
            wn = (1 + 0.1 * torch.randn(hidden, generator=gen, device=device, dtype=torch.float32)).to(bf16)
            xs, rs = x.index_select(0, rows).contiguous(), r.index_select(0, rows).contiguous()
            if not _equal_rows(rmsnorm(x, wn, eps), rmsnorm(xs, wn, eps), rows):
                return False, "RMSNorm rows differ"
            fused_add_rmsnorm(x, r, wn, eps)
            fused_add_rmsnorm(xs, rs, wn, eps)
            if not (_equal_rows(x, xs, rows) and _equal_rows(r, rs, rows)):
                return False, "fused add + RMSNorm rows differ"
            del x, r, xs, rs
            if inter:
                g = torch.randn(m, 2 * inter, generator=gen, device=device, dtype=torch.float32).to(bf16)
                if not _equal_rows(silu_and_mul(g), silu_and_mul(g.index_select(0, rows)), rows):
                    return False, "SiLU-and-mul rows differ"
                del g
    except Exception as e:  # noqa: BLE001 - no pruning where anything is missing
        return False, f"{type(e).__name__}: {e}"
    finally:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return True, ""
