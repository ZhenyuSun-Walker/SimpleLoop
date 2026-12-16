"""Fused MoE (vLLM/SGLang ``fused_moe`` design, compact): the (token, k) assignments are
sorted by expert and padded per expert to ``BLOCK_M``; each GEMM program handles one
block of one expert, so every selected expert's weights are read once per block.

Alignment uses only device ops (sort, scatter_add, cumsum, searchsorted) and padded
upper bounds, so the whole MoE runs without host syncs (CUDA-graph capturable).
"""

from __future__ import annotations

from typing import Callable

import torch
import triton
import triton.language as tl


def moe_align(ids: torch.Tensor, block_m: int, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ids [T, K] -> (sorted_ids [P] assignment index t*K+k or T*K for padding,
    expert_ids [P / block_m], num_experts for blocks past the last expert)."""
    flat = ids.reshape(-1)
    tk = flat.numel()
    dev = flat.device
    counts = torch.zeros(num_experts, dtype=torch.int64, device=dev).scatter_add_(
        0, flat.long(), torch.ones_like(flat, dtype=torch.int64)
    )
    padded = (counts + block_m - 1) // block_m * block_m
    pad_end = torch.cumsum(padded, 0)
    order = torch.argsort(flat, stable=True)
    sorted_e = flat[order].long()
    first = torch.cumsum(counts, 0) - counts
    pos = (pad_end - padded)[sorted_e] + torch.arange(tk, device=dev) - first[sorted_e]
    cap = triton.cdiv(tk + num_experts * (block_m - 1), block_m) * block_m
    sorted_ids = torch.full((cap,), tk, dtype=torch.int32, device=dev)
    sorted_ids[pos] = order.to(torch.int32)
    block_start = torch.arange(0, cap, block_m, device=dev)
    expert_ids = torch.searchsorted(pad_end, block_start, right=True).to(torch.int32)
    return sorted_ids, expert_ids


@triton.jit
def _moe_gemm(
    A, B, C, SortedIds, ExpertIds, TopkW,
    N, K, num_valid, num_experts,
    stride_am, stride_be, stride_bn, stride_bk, stride_cm,
    TOP_K: tl.constexpr, A_BY_TOKEN: tl.constexpr, MUL_W: tl.constexpr, IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(ExpertIds + pid_m)
    if e >= num_experts:
        return
    ids = tl.load(SortedIds + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
    mask_m = ids < num_valid
    rows = ids // TOP_K if A_BY_TOKEN else ids
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptr = A + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    b_ptr = B + e.to(tl.int64) * stride_be + offs_n[None, :].to(tl.int64) * stride_bn + offs_k[:, None] * stride_bk
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        km = (k0 + offs_k) < K
        a = tl.load(a_ptr, mask=mask_m[:, None] & km[None, :], other=0.0)
        b = tl.load(b_ptr, mask=km[:, None] & mask_n[None, :], other=0.0)
        if IEEE:  # fp32 inputs: no tf32 rounding
            acc += tl.dot(a, b, input_precision="ieee")
        else:
            acc += tl.dot(a, b)
        a_ptr += BLOCK_K
        b_ptr += BLOCK_K * stride_bk
    if MUL_W:
        # round like the reference (bf16 GEMM output, then times the fp32 weight)
        w = tl.load(TopkW + ids, mask=mask_m, other=0.0)
        acc = acc.to(A.dtype.element_ty).to(tl.float32) * w[:, None]
    tl.store(C + ids[:, None].to(tl.int64) * stride_cm + offs_n[None, :], acc.to(C.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


def _gemm(a, b, c, sorted_ids, expert_ids, topk_w, num_valid, top_k, a_by_token, mul_w, block_m):
    n, k = b.shape[1], b.shape[2]
    block_n, block_k = (64, 64) if block_m <= 16 else (128, 64)
    grid = (expert_ids.numel(), triton.cdiv(n, block_n))
    _moe_gemm[grid](
        a, b, c, sorted_ids, expert_ids, topk_w, n, k, num_valid, b.shape[0],
        a.stride(0), b.stride(0), b.stride(1), b.stride(2), c.stride(0),
        TOP_K=top_k, A_BY_TOKEN=a_by_token, MUL_W=mul_w, IEEE=a.dtype == torch.float32,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=4, num_stages=3,
    )


def fused_experts(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    act: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Same contract as ``layers.moe.experts_reference``."""
    t, top_k = ids.shape
    tk = t * top_k
    block_m = 16 if tk <= 1024 else 64
    sorted_ids, expert_ids = moe_align(ids, block_m, w13.shape[0])
    gate_up = torch.empty(tk, w13.shape[1], dtype=x.dtype, device=x.device)
    _gemm(x, w13, gate_up, sorted_ids, expert_ids, weights, tk, top_k, True, False, block_m)
    h = act(gate_up).contiguous()
    down = torch.empty(tk, w2.shape[1], dtype=torch.float32, device=x.device)
    w = weights.reshape(-1).float().contiguous()
    _gemm(h, w2, down, sorted_ids, expert_ids, w, tk, top_k, False, True, block_m)
    return down.view(t, top_k, -1).sum(1).to(x.dtype)
