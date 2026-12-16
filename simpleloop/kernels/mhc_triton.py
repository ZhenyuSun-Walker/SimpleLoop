"""Triton kernels of SenseNova-Loop's two-stream mHC (``models/sensenova_loop.py``: ``MHCRouter``, ``mhc_merge``).

One program per token; the reference's rounding points are kept (the routing in float32, the branch, the mixed
streams, the write and their sum each rounded to the streams' dtype):

* ``_route_kernel``: logits = W . rms_normalise(R) + b over the flattened streams (float32), the read weights
  sigmoid(l[0:2]), write weights 2 sigmoid(l[2:4]) and the 2 x 2 mixing matrix (log-space Sinkhorn, the vendor's
  iterations), the branch pre . R, and the sublayer's input norm of the branch (zero-centred RMSNorm, ``1 + w``),
  so the mixer's input comes out of one launch. Batches of up to ``SPLIT_MAX_TOKENS`` (decode steps) split the
  logits' columns over programs instead (``_route_part_kernel``; partial sums added in a fixed order by
  ``_route_finish_kernel``, which does the rest): one program per token reading the whole 256 KiB router took
  about 20 us per call at decode sizes, 96 calls a step.
* ``_merge_kernel``: R <- mix . R + post x y.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def supported(r: torch.Tensor, streams: int) -> bool:
    return r.is_cuda and streams == 2


@triton.jit
def _lse2(a, b):
    m = tl.maximum(a, b)
    return m + tl.log(tl.exp(a - m) + tl.exp(b - m))


@triton.jit
def _pick(v, rl, k):
    return tl.sum(tl.where(rl == k, v, 0.0), 0)


@triton.jit
def _route_tail(logits, rl, base, nw, x_out, post, mix, t, eps, D: tl.constexpr, BD: tl.constexpr,
                ITERS: tl.constexpr):
    """From the router's 8 logits (entries of ``logits`` at ``rl`` 0..7): post, mix, and the sublayer's input. With
    BD >= D the streams are loaded once, before the Sinkhorn iterations (their latency hidden behind them)."""
    if BD >= D:
        cols = tl.arange(0, BD)
        cm = cols < D
        r0 = tl.load(base + cols, mask=cm, other=0.0).to(tl.float32)
        r1 = tl.load(base + D + cols, mask=cm, other=0.0).to(tl.float32)
        g = 1.0 + tl.load(nw + cols, mask=cm, other=0.0).to(tl.float32)
    p0 = tl.sigmoid(_pick(logits, rl, 0))
    p1 = tl.sigmoid(_pick(logits, rl, 1))
    tl.store(post + t * 2, 2.0 * tl.sigmoid(_pick(logits, rl, 2)))
    tl.store(post + t * 2 + 1, 2.0 * tl.sigmoid(_pick(logits, rl, 3)))
    m00 = _pick(logits, rl, 4)
    m01 = _pick(logits, rl, 5)
    m10 = _pick(logits, rl, 6)
    m11 = _pick(logits, rl, 7)
    for _ in tl.static_range(ITERS):
        a = _lse2(m00, m01)
        m00 -= a
        m01 -= a
        a = _lse2(m10, m11)
        m10 -= a
        m11 -= a
        a = _lse2(m00, m10)
        m00 -= a
        m10 -= a
        a = _lse2(m01, m11)
        m01 -= a
        m11 -= a
    tl.store(mix + t * 4, tl.exp(m00))
    tl.store(mix + t * 4 + 1, tl.exp(m01))
    tl.store(mix + t * 4 + 2, tl.exp(m10))
    tl.store(mix + t * 4 + 3, tl.exp(m11))
    DT = x_out.dtype.element_ty
    q0 = p0.to(DT).to(tl.float32)  # (the reference: pre.to(dtype) @ R)
    q1 = p1.to(DT).to(tl.float32)
    if BD >= D:
        br = (q0 * r0 + q1 * r1).to(DT).to(tl.float32)
        inv_b = tl.rsqrt(tl.sum(br * br, 0) / D + eps)
        tl.store(x_out + t * D + cols, (br * inv_b * g).to(DT), mask=cm)
    else:
        _branch_loop(base, nw, x_out, t, q0, q1, eps, D, BD, DT)


@triton.jit
def _branch_loop(base, nw, x_out, t, q0, q1, eps, D: tl.constexpr, BD: tl.constexpr, DT: tl.constexpr):
    """The sublayer's input for wide streams, in column blocks (two passes)."""
    sb = tl.zeros([BD], dtype=tl.float32)
    for d0 in range(0, D, BD):  # the branch's sum of squares (its values recomputed below: no read-back)
        cols = d0 + tl.arange(0, BD)
        cm = cols < D
        br = (q0 * tl.load(base + cols, mask=cm, other=0.0).to(tl.float32)
              + q1 * tl.load(base + D + cols, mask=cm, other=0.0).to(tl.float32)).to(DT).to(tl.float32)
        sb += br * br
    inv_b = tl.rsqrt(tl.sum(sb, 0) / D + eps)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        cm = cols < D
        br = (q0 * tl.load(base + cols, mask=cm, other=0.0).to(tl.float32)
              + q1 * tl.load(base + D + cols, mask=cm, other=0.0).to(tl.float32)).to(DT).to(tl.float32)
        g = 1.0 + tl.load(nw + cols, mask=cm, other=0.0).to(tl.float32)
        tl.store(x_out + t * D + cols, (br * inv_b * g).to(DT), mask=cm)


@triton.jit
def _route_kernel(r, w, b, nw, x_out, post, mix, eps,
                  D: tl.constexpr, BD: tl.constexpr, BF: tl.constexpr, ITERS: tl.constexpr):
    """One program per token (large batches)."""
    t = tl.program_id(0).to(tl.int64)
    base = r + t * 2 * D
    rl = tl.arange(0, 8)
    acc = tl.zeros([8], dtype=tl.float32)
    ss = tl.zeros([BD], dtype=tl.float32)
    for d0 in range(0, 2 * D, BD):  # the flattened streams [2 * D]
        cols = d0 + tl.arange(0, BD)
        cm = cols < 2 * D
        x = tl.load(base + cols, mask=cm, other=0.0).to(tl.float32)
        ss += x * x
        wt = tl.load(w + rl[:, None] * (2 * D) + cols[None, :], mask=cm[None, :], other=0.0)
        acc += tl.sum(wt * x[None, :], 1)
    inv = tl.rsqrt(tl.sum(ss, 0) / (2 * D) + 1e-6)
    logits = acc * inv + tl.load(b + rl)
    _route_tail(logits, rl, base, nw, x_out, post, mix, t, eps, D, BF, ITERS)


@triton.jit
def _route_part_kernel(r, w, part, D: tl.constexpr, BK: tl.constexpr, SP: tl.constexpr):
    """Small batches, split over the flattened streams: program (token, s) sums its BK columns' 8 products and
    squares into part[token, s]."""
    t = tl.program_id(0).to(tl.int64)
    sidx = tl.program_id(1)
    cols = sidx * BK + tl.arange(0, BK)
    cm = cols < 2 * D
    x = tl.load(r + t * 2 * D + cols, mask=cm, other=0.0).to(tl.float32)
    rl = tl.arange(0, 16)
    wt = tl.load(w + rl[:, None] * (2 * D) + cols[None, :], mask=(rl[:, None] < 8) & cm[None, :], other=0.0)
    acc = tl.sum(wt * x[None, :], 1) + tl.where(rl == 8, tl.sum(x * x, 0), 0.0)
    tl.store(part + (t * SP + sidx) * 16 + rl, acc)


@triton.jit
def _route_finish_kernel(r, b, nw, part, x_out, post, mix, eps, S,
                         D: tl.constexpr, BF: tl.constexpr, SP: tl.constexpr, ITERS: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    rs = tl.arange(0, SP)
    rl = tl.arange(0, 16)
    tot = tl.sum(tl.load(part + (t * SP + rs[:, None]) * 16 + rl[None, :], mask=rs[:, None] < S, other=0.0), 0)
    inv = tl.rsqrt(_pick(tot, rl, 8) / (2 * D) + 1e-6)
    logits = tot * inv + tl.load(b + rl, mask=rl < 8, other=0.0)
    _route_tail(logits, rl, r + t * 2 * D, nw, x_out, post, mix, t, eps, D, BF, ITERS)


@triton.jit
def _merge_kernel(r, y, post, mix, out, D: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    cm = cols < D
    DT = out.dtype.element_ty
    x0 = tl.load(r + t * 2 * D + cols, mask=cm, other=0.0).to(tl.float32)
    x1 = tl.load(r + t * 2 * D + D + cols, mask=cm, other=0.0).to(tl.float32)
    yv = tl.load(y + t * D + cols, mask=cm, other=0.0).to(tl.float32)
    for i in tl.static_range(2):
        a = tl.load(mix + t * 4 + 2 * i).to(DT).to(tl.float32)
        c = tl.load(mix + t * 4 + 2 * i + 1).to(DT).to(tl.float32)
        mixed = (a * x0 + c * x1).to(DT).to(tl.float32)
        upd = (tl.load(post + t * 2 + i).to(DT).to(tl.float32) * yv).to(DT).to(tl.float32)
        tl.store(out + t * 2 * D + i * D + cols, (mixed + upd).to(DT), mask=cm)


# batches of up to this many tokens split the router's 2D-column dot over programs of SPLIT_COLS columns (B200, D
# 4096, in graphs: 9.3 against 12.5 us at 1 token, even at 64, slower beyond); streams up to FULL_WIDTH wide are
# read once in the tail
SPLIT_MAX_TOKENS = 64
SPLIT_COLS = 512
FULL_WIDTH = 8192


def route(r: torch.Tensor, router, norm, split: bool | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(norm(pre . R) [T, D], post [T, 2], mix [T, 2, 2]) of streams ``r`` [T, 2, D] (contiguous)."""
    t, s, d = r.shape
    x = torch.empty((t, d), dtype=r.dtype, device=r.device)
    post = torch.empty((t, s), dtype=torch.float32, device=r.device)
    mix = torch.empty((t, s, s), dtype=torch.float32, device=r.device)
    bd = min(1024, triton.next_power_of_2(d))
    bf = triton.next_power_of_2(d) if d <= FULL_WIDTH else bd
    if t and (t <= SPLIT_MAX_TOKENS if split is None else split):
        n = triton.cdiv(2 * d, SPLIT_COLS)
        sp = triton.next_power_of_2(n)
        part = torch.empty((t, sp, 16), dtype=torch.float32, device=r.device)
        _route_part_kernel[(t, n)](r, router.weight, part, D=d, BK=SPLIT_COLS, SP=sp, num_warps=4)
        _route_finish_kernel[(t,)](r, router.bias, norm.weight, part, x, post, mix, norm.eps, n,
                                   D=d, BF=bf, SP=sp, ITERS=router.iterations, num_warps=4 if d <= 4096 else 8)
    elif t:
        _route_kernel[(t,)](r, router.weight, router.bias, norm.weight, x, post, mix, norm.eps,
                            D=d, BD=bd, BF=bf, ITERS=router.iterations, num_warps=4 if d <= 4096 else 8)
    return x, post, mix


def merge(r: torch.Tensor, y: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    t, s, d = r.shape
    out = torch.empty_like(r)
    if t:
        bd = min(1024, triton.next_power_of_2(d))
        _merge_kernel[(t, triton.cdiv(d, bd))](r, y.contiguous(), post, mix, out, D=d, BD=bd, num_warps=4)
    return out
