"""The LFlash drafter's attention over the token-slot KV pool (``speculative/lflash.py``).

The ``BLOCK`` queries of a drafted block attend to their request's prefix KV, read
through ``req_to_token`` from the target's slot buffers, and to all ``BLOCK`` keys of the
block itself (no causal mask inside the block). Positions below ``committed`` come from
the memory loop's buffers, the rest of the prefix (a window the first loop kept) from
loop 1's. Everything that changes between calls (rows, lengths) is read from device
memory, so one captured CUDA graph serves every prefix length.

Numerics as the reference's kernel: bf16 q.k products summed in fp32, online softmax,
weights rounded to the value dtype before the p.v product, fp32 accumulation. The prefix
is cut into ``SPLITS`` equal ranges handled by separate programs and merged by their
log-sum-exp; the split of range 0 also takes the block's own keys, so each key enters the
softmax once.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

TILE = 64


@triton.jit
def _accumulate(q, key, value, valid, m, den, acc, SCALE: tl.constexpr, IEEE: tl.constexpr):
    """IEEE: fp32 operands multiplied as fp32 (Triton's default for them is TF32)."""
    if IEEE:
        score = tl.dot(q, tl.trans(key), input_precision="ieee") * SCALE
    else:
        score = tl.dot(q, tl.trans(key)) * SCALE
    score = tl.where(valid[None, :], score, float("-inf"))
    new_m = tl.maximum(m, tl.max(score, 1))
    safe = tl.where(new_m == float("-inf"), 0.0, new_m)
    alpha = tl.exp(m - safe)
    p = tl.exp(score - safe[:, None])
    if IEEE:
        acc = acc * alpha[:, None] + tl.dot(p.to(value.dtype), value, input_precision="ieee")
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(value.dtype), value)
    den = den * alpha + tl.sum(p, 1)
    return new_m, den, acc


@triton.jit
def _block_attn_kernel(
    Q, LK, LV, MK, MV, SK, SV, Table, Rows, Committed, Prefix, Part, Lse, Out,
    stride_q, stride_lk, stride_lv, stride_mk, stride_mv, stride_sk, stride_sv, stride_tab, stride_out,
    H: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, T: tl.constexpr,
    SPLITS: tl.constexpr, SCALE: tl.constexpr, SHALLOW: tl.constexpr, IEEE: tl.constexpr,
):
    """Program (block * H + head, split): the block's queries of one head over one range of
    the prefix (and, for split 0, over the block's own keys)."""
    pid = tl.program_id(0)
    split = tl.program_id(1)
    blk = pid // H
    head = pid % H
    kvh = head // GROUP
    row = tl.load(Rows + blk)
    prefix = tl.load(Prefix + blk)
    r = tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    c = tl.arange(0, T)
    tok = (blk * BLOCK + r).to(tl.int64)
    q = tl.load(Q + tok[:, None] * stride_q + head * D + d[None, :])
    m = tl.full((BLOCK,), float("-inf"), tl.float32)
    den = tl.zeros((BLOCK,), tl.float32)
    acc = tl.zeros((BLOCK, D), tl.float32)
    chunk = tl.cdiv(tl.cdiv(prefix, SPLITS), T) * T  # whole tiles per split
    lo = split * chunk
    hi = tl.minimum(prefix, lo + chunk)
    for t0 in range(lo, hi, T):
        idx = t0 + c
        valid = idx < hi
        slot = tl.load(Table + row * stride_tab + idx, mask=valid, other=0)
        if SHALLOW:
            committed = tl.load(Committed + blk)
            deep = valid & (idx < committed)
            late = valid & (idx >= committed)
            key = tl.load(MK + slot[:, None] * stride_mk + kvh * D + d[None, :], mask=deep[:, None], other=0.0) \
                + tl.load(SK + slot[:, None] * stride_sk + kvh * D + d[None, :], mask=late[:, None], other=0.0)
            value = tl.load(MV + slot[:, None] * stride_mv + kvh * D + d[None, :], mask=deep[:, None], other=0.0) \
                + tl.load(SV + slot[:, None] * stride_sv + kvh * D + d[None, :], mask=late[:, None], other=0.0)
        else:
            key = tl.load(MK + slot[:, None] * stride_mk + kvh * D + d[None, :], mask=valid[:, None], other=0.0)
            value = tl.load(MV + slot[:, None] * stride_mv + kvh * D + d[None, :], mask=valid[:, None], other=0.0)
        m, den, acc = _accumulate(q, key, value, valid, m, den, acc, SCALE, IEEE)
    if split == 0:  # the block's own keys, every one of them
        own = c < BLOCK
        ltok = (blk * BLOCK + c).to(tl.int64)
        key = tl.load(LK + ltok[:, None] * stride_lk + kvh * D + d[None, :], mask=own[:, None], other=0.0)
        value = tl.load(LV + ltok[:, None] * stride_lv + kvh * D + d[None, :], mask=own[:, None], other=0.0)
        m, den, acc = _accumulate(q, key, value, own, m, den, acc, SCALE, IEEE)
    res = acc / tl.maximum(den[:, None], 1e-30)
    if SPLITS == 1:
        tl.store(Out + tok[:, None] * stride_out + head * D + d[None, :], res.to(Out.dtype.element_ty))
    else:
        base = (split * tl.num_programs(0) + pid) * BLOCK
        tl.store(Part + (base + r)[:, None] * D + d[None, :], res)
        tl.store(Lse + base + r, tl.where(den > 0, m + tl.log(den), float("-inf")))


@triton.jit
def _merge_kernel(Part, Lse, Out, stride_out, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                  SPLITS: tl.constexpr):
    """Program (block * H + head, row): one query's partial results weighted by exp(lse)."""
    pid = tl.program_id(0)
    row = tl.program_id(1)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    base = (s * tl.num_programs(0) + pid) * BLOCK + row
    lse = tl.load(Lse + base)
    w = tl.exp(lse - tl.max(lse, 0))
    part = tl.load(Part + base[:, None] * D + d[None, :])
    merged = tl.sum(part * w[:, None], 0) / tl.sum(w, 0)
    tok = ((pid // H) * BLOCK + row).to(tl.int64)
    tl.store(Out + tok * stride_out + (pid % H) * D + d, merged.to(Out.dtype.element_ty))


def splits_for(max_prefix: int, blocks: int = 1) -> int:
    """Programs per (block, head) over the prefix: 1, 4 or 16.

    A program walks its range a tile of keys at a time (3.8 us per tile on B200), so a lone
    block is latency-bound and wants its prefix on many programs, while 16 blocks x 16 heads
    fill the GPU by themselves and a split only adds programs and the merge. B200, Ouro-2.6B,
    ms per drafter pass with 1 / 4 / 16 splits: one block behind 200 keys 2.66 /
    2.34 / 2.38, 800 keys 4.31 / 2.97 / 2.42, 3000 keys 10.65 / 4.69 / 2.91; 4 blocks 3.19 /
    2.85 / 2.95, 4.95 / 3.54 / 3.19, 11.30 / 5.07 / 4.39; 16 blocks 3.59 / 3.71 / 4.45, 5.43 /
    4.91 / 5.21, 11.86 / 10.35 / 9.42."""
    tiles = -(-max_prefix // TILE)
    if tiles <= 2:
        return 1
    if blocks <= 2:
        return 4 if tiles <= 3 else 16
    if blocks <= 8:
        return 4 if tiles <= 5 else 16
    return 1 if tiles <= 5 else 4 if tiles <= 32 else 16


def block_attention(q, k, v, mem, shallow, table, rows, committed, prefix, heads: int, kv_heads: int, block: int,
                    scale: float, splits: int, has_shallow: bool) -> torch.Tensor:
    """q [n * block, heads * D], k / v [n * block, kv_heads * D] (rotated; unit stride over the
    last dimension); ``mem`` / ``shallow``: (K, V) slot buffers [rows, kv_heads, D]; ``table``:
    ``req_to_token``; ``rows`` / ``committed`` / ``prefix``: int64 [n] on the device. Returns
    [n * block, heads * D] in q's dtype. ``splits`` and ``has_shallow`` select the compiled
    variant; lengths are read at run time."""
    n = rows.shape[0]
    d = q.shape[1] // heads
    assert block <= TILE and block >= 16 and q.stride(1) == 1 and k.stride(1) == 1 and v.stride(1) == 1
    out = torch.empty(n * block, heads * d, dtype=q.dtype, device=q.device)
    if splits > 1:
        part = torch.empty(splits * n * heads * block * d, dtype=torch.float32, device=q.device)
        lse = torch.empty(splits * n * heads * block, dtype=torch.float32, device=q.device)
    else:
        part = lse = out
    (mk, mv), (sk, sv) = mem, shallow
    _block_attn_kernel[(n * heads, splits)](
        q, k, v, mk, mv, sk, sv, table, rows, committed, prefix, part, lse, out,
        q.stride(0), k.stride(0), v.stride(0), mk.stride(0), mv.stride(0), sk.stride(0), sv.stride(0),
        table.stride(0), out.stride(0),
        H=heads, GROUP=heads // kv_heads, D=d, BLOCK=block, T=TILE, SPLITS=splits, SCALE=float(scale),
        SHALLOW=has_shallow, IEEE=q.dtype == torch.float32, num_warps=4, num_stages=2,
    )
    if splits > 1:
        _merge_kernel[(n * heads, block)](part, lse, out, out.stride(0), H=heads, D=d, BLOCK=block, SPLITS=splits,
                                          num_warps=4)
    return out
