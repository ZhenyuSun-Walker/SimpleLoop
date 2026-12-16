"""Triton kernels of Inkling 2's vision tower (``models/inkling2_vision.py``): its elementwise
work, each fused into one pass over the rows, with the reference's roundings.

Rows are the tokens of the packed images: each image's CLS token, then its patches in the
encoder's order (cell by cell, row-major inside a cell). Every value between two kernels is bf16;
inside a kernel the arithmetic is fp32, rounded to bf16 where the reference rounds:

* ``patches``: raw uint8 pixels (outside the image: -1) -> ``2 * (bf16((v / 255 - mean) /
  clip_std) * std + mean) - 1`` (correctly rounded divisions, no FMA), features ordered (row,
  column, channel) inside a patch
* ``embed``: patch embedding + bf16(bilinear position) (CLS: class + its position embedding),
  rounded; ``ln_pre`` (the residual stream) and layer 0's ``ln_1``
* ``rope_``: the axial RoPE on the q and k thirds of the qkv rows, in place
* ``residual_``: ``h = bf16(h + bf16(update * gamma))`` in place, then the next LayerNorm

LayerNorm: fp32 mean, then the mean of squared deviations, ``w * (d * rstd) + b`` as one FMA. The
bilinear interpolation (``align_corners=False``, clamped to the grid) blends along x, then y, the
larger weight's term in an FMA. These are the release's roundings as vLLM's port writes them; the
PyTorch reference path (``models/inkling2_vision.py``) rounds at the same points.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

import torch


@triton.jit
def _bf16(x):
    # round to bf16 and back (in PTX: the compiler must not drop the round trip)
    r = tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1)
    return r.to(tl.float32)


@triton.jit
def _layer_norm(x, w_ptr, b_ptr, cols, mask, D: tl.constexpr, eps):
    mean = tl.sum(x, axis=0) / D
    d = tl.where(mask, x - mean, 0.0)
    rstd = libdevice.rsqrt(tl.sum(d * d, axis=0) / D + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    return tl.fma(w, d * rstd, b)


# ------------------------------------------------------------------- pixels
@triton.jit
def _patches_kernel(pix_ptr, meta_ptr, out_ptr, m0, m1, m2, c0, c1, c2, s0, s1, s2,
                    P: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    f = tl.arange(0, BLOCK)
    fmask = f < P * P * 3
    meta = meta_ptr + row * 5
    base = tl.load(meta)
    height = tl.load(meta + 1)
    width = tl.load(meta + 2)
    y = tl.load(meta + 3) + f // (P * 3)
    x = tl.load(meta + 4) + (f // 3) % P
    ch = f % 3
    inside = fmask & (y < height) & (x < width)
    v = tl.load(pix_ptr + base + (y * width + x) * 3 + ch, mask=inside, other=0).to(tl.float32)
    v = tl.where(inside, v, -1.0)
    mean = tl.where(ch == 0, m0, tl.where(ch == 1, m1, m2))
    cstd = tl.where(ch == 0, c0, tl.where(ch == 1, c1, c2))
    std = tl.where(ch == 0, s0, tl.where(ch == 1, s1, s2))
    v = tl.div_rn(v, tl.full([BLOCK], 255.0, tl.float32))
    v = tl.div_rn(v - mean, cstd)
    v = _bf16(v)
    v = v * std
    v = v + mean
    v = v * 2.0
    v = v - 1.0
    tl.store(out_ptr + row * (P * P * 3) + f, v.to(tl.bfloat16), mask=fmask)


def patches(pixels: torch.Tensor, meta: torch.Tensor, patch: int, mean, clip_std, std) -> torch.Tensor:
    """[N, patch * patch * 3] bf16 rows from the packed uint8 ``pixels``; ``meta`` int64 [N, 5]:
    (byte offset of the patch's image, its height, width, the patch's top row, left column)."""
    n = meta.shape[0]
    out = torch.empty((n, patch * patch * 3), dtype=torch.bfloat16, device=pixels.device)
    if n:
        _patches_kernel[(n,)](pixels, meta, out, *mean, *clip_std, *std, P=patch,
                              BLOCK=triton.next_power_of_2(patch * patch * 3), num_warps=4, enable_fp_fusion=False)
    return out


# --------------------------------------------------------------- embeddings
@triton.jit
def _coords(i, n, S: tl.constexpr):
    # bilinear, align_corners=False: the source coordinate of target cell i of n, clamped to the grid
    c = tl.div_rn(S * (i + 0.5), n) - 0.5
    c = tl.maximum(0.0, tl.minimum(c, S - 1.0))
    i0 = tl.floor(c).to(tl.int64)
    i1 = tl.minimum(i0 + 1, S - 1)
    w1 = c - i0.to(tl.float32)
    return i0, i1, 1.0 - w1, w1


@triton.jit
def _lerp(a, b, wa, wb):
    return tl.where(wa >= wb, tl.fma(a, wa, b * wb), tl.fma(b, wb, a * wa))


@triton.jit(do_not_specialize=["eps"])
def _embed_kernel(pe_ptr, meta_ptr, table_ptr, cls_ptr, clsp_ptr, pre_w, pre_b, ln_w, ln_b, hidden_ptr, normed_ptr,
                  eps, G: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    mask = cols < D
    meta = meta_ptr + row * 5
    prow = tl.load(meta)
    if prow < 0:  # a CLS token
        h = tl.load(cls_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        h += tl.load(clsp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        y = tl.load(meta + 1).to(tl.float32)
        x = tl.load(meta + 2).to(tl.float32)
        y0, y1, wy0, wy1 = _coords(y, tl.load(meta + 3).to(tl.float32), G)
        x0, x1, wx0, wx1 = _coords(x, tl.load(meta + 4).to(tl.float32), G)
        v00 = tl.load(table_ptr + (y0 * G + x0) * D + cols, mask=mask, other=0.0).to(tl.float32)
        v01 = tl.load(table_ptr + (y0 * G + x1) * D + cols, mask=mask, other=0.0).to(tl.float32)
        v10 = tl.load(table_ptr + (y1 * G + x0) * D + cols, mask=mask, other=0.0).to(tl.float32)
        v11 = tl.load(table_ptr + (y1 * G + x1) * D + cols, mask=mask, other=0.0).to(tl.float32)
        pos = _bf16(_lerp(_lerp(v00, v01, wx0, wx1), _lerp(v10, v11, wx0, wx1), wy0, wy1))
        h = tl.load(pe_ptr + prow * D + cols, mask=mask, other=0.0).to(tl.float32) + pos
    h = tl.where(mask, _bf16(h), 0.0)
    h = tl.where(mask, _bf16(_layer_norm(h, pre_w, pre_b, cols, mask, D, eps)), 0.0)
    tl.store(hidden_ptr + row * D + cols, h.to(tl.bfloat16), mask=mask)
    n = _layer_norm(h, ln_w, ln_b, cols, mask, D, eps)
    tl.store(normed_ptr + row * D + cols, n.to(tl.bfloat16), mask=mask)


def embed(pe: torch.Tensor, meta: torch.Tensor, table: torch.Tensor, grid: int, cls: torch.Tensor,
          cls_pos: torch.Tensor, ln_pre, ln_1) -> tuple[torch.Tensor, torch.Tensor]:
    """(hidden, ln_1(hidden)) of every token, hidden = ln_pre(embeddings); ``meta`` int32 [T, 5]:
    (patch row or -1 for a CLS token, patch row y, column x, the image's patch rows, columns)."""
    t, d = meta.shape[0], pe.shape[1]
    hidden = torch.empty((t, d), dtype=torch.bfloat16, device=pe.device)
    normed = torch.empty_like(hidden)
    _embed_kernel[(t,)](pe, meta, table, cls, cls_pos, ln_pre.weight, ln_pre.bias, ln_1.weight, ln_1.bias, hidden,
                        normed, ln_pre.eps, G=grid, D=d, BD=triton.next_power_of_2(d), num_warps=4,
                        enable_fp_fusion=False)
    return hidden, normed


# -------------------------------------------------------------------- rope
@triton.jit
def _rope_kernel(qkv_ptr, pos_ptr, freq_ptr, stride, H: tl.constexpr, DH: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BH + tl.arange(0, BH)[:, None]
    pair = tl.arange(0, DH // 2)[None, :]
    mask = (heads < H) & (pair < DH // 2)
    quarter = DH // 4
    f = tl.load(freq_ptr + pair % quarter)
    p = tl.where(pair < quarter, tl.load(pos_ptr + 2 * t), tl.load(pos_ptr + 2 * t + 1)).to(tl.float32)
    ang = p * f
    c = libdevice.cos(ang)
    s = libdevice.sin(ang)
    for part in tl.static_range(2):  # q, then k
        ptr = qkv_ptr + t * stride + part * H * DH + heads * DH + 2 * pair
        e = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(ptr + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr, tl.fma(e, c, -(o * s)).to(tl.bfloat16), mask=mask)
        tl.store(ptr + 1, tl.fma(o, c, e * s).to(tl.bfloat16), mask=mask)


def rope_(qkv: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, heads: int) -> None:
    """In place on the q and k thirds of ``qkv`` [T, 3 H Dh]: pairs (2i, 2i + 1) rotate by
    ``pos[:, 0] * inv_freq[i]`` (i < Dh / 4) or ``pos[:, 1] * inv_freq[i - Dh / 4]``."""
    t, w = qkv.shape
    dh = w // (3 * heads)
    bh = min(4, triton.next_power_of_2(heads))
    _rope_kernel[(t, triton.cdiv(heads, bh))](qkv, pos, inv_freq, qkv.stride(0), H=heads, DH=dh, BH=bh, num_warps=4,
                                              enable_fp_fusion=False)


# ----------------------------------------------------------------- residual
@triton.jit(do_not_specialize=["eps"])
def _residual_kernel(h_ptr, u_ptr, g_ptr, w_ptr, b_ptr, out_ptr, eps, D: tl.constexpr, BD: tl.constexpr,
                     NORM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    mask = cols < D
    u = tl.load(u_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.where(mask, _bf16(h + _bf16(u * g)), 0.0)
    tl.store(h_ptr + row * D + cols, h.to(tl.bfloat16), mask=mask)
    if NORM:
        tl.store(out_ptr + row * D + cols, _layer_norm(h, w_ptr, b_ptr, cols, mask, D, eps).to(tl.bfloat16), mask=mask)


def residual_(hidden: torch.Tensor, update: torch.Tensor, gamma: torch.Tensor, norm=None) -> torch.Tensor | None:
    """``hidden = bf16(hidden + bf16(update * gamma))`` in place; returns ``norm(hidden)`` (or None)."""
    t, d = hidden.shape
    out = torch.empty_like(hidden) if norm is not None else None
    _residual_kernel[(t,)](hidden, update, gamma, norm.weight if norm is not None else gamma,
                           norm.bias if norm is not None else gamma, out if out is not None else hidden,
                           norm.eps if norm is not None else 0.0, D=d, BD=triton.next_power_of_2(d),
                           NORM=norm is not None, num_warps=4, enable_fp_fusion=False)
    return out
