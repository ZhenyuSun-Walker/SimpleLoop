"""Triton kernels of the Gated DeltaNet layer (``layers/gated_delta.py``), with its state in per-position state rows.

Pointer loads only (Triton 3.9 has no block pointers, so flash-linear-attention's kernels do not run here); no
atomics, so every launch is deterministic. Every per-request quantity comes from per-token device tensors
(positions, the token's request row, its index among its request's tokens in the forward,
``ForwardBatch.extend_offsets``, its output state row), so the kernels replay inside CUDA graphs (decode, prefill,
mixed and chunk graphs write those buffers before each replay).

* ``_conv_kernel``: the causal depthwise conv + SiLU over qkv for each token, from the forward's own inputs and, for
  lags before the request's first token here, the conv window of the row before it; writes the window of every
  token whose row is kept.
* ``_recurrent_kernel``: the gated delta rule token by token, one program per (request, value head, value block)
  started at the request's first token (offset 0), carrying the state in registers; float32 state read from the row
  before the request's first token, written after every token whose row is kept.
* ``_gated_norm_kernel``: RMSNorm of the rule's output per head, gated by silu(z) (HF ``Qwen3_5RMSNormGated``).

Extend forwards take the chunked form of the rule (HF's ``torch_chunk_gated_delta_rule``, flash-linear-attention's
algorithm, chunks of ``CHUNK`` tokens counted from each request's first token here). Every intermediate is float32
(fla keeps w, u, h and v_new in bf16). The products q k^T and k k^T take the raw (model-dtype) q / k, exact products
summed in float32, scaled by the L2 norms afterwards; the other dots run at ``dot_precision``: three TF32 products
(about float32); with SIMPLELOOP_GDN_TF32=1, one TF32 product for bf16 / fp16 models (B200, 8192 tokens, 32 heads: 1.9
against 4.9 ms per visit, outputs within 3e-4 and states within 7e-4 of the three-product ones):

* ``chunk_meta``: once per forward, on the device (graph-safe; bounds from the token count and the batch size): the
  first token of every request (``seq_tok``) and of every chunk (``chunk_tok``), each token's request and chunk.
* ``_prep_kernel`` per (chunk, value head): cumulative log decay ``gc``; A = strictly lower (beta k k^T exp(gc_i -
  gc_j)); T = (I + A)^-1 by forward substitution; w = T (beta exp(gc) k), u = T (beta v).
* ``_state_kernel`` per (request, value head, value block), sequential over its chunks: h (the state at each chunk's
  start, from the row before the request's first token), v_new = u - w h, h <- exp(gc_last) h + (k exp(gc_last -
  gc))^T v_new.
* ``_output_kernel`` per (chunk, value head, value block): o = (q exp(gc)) h + (q k^T exp(gc_i - gc_j))_{i>=j} v_new;
  and the state after every token of the chunk whose row is kept, exp(gc_t) h + sum_{i<=t} exp(gc_t - gc_i) k_i
  v_new_i^T (a request's last two positions under ``sparse_state_rows_only``), so states do not depend on where the
  chunks fall.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from simpleloop.layers.gated_delta import CHUNK, L2_EPS

# precision of the chunked form's float32 dots: three TF32 products (about float32's accuracy) by default.
# SIMPLELOOP_GDN_TF32=1: one TF32 product for half-precision models (about 3x faster kernels; its error stays below
# the model dtype's rounding, docs/design/sensenova.md), an approximation, so off unless asked for
HALF_DOT_PRECISION = "tf32" if os.environ.get("SIMPLELOOP_GDN_TF32", "0") == "1" else "tf32x3"
FP32_DOT_PRECISION = "tf32x3"
# launch shapes of the chunked kernels per dot precision (B200
# sweep): warps of the prep kernel; value block (forwards of at least STATE_WIDE_REQUESTS requests; else 32, for
# more programs) and warps of the state kernel; value block and warps of the output kernel. The value block splits
# independent columns: outputs are the same bits for every width. 8 x 1024 tokens, 32 heads, per visit, tf32:
# prep 662 us, state 447, output 456 (the first shapes: 2513 / 1178 / 1225 at tf32x3).
LAUNCH = {"tf32": dict(prep_warps=4, state_bv=64, state_warps=8, out_bv=128, out_warps=8),
          "tf32x3": dict(prep_warps=8, state_bv=64, state_warps=8, out_bv=64, out_warps=8)}
STATE_WIDE_REQUESTS = 4


def dot_precision(dtype: torch.dtype) -> str:
    return FP32_DOT_PRECISION if dtype == torch.float32 else HALF_DOT_PRECISION


def supported(proj: torch.Tensor, d) -> bool:
    pow2 = lambda n: n >= 16 and n & (n - 1) == 0  # noqa: E731
    return proj.is_cuda and pow2(d.dk) and pow2(d.dv) and d.dk <= 256 and d.dv <= 256 and 2 <= d.kernel <= 8


@triton.jit(do_not_specialize=["T"])
def _conv_kernel(proj, y, conv_buf, w, table, positions, token_rows, offsets, out_rows, T,
                 proj_stride, table_stride, buf_stride,
                 C: tl.constexpr, K: tl.constexpr, BC: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cm = c < C
    off = tl.load(offsets + t).to(tl.int64)
    pos = tl.load(positions + t).to(tl.int64)
    req = tl.load(token_rows + t).to(tl.int64)
    p0 = pos - off  # the position of the request's first token in this forward
    has_prev = p0 > 0
    prev = tl.load(table + req * table_stride + tl.maximum(p0 - 1, 0), mask=has_prev, other=0).to(tl.int64)
    out_row = tl.load(out_rows + t).to(tl.int64)
    zero = c * 0  # (scalar conditions broadcast to the block: the interpreter takes no mixed masks)
    keep = (zero + out_row) != 0
    acc = tl.zeros([BC], dtype=tl.float32)
    for i in tl.static_range(K):  # taps oldest first (the reference's order); tap i reads lag K - 1 - i
        j = K - 1 - i
        inside = (zero + off) >= j
        x_in = tl.load(proj + (t - j) * proj_stride + c, mask=cm & inside, other=0.0)
        x_prev = tl.load(conv_buf + prev * buf_stride + (K - 1 + off - j) * C + c,
                         mask=cm & ((zero + off) < j) & ((zero + p0) > 0), other=0.0)
        x = tl.where(inside, x_in, x_prev)
        acc += x.to(tl.float32) * tl.load(w + c * K + i, mask=cm, other=0.0).to(tl.float32)
        if j < K - 1:  # the window of this token's row: the inputs of its last K - 1 positions, oldest first
            tl.store(conv_buf + out_row * buf_stride + (K - 2 - j) * C + c, x, mask=cm & keep)
    acc = acc.to(y.dtype.element_ty).to(tl.float32)  # (HF: bf16 conv, then SiLU on its bf16 output)
    tl.store(y + t * C + c, (acc * tl.sigmoid(acc)).to(y.dtype.element_ty), mask=cm)


@triton.jit
def _softplus(x):
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))


@triton.jit(do_not_specialize=["T"])
def _recurrent_kernel(y, proj, o, rec_buf, A_log, dt_bias, table, positions, token_rows, offsets, out_rows, T,
                      proj_stride, table_stride, b_col, a_col, scale,
                      HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
                      EPS: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    if tl.load(offsets + t) == 0:  # one program per request: the one at its first token here
        kh = h // (HV // HK)
        C: tl.constexpr = 2 * HK * DK + HV * DV
        rk = tl.arange(0, DK)
        rv = vb * BV + tl.arange(0, BV)
        pos = tl.load(positions + t).to(tl.int64)
        req = tl.load(token_rows + t).to(tl.int64)
        prev = tl.load(table + req * table_stride + tl.maximum(pos - 1, 0), mask=pos > 0, other=0).to(tl.int64)
        sp = h * DK * DV + rk[:, None] * DV + rv[None, :]
        S = tl.load(rec_buf + prev * (HV * DK * DV) + sp, mask=(sp * 0 + pos) > 0, other=0.0)  # [DK, BV] float32
        neg_a = -tl.exp(tl.load(A_log + h).to(tl.float32))
        dtb = tl.load(dt_bias + h).to(tl.float32)
        i = t
        go = t < T
        while go:
            row = y + i * C
            q = tl.load(row + kh * DK + rk).to(tl.float32)
            k = tl.load(row + HK * DK + kh * DK + rk).to(tl.float32)
            v = tl.load(row + 2 * HK * DK + h * DV + rv).to(tl.float32)
            q = q * tl.rsqrt(tl.sum(q * q, 0) + EPS) * scale
            k = k * tl.rsqrt(tl.sum(k * k, 0) + EPS)
            braw = tl.load(proj + i * proj_stride + b_col + h)
            beta = tl.sigmoid(braw.to(tl.float32)).to(braw.dtype).to(tl.float32)  # (HF: sigmoid in the model dtype)
            g = neg_a * _softplus(tl.load(proj + i * proj_stride + a_col + h).to(tl.float32) + dtb)
            S = S * tl.exp(g)
            kv = tl.sum(S * k[:, None], 0)
            delta = (v - kv) * beta
            S = S + k[:, None] * delta[None, :]
            out = tl.sum(S * q[:, None], 0)
            tl.store(o + i * (HV * DV) + h * DV + rv, out.to(o.dtype.element_ty))
            r = tl.load(out_rows + i).to(tl.int64)
            tl.store(rec_buf + r * (HV * DK * DV) + sp, S, mask=(sp * 0 + r) != 0)
            i += 1
            nxt = tl.load(offsets + i, mask=i < T, other=0).to(tl.int64)
            go = (i < T) & (nxt == i - t)


@triton.jit(do_not_specialize=["T"])
def _gated_norm_kernel(o, proj, w, out, T, proj_stride, z_col, eps,
                       HV: tl.constexpr, DV: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    r = tl.arange(0, DV)
    x = tl.load(o + t * (HV * DV) + h * DV + r).to(tl.float32)
    n = (x * tl.rsqrt(tl.sum(x * x, 0) / DV + eps)).to(out.dtype.element_ty)
    yv = (tl.load(w + r).to(tl.float32) * n.to(tl.float32)).to(out.dtype.element_ty)  # weight * norm(x).to(dtype)
    z = tl.load(proj + t * proj_stride + z_col + h * DV + r).to(tl.float32)
    tl.store(out + t * (HV * DV) + h * DV + r, (yv.to(tl.float32) * (z * tl.sigmoid(z))).to(out.dtype.element_ty))


@triton.jit
def _l2rows(x, EPS: tl.constexpr):
    return x * tl.rsqrt(tl.sum(x * x, 1) + EPS)[:, None]


@triton.jit
def _rawdot(a, b, PREC: tl.constexpr):
    """a b^T of raw q / k rows: a half-precision dtype's products are exact in the float32 sum; float32 ones at PREC."""
    if a.dtype == tl.float32:
        return tl.dot(a, tl.trans(b), input_precision=PREC)
    return tl.dot(a, tl.trans(b))


@triton.jit
def _gates(proj, tok, tm, proj_stride, b_col, a_col, h, neg_a, dtb):
    braw = tl.load(proj + tok * proj_stride + b_col + h, mask=tm, other=0.0)
    beta = tl.sigmoid(braw.to(tl.float32)).to(braw.dtype).to(tl.float32)
    g = neg_a * _softplus(tl.load(proj + tok * proj_stride + a_col + h, mask=tm, other=0.0).to(tl.float32) + dtb)
    return tl.where(tm, beta, 0.0), tl.where(tm, g, 0.0)


@triton.jit
def _chunk_span(chunk_tok, seq_id, seq_len, offsets, p, BT: tl.constexpr):
    """(first token, token count) of chunk slot p; count 0 for an unused slot."""
    c = tl.load(chunk_tok + p).to(tl.int64)
    valid = c >= 0
    cc = tl.maximum(c, 0)
    s = tl.load(seq_id + cc).to(tl.int64)
    n = tl.load(seq_len + s, mask=valid, other=0) - tl.load(offsets + cc, mask=valid, other=0)
    return cc, tl.where(valid, tl.minimum(n, BT), 0)


@triton.jit
def _prep_kernel(y, proj, A_log, dt_bias, chunk_tok, seq_id, seq_len, offsets, gcum, wbuf, ubuf,
                 proj_stride, b_col, a_col,
                 HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr,
                 EPS: tl.constexpr, PREC: tl.constexpr):
    p = tl.program_id(0)
    h = tl.program_id(1)
    c, n = _chunk_span(chunk_tok, seq_id, seq_len, offsets, p, BT)
    if n > 0:
        C: tl.constexpr = 2 * HK * DK + HV * DV
        kh = h // (HV // HK)
        rt = tl.arange(0, BT)
        tm = rt < n
        tok = c + rt
        rk = tl.arange(0, DK)
        kr = tl.load(y + tok[:, None] * C + HK * DK + kh * DK + rk[None, :], mask=tm[:, None], other=0.0)
        kf = kr.to(tl.float32)
        rn = tl.rsqrt(tl.sum(kf * kf, 1) + EPS)  # (the L2 norm's factor, as _l2rows)
        k = kf * rn[:, None]
        beta, g = _gates(proj, tok, tm, proj_stride, b_col, a_col, h, -tl.exp(tl.load(A_log + h).to(tl.float32)),
                         tl.load(dt_bias + h).to(tl.float32))
        gc = tl.cumsum(g, 0)
        tl.store(gcum + tok * HV + h, gc, mask=tm)
        lower = rt[:, None] > rt[None, :]
        decay = tl.exp(tl.where(lower, gc[:, None] - gc[None, :], float("-inf")))
        # strictly lower (0 elsewhere): beta_i (k_i . k_j) / (|k_i| |k_j|) decay_ij, the dot on the raw k
        a = _rawdot(kr, kr, PREC) * ((beta * rn)[:, None] * rn[None, :]) * decay
        # T = (I + A)^-1 by blocks of SUB rows: I + A = D + N (D block diagonal, N strictly block lower). D^-1 by
        # forward substitution, row i of every block in one step (T_i = e_i - sum_{j<i} A_ij T_j): as D^-1 and A's
        # diagonal blocks are block diagonal, the selected rows of A summed over rows give each block's row i in its
        # own columns, and its product with D^-1 each block's update; then T = (I + M)^-1 D^-1 with M = D^-1 N,
        # whose (BT / SUB)-th power is 0: (I + M)^-1 = (I - M)(I + M^2) for 4 blocks. 15 rounds of two reductions
        # and 4 dots in place of 63 rounds.
        SUB: tl.constexpr = BT // 4
        eye = (rt[:, None] == rt[None, :]).to(tl.float32)
        same = (rt[:, None] // SUB) == (rt[None, :] // SUB)
        a_d = tl.where(same, a, 0.0)
        dinv = eye
        for i in tl.static_range(1, SUB):
            sel = (rt % SUB) == i
            ai = tl.sum(tl.where(sel[:, None], a_d, 0.0), 0)
            upd = tl.sum(ai[:, None] * dinv, 0)
            dinv = tl.where(sel[:, None] & same, eye - upd[None, :], dinv)
        m = tl.dot(dinv, tl.where(same, 0.0, a), input_precision=PREC)
        p_m = (eye - m) + tl.dot(eye - m, tl.dot(m, m, input_precision=PREC), input_precision=PREC)
        tri = tl.dot(p_m, dinv, input_precision=PREC)
        w = tl.dot(tri, k * (beta * tl.exp(gc))[:, None], input_precision=PREC)
        tl.store(wbuf + (tok[:, None] * HV + h) * DK + rk[None, :], w, mask=tm[:, None])
        rv = tl.arange(0, DV)
        v = tl.load(y + tok[:, None] * C + 2 * HK * DK + h * DV + rv[None, :], mask=tm[:, None], other=0.0)
        u = tl.dot(tri, v.to(tl.float32) * beta[:, None], input_precision=PREC)
        tl.store(ubuf + (tok[:, None] * HV + h) * DV + rv[None, :], u, mask=tm[:, None])


@triton.jit
def _state_kernel(y, rec_buf, table, positions, token_rows, seq_tok, seq_len, chunk_id, gcum, wbuf, ubuf, hbuf, vnew,
                  table_stride,
                  HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
                  BT: tl.constexpr, EPS: tl.constexpr, PREC: tl.constexpr):
    sidx = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    c0 = tl.load(seq_tok + sidx).to(tl.int64)
    if c0 >= 0:
        C: tl.constexpr = 2 * HK * DK + HV * DV
        kh = h // (HV // HK)
        n = tl.load(seq_len + sidx).to(tl.int64)
        rt = tl.arange(0, BT)
        rk = tl.arange(0, DK)
        rv = vb * BV + tl.arange(0, BV)
        pos = tl.load(positions + c0).to(tl.int64)
        req = tl.load(token_rows + c0).to(tl.int64)
        prev = tl.load(table + req * table_stride + tl.maximum(pos - 1, 0), mask=pos > 0, other=0).to(tl.int64)
        sp = h * DK * DV + rk[:, None] * DV + rv[None, :]
        S = tl.load(rec_buf + prev * (HV * DK * DV) + sp, mask=(sp * 0 + pos) > 0, other=0.0)
        for j in range(0, tl.cdiv(n, BT)):
            c = c0 + j * BT
            m = tl.minimum(n - j * BT, BT)
            tm = rt < m
            tok = c + rt
            cid = tl.load(chunk_id + c).to(tl.int64)
            tl.store(hbuf + cid * (HV * DK * DV) + sp, S)
            w = tl.load(wbuf + (tok[:, None] * HV + h) * DK + rk[None, :], mask=tm[:, None], other=0.0)
            u = tl.load(ubuf + (tok[:, None] * HV + h) * DV + rv[None, :], mask=tm[:, None], other=0.0)
            vn = u - tl.dot(w, S, input_precision=PREC)
            tl.store(vnew + (tok[:, None] * HV + h) * DV + rv[None, :], vn, mask=tm[:, None])
            gc = tl.load(gcum + tok * HV + h, mask=tm, other=0.0)
            g_last = tl.sum(tl.where(rt == m - 1, gc, 0.0), 0)
            k = tl.load(y + tok[:, None] * C + HK * DK + kh * DK + rk[None, :], mask=tm[:, None], other=0.0)
            k = _l2rows(k.to(tl.float32), EPS) * tl.exp(tl.where(tm, g_last - gc, float("-inf")))[:, None]
            S = S * tl.exp(g_last) + tl.dot(tl.trans(k), vn, input_precision=PREC)


@triton.jit
def _output_kernel(y, o, rec_buf, chunk_tok, seq_id, seq_len, offsets, out_rows, gcum, hbuf, vnew, scale,
                   HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
                   BT: tl.constexpr, EPS: tl.constexpr, PREC: tl.constexpr):
    p = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    c, n = _chunk_span(chunk_tok, seq_id, seq_len, offsets, p, BT)
    if n > 0:
        C: tl.constexpr = 2 * HK * DK + HV * DV
        kh = h // (HV // HK)
        rt = tl.arange(0, BT)
        tm = rt < n
        tok = c + rt
        rk = tl.arange(0, DK)
        rv = vb * BV + tl.arange(0, BV)
        qr = tl.load(y + tok[:, None] * C + kh * DK + rk[None, :], mask=tm[:, None], other=0.0)
        qf = qr.to(tl.float32)
        rq = tl.rsqrt(tl.sum(qf * qf, 1) + EPS) * scale
        q = qf * rq[:, None]
        kr = tl.load(y + tok[:, None] * C + HK * DK + kh * DK + rk[None, :], mask=tm[:, None], other=0.0)
        kf = kr.to(tl.float32)
        rn = tl.rsqrt(tl.sum(kf * kf, 1) + EPS)
        k = kf * rn[:, None]
        gc = tl.load(gcum + tok * HV + h, mask=tm, other=0.0)
        sp = h * DK * DV + rk[:, None] * DV + rv[None, :]
        hs = tl.load(hbuf + p.to(tl.int64) * (HV * DK * DV) + sp)
        vn = tl.load(vnew + (tok[:, None] * HV + h) * DV + rv[None, :], mask=tm[:, None], other=0.0)
        causal = rt[:, None] >= rt[None, :]
        decay = tl.exp(tl.where(causal, gc[:, None] - gc[None, :], float("-inf")))
        qk = _rawdot(qr, kr, PREC) * (rq[:, None] * rn[None, :]) * decay
        out = tl.dot(q * tl.exp(gc)[:, None], hs, input_precision=PREC) + tl.dot(qk, vn, input_precision=PREC)
        tl.store(o + tok[:, None] * (HV * DV) + h * DV + rv[None, :], out.to(o.dtype.element_ty), mask=tm[:, None])
        # the state after each kept token of the chunk (out row != 0: at most 2 per request), in token order
        rows = tl.load(out_rows + tok, mask=tm, other=0).to(tl.int64)
        kept = rows != 0
        t = tl.min(tl.where(kept, rt, BT), 0)
        while t < BT:
            r = tl.sum(tl.where(rt == t, rows, 0), 0)
            gt = tl.sum(tl.where(rt == t, gc, 0.0), 0)
            coef = tl.exp(tl.where(rt <= t, gt - gc, float("-inf")))
            st = hs * tl.exp(gt) + tl.dot(tl.trans(k * coef[:, None]), vn, input_precision=PREC)
            tl.store(rec_buf + r * (HV * DK * DV) + sp, st)
            t = tl.min(tl.where(kept & (rt > t), rt, BT), 0)


def chunk_meta(fb, t: int, bt: int = CHUNK):
    """(seq_tok, seq_len, seq_id, chunk_tok, chunk_id) of the forward, on the device, cached per forward."""
    key = ("gdn_chunks", t, bt)
    if key not in fb.scratch:
        off = fb.extend_offsets()
        dev = off.device
        nb = fb.batch_size + 1  # (chunk graphs: their padding tokens form one more request)
        nc = triton.cdiv(t, bt) + nb
        tok = torch.arange(t, dtype=torch.int64, device=dev)
        first = off == 0
        sid = torch.cumsum(first, 0) - 1
        seq_tok = torch.full((nb + 1,), -1, dtype=torch.int64, device=dev)
        seq_tok.scatter_(0, torch.where(first, sid, nb), tok)
        seq_len = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
        seq_len.scatter_add_(0, sid.clamp(max=nb), torch.ones_like(sid))
        starts = off % bt == 0
        cid = torch.cumsum(starts, 0) - 1
        chunk_tok = torch.full((nc + 1,), -1, dtype=torch.int64, device=dev)
        chunk_tok.scatter_(0, torch.where(starts, cid, nc), tok)
        fb.scratch[key] = (seq_tok[:nb], seq_len, sid, chunk_tok[:nc], cid)
    return fb.scratch[key]


def gated_delta(proj: torch.Tensor, mod, fb, conv_slot: int, rec_slot: int) -> torch.Tensor:
    """The visit's core from its in_proj output ``proj`` [T, conv | z | b | a]: returns the gated-norm output
    [T, Hv * Dv] for ``out_proj``; writes the kept tokens' state rows."""
    d = mod.dims
    t = proj.shape[0]
    pool = fb.kv_pool
    conv_buf, rec_buf = pool.state_buffers[conv_slot], pool.state_buffers[rec_slot]
    table = fb.req_to_token_pool.tables[fb.state_family(conv_slot)]
    out_rows = fb.loc_of_state(conv_slot)
    offsets = fb.extend_offsets()
    rows = fb.token_rows
    assert proj.stride(1) == 1 and conv_buf.dtype == proj.dtype and rec_buf.dtype == torch.float32
    y = torch.empty((t, d.conv_dim), dtype=proj.dtype, device=proj.device)
    bc = 256
    _conv_kernel[(t, triton.cdiv(d.conv_dim, bc))](
        proj, y, conv_buf, mod.conv1d.weight, table, fb.positions, rows, offsets, out_rows, t,
        proj.stride(0), table.stride(0), conv_buf.stride(0), C=d.conv_dim, K=d.kernel, BC=bc, num_warps=4)
    o = torch.empty((t, d.value_dim), dtype=proj.dtype, device=proj.device)
    bv = min(32, d.dv)
    b_col = d.conv_dim + d.value_dim
    if fb.forward_mode.is_extend() and not fb.scratch.get("gdn_recurrent", False):
        _chunked(y, proj, o, rec_buf, table, out_rows, offsets, mod, fb, t, b_col)
    else:
        _recurrent_kernel[(t, d.hv, d.dv // bv)](
            y, proj, o, rec_buf, mod.A_log, mod.dt_bias, table, fb.positions, rows, offsets, out_rows, t,
            proj.stride(0), table.stride(0), b_col, b_col + d.hv, d.dk ** -0.5,
            HK=d.hk, HV=d.hv, DK=d.dk, DV=d.dv, BV=bv, EPS=L2_EPS, num_warps=4)
    out = torch.empty_like(o)
    _gated_norm_kernel[(t, d.hv)](o, proj, mod.norm.weight, out, t, proj.stride(0), d.conv_dim, mod.norm.eps,
                                  HV=d.hv, DV=d.dv, num_warps=1 if d.dv <= 128 else 2)
    return out


def _chunked(y, proj, o, rec_buf, table, out_rows, offsets, mod, fb, t, b_col) -> None:
    d = mod.dims
    prec = dot_precision(proj.dtype)
    cfg = LAUNCH[prec]
    sbv = min(cfg["state_bv"] if fb.batch_size >= STATE_WIDE_REQUESTS else 32, d.dv)
    obv = min(cfg["out_bv"], d.dv)
    seq_tok, seq_len, sid, chunk_tok, cid = chunk_meta(fb, t)
    nb, nc = seq_tok.shape[0], chunk_tok.shape[0]
    dev = y.device
    gcum = torch.empty((t, d.hv), dtype=torch.float32, device=dev)
    wbuf = torch.empty((t, d.hv, d.dk), dtype=torch.float32, device=dev)
    ubuf = torch.empty((t, d.hv, d.dv), dtype=torch.float32, device=dev)
    _prep_kernel[(nc, d.hv)](
        y, proj, mod.A_log, mod.dt_bias, chunk_tok, sid, seq_len, offsets, gcum, wbuf, ubuf,
        proj.stride(0), b_col, b_col + d.hv,
        HK=d.hk, HV=d.hv, DK=d.dk, DV=d.dv, BT=CHUNK, EPS=L2_EPS, PREC=prec, num_warps=cfg["prep_warps"])
    hbuf = torch.empty((nc, d.hv, d.dk, d.dv), dtype=torch.float32, device=dev)
    vnew = torch.empty((t, d.hv, d.dv), dtype=torch.float32, device=dev)
    _state_kernel[(nb, d.hv, d.dv // sbv)](
        y, rec_buf, table, fb.positions, fb.token_rows, seq_tok, seq_len, cid, gcum, wbuf, ubuf, hbuf, vnew,
        table.stride(0),
        HK=d.hk, HV=d.hv, DK=d.dk, DV=d.dv, BV=sbv, BT=CHUNK, EPS=L2_EPS, PREC=prec, num_warps=cfg["state_warps"])
    _output_kernel[(nc, d.hv, d.dv // obv)](
        y, o, rec_buf, chunk_tok, sid, seq_len, offsets, out_rows, gcum, hbuf, vnew, d.dk ** -0.5,
        HK=d.hk, HV=d.hv, DK=d.dk, DV=d.dv, BV=obv, BT=CHUNK, EPS=L2_EPS, PREC=prec, num_warps=cfg["out_warps"])
