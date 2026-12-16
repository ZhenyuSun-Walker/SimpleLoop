"""Block-scaled activation quantization (NVFP4, MXFP8) and quantized-expert MoE: the
PyTorch reference of the numerics a checkpoint declares for its expert GEMMs.

Inkling 2's ``hf_quant_config.json`` stores the experts in NVFP4 (layers 0-19) and
MXFP8 (20-23) and lists a ``required_activation_quantization`` for each group: the
expert GEMM inputs are quantized too, so the model's own numerics are W4A4 / W8A8 with
fp32 accumulation. This module is the oracle for the fused kernels in
``kernels/block_quant_moe.py``; both follow the same float operation order, so on equal
inputs they produce equal codes and scales.

NVFP4 activations (``nvfp4_e2m1``, block 16, ``float8_e4m3fn`` scales, ``per_token``
amax, ``fouroversix_mae`` scale selection): the row's amax maps to 6 * 256 (so a block
scaled to 4 still fits e4m3's 448); each block of 16 is quantized twice, with its
maximum scaled to 6 and to 4, and keeps the candidate of smaller absolute error
(summed pairwise over the block). The row's outer scale ``amax / 1536`` is applied to
the GEMM accumulator, together with the weight's ``amax / outer_scale_denominator``.

MXFP8 activations (``mxfp8_e4m3``, block 32, ``ue8m0`` scales): the block scale is
``amax / 448`` rounded up to a power of two, values are rounded to e4m3.

Between the GEMMs the activations are in the model dtype: GEMM outputs (after the outer
scales) are rounded to it, the softcapped SwiGLU times the routing weight is computed
in fp32 and rounded to it, and each expert's output is rounded to it before the top-k
sum, which is fp32.
"""

from __future__ import annotations

import torch

FLT_MAX = 3.4028234663852886e38
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
NVFP4_GLOBAL = 1536.0  # 6 * 256: fouroversix keeps the e4m3 block scales <= 384
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

_F32 = torch.float32


def _c(v: float, ref: torch.Tensor) -> torch.Tensor:
    """fp32 constant on ref's device (Python floats would round per backend)."""
    return torch.tensor(v, dtype=_F32, device=ref.device)


def e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> nearest-even value on the E2M1 grid, saturating at 6 (the semantics of
    ``cvt.rn.satfinite.e2m1x2.f32``); the sign of x is kept (also for zeros)."""
    a = x.abs()
    r = torch.full_like(a, 6.0)
    for bound, value, inclusive in ((5.0, 4.0, True), (3.5, 3.0, False), (2.5, 2.0, True), (1.75, 1.5, False),
                                    (1.25, 1.0, True), (0.75, 0.5, False), (0.25, 0.0, True)):
        r = torch.where(a <= bound if inclusive else a < bound, value, r)
    return torch.where(x < 0, -r, r)


def e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """E2M1 values (from ``e2m1_round``) -> 4-bit codes (sign bit 3), uint8."""
    mag = torch.zeros_like(values, dtype=torch.uint8)
    a = values.abs()
    for i, v in enumerate(E2M1_VALUES[1:], start=1):
        mag = torch.where(a == v, i, mag).to(torch.uint8)
    return mag | (torch.signbit(values).to(torch.uint8) << 3)


def pack_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """[..., K] codes -> [..., K / 2] bytes, low nibble first."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """[..., K / 2] bytes -> [..., K] fp32 E2M1 values."""
    lut = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES), dtype=_F32, device=packed.device)
    lo, hi = lut[(packed & 15).long()], lut[(packed >> 4).long()]
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def pack_split4(w, chunk: int = 8) -> torch.Tensor:
    """Packed NVFP4 ``ExpertWeights`` data (two codes per byte, low nibble first) -> the
    split 4-bit layout of the Hopper kernels: in every chunk of 64 codes along K, byte j
    holds code j (low nibble) and code j + 32 (high). A permutation of the checkpoint's
    nibbles: half the bytes of ``expand_experts``, the same fp16 operands after decoding."""
    e, r, kh = w.data.shape
    assert (2 * kh) % 64 == 0, "K must be a multiple of 64"
    out = torch.empty_like(w.data)
    for s in range(0, e, chunk):
        b = w.data[s : s + chunk]
        codes = torch.stack((b & 15, b >> 4), dim=-1).reshape(b.shape[0], r, kh // 32, 2, 32)
        out[s : s + chunk] = (codes[..., 0, :] | (codes[..., 1, :] << 4)).reshape(b.shape[0], r, kh)
    return out


def unpack_split4(packed: torch.Tensor) -> torch.Tensor:
    """[..., K / 2] bytes of ``kernels.block_quant_moe.pack_split4`` (per 64-code chunk, byte j
    = code j | code j + 32 << 4) -> [..., K] fp32 E2M1 values in K order."""
    *lead, kh = packed.shape
    lut = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES), dtype=_F32, device=packed.device)
    p = packed.reshape(*lead, kh // 32, 32)
    return torch.cat((lut[(p & 15).long()], lut[(p >> 4).long()]), dim=-1).reshape(*lead, 2 * kh)


def _pairwise_block_sum(e: torch.Tensor) -> torch.Tensor:
    """[..., 16] -> [...]: adjacent pairs, then pairs of pairs (the kernels' order)."""
    while e.shape[-1] > 1:
        e = e[..., 0::2] + e[..., 1::2]
    return e[..., 0]


@torch.no_grad()
def nvfp4_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rows of x [R, K] (K % 16 == 0) -> (E2M1 values fp32 [R, K], e4m3 block scales as
    fp32 [R, K / 16], row amax fp32 [R]). The dequantized row is
    ``values * scales (per block) * amax / 1536``."""
    x = x.to(_F32)
    rows, k = x.shape
    amax = x.abs().amax(dim=1)
    enc = torch.clamp_max(_c(NVFP4_GLOBAL, x) / amax, FLT_MAX)
    dec = _c(1.0, x) / enc
    outer = amax * _c(1.0 / NVFP4_GLOBAL, x)
    xb = x.view(rows, k // NVFP4_BLOCK, NVFP4_BLOCK)
    bmax = xb.abs().amax(dim=-1)
    best_vals = best_scale = best_err = None
    for target in (6.0, 4.0):
        scale = torch.clamp_max(bmax * (enc * _c(1.0 / target, x))[:, None], 448.0)
        scale = scale.to(torch.float8_e4m3fn).to(_F32)
        inverse = torch.clamp_max(_c(1.0, x) / (scale * dec[:, None]), FLT_MAX)
        vals = e2m1_round(xb * inverse[..., None])
        err = _pairwise_block_sum(((vals * scale[..., None]) * outer[:, None, None] - xb).abs())
        if best_vals is None:
            best_vals, best_scale, best_err = vals, scale, err
        else:  # scale to 4 only if strictly better
            four = err < best_err
            best_vals = torch.where(four[..., None], vals, best_vals)
            best_scale = torch.where(four, scale, best_scale)
    return best_vals.view(rows, k), best_scale, amax


def _ue8m0(exponent: torch.Tensor) -> torch.Tensor:
    """e8m0 exponent codes -> fp32 2^(e - 127) (code 0 -> 2^-127)."""
    return torch.where(exponent == 0, _c(2.0**-127, exponent),
                       (exponent.to(torch.int32) << 23).view(_F32))


@torch.no_grad()
def mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of x [R, K] (K % 32 == 0) -> (e4m3 values as fp32 [R, K], e8m0 exponent codes
    uint8 [R, K / 32]); the dequantized row is ``values * 2^(code - 127)`` per block."""
    x = x.to(_F32)
    rows, k = x.shape
    xb = x.view(rows, k // MXFP8_BLOCK, MXFP8_BLOCK)
    raw = xb.abs().amax(dim=-1) * _c(1.0 / 448.0, x)
    exponent = ((raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = torch.where(raw <= 2.0**-127, 0, torch.clamp_max(exponent, 254))
    scale = torch.maximum((exponent << 23).view(_F32), _c(2.0**-127, x))
    inverse = torch.where(exponent == 0, _c(2.0**127, x), _c(1.0, x) / scale)
    vals = torch.clamp(xb * inverse[..., None], -448.0, 448.0).to(torch.float8_e4m3fn).to(_F32)
    return vals.view(rows, k), exponent.to(torch.uint8)


def quantize_dequantize(x: torch.Tensor, fmt: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(fp32 values * block scales [R, K], NVFP4 row amax [R] or None); the NVFP4 row's
    outer scale amax / 1536 is left to the GEMM epilogue."""
    if fmt == "nvfp4":
        vals, scales, amax = nvfp4_quantize(x)
        r, k = vals.shape
        return (vals.view(r, -1, NVFP4_BLOCK) * scales[..., None]).view(r, k), amax
    vals, exps = mxfp8_quantize(x)
    r, k = vals.shape
    return (vals.view(r, -1, MXFP8_BLOCK) * _ue8m0(exps)[..., None]).view(r, k), None


def weight_values(w, e: int) -> torch.Tensor:
    """Expert e of a packed ``ExpertWeights`` (nvfp4 / mxfp8) as fp32 values * block
    scales [rows, cols], without NVFP4's outer factor."""
    if w.data is None and getattr(w, "nib4", None) is not None:  # Hopper's 4-bit stream (kernels/hopper_moe.py)
        from simpleloop.kernels.hopper_moe import unpack_nib4

        _, rows, cols = w.shape
        codes, sc = unpack_nib4(w.nib4[e], rows, cols)
        vals = unpack_e2m1(pack_e2m1(codes))
        sc = sc.to(_F32)
        return (vals.view(*sc.shape, NVFP4_BLOCK) * sc[..., None]).view(vals.shape)
    if w.data is None and getattr(w, "c8", None) is not None:  # Hopper's packed MXFP8 stream (hopper_moe.pack_codes8)
        from simpleloop.kernels.hopper_moe import unpack_codes8

        _, rows, cols = w.shape
        codes, ex = unpack_codes8(w.c8[e], rows, cols)
        vals = codes.to(_F32)
        return (vals.view(rows, -1, MXFP8_BLOCK) * _ue8m0(ex)[..., None]).view(rows, cols)
    if getattr(w, "pack4", False):  # 4-bit codes in the Hopper kernels' split layout
        vals = unpack_split4(w.data[e])
        sc = w.scale[e].to(_F32)
        return (vals.view(*sc.shape, NVFP4_BLOCK) * sc[..., None]).view(vals.shape)
    if w.expanded and w.kind == "nvfp4":  # codes8: one e4m3 byte per E2M1 code
        vals = w.data[e].to(_F32)
        sc = w.scale[e].to(_F32)
        return (vals.view(*sc.shape, NVFP4_BLOCK) * sc[..., None]).view(vals.shape)
    if w.kind == "nvfp4":
        vals = unpack_e2m1(w.data[e])
        sc = w.scale[e].to(_F32)
        return (vals.view(*sc.shape, NVFP4_BLOCK) * sc[..., None]).view(vals.shape)
    vals = w.data[e].to(_F32)
    ex = _ue8m0(w.scale[e])
    return (vals.view(*ex.shape, MXFP8_BLOCK) * ex[..., None]).view(vals.shape)


def _expert_gemm(xv, x_amax, w, e, dtype) -> torch.Tensor:
    """Quantized GEMM of the rows xv (values * block scales) with expert e, fp64 sums
    (the kernels sum in fp32), the outer scales applied in fp32, rounded to dtype."""
    acc = (xv.double() @ weight_values(w, e).double().T).to(_F32)
    if w.kind == "nvfp4":
        acc = acc * ((x_amax * w.amax[e]) * w.rcp)[:, None]
    return acc.to(dtype)


def capped_swiglu(gate: torch.Tensor, up: torch.Tensor, gamma: torch.Tensor, gate_cap: float, up_cap: float):
    """((cap_g tanh(g / cap_g)) sigmoid(g)) (cap_u tanh(u / cap_u)) * gamma, fp32."""
    g, u = gate.to(_F32), up.to(_F32)
    gc = _c(gate_cap, g) * torch.tanh(g / gate_cap) if gate_cap > 0 else g
    uc = _c(up_cap, u) * torch.tanh(u / up_cap) if up_cap > 0 else u
    return ((gc * torch.sigmoid(g)) * uc) * gamma


@torch.no_grad()
def quantized_experts_reference(x: torch.Tensor, ids: torch.Tensor, gammas: torch.Tensor, w13, w2,
                                gate_cap: float, up_cap: float) -> torch.Tensor:
    """Checkpoint-precision MoE without the top-k sum: [T, k, H] fp32 holding values of
    x.dtype. w13 [E, 2I, H] (the checkpoint's row order: gate and up interleaved, g0, u0,
    g1, u1, ...) and w2 [E, H, I] are packed ``ExpertWeights`` of one format, which is
    also the activation format."""
    dtype = x.dtype
    t, top_k = ids.shape
    out = torch.zeros(t, top_k, w2.shape[1], dtype=_F32, device=x.device)
    xv, x_amax = quantize_dequantize(x, w13.kind)
    for e in torch.unique(ids).tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        gu = _expert_gemm(xv[tok], None if x_amax is None else x_amax[tok], w13, e, dtype)
        h = capped_swiglu(gu[:, 0::2], gu[:, 1::2], gammas[tok, slot].to(_F32)[:, None], gate_cap, up_cap).to(dtype)
        hv, h_amax = quantize_dequantize(h, w2.kind)
        out[tok, slot] = _expert_gemm(hv, h_amax, w2, e, dtype).to(_F32)
    return out
