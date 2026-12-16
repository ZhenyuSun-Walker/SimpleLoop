"""Hopper expert GEMMs at checkpoint precision from 4-bit weight codes
(``csrc/hopper_moe.cu``): NVFP4 experts against NVFP4 activation values on wgmma, the
operands and the epilogue of ``block_quant_moe._qmoe_codes8_kernel`` (exact block-scaled
products, fp32 accumulation), with half the weight bytes. MXFP8 experts (``pack_codes8``,
``gemm8``): the byte codes in the same pipeline, the Triton GEMM's bf16 operands and K order,
so its accumulators bit for bit (NaN codes 0x7F / 0xFF aside, read as finite values).

``pack_nib4`` permutes a stack's codes and block scales at load into the kernel's stream:
per (expert, 256-row tile, 64-K stage) one 9216-byte chunk whose 2048 words are wgmma's A
fragments in thread order (a word = the 8 codes of one thread: 3-bit magnitudes in bits
11:0 of each half, signs above), then the tile's 1024 e4m3 scales. The activations are the
routed rows in ``moe_align``'s sorted order (row = block * bm + slot), fp16 row-major
(``block_quant_moe.gather_rows``, ``quantize_sorted``); the kernel reads both through TMA.

Built on first use by FlashInfer's JIT (nvcc from ``CUDA_HOME``) for sm_90a, without fast
math or FMA contraction."""

from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F

_SOURCE = os.path.join(os.path.dirname(__file__), "csrc", "hopper_moe.cu")
TILE_ROWS = 256  # weight rows per CTA
KS = 64  # K per pipeline stage
CODE_BYTES = TILE_ROWS * KS // 2
SCALE_BYTES = TILE_ROWS * KS // 16
CHUNK = CODE_BYTES + SCALE_BYTES
CODE_BYTES8 = TILE_ROWS * KS  # MXFP8: one e4m3 byte per code
SCALE_BYTES8 = TILE_ROWS * KS // 32  # an e8m0 exponent per 32 codes
CHUNK8 = CODE_BYTES8 + SCALE_BYTES8
RING = 8  # stage buffers per CTA
PDL = False  # programmatic dependent launch (as the Triton kernels: triton_ops.pdl)
MAX_BLOCK_ROWS = 128  # routed rows per moe_align block
STAGED_MIN_BLOCK_ROWS = 64  # from here on the epilogue stores whole 16-byte pieces from shared memory
_SIGN_BITS = (14, 13, 12, 15)  # of fragment register 0..3 in a 16-bit half


@functools.cache
def _module(major: int = 9, ring: int = RING, abl: int = 0, staged_min: int = STAGED_MIN_BLOCK_ROWS, pdl: bool = PDL,
            approx: bool = False):
    """approx: the build whose SwiGLU epilogue takes the approximate instructions (``ServerArgs.swiglu_math``)."""
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    spec = gen_jit_spec(
        f"simpleloop_hopper_moe_sm{major}0_r{ring}_a{abl}_s{staged_min}_p{int(pdl)}" + ("_x1" if approx else ""),
        [_SOURCE],
        extra_cuda_cflags=["-O3", f"-DHM_RING={ring}", f"-DHM_ABL={abl}", f"-DHM_STAGED_MIN={staged_min}",
                           f"-DHM_PDL={int(pdl)}", f"-DHM_APPROX={int(approx)}", "--fmad=false"]
        + current_compilation_context.get_nvcc_flags_list(supported_major_versions=[major]),
        use_fast_math=False,
    )
    return spec.build_and_load()


def _fragment_shifts(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit positions in a word of the code of (row half h, k half c, k parity b): fragment
    register i = h + 2 c, 16-bit half b; magnitude at 3 i, sign at ``_SIGN_BITS[i]`` (register
    3 in place, register 2 one shift from its fp16 position)."""
    h = torch.arange(2, device=device).view(2, 1, 1)
    c = torch.arange(2, device=device).view(1, 2, 1)
    b = torch.arange(2, device=device).view(1, 1, 2)
    i = h + 2 * c
    return 16 * b + 3 * i, 16 * b + torch.tensor(_SIGN_BITS, device=device)[i]


def pack_nib4(data: torch.Tensor, scale: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """NVFP4 expert stack (``data`` uint8 [E, R, K / 2]: two E2M1 codes per byte, low nibble
    first; ``scale`` e4m3 [E, R, K / 16]) -> uint8 [E, ceil(R / 256), K / 64, 9216] in the
    kernel's order. Rows past R are zero codes with zero scales."""
    e, r, kh = data.shape
    k = 2 * kh
    assert k % KS == 0, "K must be a multiple of 64"
    rt, st = -(-r // TILE_ROWS), k // KS
    dev = data.device
    out = torch.empty(e, rt, st, CHUNK, dtype=torch.uint8, device=dev)
    mag_sh, sgn_sh = _fragment_shifts(dev)
    sbytes = scale.view(torch.uint8)
    pad = rt * TILE_ROWS - r
    for e0 in range(0, e, chunk):
        d = data[e0 : e0 + chunk]
        n = d.shape[0]
        codes = torch.stack((d & 15, d >> 4), dim=-1).reshape(n, r, k)
        sc = sbytes[e0 : e0 + chunk]
        if pad:
            codes, sc = F.pad(codes, (0, 0, 0, pad)), F.pad(sc, (0, 0, 0, pad))
        # row = 32 w + 16 m + 8 h + g, k = 64 s + 16 j + 8 c + 2 t + b -> [s, j, m, w, g, t | h, c, b]
        x = codes.view(n, rt, 8, 2, 2, 8, st, 4, 2, 4, 2).permute(0, 1, 6, 7, 3, 2, 5, 9, 4, 8, 10).to(torch.int64)
        word = (((x & 7) << mag_sh) | ((x >> 3) << sgn_sh)).sum(dim=(-3, -2, -1))
        wb = word.contiguous().view(torch.uint8).view(n, rt, st, -1, 8)[..., :4].reshape(n, rt, st, CODE_BYTES)
        sb = sc.reshape(n, rt, 8, 2, 2, 8, st, 4).permute(0, 1, 6, 7, 3, 2, 5, 4).reshape(n, rt, st, SCALE_BYTES)
        out[e0 : e0 + chunk, :, :, :CODE_BYTES] = wb
        out[e0 : e0 + chunk, :, :, CODE_BYTES:] = sb
    return out


def unpack_nib4(packed: torch.Tensor, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``pack_nib4``'s [row tiles, stages, 9216] of one expert -> (codes uint8 [rows, cols],
    e4m3 scales [rows, cols / 16]): the inverse permutation (tests, the reference)."""
    rt, st, _ = packed.shape
    dev = packed.device
    mag_sh, sgn_sh = _fragment_shifts(dev)
    b = packed[..., :CODE_BYTES].reshape(rt, st, -1, 4).to(torch.int64)
    word = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).view(rt, st, 4, 2, 8, 8, 4, 1, 1, 1)
    codes = ((word >> mag_sh) & 7) | (((word >> sgn_sh) & 1) << 3)  # [rt, s, j, m, w, g, t, h, c, b]
    codes = codes.permute(0, 4, 3, 7, 5, 1, 2, 8, 6, 9).reshape(rt * TILE_ROWS, st * KS).to(torch.uint8)
    sc = packed[..., CODE_BYTES:].reshape(rt, st, 4, 2, 8, 8, 2).permute(0, 4, 3, 6, 5, 1, 2)
    sc = sc.reshape(rt * TILE_ROWS, st * KS // 16).contiguous().view(torch.float8_e4m3fn)
    return codes[:rows, :cols].contiguous(), sc[:rows, : cols // 16].contiguous()


def pack_codes8(data: torch.Tensor, scale: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """MXFP8 expert stack (``data`` e4m3 [E, R, K], ``scale`` e8m0 uint8 [E, R, K / 32]) -> uint8
    [E, ceil(R / 256), K / 64, 16896] in ``gemm8``'s order: per 64-K stage of a 256-row tile, the codes
    of K step j (16 codes), warp w (rows 16 w ..), lane 4 g + t as 8 bytes (rows g, g + 8 at K 2t, 2t + 1,
    then at K 2t + 8, 2t + 9), at (16 j + w) * 256 + 8 lane; then per warp and g the four exponents of
    rows g, g + 8 (both 32-code blocks). Rows past R are zero codes with zero exponents: a permutation of
the checkpoint's bytes with no extra memory only when R is a multiple of 256."""
    e, r, k = data.shape
    assert k % KS == 0 and scale.shape == (e, r, k // 32), "K must be a multiple of 64"
    rt, st = -(-r // TILE_ROWS), k // KS
    out = torch.empty(e, rt, st, CHUNK8, dtype=torch.uint8, device=data.device)
    pad = rt * TILE_ROWS - r
    for e0 in range(0, e, chunk):
        d = data[e0 : e0 + chunk].view(torch.uint8)
        sc = scale[e0 : e0 + chunk].view(torch.uint8)
        n = d.shape[0]
        if pad:
            d, sc = F.pad(d, (0, 0, 0, pad)), F.pad(sc, (0, 0, 0, pad))
        # row = 16 w + 8 h + g, k = 64 s + 16 j + 8 c + 2 t + b -> [s, j, w, g, t, c, h, b]
        x = d.reshape(n, rt, 16, 2, 8, st, 4, 2, 4, 2).permute(0, 1, 5, 6, 2, 4, 8, 7, 3, 9)
        out[e0 : e0 + chunk, :, :, :CODE_BYTES8] = x.reshape(n, rt, st, CODE_BYTES8)
        # exponent of (row, block 2 s + c) -> [s, w, g, h, c]
        y = sc.reshape(n, rt, 16, 2, 8, st, 2).permute(0, 1, 5, 2, 4, 3, 6)
        out[e0 : e0 + chunk, :, :, CODE_BYTES8:] = y.reshape(n, rt, st, SCALE_BYTES8)
    return out


def unpack_codes8(packed: torch.Tensor, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``pack_codes8``'s [row tiles, stages, 16896] of one expert -> (e4m3 codes [rows, cols], e8m0 uint8
    [rows, cols / 32]): the inverse permutation (tests, the reference)."""
    rt, st, _ = packed.shape
    x = packed[..., :CODE_BYTES8].reshape(rt, st, 4, 16, 8, 4, 2, 2, 2)  # [rt, s, j, w, g, t, c, h, b]
    codes = x.permute(0, 3, 7, 4, 1, 2, 6, 5, 8).reshape(rt * TILE_ROWS, st * KS)
    y = packed[..., CODE_BYTES8:].reshape(rt, st, 16, 8, 2, 2)  # [rt, s, w, g, h, c]
    sc = y.permute(0, 2, 4, 3, 1, 5).reshape(rt * TILE_ROWS, st * 2)
    return codes[:rows, :cols].contiguous().view(torch.float8_e4m3fn), sc[:rows, : cols // 32].contiguous()


@functools.cache
def available(device_index: int = 0) -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device_index)[0] != 9:
        return False
    try:
        _module(9)
    except Exception as e:  # noqa: BLE001 - no nvcc / FlashInfer JIT: the Triton kernels run
        import logging

        logging.getLogger(__name__).warning("Hopper 4-bit expert GEMMs unavailable (%s); using the Triton kernels", e)
        return False
    return True


def _setting() -> str:
    """``SIMPLELOOP_HOPPER_NIB4``: ``0`` the Triton byte-code GEMMs only; ``1`` both copies of the
    weights, the 4-bit GEMMs for decode-size calls (``takes``); ``only`` the 4-bit copy alone,
    every call size on it."""
    v = os.environ.get("SIMPLELOOP_HOPPER_NIB4", DEFAULT_SETTING)
    if v not in ("0", "1", "only"):
        raise ValueError(f"SIMPLELOOP_HOPPER_NIB4={v!r}: expected 0, 1 or only")
    return v


# measured on H200 (Inkling 2 Mini shapes, one quantized_moe call): the 4-bit GEMMs are at least as fast
# as the byte codes at every size, 1 token (42 vs 43 us) to 8192 tokens (3.11-3.17 vs 3.42 ms), so by
# default the byte codes are not built (about 10 GiB less than the byte codes alone)
DEFAULT_SETTING = "only"


def usable(w, device_index: int = 0) -> bool:
    """Whether a packed NVFP4 ``ExpertWeights`` stack takes the 4-bit GEMMs: K in whole 64-code
    stages, the kernel built, and not ``SIMPLELOOP_HOPPER_NIB4=0``."""
    if _setting() == "0":
        return False
    return w.kind == "nvfp4" and w.shape[2] % KS == 0 and available(device_index)


def _setting8() -> str:
    """``SIMPLELOOP_HOPPER_C8``: ``0`` MXFP8 experts on the Triton byte-code GEMMs; ``1`` both copies of the
    weights, every call on ``gemm8``; ``only`` the packed copy alone."""
    v = os.environ.get("SIMPLELOOP_HOPPER_C8", DEFAULT_SETTING8)
    if v not in ("0", "1", "only"):
        raise ValueError(f"SIMPLELOOP_HOPPER_C8={v!r}: expected 0, 1 or only")
    return v


DEFAULT_SETTING8 = "only"


def usable8(w, device_index: int = 0) -> bool:
    """Whether an MXFP8 ``ExpertWeights`` stack takes ``gemm8``: K in whole 64-code stages, the kernel
    built, and ``SIMPLELOOP_HOPPER_C8`` not 0."""
    if _setting8() == "0":
        return False
    return w.kind == "mxfp8" and w.shape[2] % KS == 0 and available(device_index)


def only8() -> bool:
    return _setting8() == "only"


def layer_ok(shapes) -> bool:
    """Whether a layer's expert stacks (their [E, rows, K] shapes: w13 and w2) all have K in whole
    64-code stages: the 4-bit GEMMs take a layer's experts only together."""
    return all(shape[2] % KS == 0 for shape in shapes)


def only() -> bool:
    """The 4-bit stream as the only copy of the weights (``SIMPLELOOP_HOPPER_NIB4=only``)."""
    return _setting() == "only"


def tile_rows(bm: int) -> int:
    """Rows the kernel for blocks of ``bm`` routed rows multiplies at once (wgmma's N)."""
    return 8 if bm <= 8 else 16 if bm <= 16 else 32 if bm <= 32 else 64 if bm <= 64 else 128


# with both copies (SIMPLELOOP_HOPPER_NIB4=1): routed rows of a call the 4-bit GEMMs take, from two
# tokens up to MAX_ROWS_PER_EXPERT rows per expert on average; the byte codes take the rest
MIN_ROWS = 9
MAX_ROWS_PER_EXPERT = 48


def takes(rows: int, num_experts: int) -> bool:
    return MIN_ROWS <= rows <= MAX_ROWS_PER_EXPERT * num_experts


def block_rows(rows: int, num_experts: int) -> int:
    """``moe_align`` block size for ``rows`` routed rows over ``num_experts``: most experts in one
    block (a second block reads the expert's weights again) without many idle MMA columns. H200, one
    call at 16 / 64 / 128 / 256 tokens (128 experts, top-8): best at 8 / 16 / 32 / 32 rows; Inkling 2
    Mini's 44 calls of a forward at 512-2048 tokens (32-128 rows per expert): 64-row blocks (two CTAs
    per SM, the kernel's ring_of) 1-17% faster than 32- or 128-row blocks."""
    avg = rows / max(num_experts, 1)
    return 8 if avg <= 1 else 16 if avg <= 5 else 32 if avg <= 24 else 64 if avg <= 256 else 128


def gemm(act: torch.Tensor, act_amax: torch.Tensor | None, packed: torch.Tensor, rows: int, w_amax, w_rcp,
         out: torch.Tensor, gam: torch.Tensor, sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_valid: int,
         top_k: int, gated: bool, bm: int, gate_cap: float = 0.0, up_cap: float = 0.0, raw: bool = False,
         out_sorted: bool = False, amax_sorted: bool = False, out_rows: torch.Tensor | None = None,
         ring: int = RING, abl: int = 0, staged_min: int = STAGED_MIN_BLOCK_ROWS, pdl: bool | None = None,
         approx: bool = False) -> None:
    """One expert GEMM over ``moe_align`` blocks of ``bm`` rows: ``act`` the routed rows' activation
    values in sorted order (fp16 [blocks * bm, K]: ``block_quant_moe.gather_rows`` /
    ``quantize_sorted``; rows without a routed id are never read back), ``packed`` from
    ``pack_nib4``, ``rows`` the stack's weight rows. gated: interleaved gate / up rows -> the
    softcapped SwiGLU times the routing weight, ``rows / 2`` columns; else ``rows`` columns; both in
    ``out``'s dtype (bf16 or fp32). raw: the fp32 accumulators (no scales), for tests. approx: the
    SwiGLU on the approximate instructions (another build of the module).

    Row of ``out`` a block row is written to: its id (the flat (token, slot) index of
    ``sorted_ids``), or ``out_rows[position]`` (int32 [blocks * bm]) when given, or with
    out_sorted its position (block * bm + slot). ``act_amax`` is indexed by id // top_k (gated)
    or id, with amax_sorted by position."""
    e, rt, st, chunk = packed.shape
    assert chunk == CHUNK and packed.is_contiguous() and packed.data_ptr() % 16 == 0 and 1 <= bm <= MAX_BLOCK_ROWS
    assert sorted_ids.dtype == torch.int32 and expert_ids.dtype == torch.int32
    assert out.dtype in (torch.bfloat16, torch.float32) and (not raw or out.dtype == torch.float32)
    assert act.dtype == torch.float16 and act.is_contiguous() and act.data_ptr() % 16 == 0
    assert act.shape == (sorted_ids.numel(), st * KS) and sorted_ids.numel() == expert_ids.numel() * bm
    assert out_rows is None or (out_rows.dtype == torch.int32 and out_rows.numel() == sorted_ids.numel())
    mode = 0 if raw else (1 if gated else 2)
    row_bytes = out.stride(0) * out.element_size()
    staged = out.data_ptr() % 16 == 0 and row_bytes % 16 == 0 and out.stride(1) == 1
    _module(9, ring, abl, staged_min, PDL if pdl is None else pdl, approx and gated).hopper_moe_gemm(
        packed.data_ptr(), e * rt * st, act.data_ptr(), act.shape[0], sorted_ids.data_ptr(), expert_ids.data_ptr(),
        0 if out_rows is None else out_rows.data_ptr(), 0 if raw or act_amax is None else act_amax.data_ptr(),
        w_amax.data_ptr(), w_rcp.data_ptr(), gam.data_ptr(), out.data_ptr(), out.stride(0), st, rt, rows, bm,
        top_k if gated else 1, num_valid, e, expert_ids.numel(), mode, int(out_sorted), int(amax_sorted), int(staged),
        float(gate_cap), float(up_cap), out.dtype == torch.bfloat16, torch.cuda.current_stream(out.device).cuda_stream,
    )


def gemm8(act: torch.Tensor, packed: torch.Tensor, rows: int, out: torch.Tensor, gam: torch.Tensor,
          sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_valid: int, top_k: int, gated: bool, bm: int,
          gate_cap: float = 0.0, up_cap: float = 0.0, raw: bool = False, out_sorted: bool = False,
          split_stage: int = 0, staged_min: int = STAGED_MIN_BLOCK_ROWS, pdl: bool | None = None,
          approx: bool = False, act_one: bool = False) -> None:
    """``gemm`` for MXFP8 experts: ``act`` the routed rows' bf16 activation values in sorted order
    ([blocks * bm, K]), ``packed`` from ``pack_codes8``; no outer scales. Rows of ``out``: the ids, or
    with out_sorted the positions. split_stage > 0 (blocks of at most 8 rows): K summed in two parts,
    the stages before it and the rest, then added, as ``block_quant_moe._qmoe_codes8_kernel`` with split-K.
    act_one: ``act`` is one token's row [1, K], read by every block (one token: ``moe_align`` puts each
    block's one routed row at slot 0)."""
    e, rt, st, chunk = packed.shape
    assert chunk == CHUNK8 and packed.is_contiguous() and packed.data_ptr() % 16 == 0 and 1 <= bm <= MAX_BLOCK_ROWS
    assert sorted_ids.dtype == torch.int32 and expert_ids.dtype == torch.int32
    assert out.dtype in (torch.bfloat16, torch.float32) and (not raw or out.dtype == torch.float32)
    assert act.dtype == torch.bfloat16 and act.is_contiguous() and act.data_ptr() % 16 == 0
    assert act.shape == (1 if act_one else sorted_ids.numel(), st * KS)
    assert sorted_ids.numel() == expert_ids.numel() * bm and (not act_one or num_valid == top_k)
    assert split_stage == 0 or (bm <= 8 and 0 < split_stage < st)
    mode = 0 if raw else (1 if gated else 2)
    row_bytes = out.stride(0) * out.element_size()
    staged = out.data_ptr() % 16 == 0 and row_bytes % 16 == 0 and out.stride(1) == 1
    _module(9, RING, 0, staged_min, PDL if pdl is None else pdl, approx and gated).hopper_moe_gemm8(
        packed.data_ptr(), e * rt * st, act.data_ptr(), act.shape[0], sorted_ids.data_ptr(), expert_ids.data_ptr(),
        gam.data_ptr(), out.data_ptr(), out.stride(0), st, rt, rows, bm, top_k if gated else 1, num_valid, e,
        expert_ids.numel(), mode, int(out_sorted), int(staged), float(gate_cap), float(up_cap),
        out.dtype == torch.bfloat16, split_stage, int(act_one), torch.cuda.current_stream(out.device).cuda_stream,
    )


def quantize_sorted(x: torch.Tensor, sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_valid: int, bm: int,
                    num_experts: int, copies: int = 0, pdl: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``block_quant_moe.quantize_rows(x, "nvfp4", values=True)`` (the same values and row amax, bit
    for bit) written straight into the GEMM's activation rows in sorted order, fp16
    [blocks * bm, K].

    copies == 0: x [blocks * bm, K] holds rows in sorted order already (as the gate / up GEMM writes
    h with out_sorted); the positions without a routed id are skipped.
    copies == top_k: x [T, K] holds token rows; each is written at the positions of its top_k
    routed rows (ids token * top_k + slot).
    Returns (rows, row amax [rows of x]). x: bf16 or fp32, 16-byte aligned rows (``rows_ok``)."""
    n, k = x.shape
    cap = sorted_ids.numel()
    assert rows_ok(x) and k % 16 == 0 and 0 <= copies <= 8 and (copies or n == cap)
    out = torch.empty(cap, k, dtype=torch.float16, device=x.device)
    amax = torch.empty(n, dtype=torch.float32, device=x.device)
    pos = torch.empty(n * copies, dtype=torch.int32, device=x.device) if copies else None
    _module(pdl=PDL if pdl is None else pdl).hopper_moe_quant_rows(
        x.data_ptr(), x.stride(0) * x.element_size(), out.data_ptr(), amax.data_ptr(), sorted_ids.data_ptr(),
        expert_ids.data_ptr(), pos.data_ptr() if copies else 0, n, k, bm, copies, num_valid, num_experts, cap,
        x.dtype == torch.bfloat16, torch.cuda.current_stream(x.device).cuda_stream)
    return out, amax


def rows_ok(x: torch.Tensor) -> bool:
    """Rows ``quantize_sorted`` can read: bf16 / fp32, unit stride, 16-byte aligned."""
    return (x.dtype in (torch.bfloat16, torch.float32) and x.dim() == 2 and x.stride(1) == 1
            and x.data_ptr() % 16 == 0 and (x.stride(0) * x.element_size()) % 16 == 0)
