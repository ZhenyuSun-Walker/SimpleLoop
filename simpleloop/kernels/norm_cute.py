"""Fused residual add + RMSNorm for decode-size batches (compute capability 9 and 10): FlashInfer's CuTe DSL kernel
(``flashinfer/norm/kernels/fused_add_rmsnorm.py``, Apache-2.0) with its arithmetic unchanged, rearranged for the PDL
chain of a decode graph.

FlashInfer's kernel waits for its predecessor (``griddepcontrol.wait``) before it loads anything, and lets its
dependent launch only after its last store. In a decode step every one of these calls is on the critical path
(Nanbeige: 88 per step, 3.3 us each at batch 16-64 on B200, against microseconds of data), so this variant:

* loads the norm weight and the residual row before the wait. No kernel of the step writes the weight. The residual
  was written by the norm before it, and between the two there is always a kernel that waits for its predecessor
  before it lets its dependent launch (the SiLU-and-mul before the input norm: ours at decode sizes, layers/basic.py,
  FlashInfer's above, which triggers at its end; our rope + KV store before the post-attention norm,
  ``triton_ops._pdl_wait``).
  Each kernel launches only once the one before it has triggered, so when this norm launches that kernel has passed
  its wait, and everything before it, the residual's writer included, has finished (``RMSNorm.forward``'s
  ``residual_ready``: the models pass it where the rope + KV store is fused). A layer split hands the residual to the
  next device by a copy that the destination stream waits for with an event (PyTorch's cross-device copy; a memcpy
  node between graph segments), a full dependency;
* lets its dependent launch right after the wait: the GEMM after it starts streaming its weight while the norm runs
  (FlashInfer's low-M GEMMs load their weights before their own wait).

Rows are one warp (``threads_per_row``: hidden size up to 3072) or several (FlashInfer's block reduction), never a
cluster of CTAs (``cluster_n == 1``, which holds for every hidden size up to tens of thousands). The values are
FlashInfer's: the same helpers (``row_reduce_sum_multirow``) on the same thread-value layout, the loads only moved
(``tests/test_dense_decode_kernels.py`` compares both kernels bit for bit)."""

# (no ``from __future__ import annotations``: CuTe DSL evaluates the kernels' annotations against the module's
# globals, and cute is imported inside ``_build_class``)
import functools
import math
import os

import torch

# decode-size rows only (the variant is for the latency of a decode step; prefill keeps FlashInfer's kernel)
MAX_ROWS = int(os.environ.get("SIMPLELOOP_NORM_PDL_ROWS", "256"))
ON = os.environ.get("SIMPLELOOP_NORM_PDL", "1") == "1"
ARCHS = (9, 10)  # (H200: FlashInfer's CuTe DSL kernel too, the same arithmetic; bit for bit in the tests)


@functools.cache
def _arch_ok(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] in ARCHS


@functools.cache
def _importable() -> bool:
    try:
        import cutlass  # noqa: F401

        from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def usable(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``fused_add_rmsnorm`` takes these operands (else FlashInfer's own call)."""
    return (ON and x.is_cuda and x.dim() == 2 and 0 < x.shape[0] <= MAX_ROWS and x.dtype in (torch.bfloat16, torch.float16)
            and residual.dtype == x.dtype and weight.dtype == x.dtype and x.is_contiguous() and residual.is_contiguous()
            and weight.is_contiguous() and _arch_ok(x.device.index if x.device.index is not None else 0) and _importable()
            and _kernel_for(x.dtype, x.shape[1], x.device.index or 0) is not None)


def _build_class():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int64
    from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
    from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
    from flashinfer.norm.utils import predicate_k, row_reduce_sum_multirow

    class PdlFusedAddRMSNormKernel(FusedAddRMSNormKernel):
        """``FusedAddRMSNormKernel`` with the residual and weight loaded before the PDL wait and the dependent
        launched right after it."""

        @cute.jit
        def __call__(self, mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor, M: Int64, eps: Float32, stream):
            tv_shape, tv_stride = RMSNormKernel._make_tv_layout(
                self.threads_per_row, self.rows_per_block, self.vec_size, self.num_vec_blocks)
            tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
            tiler_mn = (self.rows_per_block, self.cols_per_tile)
            self.kernel(mX, mR, mW, M, eps, tv_layout, tiler_mn).launch(
                grid=[cute.ceil_div(M, self.rows_per_block), 1, 1],
                block=[self.num_threads, 1, 1],
                smem=self.rows_per_block * self.warps_per_row * 4,
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor, M: Int64, eps: Float32,
                   tv_layout: cute.Layout, tiler_mn: cute.Shape):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()

            H = self.H
            copy_bits = self.copy_bits
            threads_per_row = tv_layout.shape[0][0]
            rows_per_block = tiler_mn[0]
            warps_per_row = max(threads_per_row // 32, 1)

            smem = cutlass.utils.SmemAllocator()
            reduction_buffer = smem.allocate_tensor(
                Float32, cute.make_layout((rows_per_block, warps_per_row)), byte_alignment=4)

            idX = cute.make_identity_tensor(mX.shape)
            gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
            gR = cute.local_tile(mR, tiler_mn, (bidx, 0))
            cX = cute.local_tile(idX, tiler_mn, (bidx, 0))
            mW_2d = cute.make_tensor(mW.iterator, cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,))))
            gW = cute.local_tile(mW_2d, tiler_mn, (0, 0))

            copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits)
            tiled_copy = cute.make_tiled_copy(copy_atom, tv_layout, tiler_mn)
            thr_copy = tiled_copy.get_slice(tidx)

            tXgX = thr_copy.partition_S(gX)
            tXcX = thr_copy.partition_S(cX)
            tXrX = cute.make_fragment_like(tXgX)
            tRgR = thr_copy.partition_S(gR)
            tRrR = cute.make_fragment_like(tRgR)
            tWgW = thr_copy.partition_S(gW)
            tWrW = cute.make_fragment_like(tWgW)
            tXgO = thr_copy.partition_D(gX)
            tRgO = thr_copy.partition_D(gR)
            tXrO = cute.make_fragment_like(tXgO)

            tXpX = predicate_k(tXcX, limit=H)
            row_coord = tXcX[(0, 0), 0, 0]
            row_in_bounds = row_coord[0] < M

            # ===== before the wait: what the predecessor does not write =====
            tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))
            tRrR.store(cute.zeros_like(tRrR, dtype=mR.element_type))
            if row_in_bounds:
                cute.copy(copy_atom, tRgR, tRrR, pred=tXpX)
            cute.copy(copy_atom, tWgW, tWrW, pred=tXpX)

            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

            if row_in_bounds:
                cute.copy(copy_atom, tXgX, tXrX, pred=tXpX)

            # ===== FlashInfer's arithmetic =====
            x_in = tXrX.load().to(Float32)
            r_in = tRrR.load().to(Float32)
            h = x_in + r_in
            tXrO.store(h.to(mR.element_type))
            if row_in_bounds:
                cute.copy(copy_atom, tXrO, tRgO, pred=tXpX)
            h_sq = h * h
            sum_sq = row_reduce_sum_multirow(h_sq, threads_per_row, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(H)
            rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
            cute.arch.barrier()
            w = tWrW.load().to(Float32)
            y = h * rstd * (w + Float32(self.weight_bias))
            tXrO.store(y.to(mX.element_type))
            if row_in_bounds:
                cute.copy(copy_atom, tXrO, tXgO, pred=tXpX)

    return PdlFusedAddRMSNormKernel


@functools.cache
def _kernel_class():
    return _build_class()


@functools.cache
def _kernel_for(dtype: torch.dtype, hidden: int, device_index: int):
    """The compiled kernel for rows of ``hidden`` values (None where FlashInfer's kernel would use a cluster of CTAs,
    the layout needs more than one tile of a row per thread block, or the build fails: FlashInfer's own call then)."""
    try:
        return _compile_kernel(dtype, hidden, device_index)
    except Exception:  # noqa: BLE001  (a CuTe DSL / FlashInfer version this code was not written against)
        import logging

        logging.getLogger(__name__).warning("CuTe fused add + RMSNorm unavailable for %s x %d: FlashInfer's kernel instead",
                                            dtype, hidden, exc_info=True)
        return None


def _compile_kernel(dtype: torch.dtype, hidden: int, device_index: int):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int64
    from flashinfer.norm.utils import get_cutlass_dtype, get_sm_version, _torch_dtype_to_str

    cdt = get_cutlass_dtype(_torch_dtype_to_str(dtype))
    with torch.cuda.device(device_index):
        obj = _kernel_class()(cdt, hidden, 0.0, sm_version=get_sm_version(torch.device("cuda", device_index)))
    if obj.cluster_n != 1 or obj.cols_per_tile < hidden or obj.copy_bits < 32:
        return None
    sym_m = cute.sym_int(64)
    align = math.gcd(128, hidden * (cdt.width // 8))
    x_fake = cute.runtime.make_fake_compact_tensor(cdt, (sym_m, hidden), stride_order=(1, 0), assumed_align=align)
    r_fake = cute.runtime.make_fake_compact_tensor(cdt, (sym_m, hidden), stride_order=(1, 0), assumed_align=align)
    w_fake = cute.runtime.make_fake_compact_tensor(cdt, (hidden,), assumed_align=16)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    del cutlass
    return cute.compile(obj, x_fake, r_fake, w_fake, Int64(1), Float32(1e-6), stream_fake, options="--enable-tvm-ffi")


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    """``residual += x; x = rmsnorm(residual) * weight`` in place (FlashInfer's ``fused_add_rmsnorm``), for operands
    ``usable`` accepts."""
    _kernel_for(x.dtype, x.shape[1], x.device.index or 0)(x, residual, weight, x.shape[0], eps)
