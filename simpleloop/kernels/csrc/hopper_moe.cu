// Hopper expert GEMMs at checkpoint precision (NVFP4 weights x NVFP4 activation values) from
// 4-bit weight codes, on wgmma (sm_90a):
//
//   acc[row, token] = sum_k (code value * block scale)[row, k] * act[token, k]      (fp32)
//
// Both factors are exact fp16 values (an E2M1 value times an e4m3 block scale has at most 6
// significant bits), so every product is the byte-code path's (block_quant_moe.py:
// _qmoe_codes8_kernel) and only the fp32 summation order could differ; the outer scales and the
// rest of the epilogue follow _qmoe_epilogue operation by operation (no fast math, no FMA
// contraction).
//
// One CTA of 16 warps computes 256 weight rows of one expert for one moe_align block of routed
// rows: four warpgroups of 64 weight rows, the weights on wgmma's A operand in registers (per warp
// the fragment of mma.sync's m16 tile), the block's rows on B in shared memory, K in stages of 64.
//
// Weights (kernels/hopper_moe.py: pack_nib4): a stage of a row tile is one contiguous 9216-byte
// chunk, 2048 words then 1024 e4m3 block scales, both in fragment order. Word (K step j, m16 tile
// m, warp pair w, lane l) holds the 8 codes of that thread's A fragment; per 16-bit half the
// 3-bit magnitude of register i sits at bit 3 i and its sign at bit 14, 13, 12, 15 (i = 0..3).
// Register i is that field moved to bits 11:9 and 15: an E2M1 value times 2^-14 read as fp16
// (magnitude index in the exponent's low bits; subnormal for 0 and 0.5, which the tensor cores
// take exactly). One fp16 multiply by the block scale makes it the byte-code path's operand
// times 2^-14, and the epilogue multiplies the accumulator by 2^14: 16 instructions per 8 codes.
//
// Activations: the routed rows in moe_align's sorted order (row = block * bm + slot) as fp16
// values, row-major [rows, K] in global memory. A stage of a block is a TMA box of N rows x 64 K
// with the 128-byte swizzle, which is wgmma's canonical K-major layout for B (8-row atoms of
// 1 KB, 16-byte chunks permuted by row): no bank conflicts, and the writers store whole rows.
//
// A stage is two TMA tensor copies (the weights chunk as a [36, 256]-byte box, the activation
// box) issued by thread 0 into a ring of stage buffers and completed on one mbarrier.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/array.h>
#include <tvm_ffi_utils.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>

namespace simpleloop {
namespace {

constexpr int THREADS = 512;                      // 16 warps: four warpgroups of 64 weight rows
constexpr int TILE_ROWS = 256;                    // weight rows per CTA
constexpr int KS = 64;                            // K per pipeline stage
constexpr int KSTEPS = KS / 16;                   // MMA K steps per stage
constexpr int CODE_BYTES = TILE_ROWS * KS / 2;    // 8192
constexpr int SCALE_BYTES = TILE_ROWS * KS / 16;  // 1024
constexpr int CHUNK = CODE_BYTES + SCALE_BYTES;   // 9216 = 36 x 256: the weights box
constexpr int ROW_BYTES = KS * 2;                 // 128: one activation row of a stage (the swizzle span)
// MXFP8 (F8): one e4m3 byte per code and an e8m0 exponent per 32 codes; the chunk (66 x 256 bytes) takes 17 KB of a
// stage buffer, so that the activation box after it starts on a 1 KB boundary
constexpr int CODE_BYTES8 = TILE_ROWS * KS;           // 16384
constexpr int SCALE_BYTES8 = TILE_ROWS * KS / 32;     // 512
constexpr int CHUNK8 = CODE_BYTES8 + SCALE_BYTES8;    // 16896 = 66 x 256
constexpr int CHUNK8_SMEM = 17 * 1024;
#ifndef HM_RING
#define HM_RING 8
#endif
constexpr int RING = HM_RING;  // stage buffers (a power of two)
static_assert(RING >= 4 && (RING & (RING - 1)) == 0, "HM_RING: a power of two >= 4");
// Blocks of 64 rows (25-256 routed rows per expert: steps of about 448-4096 tokens of a 128-expert top-8 model)
// run two CTAs per SM: a ring of 4 stages (2 x 69 KB of shared memory) and two A register sets (one MMA group in
// flight beside the decode of the next K step). H200, Inkling 2 Mini's 44 NVFP4 MoE calls of a forward: 640-2048
// tokens 7-13% faster than the best of 32- and 128-row blocks (internal sweep; fetching the stages in pairs
// gained nothing). Other sizes: RING stages, one CTA per SM from 128 rows.
template <int NTOK, bool F8 = false>
constexpr int ring_of() {
  return F8 || NTOK == 64 ? 4 : RING;
}
template <bool F8>
constexpr int chunk_of() {  // weight bytes of a stage (TMA)
  return F8 ? CHUNK8 : CHUNK;
}
template <bool F8>
constexpr int chunk_smem() {  // shared memory before a stage's activation box
  return F8 ? CHUNK8_SMEM : CHUNK;
}
#ifndef HM_STAGED_MIN
#define HM_STAGED_MIN 64  // block rows from which the epilogue goes through shared memory
#endif
#ifndef HM_PDL
#define HM_PDL 0  // programmatic dependent launch: a kernel starts while the previous one drains and waits for it
#endif
#ifndef HM_ABL
#define HM_ABL 0  // timing ablations: 1 = fetch only (no decode, no MMA), 2 = no fetch after the first stages
#endif

enum Mode : int { RAW = 0, GATED = 1, DOWN = 2 };

struct Params {
  const int32_t* sorted;    // [blocks, bm] flat (token, slot) ids, >= num_valid: padding
  const int32_t* experts;   // [blocks], >= num_experts: unused
  const int32_t* out_rows;  // [blocks, bm] output row per block row, or null (see out_sorted)
  const float* act_amax;    // row amax (outer scale numerator), null: no outer scales (RAW)
  const float* w_amax;      // [E]
  const float* w_rcp;       // [1]
  const float* gam;         // [T * top_k] routing weights
  void* out;                // GATED: [rows, N / 2]; DOWN: [rows, N]; RAW: fp32 [rows, N]
  int64_t out_stride;       // elements per output row
  int stages, row_tiles, rows, bm, row_div, num_valid, num_experts, mode;
  int out_sorted;   // output row of a block row: 1 = its position (block * bm + slot), 0 = out_rows[position] or its id
  int amax_sorted;  // act_amax index: 1 = the position, 0 = id / row_div
  int staged;       // epilogue through shared memory (16-byte stores; the output rows are 16-byte aligned)
  float gate_cap, up_cap;
  bool out_bf16;
  int split_stage;  // F8, blocks of 8 rows: > 0 sums the stages before it and those from it apart, then the two
                    // (the Triton byte-code GEMM's split-K: block_quant_moe._splitk_fixup)
  int act_one;      // the activations are one row that every block reads at slot 0 (one token: each block holds one
                    // routed row, at slot 0; the box's other rows are TMA's zero fill and never stored)
};

// Entry of a kernel launched with programmatic stream serialization: wait for the previous
// kernel's writes, then let the next one start its prologue (as triton_ops._pdl_wait).
__device__ __forceinline__ void pdl_wait() {
#if HM_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ void mbar_init(uint32_t mbar, uint32_t arrivals) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar), "r"(arrivals));
}
__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::); }
__device__ __forceinline__ void mbar_expect(uint32_t mbar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(mbar), "r"(bytes));
}
// Wait for the phase of the given parity (try_wait with CUTLASS's suspend-time hint; without it, or spinning on
// test_wait, measured the same)
__device__ __forceinline__ void mbar_wait(uint32_t mbar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "HM_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@p bra HM_DONE;\n"
      "bra HM_WAIT;\n"
      "HM_DONE:\n"
      "}\n" ::"r"(mbar), "r"(parity), "r"(0x989680));
}
// A 2-D TMA box (x: the inner coordinate, y: the row) into shared memory, completed on mbar
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t mbar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
          dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(mbar)
      : "memory");
}
__device__ __forceinline__ void tma_prefetch_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
}

// The stage loop's addresses are shared-memory offsets held in registers: computed once (the
// compiler would rebuild them from the thread index at every stage) and read by ld.shared.
__device__ __forceinline__ uint32_t keep32(uint32_t x) {
  asm volatile("" : "+r"(x));
  return x;
}
__device__ __forceinline__ uint64_t keep64(uint64_t x) {
  asm volatile("" : "+l"(x));
  return x;
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint16_t lds_u16(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return static_cast<uint16_t>(v);
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("{mul.f16x2 %0, %1, %2;\n}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// two e4m3 bytes -> two fp16 (exact)
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t s) {
  uint32_t d;
  asm("{cvt.rn.f16x2.e4m3x2 %0, %1;\n}" : "=r"(d) : "h"(s));
  return d;
}

// One word of 8 codes and its scales (s[row g], s[row g + 8]) as fp16 -> one warp's A fragment:
// register 3 is in place, register 2 one shift away, registers 0 and 1 take a multiply
// ((x << 9) + (x << 1), (x << 6) + (x << 2): the two copies never meet in a bit).
__device__ __forceinline__ void decode1(uint32_t q, uint32_t h, uint32_t* a) {
  const uint32_t MS = 0x8E008E00u;
  const uint32_t lo = __byte_perm(h, h, 0x1010), hi = __byte_perm(h, h, 0x3232);
  const uint32_t x0 = ((q & 0x40074007u) * 514u) & MS;
  const uint32_t x1 = ((q & 0x20382038u) * 68u) & MS;
  const uint32_t x2 = (q << 3) & MS;
  const uint32_t x3 = q & MS;
  a[0] = hmul2(x0, lo);
  a[1] = hmul2(x1, hi);
  a[2] = hmul2(x2, lo);
  a[3] = hmul2(x3, hi);
}

// MXFP8: an e8m0 exponent as the Triton GEMM reads it (block_quant_moe._ue8m0: 0 -> 2^-127, 255 -> inf)
__device__ __forceinline__ float ue8m0(uint32_t ex) {
  return ex == 0 ? __uint_as_float(0x00400000u) : __uint_as_float(ex << 23);
}
__device__ __forceinline__ uint2 lds_u64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}
// two e4m3 codes times their block's scale -> bf16x2, as _qmoe_codes8_kernel forms the operand: the code as fp32
// (exact), one fp32 multiply, rounded to bf16 (exact unless the product leaves bf16's normal range)
__device__ __forceinline__ uint32_t e4m3x2_scaled_bf16x2(uint32_t q, float s) {
  const uint32_t h = e4m3x2_to_f16x2(static_cast<uint16_t>(q));
  float lo, hi;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(lo) : "h"(static_cast<uint16_t>(h)));
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(hi) : "h"(static_cast<uint16_t>(h >> 16)));
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(__fmul_rn(hi, s)), "f"(__fmul_rn(lo, s)));
  return d;
}
// MXFP8: the 8 codes of one thread's A fragment (pack_codes8: word x = rows g, g + 8 at K 2t, 2t + 1; word y = the
// same at K + 8) and the scales of rows g and g + 8 -> registers 0..3
__device__ __forceinline__ void decode8(uint2 w, float sg, float sg8, uint32_t* a) {
  a[0] = e4m3x2_scaled_bf16x2(w.x, sg);
  a[1] = e4m3x2_scaled_bf16x2(w.x >> 16, sg8);
  a[2] = e4m3x2_scaled_bf16x2(w.y, sg);
  a[3] = e4m3x2_scaled_bf16x2(w.y >> 16, sg8);
}

// MXFP8 with every exponent of the step at most 134: two e4m3 codes (bytes 0-1 of q with sel 0x9180,
// bytes 2-3 with 0xB3A2) -> bf16x2 holding code * 2^-120 exactly, e4m3's fields placed in bf16's (the sign; exponent e
// as 0000eeee; mantissa mmm0000): a normal code reads 1.mmm * 2^(e - 127), a subnormal one 0.mmm * 2^-126, zero 0.
// One bf16 multiply by 2^(exponent - 7) then rounds the exact product once, as cvt.rn.bf16x2.f32 rounds the exact fp32
// product in e4m3x2_scaled_bf16x2: the same bits (NaN codes 0x7F / 0xFF read as finite values here)
__device__ __forceinline__ uint32_t e4m3x2_bf16x2_fields(uint32_t q, uint32_t sel) {
  uint32_t z;  // halfword i: the code's sign replicated, the code
  asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(z) : "r"(q), "r"(sel));
  return (z & 0x087F087Fu) << 4;
}
__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// 2^(e - 7) as bf16 in both halves, e = exponent byte i of w (sel 0x4i4i; e <= 134)
__device__ __forceinline__ uint32_t pow2x2_bf16(uint32_t w, uint32_t sel) {
  uint32_t z;  // e in both halves
  asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(z) : "r"(w), "r"(sel));
  return z * 128u + 120u * 0x00800080u;
}
__device__ __forceinline__ void decode8f(uint2 w, uint32_t mg, uint32_t mg8, uint32_t* a) {
  a[0] = bf16x2_mul(e4m3x2_bf16x2_fields(w.x, 0x9180u), mg);
  a[1] = bf16x2_mul(e4m3x2_bf16x2_fields(w.x, 0xB3A2u), mg8);
  a[2] = bf16x2_mul(e4m3x2_bf16x2_fields(w.y, 0x9180u), mg);
  a[3] = bf16x2_mul(e4m3x2_bf16x2_fields(w.y, 0xB3A2u), mg8);
}

// fp32 -> bf16, round to nearest even: the integer rounding of triton_ops._round_to (intermediate
// roundings) and the hardware conversion of .to(bf16) (stores; it keeps NaNs NaN)
__device__ __forceinline__ uint32_t bf16_bits(float x) {
  const uint32_t b = __float_as_uint(x);
  return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float round_bf16(float x) { return __uint_as_float(bf16_bits(x) << 16); }
__device__ __forceinline__ uint16_t to_bf16(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

// x / cap as the IEEE division rounds it, without dividing for the softcaps in use
// (trtllm_moe._div_const): by 4 an exact scaling; by 25 the rounded reciprocal and one FMA
// correction, equal to the division on every float32 (hopper_moe_div_check counts all 2^32).
__device__ __forceinline__ float div_cap(float x, float cap) {
  if (cap == 4.0f) return x * 0.25f;
  if (cap == 25.0f) {
    const float q = x * 0.04f;
    const float r = fmaxf(fmaf(q, 25.0f, -x), -3.4028234663852886e38f);  // clamped: x infinite
    return fmaf(-r, 0.04f, q);
  }
  return x / cap;
}

// 1 / x, correctly rounded
__device__ __forceinline__ float rcp_rn(float x) {
  float d;
  asm("rcp.rn.f32 %0, %1;\n" : "=f"(d) : "f"(x));
  return d;
}

// tanh as the Triton epilogue computes it: Triton links libdevice with flush-to-zero, which reads
// a subnormal input as a zero of its sign; on every other input it is tanhf (B200: 17M inputs)
__device__ __forceinline__ float tanh_ftz(float x) {
  return tanhf(fabsf(x) < 1.17549435e-38f ? copysignf(0.0f, x) : x);
}

// swiglu_math="approx" (-DHM_APPROX=1): the tanh, the exponential and the reciprocal on the approximate
// instructions, sigmoid(x) = 1 / (1 + 2^(-x log2 e)) (the formula and the instruction sequence of vLLM's Inkling
// kernels: vllm/models/inkling2/nvidia/ops/activation.py, Apache-2.0, copyright the vLLM project's contributors)
#ifndef HM_APPROX
#define HM_APPROX 0
#endif
#if HM_APPROX
__device__ __forceinline__ float tanh_approx(float x) {
  float d;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(d) : "f"(x));
  return d;
}

__device__ __forceinline__ float sigmoid_approx(float x) {
  float t, d;
  asm("mul.rn.f32 %0, %1, 0fBFB8AA3B;\n" : "=f"(t) : "f"(x));
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(d) : "f"(t));
  asm("add.rn.f32 %0, %1, 0f3F800000;\n" : "=f"(t) : "f"(d));
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(d) : "f"(t));
  return d;
}
#endif

// _qmoe_epilogue's gated branch on one (gate, up) pair that already carries the outer scales:
// both rounded to the model dtype, ((cap_g tanh(g / cap_g)) sigmoid(g)) (cap_u tanh(u / cap_u)) gamma
__device__ __forceinline__ float capped_swiglu(float gate, float up, float gate_cap, float up_cap, float gam,
                                               bool bf16) {
  if (bf16) {
    gate = round_bf16(gate);
    up = round_bf16(up);
  }
#if HM_APPROX
  const float sig = sigmoid_approx(gate);
  const float h =
      ((gate_cap * tanh_approx(div_cap(gate, gate_cap))) * sig) * (up_cap * tanh_approx(div_cap(up, up_cap)));
#else
  const float sig = rcp_rn(1.0f + expf(-gate));
  const float h = ((gate_cap * tanh_ftz(div_cap(gate, gate_cap))) * sig) * (up_cap * tanh_ftz(div_cap(up, up_cap)));
#endif
  return h * gam;
}

// tests: float32 bit patterns [first, first + n) on which div_cap differs from the division (NaN equals NaN)
__global__ void div_check_kernel(uint32_t first, float cap, unsigned long long* bad) {
  const uint32_t bits = first + blockIdx.x * blockDim.x + threadIdx.x;
  const float x = __uint_as_float(bits);
  const float a = div_cap(x, cap), b = x / cap;
  if (__float_as_uint(a) != __float_as_uint(b) && !(a != a && b != b)) atomicAdd(bad, 1ull);
}

__global__ void swiglu_kernel(const float* gate, const float* up, const float* gam, float* out, int64_t n,
                              float gate_cap, float up_cap, bool bf16) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = capped_swiglu(gate[i], up[i], gate_cap, up_cap, gam[i], bf16);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void fence_operand(float& reg) { asm volatile("" : "+f"(reg) ::"memory"); }

// D[64, N] += A[64, 16] (registers) * B[16, N] (shared memory, descriptor) -> fp32: wgmma<N> on fp16 operands
// (NVFP4), wgmma_bf16<N> on bf16 ones (MXFP8)
#define SGL_HM_WGMMA(NAME, T) \
template <int N> \
__device__ __forceinline__ void NAME(float* d, const uint32_t* a, uint64_t desc_b); \
template <> \
__device__ __forceinline__ void NAME<8>(float* d, const uint32_t* a, uint64_t desc_b) { \
  asm volatile( \
      "{\n" \
      ".reg .pred p;\n" \
      "setp.ne.b32 p, %9, 0;\n" \
      "wgmma.mma_async.sync.aligned.m64n8k16.f32." T "." T " " \
      "{%0, %1, %2, %3}, " \
      "{%4, %5, %6, %7}, %8, p, 1, 1, 0;\n" \
      "}\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(1)); \
} \
template <> \
__device__ __forceinline__ void NAME<16>(float* d, const uint32_t* a, uint64_t desc_b) { \
  asm volatile( \
      "{\n" \
      ".reg .pred p;\n" \
      "setp.ne.b32 p, %13, 0;\n" \
      "wgmma.mma_async.sync.aligned.m64n16k16.f32." T "." T " " \
      "{%0, %1, %2, %3, %4, %5, %6, %7}, " \
      "{%8, %9, %10, %11}, %12, p, 1, 1, 0;\n" \
      "}\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(1)); \
} \
template <> \
__device__ __forceinline__ void NAME<32>(float* d, const uint32_t* a, uint64_t desc_b) { \
  asm volatile( \
      "{\n" \
      ".reg .pred p;\n" \
      "setp.ne.b32 p, %21, 0;\n" \
      "wgmma.mma_async.sync.aligned.m64n32k16.f32." T "." T " " \
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, " \
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n" \
      "}\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(1)); \
} \
template <> \
__device__ __forceinline__ void NAME<64>(float* d, const uint32_t* a, uint64_t desc_b) { \
  asm volatile( \
      "{\n" \
      ".reg .pred p;\n" \
      "setp.ne.b32 p, %37, 0;\n" \
      "wgmma.mma_async.sync.aligned.m64n64k16.f32." T "." T " " \
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, " \
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n" \
      "}\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(1)); \
} \
template <> \
__device__ __forceinline__ void NAME<128>(float* d, const uint32_t* a, uint64_t desc_b) { \
  asm volatile( \
      "{\n" \
      ".reg .pred p;\n" \
      "setp.ne.b32 p, %69, 0;\n" \
      "wgmma.mma_async.sync.aligned.m64n128k16.f32." T "." T " " \
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, " \
      "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n" \
      "}\n" \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(1)); \
}
SGL_HM_WGMMA(wgmma, "f16")
SGL_HM_WGMMA(wgmma_bf16, "bf16")
#undef SGL_HM_WGMMA

// NTOK: rows a block can hold = the wgmma's N. Up to 32, two CTAs share an SM (64 registers) and
// instruction issue is the limit: a stage decodes its four K steps, then issues its four MMAs as
// one group (the fewest instructions). Wider blocks keep N / 2 accumulators per thread and are
// bound by the tensor cores: every K step is its own group, decoded while the ones before it are
// in flight (128 rows: three, one CTA per SM; 64 rows: one, two CTAs per SM, see ring_of).
// F8: MXFP8 weights (pack_codes8: one e4m3 byte per code, fragment order, e8m0 scales) against bf16 activation
// values; the A fragments are _qmoe_codes8_kernel's operands (code times scale, rounded to bf16) and the MMAs run
// over K in its order, so the accumulators are its accumulators, bit for bit.
template <int NTOK, bool F8 = false>
__global__ void __launch_bounds__(THREADS, NTOK > 64 ? 1 : 2)
    hmoe_kernel(const Params p, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap amap) {
  constexpr bool BATCH = NTOK <= 32;
  constexpr int R = ring_of<NTOK, F8>();  // stage buffers
  constexpr int CF = chunk_of<F8>(), CS = chunk_smem<F8>();
  constexpr int R_LOG2 = R == 4 ? 2 : R == 8 ? 3 : R == 16 ? 4 : 5;
  constexpr int KD = NTOK == 64 ? 2 : KSTEPS;  // per-K-step groups: A register sets (K step j uses set j % KD)
  constexpr int LOOK = R - 2;  // stages fetched ahead: the MMAs in flight read the previous stage's buffer
  constexpr int ACT_BYTES = NTOK * ROW_BYTES;
  constexpr int STAGE_BYTES = CS + ACT_BYTES;
  static_assert(STAGE_BYTES % 1024 == 0, "the activation atoms must stay 1 KB aligned");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ int32_t s_ids[NTOK];
  __shared__ int32_t s_orow[NTOK];
  __shared__ float s_scale[NTOK];
  __shared__ float s_gam[NTOK];
  __shared__ int s_nt[4];
  __shared__ __align__(8) uint64_t s_mbar[R];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int blk = blockIdx.y, tile = blockIdx.x;
  // the 128-byte swizzle repeats every 1 KB: stage buffers start on 1 KB boundaries
  const uint32_t raw0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  uint8_t* smem = smem_raw + ((1024u - (raw0 & 1023u)) & 1023u);
  const uint32_t smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t mbar0 = static_cast<uint32_t>(__cvta_generic_to_shared(s_mbar));
  if (tid == 0) {
    tma_prefetch_map(&wmap);
    tma_prefetch_map(&amap);
  }
  pdl_wait();
  const int e = p.experts[blk];
  if (e >= p.num_experts) return;
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) mbar_init(mbar0 + 8 * r, 1);
    mbar_init_fence();
  }

  // ---- the block's rows (the first NTOK / 32 warps): ids, outer scales, output rows, groups of 8 in use
  if (tid < (NTOK < 32 ? 32 : NTOK)) {
    const int pos = blk * p.bm + tid;
    const int id = tid < p.bm ? p.sorted[pos] : p.num_valid;
    const bool ok = id >= 0 && id < p.num_valid;
    if (tid < NTOK) {
      float sc = 1.0f;
      int orow = 0;
      if (ok) {
        if (p.act_amax != nullptr) sc = (p.act_amax[p.amax_sorted ? pos : id / p.row_div] * p.w_amax[e]) * p.w_rcp[0];
        orow = p.out_sorted ? pos : (p.out_rows != nullptr ? p.out_rows[pos] : id);
      }
      s_ids[tid] = ok ? id : -1;
      s_scale[tid] = sc;
      s_gam[tid] = ok && p.mode == GATED ? p.gam[id] : 0.0f;  // (the gated epilogue's routing weights)
      s_orow[tid] = orow;
    }
    const unsigned mask = __ballot_sync(0xffffffffu, ok);
    if (lane == 0) s_nt[warp] = mask ? (32 - __clz(mask) + 7) / 8 + warp * 4 : 0;
  }
  __syncthreads();
  int ngroups = s_nt[0];
#pragma unroll
  for (int r = 1; r < NTOK / 32; ++r) ngroups = max(ngroups, s_nt[r]);
  if (ngroups == 0) return;

  // ---- sources: thread 0 issues both boxes of a stage (the weights chunk: 36 rows of 256 bytes of the
  // stack viewed as [chunks * 36, 256]; the block's NTOK activation rows over the stage's 64 K). Issuing a TMA copy
  // costs the thread about 470 cycles and every warp meets it at the next stage's barrier; issuing from two or
  // three warps at once measured slower.
  const int S = p.stages;
  const int wrow0 = (e * p.row_tiles + tile) * S * (CF / 256);
  const int arow0 = p.act_one ? 0 : blk * p.bm;
  auto fetch = [&](int s, int slot) {
    const uint32_t buf = smem0 + slot * STAGE_BYTES, mb = mbar0 + 8 * slot;
    mbar_expect(mb, CF + ACT_BYTES);
    tma_load(buf, &wmap, 0, wrow0 + s * (CF / 256), mb);
    tma_load(buf + CS, &amap, s * KS, arow0, mb);
  };
  if (tid == 0) {
    const int n0 = S < LOOK ? S : LOOK;
    for (int s = 0; s < n0; ++s) fetch(s, s);
  }

  float acc[NTOK / 2];
#pragma unroll
  for (int i = 0; i < NTOK / 2; ++i) acc[i] = 0.0f;
  constexpr bool SPLIT = F8 && NTOK == 8;
  float part[SPLIT ? NTOK / 2 : 1];
  uint32_t a[BATCH ? KSTEPS : KD][4];
  // word (K step j, m16 tile m, warp pair w): warp = 2 w + m; K steps 2048 bytes (words), 256 bytes (scales) apart
  const int wsel = (warp & 1) * 8 + (warp >> 1);
  const uint32_t word0 = keep32(smem0 + (wsel * 32 + lane) * 4);
  const uint32_t scale0 = keep32(smem0 + CODE_BYTES + (wsel * 8 + (lane >> 2)) * 2);
  // B descriptor, 128-byte swizzle K-major: start >> 4 (a K step 32 bytes further), leading offset 1
  // (unused), 1 KB between 8-row atoms, layout type 1
  const uint64_t desc0 = keep64(static_cast<uint64_t>((1ull << 62) | (static_cast<uint64_t>(1024 >> 4) << 32) |
                                                      (1ull << 16) | (((smem0 + CS) >> 4) & 0x3FFFu)));
  // F8: thread (warp, lane)'s 8 bytes of K step j at (16 j + warp) * 256 + lane * 8; the scales of its rows g, g + 8
  // (both 32-code blocks of the stage) in one word
  const uint32_t code8 = keep32(smem0 + (warp * 32 + lane) * 8);
  const uint32_t scale8 = keep32(smem0 + CODE_BYTES8 + (warp * 8 + (lane >> 2)) * 4);

#pragma unroll
  for (int i = 0; i < NTOK / 2; ++i) fence_operand(acc[i]);
  for (int s = 0; s < S; ++s) {
    __syncthreads();
#if HM_ABL != 2
    if (tid == 0 && s + LOOK < S) fetch(s + LOOK, (s + LOOK) & (R - 1));
    const uint32_t slot = s & (R - 1);
    mbar_wait(mbar0 + slot * 8, (s >> R_LOG2) & 1);
#else
    if (s < LOOK) mbar_wait(mbar0 + s * 8, 0);
    const uint32_t slot = s % LOOK;
#endif
    const uint32_t so = slot * STAGE_BYTES;  // a multiple of 1024
    const uint32_t wa = word0 + so, sa = scale0 + so;
    const uint64_t desc = desc0 + (so >> 4);
#if HM_ABL != 1
    if constexpr (F8) {
      if constexpr (SPLIT) {
        if (s == p.split_stage) {  // the second partial sum starts here
          wgmma_wait<0>();
#pragma unroll
          for (int i = 0; i < NTOK / 2; ++i) {
            fence_operand(acc[i]);
            part[i] = acc[i];
            acc[i] = 0.0f;
            fence_operand(acc[i]);
          }
        }
      }
      const uint32_t sw = lds_u32(scale8 + so);
      const uint32_t ca = code8 + so;
      // the stage's MMAs, decoding K step j into registers aj with dec(j, aj)
      auto stage8 = [&](auto&& dec) {
        if (BATCH) {
          wgmma_wait<0>();
#pragma unroll
          for (int j = 0; j < KSTEPS; ++j) dec(j, a[j]);
          wgmma_fence();
#pragma unroll
          for (int j = 0; j < KSTEPS; ++j) wgmma_bf16<NTOK>(acc, a[j], desc + 2 * j);
          wgmma_commit();
        } else {
#pragma unroll
          for (int j = 0; j < KSTEPS; ++j) {
            uint32_t* aj = a[j % KD];
            dec(j, aj);
            wgmma_fence();
            wgmma_bf16<NTOK>(acc, aj, desc + 2 * j);
            wgmma_commit();
            wgmma_wait<KD - 1>();
          }
        }
      };
      // the warp's exponents all at most 134 (any real checkpoint's): one bf16 multiply per code pair (16 instead of
      // 24 instructions per K step); else the fp32 products. The branch is per K step, so every warp of the
      // warpgroup issues the same wgmma instructions.
      const bool fast = !__any_sync(0xFFFFFFFFu, __vcmpgtu4(sw, 0x86868686u) != 0u);
      const uint32_t m0 = pow2x2_bf16(sw, 0x4040u), m1 = pow2x2_bf16(sw, 0x4141u), m2 = pow2x2_bf16(sw, 0x4242u),
                     m3 = pow2x2_bf16(sw, 0x4343u);
      stage8([&](int j, uint32_t* aj) {
        const uint2 w = lds_u64(ca + j * 4096);
        if (fast) {
          decode8f(w, j < 2 ? m0 : m1, j < 2 ? m2 : m3, aj);
        } else {
          const uint32_t sg = j < 2 ? sw : sw >> 8, sg8 = j < 2 ? sw >> 16 : sw >> 24;
          decode8(w, ue8m0(sg & 255u), ue8m0(sg8 & 255u), aj);
        }
      });
    } else if (BATCH) {
      wgmma_wait<0>();  // the previous stage's MMAs read these registers
#pragma unroll
      for (int j = 0; j < KSTEPS; ++j) decode1(lds_u32(wa + j * 2048), e4m3x2_to_f16x2(lds_u16(sa + j * 256)), a[j]);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < KSTEPS; ++j) wgmma<NTOK>(acc, a[j], desc + 2 * j);
      wgmma_commit();
    } else {
#pragma unroll
      for (int j = 0; j < KSTEPS; ++j) {
        uint32_t* aj = a[j % KD];
        decode1(lds_u32(wa + j * 2048), e4m3x2_to_f16x2(lds_u16(sa + j * 256)), aj);
        wgmma_fence();
        wgmma<NTOK>(acc, aj, desc + 2 * j);
        wgmma_commit();
        wgmma_wait<KD - 1>();
      }
    }
#else
    acc[0] += static_cast<float>(lds_u32(wa) & 1u) + static_cast<float>(lds_u16(sa) & 1u) +
              static_cast<float>(desc & 1u);
#endif
  }
  wgmma_wait<0>();
#pragma unroll
  for (int i = 0; i < NTOK / 2; ++i) fence_operand(acc[i]);
  if constexpr (SPLIT) {
    if (p.split_stage > 0) {  // (0 + first) + second, as the fixup sums the partials in split order
#pragma unroll
      for (int i = 0; i < NTOK / 2; ++i) acc[i] = __fadd_rn(__fadd_rn(0.0f, part[i]), acc[i]);
    }
  }

  // ---- epilogue. acc[4 q + i]: weight row 16 warp + lane / 4 (+ 8 for i >= 2), block row 8 q + 2 (lane % 4) + (i & 1).
  // GATED: gate and up rows interleave, so lanes exchange with lane ^ 4 and the even row groups
  // finish rows (g, g + 1), the odd ones rows (g + 7, g + 8).
  const int g = lane >> 2, t2 = (lane & 3) * 2;
  const bool gated = p.mode == GATED, even = (g & 1) == 0;
  const int lrow = warp * 16 + g;                                      // row within the tile (and + 8)
  const int lcol = (lrow - (g & 1) + (even ? 0 : 8)) >> 1;             // GATED: output column within the tile
  const int width = gated ? TILE_ROWS / 2 : TILE_ROWS;                 // output columns of a tile
  const int col0 = tile * width;
  const int ncols = min(width, (gated ? p.rows / 2 : p.rows) - col0);  // those inside the stack
  const bool half = p.mode != RAW && p.out_bf16;
  const bool staged = NTOK >= HM_STAGED_MIN && p.staged != 0;
  __syncthreads();  // staged: every warp is done with the stage buffers
#pragma unroll
  for (int q = 0; q < NTOK / 8; ++q) {
    if (q >= ngroups) continue;
    float c[4], o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = F8 ? acc[4 * q + i] : acc[4 * q + i] * 16384.0f;
    const int n0 = q * 8 + t2;
    const int id0 = s_ids[n0], id1 = s_ids[n0 + 1];
    const float sc0 = s_scale[n0], sc1 = s_scale[n0 + 1];
    float v[4];
    int vc[4];
    bool ok[4];
    if (gated) {
#pragma unroll
      for (int i = 0; i < 4; ++i) o[i] = __shfl_xor_sync(0xffffffffu, c[i], 4);
      const int sel = even ? 0 : 2;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int id = h ? id1 : id0;
        ok[h] = id >= 0 && lcol < ncols;
        ok[h + 2] = false;
        vc[h] = lcol;
        vc[h + 2] = 0;
        v[h + 2] = 0.0f;
        if (ok[h]) {
          const float sc = h ? sc1 : sc0;
          const float gate = (even ? c[sel + h] : o[sel + h]) * sc;
          const float up = (even ? o[sel + h] : c[sel + h]) * sc;
          v[h] = capped_swiglu(gate, up, p.gate_cap, p.up_cap, s_gam[n0 + h], p.out_bf16);
        } else {
          v[h] = 0.0f;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        vc[i] = lrow + (i >= 2 ? 8 : 0);
        ok[i] = ((i & 1) ? id1 : id0) >= 0 && vc[i] < ncols;
        v[i] = c[i] * ((i & 1) ? sc1 : sc0);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (!ok[i]) continue;
      const int n = n0 + (i & 1);
      if (staged) {
        if (half) {
          reinterpret_cast<uint16_t*>(smem)[n * width + vc[i]] = to_bf16(v[i]);
        } else {
          reinterpret_cast<float*>(smem)[n * width + vc[i]] = v[i];
        }
      } else {
        const int64_t at = static_cast<int64_t>(s_orow[n]) * p.out_stride + col0 + vc[i];
        if (half) {
          static_cast<uint16_t*>(p.out)[at] = to_bf16(v[i]);
        } else {
          static_cast<float*>(p.out)[at] = v[i];
        }
      }
    }
  }
  if (!staged) return;
  // ---- the tile [block rows, width] from shared memory to the output rows, 16 bytes at a time
  __syncthreads();
  const int es = half ? 2 : 4;
  const int pshift = 4 + (gated ? 0 : 1) + (half ? 0 : 1);  // log2 of a tile row's 16-byte pieces (width * es / 16)
  const int valid_bytes = ncols * es;
  for (int u = tid; u < (ngroups * 8) << pshift; u += THREADS) {
    const int n = u >> pshift, off = (u & ((1 << pshift) - 1)) * 16;
    if (s_ids[n] < 0 || off >= valid_bytes) continue;
    const uint8_t* src = smem + static_cast<int64_t>(n) * width * es + off;
    uint8_t* dst = static_cast<uint8_t*>(p.out) + (static_cast<int64_t>(s_orow[n]) * p.out_stride + col0) * es + off;
    if (off + 16 <= valid_bytes) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
      for (int b = 0; b < valid_bytes - off; ++b) dst[b] = src[b];
    }
  }
}

// ================================================================== activation quantizer
// quantize_rows(x, "nvfp4", values = True) (block_quant_moe.py: _nvfp4_blocks, operation by
// operation) written straight into the GEMM's activation rows in sorted order: one warp per input
// row, a thread per block of 16 values (32 blocks per pass over the row; first the row amax,
// then the blocks), each block stored as 32 contiguous bytes of every destination row.
struct QParams {
  const uint8_t* x;        // rows [rows, k] of bf16 or fp32, row_bytes apart
  __half* out;             // [positions, k]
  float* amax;             // [rows]
  const int32_t* pos;      // copies > 0: [rows * copies] the position of each copy of a row
  const int32_t* sorted;   // copies == 0: row = position (block * bm + slot); [rows] ids, >= num_valid: no row
  const int32_t* experts;  // copies == 0: [rows / bm], >= num_experts: unused block
  int64_t row_bytes;
  int rows, k, bm, copies, num_valid, num_experts;
  bool bf16;
};
constexpr int Q_WARPS = 4;
constexpr int Q_COPIES = 8;
constexpr float Q_FLT_MAX = 3.4028234663852886e38f;

// The E2M1 value nearest to y (0, .5, 1, 1.5, 2, 3, 4, 6: ties to even, saturating), with y's sign
// (-0 for a negative y that rounds to 0, as the reference's where(y < 0, -v, v)): adding and
// subtracting 2^22, 2^23 or 2^24 rounds |y| to a multiple of 0.5, 1 or 2, the grid's spacing
// below 2, below 4 and above. Equal to the seven-threshold form on every non-NaN float32
// (hopper_moe_e2m1_check).
__device__ __forceinline__ float e2m1_round(float y) {
  const float a = fabsf(y);
  const float c = a < 2.0f ? 4194304.0f : (a < 4.0f ? 8388608.0f : 16777216.0f);
  const float r = fminf((a + c) - c, 6.0f);
  return y < 0.0f ? -r : r;
}
__device__ __forceinline__ float e2m1_round_ref(float y) {  // block_quant_moe.py: _e2m1_index, _e2m1_value
  const float a = fabsf(y);
  const int i = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
  const float f = static_cast<float>(i);
  const float v = i <= 4 ? f * 0.5f : (i == 7 ? 6.0f : f - 2.0f);
  return y < 0.0f ? -v : v;
}
__global__ void e2m1_check_kernel(uint32_t first, unsigned long long* bad) {
  const uint32_t bits = first + blockIdx.x * blockDim.x + threadIdx.x;
  const float y = __uint_as_float(bits);
  if (y != y) return;
  if (__float_as_uint(e2m1_round(y)) != __float_as_uint(e2m1_round_ref(y))) atomicAdd(bad, 1ull);
}

// 16 consecutive values of a row as fp32 (bf16 widens exactly)
__device__ __forceinline__ void load16(const uint8_t* ptr, bool bf16, float* x) {
  if (bf16) {
    const uint4 a = *reinterpret_cast<const uint4*>(ptr), b = *reinterpret_cast<const uint4*>(ptr + 16);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[2 * i] = __uint_as_float(w[i] << 16);
      x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = *reinterpret_cast<const float4*>(ptr + 16 * i);
      x[4 * i] = v.x;
      x[4 * i + 1] = v.y;
      x[4 * i + 2] = v.z;
      x[4 * i + 3] = v.w;
    }
  }
}

__device__ __forceinline__ float max_abs16(const float* x) {
  float m = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
  return m;
}

// adjacent pairs, then pairs of pairs (the reference's order: _block_sum16)
__device__ __forceinline__ float sum16(const float* d) {
  float s[8], t[4];
#pragma unroll
  for (int i = 0; i < 8; ++i) s[i] = d[2 * i] + d[2 * i + 1];
#pragma unroll
  for (int i = 0; i < 4; ++i) t[i] = s[2 * i] + s[2 * i + 1];
  return (t[0] + t[1]) + (t[2] + t[3]);
}

__global__ void __launch_bounds__(Q_WARPS * 32) qrows_kernel(const QParams p) {
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * Q_WARPS + (threadIdx.x >> 5);
  pdl_wait();
  if (r >= p.rows) return;
  int dst[Q_COPIES];
  int nc = p.copies;
  if (nc == 0) {  // the row is a position: skip the ones without a routed row
    if (p.experts[r / p.bm] >= p.num_experts) return;
    const int id = p.sorted[r];
    if (id < 0 || id >= p.num_valid) return;
    dst[0] = r;
    nc = 1;
  } else {
#pragma unroll
    for (int c = 0; c < Q_COPIES; ++c) dst[c] = c < nc ? p.pos[static_cast<int64_t>(r) * nc + c] : 0;
  }
  const uint8_t* xr = p.x + static_cast<int64_t>(r) * p.row_bytes;
  const int blocks = p.k >> 4, bb = p.bf16 ? 32 : 64;  // blocks of 16 values, bytes per block
  float x[16];
  // ---- the row amax (non-negative floats order as their bit patterns)
  uint32_t mx = 0;
  for (int b0 = 0; b0 < blocks; b0 += 32) {
    uint32_t m = 0;
    if (b0 + lane < blocks) {
      load16(xr + static_cast<int64_t>(b0 + lane) * bb, p.bf16, x);
      m = __float_as_uint(max_abs16(x));
    }
    mx = max(mx, __reduce_max_sync(0xffffffffu, m));
  }
  const float amax = __uint_as_float(mx);
  if (lane == 0) p.amax[r] = amax;
  const float enc = fminf(1536.0f / amax, Q_FLT_MAX);
  const float dec = 1.0f / enc;
  const float outer = amax * static_cast<float>(1.0 / 1536.0);
  const float enc6 = enc * static_cast<float>(1.0 / 6.0), enc4 = enc * 0.25f;
  // ---- the blocks: each scaled to 6 and to 4, the smaller summed |error| wins
  for (int b0 = 0; b0 < blocks; b0 += 32) {
    const int b = b0 + lane;
    if (b >= blocks) continue;
    load16(xr + static_cast<int64_t>(b) * bb, p.bf16, x);
    const float bmax = max_abs16(x);
    const float s6 = fminf(bmax * enc6, 448.0f), s4 = fminf(bmax * enc4, 448.0f);
    uint16_t sc;  // two e4m3 bytes: s6 high, s4 low
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(sc) : "f"(s6), "f"(s4));
    const uint32_t sh = e4m3x2_to_f16x2(sc);
    float f6, f4;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(f4) : "h"(static_cast<uint16_t>(sh)));
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(f6) : "h"(static_cast<uint16_t>(sh >> 16)));
    const float inv6 = fminf(1.0f / (f6 * dec), Q_FLT_MAX), inv4 = fminf(1.0f / (f4 * dec), Q_FLT_MAX);
    float r6[16], r4[16], d6[16], d4[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      r6[i] = e2m1_round(x[i] * inv6);
      r4[i] = e2m1_round(x[i] * inv4);
      d6[i] = fabsf((r6[i] * f6) * outer - x[i]);
      d4[i] = fabsf((r4[i] * f4) * outer - x[i]);
    }
    const bool four = sum16(d4) < sum16(d6);
    const float f = four ? f4 : f6;
    uint32_t w[8];  // the 16 values as fp16 (exact), two per word
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float lo = (four ? r4[2 * i] : r6[2 * i]) * f, hi = (four ? r4[2 * i + 1] : r6[2 * i + 1]) * f;
      asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(w[i]) : "f"(hi), "f"(lo));
    }
    const uint4 lo4 = make_uint4(w[0], w[1], w[2], w[3]), hi4 = make_uint4(w[4], w[5], w[6], w[7]);
#pragma unroll
    for (int c = 0; c < Q_COPIES; ++c) {
      if (c >= nc) break;
      uint4* d = reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(dst[c]) * p.k + b * 16);
      d[0] = lo4;
      d[1] = hi4;
    }
  }
}

// pos[id]: the sorted position (block * bm + slot) of the routed row id
__global__ void pos_kernel(const int32_t* sorted, const int32_t* experts, int32_t* pos, int cap, int bm, int num_valid,
                           int num_experts) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  pdl_wait();
  if (p >= cap) return;
  if (experts[p / bm] >= num_experts) return;
  const int id = sorted[p];
  if (id < 0 || id >= num_valid) return;
  pos[id] = p;
}

template <int NTOK, bool F8 = false>
constexpr int smem_bytes() {
  // the stage ring and 1 KB to align it; the staged epilogue's tile [NTOK, 256] of fp32 fits in the ring
  constexpr int ring = ring_of<NTOK, F8>() * (chunk_smem<F8>() + NTOK * ROW_BYTES);
  static_assert(NTOK < HM_STAGED_MIN || NTOK * TILE_ROWS * 4 <= ring, "the staged epilogue's tile must fit in the stage ring");
  return ring + 1024;
}

// Launch configuration with programmatic stream serialization (the kernels call pdl_wait first)
struct Launch {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[1];
  Launch(dim3 grid, dim3 block, size_t smem, cudaStream_t stream) {
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = HM_PDL;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
};

template <int NTOK, bool F8 = false>
cudaError_t launch(const Params& p, const CUtensorMap& wmap, const CUtensorMap& amap, dim3 grid, cudaStream_t stream) {
  static const cudaError_t attr = cudaFuncSetAttribute(hmoe_kernel<NTOK, F8>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<NTOK, F8>());
  if (attr != cudaSuccess) return attr;
  Launch l(grid, dim3(THREADS), smem_bytes<NTOK, F8>(), stream);
  return cudaLaunchKernelEx(&l.cfg, hmoe_kernel<NTOK, F8>, p, wmap, amap);
}

// ---- TMA descriptors (cuTensorMapEncodeTiled from the driver, through the runtime: no -lcuda), cached:
// the weights' are fixed, the activations' repeat with the caching allocator
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiled encode_fn() {
  static EncodeTiled fn = nullptr;
  if (fn == nullptr) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q);
    TVM_FFI_ICHECK(e == cudaSuccess && q == cudaDriverEntryPointSuccess && ptr != nullptr)
        << "hopper_moe: cuTensorMapEncodeTiled unavailable";
    fn = reinterpret_cast<EncodeTiled>(ptr);
  }
  return fn;
}

// 2-D map [d1 rows, d0 elements] (rows stride_bytes apart), boxes of [b1, b0]; returned by value (the cache may
// be cleared by the next call)
CUtensorMap tensor_map(void* ptr, CUtensorMapDataType dt, uint64_t d0, uint64_t d1, uint64_t stride_bytes,
                              uint32_t b0, uint32_t b1, CUtensorMapSwizzle swz) {
  using Key = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, int, int>;
  static std::map<Key, CUtensorMap> cache;
  const Key key{reinterpret_cast<uint64_t>(ptr), d0, d1, stride_bytes, b0, b1, static_cast<int>(dt), static_cast<int>(swz)};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (cache.size() > 4096) cache.clear();
  CUtensorMap map;
  std::memset(&map, 0, sizeof(map));
  const cuuint64_t dims[2] = {d0, d1};
  const cuuint64_t strides[1] = {stride_bytes};
  const cuuint32_t box[2] = {b0, b1};
  const cuuint32_t estr[2] = {1, 1};
  const CUresult r = encode_fn()(&map, dt, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK(r == CUDA_SUCCESS) << "hopper_moe: cuTensorMapEncodeTiled failed (" << static_cast<int>(r) << ")";
  return cache.emplace(key, map).first->second;
}

int tile_rows(int64_t bm) { return bm <= 8 ? 8 : bm <= 16 ? 16 : bm <= 32 ? 32 : bm <= 64 ? 64 : 128; }

}  // namespace

// Pointers are device addresses (int64) of tensors the Python wrapper checked (dtype, layout, 16-byte
// alignment). w: pack_nib4's stack, w_chunks chunks of 9216 bytes; act: fp16 [act_rows, 64 stages].
void hopper_moe_gemm(int64_t w, int64_t w_chunks, int64_t act, int64_t act_rows, int64_t sorted, int64_t experts,
                     int64_t out_rows, int64_t act_amax, int64_t w_amax, int64_t w_rcp, int64_t gam, int64_t out,
                     int64_t out_stride, int64_t stages, int64_t row_tiles, int64_t rows, int64_t bm, int64_t row_div,
                     int64_t num_valid, int64_t num_experts, int64_t blocks, int64_t mode, int64_t out_sorted,
                     int64_t amax_sorted, int64_t staged, double gate_cap, double up_cap, bool out_bf16,
                     int64_t stream) {
  TVM_FFI_ICHECK(bm >= 1 && bm <= 128) << "hopper_moe_gemm: blocks of 1-128 rows, got " << bm;
  if (blocks == 0 || num_valid == 0) return;
  Params p;
  p.sorted = reinterpret_cast<const int32_t*>(sorted);
  p.experts = reinterpret_cast<const int32_t*>(experts);
  p.out_rows = reinterpret_cast<const int32_t*>(out_rows);
  p.act_amax = reinterpret_cast<const float*>(act_amax);
  p.w_amax = reinterpret_cast<const float*>(w_amax);
  p.w_rcp = reinterpret_cast<const float*>(w_rcp);
  p.gam = reinterpret_cast<const float*>(gam);
  p.out = reinterpret_cast<void*>(out);
  p.out_stride = out_stride;
  p.stages = static_cast<int>(stages);
  p.row_tiles = static_cast<int>(row_tiles);
  p.rows = static_cast<int>(rows);
  p.bm = static_cast<int>(bm);
  p.row_div = static_cast<int>(row_div);
  p.num_valid = static_cast<int>(num_valid);
  p.num_experts = static_cast<int>(num_experts);
  p.mode = static_cast<int>(mode);
  p.out_sorted = static_cast<int>(out_sorted);
  p.amax_sorted = static_cast<int>(amax_sorted);
  p.staged = static_cast<int>(staged);
  p.gate_cap = static_cast<float>(gate_cap);
  p.up_cap = static_cast<float>(up_cap);
  p.out_bf16 = out_bf16;
  p.split_stage = 0;
  const int ntok = tile_rows(bm);
  const uint64_t k = static_cast<uint64_t>(stages) * KS;
  const CUtensorMap wmap = tensor_map(reinterpret_cast<void*>(w), CU_TENSOR_MAP_DATA_TYPE_UINT8, 256,
                                      static_cast<uint64_t>(w_chunks) * (CHUNK / 256), 256, 256, CHUNK / 256,
                                      CU_TENSOR_MAP_SWIZZLE_NONE);
  const CUtensorMap amap = tensor_map(reinterpret_cast<void*>(act), CU_TENSOR_MAP_DATA_TYPE_FLOAT16, k,
                                      static_cast<uint64_t>(act_rows), k * 2, KS, ntok, CU_TENSOR_MAP_SWIZZLE_128B);
  const dim3 grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(blocks));
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const cudaError_t err = ntok == 8    ? launch<8>(p, wmap, amap, grid, s)
                          : ntok == 16 ? launch<16>(p, wmap, amap, grid, s)
                          : ntok == 32 ? launch<32>(p, wmap, amap, grid, s)
                          : ntok == 64 ? launch<64>(p, wmap, amap, grid, s)
                                       : launch<128>(p, wmap, amap, grid, s);
  TVM_FFI_ICHECK(err == cudaSuccess) << "hopper_moe_gemm launch: " << cudaGetErrorString(err);
}

// MXFP8: w is pack_codes8's stack (w_chunks chunks of 16896 bytes), act bf16 [act_rows, 64 stages] in sorted order;
// no outer scales. split_stage > 0 (blocks of 8 rows): the two partial sums of the Triton GEMM's split-K.
void hopper_moe_gemm8(int64_t w, int64_t w_chunks, int64_t act, int64_t act_rows, int64_t sorted, int64_t experts,
                      int64_t gam, int64_t out, int64_t out_stride, int64_t stages, int64_t row_tiles, int64_t rows,
                      int64_t bm, int64_t row_div, int64_t num_valid, int64_t num_experts, int64_t blocks,
                      int64_t mode, int64_t out_sorted, int64_t staged, double gate_cap, double up_cap, bool out_bf16,
                      int64_t split_stage, int64_t act_one, int64_t stream) {
  TVM_FFI_ICHECK(bm >= 1 && bm <= 128) << "hopper_moe_gemm8: blocks of 1-128 rows, got " << bm;
  const int ntok = tile_rows(bm);
  TVM_FFI_ICHECK(split_stage == 0 || (ntok == 8 && split_stage < stages)) << "hopper_moe_gemm8: split " << split_stage;
  if (blocks == 0 || num_valid == 0) return;
  Params p;
  std::memset(&p, 0, sizeof(p));
  p.sorted = reinterpret_cast<const int32_t*>(sorted);
  p.experts = reinterpret_cast<const int32_t*>(experts);
  p.gam = reinterpret_cast<const float*>(gam);
  p.out = reinterpret_cast<void*>(out);
  p.out_stride = out_stride;
  p.stages = static_cast<int>(stages);
  p.row_tiles = static_cast<int>(row_tiles);
  p.rows = static_cast<int>(rows);
  p.bm = static_cast<int>(bm);
  p.row_div = static_cast<int>(row_div);
  p.num_valid = static_cast<int>(num_valid);
  p.num_experts = static_cast<int>(num_experts);
  p.mode = static_cast<int>(mode);
  p.out_sorted = static_cast<int>(out_sorted);
  p.staged = static_cast<int>(staged);
  p.gate_cap = static_cast<float>(gate_cap);
  p.up_cap = static_cast<float>(up_cap);
  p.out_bf16 = out_bf16;
  p.split_stage = static_cast<int>(split_stage);
  p.act_one = static_cast<int>(act_one);
  const uint64_t k = static_cast<uint64_t>(stages) * KS;
  const CUtensorMap wmap = tensor_map(reinterpret_cast<void*>(w), CU_TENSOR_MAP_DATA_TYPE_UINT8, 256,
                                      static_cast<uint64_t>(w_chunks) * (CHUNK8 / 256), 256, 256, CHUNK8 / 256,
                                      CU_TENSOR_MAP_SWIZZLE_NONE);
  const CUtensorMap amap = tensor_map(reinterpret_cast<void*>(act), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k,
                                      static_cast<uint64_t>(act_rows), k * 2, KS, ntok, CU_TENSOR_MAP_SWIZZLE_128B);
  const dim3 grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(blocks));
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const cudaError_t err = ntok == 8    ? launch<8, true>(p, wmap, amap, grid, s)
                          : ntok == 16 ? launch<16, true>(p, wmap, amap, grid, s)
                          : ntok == 32 ? launch<32, true>(p, wmap, amap, grid, s)
                          : ntok == 64 ? launch<64, true>(p, wmap, amap, grid, s)
                                       : launch<128, true>(p, wmap, amap, grid, s);
  TVM_FFI_ICHECK(err == cudaSuccess) << "hopper_moe_gemm8 launch: " << cudaGetErrorString(err);
}

// The gated epilogue's arithmetic on fp32 arrays (tests: it must equal the Triton epilogue's)
void hopper_moe_swiglu(int64_t gate, int64_t up, int64_t gam, int64_t out, int64_t n, double gate_cap, double up_cap,
                       bool bf16, int64_t stream) {
  if (n == 0) return;
  swiglu_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const float*>(gate), reinterpret_cast<const float*>(up), reinterpret_cast<const float*>(gam),
      reinterpret_cast<float*>(out), n, static_cast<float>(gate_cap), static_cast<float>(up_cap), bf16);
  const cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "hopper_moe_swiglu launch: " << cudaGetErrorString(err);
}

namespace {
template <typename K, typename... A>
int64_t count_all(K kernel, A... args) {  // a check kernel over all 2^32 float32 bit patterns
  unsigned long long* bad = nullptr;
  TVM_FFI_ICHECK(cudaMalloc(&bad, sizeof(unsigned long long)) == cudaSuccess);
  TVM_FFI_ICHECK(cudaMemset(bad, 0, sizeof(unsigned long long)) == cudaSuccess);
  for (uint64_t first = 0; first < (1ull << 32); first += 1ull << 28) {
    kernel<<<1u << 20, 256>>>(static_cast<uint32_t>(first), args..., bad);
  }
  unsigned long long host = 0;
  const cudaError_t err = cudaMemcpy(&host, bad, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
  cudaFree(bad);
  TVM_FFI_ICHECK(err == cudaSuccess) << "hopper_moe check: " << cudaGetErrorString(err);
  return static_cast<int64_t>(host);
}
}  // namespace

// Number of float32 values on which div_cap(x, cap) is not x / cap, over all 2^32 bit patterns
int64_t hopper_moe_div_check(double cap) { return count_all(div_check_kernel, static_cast<float>(cap)); }

// Number of non-NaN float32 values on which e2m1_round is not the seven-threshold rounding
int64_t hopper_moe_e2m1_check() { return count_all(e2m1_check_kernel); }

// quantize_rows(x, "nvfp4", values = True) into the GEMM's sorted rows out [positions, k]. copies == 0:
// rows are positions (sorted / experts tell which hold a routed row), row r goes to position r.
// copies > 0: rows are tokens, row r goes to the positions of its ids r * copies + c (pos: int32
// scratch [rows * copies], filled here from sorted / experts [cap]).
void hopper_moe_quant_rows(int64_t x, int64_t row_bytes, int64_t out, int64_t amax, int64_t sorted, int64_t experts,
                           int64_t pos, int64_t rows, int64_t k, int64_t bm, int64_t copies, int64_t num_valid,
                           int64_t num_experts, int64_t cap, bool bf16, int64_t stream) {
  if (rows == 0) return;
  TVM_FFI_ICHECK(copies >= 0 && copies <= Q_COPIES && k % 16 == 0) << "hopper_moe_quant_rows: copies " << copies;
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  QParams p;
  p.x = reinterpret_cast<const uint8_t*>(x);
  p.out = reinterpret_cast<__half*>(out);
  p.amax = reinterpret_cast<float*>(amax);
  p.pos = copies ? reinterpret_cast<const int32_t*>(pos) : nullptr;
  p.sorted = reinterpret_cast<const int32_t*>(sorted);
  p.experts = reinterpret_cast<const int32_t*>(experts);
  p.row_bytes = row_bytes;
  p.rows = static_cast<int>(rows);
  p.k = static_cast<int>(k);
  p.bm = static_cast<int>(bm);
  p.copies = static_cast<int>(copies);
  p.num_valid = static_cast<int>(num_valid);
  p.num_experts = static_cast<int>(num_experts);
  p.bf16 = bf16;
  cudaError_t err = cudaSuccess;
  if (copies) {
    Launch l(dim3(static_cast<unsigned>((cap + 255) / 256)), dim3(256), 0, s);
    err = cudaLaunchKernelEx(&l.cfg, pos_kernel, p.sorted, p.experts, reinterpret_cast<int32_t*>(pos),
                             static_cast<int>(cap), p.bm, p.num_valid, p.num_experts);
  }
  if (err == cudaSuccess) {
    Launch l(dim3(static_cast<unsigned>((rows + Q_WARPS - 1) / Q_WARPS)), dim3(Q_WARPS * 32), 0, s);
    err = cudaLaunchKernelEx(&l.cfg, qrows_kernel, p);
  }
  TVM_FFI_ICHECK(err == cudaSuccess) << "hopper_moe_quant_rows launch: " << cudaGetErrorString(err);
}

// [registers per thread, local bytes, resident CTAs per SM] of the GEMM kernel for blocks of n rows (8 .. 128);
// f8: the MXFP8 build
tvm::ffi::Array<int64_t> hopper_moe_attrs(int64_t n, bool f8) {
  cudaFuncAttributes a{};
  int per_sm = 0;
  cudaError_t err = cudaErrorInvalidValue;
#define SGL_HM_ATTR(N, F)                                                                                         \
  if (n == N && f8 == F) {                                                                                        \
    err = cudaFuncSetAttribute(hmoe_kernel<N, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<N, F>()); \
    if (err == cudaSuccess) err = cudaFuncGetAttributes(&a, hmoe_kernel<N, F>);                                   \
    if (err == cudaSuccess)                                                                                       \
      err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hmoe_kernel<N, F>, THREADS, smem_bytes<N, F>()); \
  }
  SGL_HM_ATTR(8, false) SGL_HM_ATTR(16, false) SGL_HM_ATTR(32, false) SGL_HM_ATTR(64, false) SGL_HM_ATTR(128, false)
  SGL_HM_ATTR(8, true) SGL_HM_ATTR(16, true) SGL_HM_ATTR(32, true) SGL_HM_ATTR(64, true) SGL_HM_ATTR(128, true)
#undef SGL_HM_ATTR
  TVM_FFI_ICHECK(err == cudaSuccess) << "hopper_moe_attrs: " << cudaGetErrorString(err);
  tvm::ffi::Array<int64_t> out;
  out.push_back(a.numRegs);
  out.push_back(static_cast<int64_t>(a.localSizeBytes));
  out.push_back(per_sm);
  return out;
}

}  // namespace simpleloop

TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_gemm, simpleloop::hopper_moe_gemm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_gemm8, simpleloop::hopper_moe_gemm8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_attrs, simpleloop::hopper_moe_attrs);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_swiglu, simpleloop::hopper_moe_swiglu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_div_check, simpleloop::hopper_moe_div_check);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_quant_rows, simpleloop::hopper_moe_quant_rows);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hopper_moe_e2m1_check, simpleloop::hopper_moe_e2m1_check);
