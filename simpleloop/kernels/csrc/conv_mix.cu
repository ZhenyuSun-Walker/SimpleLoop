// Inkling 2 Mini: a hidden-stream short conv (+ residual) fused with the AttnRes mix that
// reads its output, one kernel per sublayer boundary instead of two:
//   out  = res + round(conv(x))                      (written, the next residual)
//   mix  = sum_b softmax_b(q . norm(x_b)) * x_b      over [blocks..., out]
//   and the mix's consumers: its RMSNorm times norm weights (bf16), or the fp32 mix plus
//   its unweighted RMSNorm (the message path).
// The numerics follow conv_residual + attn_res in kernels/inkling_triton.py: the conv's
// input (or the top-k sum of expert rows) rounded to the state dtype, taps accumulated in
// lag order, the conv output rounded to bf16 before the residual add, fp32 everywhere else.
//
// One CTA runs BT consecutive tokens with every channel (8 per thread), so a token's stack is
// read once and stays in registers between its dots and its mix. The kernel is bound by the
// latency of what a token waits for, not by its arithmetic or its traffic (a warp issues in
// order and waits for what an instruction reads), so:
//   * what does not change from token to token stays out of global memory: the conv taps and
//     norm weights (bf16 model weights) and the query are copied into shared memory once per
//     CTA. Read where they were used, each tap load was a cache miss the next instruction
//     waited for, eight in a row per token (40% of the first version's time);
//   * the tokens' indices (and the top-k row indices) are staged once per CTA, so no load waits
//     for an index load, and every global load of a token is issued before its first use;
//   * from 3 tokens per CTA, the rows of token i + 1 are prefetched into L2 while token i
//     computes, and the first token's while the CTA copies its tables (Params::pf; 8-14% at
//     8192 tokens);
//   * a token's reductions over the channels go through shared memory: every thread stores its
//     partial sums, one warp adds them up (a lane loads its nine threads' partials of two rows
//     at once, then all values go through one shuffle butterfly), runs the depth softmax and
//     publishes the coefficients: two barriers per token (about 30 ns together);
//   * the output norm of token i is reduced together with the dots of token i + 1, its fp32
//     mixes waiting in shared memory, so it adds no barrier of its own;
//   * the conv window is a ring of the last KW - 1 inputs per thread in shared memory.
// Registers are the other constraint (72 at three CTAs per SM, 96 at two: a spill is local-memory
// traffic on the critical path), so packed rows are unpacked element by element where they are
// used and the loop carries as little as possible.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/array.h>
#include <tvm_ffi_utils.h>

#include <cstdint>

namespace simpleloop {
namespace {

constexpr int VEC = 8;  // channels per thread
constexpr int KW = 4;   // conv taps (the lag order below assumes 4)
constexpr int MAX_THREADS = 288;  // 8 channels each: C <= 2304 (Inkling 2 Mini)
constexpr int NW = MAX_THREADS / 32;  // warps per CTA (always launched full width)
constexpr int BT_MAX = 64;  // tokens per CTA (their indices are staged in shared memory)
// CTAs per SM the register budget is set for, by query count
#ifndef CM_MIN_BLOCKS1
#define CM_MIN_BLOCKS1 3
#endif
#ifndef CM_MIN_BLOCKS3
#define CM_MIN_BLOCKS3 2
#endif
#ifndef CM_CONV_BLOCKS
#define CM_CONV_BLOCKS 3
#endif

struct Params {
  // conv input: x rows (bf16); with topk > 0 a token's input is the fp32 sum of topk rows,
  // x_rows[u * topk + k] (int32) when given, else u * x_stride_t + k * x_stride_k
  const __nv_bfloat16* x;
  const int32_t* x_rows;
  int64_t x_stride_t, x_stride_k;
  int topk;
  __nv_bfloat16* state;   // [rows, C]
  const int64_t* slots;   // [T, KW]: state row of the token j steps back
  const int64_t* pos;     // [T]
  const int32_t* ext;     // [T]: index of the token among its request's tokens in this forward
  const int64_t* loc;     // [T]: state row receiving this token's conv input
  const __nv_bfloat16* taps;  // [C, KW], taps[c * KW + (KW - 1 - j)] multiplies lag j
  float div;
  const void* res;        // [T, C] fp32 / bf16, or null
  int64_t res_stride;
  bool res_bf16;
  void* out;              // [T, C] fp32 / bf16
  int64_t out_stride;
  bool out_bf16;
  // attn_res over [blocks..., out]
  const __nv_bfloat16* blk;
  int64_t blk_stride_t, blk_stride_b;
  const float* qry;       // [NQ, C] fp32
  const __nv_bfloat16* norm_w;  // [NQ, C] or null
  float* out32;           // [NQ, T, C] or null
  int64_t o32_q, o32_t;
  __nv_bfloat16* out_n;   // or null
  int64_t on_q, on_t;
  int rep;                // copies of out_n written, on_q apart (one query feeding several streams)
  __nv_bfloat16* out_w;   // or null
  int64_t ow_q, ow_t;
  float scale, eps, norm_eps;
  int64_t T;
  int C;
  int bt;
  int pf;  // prefetch distance: the rows of token it + pf start their way while token it computes (0: off)
};

__device__ __forceinline__ uint4 ld16(const void* p) { return *reinterpret_cast<const uint4*>(p); }

// the cache line of p on its way from memory (nothing waits for it)
__device__ __forceinline__ void prefetch(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }

// element pair e (channels 2e, 2e + 1) of 8 packed bf16; a bf16 is the high half of its fp32
__device__ __forceinline__ unsigned word(const uint4& u, int e) { return e == 0 ? u.x : e == 1 ? u.y : e == 2 ? u.z : u.w; }
__device__ __forceinline__ float lo16(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(unsigned w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float elem(const uint4& u, int i) { return (i & 1) ? hi16(word(u, i >> 1)) : lo16(word(u, i >> 1)); }

// two fp32 -> a bf16 pair (round to nearest even), as a word
__device__ __forceinline__ unsigned pack2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ uint4 pack8(const float (&v)[VEC]) {
  return make_uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7]));
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[VEC]) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void store_f32x8(float* p, const float (&v)[VEC]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// x / d as the Triton conv kernels compute it (``div.full.f32``: Triton's fp32 division)
__device__ __forceinline__ float div_full(float x, float d) {
  float q;
  asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(x), "f"(d));
  return q;
}

// conv input of token u for top-k, packed: the fp32 sum of its expert rows in rank order,
// rounded to bf16 like the reference's sum. ``staged``: the token's 8 row indices in shared
// memory (else they are read from x_rows).
__device__ __forceinline__ uint4 topk_packed(const Params& p, int64_t u, const int32_t* staged, int c0) {
  float v[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) v[i] = 0.f;
  if (p.topk == 8) {  // every row's load in flight at once
    uint4 r[8];
    if (p.x_rows) {
      const int32_t* rp = staged ? staged : p.x_rows + u * 8;
      const int4 a = *reinterpret_cast<const int4*>(rp);
      const int4 b = *reinterpret_cast<const int4*>(rp + 4);
      const int idx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) r[k] = ld16(p.x + static_cast<int64_t>(idx[k]) * p.C + c0);
    } else {
      const __nv_bfloat16* xp = p.x + u * p.x_stride_t + c0;
#pragma unroll
      for (int k = 0; k < 8; ++k) r[k] = ld16(xp + k * p.x_stride_k);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) v[i] += elem(r[k], i);
    }
  } else {
    for (int k = 0; k < p.topk; ++k) {
      const int64_t row = p.x_rows ? static_cast<int64_t>(p.x_rows[u * p.topk + k]) * p.C : u * p.x_stride_t + k * p.x_stride_k;
      const uint4 r = ld16(p.x + row + c0);
#pragma unroll
      for (int i = 0; i < VEC; ++i) v[i] += elem(r, i);
    }
  }
  return pack8(v);
}

// every row token t reads from global memory, prefetched. ``rows``: its 8 expert row indices
// (staged or in x_rows) when the conv input is a sum of rows
template <int NBE>
__device__ __forceinline__ void prefetch_token(const Params& p, int64_t t, const int32_t* rows, int c0) {
#pragma unroll
  for (int b = 0; b < NBE - 1; ++b) prefetch(p.blk + t * p.blk_stride_t + b * p.blk_stride_b + c0);
  if (p.res) {
    if (p.res_bf16) {
      prefetch(static_cast<const __nv_bfloat16*>(p.res) + t * p.res_stride + c0);
    } else {
      prefetch(static_cast<const float*>(p.res) + t * p.res_stride + c0);
      prefetch(static_cast<const float*>(p.res) + t * p.res_stride + c0 + 4);
    }
  }
  if (p.topk == 0) {
    prefetch(p.x + t * p.x_stride_t + c0);
  } else if (p.topk == 8) {
    if (p.x_rows) {
#pragma unroll
      for (int k = 0; k < 8; ++k) prefetch(p.x + static_cast<int64_t>(rows[k]) * p.C + c0);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) prefetch(p.x + t * p.x_stride_t + k * p.x_stride_k + c0);
    }
  }
}

// the conv window of token t from scratch (the start of a CTA or of a request): rows in this
// forward (j <= ext), state rows of earlier positions, zeros before position 0. With wb the
// ring slot that token t's own input will take, lag KW - 1 sits in slot wb, the next lag in
// the next slot, lag 1 in the last.
__device__ __forceinline__ void load_window(const Params& p, int64_t t, int ext, int c0, int tid, int wb,
                                            uint4 (*win)[MAX_THREADS]) {
  const int64_t pos = p.pos[t];
  int slot = wb;
#pragma unroll
  for (int j = KW - 1; j >= 1; --j) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (j <= ext) v = p.topk == 0 ? ld16(p.x + (t - j) * p.x_stride_t + c0) : topk_packed(p, t - j, nullptr, c0);
    else if (pos - j >= 0) v = ld16(p.state + p.slots[t * KW + j] * p.C + c0);
    win[slot][tid] = v;
    slot = slot == KW - 2 ? 0 : slot + 1;
  }
}

// a lane's sum over its NW threads of query q's mix squares (o: the lane's row of s_osq)
template <int NQ>
__device__ __forceinline__ float sum_osq(const float4* o, int q) {
  if (NQ == 1) return ((((((((0.f + o[0].x) + o[0].y) + o[0].z) + o[0].w) + o[1].x) + o[1].y) + o[1].z) + o[1].w) + o[2].x;
  float a = 0.f;
#pragma unroll
  for (int j = 0; j < NW; ++j) a += q == 0 ? o[j].x : q == 1 ? o[j].y : o[j].z;
  return a;
}

// the RMSNorm outputs of token u from its stashed fp32 mixes and their norms
template <int NQ, bool TABLES>
__device__ __forceinline__ void emit_norm(const Params& p, int64_t u, int c0, const float (*mix)[VEC], const float* rn,
                                          const uint4* nw_tab, int nw_stride) {
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const float r = rn[q];
    float v[VEC];
    load_f32x8(mix[q], v);
#pragma unroll
    for (int i = 0; i < VEC; ++i) v[i] *= r;
    if (p.out_n) {
      const uint4 u8 = pack8(v);
      for (int k = 0; k < p.rep; ++k) *reinterpret_cast<uint4*>(p.out_n + (q + k) * p.on_q + u * p.on_t + c0) = u8;
    }
    if (p.out_w) {
      const uint4 nw = TABLES ? nw_tab[q * nw_stride] : ld16(p.norm_w + q * p.C + c0);
#pragma unroll
      for (int i = 0; i < VEC; ++i) v[i] = elem(nw, i) * v[i];
      *reinterpret_cast<uint4*>(p.out_w + q * p.ow_q + u * p.ow_t + c0) = pack8(v);
    }
  }
}

// MIX = false: the conv + residual alone (Params' AttnRes fields unused), for an MoE output a
// fused path deferred and no AttnRes reads in the same kernel: the same conv code, so the same
// outputs, and no barriers in the token loop
template <int NBE, int NQ, bool MIX = true>
__global__ void __launch_bounds__(MAX_THREADS, !MIX ? CM_CONV_BLOCKS : NQ == 3 ? CM_MIN_BLOCKS3 : CM_MIN_BLOCKS1)
    conv_mix_kernel(const Params p) {
  constexpr int NBK = NBE > 1 ? NBE - 1 : 1;
  constexpr int NP = NQ + 1;  // per stack row: its sum of squares and NQ dots (2 or 4 floats)
  constexpr int NO = NQ == 1 ? 1 : 4;
  // a lane of the reducing warp reads the partials of its NW threads side by side; padded so
  // that two-float partials load four at a time
  constexpr int NWP = NP == 2 ? 10 : NW;
  constexpr int NWO = NQ == 1 ? 12 : NW;
  constexpr int NL = NP == 2 ? NWP / 2 : NW;  // 16-byte loads per row and lane
  constexpr int NLO = NQ == 1 ? 3 : NW;
  constexpr int NV = NBE * NP + NQ;  // values the reducing warp folds per token
  constexpr int RG = NQ == 1 ? 2 : 1;  // rows whose partials the reducing warp loads at once
  constexpr bool OSQ_ALONE = RG > 1 && NBE % RG == 0;
  // one query: its vector and norm weight sit in shared memory too; three would not leave room
  // for two CTAs per SM, so they are read from global memory (the same lines for every token)
  constexpr bool TABLES = NQ == 1;
  constexpr int NT = TABLES ? NQ : 1, TT = TABLES ? MAX_THREADS : 1;
  static_assert(NQ == 1 || NQ == 3, "partials are stored as float2 / float4");
  __shared__ __align__(16) float s_part[MIX ? NBE : 1][32][MIX ? NWP : 1][NP];
  __shared__ __align__(16) float s_osq[32][MIX ? NWO : 1][NO];
  __shared__ __align__(16) float s_mix[MIX ? MAX_THREADS : 1][NQ][VEC];
  __shared__ __align__(16) uint4 s_win[KW - 1][MAX_THREADS];
  __shared__ __align__(16) uint4 s_taps[MAX_THREADS][4];  // channels 2e, 2e + 1: their KW taps each
  __shared__ __align__(16) float s_qry[MIX ? TT : 1][NT][VEC];
  __shared__ __align__(16) uint4 s_nw[MIX ? TT : 1][NT];
  __shared__ __align__(16) float s_coef[NQ][8];
  __shared__ __align__(16) float s_rn[4];
  __shared__ __align__(16) int64_t s_loc[BT_MAX];
  __shared__ __align__(16) int32_t s_ext[BT_MAX];
  __shared__ __align__(16) int32_t s_rows[BT_MAX * 8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool reducer = tid < 32;
  const int c0 = tid * VEC;
  const bool act = c0 < p.C;
  const float inv_c = 1.f / static_cast<float>(p.C);
  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * p.bt;
  const int nt = static_cast<int>(min(static_cast<int64_t>(p.bt), p.T - t0));
  const bool need_norm = p.out_n || p.out_w;
  const bool staged_rows = p.x_rows && p.topk == 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  // ---- once per CTA: its tokens' indices, the constant tables (the first tokens' rows on their
  // way meanwhile)
  if (act)
    for (int i = 0; i < p.pf && i < nt; ++i) prefetch_token<NBE>(p, t0 + i, p.x_rows + (t0 + i) * 8, c0);
  for (int i = tid; i < nt; i += MAX_THREADS) {
    // -1 - ext marks a token whose window is loaded from scratch: the CTA's first, and where
    // a request starts (its tokens are consecutive: ext counts up by one)
    const int e = p.ext[t0 + i];
    s_ext[i] = i == 0 || e != p.ext[t0 + i - 1] + 1 ? -1 - e : e;
    s_loc[i] = p.loc[t0 + i];
  }
  if (staged_rows)
    for (int i = tid; i < nt * 8; i += MAX_THREADS) s_rows[i] = p.x_rows[t0 * 8 + i];
  if (act) {
    uint4 tw[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) tw[e] = ld16(p.taps + (c0 + 2 * e) * KW);
#pragma unroll
    for (int e = 0; e < 4; ++e) s_taps[tid][e] = tw[e];
    if constexpr (MIX && TABLES) {
#pragma unroll
      for (int q = 0; q < NT; ++q) {
        float v[VEC];
        load_f32x8(p.qry + q * p.C + c0, v);
        store_f32x8(s_qry[tid][q], v);
        if (p.norm_w) s_nw[tid][q] = ld16(p.norm_w + q * p.C + c0);
      }
    }
  }
  if constexpr (MIX) {
    if (!act) {  // threads past C contribute zeros to every reduction
#pragma unroll
      for (int b = 0; b < NBE; ++b)
#pragma unroll
        for (int k = 0; k < NP; ++k) s_part[b][lane][warp][k] = 0.f;
#pragma unroll
      for (int q = 0; q < NO; ++q) s_osq[lane][warp][q] = 0.f;
    }
    if (reducer) {  // the padding slots
#pragma unroll
      for (int w = NW; w < NWP; ++w)
#pragma unroll
        for (int b = 0; b < NBE; ++b)
#pragma unroll
          for (int k = 0; k < NP; ++k) s_part[b][lane][w][k] = 0.f;
#pragma unroll
      for (int w = NW; w < NWO; ++w)
#pragma unroll
        for (int q = 0; q < NO; ++q) s_osq[lane][w][q] = 0.f;
    }
  }
  __syncthreads();

  // Iteration it convolves token it, mixes it, and writes the normalised outputs of token
  // it - 1, whose norm is reduced together with token it's dots.
  for (int it = 0; it < nt; ++it) {
    const int64_t t = t0 + it;
    const bool prev = it > 0 && need_norm;
    // ring slot the token's conv input will take (it holds lag KW - 1 until then)
    const int wb = it % (KW - 1);
    {  // the window slides along a request; it is loaded where the CTA or a request starts
      // (before the token's loads: nothing else is in registers then)
      const int e = s_ext[it];
      if (act && e < 0) load_window(p, t, -1 - e, c0, tid, wb, s_win);
    }
    uint4 bk[NBK];  // block rows, packed bf16
    float y[VEC];   // the conv output as stored: the stack's last row
    if (act) {
      // ---- every global load of the token, issued before the first use
#pragma unroll
      for (int b = 0; b < NBK; ++b)
        bk[b] = b < NBE - 1 ? ld16(p.blk + t * p.blk_stride_t + b * p.blk_stride_b + c0) : make_uint4(0, 0, 0, 0);
      uint4 rb = make_uint4(0, 0, 0, 0);
      float4 rf0 = make_float4(0.f, 0.f, 0.f, 0.f), rf1 = rf0;
      if (p.res) {
        if (p.res_bf16) {
          rb = ld16(static_cast<const __nv_bfloat16*>(p.res) + t * p.res_stride + c0);
        } else {
          const float* rp = static_cast<const float*>(p.res) + t * p.res_stride + c0;
          rf0 = *reinterpret_cast<const float4*>(rp);
          rf1 = *reinterpret_cast<const float4*>(rp + 4);
        }
      }
      const int64_t loc = s_loc[it];
      const uint4 xp = p.topk == 0 ? ld16(p.x + t * p.x_stride_t + c0)
                                   : topk_packed(p, t, staged_rows ? s_rows + it * 8 : nullptr, c0);
      // a later token's rows start their way from memory while this one computes: its loads
      // then wait for L2, not for HBM
      if (p.pf > 0 && it + p.pf < nt)
        prefetch_token<NBE>(p, t + p.pf, staged_rows ? s_rows + (it + p.pf) * 8 : p.x_rows + (t + p.pf) * 8, c0);
      // ---- short conv over [the KW most recent tokens], rounded to bf16, + residual. Tap
      // KW - 1 - j multiplies lag j; each channel accumulates in lag order.
      const int s1 = wb == KW - 2 ? 0 : wb + 1, s2 = s1 == KW - 2 ? 0 : s1 + 1;
      const uint4 l3 = s_win[wb][tid], l2 = s_win[s1][tid], l1 = s_win[s2][tid];
      unsigned yw[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint4 tp = s_taps[tid][e];  // (t0, t1), (t2, t3) of channel 2e, then of 2e + 1
        const unsigned xe = word(xp, e), a1 = word(l1, e), a2 = word(l2, e), a3 = word(l3, e);
        float a = fmaf(lo16(xe), hi16(tp.y), 0.f);
        a = fmaf(lo16(a1), lo16(tp.y), a);
        a = fmaf(lo16(a2), hi16(tp.x), a);
        a = fmaf(lo16(a3), lo16(tp.x), a);
        float b = fmaf(hi16(xe), hi16(tp.w), 0.f);
        b = fmaf(hi16(a1), lo16(tp.w), b);
        b = fmaf(hi16(a2), hi16(tp.z), b);
        b = fmaf(hi16(a3), lo16(tp.z), b);
        yw[e] = pack2(div_full(a + lo16(xe), p.div), div_full(b + hi16(xe), p.div));
      }
      if (loc != 0) *reinterpret_cast<uint4*>(p.state + loc * p.C + c0) = xp;  // (row 0: no row, state_rows.py)
      s_win[wb][tid] = xp;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        y[2 * e] = lo16(yw[e]);
        y[2 * e + 1] = hi16(yw[e]);
      }
      if (p.res) {
        if (p.res_bf16) {
#pragma unroll
          for (int i = 0; i < VEC; ++i) y[i] = elem(rb, i) + y[i];
        } else {
          y[0] = rf0.x + y[0]; y[1] = rf0.y + y[1]; y[2] = rf0.z + y[2]; y[3] = rf0.w + y[3];
          y[4] = rf1.x + y[4]; y[5] = rf1.y + y[5]; y[6] = rf1.z + y[6]; y[7] = rf1.w + y[7];
        }
      }
      if (p.out_bf16) {
        const uint4 op = pack8(y);
        *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(p.out) + t * p.out_stride + c0) = op;
#pragma unroll
        for (int i = 0; i < VEC; ++i) y[i] = elem(op, i);  // the partial is the stored value
      } else {
        store_f32x8(static_cast<float*>(p.out) + t * p.out_stride + c0, y);
      }
      if constexpr (MIX) {
        // ---- this thread's share of each row's sum of squares and dots (each over its eight
        // channels in order)
        float ss[NBE], dt[NQ][NBE];
  #pragma unroll
        for (int b = 0; b < NBE; ++b) ss[b] = 0.f;
  #pragma unroll
        for (int i = 0; i < VEC; ++i) {
  #pragma unroll
          for (int b = 0; b < NBE; ++b) {
            const float x = b == NBE - 1 ? y[i] : elem(bk[b < NBK ? b : 0], i);
            ss[b] = fmaf(x, x, ss[b]);
          }
        }
  #pragma unroll
        for (int q = 0; q < NQ; ++q) {
          float qv[VEC];
          load_f32x8(TABLES ? s_qry[tid][q < NT ? q : 0] : p.qry + q * p.C + c0, qv);
  #pragma unroll
          for (int b = 0; b < NBE; ++b) dt[q][b] = 0.f;
  #pragma unroll
          for (int i = 0; i < VEC; ++i) {
  #pragma unroll
            for (int b = 0; b < NBE; ++b) {
              const float x = b == NBE - 1 ? y[i] : elem(bk[b < NBK ? b : 0], i);
              dt[q][b] = fmaf(x, qv[i], dt[q][b]);
            }
          }
        }
  #pragma unroll
        for (int b = 0; b < NBE; ++b) {
          if (NP == 2) *reinterpret_cast<float2*>(s_part[b][lane][warp]) = make_float2(ss[b], dt[0][b]);
          else *reinterpret_cast<float4*>(s_part[b][lane][warp]) = make_float4(ss[b], dt[0][b], dt[NQ > 1 ? 1 : 0][b], dt[NQ > 2 ? 2 : 0][b]);
        }
      }
    } else {
#pragma unroll
      for (int b = 0; b < NBK; ++b) bk[b] = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int i = 0; i < VEC; ++i) y[i] = 0.f;
    }
    if constexpr (MIX) {
      __syncthreads();
      // ---- one warp: the sums over the threads (each lane adds its NW threads in order, then
      // the lanes fold in a shuffle butterfly), the depth softmax per query, and the norms of the
      // previous token's mixes
      if (reducer) {
        float vals[NV];  // per row its NP sums, then the NQ sums of squares of the mixes
        // loads in groups of RG rows (the mixes' squares with the last group when it is short)
  #pragma unroll
        for (int b0 = 0; b0 < NBE + (OSQ_ALONE ? 1 : 0); b0 += RG) {
          float4 v[RG][NL], o[NLO];
  #pragma unroll
          for (int r = 0; r < RG; ++r) {
            if (b0 + r < NBE) {
  #pragma unroll
              for (int j = 0; j < NL; ++j)
                v[r][j] = *reinterpret_cast<const float4*>(s_part[b0 + r][lane][NP == 2 ? 2 * j : j]);
            }
          }
          const bool with_osq = OSQ_ALONE ? b0 >= NBE : b0 + RG >= NBE;
          if (with_osq) {
  #pragma unroll
            for (int j = 0; j < NLO; ++j) o[j] = *reinterpret_cast<const float4*>(s_osq[lane][NQ == 1 ? 4 * j : j]);
          }
  #pragma unroll
          for (int r = 0; r < RG; ++r) {
            if (b0 + r < NBE) {
              float acc[NP];
  #pragma unroll
              for (int k = 0; k < NP; ++k) acc[k] = 0.f;
  #pragma unroll
              for (int j = 0; j < NL; ++j) {
                if (NP == 2) {
                  acc[0] += v[r][j].x;
                  acc[1] += v[r][j].y;
                  if (2 * j + 1 < NW) {
                    acc[0] += v[r][j].z;
                    acc[1] += v[r][j].w;
                  }
                } else {
                  acc[0] += v[r][j].x;
                  acc[1] += v[r][j].y;
                  acc[NP - 2] += v[r][j].z;
                  acc[NP - 1] += v[r][j].w;
                }
              }
  #pragma unroll
              for (int k = 0; k < NP; ++k) vals[(b0 + r) * NP + k] = acc[k];
            }
          }
          if (with_osq) {
  #pragma unroll
            for (int q = 0; q < NQ; ++q) vals[NBE * NP + q] = sum_osq<NQ>(o, q);
          }
        }
  #pragma unroll
        for (int g = 0; g < NV; g += 16) {  // up to 16 values advance through the butterfly together
  #pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            float sh[16];
  #pragma unroll
            for (int i = g; i < g + 16 && i < NV; ++i) sh[i - g] = __shfl_xor_sync(0xffffffffu, vals[i], o);
  #pragma unroll
            for (int i = g; i < g + 16 && i < NV; ++i) vals[i] += sh[i - g];
          }
        }
        if (lane == 0) {
          float rr[NBE], c[NQ][NBE], m[NQ], den[NQ];
  #pragma unroll
          for (int b = 0; b < NBE; ++b) rr[b] = rsqrtf(fmaf(vals[b * NP], inv_c, p.eps));
  #pragma unroll
          for (int q = 0; q < NQ; ++q) m[q] = -INFINITY;
  #pragma unroll
          for (int b = 0; b < NBE; ++b)
  #pragma unroll
            for (int q = 0; q < NQ; ++q) {
              c[q][b] = vals[b * NP + 1 + q] * rr[b] * p.scale;
              m[q] = fmaxf(m[q], c[q][b]);
            }
  #pragma unroll
          for (int q = 0; q < NQ; ++q) den[q] = 0.f;
  #pragma unroll
          for (int b = 0; b < NBE; ++b)
  #pragma unroll
            for (int q = 0; q < NQ; ++q) {
              c[q][b] = __expf(c[q][b] - m[q]);
              den[q] += c[q][b];
            }
  #pragma unroll
          for (int q = 0; q < NQ; ++q) {
            const float inv_den = __frcp_rn(den[q]);
  #pragma unroll
            for (int b = 0; b < NBE; ++b) s_coef[q][b] = c[q][b] * inv_den * rr[b];
          }
          if (prev) {
  #pragma unroll
            for (int q = 0; q < NQ; ++q) s_rn[q] = rsqrtf(fmaf(vals[NBE * NP + q], inv_c, p.norm_eps));
          }
        }
      }
      __syncthreads();
      if (act) {
        if (prev) emit_norm<NQ, TABLES>(p, t - 1, c0, s_mix[tid], s_rn, s_nw[TABLES ? tid : 0], 1);
        // the mixes: fp32 outputs now, the normalised ones once the norm is known
        float o[NO];
  #pragma unroll
        for (int q = 0; q < NO; ++q) o[q] = 0.f;
  #pragma unroll
        for (int q = 0; q < NQ; ++q) {
          float kc[8], mix[VEC];
          load_f32x8(s_coef[q], kc);
  #pragma unroll
          for (int i = 0; i < VEC; ++i) mix[i] = 0.f;
  #pragma unroll
          for (int b = 0; b < NBE; ++b) {
  #pragma unroll
            for (int i = 0; i < VEC; ++i) {
              const float x = b == NBE - 1 ? y[i] : elem(bk[b < NBK ? b : 0], i);
              mix[i] = fmaf(kc[b], x, mix[i]);
            }
          }
          if (p.out32) store_f32x8(p.out32 + q * p.o32_q + t * p.o32_t + c0, mix);
          if (need_norm) {
            store_f32x8(s_mix[tid][q], mix);
  #pragma unroll
            for (int i = 0; i < VEC; ++i) o[q] = fmaf(mix[i], mix[i], o[q]);
          }
        }
        if (need_norm) {
          if (NO == 1) s_osq[lane][warp][0] = o[0];
          else *reinterpret_cast<float4*>(s_osq[lane][warp]) = make_float4(o[0], o[NO > 1 ? 1 : 0], o[NO > 2 ? 2 : 0], 0.f);
        }
      }
    }
  }
  if constexpr (MIX) {
    if (need_norm) {  // the last token's normalised outputs
      __syncthreads();
      if (reducer) {
        float4 o[NLO];
  #pragma unroll
        for (int j = 0; j < NLO; ++j) o[j] = *reinterpret_cast<const float4*>(s_osq[lane][NQ == 1 ? 4 * j : j]);
        float vals[NQ];
  #pragma unroll
        for (int q = 0; q < NQ; ++q) vals[q] = sum_osq<NQ>(o, q);
  #pragma unroll
        for (int w = 16; w > 0; w >>= 1) {
  #pragma unroll
          for (int q = 0; q < NQ; ++q) vals[q] += __shfl_xor_sync(0xffffffffu, vals[q], w);
        }
        if (lane == 0) {
  #pragma unroll
          for (int q = 0; q < NQ; ++q) s_rn[q] = rsqrtf(fmaf(vals[q], inv_c, p.norm_eps));
        }
      }
      __syncthreads();
      if (act) emit_norm<NQ, TABLES>(p, t0 + nt - 1, c0, s_mix[tid], s_rn, s_nw[TABLES ? tid : 0], 1);
    }
  }
}

template <int NBE, int NQ, bool MIX = true>
cudaError_t launch_one(cudaLaunchConfig_t cfg, const Params& p) {
  return cudaLaunchKernelEx(&cfg, conv_mix_kernel<NBE, NQ, MIX>, p);
}

template <int NQ>
void launch_nq(const Params& p, int nbe, dim3 grid, dim3 block, cudaStream_t stream, bool pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err;
  if constexpr (NQ == 0) {  // the conv + residual alone
    err = launch_one<1, 1, false>(cfg, p);
  } else {
    switch (nbe) {
      case 1: err = launch_one<1, NQ>(cfg, p); break;
      case 2: err = launch_one<2, NQ>(cfg, p); break;
      case 3: err = launch_one<3, NQ>(cfg, p); break;
      case 4: err = launch_one<4, NQ>(cfg, p); break;
      case 5: err = launch_one<5, NQ>(cfg, p); break;
      case 6: err = launch_one<6, NQ>(cfg, p); break;
      case 7: err = launch_one<7, NQ>(cfg, p); break;
      case 8: err = launch_one<8, NQ>(cfg, p); break;
      default: TVM_FFI_ICHECK(false) << "conv_mix: stacks of 1-8 rows, got " << nbe; return;
    }
  }
  TVM_FFI_ICHECK(err == cudaSuccess) << "conv_mix launch: " << cudaGetErrorString(err);
}

}  // namespace

// Pointers are device addresses (int64) of tensors the Python wrapper checked for dtype,
// contiguity of the channel dimension and 16-byte alignment.
void conv_mix(int64_t x, int64_t x_rows, int64_t x_stride_t, int64_t x_stride_k, int64_t topk, int64_t state,
              int64_t slots, int64_t pos, int64_t ext, int64_t loc, int64_t taps, double div, int64_t res,
              int64_t res_stride, bool res_bf16, int64_t out, int64_t out_stride, bool out_bf16, int64_t blk,
              int64_t blk_stride_t, int64_t blk_stride_b, int64_t nbe, int64_t qry, int64_t nq, int64_t norm_w,
              int64_t out32, int64_t o32_q, int64_t o32_t, int64_t out_n, int64_t on_q, int64_t on_t, int64_t rep,
              int64_t out_w, int64_t ow_q, int64_t ow_t, double scale, double eps, double norm_eps, int64_t T,
              int64_t C, int64_t bt, int64_t pf, int64_t stream, bool pdl) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.x_rows = reinterpret_cast<const int32_t*>(x_rows);
  p.x_stride_t = x_stride_t;
  p.x_stride_k = x_stride_k;
  p.topk = static_cast<int>(topk);
  p.state = reinterpret_cast<__nv_bfloat16*>(state);
  p.slots = reinterpret_cast<const int64_t*>(slots);
  p.pos = reinterpret_cast<const int64_t*>(pos);
  p.ext = reinterpret_cast<const int32_t*>(ext);
  p.loc = reinterpret_cast<const int64_t*>(loc);
  p.taps = reinterpret_cast<const __nv_bfloat16*>(taps);
  p.div = static_cast<float>(div);
  p.res = reinterpret_cast<const void*>(res);
  p.res_stride = res_stride;
  p.res_bf16 = res_bf16;
  p.out = reinterpret_cast<void*>(out);
  p.out_stride = out_stride;
  p.out_bf16 = out_bf16;
  p.blk = reinterpret_cast<const __nv_bfloat16*>(blk);
  p.blk_stride_t = blk_stride_t;
  p.blk_stride_b = blk_stride_b;
  p.qry = reinterpret_cast<const float*>(qry);
  p.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w);
  p.out32 = reinterpret_cast<float*>(out32);
  p.o32_q = o32_q;
  p.o32_t = o32_t;
  p.out_n = reinterpret_cast<__nv_bfloat16*>(out_n);
  p.on_q = on_q;
  p.on_t = on_t;
  p.rep = static_cast<int>(rep);
  p.out_w = reinterpret_cast<__nv_bfloat16*>(out_w);
  p.ow_q = ow_q;
  p.ow_t = ow_t;
  p.scale = static_cast<float>(scale);
  p.eps = static_cast<float>(eps);
  p.norm_eps = static_cast<float>(norm_eps);
  p.T = T;
  p.C = static_cast<int>(C);
  p.bt = static_cast<int>(bt);
  p.pf = static_cast<int>(pf);
  TVM_FFI_ICHECK(C % VEC == 0 && C / VEC <= MAX_THREADS) << "conv_mix: C=" << C;
  TVM_FFI_ICHECK(bt >= 1 && bt <= BT_MAX) << "conv_mix: " << bt << " tokens per CTA";
  TVM_FFI_ICHECK(rep >= 1 && (rep == 1 || nq == 1)) << "conv_mix: " << rep << " norm copies with " << nq << " queries";
  TVM_FFI_ICHECK(!out_w || norm_w) << "conv_mix: weighted outputs need norm weights";
  TVM_FFI_ICHECK(nq != 0 || (!out32 && !out_n && !out_w)) << "conv_mix: the conv alone writes no AttnRes outputs";
  if (T == 0) return;
  const int threads = MAX_THREADS;  // the reducing warp folds NW warps
  const dim3 grid(static_cast<unsigned>((T + bt - 1) / bt)), block(threads);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  switch (nq) {
    case 0: launch_nq<0>(p, 1, grid, block, s, pdl); break;
    case 1: launch_nq<1>(p, static_cast<int>(nbe), grid, block, s, pdl); break;
    case 3: launch_nq<3>(p, static_cast<int>(nbe), grid, block, s, pdl); break;
    default: TVM_FFI_ICHECK(false) << "conv_mix: 0 (the conv alone), 1 or 3 queries, got " << nq;
  }
}

// [registers per thread, local (spill) bytes per thread, resident CTAs per SM, shared-memory
// bytes per CTA] of the kernel for (stack rows, queries); queries 0: the conv alone
tvm::ffi::Array<int64_t> conv_mix_attrs(int64_t nbe, int64_t nq) {
  cudaFuncAttributes a{};
  int per_sm = 0;
  cudaError_t err = cudaErrorInvalidValue;
#define SGL_CM_ATTR(N, Q)                                                                         \
  if (nbe == N && nq == Q) {                                                                      \
    err = cudaFuncGetAttributes(&a, conv_mix_kernel<N, Q>);                                       \
    if (err == cudaSuccess)                                                                       \
      err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, conv_mix_kernel<N, Q>, MAX_THREADS, 0); \
  }
  SGL_CM_ATTR(1, 1) SGL_CM_ATTR(2, 1) SGL_CM_ATTR(3, 1) SGL_CM_ATTR(4, 1) SGL_CM_ATTR(5, 1) SGL_CM_ATTR(6, 1)
  SGL_CM_ATTR(7, 1) SGL_CM_ATTR(8, 1) SGL_CM_ATTR(1, 3) SGL_CM_ATTR(2, 3) SGL_CM_ATTR(3, 3) SGL_CM_ATTR(4, 3)
  SGL_CM_ATTR(5, 3) SGL_CM_ATTR(6, 3) SGL_CM_ATTR(7, 3) SGL_CM_ATTR(8, 3)
#undef SGL_CM_ATTR
  if (nq == 0) {  // the conv alone
    err = cudaFuncGetAttributes(&a, conv_mix_kernel<1, 1, false>);
    if (err == cudaSuccess)
      err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, conv_mix_kernel<1, 1, false>, MAX_THREADS, 0);
  }
  TVM_FFI_ICHECK(err == cudaSuccess) << "conv_mix_attrs: " << cudaGetErrorString(err);
  tvm::ffi::Array<int64_t> out;
  out.push_back(a.numRegs);
  out.push_back(static_cast<int64_t>(a.localSizeBytes));
  out.push_back(per_sm);
  out.push_back(static_cast<int64_t>(a.sharedSizeBytes));
  return out;
}

}  // namespace simpleloop

TVM_FFI_DLL_EXPORT_TYPED_FUNC(conv_mix, simpleloop::conv_mix);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(conv_mix_attrs, simpleloop::conv_mix_attrs);
