// Tensor-parallel all-reduce between the devices (ranks) of one process, as one kernel per
// rank that a CUDA graph can hold: every rank's partial [n] (bf16) becomes the sum of all
// ranks' partials, the same bits on every rank.
//
// A graph belongs to one device, so the ranks' graphs replay side by side and nothing on the
// host orders their kernels. The kernels order themselves through device memory that peers
// write over the peer mapping (one process, unified addressing):
//   * every rank owns an inbox per sender (two buffers, used by even and odd calls) and a
//     state: the number of calls it has completed and, per sender and CTA, the last call whose
//     slice that sender's CTA has delivered;
//   * CTA b of a rank's call c stores its slice of the partial into every peer's inbox, then
//     stores c into the peer's flag for (this rank, b); it then waits for its own flags, sums
//     its slice in rank order (fp32, rounded once) and writes the result.
// Everything that crosses the link is a store: a load from a peer's memory is a round trip
// (the first version polled the peers' flags and loaded their partials: 23 us at 4 kB),
// a store is posted and the flags are polled locally.
// Two inbox buffers are enough: a sender starts call c + 2 after its call c + 1, which needed
// this rank's slices of c + 1, which this rank stores after it has finished call c.
// The ranks run the same program: call c of one rank meets call c of the others (same n, same
// grid); a rank that arrives early spins. A CTA waits for its peer CTAs only, but they must
// all be resident: the launcher keeps the grid within what every device holds at once.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm_ffi_utils.h>

#include <algorithm>
#include <cstdint>

namespace simpleloop {
namespace {

constexpr int MAX_RANKS = 8;
constexpr int THREADS = 256;
constexpr int MAX_CTAS = 1024;
// state: [0] calls completed, [1] CTAs finished in the running call, [2] set by the host when a
// rank failed: do not wait for peers, [FLAGS + sender * MAX_CTAS + cta] the flags.
// A kernel waits for its peer as long as the peer's host takes to launch it (in eager forwards
// that can be seconds: a kernel compiled at first use; a limit of 2^28 polls, about 3 s, made
// the first forwards of a fresh process wrong). If a rank fails on the host instead, the host
// lets the waiting kernels go: it raises the flags and sets [2] from a stream of its own
// (AllReduce.release), then resets the state.
constexpr int FLAGS = 8;

struct Params {
  const __nv_bfloat16* x;          // this rank's partial
  __nv_bfloat16* out;              // the sum (may be x)
  __nv_bfloat16* inbox[MAX_RANKS]; // every rank's inbox [sender][2][cap], in rank order
  int64_t* state[MAX_RANKS];       // every rank's state
  int64_t cap;                     // elements per inbox buffer
  int64_t n;                       // elements
  int rank, ranks;
  int mode;                        // how a slice is published (see all_reduce_kernel)
};

// A store that publishes what the storing thread has written before it (and, through the CTA
// barrier before it, what the CTA has written) to every device, and the load that observes it.
__device__ __forceinline__ void st_release(int64_t* addr, int64_t v) {
  asm volatile("st.release.sys.global.u64 [%1], %0;" ::"l"(v), "l"(addr));
}
__device__ __forceinline__ int64_t ld_acquire(const int64_t* addr) {
  int64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(addr));
  return v;
}

// V = 8: 16-byte packets (n a multiple of 8, 16-byte aligned buffers); V = 1: single elements.
template <int V>
struct Packet;
template <>
struct Packet<8> {
  uint4 u;
  __device__ __forceinline__ void load(const void* p, int64_t i) { u = reinterpret_cast<const uint4*>(p)[i]; }
  // a peer wrote this memory: not through a cache
  __device__ __forceinline__ void load_fresh(const void* p, int64_t i) {
    const volatile uint4* q = reinterpret_cast<const volatile uint4*>(p) + i;
    u.x = q->x; u.y = q->y; u.z = q->z; u.w = q->w;
  }
  __device__ __forceinline__ void store(void* p, int64_t i) const { reinterpret_cast<uint4*>(p)[i] = u; }
  __device__ __forceinline__ void add_to(float* acc) const {
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 h;
      *reinterpret_cast<unsigned*>(&h) = w[k];
      const float2 f = __bfloat1622float2(h);
      acc[2 * k] += f.x;
      acc[2 * k + 1] += f.y;
    }
  }
  __device__ __forceinline__ void round_from(const float* acc) {
    unsigned w[4];
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
      w[k] = *reinterpret_cast<const unsigned*>(&h);
    }
    u = make_uint4(w[0], w[1], w[2], w[3]);
  }
};
template <>
struct Packet<1> {
  __nv_bfloat16 h;
  __device__ __forceinline__ void load(const void* p, int64_t i) { h = reinterpret_cast<const __nv_bfloat16*>(p)[i]; }
  __device__ __forceinline__ void load_fresh(const void* p, int64_t i) {
    *reinterpret_cast<unsigned short*>(&h) = reinterpret_cast<const volatile unsigned short*>(p)[i];
  }
  __device__ __forceinline__ void store(void* p, int64_t i) const { reinterpret_cast<__nv_bfloat16*>(p)[i] = h; }
  __device__ __forceinline__ void add_to(float* acc) const { acc[0] += __bfloat162float(h); }
  __device__ __forceinline__ void round_from(const float* acc) { h = __float2bfloat16_rn(acc[0]); }
};

template <int V>
__global__ void all_reduce_kernel(const Params p) {
  int64_t* mine = p.state[p.rank];
  const int64_t call = *reinterpret_cast<const volatile int64_t*>(mine) + 1;
  const bool alone = *reinterpret_cast<const volatile int64_t*>(mine + 2) != 0;
  const int64_t par = call & 1;
  const int64_t packets = p.n / V;
  const int64_t per = (packets + gridDim.x - 1) / gridDim.x;
  const int64_t lo = blockIdx.x * per, hi = std::min<int64_t>(lo + per, packets);
  const int t = threadIdx.x;
  // my slice into every peer's inbox, then the flag
  for (int r = 0; r < p.ranks; ++r) {
    if (r == p.rank) continue;
    __nv_bfloat16* dst = p.inbox[r] + (p.rank * 2 + par) * p.cap;
    int64_t i = lo + t;
    if (p.mode & 4) {  // (measured variant: four packets in flight per thread)
      for (; i + 3 * THREADS < hi; i += 4 * THREADS) {
        Packet<V> a, b, c, d;
        a.load(p.x, i);
        b.load(p.x, i + THREADS);
        c.load(p.x, i + 2 * THREADS);
        d.load(p.x, i + 3 * THREADS);
        a.store(dst, i);
        b.store(dst, i + THREADS);
        c.store(dst, i + 2 * THREADS);
        d.store(dst, i + 3 * THREADS);
      }
    }
    for (; i < hi; i += THREADS) {
      Packet<V> v;
      v.load(p.x, i);
      v.store(dst, i);
    }
  }
  // Publishing a slice. mode 1: the CTA's stores, a barrier, then one release store of the flag
  // by the thread that talks to the peer, observed there by acquire loads and passed on by the
  // peer CTA's barrier (the scheme of the all-reduce kernels in TensorRT-LLM and vLLM).
  // The other modes exist to measure it: 0 = a system fence in every thread, volatile flag and
  // inbox loads; 2 = mode 1 with volatile inbox loads; 3 = volatile flags, no fence (unordered).
  const int mode = p.mode & 3;
  if (mode == 0) __threadfence_system();
  __syncthreads();
  if (t < p.ranks && t != p.rank) {  // thread r talks to rank r
    int64_t* theirs = p.state[t] + FLAGS + p.rank * MAX_CTAS + blockIdx.x;
    const int64_t* flag = mine + FLAGS + t * MAX_CTAS + blockIdx.x;
    if (mode == 1 || mode == 2) {
      st_release(theirs, call);
      while (!alone && ld_acquire(flag) < call) {
      }
    } else {
      *reinterpret_cast<volatile int64_t*>(theirs) = call;
      while (!alone && *reinterpret_cast<const volatile int64_t*>(flag) < call) {
      }
    }
  }
  __syncthreads();
  const bool fresh = mode == 0 || mode == 2;
  for (int64_t i = lo + t; i < hi; i += THREADS) {
    float acc[V];
    for (int k = 0; k < V; ++k) acc[k] = 0.f;
    for (int r = 0; r < p.ranks; ++r) {  // rank order: the same sum on every rank
      Packet<V> v;
      if (r == p.rank) {
        v.load(p.x, i);
      } else if (fresh) {
        v.load_fresh(p.inbox[p.rank] + (r * 2 + par) * p.cap, i);
      } else {
        v.load(p.inbox[p.rank] + (r * 2 + par) * p.cap, i);
      }
      v.add_to(acc);
    }
    Packet<V> o;
    o.round_from(acc);
    o.store(p.out, i);
  }
  __syncthreads();
  if (t == 0) {
    auto* fin = reinterpret_cast<unsigned long long*>(mine + 1);
    if (atomicAdd(fin, 1ull) + 1 == gridDim.x) {  // the last CTA: the call is complete
      *fin = 0;
      *reinterpret_cast<volatile int64_t*>(mine) = call;
    }
  }
}

// The all-reduce of [rows, hidden] partials followed by the residual add and the RMSNorm that
// take its sum (the decoder layer's ``norm(sum, residual)``): one CTA per row, the same protocol,
// buffers and call sequence as all_reduce_kernel (the two may follow each other in any order the
// ranks share). The epilogue does what FlashInfer's fused_add_rmsnorm does to the all-reduce's
// bf16 output: residual_out = bf16(a + residual) with the sum in fp32, the mean of squares of the
// unrounded sum, norm_out = bf16(sum * rsqrt(mean + eps) * weight); only the order of the row's
// reduction differs. Up to MAX_PK 16-byte packets per thread: hidden <= 8 * THREADS * MAX_PK.
constexpr int MAX_PK = 4;

struct NormParams {
  Params ar;                      // n = rows * hidden; one CTA per row
  const __nv_bfloat16* residual;  // [rows, hidden]
  const __nv_bfloat16* weight;    // [hidden]
  __nv_bfloat16* norm_out;        // [rows, hidden]
  __nv_bfloat16* residual_out;    // [rows, hidden]
  int hidden;
  float eps;
};

__global__ void all_reduce_add_norm_kernel(const NormParams q) {
  const Params& p = q.ar;
  int64_t* mine = p.state[p.rank];
  const int64_t call = *reinterpret_cast<const volatile int64_t*>(mine) + 1;
  const bool alone = *reinterpret_cast<const volatile int64_t*>(mine + 2) != 0;
  const int64_t par = call & 1;
  const int t = threadIdx.x;
  const int packets = q.hidden / 8;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * packets;  // this row, in packets
  // the row's slice into every peer's inbox
  for (int r = 0; r < p.ranks; ++r) {
    if (r == p.rank) continue;
    __nv_bfloat16* dst = p.inbox[r] + (p.rank * 2 + par) * p.cap;
    for (int i = t; i < packets; i += THREADS) {
      Packet<8> v;
      v.load(p.x, base + i);
      v.store(dst, base + i);
    }
  }
  __syncthreads();
  if (t < p.ranks && t != p.rank) {
    st_release(p.state[t] + FLAGS + p.rank * MAX_CTAS + blockIdx.x, call);
    const int64_t* flag = mine + FLAGS + t * MAX_CTAS + blockIdx.x;
    while (!alone && ld_acquire(flag) < call) {
    }
  }
  __syncthreads();
  // sum in rank order, round (the all-reduce's output), add the residual
  float v[MAX_PK][8];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    for (int r = 0; r < p.ranks; ++r) {
      Packet<8> pk;
      if (r == p.rank) {
        pk.load(p.x, base + i);
      } else {
        pk.load(p.inbox[p.rank] + (r * 2 + par) * p.cap, base + i);
      }
      pk.add_to(acc);
    }
    Packet<8> a;
    a.round_from(acc);  // the all-reduce's bf16 output
    float sum[8];
    for (int e = 0; e < 8; ++e) sum[e] = 0.f;
    a.add_to(sum);
    Packet<8> res;
    res.load(q.residual, base + i);
    res.add_to(sum);
    Packet<8> ro;
    ro.round_from(sum);
    ro.store(q.residual_out, base + i);
    for (int e = 0; e < 8; ++e) {
      v[k][e] = sum[e];
      sq += sum[e] * sum[e];
    }
  }
  // the row's sum of squares: warps, then the CTA
  __shared__ float part[THREADS / 32];
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((t & 31) == 0) part[t >> 5] = sq;
  __syncthreads();
  if (t < 32) {
    float w = t < THREADS / 32 ? part[t] : 0.f;
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    if (t == 0) part[0] = w;
  }
  __syncthreads();
  const float rms = rsqrtf(part[0] / static_cast<float>(q.hidden) + q.eps);
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    Packet<8> w;
    w.load(q.weight, i);
    float wf[8];
    for (int e = 0; e < 8; ++e) wf[e] = 0.f;
    w.add_to(wf);
    float o[8];
    for (int e = 0; e < 8; ++e) o[e] = v[k][e] * rms * wf[e];
    Packet<8> out;
    out.round_from(o);
    out.store(q.norm_out, base + i);
  }
  __syncthreads();
  if (t == 0) {
    auto* fin = reinterpret_cast<unsigned long long*>(mine + 1);
    if (atomicAdd(fin, 1ull) + 1 == gridDim.x) {
      *fin = 0;
      *reinterpret_cast<volatile int64_t*>(mine) = call;
    }
  }
}

// The same epilogue for a sum whose second half is in place already (the overlapped all-reduce of
// eager forwards: the peer's partial copied into this rank's inbox, ordered by events): own +
// inbox, rounded (the all-reduce's output), + residual, RMSNorm. One CTA per row, no waiting.
struct LocalNormParams {
  const __nv_bfloat16* own;
  const __nv_bfloat16* inbox;
  const __nv_bfloat16* residual;
  const __nv_bfloat16* weight;
  __nv_bfloat16* norm_out;
  __nv_bfloat16* residual_out;
  int hidden;
  float eps;
  int own_first;  // rank order: own + inbox (rank 0) or inbox + own
};

__global__ void add_add_norm_kernel(const LocalNormParams q) {
  const int t = threadIdx.x;
  const int packets = q.hidden / 8;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * packets;
  float v[MAX_PK][8];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    Packet<8> a0, a1;
    a0.load(q.own_first ? q.own : q.inbox, base + i);
    a1.load(q.own_first ? q.inbox : q.own, base + i);
    a0.add_to(acc);
    a1.add_to(acc);
    Packet<8> a;
    a.round_from(acc);
    float sum[8];
    for (int e = 0; e < 8; ++e) sum[e] = 0.f;
    a.add_to(sum);
    Packet<8> res;
    res.load(q.residual, base + i);
    res.add_to(sum);
    Packet<8> ro;
    ro.round_from(sum);
    ro.store(q.residual_out, base + i);
    for (int e = 0; e < 8; ++e) {
      v[k][e] = sum[e];
      sq += sum[e] * sum[e];
    }
  }
  __shared__ float part[THREADS / 32];
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((t & 31) == 0) part[t >> 5] = sq;
  __syncthreads();
  if (t < 32) {
    float w = t < THREADS / 32 ? part[t] : 0.f;
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    if (t == 0) part[0] = w;
  }
  __syncthreads();
  const float rms = rsqrtf(part[0] / static_cast<float>(q.hidden) + q.eps);
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    Packet<8> w;
    w.load(q.weight, i);
    float wf[8];
    for (int e = 0; e < 8; ++e) wf[e] = 0.f;
    w.add_to(wf);
    float o[8];
    for (int e = 0; e < 8; ++e) o[e] = v[k][e] * rms * wf[e];
    Packet<8> out;
    out.round_from(o);
    out.store(q.norm_out, base + i);
  }
}


// ------------------------------------------------------------------------------------ Lamport
// The all-reduce of decode-size partials without flags: the data says when it has arrived.
// Every rank owns a buffer of three stages, each with a slot per sender ([3][ranks][lcap] bf16),
// kept at the bf16 pattern of -0.0 (0x8000) while empty. Call c (stage c % 3) of rank r stores
// its partial, with any -0.0 turned into +0.0, straight into its slot of every peer's buffer;
// every rank then polls its own buffer until no element of a sender's slot holds the empty
// pattern, and sums in rank order (fp32, rounded once: the same bits on every rank; the exact
// rank-order sum, except that a sum of -0.0 comes back as +0.0, an equal value). No release
// store and no acquire poll of a flag: a flag must wait until the data before it has been
// acknowledged over the link, a round trip that the data's own arrival does not need (the
// scheme of TensorRT-LLM's one-shot "Lamport" all-reduce).
// Reuse: rank r empties the stage of call c - 1 during call c. It has read that stage, and no
// peer writes it before call c + 2, which a peer starts only after its call c + 1, which needs
// rank r's partial of c + 1, which rank r sends after its call c has ended (stream order).
// state ([4] int64, this rank's): [0] calls started, [1] CTAs of the running call that have
// read [0] and [2], [2] the elements per sender of the last call (what the next call empties).
// The last CTA to arrive advances [0] and [2]: every CTA has read them by then.
// PDL: the kernel may be launched while its predecessor drains (``griddepcontrol.wait`` before
// anything it reads), and lets its dependents launch once its partial is on its way: a GEMM
// launched with PDL then streams its weights while this rank waits for its peers.
constexpr unsigned EMPTY2 = 0x80008000u;  // two bf16 -0.0: an empty word

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
__device__ __forceinline__ uint4 ld_volatile_v4(const void* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}
__device__ __forceinline__ void st_volatile_v4(void* ptr, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ unsigned no_neg_zero(unsigned w) {
  if ((w & 0xffffu) == 0x8000u) w &= 0xffff0000u;
  if ((w >> 16) == 0x8000u) w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ uint4 no_neg_zero(const uint4& v) {
  return make_uint4(no_neg_zero(v.x), no_neg_zero(v.y), no_neg_zero(v.z), no_neg_zero(v.w));
}
__device__ __forceinline__ bool empty_half(unsigned w) { return (w & 0xffffu) == 0x8000u || (w >> 16) == 0x8000u; }
__device__ __forceinline__ bool not_arrived(const uint4& v) {
  return empty_half(v.x) || empty_half(v.y) || empty_half(v.z) || empty_half(v.w);
}

struct LParams {
  const __nv_bfloat16* x;           // this rank's partial (fused: [rows, hidden])
  __nv_bfloat16* out;               // plain: the sum (may be x)
  const __nv_bfloat16* residual;    // fused
  const __nv_bfloat16* weight;      // fused: [hidden]
  __nv_bfloat16* norm_out;          // fused
  __nv_bfloat16* residual_out;      // fused
  __nv_bfloat16* lbuf[MAX_RANKS];   // every rank's buffer [3][ranks][lcap], in rank order
  int64_t* lstate;                  // this rank's state
  int64_t lcap;                     // elements per sender slot
  int64_t n;                        // elements of this call
  int hidden;                       // fused: elements per row
  int split;                        // fused: CTAs per row
  float eps;
  int rank, ranks;
  const __nv_bfloat16* weight2;     // sandwich: the norm after the residual add
  float eps2;
};

// The call's stage and the elements per sender to empty in the previous call's stage.
__device__ __forceinline__ void lamport_begin(const LParams& p, int64_t& call, int64_t& clear_n) {
  __shared__ int64_t s_call, s_clear;
  if (threadIdx.x == 0) {
    s_call = *reinterpret_cast<volatile int64_t*>(p.lstate);
    s_clear = *reinterpret_cast<volatile int64_t*>(p.lstate + 2);
  }
  __syncthreads();
  call = s_call;
  clear_n = s_clear;
}

// The CTA has read the state (lamport_begin): count it in; the last CTA sets the next call's numbers. Called once the
// CTA's packets are on their way (lamport_clear): the atomic's round trip would hold its first warp's stores back.
__device__ __forceinline__ void lamport_arrive(const LParams& p, int64_t call) {
  if (threadIdx.x == blockDim.x - 1) {
    auto* arrived = reinterpret_cast<unsigned long long*>(p.lstate + 1);
    if (atomicAdd(arrived, 1ull) + 1 == gridDim.x) {
      *arrived = 0;
      p.lstate[2] = p.n;
      *reinterpret_cast<volatile int64_t*>(p.lstate) = call + 1;
    }
  }
}

// Empty the previous call's slots of this rank's buffer (every CTA a share; the own slot is never written), after
// counting the CTA in.
__device__ __forceinline__ void lamport_clear(const LParams& p, int64_t call, int64_t clear_n) {
  lamport_arrive(p, call);
  const int64_t pk = clear_n / 8, prev = (call + 2) % 3;
  const int64_t total = static_cast<int64_t>(p.ranks) * pk;
  const uint4 empty = make_uint4(EMPTY2, EMPTY2, EMPTY2, EMPTY2);
  uint4* base = reinterpret_cast<uint4*>(p.lbuf[p.rank] + prev * p.ranks * p.lcap);
  const int64_t slot = p.lcap / 8;
  for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < total;
       g += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t q = g / pk;
    if (q == p.rank) continue;
    base[q * slot + (g - q * pk)] = empty;
  }
}

// rank q's slot of stage `stage` in rank `owner`'s buffer, as 16-byte packets
__device__ __forceinline__ uint4* lslot(const LParams& p, int owner, int64_t stage, int q) {
  return reinterpret_cast<uint4*>(p.lbuf[owner] + (stage * p.ranks + q) * p.lcap);
}

__device__ __forceinline__ void add_packet(float* acc, const uint4& u) {
  Packet<8> v;
  v.u = u;
  v.add_to(acc);
}

// Every peer's packet (``src(q)``: its address, q != rank) added in rank order to acc, this rank's own
// packet ``own`` in its place: every peer's load issued first, then the ones that have not arrived polled
// again, so waiting for R - 1 peers costs one load latency, not R - 1 of them in a row.
template <typename Src>
__device__ __forceinline__ void sum_arrived(int ranks, int rank, Src src, const uint4& own, float* acc) {
  uint4 got[MAX_RANKS];
#pragma unroll
  for (int q = 0; q < MAX_RANKS; ++q) {
    if (q < ranks && q != rank) got[q] = ld_volatile_v4(src(q));
  }
#pragma unroll
  for (int q = 0; q < MAX_RANKS; ++q) {
    if (q < ranks && q != rank) {
      while (not_arrived(got[q])) got[q] = ld_volatile_v4(src(q));
    }
  }
#pragma unroll
  for (int q = 0; q < MAX_RANKS; ++q) {
    if (q < ranks) add_packet(acc, q == rank ? own : got[q]);
  }
}

// [n] partials: CTA b takes a contiguous range of 16-byte packets.
__global__ void lamport_all_reduce_kernel(const LParams p) {
  pdl_wait();
  int64_t call, clear_n;
  lamport_begin(p, call, clear_n);
  const int64_t stage = call % 3;
  const int64_t packets = p.n / 8;
  const int64_t per = (packets + gridDim.x - 1) / gridDim.x;
  const int64_t lo = blockIdx.x * per, hi = std::min<int64_t>(lo + per, packets);
  const int t = threadIdx.x;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  for (int64_t i = lo + t; i < hi; i += THREADS) {
    const uint4 v = no_neg_zero(x[i]);
    for (int k = 1; k < p.ranks; ++k) {
      const int q = (p.rank + k) % p.ranks;
      st_volatile_v4(lslot(p, q, stage, p.rank) + i, v);
    }
  }
  pdl_launch_dependents();
  lamport_clear(p, call, clear_n);
  uint4* out = reinterpret_cast<uint4*>(p.out);
  for (int64_t i = lo + t; i < hi; i += THREADS) {
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    // rank order: the same sum on every rank
    sum_arrived(p.ranks, p.rank, [&](int q) { return lslot(p, p.rank, stage, q) + i; }, no_neg_zero(x[i]), acc);
    Packet<8> o;
    o.round_from(acc);
    out[i] = o.u;
  }
}

// [rows, hidden] partials, then the residual add and RMSNorm (all_reduce_add_norm_kernel's
// epilogue): ``split`` CTAs per row, each sends its share of the row's packets and then reads the
// whole row from every sender (the row's sum of squares needs all of it; every CTA of a row
// computes it alike), and writes its share of residual_out and norm_out. One CTA sending a whole
// row of 10 kB takes about 2 us over the link; a share of it, a fraction of that.
__global__ void lamport_add_norm_kernel(const LParams p) {
  pdl_wait();
  int64_t call, clear_n;
  lamport_begin(p, call, clear_n);
  const int64_t stage = call % 3;
  const int t = threadIdx.x;
  const int row = blockIdx.x / p.split, part = blockIdx.x % p.split;
  const int packets = p.hidden / 8;
  const int chunk = (packets + p.split - 1) / p.split;
  const int p0 = part * chunk, p1 = min(p0 + chunk, packets);
  const int64_t base = static_cast<int64_t>(row) * packets;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  for (int i = p0 + t; i < p1; i += THREADS) {
    const uint4 v = no_neg_zero(x[base + i]);
    for (int k = 1; k < p.ranks; ++k) {
      const int q = (p.rank + k) % p.ranks;
      st_volatile_v4(lslot(p, q, stage, p.rank) + base + i, v);
    }
  }
  pdl_launch_dependents();
  lamport_clear(p, call, clear_n);
  const uint4* res = reinterpret_cast<const uint4*>(p.residual);
  float v[MAX_PK][8];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    sum_arrived(p.ranks, p.rank, [&](int q) { return lslot(p, p.rank, stage, q) + base + i; },
                no_neg_zero(x[base + i]), acc);
    Packet<8> a;
    a.round_from(acc);  // the all-reduce's bf16 output
    float sum[8];
    for (int e = 0; e < 8; ++e) sum[e] = 0.f;
    a.add_to(sum);
    add_packet(sum, res[base + i]);
    if (i >= p0 && i < p1) {
      Packet<8> ro;
      ro.round_from(sum);
      ro.store(p.residual_out, base + i);
    }
    for (int e = 0; e < 8; ++e) {
      v[k][e] = sum[e];
      sq += sum[e] * sum[e];
    }
  }
  __shared__ float part_sq[THREADS / 32];
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((t & 31) == 0) part_sq[t >> 5] = sq;
  __syncthreads();
  if (t < 32) {
    float w = t < THREADS / 32 ? part_sq[t] : 0.f;
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    if (t == 0) part_sq[0] = w;
  }
  __syncthreads();
  const float rms = rsqrtf(part_sq[0] / static_cast<float>(p.hidden) + p.eps);
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    if (i < p0 || i >= p1) continue;
    Packet<8> w;
    w.load(p.weight, i);
    float wf[8];
    for (int e = 0; e < 8; ++e) wf[e] = 0.f;
    w.add_to(wf);
    float o[8];
    for (int e = 0; e < 8; ++e) o[e] = v[k][e] * rms * wf[e];
    Packet<8> out;
    out.round_from(o);
    out.store(p.norm_out, base + i);
  }
}


// lamport_add_norm_kernel with the ``split`` CTAs of a row as one thread-block cluster: each CTA reads only
// its share of the row from every sender (not the whole row, ``split`` times over), and the row's sum of
// squares is put together from the CTAs' partial sums over distributed shared memory, added in cluster-rank
// order (every CTA of the row, on every rank, the same number). With 8 ranks the CTA-per-row-share kernel
// above read every row 8 times from 8 slots: 19 us per call at 32 rows of 5120 against 9.4 us for the plain
// one-shot kernel (emulated IQuest TP=8 layer).
__global__ void lamport_add_norm_cluster_kernel(const LParams p) {
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  pdl_wait();
  int64_t call, clear_n;
  lamport_begin(p, call, clear_n);
  const int64_t stage = call % 3;
  const int t = threadIdx.x;
  const int row = blockIdx.x / p.split, part = blockIdx.x % p.split;
  const int packets = p.hidden / 8;
  const int chunk = (packets + p.split - 1) / p.split;
  const int p0 = part * chunk, p1 = min(p0 + chunk, packets);
  const int64_t base = static_cast<int64_t>(row) * packets;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  for (int i = p0 + t; i < p1; i += THREADS) {
    const uint4 v = no_neg_zero(x[base + i]);
    for (int k = 1; k < p.ranks; ++k) {
      const int q = (p.rank + k) % p.ranks;
      st_volatile_v4(lslot(p, q, stage, p.rank) + base + i, v);
    }
  }
  pdl_launch_dependents();
  lamport_clear(p, call, clear_n);
  const uint4* res = reinterpret_cast<const uint4*>(p.residual);
  float v[MAX_PK][8];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = p0 + t + k * THREADS;
    if (i >= p1) break;
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    sum_arrived(p.ranks, p.rank, [&](int q) { return lslot(p, p.rank, stage, q) + base + i; },
                no_neg_zero(x[base + i]), acc);
    Packet<8> a;
    a.round_from(acc);  // the all-reduce's bf16 output
    float sum[8];
    for (int e = 0; e < 8; ++e) sum[e] = 0.f;
    a.add_to(sum);
    add_packet(sum, res[base + i]);
    Packet<8> ro;
    ro.round_from(sum);
    ro.store(p.residual_out, base + i);
    for (int e = 0; e < 8; ++e) {
      v[k][e] = sum[e];
      sq += sum[e] * sum[e];
    }
  }
  __shared__ float part_sq[THREADS / 32];
  __shared__ float cta_sq;
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((t & 31) == 0) part_sq[t >> 5] = sq;
  __syncthreads();
  if (t < 32) {
    float w = t < THREADS / 32 ? part_sq[t] : 0.f;
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    if (t == 0) cta_sq = w;
  }
  cluster.sync();  // every CTA of the row has its share's sum of squares
  float total = 0.f;
  for (int j = 0; j < p.split; ++j) total += *cluster.map_shared_rank(&cta_sq, j);
  cluster.sync();  // (a CTA's shared memory stays until every CTA of the row has read it)
  const float rms = rsqrtf(total / static_cast<float>(p.hidden) + p.eps);
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = p0 + t + k * THREADS;
    if (i >= p1) break;
    Packet<8> w;
    w.load(p.weight, i);
    float wf[8];
    for (int e = 0; e < 8; ++e) wf[e] = 0.f;
    w.add_to(wf);
    float o[8];
    for (int e = 0; e < 8; ++e) o[e] = v[k][e] * rms * wf[e];
    Packet<8> out;
    out.round_from(o);
    out.store(p.norm_out, base + i);
  }
}

// The row's sum over the CTA: warps, then across warps (part: THREADS / 32 floats of shared memory).
__device__ __forceinline__ float block_sum(float v, float* part) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int t = threadIdx.x;
  __syncthreads();  // (part may still be read from the previous call)
  if ((t & 31) == 0) part[t >> 5] = v;
  __syncthreads();
  if (t < 32) {
    float w = t < THREADS / 32 ? part[t] : 0.f;
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    if (t == 0) part[0] = w;
  }
  __syncthreads();
  return part[0];
}

// [rows, hidden] partials, then a sandwich norm's inner RMSNorm, the residual add and the next
// RMSNorm (``triton_ops.rms_add_rms`` on the all-reduce's bf16 output): y = bf16(a * rsqrt(mean(a^2) +
// eps) * weight), s = y + residual in fp32, residual_out = bf16(s), norm_out = bf16(s * rsqrt(mean(s^2) +
// eps2) * weight2). Rows split over CTAs as in lamport_add_norm_kernel.
__global__ void lamport_add_norm2_kernel(const LParams p) {
  pdl_wait();
  int64_t call, clear_n;
  lamport_begin(p, call, clear_n);
  const int64_t stage = call % 3;
  const int t = threadIdx.x;
  const int row = blockIdx.x / p.split, part = blockIdx.x % p.split;
  const int packets = p.hidden / 8;
  const int chunk = (packets + p.split - 1) / p.split;
  const int p0 = part * chunk, p1 = min(p0 + chunk, packets);
  const int64_t base = static_cast<int64_t>(row) * packets;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  for (int i = p0 + t; i < p1; i += THREADS) {
    const uint4 v = no_neg_zero(x[base + i]);
    for (int k = 1; k < p.ranks; ++k) {
      const int q = (p.rank + k) % p.ranks;
      st_volatile_v4(lslot(p, q, stage, p.rank) + base + i, v);
    }
  }
  pdl_launch_dependents();
  lamport_clear(p, call, clear_n);
  __shared__ float part_sum[THREADS / 32];
  float v[MAX_PK][8];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    sum_arrived(p.ranks, p.rank, [&](int q) { return lslot(p, p.rank, stage, q) + base + i; },
                no_neg_zero(x[base + i]), acc);
    Packet<8> a;
    a.round_from(acc);  // the all-reduce's bf16 output
    for (int e = 0; e < 8; ++e) v[k][e] = 0.f;
    a.add_to(v[k]);
    for (int e = 0; e < 8; ++e) sq += v[k][e] * v[k][e];
  }
  const float rms1 = rsqrtf(block_sum(sq, part_sum) / static_cast<float>(p.hidden) + p.eps);
  const uint4* res = reinterpret_cast<const uint4*>(p.residual);
  float sq2 = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    Packet<8> w;
    w.load(p.weight, i);
    float wf[8];
    for (int e = 0; e < 8; ++e) wf[e] = 0.f;
    w.add_to(wf);
    float y[8];
    for (int e = 0; e < 8; ++e) y[e] = v[k][e] * rms1 * wf[e];
    Packet<8> yb;
    yb.round_from(y);  // the inner norm's output, rounded
    for (int e = 0; e < 8; ++e) v[k][e] = 0.f;
    yb.add_to(v[k]);
    add_packet(v[k], res[base + i]);  // s = y + residual, fp32
    if (i >= p0 && i < p1) {
      Packet<8> ro;
      ro.round_from(v[k]);
      ro.store(p.residual_out, base + i);
    }
    for (int e = 0; e < 8; ++e) sq2 += v[k][e] * v[k][e];
  }
  const float rms2 = rsqrtf(block_sum(sq2, part_sum) / static_cast<float>(p.hidden) + p.eps2);
#pragma unroll
  for (int k = 0; k < MAX_PK; ++k) {
    const int i = t + k * THREADS;
    if (i >= packets) break;
    if (i < p0 || i >= p1) continue;
    Packet<8> w;
    w.load(p.weight2, i);
    float wf[8];
    for (int e = 0; e < 8; ++e) wf[e] = 0.f;
    w.add_to(wf);
    float o[8];
    for (int e = 0; e < 8; ++e) o[e] = v[k][e] * rms2 * wf[e];
    Packet<8> out;
    out.round_from(o);
    out.store(p.norm_out, base + i);
  }
}

// Two-shot Lamport all-reduce (reduce-scatter, then all-gather) for more than two ranks at larger
// sizes: a one-shot rank sends its whole partial to every peer (R - 1 times the data); here chunk q
// of every partial goes to rank q, which sums it (rank order, fp32, rounded once) and sends the sum
// to every peer: 2 (R - 1) / R times the data. Every rank's output holds the owners' sums: the same
// bits everywhere. Buffers of their own: per rank three stages of a slot per sender for its chunk
// (``rs``, [3][ranks][tchunk]) and of the whole output (``ag``, [3][tcap]); emptied as the one-shot
// slots are (the previous call's, by their owner), with the state of their own.
struct TParams {
  const __nv_bfloat16* x;
  __nv_bfloat16* out;               // may be x
  __nv_bfloat16* rs[MAX_RANKS];
  __nv_bfloat16* ag[MAX_RANKS];
  int64_t* state;                   // this rank's: [0] calls, [1] arrivals, [2] elements of the last call
  int64_t tcap;                     // elements of the largest call (the ag stage)
  int64_t tchunk;                   // elements per rs slot
  int64_t n;
  int rank, ranks;
};

__device__ __forceinline__ int64_t chunk_packets(int64_t n, int ranks) {
  return ((n + ranks - 1) / ranks + 7) / 8;
}

__global__ void lamport_two_shot_kernel(const TParams p) {
  pdl_wait();
  __shared__ int64_t s_call, s_clear;
  if (threadIdx.x == 0) {
    s_call = *reinterpret_cast<volatile int64_t*>(p.state);
    s_clear = *reinterpret_cast<volatile int64_t*>(p.state + 2);
  }
  __syncthreads();
  const int64_t call = s_call, clear_n = s_clear;
  const int64_t stage = call % 3, prev = (call + 2) % 3;
  const int64_t np = p.n / 8, cp = chunk_packets(p.n, p.ranks);
  const int64_t per = (cp + gridDim.x - 1) / gridDim.x;
  const int64_t lo = blockIdx.x * per, hi = std::min<int64_t>(lo + per, cp);
  const int t = threadIdx.x;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  uint4* out = reinterpret_cast<uint4*>(p.out);
  const int64_t rslot = p.tchunk / 8, agstage = p.tcap / 8;
  // reduce-scatter: chunk q of this partial to owner q
  for (int k = 1; k < p.ranks; ++k) {
    const int q = (p.rank + k) % p.ranks;
    uint4* dst = reinterpret_cast<uint4*>(p.rs[q]) + (stage * p.ranks + p.rank) * rslot;
    for (int64_t i = lo + t; i < hi; i += THREADS) {
      const int64_t g = q * cp + i;
      if (g < np) st_volatile_v4(dst + i, no_neg_zero(x[g]));
    }
  }
  pdl_launch_dependents();
  if (threadIdx.x == blockDim.x - 1) {  // counted in once its packets are on their way (lamport_arrive)
    auto* arrived = reinterpret_cast<unsigned long long*>(p.state + 1);
    if (atomicAdd(arrived, 1ull) + 1 == gridDim.x) {
      *arrived = 0;
      p.state[2] = p.n;
      *reinterpret_cast<volatile int64_t*>(p.state) = call + 1;
    }
  }
  {  // empty the previous call's slots of this rank (every CTA a share)
    const uint4 empty = make_uint4(EMPTY2, EMPTY2, EMPTY2, EMPTY2);
    const int64_t pnp = clear_n / 8, pcp = chunk_packets(clear_n, p.ranks);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * THREADS;
    uint4* rsb = reinterpret_cast<uint4*>(p.rs[p.rank]) + prev * p.ranks * rslot;
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * THREADS + t; g < p.ranks * pcp; g += stride) {
      const int64_t q = g / pcp;
      if (q != p.rank) rsb[q * rslot + (g - q * pcp)] = empty;
    }
    uint4* agb = reinterpret_cast<uint4*>(p.ag[p.rank]) + prev * agstage;
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * THREADS + t; g < pnp; g += stride) {
      if (g / pcp != p.rank) agb[g] = empty;
    }
  }
  // this rank's chunk: the sum in rank order, then to every peer
  const uint4* rsm = reinterpret_cast<const uint4*>(p.rs[p.rank]) + stage * p.ranks * rslot;
  for (int64_t i = lo + t; i < hi; i += THREADS) {
    const int64_t g = p.rank * cp + i;
    if (g >= np) break;
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    sum_arrived(p.ranks, p.rank, [&](int q) { return rsm + q * rslot + i; }, no_neg_zero(x[g]), acc);
    Packet<8> o;
    o.round_from(acc);
    const uint4 sum = no_neg_zero(o.u);
    out[g] = sum;
    for (int k = 1; k < p.ranks; ++k) {
      const int q = (p.rank + k) % p.ranks;
      st_volatile_v4(reinterpret_cast<uint4*>(p.ag[q]) + stage * agstage + g, sum);
    }
  }
  // the other owners' sums: every owner's packet loaded first, then the late ones polled again
  const uint4* agm = reinterpret_cast<const uint4*>(p.ag[p.rank]) + stage * agstage;
  for (int64_t i = lo + t; i < hi; i += THREADS) {
    uint4 got[MAX_RANKS];
#pragma unroll
    for (int q = 0; q < MAX_RANKS; ++q) {
      if (q < p.ranks && q != p.rank && q * cp + i < np) got[q] = ld_volatile_v4(agm + q * cp + i);
    }
#pragma unroll
    for (int q = 0; q < MAX_RANKS; ++q) {
      if (q < p.ranks && q != p.rank && q * cp + i < np) {
        while (not_arrived(got[q])) got[q] = ld_volatile_v4(agm + q * cp + i);
        out[q * cp + i] = got[q];
      }
    }
  }
}

// ------------------------------------------------------------------ multicast two-shot (NVLS)
// The all-reduce of [rows, width] partials in two hops, the second through the NVSwitch's multicast. Rank s owns segment
// s of every row (its packets [s * seg, (s + 1) * seg)), or (by_row) rows s, s + R, .... Every rank stores what rank s
// owns of its partial into its slot of rank s's slot buffer (one unicast store per packet: (R - 1) / R of a partial
// leaves a rank, where a one-shot kernel sends R - 1 copies of all of it), the owner sums what it owns in rank order
// (fp32, rounded once: the same bits wherever they are read) and stores the sum once to the multicast address of the
// ranks' gather buffers, which the switch writes into every rank's, the owner's too. Every rank polls its own gather
// buffer until a row has arrived (Lamport: -0.0 = empty; the owner's -0.0 sums are sent as +0.0, as the other kernels
// do), then writes it out or (NORM) adds the residual and normalizes the row (all_reduce_add_norm_kernel's epilogue):
// one CTA per row, a thread per packet, the CTAs looping over rows when there are more rows than CTAs (all CTAs of a
// call resident: they wait for each other). Buffers: per rank a slot buffer ([3][rows][ranks][seg], or by_row
// [3][rows / R][ranks][P]) and a gather buffer [3][rows][P] (stage pitch ``stage``), the latter physical memory bound to
// one multicast object (AllReduce, cuMulticastCreate); emptied as the one-shot slots are (the previous call's stage, by
// its owner: it has read all of it, what it owns included, whose multicast it waits for too).
struct MParams {
  const __nv_bfloat16* x;           // [rows, P * 8]
  __nv_bfloat16* out;               // plain: the sum (may be x)
  const __nv_bfloat16* residual;    // NORM
  const __nv_bfloat16* weight;      // NORM: [P * 8]
  __nv_bfloat16* norm_out;          // NORM
  __nv_bfloat16* residual_out;      // NORM
  __nv_bfloat16* rs[MAX_RANKS];     // every rank's slot buffer
  __nv_bfloat16* ag;                // this rank's gather buffer (unicast address)
  __nv_bfloat16* agmc;              // the gather buffers' multicast address
  int64_t* state;                   // this rank's: [0] calls, [1] arrivals, [2] slot and [3] gather packets of the last call
  int64_t stage;                    // packets per stage of either buffer
  int rows, P, seg;                 // rows, 16-byte packets per row, packets per segment (ceil(P / ranks))
  float eps;
  int rank, ranks;
  int by_row;                       // rank r owns rows r, r + R, ... (else segment r of every row)
};

// A store to every rank through the multicast address: the NVSwitch writes it into every device's memory bound to the
// multicast object. (Weak stores to peers or to the multicast address instead of volatile / relaxed ones, measured:
// no difference.)
__device__ __forceinline__ void mc_st_v4(void* addr, const uint4& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(addr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

template <bool NORM>
__global__ void mc_two_shot_kernel(const MParams p) {
  pdl_wait();
  __shared__ int64_t s_call, s_nrs, s_nag;
  __shared__ float part[32];
  const int t = threadIdx.x;
  const int P = p.P, seg = p.seg, R = p.ranks;
  const bool by_row = p.by_row;
  const int64_t rpitch = static_cast<int64_t>(R) * seg;  // by segment: a row's packets in a slot buffer
  if (t == 0) {
    s_call = *reinterpret_cast<volatile int64_t*>(p.state);
    s_nrs = *reinterpret_cast<volatile int64_t*>(p.state + 2);
    s_nag = *reinterpret_cast<volatile int64_t*>(p.state + 3);
  }
  __syncthreads();
  const int64_t call = s_call, prev_nrs = s_nrs, prev_nag = s_nag;
  const int64_t stage = call % 3, prev = (call + 2) % 3;
  const bool live = t < P;  // this thread's packet of a row: t
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  const int kq = live ? t / seg : 0;  // by segment: the owner of this thread's packet, and its place in the segment
  const int ki = t - kq * seg;
  auto owner = [&](int row) { return by_row ? row % R : kq; };
  // where sender s's packet of this thread in ``row`` sits in its owner's slot buffer (packets from the stage's start)
  auto slot = [&](int row, int s) -> int64_t {
    return by_row ? (static_cast<int64_t>(row / R) * R + s) * P + t : row * rpitch + static_cast<int64_t>(s) * seg + ki;
  };
  // 1. this thread's packet of every row of this CTA to its owner (what this rank owns stays where it is)
  if (live) {
    for (int row = blockIdx.x; row < p.rows; row += gridDim.x) {
      const int q = owner(row);
      if (q != p.rank) {
        st_volatile_v4(reinterpret_cast<uint4*>(p.rs[q]) + stage * p.stage + slot(row, p.rank),
                       no_neg_zero(x[static_cast<int64_t>(row) * P + t]));
      }
    }
  }
  pdl_launch_dependents();
  // the CTA has read the state: count it in (after its packets are on their way: the atomic's round trip would hold its
  // first warp's stores back); the last CTA sets the next call's numbers
  if (t == static_cast<int>(blockDim.x) - 1) {
    auto* arrived = reinterpret_cast<unsigned long long*>(p.state + 1);
    if (atomicAdd(arrived, 1ull) + 1 == gridDim.x) {
      *arrived = 0;
      p.state[2] = by_row ? (static_cast<int64_t>(p.rows) + R - 1) / R * R * P : p.rows * rpitch;  // slot packets used
      p.state[3] = static_cast<int64_t>(p.rows) * P;                                             // gather packets used
      *reinterpret_cast<volatile int64_t*>(p.state) = call + 1;
    }
  }
  {  // empty the previous call's stage of this rank's buffers (every thread of the grid a share)
    const uint4 empty = make_uint4(EMPTY2, EMPTY2, EMPTY2, EMPTY2);
    uint4* rsb = reinterpret_cast<uint4*>(p.rs[p.rank]) + prev * p.stage;
    uint4* agb = reinterpret_cast<uint4*>(p.ag) + prev * p.stage;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + t; g < prev_nrs + prev_nag; g += stride) {
      if (g < prev_nrs) {
        rsb[g] = empty;
      } else {
        agb[g - prev_nrs] = empty;
      }
    }
  }
  // 2. what this rank owns of every row of this CTA: the senders' packets in rank order, the sum to every rank at once
  if (live) {
    const uint4* mine = reinterpret_cast<const uint4*>(p.rs[p.rank]) + stage * p.stage;
    uint4* mc = reinterpret_cast<uint4*>(p.agmc) + stage * p.stage + t;
    for (int row = blockIdx.x; row < p.rows; row += gridDim.x) {
      if (owner(row) != p.rank) continue;
      float acc[8];
      for (int e = 0; e < 8; ++e) acc[e] = 0.f;
      sum_arrived(R, p.rank, [&](int s) { return mine + slot(row, s); }, no_neg_zero(x[static_cast<int64_t>(row) * P + t]),
                  acc);
      Packet<8> o;
      o.round_from(acc);
      mc_st_v4(mc + static_cast<int64_t>(row) * P, no_neg_zero(o.u));
    }
  }
  // (the other threads wait here, not polling: at eight ranks their loads held the owner's back, 8.0 against 9.4 us per
  // call at one row, 9.6 against 11.9 at 64; at four ranks the same either way)
  __syncthreads();
  // 3. every row of this CTA as it arrives in this rank's gather buffer (all of it, what this rank owns too)
  const uint4* agl = reinterpret_cast<const uint4*>(p.ag) + stage * p.stage;
  for (int row = blockIdx.x; row < p.rows; row += gridDim.x) {
    const int64_t at = static_cast<int64_t>(row) * P + t;
    uint4 got = make_uint4(0, 0, 0, 0);
    if (live) {
      got = ld_volatile_v4(agl + at);
      while (not_arrived(got)) got = ld_volatile_v4(agl + at);
    }
    if constexpr (!NORM) {
      if (live) reinterpret_cast<uint4*>(p.out)[at] = got;
    } else {
      float v[8];
      float sq = 0.f;
      if (live) {
        for (int e = 0; e < 8; ++e) v[e] = 0.f;
        add_packet(v, got);  // the all-reduce's bf16 output
        add_packet(v, reinterpret_cast<const uint4*>(p.residual)[at]);
        Packet<8> ro;
        ro.round_from(v);
        ro.store(p.residual_out, at);
        for (int e = 0; e < 8; ++e) sq += v[e] * v[e];
      }
      // the row's sum of squares: warps, then the CTA
      for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      __syncthreads();  // (part may still be read for the previous row)
      if ((t & 31) == 0) part[t >> 5] = sq;
      __syncthreads();
      if (t < 32) {
        float w = t < static_cast<int>((blockDim.x + 31) / 32) ? part[t] : 0.f;
        for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
        if (t == 0) part[0] = w;
      }
      __syncthreads();
      const float rms = rsqrtf(part[0] / static_cast<float>(P * 8) + p.eps);
      if (live) {
        Packet<8> w;
        w.load(p.weight, t);
        float wf[8];
        for (int e = 0; e < 8; ++e) wf[e] = 0.f;
        w.add_to(wf);
        float o8[8];
        for (int e = 0; e < 8; ++e) o8[e] = v[e] * rms * wf[e];
        Packet<8> out;
        out.round_from(o8);
        out.store(p.norm_out, at);
      }
    }
  }
}

// A cluster kernel: clusters of ``cluster`` CTAs along x, with PDL as launch_pdl.
template <typename K, typename P>
void launch_cluster_pdl(K kernel, int grid, int cluster, bool pdl, cudaStream_t stream, const P& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(THREADS);
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(cluster);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp lamport cluster launch: " << cudaGetErrorString(err);
}

template <typename K, typename P>
void launch_pdl(K kernel, int grid, bool pdl, cudaStream_t stream, const P& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(THREADS);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp lamport launch: " << cudaGetErrorString(err);
}

LParams lamport_params(int64_t lbuf0, int64_t lbuf1, int64_t lbuf2, int64_t lbuf3, int64_t lbuf4, int64_t lbuf5,
                       int64_t lbuf6, int64_t lbuf7, int64_t lstate, int64_t lcap, int64_t n, int64_t rank,
                       int64_t ranks) {
  TVM_FFI_ICHECK(ranks >= 2 && ranks <= MAX_RANKS && rank >= 0 && rank < ranks) << "tp lamport: rank " << rank << " of " << ranks;
  TVM_FFI_ICHECK(n % 8 == 0 && n <= lcap && lcap % 8 == 0) << "tp lamport: n=" << n << " lcap=" << lcap;
  LParams p{};
  const int64_t lb[MAX_RANKS] = {lbuf0, lbuf1, lbuf2, lbuf3, lbuf4, lbuf5, lbuf6, lbuf7};
  for (int r = 0; r < MAX_RANKS; ++r) p.lbuf[r] = reinterpret_cast<__nv_bfloat16*>(lb[r]);
  p.lstate = reinterpret_cast<int64_t*>(lstate);
  p.lcap = lcap;
  p.n = n;
  p.rank = static_cast<int>(rank);
  p.ranks = static_cast<int>(ranks);
  return p;
}

}  // namespace

// own + inbox (two ranks' partials of one all-reduce, rank order), + residual, RMSNorm: rows x hidden.
void tp_add_add_norm(int64_t own, int64_t inbox, int64_t residual, int64_t weight, int64_t norm_out, int64_t residual_out,
                     int64_t rows, int64_t hidden, double eps, int64_t own_first, int64_t stream) {
  TVM_FFI_ICHECK(hidden % 8 == 0 && hidden <= 8 * THREADS * MAX_PK) << "tp_add_add_norm: hidden " << hidden;
  if (rows == 0) return;
  LocalNormParams q{};
  q.own = reinterpret_cast<const __nv_bfloat16*>(own);
  q.inbox = reinterpret_cast<const __nv_bfloat16*>(inbox);
  q.residual = reinterpret_cast<const __nv_bfloat16*>(residual);
  q.weight = reinterpret_cast<const __nv_bfloat16*>(weight);
  q.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out);
  q.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out);
  q.hidden = static_cast<int>(hidden);
  q.eps = static_cast<float>(eps);
  q.own_first = static_cast<int>(own_first);
  add_add_norm_kernel<<<static_cast<unsigned>(rows), THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(q);
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_add_add_norm launch: " << cudaGetErrorString(err);
}

// x, out: this rank's partial and its sum (n bf16 elements; out may be x). inbox0..3 /
// state0..3: the ranks' inboxes ([senders][2][cap] elements) and states in rank order (0
// beyond ``ranks``). grid: CTAs, the same on every rank for the same n.
void tp_all_reduce(int64_t x, int64_t out, int64_t inbox0, int64_t inbox1, int64_t inbox2, int64_t inbox3,
                   int64_t inbox4, int64_t inbox5, int64_t inbox6, int64_t inbox7, int64_t state0, int64_t state1,
                   int64_t state2, int64_t state3, int64_t state4, int64_t state5, int64_t state6, int64_t state7,
                   int64_t cap, int64_t n, int64_t rank, int64_t ranks, int64_t grid, int64_t mode, int64_t stream) {
  TVM_FFI_ICHECK(ranks >= 2 && ranks <= MAX_RANKS && rank >= 0 && rank < ranks) << "tp_all_reduce: rank " << rank << " of " << ranks;
  TVM_FFI_ICHECK(n <= cap && grid >= 1 && grid <= MAX_CTAS) << "tp_all_reduce: n=" << n << " cap=" << cap << " grid=" << grid;
  if (n == 0) return;
  Params p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  const int64_t in[MAX_RANKS] = {inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7};
  const int64_t st[MAX_RANKS] = {state0, state1, state2, state3, state4, state5, state6, state7};
  for (int r = 0; r < MAX_RANKS; ++r) {
    p.inbox[r] = reinterpret_cast<__nv_bfloat16*>(in[r]);
    p.state[r] = reinterpret_cast<int64_t*>(st[r]);
  }
  p.cap = cap;
  p.n = n;
  p.rank = static_cast<int>(rank);
  p.ranks = static_cast<int>(ranks);
  p.mode = static_cast<int>(mode);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  int64_t align = x | out;
  for (int r = 0; r < MAX_RANKS; ++r) align |= in[r];
  const bool wide = n % 8 == 0 && cap % 8 == 0 && (align & 15) == 0;
  if (wide) {
    all_reduce_kernel<8><<<static_cast<unsigned>(grid), THREADS, 0, s>>>(p);
  } else {
    all_reduce_kernel<1><<<static_cast<unsigned>(grid), THREADS, 0, s>>>(p);
  }
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_all_reduce launch: " << cudaGetErrorString(err);
}

// The all-reduce of this rank's partial x [rows, hidden] with the residual add and RMSNorm after it:
// norm_out = rmsnorm(sum + residual) * weight, residual_out = sum + residual (all_reduce_add_norm_kernel).
void tp_all_reduce_add_norm(int64_t x, int64_t residual, int64_t weight, int64_t norm_out, int64_t residual_out,
                            int64_t inbox0, int64_t inbox1, int64_t inbox2, int64_t inbox3, int64_t inbox4,
                            int64_t inbox5, int64_t inbox6, int64_t inbox7, int64_t state0, int64_t state1,
                            int64_t state2, int64_t state3, int64_t state4, int64_t state5, int64_t state6,
                            int64_t state7, int64_t cap, int64_t rows, int64_t hidden, double eps, int64_t rank,
                            int64_t ranks, int64_t stream) {
  TVM_FFI_ICHECK(ranks >= 2 && ranks <= MAX_RANKS && rank >= 0 && rank < ranks) << "tp_all_reduce_add_norm: rank " << rank;
  TVM_FFI_ICHECK(hidden % 8 == 0 && hidden <= 8 * THREADS * MAX_PK) << "tp_all_reduce_add_norm: hidden " << hidden;
  TVM_FFI_ICHECK(rows >= 1 && rows <= MAX_CTAS && rows * hidden <= cap) << "tp_all_reduce_add_norm: rows " << rows;
  NormParams q{};
  q.ar.x = reinterpret_cast<const __nv_bfloat16*>(x);
  q.ar.out = nullptr;
  const int64_t in[MAX_RANKS] = {inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7};
  const int64_t st[MAX_RANKS] = {state0, state1, state2, state3, state4, state5, state6, state7};
  for (int r = 0; r < MAX_RANKS; ++r) {
    q.ar.inbox[r] = reinterpret_cast<__nv_bfloat16*>(in[r]);
    q.ar.state[r] = reinterpret_cast<int64_t*>(st[r]);
  }
  q.ar.cap = cap;
  q.ar.n = rows * hidden;
  q.ar.rank = static_cast<int>(rank);
  q.ar.ranks = static_cast<int>(ranks);
  q.ar.mode = 1;
  q.residual = reinterpret_cast<const __nv_bfloat16*>(residual);
  q.weight = reinterpret_cast<const __nv_bfloat16*>(weight);
  q.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out);
  q.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out);
  q.hidden = static_cast<int>(hidden);
  q.eps = static_cast<float>(eps);
  all_reduce_add_norm_kernel<<<static_cast<unsigned>(rows), THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(q);
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_all_reduce_add_norm launch: " << cudaGetErrorString(err);
}

// A copy between devices of one process on ``stream`` and nothing else: the copy engine moves it
// over the peer mapping. (PyTorch's copy between devices also orders the copy with the
// destination device's current stream, both ways; the overlapped all-reduce orders its copies
// itself, with events.)
void tp_peer_copy(int64_t dst, int64_t src, int64_t bytes, int64_t stream) {
  if (bytes == 0) return;
  cudaError_t err = cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), static_cast<size_t>(bytes),
                                    cudaMemcpyDefault, reinterpret_cast<cudaStream_t>(stream));
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_peer_copy: " << cudaGetErrorString(err);
}


// The Lamport all-reduce of this rank's partial x [n] (n a multiple of 8, 16-byte aligned) into out.
void tp_lamport_all_reduce(int64_t x, int64_t out, int64_t lbuf0, int64_t lbuf1, int64_t lbuf2, int64_t lbuf3,
                           int64_t lbuf4, int64_t lbuf5, int64_t lbuf6, int64_t lbuf7, int64_t lstate, int64_t lcap,
                           int64_t n, int64_t rank, int64_t ranks, int64_t grid, int64_t pdl, int64_t stream) {
  LParams p = lamport_params(lbuf0, lbuf1, lbuf2, lbuf3, lbuf4, lbuf5, lbuf6, lbuf7, lstate, lcap, n, rank, ranks);
  TVM_FFI_ICHECK(grid >= 1 && grid <= MAX_CTAS) << "tp_lamport_all_reduce: grid " << grid;
  if (n == 0) return;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  launch_pdl(lamport_all_reduce_kernel, static_cast<int>(grid), pdl != 0, reinterpret_cast<cudaStream_t>(stream), p);
}

// The Lamport all-reduce of x [rows, hidden] with the residual add and RMSNorm after it (split CTAs per row).
void tp_lamport_add_norm(int64_t x, int64_t residual, int64_t weight, int64_t norm_out, int64_t residual_out,
                         int64_t lbuf0, int64_t lbuf1, int64_t lbuf2, int64_t lbuf3, int64_t lbuf4, int64_t lbuf5,
                         int64_t lbuf6, int64_t lbuf7, int64_t lstate, int64_t lcap, int64_t rows, int64_t hidden,
                         int64_t split, double eps, int64_t rank, int64_t ranks, int64_t pdl, int64_t stream) {
  LParams p = lamport_params(lbuf0, lbuf1, lbuf2, lbuf3, lbuf4, lbuf5, lbuf6, lbuf7, lstate, lcap, rows * hidden, rank, ranks);
  TVM_FFI_ICHECK(hidden % 8 == 0 && hidden <= 8 * THREADS * MAX_PK) << "tp_lamport_add_norm: hidden " << hidden;
  TVM_FFI_ICHECK(rows >= 1 && split >= 1 && rows * split <= MAX_CTAS) << "tp_lamport_add_norm: rows " << rows << " split " << split;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.residual = reinterpret_cast<const __nv_bfloat16*>(residual);
  p.weight = reinterpret_cast<const __nv_bfloat16*>(weight);
  p.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out);
  p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out);
  p.hidden = static_cast<int>(hidden);
  p.split = static_cast<int>(split);
  p.eps = static_cast<float>(eps);
  launch_pdl(lamport_add_norm_kernel, static_cast<int>(rows * split), pdl != 0, reinterpret_cast<cudaStream_t>(stream), p);
}

// lamport_add_norm_kernel's work with the split CTAs of a row as a cluster (lamport_add_norm_cluster_kernel).
void tp_lamport_add_norm_cluster(int64_t x, int64_t residual, int64_t weight, int64_t norm_out, int64_t residual_out,
                                 int64_t lbuf0, int64_t lbuf1, int64_t lbuf2, int64_t lbuf3, int64_t lbuf4, int64_t lbuf5,
                                 int64_t lbuf6, int64_t lbuf7, int64_t lstate, int64_t lcap, int64_t rows, int64_t hidden,
                                 int64_t split, double eps, int64_t rank, int64_t ranks, int64_t pdl, int64_t stream) {
  LParams p = lamport_params(lbuf0, lbuf1, lbuf2, lbuf3, lbuf4, lbuf5, lbuf6, lbuf7, lstate, lcap, rows * hidden, rank, ranks);
  TVM_FFI_ICHECK(hidden % 8 == 0 && hidden <= 8 * THREADS * MAX_PK) << "tp_lamport_add_norm_cluster: hidden " << hidden;
  TVM_FFI_ICHECK(rows >= 1 && split >= 1 && split <= 8 && rows * split <= MAX_CTAS)
      << "tp_lamport_add_norm_cluster: rows " << rows << " split " << split;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.residual = reinterpret_cast<const __nv_bfloat16*>(residual);
  p.weight = reinterpret_cast<const __nv_bfloat16*>(weight);
  p.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out);
  p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out);
  p.hidden = static_cast<int>(hidden);
  p.split = static_cast<int>(split);
  p.eps = static_cast<float>(eps);
  launch_cluster_pdl(lamport_add_norm_cluster_kernel, static_cast<int>(rows * split), static_cast<int>(split), pdl != 0,
                     reinterpret_cast<cudaStream_t>(stream), p);
}

// Clusters of ``split`` CTAs of lamport_add_norm_cluster_kernel that the current device holds at once (every CTA
// of a call must be resident: they wait for their peers' CTAs).
int64_t tp_lamport_cluster_capacity(int64_t split) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(split * 64));
  cfg.blockDim = dim3(THREADS);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(split);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int clusters = 0;
  cudaError_t err = cudaOccupancyMaxActiveClusters(&clusters, lamport_add_norm_cluster_kernel, &cfg);
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_lamport_cluster_capacity: " << cudaGetErrorString(err);
  return clusters;
}

// The two-shot Lamport all-reduce of x [n] into out (n a multiple of 8, 16-byte aligned).
void tp_two_shot_all_reduce(int64_t x, int64_t out, int64_t rs0, int64_t rs1, int64_t rs2, int64_t rs3, int64_t rs4,
                            int64_t rs5, int64_t rs6, int64_t rs7, int64_t ag0, int64_t ag1, int64_t ag2, int64_t ag3,
                            int64_t ag4, int64_t ag5, int64_t ag6, int64_t ag7, int64_t state, int64_t tcap,
                            int64_t tchunk, int64_t n, int64_t rank, int64_t ranks, int64_t grid, int64_t pdl,
                            int64_t stream) {
  TVM_FFI_ICHECK(ranks >= 2 && ranks <= MAX_RANKS && rank >= 0 && rank < ranks) << "tp two-shot: rank " << rank << " of " << ranks;
  TVM_FFI_ICHECK(n % 8 == 0 && n <= tcap && tcap % 8 == 0 && tchunk % 8 == 0 && (n + ranks - 1) / ranks <= tchunk)
      << "tp two-shot: n=" << n << " tcap=" << tcap << " tchunk=" << tchunk;
  TVM_FFI_ICHECK(grid >= 1 && grid <= MAX_CTAS) << "tp two-shot: grid " << grid;
  if (n == 0) return;
  TParams p{};
  const int64_t r[MAX_RANKS] = {rs0, rs1, rs2, rs3, rs4, rs5, rs6, rs7};
  const int64_t a[MAX_RANKS] = {ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7};
  for (int i = 0; i < MAX_RANKS; ++i) {
    p.rs[i] = reinterpret_cast<__nv_bfloat16*>(r[i]);
    p.ag[i] = reinterpret_cast<__nv_bfloat16*>(a[i]);
  }
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.state = reinterpret_cast<int64_t*>(state);
  p.tcap = tcap;
  p.tchunk = tchunk;
  p.n = n;
  p.rank = static_cast<int>(rank);
  p.ranks = static_cast<int>(ranks);
  launch_pdl(lamport_two_shot_kernel, static_cast<int>(grid), pdl != 0, reinterpret_cast<cudaStream_t>(stream), p);
}


// Copies between devices of one process in one kernel: table [count][3] int64 = (source, destination, bytes) on the
// launching device, the addresses anywhere the device may read / write (peer memory over the peer mapping). The
// static inputs of a tensor-parallel graph go from rank 0 to every rank this way (``ParallelGraph.replay``): one
// launch where a copy per input and rank took ~3 us each on rank 0's stream (77 a decode step at 8 ranks).
__global__ void multi_copy_kernel(const int64_t* table, int count) {
  for (int c = blockIdx.x; c < count; c += gridDim.x) {
    const char* src = reinterpret_cast<const char*>(table[3 * c]);
    char* dst = reinterpret_cast<char*>(table[3 * c + 1]);
    const int64_t n = table[3 * c + 2];
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(n)) & 15) == 0) {
      for (int64_t i = threadIdx.x; i < n / 16; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
      }
    } else {
      for (int64_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
  }
}

void tp_multi_copy(int64_t table, int64_t count, int64_t stream) {
  if (count <= 0) return;
  multi_copy_kernel<<<static_cast<unsigned>(std::min<int64_t>(count, 1024)), THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const int64_t*>(table), static_cast<int>(count));
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_multi_copy launch: " << cudaGetErrorString(err);
}

// The multicast two-shot all-reduce of x [rows, width] (mc_two_shot_kernel): plain into out, or (norm) with the residual
// add and RMSNorm after it into norm_out / residual_out. rs0..7: the ranks' slot buffers; ag / agmc: this rank's gather
// buffer and the gather buffers' multicast address; stage: packets per stage of both; grid: CTAs (each a row at a time).
void tp_mc_all_reduce(int64_t x, int64_t out, int64_t residual, int64_t weight, int64_t norm_out, int64_t residual_out,
                      int64_t rs0, int64_t rs1, int64_t rs2, int64_t rs3, int64_t rs4, int64_t rs5, int64_t rs6, int64_t rs7,
                      int64_t ag, int64_t agmc, int64_t state, int64_t stage, int64_t rows, int64_t width, double eps,
                      int64_t norm, int64_t rank, int64_t ranks, int64_t grid, int64_t by_row, int64_t pdl, int64_t stream) {
  TVM_FFI_ICHECK(ranks >= 2 && ranks <= MAX_RANKS && rank >= 0 && rank < ranks) << "tp mc: rank " << rank << " of " << ranks;
  TVM_FFI_ICHECK(width % 8 == 0 && width / 8 <= 1024 && width / 8 >= ranks && rows >= 1 && grid >= 1 && grid <= rows)
      << "tp mc: rows " << rows << " width " << width << " grid " << grid;
  MParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.residual = reinterpret_cast<const __nv_bfloat16*>(residual);
  p.weight = reinterpret_cast<const __nv_bfloat16*>(weight);
  p.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out);
  p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out);
  const int64_t r[MAX_RANKS] = {rs0, rs1, rs2, rs3, rs4, rs5, rs6, rs7};
  for (int k = 0; k < MAX_RANKS; ++k) p.rs[k] = reinterpret_cast<__nv_bfloat16*>(r[k]);
  p.ag = reinterpret_cast<__nv_bfloat16*>(ag);
  p.agmc = reinterpret_cast<__nv_bfloat16*>(agmc);
  p.state = reinterpret_cast<int64_t*>(state);
  p.stage = stage;
  p.rows = static_cast<int>(rows);
  p.P = static_cast<int>(width / 8);
  p.ranks = static_cast<int>(ranks);
  p.rank = static_cast<int>(rank);
  p.seg = (p.P + p.ranks - 1) / p.ranks;
  p.eps = static_cast<float>(eps);
  p.by_row = static_cast<int>(by_row != 0);
  TVM_FFI_ICHECK(rows * static_cast<int64_t>(ranks) * p.seg <= stage && (rows + ranks - 1) / ranks * ranks * p.P <= stage)
      << "tp mc: " << rows << " rows exceed the stage";
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(static_cast<unsigned>((p.P + 31) / 32 * 32));
  cfg.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err = norm ? cudaLaunchKernelEx(&cfg, mc_two_shot_kernel<true>, p) : cudaLaunchKernelEx(&cfg, mc_two_shot_kernel<false>, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp mc launch: " << cudaGetErrorString(err);
}

// CTAs of mc_two_shot_kernel on rows of ``width`` elements that the current device holds at once (every CTA of a call
// must be resident: they wait for each other).
int64_t tp_mc_capacity(int64_t width, int64_t norm) {
  const int threads = static_cast<int>((width / 8 + 31) / 32 * 32);
  int per_sm = 0;
  cudaError_t err = norm ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mc_two_shot_kernel<true>, threads, 0)
                         : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mc_two_shot_kernel<false>, threads, 0);
  TVM_FFI_ICHECK(err == cudaSuccess) << "tp_mc_capacity: " << cudaGetErrorString(err);
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return static_cast<int64_t>(per_sm) * sms;
}

// The Lamport all-reduce of x [rows, hidden], then a sandwich norm (lamport_add_norm2_kernel).
void tp_lamport_add_norm2(int64_t x, int64_t residual, int64_t weight, int64_t weight2, int64_t norm_out,
                          int64_t residual_out, int64_t lbuf0, int64_t lbuf1, int64_t lbuf2, int64_t lbuf3, int64_t lbuf4,
                          int64_t lbuf5, int64_t lbuf6, int64_t lbuf7, int64_t lstate, int64_t lcap, int64_t rows,
                          int64_t hidden, int64_t split, double eps, double eps2, int64_t rank, int64_t ranks, int64_t pdl,
                          int64_t stream) {
  LParams p = lamport_params(lbuf0, lbuf1, lbuf2, lbuf3, lbuf4, lbuf5, lbuf6, lbuf7, lstate, lcap, rows * hidden, rank, ranks);
  TVM_FFI_ICHECK(hidden % 8 == 0 && hidden <= 8 * THREADS * MAX_PK) << "tp_lamport_add_norm2: hidden " << hidden;
  TVM_FFI_ICHECK(rows >= 1 && split >= 1 && rows * split <= MAX_CTAS) << "tp_lamport_add_norm2: rows " << rows << " split " << split;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.residual = reinterpret_cast<const __nv_bfloat16*>(residual);
  p.weight = reinterpret_cast<const __nv_bfloat16*>(weight);
  p.weight2 = reinterpret_cast<const __nv_bfloat16*>(weight2);
  p.norm_out = reinterpret_cast<__nv_bfloat16*>(norm_out);
  p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out);
  p.hidden = static_cast<int>(hidden);
  p.split = static_cast<int>(split);
  p.eps = static_cast<float>(eps);
  p.eps2 = static_cast<float>(eps2);
  launch_pdl(lamport_add_norm2_kernel, static_cast<int>(rows * split), pdl != 0, reinterpret_cast<cudaStream_t>(stream), p);
}

}  // namespace simpleloop

TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_all_reduce, simpleloop::tp_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_peer_copy, simpleloop::tp_peer_copy);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_all_reduce_add_norm, simpleloop::tp_all_reduce_add_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_add_add_norm, simpleloop::tp_add_add_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_lamport_all_reduce, simpleloop::tp_lamport_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_lamport_add_norm, simpleloop::tp_lamport_add_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_two_shot_all_reduce, simpleloop::tp_two_shot_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_lamport_add_norm2, simpleloop::tp_lamport_add_norm2);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_lamport_add_norm_cluster, simpleloop::tp_lamport_add_norm_cluster);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_lamport_cluster_capacity, simpleloop::tp_lamport_cluster_capacity);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_mc_all_reduce, simpleloop::tp_mc_all_reduce);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_mc_capacity, simpleloop::tp_mc_capacity);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tp_multi_copy, simpleloop::tp_multi_copy);
