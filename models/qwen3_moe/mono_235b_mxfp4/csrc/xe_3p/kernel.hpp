// SPDX-License-Identifier: Apache-2.0
//
// Decode-only "mono" decoder layer for Qwen3-235B-A22B MXFP4
// (intel-ai/Qwen3-235B-A22B-Instruct-2507-MXFP4) at TP4 on Xe3p (CRI).
//
// One launch per decoder layer and rank: 32 work-groups x 256 work-items (16
// SIMD16 sub-groups, 512 GRF), one per Xe core, all resident. Work-groups hand
// data to each other through device-scope arrival counters that only grow
// (target = 32 x call); both tensor-parallel all-reduces run inside the kernel
// through mailboxes in the peer cards' memory (Level Zero IPC).
//
// Every GEMM runs on the matrix engine:
//   qkv (BF16)       DPAS (vISA), A = 8 weight rows (2D block loads from
//                    memory), B = x^T of the rows (<= 16 tokens = one N tile)
//   o_proj, w13, w2  the MXFP4 decode tile of vllm-xpu-kernels' grouped GEMM
//   (MXFP4 W4A4)     (run_tile: bdpas.e2m1 on prepacked B, block-scaled), A =
//                    MXFP4 rows written by the previous stage; the weights in
//                    the stock layout (w13: run_tile_nmap, tile.hpp)
//   attention        fp8 DPAS on the cache bytes (attn.hpp)
//
// Stages (rows R = 1, 2, 4, 8 or 16, a compile-time bucket); "->" a hand-off:
//   S0  residual add + input RMSNorm, distributed: WG w normalizes row w % 16,
//       half w / 16 of the columns                                 -> C_S0
//   S1  qkv, 72 rows a WG; the attention's work split (inputs only) -> C_QKV
//   S2  attention (attn.hpp): q / k norm + rope + fp8, the K / V
//       row to the cache, the cached tokens in 32-token tiles split over
//       all sub-groups, merged per WG and by the row's last WG, which
//       writes the MXFP4 attention output (o_proj A)               -> C_MRG
//   S4  o_proj tile of this WG's 128 columns, all-reduce #1, residual,
//       partial sum of squares and router partials                 -> C_O
//   S5a routing, one WG a row: RMSNorm scale, logits, top-8        -> C_RT
//   S5b every WG: expert table; MXFP4 x2 of this WG's columns into each
//       pair's row (rows grouped by expert)                        -> C_X
//   S6  w13 tiles (expert, 64 gate + 64 up columns of the same activations),
//   S7  then in the same WG SiLU-mul + MXFP4 of the tiles' activations
//                                                                  -> C_ACT
//   S8  w2 tiles (expert, 1024 columns)                            -> C_W2
//   S9  top-k weighted sum of this WG's 128 columns, all-reduce #2
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#if __has_include(<sycl/ext/oneapi/experimental/clock.hpp>)
  #include <sycl/ext/oneapi/experimental/clock.hpp>
  #define MONO_Q3MOE_HAS_SG_CLOCK 1
#endif
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>

#include <cmath>
#include <cstdint>

#include "tile.hpp"
#include "types.hpp"
#include "attn.hpp"

namespace mono_q3moe {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace gg = gpu::cutlass_kernel::grouped_gemm;
using bf16 = sycl::ext::oneapi::bfloat16;
using Item = sycl::nd_item<3>;

constexpr float FP4_MAX = 6.0f;
// A wait for a peer's all-reduce data gives up after WAIT_CYCLES (~1.7 s at
// 2.5 ticks / ns) and sets health FAILED: two such waits stay inside the
// driver's job timeout (xe job_timeout_ms 5000), which would otherwise kill
// the job first (device lost instead of a FAILED health word).
constexpr uint64_t WAIT_CYCLES = 1ull << 32;

// MXFP4 tiles (grouped GEMM decode): 128 columns on two K halves of the WG
// (o_proj, w13), 1024 columns on the whole WG (w2; 512: +0.4 us at 24 hot
// experts, +3.5 at random routing). run_tile's K-step prefetch distance: 2
// for the narrow tiles (0: +13 us a layer, 3 .. 8 slower than 2), none for w2
// (3 K steps; 1, 2: +1 .. 2 us).
constexpr int NARROW_N = 128, W13_256_N = 256, WIDE_N = 1024, KGROUPS = 2;
constexpr int NARROW_PF = 2, WIDE_PF = 0;
using TN8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 8, NARROW_N, 128, true,
                                 1, 8>;
using TN16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 16, NARROW_N, 128,
                                  true, 1, 8>;
using TN256_8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 8, W13_256_N, 128,
                                     true, 1, 16>;
using TN256_16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 16, W13_256_N, 128,
                                      true, 1, 16>;
using TW8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4W2, 8, WIDE_N, 128,
                                 true, 1, 16>;
using TW16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4W2, 16, WIDE_N, 128,
                                  true, 1, 16>;
constexpr int GROUP_SUM_FLOATS = (KGROUPS - 1) * 16 * (WGS / KGROUPS);

template <int R>
constexpr int log2r() {
  static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);
  return R == 1 ? 0 : R == 2 ? 1 : R == 4 ? 2 : R == 8 ? 3 : 4;
}

// ----------------------------------------------------------------------------
// SLM (bytes): a header that lives through the kernel, stage areas after it
constexpr int SLM_HDR = 8192;
constexpr int H_RS2 = 320, H_RE = 384, H_RW = 896, H_CNTE = 1408,
              H_ACTN = 1920, H_ACTE = 1984, H_ACTO = 2496, H_PAIRS = 3072,
              H_POSP = 3584, H_POSJ = 4096, H_POSI = 4608, H_SCOFF = 5120;
static_assert(H_SCOFF + (NE + 1) * 4 <= SLM_HDR);
// S0 / S1
constexpr int A0_RED = SLM_HDR;                         // float [16][16]
constexpr int A1_PART = A0_RED + NSG * MAXR * 4;         // float [16][9][128]
constexpr int A1_END = A1_PART + NSG * 9 * 128 * 4;
// S2: the attention's own area after the header
constexpr int A2_ATT = SLM_HDR;
// S4 .. S9
constexpr int A4_GS = SLM_HDR;                       // float group sums
constexpr int A4_OLOC = A4_GS + GROUP_SUM_FLOATS * 4;  // u16 [16][128]
constexpr int A4_YR = A4_OLOC + MAXR * COLS_PER_WG * 2;  // float [16][128]
constexpr int A4_R2 = A4_YR + MAXR * COLS_PER_WG * 4;    // float [16][128]
constexpr int A5_LGT = A4_R2 + MAXR * COLS_PER_WG * 4;   // float [16][128]
constexpr int A9_O2 = A5_LGT + MAXR * NE * 4;            // u16 [16][128]
constexpr int A9_END = A9_O2 + MAXR * COLS_PER_WG * 2;
static_assert(A1_END <= SLM_BYTES && A9_END <= SLM_BYTES);
static_assert(A2_ATT + mono_attn::SLM_BYTES <= SLM_BYTES);
static_assert(mono_attn::NWG == NWG && mono_attn::WGS == WGS &&
              mono_attn::MAXR == MAXR && mono_attn::QKV_N == QKV_N);
static_assert(MAX_CHUNKS >= MAXR * NWG);  // attention partials (row, WG)

// ----------------------------------------------------------------------------
// scalar helpers
inline float bfu(uint16_t u) { return sycl::bit_cast<float>((uint32_t)u << 16); }
inline uint16_t tobf(float f) { return sycl::bit_cast<uint16_t>(bf16(f)); }
inline float rbf(float f) { return bfu(tobf(f)); }

// MXFP4 quantization (per_token_group_quant_mxfp4): scale = pow2-ceil of
// max(|absmax| / 6, eps), e2m1 by RNE of the bf16-rounded value
inline float pow2_ceil_scale(float x, float& inv_scale) {
  const uint32_t xb = sycl::bit_cast<uint32_t>(x);
  const uint32_t e = (xb >> 23) + ((xb & 0x007FFFFFu) != 0u);
  float y_s;
  if (xb >= 0x00800000u && e <= 253u) {
    y_s = sycl::bit_cast<float>(e << 23);
    inv_scale = sycl::bit_cast<float>((254u - e) << 23);
  } else {
    const bool tiny = xb < 0x00800000u;
    const uint32_t sb = sycl::bit_cast<uint32_t>(tiny ? x * 0x1p64f : x);
    const uint32_t se =
        sycl::min((sb >> 23) + ((sb & 0x007FFFFFu) != 0u), 255u);
    y_s = sycl::bit_cast<float>(se << 23) * (tiny ? 0x1p-64f : 1.0f);
    if (sycl::isnan(x)) y_s = x;
    inv_scale = 1.0f / y_s;
  }
  return y_s;
}
inline float mx_scale(float absmax, float& inv_scale) {
  return pow2_ceil_scale(
      sycl::fmax(sycl::fabs(absmax / FP4_MAX), 1e-10f), inv_scale);
}
inline uint32_t e8m0_of(float y_s) {  // a power of two -> its e8m0 byte
  return (sycl::bit_cast<uint32_t>(y_s) >> 23) & 0xffu;
}
inline uint32_t fp4_code(float v, float inv) {  // float_to_fp4_e2m1
  const float x = sycl::fmax(-FP4_MAX, sycl::fmin(v * inv, FP4_MAX));
  const float b[7] = {
      0.25f + 0x1p-10f,
      0.75f - 0x1p-9f,
      1.25f + 0x1p-8f,
      1.75f - 0x1p-8f,
      2.5f + 0x1p-7f,
      3.5f - 0x1p-7f,
      5.0f + 0x1p-6f};
  const uint32_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  const float a = sycl::fabs(x);
  const uint32_t code = (a > b[0]) + (a >= b[1]) + (a > b[2]) + (a >= b[3]) +
                        (a > b[4]) + (a >= b[5]) + (a > b[6]);
  return code | sign;
}
// eight values -> one dword of e2m1 (element i in nibble i)
inline uint32_t fp4x8(const float (&v)[8], float inv) {
  uint32_t w = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    w |= fp4_code(v[i], inv) << (4 * i);
  return w;
}
inline void ld_bf8(const uint16_t* p, float (&o)[8]) {
  const sycl::vec<uint16_t, 8> v =
      *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(p);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    o[i] = bfu(v[i]);
}

// ----------------------------------------------------------------------------
// synchronization
using cnt_ref = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
inline uint32_t uc_load32(const uint32_t* p) {  // L1-uncached plain load
  // Xe3p falls back to the default policy for an L1-only hint.
  using L = syclex::cache_level;
  using M = intelex::cache_mode;
  constexpr auto hint = intelex::read_hint<
      intelex::cache_control<M::uncached, L::L1>,
      intelex::cache_control<M::cached, L::L2>>;
  syclex::annotated_ptr<const uint32_t, decltype(syclex::properties{hint})> a(p);
  return *a;
}
// The release fence makes this WG's global writes visible before the count.
// No device-scope acquire after the wait (it invalidates L1 on every thread):
// a WG reads another WG's hand-off data only after the matching wait and never
// touches those lines earlier in the same launch.
// (Tried: the barrier first, then one release fence by item 0 only: ~3.5 us
// a layer faster, but some runs then took ~1.4 ms a layer.)
inline void signal(Item it, uint32_t* c) {
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (it.get_local_linear_id() == 0)
    cnt_ref(*c).fetch_add(1u, sycl::memory_order::release);
}
inline void wait_for(Item it, uint32_t* c, uint32_t target) {
  if (it.get_local_linear_id() == 0)
    while ((int32_t)(cnt_ref(*c).load(sycl::memory_order::relaxed) - target) <
           0) {
    }
  sycl::group_barrier(it.get_group());
}

// mailbox words (64-bit, system scope: the peers write them over PCIe)
using mb_ref = sycl::atomic_ref<
    uint64_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;
using h_ref = sycl::atomic_ref<
    int,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
inline uint64_t sg_clock(uint64_t polls) {
#if defined(MONO_Q3MOE_HAS_SG_CLOCK) && defined(__SYCL_DEVICE_ONLY__)
  (void)polls;
  // DPC++ 2026.2 filters out intel_gpu_cri kernels using the SYCL clock
  // aspect. Emit the same SPIR-V subgroup clock read directly.
  return __spirv_ReadClockKHR(static_cast<int>(syclex::clock_scope::sub_group));
#else
  return polls << 10;
#endif
}
// Remote 16-byte WB store + LSC system fences & signals (DeepSymm pattern, SIMD16)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
using ArVec4 = uint32_t __attribute__((ext_vector_type(4)));
enum ArStoreCacheControl { kArL1WBL3WB = 7 };
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(
    __attribute__((opencl_global)) ArVec4* base,
    int offset,
    ArVec4 value,
    ArStoreCacheControl cache_control);
#endif

inline void ar_store_remote128(uint64_t* dst, sycl::vec<uint64_t, 2> val) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
  const ArVec4 packed = sycl::bit_cast<ArVec4>(val);
  __builtin_IB_lsc_store_global_uint4(
      (__attribute__((opencl_global)) ArVec4*)(dst), 0, packed, kArL1WBL3WB);
#else
  *reinterpret_cast<sycl::vec<uint64_t, 2>*>(dst) = val;
#endif
}

inline void ar_flush_sys_rel() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_fence.ugm.clean.gpu" ::: "memory");
#else
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#endif
}

inline void ar_invalidate_once(Item it) {
  if (it.get_local_linear_id() == 0) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
  }
  mono_attn::slm_barrier(it);
}

inline void ar_send_sig(uint32_t* addr, uint32_t tag) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_store.ugm.uc.uc (M1, 16) flat[%0]:a64 %1:d32"
               :
               : "rw"(addr), "rw"(tag)
               : "memory");
#else
  *addr = tag;
#endif
}

inline bool ar_wait_sig(uint32_t* addr, uint32_t tag, const uint32_t* cnt) {
  uint32_t cur = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_load.ugm.uc.uc (M1, 16) %0:d32 flat[%1]:a64"
               : "=rw"(cur)
               : "rw"(addr));
#else
  cur = *addr;
#endif
  if (cur == tag) return true;
  const uint64_t t0 = sg_clock(0);
  for (uint32_t n = 1;; ++n) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_load.ugm.uc.uc (M1, 16) %0:d32 flat[%1]:a64"
                 : "=rw"(cur)
                 : "rw"(addr));
#else
    cur = *addr;
#endif
    if (cur == tag) return true;
    if ((n & 255u) == 0) {
      int* h = reinterpret_cast<int*>(
          *reinterpret_cast<const volatile uint64_t*>(cnt + HEALTH_PTR));
      if (h == nullptr) continue;
      const bool failed = h_ref(h[H_FAILED]).load() != 0;
      if (failed || sg_clock(n) - t0 > WAIT_CYCLES) {
        if (!failed) h_ref(h[H_FAILED]).store(1);
        h_ref(h[H_TIMEOUTS]).fetch_add(1);
        return false;
      }
    }
  }
}

template <int R>
inline size_t mb_off(int slot, int ar, int src, int m, int col_word) {
  return (size_t)slot * MBOX_SLOT_WORDS + mb_base(log2r<R>()) +
         ((size_t)(ar * TPMAX + src) * R + m) * MB_ROW_WORDS + col_word;
}

inline uint64_t* peer_ptr(const Scratch& S, int idx) {
  return idx == 0 ? S.peer[0] : (idx == 1 ? S.peer[1] : (idx == 2 ? S.peer[2] : S.peer[3]));
}

inline uint32_t* sig_ptr(uint64_t* base, int ar, int phase, int slot, int src, int wg) {
  uint32_t* sp = reinterpret_cast<uint32_t*>(base + SIG_BASE_WORDS);
  const size_t idx = ((((size_t)ar * 2 + phase) * 2 + slot) * TPMAX + src) * NWG + wg;
  return sp + idx * SIG_STRIDE_U32;
}

constexpr int AR_WPR = 32;  // uint64 words a row (4 BF16 each)

// One-shot A/B signal-barrier all-reduce with optional work callback overlapped
// between signal send and signal wait (e.g., router_w preload in s4_oproj).
template <int R, class OverlapFn>
inline void allreduce_1shot(
    Item it,
    const Ptrs& P,
    const Scratch& S,
    uint16_t* buf,
    int ar,
    uint32_t call,
    bool fault,
    OverlapFn&& overlap_fn) {
  if (P.tp == 1) {
    overlap_fn();
    return;
  }
  const int wg = it.get_group_linear_id();
  const int lid = it.get_local_linear_id();
  const int slot = (int)(call & 1u);
  constexpr int QC = AR_WPR / 2;  // 16 chunks of 16B (8 BF16) per row
  constexpr int CH = R * QC, NJ = (CH + WGS - 1) / WGS;
  static_assert(QC * 8 == COLS_PER_WG);
  using u64v2 = sycl::vec<uint64_t, 2>;
  bool on[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c = lid + j * WGS, m = c / QC, q = c % QC;
    on[j] = c < CH && P.seq_lens[c < CH ? m : 0] > 0;
    if (!on[j]) continue;
    const u64v2 w = *reinterpret_cast<const u64v2*>(buf + m * COLS_PER_WG + q * 8);
    const int cw = wg * AR_WPR + 2 * q;
#pragma unroll
    for (int step = 1; step < TPMAX; ++step) {
      if (step >= P.tp) break;
      const int p = (P.rank + step) % P.tp;
      if (!fault)
        ar_store_remote128(peer_ptr(S, p) + mb_off<R>(slot, ar, P.rank, m, cw), w);
    }
  }
  ar_flush_sys_rel();
  mono_attn::slm_barrier(it);
  if (lid < P.tp && lid != P.rank && !fault)
    ar_send_sig(sig_ptr(peer_ptr(S, lid), ar, 0, slot, P.rank, wg), call);
  overlap_fn();
  if (lid < P.tp && lid != P.rank)
    ar_wait_sig(sig_ptr(S.mbox, ar, 0, slot, lid, wg), call, S.cnt);
  mono_attn::slm_barrier(it);
  ar_invalidate_once(it);
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    if (!on[j]) continue;
    const int c = lid + j * WGS, m = c / QC, q = c % QC;
    uint16_t* b = buf + m * COLS_PER_WG + q * 8;
    const int cw = wg * AR_WPR + 2 * q;
    u64v2 pw[TPMAX];
#pragma unroll
    for (int p = 0; p < TPMAX; ++p)
      if (p < P.tp && p != P.rank)
        pw[p] = *reinterpret_cast<const u64v2*>(
            S.mbox + mb_off<R>(slot, ar, p, m, cw));
    float sum[8] = {};
#pragma unroll
    for (int p = 0; p < TPMAX; ++p) {
      if (p >= P.tp) break;
      if (p == P.rank) {
        const sycl::vec<uint16_t, 8> bv =
            *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(b);
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += bfu(bv[i]);
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint64_t w = pw[p][h];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            sum[h * 4 + i] += bfu((uint16_t)((w >> (16 * i)) & 0xffffu));
        }
      }
    }
    sycl::vec<uint16_t, 8> out;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = tobf(sum[i]);
    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(b) = out;
  }
}

// Two-shot (Reduce-Scatter + All-Gather) A/B signal-barrier all-reduce for R >= 4, TP=4.
// Splits R rows into 4 segments of R/4 rows (each segment = (R/4)*256 B contiguous per WG).
// Bit-identical to 1-shot (rank-ordered fp32 sum -> BF16), half the PCIe volume.
template <int R, class OverlapFn>
inline void allreduce_2shot(
    Item it,
    const Ptrs& P,
    const Scratch& S,
    uint16_t* buf,
    int ar,
    uint32_t call,
    bool fault,
    OverlapFn&& overlap_fn) {
  if (P.tp == 1) {
    overlap_fn();
    return;
  }
  if (P.tp != TPMAX) {
    allreduce_1shot<R>(it, P, S, buf, ar, call, fault, overlap_fn);
    return;
  }
  static_assert(R >= 4 && R % TPMAX == 0);
  const int wg = it.get_group_linear_id();
  const int lid = it.get_local_linear_id();
  const int slot = (int)(call & 1u);
  constexpr int ROWS_PER_SEG = R / TPMAX;
  constexpr int QC = AR_WPR / 2;            // 16 chunks of 16B per row
  constexpr int SEG_CH = ROWS_PER_SEG * QC; // 16 (R4), 32 (R8), 64 (R16)
  constexpr int PUSH_CH = (TPMAX - 1) * SEG_CH;  // 48, 96, 192 (<= 256!)
  using u64v2 = sycl::vec<uint64_t, 2>;

  // Phase 1: Reduce-Scatter — all PUSH_CH threads send in parallel (rotated peer order)
  if (lid < PUSH_CH) {
    const int step = 1 + lid / SEG_CH;
    const int dest = (P.rank + step) % TPMAX;
    const int k = lid % SEG_CH;
    const int m = dest * ROWS_PER_SEG + k / QC;
    const int q = k % QC;
    if (P.seq_lens[m] > 0 && !fault) {
      const u64v2 w = *reinterpret_cast<const u64v2*>(buf + m * COLS_PER_WG + q * 8);
      const int cw = wg * AR_WPR + 2 * q;
      ar_store_remote128(peer_ptr(S, dest) + mb_off<R>(slot, ar, P.rank, m, cw), w);
    }
  }
  ar_flush_sys_rel();
  mono_attn::slm_barrier(it);
  if (lid < TPMAX && lid != P.rank && !fault)
    ar_send_sig(sig_ptr(peer_ptr(S, lid), ar, 0, slot, P.rank, wg), call);
  if (lid < TPMAX && lid != P.rank)
    ar_wait_sig(sig_ptr(S.mbox, ar, 0, slot, lid, wg), call, S.cnt);
  mono_attn::slm_barrier(it);
  ar_invalidate_once(it);

  // Phase 2: Reduce owned segment in rank order and push to all 3 peers
  if (lid < SEG_CH) {
    const int m = P.rank * ROWS_PER_SEG + lid / QC;
    const int q = lid % QC;
    if (P.seq_lens[m] > 0) {
      uint16_t* b = buf + m * COLS_PER_WG + q * 8;
      const int cw = wg * AR_WPR + 2 * q;
      u64v2 pw[TPMAX];
#pragma unroll
      for (int p = 0; p < TPMAX; ++p)
        if (p != P.rank)
          pw[p] = *reinterpret_cast<const u64v2*>(
              S.mbox + mb_off<R>(slot, ar, p, m, cw));
      float sum[8] = {};
#pragma unroll
      for (int p = 0; p < TPMAX; ++p) {
        if (p == P.rank) {
          const sycl::vec<uint16_t, 8> bv =
              *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(b);
#pragma unroll
          for (int i = 0; i < 8; ++i) sum[i] += bfu(bv[i]);
        } else {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint64_t w = pw[p][h];
#pragma unroll
            for (int i = 0; i < 4; ++i)
              sum[h * 4 + i] += bfu((uint16_t)((w >> (16 * i)) & 0xffffu));
          }
        }
      }
      sycl::vec<uint16_t, 8> out;
#pragma unroll
      for (int i = 0; i < 8; ++i) out[i] = tobf(sum[i]);
      *reinterpret_cast<sycl::vec<uint16_t, 8>*>(b) = out;
      const u64v2 out_v = sycl::bit_cast<u64v2>(out);
#pragma unroll
      for (int step = 1; step < TPMAX; ++step) {
        const int dest = (P.rank + step) % TPMAX;
        if (!fault)
          ar_store_remote128(peer_ptr(S, dest) + mb_off<R>(slot, ar, P.rank, m, cw), out_v);
      }
    }
  }
  ar_flush_sys_rel();
  mono_attn::slm_barrier(it);
  if (lid < TPMAX && lid != P.rank && !fault)
    ar_send_sig(sig_ptr(peer_ptr(S, lid), ar, 1, slot, P.rank, wg), call);
  overlap_fn();
  if (lid < TPMAX && lid != P.rank)
    ar_wait_sig(sig_ptr(S.mbox, ar, 1, slot, lid, wg), call, S.cnt);
  mono_attn::slm_barrier(it);
  ar_invalidate_once(it);

  // Phase 3: Gather peers' reduced segments into buf
  if (lid < PUSH_CH) {
    const int step = 1 + lid / SEG_CH;
    const int owner = (P.rank + step) % TPMAX;
    const int k = lid % SEG_CH;
    const int m = owner * ROWS_PER_SEG + k / QC;
    const int q = k % QC;
    if (P.seq_lens[m] > 0) {
      const int cw = wg * AR_WPR + 2 * q;
      const u64v2 w = *reinterpret_cast<const u64v2*>(
          S.mbox + mb_off<R>(slot, ar, owner, m, cw));
      *reinterpret_cast<u64v2*>(buf + m * COLS_PER_WG + q * 8) = w;
    }
  }
}

template <int R, class OverlapFn>
inline void allreduce(
    Item it,
    const Ptrs& P,
    const Scratch& S,
    uint16_t* buf,
    int ar,
    uint32_t call,
    bool fault,
    OverlapFn&& overlap_fn) {
  if constexpr (R >= 16) {
    allreduce_2shot<R>(it, P, S, buf, ar, call, fault, overlap_fn);
  } else {
    allreduce_1shot<R>(it, P, S, buf, ar, call, fault, overlap_fn);
  }
}

// ----------------------------------------------------------------------------
// grouped-GEMM MXFP4 tile arguments: A [rows][k/2] e2m1 + its scale surface,
// B prepacked + N-major scales, D BF16 [rows][n]
inline gg::GreedyKernelArguments mx_args(
    const void* a,
    const void* sa,
    const void* b,
    const void* sb,
    void* d,
    int n,
    int k,
    int rows) {
  gg::GreedyKernelArguments g{};
  g.a = a;
  g.sa = sa;
  g.b = b;
  g.sb = sb;
  g.bias = nullptr;
  g.d = d;
  g.counts = nullptr;
  g.n = n;
  g.k = k;
  g.groups = NE;
  g.total_rows = rows;
  g.tile_counter = nullptr;
  g.dynamic_scheduler = false;
  g.stream_d = false;
  g.b_k = k;
  return g;
}
// o_proj (one tile a WG, K 2048) and w13 tiles; w2 tiles
struct IdentityNMap {
  int operator()(int n) const { return n; }
};
inline void oproj_tile_to_slm(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    float* group_sums,
    uint16_t* oloc) {
  auto epi = [&](auto& tCrD, auto&, auto const&, auto const&, int local_id, int kgroup) {
    if (kgroup > 0) return;
    constexpr int kAcc = decltype(cute::size(tCrD.layout()))::value;
    CUTE_UNROLL
    for (int i = 0; i < kAcc; ++i)
      if (i < rec.rows) oloc[i * NARROW_N + local_id] = tobf(tCrD(i));
  };
  if (rec.rows <= 8)
    gg::mxfp4_decode::run_tile_nmap_epilogue<TN8, NARROW_PF, KGROUPS>(
        a, rec, n_tile, group_sums, IdentityNMap{}, epi);
  else
    gg::mxfp4_decode::run_tile_nmap_epilogue<TN16, NARROW_PF, KGROUPS>(
        a, rec, n_tile, group_sums, IdentityNMap{}, epi);
}
template <int TileN>
struct GateUpNMapT {
  int operator()(int n) const {
    constexpr int HN = TileN / 2;
    const int t = n / TileN, c = n % TileN;
    return (c / HN) * INTER + t * HN + (c % HN);
  }
};
inline void w13_tile_128(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    float* group_sums) {
  if (rec.rows <= 8)
    gg::mxfp4_decode::run_tile_nmap<TN8, NARROW_PF, KGROUPS>(
        a, rec, n_tile, group_sums, GateUpNMapT<NARROW_N>{});
  else
    gg::mxfp4_decode::run_tile_nmap<TN16, NARROW_PF, KGROUPS>(
        a, rec, n_tile, group_sums, GateUpNMapT<NARROW_N>{});
}
inline void w13_tile_256_fused(
    Item it,
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    uint16_t* s_gu,
    uint8_t* a_q,
    uint8_t* a_s) {
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  constexpr int HN = W13_256_N / 2;  // 128
  constexpr int GT = HN / 32;        // 4 groups of 32 per row
  constexpr int G = INTER / 32;      // 12
  const int rows = rec.rows;
  const int pitch = padded_rows(rows);
  auto epi = [&](auto& tCrD, auto&, auto const&, auto const&, int local_id, int) {
    constexpr int kAcc = decltype(cute::size(tCrD.layout()))::value;
    CUTE_UNROLL
    for (int i = 0; i < kAcc; ++i)
      if (i < rows) s_gu[i * W13_256_N + local_id] = tobf(tCrD(i));
    mono_attn::slm_barrier(it);
    const int ntasks = rows * GT;
    for (int k = s; k < ntasks; k += NSG) {
      const int r = k / GT, h = k % GT;
      const int o = rec.row_offset + r, u = n_tile * GT + h;
      const int c = h * 32 + lane * 2;
      const uint16_t* gr = s_gu + r * W13_256_N;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(gr + c);
      const uint32_t uv = *reinterpret_cast<const uint32_t*>(gr + HN + c);
      float act[2], amax = 0.f;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float g = bfu((uint16_t)(gv >> (16 * q)));
        const float up = bfu((uint16_t)(uv >> (16 * q)));
        const float sl = rbf(g / (1.f + sycl::exp(-g)));
        act[q] = rbf(sl * up);
        amax = sycl::fmax(amax, sycl::fabs(act[q]));
      }
      amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
      float inv;
      const float ys = mx_scale(amax, inv);
      a_q[(size_t)o * (INTER / 2) + u * 16 + lane] =
          (uint8_t)(fp4_code(act[0], inv) | (fp4_code(act[1], inv) << 4));
      if (lane == 0)
        a_s[(size_t)rec.scale_offset * G + u * pitch + r] =
            (uint8_t)e8m0_of(ys);
    }
  };
  if (rows <= 8)
    gg::mxfp4_decode::run_tile_nmap_epilogue<TN256_8, NARROW_PF, 1>(
        a, rec, n_tile, nullptr, GateUpNMapT<W13_256_N>{}, epi);
  else
    gg::mxfp4_decode::run_tile_nmap_epilogue<TN256_16, NARROW_PF, 1>(
        a, rec, n_tile, nullptr, GateUpNMapT<W13_256_N>{}, epi);
}
template <int PF>
inline void wide_tile(
    const gg::GreedyKernelArguments& a, gg::greedy::PlanRecord rec, int n_tile) {
  if (rec.rows <= 8)
    gg::mxfp4_decode::run_tile<TW8, PF, 1>(a, rec, n_tile, nullptr);
  else
    gg::mxfp4_decode::run_tile<TW16, PF, 1>(a, rec, n_tile, nullptr);
}

// ----------------------------------------------------------------------------
// MXFP4 writer of the attention output (o_proj A): an item holds 4 + 4
// values of head h (dims d0 .. d0 + 4 and d0 + 64 ..), the 8 lanes of a
// sub-group half form a group of 32 columns
template <int R>
struct MxOut {
  uint8_t* ao_q;  // [MAXR][1024]
  uint8_t* ao_s;  // [64][padded_rows(R)]
  void operator()(sycl::sub_group sg, int m, int h, int d0,
                  const float (&y)[8]) const {
    const int lane = sg.get_local_linear_id();
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      float v[4], amax = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = rbf(y[part * 4 + i]);  // attention output (BF16)
        amax = sycl::fmax(amax, sycl::fabs(v[i]));
      }
      amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
      amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
      amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
      float inv;
      const float ys = mx_scale(amax, inv);
      const int col = h * HD + d0 + part * 64;
      uint32_t w = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w |= fp4_code(v[i], inv) << (4 * i);
      *reinterpret_cast<uint16_t*>(ao_q + (size_t)m * (ATT / 2) + col / 2) =
          (uint16_t)w;
      if ((lane & 7) == 0)
        ao_s[(col / 32) * padded_rows(R) + m] = (uint8_t)e8m0_of(ys);
    }
  }
};

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// S1 matrix engine (vISA): D [8 weight rows][16 x rows] += A [8][16 BF16] x
// B [16 BF16][16], A = qkv weight rows by 2D block loads, B = x rows (SLM)
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8_t __attribute__((ext_vector_type(8)));
typedef uint32_t u32x16_t __attribute__((ext_vector_type(16)));
typedef uint32_t u32x32_t __attribute__((ext_vector_type(32)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));
inline void dpas_bf16(f32x8_t& d, const u32x4_t& a, const u32x8_t& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
      "}\n"
      : "+rw"(d)
      : "rw"(a), "rw"(b));
#endif
}
// D [8][16] += A [8][8 tf32] x B [8 tf32][16]
inline void dpas_tf32(f32x8_t& d, const u32x4_t& a, const u32x8_t& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.tf32.tf32.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
      "}\n"
      : "+rw"(d)
      : "rw"(a), "rw"(b));
#endif
}
// weight rows y .. y + H, k = x .. x + 32 (two 16-column blocks): per lane,
// block b at dword b * H / 2, rows 8 i .. at dword b * H / 2 + 4 i (A layout).
// Cache hint .ca.ca.uc (.uc.uc.uc +7 us, .ca.uc.uc +7, .uc.ca.uc and
// .ca.ca.ca the same; uncached in the second level, 64-B pieces are fetched
// again).
template <int H, typename V>
inline V load_w(const uint16_t* w, int x, int y) {
  V r;
#ifdef __SYCL_DEVICE_ONLY__
  int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      (long)w, HID * 2 - 1, QKV_N - 1, HID * 2 - 1, x, y, 16, H, 2);
  if constexpr (H == 32)
    asm volatile(
        "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d16.2x16x32nn flat[%1+(0,0)]"
        : "=rw"(r)
        : "rw.u"(pl));
  else
    asm volatile(
        "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d16.2x16x8nn flat[%1+(0,0)]"
        : "=rw"(r)
        : "rw.u"(pl));
#endif
  return r;
}
template <int O, typename V>
inline u32x4_t w4(const V& v) {
  return u32x4_t{v[O], v[O + 1], v[O + 2], v[O + 3]};
}

// S0, distributed: WG w normalizes row w % 16, writes x = BF16(res * rs * w)
// (stock rounding) of half w / 16 of its k to global; every element is
// formed once on the GPU, not once a WG. Sub-group s reads k = s*256 .. +256
// (16 a lane) for the row's sum of squares; the sub-groups of the WG's half
// write x. Rows >= R and padding rows (seq_len 0) are written as zeros.
//                                                          -> C_S0
template <int R>
inline void s0_part(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  static_assert(NWG == 2 * MAXR);
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* red = reinterpret_cast<float*>(slm + A0_RED);
  const int m = wg % MAXR, half = wg / MAXR;
  const int k = s * (HID / NSG) + lane * 16;
  const bool live = m < R && P.seq_lens[m < R ? m : 0] > 0;  // uniform
  const int mr = live ? m : 0;
  float v[16], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j += 8) {
    float h8[8], r8[8];
    ld_bf8(P.hs_in + (size_t)mr * HID + k + j, h8);
    ld_bf8(P.res_in + (size_t)mr * HID + k + j, r8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[j + i] = live ? rbf(h8[i] + r8[i]) : 0.f;
      ss += v[j + i] * v[j + i];
    }
  }
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  if (lane == 0) red[s] = ss;
  mono_attn::slm_barrier(it);
  if (s / (NSG / 2) != half) return;  // the other half's sub-groups
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NSG; ++w)
    tot += red[w];
  const float rs = sycl::rsqrt(tot / (float)HID + EPS);
  sycl::vec<uint16_t, 8> x[2];
#pragma unroll
  for (int j = 0; j < 16; j += 8) {
    float w8[8];
    ld_bf8(P.in_norm_w + k + j, w8);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      x[j / 8][i] = tobf(v[j + i] * rs * w8[i]);
  }
  sycl::vec<uint16_t, 8>* dst =
      reinterpret_cast<sycl::vec<uint16_t, 8>*>(S.s0_x + (size_t)m * HID + k);
  dst[0] = x[0];
  dst[1] = x[1];
}

// S1: qkv rows wg*72 .. +72 = 9 M tiles of 8 weight rows (loaded as 32 + 32 +
// 8 rows); sub-group s covers k = st*512 + s*32 .. +32, 8 steps st; the 16
// slices are added in SLM in a fixed order.
// The weight loads run two steps ahead (registers); step 0 is issued by the
// caller before the C_S0 wait, so it is in flight during the sync (issuing it
// before S0 delayed S0's own loads; steps 0 and 1 before the wait: +2.5 us).
struct WStep {
  u32x32_t a0, a1;
  u32x8_t a2;
};
inline WStep s1_load(Item it, const Ptrs& P, int st) {
  const int wg = it.get_group_linear_id();
  const int s = it.get_sub_group().get_group_linear_id();
  // interleaved: in a step the 16 sub-groups read 1 KB contiguous of each
  // row (a DRAM burst used at once by 4 sub-groups)
  const int k0 = st * (32 * NSG) + s * 32, y0 = wg * QKV_PER_WG;
  WStep w;
  w.a0 = load_w<32, u32x32_t>(P.qkv_w, k0, y0);
  w.a1 = load_w<32, u32x32_t>(P.qkv_w, k0, y0 + 32);
  w.a2 = load_w<8, u32x8_t>(P.qkv_w, k0, y0 + 64);
  return w;
}
template <int R>
inline void s1_qkv(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm,
                   WStep cur) {
  constexpr int MT = QKV_PER_WG / 8, KS = HID / NSG;  // 9, 256
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* part = reinterpret_cast<float*>(slm + A1_PART);
  const int y0 = wg * QKV_PER_WG;
  f32x8_t C[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t)
    C[t] = 0.f;
  // B: lane = x row, dwords (k0 / 2 .. + 8) of the row; the sub-group's
  // 16 rows x 256 k (8 KB, written by S0a, in L3) loaded once into registers
  // weights two steps ahead: step 1 goes out before the B prologue below
  constexpr int NS = KS / 32;
  WStep nx1 = s1_load(it, P, 1);
  const uint32_t* bx = reinterpret_cast<const uint32_t*>(S.s0_x) +
                       (size_t)lane * (HID / 2) + s * 16;
  u32x8_t ball[KS / 16];
#pragma unroll
  for (int q = 0; q < KS / 16; ++q) {
    // k = (q / 2) * 512 + s * 32 + (q % 2) * 16, as the weight steps
    const sycl::vec<uint32_t, 8> v = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(
        bx + (q / 2) * (16 * NSG) + (q % 2) * 8);
#pragma unroll
    for (int g = 0; g < 8; ++g)
      ball[q][g] = v[g];
  }
  // fully unrolled: distinct send tokens for the loads in flight
#pragma unroll
  for (int st = 0; st < NS; ++st) {
    WStep nx2;
    if (st + 2 < NS) nx2 = s1_load(it, P, st + 2);
    const u32x8_t b[2] = {ball[st * 2], ball[st * 2 + 1]};
    const u32x32_t& a0 = cur.a0;
    const u32x32_t& a1 = cur.a1;
    const u32x8_t& a2 = cur.a2;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      // block kk of a 32-row load at dword 16 kk, of the 8-row load at 4 kk
#define MONO_S1(T, V, OFF) dpas_bf16(C[T], w4<OFF>(V), b[kk]);
      if (kk == 0) {
        MONO_S1(0, a0, 0) MONO_S1(1, a0, 4) MONO_S1(2, a0, 8)
        MONO_S1(3, a0, 12) MONO_S1(4, a1, 0) MONO_S1(5, a1, 4)
        MONO_S1(6, a1, 8) MONO_S1(7, a1, 12) MONO_S1(8, a2, 0)
      } else {
        MONO_S1(0, a0, 16) MONO_S1(1, a0, 20) MONO_S1(2, a0, 24)
        MONO_S1(3, a0, 28) MONO_S1(4, a1, 16) MONO_S1(5, a1, 20)
        MONO_S1(6, a1, 24) MONO_S1(7, a1, 28) MONO_S1(8, a2, 4)
      }
#undef MONO_S1
    }
    if (st + 1 < NS) cur = nx1;
    if (st + 2 < NS) nx1 = nx2;
  }
  // D: row r = weight row, lane = x row
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      part[(s * MT + t) * 128 + r * 16 + lane] = C[t][r];
  mono_attn::slm_barrier(it);
  for (int idx = lid; idx < QKV_PER_WG * R; idx += WGS) {
    const int rl = idx / R, m = idx % R, t = rl / 8, r = rl % 8;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NSG; ++w)
      v += part[(w * MT + t) * 128 + r * 16 + m];
    S.qkv[(size_t)m * QKV_N + y0 + rl] = rbf(v);
  }
}

// the attention's arguments
inline mono_attn::Args attn_args(const Ptrs& P, const Scratch& S) {
  mono_attn::Args a{};
  a.qkv = S.qkv;
  a.q_norm_w = P.q_norm_w;
  a.k_norm_w = P.k_norm_w;
  a.cos_sin = P.cos_sin;
  a.pos = P.pos;
  a.block_table = P.block_table;
  a.seq_lens = P.seq_lens;
  a.slot = P.slot;
  a.kv = P.kv;
  a.kv_blk_stride = P.kv_blk_stride;
  a.q_scale = P.q_scale;
  a.k_scale = P.k_scale;
  a.v_scale = P.v_scale;
  a.att_ml = S.att_ml;
  a.att_o = S.att_o;
  a.rowcnt = S.cnt + ROWCNT;
  a.bt_stride = P.bt_stride;
  a.bs = P.bs;
  return a;
}

// ----------------------------------------------------------------------------
// S4: o_proj tile of this WG's 128 columns, all-reduce #1, residual (res_out),
// partial sum of squares and router partials (rs applied after S5)
// returns early (true) at sub-stage stop codes 9 .. 12 (stage timing)
template <int R>
inline bool s4_oproj(
    Item it,
    const Ptrs& P,
    const Scratch& S,
    uint8_t* slm,
    uint32_t call,
    bool fault) {
  const int stop = (P.debug >> 8) & 15;
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* gs = reinterpret_cast<float*>(slm + A4_GS);
  uint16_t* oloc = reinterpret_cast<uint16_t*>(slm + A4_OLOC);
  float* yr = reinterpret_cast<float*>(slm + A4_YR);
  float* r2s = reinterpret_cast<float*>(slm + A4_R2);
  {
    const auto a = mx_args(
        S.ao_q, S.ao_s, P.o_wp, P.o_s, S.o_out, HID, ATT, R);
    oproj_tile_to_slm(a, gg::greedy::PlanRecord{0, 0, 0, R}, wg, gs, oloc);
  }
  mono_attn::slm_barrier(it);
  if (stop == 9) return true;
  using u16v8 = sycl::vec<uint16_t, 8>;
  using u16v16 = sycl::vec<uint16_t, 16>;
  const int c0 = lane * 8;
  const size_t n0 = (size_t)(s < R ? s : 0) * HID + wg * COLS_PER_WG + c0;
  u16v8 hv, rv, wv;
  u16v16 wa[4];  // router A: lane l, expert rows 2j + l/8, columns (l%8)*16
  // Issue HBM loads AFTER AR1's PCIe sends and BEFORE AR1's peer wait so
  // PCIe sends start immediately and 1 MB router_w latency hides behind AR1.
  auto preload_router = [&]() {
    hv = *reinterpret_cast<const u16v8*>(P.hs_in + n0);
    rv = *reinterpret_cast<const u16v8*>(P.res_in + n0);
    wv = *reinterpret_cast<const u16v8*>(P.post_norm_w + wg * COLS_PER_WG + c0);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wa[j] = *reinterpret_cast<const u16v16*>(
          P.router_w + (size_t)(s * 8 + 2 * j + lane / 8) * HID +
          wg * COLS_PER_WG + (lane % 8) * 16);
  };
  allreduce<R>(it, P, S, oloc, 0, call, fault, preload_router);
  mono_attn::slm_barrier(it);
  if (stop == 10) return true;
  // residual, res_out, the row's sum of squares, post-norm x (no rs) for the
  // router: sub-group s = row s, lane = 8 columns (16 B accesses; scalar
  // 2-byte loads / stores cost 3.7 us)
  if (s < R) {
    float h8[8], r8[8], w8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      h8[i] = bfu(hv[i]);
      r8[i] = bfu(rv[i]);
      w8[i] = bfu(wv[i]);
    }
    const u16v8 o8 = *reinterpret_cast<const u16v8*>(oloc + s * COLS_PER_WG + c0);
    u16v8 out;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r2 = rbf(bfu(o8[i]) + rbf(h8[i] + r8[i]));
      out[i] = tobf(r2);
      q += r2 * r2;
      r2s[s * COLS_PER_WG + c0 + i] = r2;  // S5 quantizes x2 from it
      yr[s * COLS_PER_WG + c0 + i] = r2 * w8[i];
    }
    *reinterpret_cast<u16v8*>(P.res_out + n0) = out;
    q = sycl::reduce_over_group(sg, q, sycl::plus<float>());
    if (lane == 0) S.part_ss[wg * MAXR + s] = q;
  }
  mono_attn::slm_barrier(it);
  if (stop == 11) return true;
  // router partials, tf32 DPAS (y split in two): D [8 experts][16 rows] =
  // sum over this WG's
  // 128 columns of router_w [e][c] * y [row][c]. Sub-group s: experts s*8 ..
  // +8. The column order inside a DPAS step is permuted (the same for A and
  // B): step q, k index t <-> column t*16 + q, so a lane reads 16
  // consecutive columns. (The fp32 FMA + sub-group reduction version took
  // 7.4 us.)
  {
    // A (wa, loaded before the all-reduce): lane l holds expert rows
    // 2j + l/8 (j < 4), columns (l%8)*16 .. +16
    // B: lane n = row n, its 128 values of y (rows >= R: zero)
    float yrow[COLS_PER_WG];
#pragma unroll
    for (int c = 0; c < COLS_PER_WG; c += 4) {
      const sycl::float4 v =
          lane < R ? *reinterpret_cast<const sycl::float4*>(
                         yr + lane * COLS_PER_WG + c)
                   : sycl::float4(0.f);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        yrow[c + i] = v[i];
    }
    f32x8_t d = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      u32x4_t a;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        a[j] = (uint32_t)wa[j][q] << 16;  // bf16 -> fp32 bits (exact)
      // y = hi + lo, both tf32 (A is exact in tf32): ~fp32 accuracy (tf32
      // alone flipped a near-tie routing decision in the tests)
      u32x8_t bh, bl;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float y = yrow[g * 16 + q];
        const uint32_t hi = sycl::bit_cast<uint32_t>(y) & 0xffffe000u;
        bh[g] = hi;
        bl[g] = sycl::bit_cast<uint32_t>(y - sycl::bit_cast<float>(hi));
      }
      dpas_tf32(d, a, bh);
      dpas_tf32(d, a, bl);
    }
    // d[r] = expert s*8 + r, row = lane
    if (lane < R)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        S.part_rt[((size_t)lane * NWG + wg) * NE + s * 8 + r] = d[r];
  }
  if (stop == 12) {  // stage timing: the router partials must be visible
    sycl::group_barrier(it.get_group());
    return true;
  }
  return false;
}

// S5a: routing, one WG a row (WG m < R; padding rows: none): RMSNorm scale,
// router logits (BF16) from the 32 WGs' partials (16-B loads, the same sum
// order as one float a thread), top-8 by rank (expert e is selected if fewer
// than 8 logits are larger or equal with a lower id: the serial arg-max
// order), softmax of the 8 (= Qwen3's softmax over 128, renormalized top-8)
// -> rt_e / rt_w / rt_rs (global).                                  -> C_RT
// (Every WG reducing all rows' partials and repeating the top-8 cost 12 us;
// the last WG to finish S4 for a row doing it, without this hand-off, was
// far slower: the slowest WG is the last for every row; every WG computing
// the live rows' routing itself, no C_RT, +2 us.)
template <int R>
inline void s5a_route(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  if (wg >= R) return;
  const int m = wg;
  if (P.seq_lens[m] <= 0) {  // padding row: not routed
    if (lid < TOPK) S.rt_e[m * TOPK + lid] = -1;
    return;
  }
  float* lgt = reinterpret_cast<float*>(slm + A5_LGT);       // [NE]
  float* chunks = reinterpret_cast<float*>(slm + A4_GS);     // [8][NE] = 4 KB
  float* rs_slm = chunks + 8 * NE;
  // All 256 threads: 8 chunks of 4 WGs x 32 float4 expert groups (contiguous [m][w][e])
  {
    const int e4 = lid % (NE / 4), ch = lid / (NE / 4);
    const float* base = S.part_rt + ((size_t)m * NWG + ch * 4) * NE + e4 * 4;
    sycl::float4 a(0.f);
#pragma unroll
    for (int w = 0; w < 4; ++w)
      a += *reinterpret_cast<const sycl::float4*>(base + w * NE);
    *reinterpret_cast<sycl::float4*>(chunks + ch * NE + e4 * 4) = a;
  }
  if (s == 0) {
    float ss = S.part_ss[lane * MAXR + m] + S.part_ss[(lane + 16) * MAXR + m];
    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
    if (lane == 0) rs_slm[0] = sycl::rsqrt(ss / (float)HID + EPS);
  }
  mono_attn::slm_barrier(it);
  const float rs = rs_slm[0];
  if (lid < NE) {
    float sum = 0.f;
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) sum += chunks[ch * NE + lid];
    lgt[lid] = rbf(sum * rs);
  }
  mono_attn::slm_barrier(it);
  // top-8 by rank: expert e is selected with rank k = #{f: lgt[f] > lgt[e]
  // or (== and f < e)} < 8 (the serial arg-max order, ties: lower id first)
  int* seli = reinterpret_cast<int*>(slm + A9_O2) + 2 * NE;      // [TOPK]
  float* selv = reinterpret_cast<float*>(slm + A9_O2) + 2 * NE + TOPK;
  if (lid < NE) {
    const float v = lgt[lid];
    int k = 0;
#pragma unroll 8
    for (int f4 = 0; f4 < NE / 4; ++f4) {
      const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(lgt + f4 * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int f = f4 * 4 + i;
        k += (x[i] > v || (x[i] == v && f < lid)) ? 1 : 0;
      }
    }
    if (k < TOPK) {
      seli[k] = lid;
      selv[k] = v;
    }
  }
  mono_attn::slm_barrier(it);
  if (s == 0) {
    float e[TOPK], sum = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      e[k] = sycl::exp(selv[k] - selv[0]);
      sum += e[k];
    }
    if (lane < TOPK) {
      float ek = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        if (k == lane) ek = e[k];
      S.rt_e[m * TOPK + lane] = seli[lane] & (NE - 1);
      S.rt_w[m * TOPK + lane] = ek / sum;
    }
    if (lane == 0) S.rt_rs[m] = rs;
  }
}

// S5a in every WG for R == 1 (no C_RT hand-off): the same arithmetic as s5a_route, the routing
// goes to this WG's SLM (the header arrays S5b would load from the global rt_* buffers).
template <int R>
inline void s5a_route_slm(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  static_assert(R == 1);
  const int m = 0;
  int* re_o = reinterpret_cast<int*>(slm + H_RE);
  float* rw_o = reinterpret_cast<float*>(slm + H_RW);
  float* rs2_o = reinterpret_cast<float*>(slm + H_RS2);
  if (P.seq_lens[m] <= 0) {  // padding row: not routed
    if (lid < TOPK) re_o[m * TOPK + lid] = -1;
    sycl::group_barrier(it.get_group());
    return;
  }
  float* lgt = reinterpret_cast<float*>(slm + A5_LGT);       // [NE]
  float* chunks = reinterpret_cast<float*>(slm + A4_GS);     // [8][NE] = 4 KB
  float* rs_slm = chunks + 8 * NE;
  // All 256 threads: 8 chunks of 4 WGs x 32 float4 expert groups (contiguous [m][w][e])
  {
    const int e4 = lid % (NE / 4), ch = lid / (NE / 4);
    const float* base = S.part_rt + ((size_t)m * NWG + ch * 4) * NE + e4 * 4;
    sycl::float4 a(0.f);
#pragma unroll
    for (int w = 0; w < 4; ++w)
      a += *reinterpret_cast<const sycl::float4*>(base + w * NE);
    *reinterpret_cast<sycl::float4*>(chunks + ch * NE + e4 * 4) = a;
  }
  if (s == 0) {
    float ss = S.part_ss[lane * MAXR + m] + S.part_ss[(lane + 16) * MAXR + m];
    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
    if (lane == 0) rs_slm[0] = sycl::rsqrt(ss / (float)HID + EPS);
  }
  mono_attn::slm_barrier(it);
  const float rs = rs_slm[0];
  if (lid < NE) {
    float sum = 0.f;
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) sum += chunks[ch * NE + lid];
    lgt[lid] = rbf(sum * rs);
  }
  mono_attn::slm_barrier(it);
  // top-8 by rank: expert e is selected with rank k = #{f: lgt[f] > lgt[e]
  // or (== and f < e)} < 8 (the serial arg-max order, ties: lower id first)
  int* seli = reinterpret_cast<int*>(slm + A9_O2) + 2 * NE;      // [TOPK]
  float* selv = reinterpret_cast<float*>(slm + A9_O2) + 2 * NE + TOPK;
  if (lid < NE) {
    const float v = lgt[lid];
    int k = 0;
#pragma unroll 8
    for (int f4 = 0; f4 < NE / 4; ++f4) {
      const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(lgt + f4 * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int f = f4 * 4 + i;
        k += (x[i] > v || (x[i] == v && f < lid)) ? 1 : 0;
      }
    }
    if (k < TOPK) {
      seli[k] = lid;
      selv[k] = v;
    }
  }
  mono_attn::slm_barrier(it);
  if (s == 0) {
    float e[TOPK], sum = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      e[k] = sycl::exp(selv[k] - selv[0]);
      sum += e[k];
    }
    if (lane < TOPK) {
      float ek = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        if (k == lane) ek = e[k];
      re_o[m * TOPK + lane] = seli[lane] & (NE - 1);
      rw_o[m * TOPK + lane] = ek / sum;
    }
    if (lane == 0) rs2_o[m] = rs;
  }
  sycl::group_barrier(it.get_group());
}

// S5b (every WG): the routing to SLM, the expert table (pairs grouped by
// expert), MXFP4 x2 of this WG's 128 columns written into every pair row of
// the token. One thread a pair for its rank inside its expert (earlier pairs
// of the same expert: every WG builds the table itself, so the order must be
// deterministic; atomics mixed tokens across WGs), sub-group scans for the
// table, four threads a (row, group of 32) for the quantization.
template <int R, bool FROM_SLM = false>
inline void s5b_table(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* rs2 = reinterpret_cast<float*>(slm + H_RS2);
  int* re = reinterpret_cast<int*>(slm + H_RE);
  float* rw = reinterpret_cast<float*>(slm + H_RW);
  int* cnte = reinterpret_cast<int*>(slm + H_CNTE);
  int* actn = reinterpret_cast<int*>(slm + H_ACTN);
  int* acte = reinterpret_cast<int*>(slm + H_ACTE);
  int* acto = reinterpret_cast<int*>(slm + H_ACTO);
  int* pairs = reinterpret_cast<int*>(slm + H_PAIRS);
  int* posp = reinterpret_cast<int*>(slm + H_POSP);
  int* posj = reinterpret_cast<int*>(slm + H_POSJ);
  int* posi = reinterpret_cast<int*>(slm + H_POSI);
  int* scoff = reinterpret_cast<int*>(slm + H_SCOFF);
  int* rank = reinterpret_cast<int*>(slm + A9_O2);       // [R * TOPK] (S9 later)
  int* ej = reinterpret_cast<int*>(slm + A9_O2) + MAXPAIRS;  // [NE]
  const float* yr = reinterpret_cast<const float*>(slm + A4_YR);
  if constexpr (!FROM_SLM) {
    if (lid < R * TOPK) {
      re[lid] = S.rt_e[lid];
      rw[lid] = S.rt_w[lid];
    }
    if (lid < R) rs2[lid] = S.rt_rs[lid];
  }
  mono_attn::slm_barrier(it);
  // 3) the rank of pair p inside its expert (earlier pairs of the expert) and
  // the expert counts (thread e < NE)
  {
    constexpr int NP = R * TOPK;
    const sycl::int4* re4 = reinterpret_cast<const sycl::int4*>(re);
    const int p = lid;
    const int ep = p < NP ? re[p] : -2;
    const int ec = lid < NE ? lid : -2;
    int rk = 0, cn = 0;
#pragma unroll
    for (int q4 = 0; q4 < NP / 4; ++q4) {
      const sycl::int4 v = re4[q4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int q = q4 * 4 + i;
        rk += (v[i] == ep && q < p) ? 1 : 0;
        cn += v[i] == ec ? 1 : 0;
      }
    }
    if (p < NP && ep >= 0) rank[p] = rk;
    if (lid < NE) cnte[lid] = cn;
  }
  mono_attn::slm_barrier(it);
  // 4) table (sub-group 0, lane l: experts l*8 .. +8): active experts in
  // ascending order, their row and scale-row offsets
  if (s == 0) {
    int c[8], tc = 0, tp = 0, ta = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[i] = cnte[lane * 8 + i];
      tc += c[i];
      tp += padded_rows(c[i]);
      ta += c[i] > 0;
    }
    int off = sycl::exclusive_scan_over_group(sg, tc, sycl::plus<int>());
    int soff = sycl::exclusive_scan_over_group(sg, tp, sycl::plus<int>());
    int j = sycl::exclusive_scan_over_group(sg, ta, sycl::plus<int>());
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (c[i] > 0) {
        acte[j] = lane * 8 + i;
        acto[j] = off;
        scoff[j] = soff;
        ej[lane * 8 + i] = j;
        ++j;
        off += c[i];
        soff += padded_rows(c[i]);
      }
    if (lane == SGS - 1) {
      acto[j] = off;
      scoff[j] = soff;
      actn[0] = j;
    }
  }
  mono_attn::slm_barrier(it);
  // 5) pair p -> row o
  if (lid < R * TOPK) {
    const int e = re[lid];
    if (e >= 0) {
      const int j = ej[e], o = acto[j] + rank[lid];
      posp[lid] = o;
      posj[o] = j;
      posi[o] = rank[lid];
      pairs[o] = lid;
    }
  }
  mono_attn::slm_barrier(it);
  // 6) MXFP4 x2 of this WG's columns: reuse yr (= r2 * post_norm_w) from SLM
  {
    const int item = lid / 4, part = lid % 4;
    const int m = item / (COLS_PER_WG / 32), g = item % (COLS_PER_WG / 32);
    const bool on = m < R && re[(m < R ? m : 0) * TOPK] >= 0;
    const int col = wg * COLS_PER_WG + g * 32 + part * 8;
    float v[8], amax = 0.f;
    const float rsm = on ? rs2[m] : 0.f;
    const sycl::float4 y0 = on ? *reinterpret_cast<const sycl::float4*>(
        yr + m * COLS_PER_WG + g * 32 + part * 8) : sycl::float4(0.f);
    const sycl::float4 y1 = on ? *reinterpret_cast<const sycl::float4*>(
        yr + m * COLS_PER_WG + g * 32 + part * 8 + 4) : sycl::float4(0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = on ? rbf(y0[i] * rsm) : 0.f;
      v[4 + i] = on ? rbf(y1[i] * rsm) : 0.f;
      amax = sycl::fmax(amax, sycl::fabs(v[i]));
      amax = sycl::fmax(amax, sycl::fabs(v[4 + i]));
    }
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
    float inv;
    const float ys = mx_scale(amax, inv);
    const uint32_t q = fp4x8(v, inv);
    const uint8_t sc = (uint8_t)e8m0_of(ys);
    if (on)
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const int o = posp[m * TOPK + k], j = posj[o], i = posi[o];
        *reinterpret_cast<uint32_t*>(S.x_q + (size_t)o * (HID / 2) + col / 2) =
            q;
        if (part == 0)
          S.x_s[(size_t)scoff[j] * (HID / 32) +
                ((col - part * 8) / 32) * padded_rows(acto[j + 1] - acto[j]) +
                i] = sc;
      }
  }
}

// S6 + S7: w13 tiles (active expert j, 128 columns) on the two K halves of
// the WG, then SiLU-mul (BF16, as silu_and_mul) and MXFP4 of the tile's 64
// activation columns, in the same WG (no hand-off between w13 and the
// activation). The weights keep the stock layout [gate 384 | up 384]: tile n
// reads gate rows 64 n .. +64 and up rows 64 n .. +64 (GateUpNMap: the
// sub-groups' B columns) and writes them tile-logical, gate | up.
// Activation: one SG a (tile, pair row, group of 32), two columns a lane,
// after all this WG's tiles; the BF16 output is read back from this WG's
// own stores (L1 / L3).
template <int R>
inline void s6_w13_act(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int actn = *reinterpret_cast<const int*>(slm + H_ACTN);
  const int* acte = reinterpret_cast<const int*>(slm + H_ACTE);
  const int* acto = reinterpret_cast<const int*>(slm + H_ACTO);
  const int* scoff = reinterpret_cast<const int*>(slm + H_SCOFF);
  const auto a = mx_args(S.x_q, S.x_s, P.w13, P.w13_s, S.g13, W13N, HID,
                         R * TOPK);
  if constexpr (R >= 8) {
    // Wide 256-col tile (128 gate + 128 up, KGROUPS=1) with fused in-SLM SiLU+MXFP4
    constexpr int NT = W13N / W13_256_N;  // 3
    uint16_t* s_gu = reinterpret_cast<uint16_t*>(slm + A4_GS);
#pragma unroll 1
    for (int t = wg; t < actn * NT; t += NWG) {
      const int j = t / NT;
      w13_tile_256_fused(
          it, a,
          gg::greedy::PlanRecord{
              acte[j], acto[j], scoff[j], acto[j + 1] - acto[j]},
          t % NT, s_gu, S.a_q, S.a_s);
      mono_attn::slm_barrier(it);
    }
  } else {
    float* gs = reinterpret_cast<float*>(slm + A4_GS);
    constexpr int NT = W13N / NARROW_N;  // 6
    constexpr int HN = NARROW_N / 2;     // 64
    constexpr int G = INTER / 32;        // 12
    static_assert(NT * HN == INTER && HN % 32 == 0);
#pragma unroll 1
    for (int t = wg; t < actn * NT; t += NWG) {
      const int j = t / NT;
      w13_tile_128(
          a,
          gg::greedy::PlanRecord{
              acte[j], acto[j], scoff[j], acto[j + 1] - acto[j]},
          t % NT, gs);
      sycl::group_barrier(it.get_group());
    }
    constexpr int GT = HN / 32;
    int base = 0;
#pragma unroll 1
    for (int t = wg; t < actn * NT; t += NWG) {
      const int j = t / NT, nt = t % NT;
      const int rows = acto[j + 1] - acto[j], n = rows * GT;
#pragma unroll 1
      for (int k = (s - base % NSG + NSG) % NSG; k < n; k += NSG) {
        const int r = k / GT, h = k % GT;
        const int o = acto[j] + r, u = nt * GT + h;
        const int c = h * 32 + lane * 2;
        const uint16_t* gr = S.g13 + (size_t)o * W13N + nt * NARROW_N;
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(gr + c);
        const uint32_t uv = *reinterpret_cast<const uint32_t*>(gr + HN + c);
        float act[2], amax = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float g = bfu((uint16_t)(gv >> (16 * q)));
          const float up = bfu((uint16_t)(uv >> (16 * q)));
          const float sl = rbf(g / (1.f + sycl::exp(-g)));
          act[q] = rbf(sl * up);
          amax = sycl::fmax(amax, sycl::fabs(act[q]));
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        float inv;
        const float ys = mx_scale(amax, inv);
        S.a_q[(size_t)o * (INTER / 2) + u * 16 + lane] =
            (uint8_t)(fp4_code(act[0], inv) | (fp4_code(act[1], inv) << 4));
        if (lane == 0)
          S.a_s[(size_t)scoff[j] * G + u * padded_rows(rows) + r] =
              (uint8_t)e8m0_of(ys);
      }
      base += n;
    }
  }
}

// S8: w2 tiles (active expert j, WIDE_N columns) on the whole WG
template <int R>
inline void s8_w2(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  const int actn = *reinterpret_cast<const int*>(slm + H_ACTN);
  const int* acte = reinterpret_cast<const int*>(slm + H_ACTE);
  const int* acto = reinterpret_cast<const int*>(slm + H_ACTO);
  const int* scoff = reinterpret_cast<const int*>(slm + H_SCOFF);
  constexpr int NT = HID / WIDE_N;  // 4 (1024)
  const auto a = mx_args(S.a_q, S.a_s, P.w2, P.w2_s, S.y2, HID, INTER,
                         R * TOPK);
  constexpr int PF = (R >= 4) ? 1 : WIDE_PF;
#pragma unroll 1
  for (int t = wg; t < actn * NT; t += NWG) {
    const int j = t / NT;
    wide_tile<PF>(
        a,
        gg::greedy::PlanRecord{
            acte[j], acto[j], scoff[j], acto[j + 1] - acto[j]},
        t % NT);
  }
}

// S9: top-k weighted sum (moe_gather, BF16) of this WG's 128 columns,
// all-reduce #2 -> hid_out
template <int R>
inline void s9_out(
    Item it,
    const Ptrs& P,
    const Scratch& S,
    uint8_t* slm,
    uint32_t call,
    bool fault) {
  const int wg = it.get_group_linear_id();
  const float* rw = reinterpret_cast<const float*>(slm + H_RW);
  const int* re = reinterpret_cast<const int*>(slm + H_RE);
  const int* posp = reinterpret_cast<const int*>(slm + H_POSP);
  uint16_t* o2 = reinterpret_cast<uint16_t*>(slm + A9_O2);
  const int lid = it.get_local_linear_id();
  // Vector width V = max(1, (R * COLS_PER_WG) / WGS): 1 (R1,R2), 2 (R4), 4 (R8), 8 (R16)
  // Keeps all 256 threads busy for R>=2 (128 for R=1) with coalesced vector loads/stores!
  constexpr int V = (R * COLS_PER_WG >= WGS) ? (R * COLS_PER_WG / WGS) : 1;
  constexpr int NTOT = (R * COLS_PER_WG) / V;  // 128 (R1), 256 (R>=2)
  constexpr int TPR = COLS_PER_WG / V;         // threads per row
  if (lid < NTOT) {
    const int m = lid / TPR, c0 = (lid % TPR) * V;
    float v[V] = {};
    if (re[m * TOPK] >= 0) {
      const size_t col_off = (size_t)wg * COLS_PER_WG + c0;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float w = rw[m * TOPK + k];
        if constexpr (V == 1) {
          v[0] += w * bfu(S.y2[(size_t)posp[m * TOPK + k] * HID + col_off]);
        } else {
          const sycl::vec<uint16_t, V> y =
              *reinterpret_cast<const sycl::vec<uint16_t, V>*>(
                  S.y2 + (size_t)posp[m * TOPK + k] * HID + col_off);
#pragma unroll
          for (int i = 0; i < V; ++i) v[i] += w * bfu(y[i]);
        }
      }
    }
    if constexpr (V == 1) {
      o2[m * COLS_PER_WG + c0] = tobf(v[0]);
    } else {
      sycl::vec<uint16_t, V> out;
#pragma unroll
      for (int i = 0; i < V; ++i) out[i] = tobf(v[i]);
      *reinterpret_cast<sycl::vec<uint16_t, V>*>(o2 + m * COLS_PER_WG + c0) = out;
    }
  }
  mono_attn::slm_barrier(it);
  if (!(P.debug & 1)) allreduce<R>(it, P, S, o2, 1, call, fault, []() {});
  mono_attn::slm_barrier(it);
  if (lid < NTOT) {
    const int m = lid / TPR, c0 = (lid % TPR) * V;
    if constexpr (V == 1) {
      P.hid_out[(size_t)m * HID + wg * COLS_PER_WG + c0] = o2[m * COLS_PER_WG + c0];
    } else {
      *reinterpret_cast<sycl::vec<uint16_t, V>*>(
          P.hid_out + (size_t)m * HID + wg * COLS_PER_WG + c0) =
          *reinterpret_cast<const sycl::vec<uint16_t, V>*>(
              o2 + m * COLS_PER_WG + c0);
    }
  }
}

// ----------------------------------------------------------------------------
// the layer
template <int R>
inline void layer(Item it, uint8_t* slm, const Ptrs& P, const Scratch& S) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  const uint32_t call = uc_load32(S.cnt + EPOCH) + 1u;
  const bool fault = P.fault != 0;  // tests: fault_inject
  // stage timing (benchmarks, MONO_Q3MOE_DEBUG = k << 8): leave at stop k
  const int stop = (P.debug >> 8) & 15;
  // leave early after hand-off `passed` (counter index = execution order):
  // the counters not passed yet still advance once, so the next call's waits
  // stay in step; the epoch advances as usual
  auto leave = [&](int passed) {
    if (lid == 0)
#pragma unroll
      for (int c = 0; c < NCNT; ++c)
        if (c > passed)
          cnt_ref(S.cnt[c * CSTRIDE]).fetch_add(1u, sycl::memory_order::relaxed);
    if (wg == 0 && lid == 0) cnt_ref(S.cnt[EPOCH]).store(call);
  };
  // stop k: 1 after C_QKV, 2 after the attention (before C_MRG), 3 after
  // C_MRG, 9 .. 12 inside S4 (after o_proj, all-reduce #1, residual, router
  // partials), 4 after C_O, 13 after S5a (before C_RT), 5 after C_X, 6 after
  // S6 + S7 (before C_ACT), 7 after C_ACT
  auto bail = [&](int k, int passed) {
    if (stop != k) return false;
    leave(passed);
    return true;
  };
  auto hand_off = [&](int c) {
    signal(it, S.cnt + c * CSTRIDE);
    wait_for(it, S.cnt + c * CSTRIDE, NWG * call);
  };

  s0_part<R>(it, P, S, slm);
  signal(it, S.cnt + C_S0 * CSTRIDE);
  // S1's first weights in flight during the sync (issued before S0a they
  // delayed S0a's loads)
  const WStep w0 = s1_load(it, P, 0);
  wait_for(it, S.cnt + C_S0 * CSTRIDE, NWG * call);
  s1_qkv<R>(it, P, S, slm, w0);
  signal(it, S.cnt + C_QKV * CSTRIDE);
  const mono_attn::Args att = attn_args(P, S);
  mono_attn::split<R>(it, att, slm + A2_ATT);  // inputs only
  wait_for(it, S.cnt + C_QKV * CSTRIDE, NWG * call);
  if (bail(1, C_QKV)) return;
  mono_attn::attend<R>(it, slm + A2_ATT, att, MxOut<R>{S.ao_q, S.ao_s});
  if (bail(2, C_QKV)) return;
  hand_off(C_MRG);
  if (bail(3, C_MRG)) return;
  if (s4_oproj<R>(it, P, S, slm, call, fault)) {  // stops 9 .. 12
    leave(C_MRG);
    return;
  }
  hand_off(C_O);
  if (bail(4, C_O)) return;
  if constexpr (R == 1) {
    if (!(P.debug & 64) && stop != 13) {
      // routing in every WG, no C_RT hand-off (the counter still advances once a call)
      s5a_route_slm<R>(it, P, S, slm);
      if (lid == 0) cnt_ref(S.cnt[C_RT * CSTRIDE]).fetch_add(1u, sycl::memory_order::relaxed);
      s5b_table<R, true>(it, P, S, slm);
    } else {
      s5a_route<R>(it, P, S, slm);
      if (bail(13, C_O)) return;
      hand_off(C_RT);
      s5b_table<R>(it, P, S, slm);
    }
  } else {
    s5a_route<R>(it, P, S, slm);
    if (bail(13, C_O)) return;
    hand_off(C_RT);
    s5b_table<R>(it, P, S, slm);
  }
  hand_off(C_X);
  if (bail(5, C_X)) return;
  s6_w13_act<R>(it, P, S, slm);  // w13 + SiLU-mul + MXFP4
  if (bail(6, C_X)) return;
  hand_off(C_ACT);
  if (bail(7, C_ACT)) return;
  s8_w2<R>(it, P, S, slm);
  hand_off(C_W2);
  if (wg == 0 && lid == 0)  // every WG has read the epoch
    cnt_ref(S.cnt[EPOCH]).store(call);
  s9_out<R>(it, P, S, slm, call, fault);
}

}  // namespace mono_q3moe
