// SPDX-License-Identifier: Apache-2.0
//
// Decode-only "mono" decoder layer for Qwen3-30B-A3B MXFP8 (FP8 attention)
// (intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP8-FP8ATTN-CT-AutoRound) at TP1 on
// Xe3p (CRI).
//
// One resident kernel per decoder layer: 32 work-groups x 256 work-items
// (16 SIMD16 sub-groups, 512 GRF), one per Xe core. TP=1 (no IPC / all-reduce).
//
// Stages (rows R = 1, 2, 4, 8 or 16); "->" a device-scope counter hand-off:
//   S0  residual add + input RMSNorm + fused MXFP8 quant           -> C_S0
//   S1  qkv_proj MXFP8 (128 Q cols + 32 K/V cols per WG, balanced) -> C_QKV
//   S2  GQA FP8 attention (NKV=4, GQA=8, HD=128) + fused MXFP8 out -> C_MRG
//   S4  o_proj MXFP8 (64 cols/WG), residual, res_out, part_ss,
//       router tf32 DPAS partials                                  -> C_O
//   S5a routing (R==1 in every WG -> SLM, no C_RT; R>1 1 WG/row)   -> (C_RT)
//   S5b expert table + fused post-norm + MXFP8 quant of x2         -> C_X
//   S6  w13 MXFP8 (128 cols = 64 gate + 64 up via GateUpNMap),
//   S7  fused in-WG SiLU-mul + MXFP8 quant                         -> C_ACT
//   S8  w2 MXFP8 (512 cols/tile)                                   -> C_W2
//   S9  top-8 weighted sum (64 cols/WG) -> hid_out
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>

#include <cmath>
#include <cstdint>

#include "tile.hpp"
#include "types.hpp"
#include "attn.hpp"

namespace mono_q3moe_30b {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace gg = gpu::cutlass_kernel::grouped_gemm;
using bf16 = sycl::ext::oneapi::bfloat16;
using Item = sycl::nd_item<3>;

constexpr float FP8_MAX = 448.0f;
constexpr float FP8_MIN_SCALE = 1.0f / (448.0f * 512.0f);

// MXFP8 tile policies (TileK = 64):
//   qkv Q part + w13 : TileN = 128, SGN = 8, KGROUPS = 2 (128 thr/KG)
//   qkv K/V part     : TileN =  32, SGN = 2, KGROUPS = 8 ( 32 thr/KG)
//   o_proj           : TileN =  64, SGN = 4, KGROUPS = 4 ( 64 thr/KG)
//   w2               : TileN = 512, SGN =16, KGROUPS = 1 (256 thr/KG)
constexpr int NARROW_N = 128, KV_N = 32, OPROJ_N = 64, WIDE_N = 512;
constexpr int KGROUPS_128 = 2, KGROUPS_32 = 8, KGROUPS_64 = 4, KGROUPS_512 = 1;
constexpr int PF_128 = 2, PF_32 = 2, PF_64 = 2, PF_512 = 2;

using T128_8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 8, NARROW_N, 64, true, 1, 8>;
using T128_16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 16, NARROW_N, 64, true, 1, 8>;
using T32_8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 8, KV_N, 64, true, 1, 2>;
using T32_16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 16, KV_N, 64, true, 1, 2>;
using T64_8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 8, OPROJ_N, 64, true, 1, 4>;
using T64_16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 16, OPROJ_N, 64, true, 1, 4>;
using T512_8 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 8, WIDE_N, 64, true, 1, 16>;
using T512_16 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP8, 16, WIDE_N, 64, true, 1, 16>;

// Max group_sums size: T32_16 with KGROUPS=8 -> (8-1) * 16 * 32 = 3584 floats
constexpr int GROUP_SUM_FLOATS = 4096;

// ----------------------------------------------------------------------------
// SLM layout (bytes): header lives through the kernel, stage areas after it.
constexpr int SLM_HDR = 8192;
constexpr int H_RS2 = 320, H_RE = 384, H_RW = 896, H_CNTE = 1408,
              H_ACTN = 1920, H_ACTE = 1984, H_ACTO = 2496, H_PAIRS = 3072,
              H_POSP = 3584, H_POSJ = 4096, H_POSI = 4608, H_SCOFF = 5120;
static_assert(H_SCOFF + (NE + 1) * 4 <= SLM_HDR);
// S0 / S1
constexpr int A0_RED = SLM_HDR;                        // float [16]
constexpr int A1_GS = SLM_HDR;                         // float [4096]
// S2: attention SLM area
constexpr int A2_ATT = SLM_HDR;
// S4 .. S9
constexpr int A4_GS = SLM_HDR;                         // float [4096]
constexpr int A4_YR = A4_GS + GROUP_SUM_FLOATS * 4;    // float [16][64]
constexpr int A4_R2 = A4_YR + MAXR * COLS_PER_WG * 4;  // float [16][64]
constexpr int A5_LGT = A4_R2 + MAXR * COLS_PER_WG * 4; // float [128]
constexpr int A9_TMP = A5_LGT + NE * 4;                // float [2][128] + topk
constexpr int A9_END = A9_TMP + (2 * NE + 2 * TOPK + MAXPAIRS + NE) * 4;
static_assert(A9_END <= SLM_BYTES);
static_assert(A2_ATT + mono_attn_30b::SLM_BYTES <= SLM_BYTES);
static_assert(mono_attn_30b::NWG == NWG && mono_attn_30b::WGS == WGS &&
              mono_attn_30b::MAXR == MAXR && mono_attn_30b::QKV_N == QKV_N);

// ----------------------------------------------------------------------------
// Scalar & MXFP8 quantization helpers
inline float bfu(uint16_t u) { return sycl::bit_cast<float>((uint32_t)u << 16); }
inline uint16_t tobf(float f) { return sycl::bit_cast<uint16_t>(bf16(f)); }
inline float rbf(float f) { return bfu(tobf(f)); }

// Matches per_token_group_quant_mxfp8_kernel (vllm-xpu-kernels mx_quant_utils.h)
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
  const float a = sycl::fmax(absmax, 1e-10f);
  return pow2_ceil_scale(sycl::fmax(a / FP8_MAX, FP8_MIN_SCALE), inv_scale);
}

inline uint32_t e8m0_of(float y_s) {
  return (sycl::bit_cast<uint32_t>(y_s) >> 23) & 0xffu;
}

inline void ld_bf8(const uint16_t* p, float (&o)[8]) {
  const sycl::vec<uint16_t, 8> v =
      *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(p);
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = bfu(v[i]);
}

// ----------------------------------------------------------------------------
// Synchronization
using cnt_ref = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

inline uint32_t uc_load32(const uint32_t* p) {
  // Xe3p falls back to the default policy for an L1-only hint.
  using L = syclex::cache_level;
  using M = intelex::cache_mode;
  constexpr auto hint = intelex::read_hint<
      intelex::cache_control<M::uncached, L::L1>,
      intelex::cache_control<M::cached, L::L2>>;
  syclex::annotated_ptr<const uint32_t, decltype(syclex::properties{hint})> a(p);
  return *a;
}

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

// ----------------------------------------------------------------------------
// MXFP8 GEMM tile helpers
inline gg::GreedyKernelArguments mx_args(
    const void* a,
    const void* sa,
    const void* b,
    const void* sb,
    void* d,
    int n,
    int k,
    int rows,
    int groups = NE) {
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
  g.groups = groups;
  g.total_rows = rows;
  g.tile_counter = nullptr;
  g.dynamic_scheduler = false;
  g.stream_d = false;
  g.b_k = k;
  return g;
}

struct GateUpNMap {
  CUTE_DEVICE int operator()(int n) const {
    const int t = n / NARROW_N, c = n % NARROW_N;
    return (c / (NARROW_N / 2)) * INTER + t * (NARROW_N / 2) +
           c % (NARROW_N / 2);
  }
};

inline void tile_128(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    float* gs) {
  if (rec.rows <= 8)
    gg::mxfp8_decode::run_tile_kg<T128_8, PF_128, KGROUPS_128>(a, rec, n_tile, gs);
  else
    gg::mxfp8_decode::run_tile_kg<T128_16, PF_128, KGROUPS_128>(a, rec, n_tile, gs);
}

inline void tile_32(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    float* gs) {
  if (rec.rows <= 8)
    gg::mxfp8_decode::run_tile_kg<T32_8, PF_32, KGROUPS_32>(a, rec, n_tile, gs);
  else
    gg::mxfp8_decode::run_tile_kg<T32_16, PF_32, KGROUPS_32>(a, rec, n_tile, gs);
}

inline void tile_64(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    float* gs) {
  if (rec.rows <= 8)
    gg::mxfp8_decode::run_tile_kg<T64_8, PF_64, KGROUPS_64>(a, rec, n_tile, gs);
  else
    gg::mxfp8_decode::run_tile_kg<T64_16, PF_64, KGROUPS_64>(a, rec, n_tile, gs);
}

inline void w13_tile(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile,
    float* gs) {
  if (rec.rows <= 8)
    gg::mxfp8_decode::run_tile_kg<T128_8, PF_128, KGROUPS_128>(
        a, rec, n_tile, gs, GateUpNMap{});
  else
    gg::mxfp8_decode::run_tile_kg<T128_16, PF_128, KGROUPS_128>(
        a, rec, n_tile, gs, GateUpNMap{});
}

inline void w2_tile(
    const gg::GreedyKernelArguments& a,
    gg::greedy::PlanRecord rec,
    int n_tile) {
  if (rec.rows <= 8)
    gg::mxfp8_decode::run_tile_kg<T512_8, PF_512, KGROUPS_512>(
        a, rec, n_tile, nullptr);
  else
    gg::mxfp8_decode::run_tile_kg<T512_16, PF_512, KGROUPS_512>(
        a, rec, n_tile, nullptr);
}

// ----------------------------------------------------------------------------
// MXFP8 writer of attention output (o_proj A):
// Each lane holds 4 contiguous dims (d0..d0+3) of global Q head qh;
// 8 lanes (lane & 7) form one MXFP8 group of 32 columns.
template <int R>
struct MxOut {
  uint8_t* ao_q;  // [MAXR][4096]
  uint8_t* ao_s;  // [128][padded_rows(R)]
  void operator()(sycl::sub_group sg, int m, int qh, int d0,
                  const float (&y)[4]) const {
    const int lane = sg.get_local_linear_id();
    float v[8] = {}, amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = rbf(y[i]);  // BF16 attention output before MXFP8 quant
      amax = sycl::fmax(amax, sycl::fabs(v[i]));
    }
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
    float inv;
    const float ys = mx_scale(amax, inv);
    uint32_t lo, hi;
    mono_attn_30b::e4m3x8_hw(v, inv, lo, hi);
    const int col = qh * HD + d0;
    *reinterpret_cast<uint32_t*>(ao_q + (size_t)m * ATT + col) = lo;
    if ((lane & 7) == 0)
      ao_s[(col / 32) * padded_rows(R) + m] = (uint8_t)e8m0_of(ys);
  }
};

// ----------------------------------------------------------------------------
// tf32 DPAS for router partials
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8_t __attribute__((ext_vector_type(8)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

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

// ----------------------------------------------------------------------------
// S0: distributed residual add + input RMSNorm + fused MXFP8 quant -> C_S0
// WG w normalizes row m = w % 16, half = w / 16 (1024 cols).
// 256 threads x 8 cols = 2048 cols; 4 consecutive lanes = 32 cols = 1 MXFP8 group.
template <int R>
inline void s0_part(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  static_assert(NWG == 2 * MAXR);
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* red = reinterpret_cast<float*>(slm + A0_RED);
  const int m = wg % MAXR, half = wg / MAXR;
  if (m >= R) return;
  const int k = s * (HID / NSG) + lane * 8;  // 16 SGs * 128 = 2048
  const bool live = P.seq_lens[m] > 0;
  float h8[8], r8[8], v[8], ss = 0.f;
  ld_bf8(P.hs_in + (size_t)m * HID + k, h8);
  ld_bf8(P.res_in + (size_t)m * HID + k, r8);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = live ? rbf(h8[i] + r8[i]) : 0.f;
    ss += v[i] * v[i];
  }
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  if (lane == 0) red[s] = ss;
  mono_attn_30b::slm_barrier(it);
  if (s / (NSG / 2) != half) return;
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NSG; ++w) tot += red[w];
  const float rs = sycl::rsqrt(tot / (float)HID + EPS);
  float w8[8], x[8], amax = 0.f;
  ld_bf8(P.in_norm_w + k, w8);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] = rbf(v[i] * rs * w8[i]);
    amax = sycl::fmax(amax, sycl::fabs(x[i]));
  }
  // 4 consecutive lanes = 32 cols = 1 MXFP8 group
  amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
  amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
  float inv;
  const float ys = mx_scale(amax, inv);
  uint32_t lo, hi;
  mono_attn_30b::e4m3x8_hw(x, inv, lo, hi);
  *reinterpret_cast<sycl::uint2*>(S.s0_q + (size_t)m * HID + k) =
      sycl::uint2(lo, hi);
  if ((lane & 3) == 0)
    S.s0_s[(k / 32) * padded_rows(R) + m] = (uint8_t)e8m0_of(ys);
}

// ----------------------------------------------------------------------------
// S1: qkv_proj MXFP8 (N = 5120, K = 2048).
// Balanced across all 32 WGs: each WG runs 1 Q tile (128 cols: 0..4095) and
// 1 K/V tile (32 cols: 4096..5119).
template <int R>
inline void s1_qkv(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  float* gs = reinterpret_cast<float*>(slm + A1_GS);
  const auto a =
      mx_args(S.s0_q, S.s0_s, P.qkv_wp, P.qkv_s, S.qkv, QKV_N, HID, R, 1);
  const gg::greedy::PlanRecord rec{0, 0, 0, R};
  tile_128(a, rec, wg, gs);
  sycl::group_barrier(it.get_group());
  tile_32(a, rec, (K_ROW / KV_N) + wg, gs);
}

inline mono_attn_30b::Args attn_args(const Ptrs& P, const Scratch& S) {
  mono_attn_30b::Args a{};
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
  a.kv_head_stride = P.kv_head_stride;
  a.kv_tok_stride = P.kv_tok_stride;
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
// S4: o_proj (64 cols/WG, 1 tile/WG), residual + res_out, partial sum of
// squares, and router partials (tf32 DPAS on 64 cols). No all-reduce (TP=1).
template <int R>
inline bool s4_oproj(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int stop = (P.debug >> 8) & 15;
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* gs = reinterpret_cast<float*>(slm + A4_GS);
  float* yr = reinterpret_cast<float*>(slm + A4_YR);
  float* r2s = reinterpret_cast<float*>(slm + A4_R2);
  {
    const auto a =
        mx_args(S.ao_q, S.ao_s, P.o_wp, P.o_s, S.o_out, HID, ATT, R, 1);
    tile_64(a, gg::greedy::PlanRecord{0, 0, 0, R}, wg, gs);
  }
  sycl::atomic_fence(sycl::memory_order::acq_rel,
                     sycl::memory_scope::work_group);
  sycl::group_barrier(it.get_group());
  if (stop == 9) return true;

  // Residual add + res_out + partial sum-of-squares + router input yr.
  // Preload router weights wa[4] (8 cols/lane = 16 B) while computing residual.
  using u16v4 = sycl::vec<uint16_t, 4>;
  using u16v8 = sycl::vec<uint16_t, 8>;
  const int c0 = lane * 4;  // 16 lanes * 4 = 64 = COLS_PER_WG
  const size_t n0 = (size_t)(s < R ? s : 0) * HID + wg * COLS_PER_WG + c0;
  u16v8 wa[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    wa[j] = *reinterpret_cast<const u16v8*>(
        P.router_w + (size_t)(s * 8 + 2 * j + lane / 8) * HID +
        wg * COLS_PER_WG + (lane % 8) * 8);

  if (s < R) {
    const u16v4 hv = *reinterpret_cast<const u16v4*>(P.hs_in + n0);
    const u16v4 rv = *reinterpret_cast<const u16v4*>(P.res_in + n0);
    const u16v4 wv =
        *reinterpret_cast<const u16v4*>(P.post_norm_w + wg * COLS_PER_WG + c0);
    const u16v4 ov = *reinterpret_cast<const u16v4*>(S.o_out + n0);
    u16v4 out;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float r2 = rbf(bfu(ov[i]) + rbf(bfu(hv[i]) + bfu(rv[i])));
      out[i] = tobf(r2);
      q += r2 * r2;
      r2s[s * COLS_PER_WG + c0 + i] = r2;
      yr[s * COLS_PER_WG + c0 + i] = r2 * bfu(wv[i]);
    }
    *reinterpret_cast<u16v4*>(P.res_out + n0) = out;
    q = sycl::reduce_over_group(sg, q, sycl::plus<float>());
    if (lane == 0) S.part_ss[wg * MAXR + s] = q;
  }
  sycl::group_barrier(it.get_group());
  if (stop == 11) return true;

  // Router partials: tf32 DPAS (hi + lo split) over this WG's 64 columns.
  {
    float yrow[COLS_PER_WG];
#pragma unroll
    for (int c = 0; c < COLS_PER_WG; c += 4) {
      const sycl::float4 v =
          lane < R ? *reinterpret_cast<const sycl::float4*>(
                         yr + lane * COLS_PER_WG + c)
                   : sycl::float4(0.f);
#pragma unroll
      for (int i = 0; i < 4; ++i) yrow[c + i] = v[i];
    }
    f32x8_t d = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      u32x4_t a;
#pragma unroll
      for (int j = 0; j < 4; ++j) a[j] = (uint32_t)wa[j][q] << 16;
      u32x8_t bh, bl;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float y = yrow[g * 8 + q];
        const uint32_t hi = sycl::bit_cast<uint32_t>(y) & 0xffffe000u;
        bh[g] = hi;
        bl[g] = sycl::bit_cast<uint32_t>(y - sycl::bit_cast<float>(hi));
      }
      dpas_tf32(d, a, bh);
      dpas_tf32(d, a, bl);
    }
    if (lane < R)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        S.part_rt[((size_t)wg * MAXR + lane) * NE + s * 8 + r] = d[r];
  }
  if (stop == 12) {
    sycl::group_barrier(it.get_group());
    return true;
  }
  return false;
}

// ----------------------------------------------------------------------------
// S5a: routing (1 WG/row for R > 1; every WG -> SLM for R == 1)
template <int R>
inline void s5a_route(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  if (wg >= R) return;
  const int m = wg;
  if (P.seq_lens[m] <= 0) {
    if (lid < TOPK) S.rt_e[m * TOPK + lid] = -1;
    return;
  }
  float* lgt = reinterpret_cast<float*>(slm + A5_LGT);
  float* half = reinterpret_cast<float*>(slm + A9_TMP);
  if (lid < 2 * NE / 4) {
    const int e4 = lid % (NE / 4), h = lid / (NE / 4);
    sycl::float4 a(0.f);
#pragma unroll
    for (int w = 0; w < NWG / 2; ++w)
      a += *reinterpret_cast<const sycl::float4*>(
          S.part_rt + ((size_t)(h * (NWG / 2) + w) * MAXR + m) * NE + e4 * 4);
    *reinterpret_cast<sycl::float4*>(half + h * NE + e4 * 4) = a;
  }
  float ss = 0.f;
#pragma unroll
  for (int w = 0; w < NWG; ++w) ss += S.part_ss[w * MAXR + m];
  const float rs = sycl::rsqrt(ss / (float)HID + EPS);
  sycl::group_barrier(it.get_group());
  if (lid < NE) lgt[lid] = rbf((half[lid] + half[NE + lid]) * rs);
  sycl::group_barrier(it.get_group());
  int* seli = reinterpret_cast<int*>(slm + A9_TMP) + 2 * NE;
  float* selv = reinterpret_cast<float*>(slm + A9_TMP) + 2 * NE + TOPK;
  if (lid < NE) {
    const float v = lgt[lid];
    int k = 0;
#pragma unroll 8
    for (int f4 = 0; f4 < NE / 4; ++f4) {
      const sycl::float4 x =
          *reinterpret_cast<const sycl::float4*>(lgt + f4 * 4);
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
  sycl::group_barrier(it.get_group());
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

template <int R>
inline void s5a_route_slm(Item it, const Ptrs& P, const Scratch& S,
                          uint8_t* slm) {
  static_assert(R == 1);
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int m = 0;
  int* re_o = reinterpret_cast<int*>(slm + H_RE);
  float* rw_o = reinterpret_cast<float*>(slm + H_RW);
  float* rs2_o = reinterpret_cast<float*>(slm + H_RS2);
  if (P.seq_lens[m] <= 0) {
    if (lid < TOPK) re_o[m * TOPK + lid] = -1;
    sycl::group_barrier(it.get_group());
    return;
  }
  float* lgt = reinterpret_cast<float*>(slm + A5_LGT);
  float* half = reinterpret_cast<float*>(slm + A9_TMP);
  if (lid < 2 * NE / 4) {
    const int e4 = lid % (NE / 4), h = lid / (NE / 4);
    sycl::float4 a(0.f);
#pragma unroll
    for (int w = 0; w < NWG / 2; ++w)
      a += *reinterpret_cast<const sycl::float4*>(
          S.part_rt + ((size_t)(h * (NWG / 2) + w) * MAXR + m) * NE + e4 * 4);
    *reinterpret_cast<sycl::float4*>(half + h * NE + e4 * 4) = a;
  }
  float ss = 0.f;
#pragma unroll
  for (int w = 0; w < NWG; ++w) ss += S.part_ss[w * MAXR + m];
  const float rs = sycl::rsqrt(ss / (float)HID + EPS);
  sycl::group_barrier(it.get_group());
  if (lid < NE) lgt[lid] = rbf((half[lid] + half[NE + lid]) * rs);
  sycl::group_barrier(it.get_group());
  int* seli = reinterpret_cast<int*>(slm + A9_TMP) + 2 * NE;
  float* selv = reinterpret_cast<float*>(slm + A9_TMP) + 2 * NE + TOPK;
  if (lid < NE) {
    const float v = lgt[lid];
    int k = 0;
#pragma unroll 8
    for (int f4 = 0; f4 < NE / 4; ++f4) {
      const sycl::float4 x =
          *reinterpret_cast<const sycl::float4*>(lgt + f4 * 4);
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
  sycl::group_barrier(it.get_group());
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

// ----------------------------------------------------------------------------
// S5b: expert table + MXFP8 x2 of this WG's 64 columns into every pair's row.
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
  int* rank = reinterpret_cast<int*>(slm + A9_TMP);
  int* ej = reinterpret_cast<int*>(slm + A9_TMP) + MAXPAIRS;
  const float* r2s = reinterpret_cast<const float*>(slm + A4_R2);
  if constexpr (!FROM_SLM) {
    if (lid < R * TOPK) {
      re[lid] = S.rt_e[lid];
      rw[lid] = S.rt_w[lid];
    }
    if (lid < R) rs2[lid] = S.rt_rs[lid];
  }
  sycl::group_barrier(it.get_group());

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
  sycl::group_barrier(it.get_group());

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
  sycl::group_barrier(it.get_group());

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
  sycl::group_barrier(it.get_group());

  // MXFP8 x2 of this WG's 64 columns (2 groups of 32): 4 threads per (row, grp),
  // 8 cols/thread. R <= 16 -> at most 16 * 2 * 4 = 128 threads needed.
  {
    const int item = lid / 4, part = lid % 4;
    const int m = item / (COLS_PER_WG / 32), g = item % (COLS_PER_WG / 32);
    const bool on = m < R && re[(m < R ? m : 0) * TOPK] >= 0;
    const int col = wg * COLS_PER_WG + g * 32 + part * 8;
    float w8[8], v[8], amax = 0.f;
    ld_bf8(P.post_norm_w + col, w8);
    const float rsm = on ? rs2[m] : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = on ? rbf(r2s[m * COLS_PER_WG + g * 32 + part * 8 + i] * rsm *
                      w8[i])
                : 0.f;
      amax = sycl::fmax(amax, sycl::fabs(v[i]));
    }
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
    float inv;
    const float ys = mx_scale(amax, inv);
    uint32_t lo, hi;
    mono_attn_30b::e4m3x8_hw(v, inv, lo, hi);
    const uint8_t sc = (uint8_t)e8m0_of(ys);
    if (on)
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const int o = posp[m * TOPK + k], j = posj[o], i = posi[o];
        *reinterpret_cast<sycl::uint2*>(S.x_q + (size_t)o * HID + col) =
            sycl::uint2(lo, hi);
        if (part == 0)
          S.x_s[(size_t)scoff[j] * (HID / 32) +
                ((col - part * 8) / 32) * padded_rows(acto[j + 1] - acto[j]) +
                i] = sc;
      }
  }
}

// ----------------------------------------------------------------------------
// S6 + S7: w13 MXFP8 tiles (128 cols = 64 gate + 64 up via GateUpNMap) +
// fused in-WG SiLU-mul + MXFP8 quant into S.a_q / S.a_s.
template <int R>
inline void s6_w13_act(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int actn = *reinterpret_cast<const int*>(slm + H_ACTN);
  const int* acte = reinterpret_cast<const int*>(slm + H_ACTE);
  const int* acto = reinterpret_cast<const int*>(slm + H_ACTO);
  const int* scoff = reinterpret_cast<const int*>(slm + H_SCOFF);
  float* gs = reinterpret_cast<float*>(slm + A4_GS);
  constexpr int NT = W13N / NARROW_N;  // 12
  constexpr int HN = NARROW_N / 2;     // 64 activation cols/tile
  constexpr int G = INTER / 32;        // 24
  static_assert(NT * HN == INTER && HN % 32 == 0);
  const auto a =
      mx_args(S.x_q, S.x_s, P.w13, P.w13_s, S.g13, W13N, HID, R * TOPK);
#pragma unroll 1
  for (int t = wg; t < actn * NT; t += NWG) {
    const int j = t / NT;
    w13_tile(
        a,
        gg::greedy::PlanRecord{
            acte[j], acto[j], scoff[j], acto[j + 1] - acto[j]},
        t % NT, gs);
    sycl::group_barrier(it.get_group());
  }
  // Fused SiLU-mul + MXFP8 quant for all tiles of this WG.
  constexpr int GT = HN / 32;  // 2 groups of 32 per tile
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
      const uint32_t q0 = mono_attn_30b::e4m3_code(act[0] * inv);
      const uint32_t q1 = mono_attn_30b::e4m3_code(act[1] * inv);
      *reinterpret_cast<uint16_t*>(S.a_q + (size_t)o * INTER + u * 32 +
                                   lane * 2) = (uint16_t)(q0 | (q1 << 8));
      if (lane == 0)
        S.a_s[(size_t)scoff[j] * G + u * padded_rows(rows) + r] =
            (uint8_t)e8m0_of(ys);
    }
    base += n;
  }
}

// ----------------------------------------------------------------------------
// S8: w2 MXFP8 tiles (512 cols/tile, 4 tiles/expert)
template <int R>
inline void s8_w2(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  const int actn = *reinterpret_cast<const int*>(slm + H_ACTN);
  const int* acte = reinterpret_cast<const int*>(slm + H_ACTE);
  const int* acto = reinterpret_cast<const int*>(slm + H_ACTO);
  const int* scoff = reinterpret_cast<const int*>(slm + H_SCOFF);
  constexpr int NT = HID / WIDE_N;  // 4
  const auto a =
      mx_args(S.a_q, S.a_s, P.w2, P.w2_s, S.y2, HID, INTER, R * TOPK);
#pragma unroll 1
  for (int t = wg; t < actn * NT; t += NWG) {
    const int j = t / NT;
    w2_tile(
        a,
        gg::greedy::PlanRecord{
            acte[j], acto[j], scoff[j], acto[j + 1] - acto[j]},
        t % NT);
    sycl::group_barrier(it.get_group());
  }
}

// ----------------------------------------------------------------------------
// S9: top-8 weighted sum of this WG's 64 columns -> hid_out (no all-reduce)
template <int R>
inline void s9_out(Item it, const Ptrs& P, const Scratch& S, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  const float* rw = reinterpret_cast<const float*>(slm + H_RW);
  const int* re = reinterpret_cast<const int*>(slm + H_RE);
  const int* posp = reinterpret_cast<const int*>(slm + H_POSP);
  for (int idx = lid; idx < R * COLS_PER_WG; idx += WGS) {
    const int m = idx / COLS_PER_WG, c = idx % COLS_PER_WG;
    float v = 0.f;
    if (re[m * TOPK] >= 0)
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        v += rw[m * TOPK + k] *
             bfu(S.y2[(size_t)posp[m * TOPK + k] * HID + wg * COLS_PER_WG + c]);
    P.hid_out[(size_t)m * HID + wg * COLS_PER_WG + c] = tobf(v);
  }
}

// ----------------------------------------------------------------------------
// Full decoder layer
template <int R>
inline void layer(Item it, uint8_t* slm, const Ptrs& P, const Scratch& S) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  const uint32_t call = uc_load32(S.cnt + EPOCH) + 1u;
  const int stop = (P.debug >> 8) & 15;
  auto leave = [&](int passed) {
    if (lid == 0)
#pragma unroll
      for (int c = 0; c < NCNT; ++c)
        if (c > passed)
          cnt_ref(S.cnt[c * CSTRIDE]).fetch_add(1u, sycl::memory_order::relaxed);
    if (wg == 0 && lid == 0) cnt_ref(S.cnt[EPOCH]).store(call);
  };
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
  hand_off(C_S0);
  if (bail(14, C_S0)) return;
  s1_qkv<R>(it, P, S, slm);
  signal(it, S.cnt + C_QKV * CSTRIDE);
  const mono_attn_30b::Args att = attn_args(P, S);
  mono_attn_30b::split<R>(it, att, slm + A2_ATT);
  wait_for(it, S.cnt + C_QKV * CSTRIDE, NWG * call);
  if (bail(1, C_QKV)) return;
  mono_attn_30b::attend<R>(it, slm + A2_ATT, att, MxOut<R>{S.ao_q, S.ao_s});
  if (bail(2, C_QKV)) return;
  hand_off(C_MRG);
  if (bail(3, C_MRG)) return;
  if (s4_oproj<R>(it, P, S, slm)) {
    leave(C_MRG);
    return;
  }
  hand_off(C_O);
  if (bail(4, C_O)) return;
  if constexpr (R == 1) {
    if (!(P.debug & 64) && stop != 13) {
      s5a_route_slm<R>(it, P, S, slm);
      if (lid == 0)
        cnt_ref(S.cnt[C_RT * CSTRIDE]).fetch_add(1u, sycl::memory_order::relaxed);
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
  s6_w13_act<R>(it, P, S, slm);
  if (bail(6, C_X)) return;
  hand_off(C_ACT);
  if (bail(7, C_ACT)) return;
  s8_w2<R>(it, P, S, slm);
  hand_off(C_W2);
  if (wg == 0 && lid == 0) cnt_ref(S.cnt[EPOCH]).store(call);
  s9_out<R>(it, P, S, slm);
}

}  // namespace mono_q3moe_30b
