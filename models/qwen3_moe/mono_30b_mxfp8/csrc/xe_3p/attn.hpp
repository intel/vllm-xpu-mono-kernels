// SPDX-License-Identifier: Apache-2.0
//
// Decode attention of the Qwen3-30B-A3B MXFP8 TP1 mono layer (Xe3p / CRI):
// GQA with NKV = 4 KV heads, GQA = 8 query heads per KV head (NQ = 32), HD = 128,
// full FP8 Q / K / V / P on the matrix engine (dpas.hf8).
//
// Supports both LBNHC (kv_tok_stride = 1024, kv_head_stride = 256) and BHNC
// (kv_tok_stride = 256, kv_head_stride = bs * 256) KV cache layouts.
//
// Work split: 512 sub-groups = 4 KV heads x 128 sub-groups/KV head.
// Each live row m gets n_m sub-groups per KV head (total 4 * n_m sub-groups),
// so each (row m, kv_head kh) unit u = m * 4 + kh owns a contiguous range of
// n_m sub-groups. At R = 8 (16 SGs/unit = 1 WG) and R = 16 (8 SGs/unit = 1/2 WG),
// every unit stays inside a single WG with zero inter-WG partials or atomics.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cmath>
#include <cstdint>

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" int* __builtin_IB_subgroup_createBlock2DAddressPayload(
    long base,
    int width_minus_one,
    int height_minus_one,
    int pitch_minus_one,
    int blockX,
    int blockY,
    int blockWidth,
    int blockHeight,
    int numBlocks);
#endif

namespace mono_attn_30b {

constexpr int NWG = 32, WGS = 256, NSG = 16, SGS = 16;
constexpr int NSG_ALL = NWG * NSG;  // 512
constexpr int NQ = 32, NKV = 4, GQA = NQ / NKV, HD = 128;
constexpr int NSG_PER_KH = NSG_ALL / NKV;  // 128
constexpr int ATT = NQ * HD;               // 4096
constexpr int K_ROW = ATT;                 // 4096
constexpr int V_ROW = K_ROW + NKV * HD;    // 4608
constexpr int QKV_N = V_ROW + NKV * HD;    // 5120
constexpr int MAXR = 16, MAX_UNITS = MAXR * NKV;
constexpr int TILE = 32;  // tokens per tile (fp8 DPAS depth)
constexpr int KV_TOKEN_BYTES = 2 * HD;     // 256 B per (token, kv_head)
constexpr float EPS = 1e-6f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float SM_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float FP8_MAX = 448.0f;

struct Args {
  const uint16_t* qkv;                  // [rows][5120] BF16
  const uint16_t *q_norm_w, *k_norm_w;  // [128] BF16
  const uint16_t* cos_sin;              // [max_pos][128] BF16
  const int64_t* pos;                   // [rows]
  const int* block_table;               // [rows][bt_stride]
  const int* seq_lens;                  // [rows] cached + 1 (0: padding)
  const int64_t* slot;                  // [rows] (< 0: padding)
  uint8_t* kv;                          // fp8 K|V (256 B per token, head)
  int64_t kv_blk_stride;                // bytes per block
  int64_t kv_head_stride;               // bytes between kv heads
  int64_t kv_tok_stride;                // bytes between tokens in a block
  const float *q_scale, *k_scale, *v_scale;
  float* att_ml;     // [MAX_UNITS * NWG][8][2]
  float* att_o;      // [MAX_UNITS * NWG][8][128]
  uint32_t* rowcnt;  // [MAX_UNITS * 64] zeroed (256 B apart)
  int bt_stride;
  int bs;  // tokens per block (multiple of 32)
};

// SLM layout (bytes):
// Header:
//   H_S0:   int[17]  per-kv-head sub-group prefix sum (unit u=m*4+kh starts at
//                    4*s0[m] + kh*(s0[m+1]-s0[m]))
//   H_LC:   int[16]  cached token counts
//   H_POS:  i64[16]  positions
//   H_SLOT: i64[16]  slot_mapping
//   H_LAST: int[64]  last-arriver flags per unit
constexpr int H_S0 = 0, H_LC = 128, H_POS = 192, H_SLOT = 320, H_LAST = 448;
constexpr int SLM_HDR = 768;
constexpr int A_QS = SLM_HDR;                             // fp8 q [16][32][128] = 64 KB
constexpr int A_KN = A_QS + MAXR * NQ * HD;               // new K|V [16][4][256] = 16 KB
constexpr int A_PB = A_KN + MAXR * NKV * KV_TOKEN_BYTES;  // [16 SG][16][32] fp8 P = 8 KB
constexpr int A_ML = A_PB + NSG * 16 * TILE;              // [16 SG][8][2] float = 1 KB
constexpr int A_OS = A_ML + NSG * GQA * 2 * 4;            // [16 SG][8][128] float = 64 KB
constexpr int SLM_BYTES = A_OS + NSG * GQA * HD * 4;
static_assert(SLM_BYTES <= 200 * 1024);

using Item = sycl::nd_item<3>;
inline void slm_barrier(Item it) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  it.barrier(sycl::access::fence_space::local_space);
#pragma clang diagnostic pop
}
using half = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x32 __attribute__((ext_vector_type(32)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint16_t u16x8 __attribute__((ext_vector_type(8)));
typedef uint8_t u8x8 __attribute__((ext_vector_type(8)));

inline float bfu(uint16_t u) {
  return sycl::bit_cast<float>((uint32_t)u << 16);
}
inline uint16_t tobf(float f) { return sycl::bit_cast<uint16_t>(bf16(f)); }
inline float rbf(float f) { return bfu(tobf(f)); }

inline uint32_t e4m3_code(float x) {
  const uint32_t sign = (sycl::bit_cast<uint32_t>(x) >> 24) & 0x80u;
  float a = sycl::fabs(x);
  if (sycl::isnan(a)) return sign | 0x7fu;
  a = sycl::fmin(a, FP8_MAX);
  if (a < 0x1p-6f) return sign | (uint32_t)sycl::rint(a * 512.f);
  const uint32_t ua = sycl::bit_cast<uint32_t>(a);
  int e = (int)(ua >> 23) - 127;
  uint32_t m3 = (ua >> 20) & 7u;
  const uint32_t rem = ua & 0xfffffu;
  if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
    if (++m3 == 8u) {
      m3 = 0;
      ++e;
    }
  }
  return sign | ((uint32_t)(e + 7) << 3) | m3;
}

// Hardware fcvt: 8 floats/lane -> 8 e4m3fn bytes packed into lo/hi uint32.
inline void e4m3x8_hw(const float (&x)[8], float inv, uint32_t& lo,
                      uint32_t& hi) {
#ifdef __SYCL_DEVICE_ONLY__
  u16x8 hv;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    hv[i] = sycl::bit_cast<uint16_t>(
        (half)sycl::clamp(x[i] * inv, -FP8_MAX, FP8_MAX));
  u8x8 ov;
  asm("{\n"
      ".decl IN_HF v_type=G type=HF num_elts=128 alias=<%1,0>\n"
      ".decl OUT_B v_type=G type=B num_elts=128 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,0)<1> IN_HF(0,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,32)<1> IN_HF(1,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_B(1,0)<1> IN_HF(2,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_B(1,32)<1> IN_HF(3,0)<1;1,0>\n"
      "}\n"
      : "=rw"(ov)
      : "rw"(hv));
  lo = (uint32_t)ov[0] | ((uint32_t)ov[1] << 8) | ((uint32_t)ov[2] << 16) |
       ((uint32_t)ov[3] << 24);
  hi = (uint32_t)ov[4] | ((uint32_t)ov[5] << 8) | ((uint32_t)ov[6] << 16) |
       ((uint32_t)ov[7] << 24);
#else
  lo = hi = 0;
  for (int i = 0; i < 8; ++i)
    (i < 4 ? lo : hi) |= e4m3_code(x[i] * inv) << (8 * (i % 4));
#endif
}

inline uint32_t e4m3_prob(float p) {
  const uint32_t u = sycl::bit_cast<uint32_t>(p);
  const uint32_t r = u + 0x7ffffu + ((u >> 20) & 1u);
  const uint32_t nrm = (r >> 20) - (120u << 3);
  const uint32_t sub = (uint32_t)sycl::rint(p * 512.f);
  return p < 0x1p-6f ? sub : nrm;
}

inline void dpas_hf8(f32x8& d, const u32x4& a, const u32x8& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      "dpas.hf8.hf8.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
      "}\n"
      : "+rw"(d)
      : "rw"(a), "rw"(b));
#endif
}

inline u32x32 load_k(const uint8_t* base, int rows, int pitch, int x, int y) {
  u32x32 r;
#ifdef __SYCL_DEVICE_ONLY__
  int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      (long)base, KV_TOKEN_BYTES - 1, rows - 1, pitch - 1, x, y, 32, 32, 2);
  asm volatile(
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d8.2x32x32nn flat[%1+(0,0)]"
      : "=rw"(r)
      : "rw.u"(pl));
#endif
  return r;
}

inline u32x32 load_v(const uint8_t* base, int rows, int pitch, int x, int y) {
  u32x32 r;
#ifdef __SYCL_DEVICE_ONLY__
  int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      (long)base, KV_TOKEN_BYTES - 1, rows - 1, pitch - 1, x, y, 16, 32, 4);
  asm volatile(
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d8.4x16x32nt flat[%1+(0,0)]"
      : "=rw"(r)
      : "rw.u"(pl));
#endif
  return r;
}

template <int OFF>
inline u32x4 sub4(const u32x32& v) {
  return u32x4{v[OFF], v[OFF + 1], v[OFF + 2], v[OFF + 3]};
}
template <int OFF>
inline u32x8 sub8(const u32x32& v) {
  return u32x8{v[OFF],     v[OFF + 1], v[OFF + 2], v[OFF + 3],
               v[OFF + 4], v[OFF + 5], v[OFF + 6], v[OFF + 7]};
}

using cnt_ref = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

// Split 128 sub-groups per KV head across rows 0..R-1 proportionally to tile
// count. Total sub-groups = 4 * s0[R] <= 512.
template <int R>
inline void split(Item it, const Args& A, uint8_t* slm) {
  auto sg = it.get_sub_group();
  if (sg.get_group_linear_id() == 0) {
    const int m = sg.get_local_linear_id();
    const int sl = m < R ? A.seq_lens[m] : 0;
    const bool row = sl > 0;
    const int lc = row ? sl - 1 : 0;
    const int nt = (lc + TILE - 1) / TILE;
    const int tt = sycl::reduce_over_group(sg, nt, sycl::plus<int>());
    const float f = tt > 0 ? (float)(NSG_PER_KH - R) / (float)tt : 0.f;
    const int n =
        row ? sycl::clamp((int)((float)nt * f), 1, sycl::max(nt, 1)) : 0;
    const int s0 = sycl::exclusive_scan_over_group(sg, n, sycl::plus<int>());
    int* hs0 = reinterpret_cast<int*>(slm + H_S0);
    if (m < R) {
      hs0[m] = s0;
      reinterpret_cast<int*>(slm + H_LC)[m] = lc;
      reinterpret_cast<int64_t*>(slm + H_POS)[m] = A.pos[m];
      reinterpret_cast<int64_t*>(slm + H_SLOT)[m] = A.slot[m];
    }
    if (m == R - 1) hs0[R] = s0 + n;
  }
  sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
}

inline uint32_t ballot16(sycl::sub_group sg, bool p) {
  uint32_t r = 0;
  sycl::ext::oneapi::group_ballot(sg, p).extract_bits(r);
  return r & 0xffffu;
}

// Rows [r0, r1] whose sub-groups overlap [g0, g1).
template <int R>
inline void rows_of(sycl::sub_group sg, const uint8_t* slm, int g0, int g1,
                    int& r0, int& r1) {
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  const int m = sg.get_local_linear_id();
  const sycl::int2 ab = m < R ? *reinterpret_cast<const sycl::int2*>(s0 + m)
                              : sycl::int2(0, 0);
  const bool in = m < R && ab[0] * NKV < g1 && ab[1] * NKV > g0;
  const uint32_t mask = ballot16(sg, in);
  r0 = mask ? sycl::ctz(mask) : R;
  r1 = mask ? 31 - sycl::clz(mask) : -1;
}

// Sub-group range [ua, ub) of unit u = m * NKV + kh.
inline void unit_range(const int* s0, int m, int kh, int& ua, int& ub) {
  const int base = s0[m] * NKV;
  const int nm = s0[m + 1] - s0[m];
  ua = base + kh * nm;
  ub = ua + nm;
}

// Prepare FP8 Q (all 8 Q heads) and new FP8 K|V for every (row m, kv_head kh)
// unit overlapping this WG.
template <int R>
inline void q_rows(Item it, const Args& A, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  const int g0 = wg * NSG, g1 = g0 + NSG;
  int r0, r1;
  rows_of<R>(sg, slm, g0, g1, r0, r1);
  if (r0 > r1) return;
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  const int64_t* hpos = reinterpret_cast<const int64_t*>(slm + H_POS);
  const float inv_qs = 1.f / A.q_scale[0], inv_ks = 1.f / A.k_scale[0],
              inv_vs = 1.f / A.v_scale[0];
  float wq[8], wk[8];
  {
    const sycl::vec<uint16_t, 8> a =
        *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(A.q_norm_w + lane * 8);
    const sycl::vec<uint16_t, 8> b =
        *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(A.k_norm_w + lane * 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      wq[i] = bfu(a[i]);
      wk[i] = bfu(b[i]);
    }
  }
  // Collect overlapping unit range [u0, u1].
  int u0 = MAX_UNITS, u1 = -1;
  for (int m = r0; m <= r1; ++m) {
    if (s0[m] == s0[m + 1]) continue;
    for (int kh = 0; kh < NKV; ++kh) {
      int ua, ub;
      unit_range(s0, m, kh, ua, ub);
      if (ua < g1 && ub > g0) {
        const int u = m * NKV + kh;
        if (u < u0) u0 = u;
        if (u > u1) u1 = u;
      }
    }
  }
  if (u0 > u1) return;
  constexpr int NJ = GQA + 1;  // 8 Q heads + 1 (K, V) pair per unit
  const int jobs = (u1 - u0 + 1) * NJ;
#pragma unroll 1
  for (int j = s; j < jobs; j += NSG) {
    const int u = u0 + j / NJ;
    const int wh = j % NJ;
    const int m = u / NKV, kh = u % NKV;
    if (s0[m] == s0[m + 1]) continue;
    const bool isk = wh == GQA;
    const uint16_t* row = A.qkv + (size_t)m * QKV_N;
    const uint16_t* src =
        row + (isk ? (K_ROW + kh * HD) : ((kh * GQA + wh) * HD)) + lane * 8;
    const sycl::vec<uint16_t, 8> xv =
        *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(src);
    const uint16_t* cs = A.cos_sin + hpos[m] * HD + (lane & 7) * 8;
    const sycl::vec<uint16_t, 8> cc =
        *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(cs);
    const sycl::vec<uint16_t, 8> ss_tab =
        *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(cs + 64);
    float x[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = bfu(xv[i]);
      ss += x[i] * x[i];
    }
    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
    const float rs = sycl::rsqrt(ss / (float)HD + EPS);
    const float inv = isk ? inv_ks : inv_qs;
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float y = x[i] * rs * (isk ? wk[i] : wq[i]);
      const float py = sycl::permute_group_by_xor(sg, y, 8);
      const float c = bfu(cc[i]), sn = bfu(ss_tab[i]);
      o[i] = rbf(lane < 8 ? y * c - py * sn : y * c + py * sn);
    }
    uint32_t lo, hi;
    e4m3x8_hw(o, inv, lo, hi);
    uint8_t* dst = isk ? (slm + A_KN + u * KV_TOKEN_BYTES)
                       : (slm + A_QS + (m * NQ + kh * GQA + wh) * HD);
    *reinterpret_cast<sycl::uint2*>(dst + lane * 8) = sycl::uint2(lo, hi);
    if (isk) {
      const sycl::vec<uint16_t, 8> vv =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
              row + V_ROW + kh * HD + lane * 8);
      float vf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) vf[i] = bfu(vv[i]);
      uint32_t vlo, vhi;
      e4m3x8_hw(vf, inv_vs, vlo, vhi);
      *reinterpret_cast<sycl::uint2*>(dst + HD + lane * 8) =
          sycl::uint2(vlo, vhi);
    }
  }
}

// One 32-token tile: online softmax (lanes 0..7 = 8 Q heads) and O += P V.
struct Tile {
  f32x8 O[8];  // [dims / 16]: row 0..7 = Q head, lane = dim
  float mrun, lrun;
};

inline void tile_step(
    sycl::sub_group sg,
    int lane,
    Tile& T,
    const u32x8 (&qb)[4],
    const u32x32& k0,
    const u32x32& k1,
    const u32x32& v0,
    const u32x32& v1,
    int nvalid,
    float scale2,
    uint32_t* pb) {
  f32x8 S[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) S[i] = 0.f;
#define MONO30_QK(I)                             \
  dpas_hf8(S[I], sub4<4 * I>(k0), qb[0]);        \
  dpas_hf8(S[I], sub4<16 + 4 * I>(k0), qb[1]);   \
  dpas_hf8(S[I], sub4<4 * I>(k1), qb[2]);        \
  dpas_hf8(S[I], sub4<16 + 4 * I>(k1), qb[3]);
  MONO30_QK(0) MONO30_QK(1) MONO30_QK(2) MONO30_QK(3)
#undef MONO30_QK
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      S[i][r] = (i * 8 + r < nvalid) ? S[i][r] * scale2 : -INFINITY;
      mx = sycl::fmax(mx, S[i][r]);
    }
  const float mnew = sycl::fmax(T.mrun, mx);
  const float alpha = sycl::exp2(T.mrun - mnew);
  float sum = 0.f;
  uint32_t pw[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float p = sycl::exp2(S[i][r] - mnew);
      sum += p;
      const uint32_t c = e4m3_prob(p);
      if (r < 4)
        w0 |= c << (8 * r);
      else
        w1 |= c << (8 * (r - 4));
    }
    pw[2 * i] = w0;
    pw[2 * i + 1] = w1;
  }
  T.lrun = T.lrun * alpha + sum;
  T.mrun = mnew;
  // P (lanes 0..7 = 8 heads, 32 tokens) -> A layout through SLM
  if (lane < GQA) {
#pragma unroll
    for (int w = 0; w < 8; ++w) pb[lane * 8 + w] = pw[w];
  }
  sycl::group_barrier(sg);
  u32x4 pa;
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) pa[jj] = pb[jj * 16 + lane];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float a = sycl::select_from_group(sg, alpha, r);
#pragma unroll
    for (int c = 0; c < 8; ++c) T.O[c][r] *= a;
  }
#define MONO30_PV(C, V, OFF) dpas_hf8(T.O[C], pa, sub8<OFF>(V));
  MONO30_PV(0, v0, 0) MONO30_PV(1, v0, 8) MONO30_PV(2, v0, 16) MONO30_PV(3, v0, 24)
  MONO30_PV(4, v1, 0) MONO30_PV(5, v1, 8) MONO30_PV(6, v1, 16) MONO30_PV(7, v1, 24)
#undef MONO30_PV
  sycl::group_barrier(sg);
}

struct SgWork {
  int m, kh, ta, tb, L;
  bool first;
};

template <int R>
inline SgWork sg_work(sycl::sub_group sg, const uint8_t* slm, int g) {
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  SgWork w{-1, 0, 0, 0, 0, false};
  const int lane = sg.get_local_linear_id();
  const sycl::int2 ab = lane < R
                            ? *reinterpret_cast<const sycl::int2*>(s0 + lane)
                            : sycl::int2(0, 0);
  const int lc = lane < R ? reinterpret_cast<const int*>(slm + H_LC)[lane] : 0;
  const bool in = lane < R && g >= ab[0] * NKV && g < ab[1] * NKV;
  const uint32_t mask = ballot16(sg, in);
  if (!mask) return w;
  w.m = sycl::ctz(mask);
  const int a = sycl::select_from_group(sg, ab[0], w.m);
  const int b = sycl::select_from_group(sg, ab[1], w.m);
  w.L = sycl::select_from_group(sg, lc, w.m);
  const int nm = b - a;
  const int off = g - a * NKV;
  w.kh = off / nm;
  const int j = off - w.kh * nm;
  const int ntm = (w.L + TILE - 1) / TILE;
  w.ta = j * ntm / nm;
  w.tb = (j + 1) * ntm / nm;
  w.first = j == 0;
  return w;
}

struct KvRegs {
  u32x32 k0, k1, v0, v1;
};

inline KvRegs load_tile(const Args& A, const int* bt, int kh, int L, int ti) {
  const int t0 = ti * TILE;
  const int page = t0 / A.bs, y = t0 - page * A.bs;
  const uint8_t* base = A.kv + (int64_t)bt[page] * A.kv_blk_stride +
                        (int64_t)kh * A.kv_head_stride;
  const int rows = sycl::min(A.bs, L - page * A.bs);
  const int pitch = (int)A.kv_tok_stride;
  KvRegs r;
  r.k0 = load_k(base, rows, pitch, 0, y);
  r.k1 = load_k(base, rows, pitch, 64, y);
  r.v0 = load_v(base, rows, pitch, HD, y);
  r.v1 = load_v(base, rows, pitch, HD + 64, y);
  return r;
}

template <int R>
inline void sg_attn(Item it, const Args& A, const SgWork& w, uint8_t* slm) {
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* os = reinterpret_cast<float*>(slm + A_OS) + s * (GQA * HD);
  uint32_t* pb = reinterpret_cast<uint32_t*>(slm + A_PB + s * 16 * TILE);
  if (w.m < 0) return;
  const int m = w.m, kh = w.kh, L = w.L;
  const int u = m * NKV + kh;
  const float scale2 = A.q_scale[0] * A.k_scale[0] * SM_SCALE * LOG2E;

  // q^T (B operand of QK): lanes 0..7 = 8 Q heads of this KV head, lanes 8..15 = 0
  u32x8 qb[4];
  if (lane < GQA) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(
        slm + A_QS + (m * NQ + kh * GQA + lane) * HD);
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int x = 0; x < 8; ++x) qb[k][x] = qp[k * 8 + x];
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) qb[k] = 0u;
  }

  Tile T;
  T.mrun = -INFINITY;
  T.lrun = 0.f;
#pragma unroll
  for (int c = 0; c < 8; ++c) T.O[c] = 0.f;

  if (w.first) {
    const uint8_t* kn = slm + A_KN + u * KV_TOKEN_BYTES;
    const uint32_t* kn32 = reinterpret_cast<const uint32_t*>(kn);
    KvRegs nw;
    nw.k0 = 0u;
    nw.k1 = 0u;
    nw.v0 = 0u;
    nw.v1 = 0u;
    if (lane < 8) {
      nw.k0[0] = kn32[lane];
      nw.k0[16] = kn32[8 + lane];
      nw.k1[0] = kn32[16 + lane];
      nw.k1[16] = kn32[24 + lane];
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      nw.v0[c * 8] = kn[HD + c * 16 + lane];
      nw.v1[c * 8] = kn[HD + 64 + c * 16 + lane];
    }
    const int64_t sl = reinterpret_cast<const int64_t*>(slm + H_SLOT)[m];
    if (sl >= 0) {
      uint8_t* dst = A.kv + (sl / A.bs) * A.kv_blk_stride +
                     (int64_t)kh * A.kv_head_stride +
                     (sl % A.bs) * A.kv_tok_stride + lane * 16;
      *reinterpret_cast<sycl::uint4*>(dst) =
          *reinterpret_cast<const sycl::uint4*>(kn + lane * 16);
    }
    tile_step(sg, lane, T, qb, nw.k0, nw.k1, nw.v0, nw.v1, 1, scale2, pb);
  }

  const int* bt = A.block_table + (size_t)m * A.bt_stride;
#pragma unroll 1
  for (int ti = w.ta; ti < w.tb; ++ti) {
    const KvRegs cur = load_tile(A, bt, kh, L, ti);
    tile_step(sg, lane, T, qb, cur.k0, cur.k1, cur.v0, cur.v1, L - ti * TILE,
              scale2, pb);
  }

  if (lane < GQA) {
    reinterpret_cast<sycl::float2*>(slm + A_ML)[lane * NSG + s] =
        sycl::float2(T.mrun, T.lrun);
  }
#pragma unroll
  for (int c = 0; c < 8; ++c)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      os[r * HD + c * 16 + lane] = T.O[c][r];
}

// Each sub-group s = 0..15 handles head h = s / 2 (0..7) and half = s % 2
// (dims 0..63 or 64..127); lane holds 4 contiguous dims d0 = half*64 + lane*4.
template <typename Out>
inline void write_out(const Args& A, const Out& out, sycl::sub_group sg,
                      int m, int kh, int h, int d0, const float (&o)[4],
                      float l) {
  const float sc = A.v_scale[0] / l;
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = o[i] * sc;
  out(sg, m, kh * GQA + h, d0, y);
}

inline void slm_combine(const uint8_t* slm, int a, int b, int h, int d0,
                        float& M, float& l, float (&o)[4]) {
  const float* os = reinterpret_cast<const float*>(slm + A_OS);
  const sycl::float4* mlv =
      reinterpret_cast<const sycl::float4*>(slm + A_ML) + h * (NSG / 2);
  sycl::float4 e[NSG / 2];
#pragma unroll
  for (int k = 0; k < NSG / 2; ++k) e[k] = mlv[k];
  sycl::float4 x[NSG];
#pragma unroll
  for (int q = 0; q < NSG; ++q) {
    x[q] = *reinterpret_cast<const sycl::float4*>(
        os + q * (GQA * HD) + h * HD + d0);
  }
  M = -INFINITY;
#pragma unroll
  for (int q = 0; q < NSG; ++q)
    if (q >= a && q < b) M = sycl::fmax(M, e[q / 2][(q % 2) * 2]);
  l = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = 0.f;
#pragma unroll
  for (int q = 0; q < NSG; ++q) {
    const float mv = e[q / 2][(q % 2) * 2], lv = e[q / 2][(q % 2) * 2 + 1];
    const float f =
        (q >= a && q < b && M != -INFINITY) ? sycl::exp2(mv - M) : 0.f;
    l += lv * f;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] += f * x[q][i];
  }
}

template <int R, typename Out>
inline void wg_combine(Item it, const Args& A, const Out& out, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  int* last = reinterpret_cast<int*>(slm + H_LAST);  // [MAX_UNITS]
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  const int g0 = wg * NSG, g1 = g0 + NSG;
  const int h = s / 2;
  const int d0 = (s & 1) * 64 + lane * 4;
  int r0, r1;
  rows_of<R>(sg, slm, g0, g1, r0, r1);
  if (r0 > r1) return;

  bool any_partial = false;
#pragma unroll 1
  for (int m = r0; m <= r1; ++m) {
    if (s0[m] == s0[m + 1]) continue;
    for (int kh = 0; kh < NKV; ++kh) {
      int ua, ub;
      unit_range(s0, m, kh, ua, ub);
      if (ub <= g0 || ua >= g1) continue;
      float M, l, o[4];
      slm_combine(slm, sycl::max(ua, g0) - g0, sycl::min(ub, g1) - g0, h, d0,
                  M, l, o);
      if (ua >= g0 && ub <= g1) {
        write_out(A, out, sg, m, kh, h, d0, o, l);
        continue;
      }
      any_partial = true;
      const int u = m * NKV + kh;
      const size_t p = (size_t)u * NWG + wg;
      float* dst = A.att_o + p * (GQA * HD) + h * HD + d0;
      *reinterpret_cast<sycl::float4*>(dst) =
          sycl::float4(o[0], o[1], o[2], o[3]);
      if ((s & 1) == 0 && lane == 0)
        *reinterpret_cast<sycl::float2*>(A.att_ml + (p * GQA + h) * 2) =
            sycl::float2(M, l);
    }
  }
  if (!any_partial) return;
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (lid < R * NKV) {
    const int u = lid;
    const int m = u / NKV, kh = u % NKV;
    int fl = 0;
    if (m >= r0 && m <= r1 && s0[m] != s0[m + 1]) {
      int ua, ub;
      unit_range(s0, m, kh, ua, ub);
      if (ua < g1 && ub > g0 && !(ua >= g0 && ub <= g1)) {
        const uint32_t nw = (uint32_t)((ub - 1) / NSG - ua / NSG + 1);
        uint32_t* c = A.rowcnt + u * 64;
        const uint32_t old =
            cnt_ref(*c).fetch_add(1u, sycl::memory_order::acq_rel);
        if (old == nw - 1) {
          cnt_ref(*c).store(0u);
          fl = 1;
        }
      }
    }
    last[u] = fl;
  }
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
#pragma unroll 1
  for (int m = r0; m <= r1; ++m) {
    if (s0[m] == s0[m + 1]) continue;
    for (int kh = 0; kh < NKV; ++kh) {
      const int u = m * NKV + kh;
      if (!last[u]) continue;
      int ua, ub;
      unit_range(s0, m, kh, ua, ub);
      const int w0 = ua / NSG, w1 = (ub - 1) / NSG;
      float M = -INFINITY, l = 0.f, o[4] = {};
#pragma unroll 1
      for (int wb = w0; wb <= w1; wb += 8) {
        sycl::float2 e[8];
        sycl::float4 xv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int w = sycl::min(wb + k, w1);
          const size_t p = (size_t)u * NWG + w;
          e[k] = *reinterpret_cast<const sycl::float2*>(A.att_ml +
                                                        (p * GQA + h) * 2);
          xv[k] = *reinterpret_cast<const sycl::float4*>(
              A.att_o + p * (GQA * HD) + h * HD + d0);
        }
        float Mn = M;
#pragma unroll
        for (int k = 0; k < 8; ++k)
          if (wb + k <= w1) Mn = sycl::fmax(Mn, e[k][0]);
        const float a = sycl::exp2(M - Mn);
        l *= a;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= a;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (wb + k > w1) continue;
          const float f = sycl::exp2(e[k][0] - Mn);
          l += e[k][1] * f;
#pragma unroll
          for (int i = 0; i < 4; ++i) o[i] += f * xv[k][i];
        }
        M = Mn;
      }
      write_out(A, out, sg, m, kh, h, d0, o, l);
    }
  }
}

template <int R, typename Out>
inline void attend(Item it, uint8_t* slm, const Args& A, const Out& out) {
  const int wg = it.get_group_linear_id();
  const int g = wg * NSG + it.get_sub_group().get_group_linear_id();
  const SgWork w = sg_work<R>(it.get_sub_group(), slm, g);
  q_rows<R>(it, A, slm);
  slm_barrier(it);
  sg_attn<R>(it, A, w, slm);
  sycl::group_barrier(it.get_group());
  wg_combine<R>(it, A, out, slm);
}

}  // namespace mono_attn_30b
