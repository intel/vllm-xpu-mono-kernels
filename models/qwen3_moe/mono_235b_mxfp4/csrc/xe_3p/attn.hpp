// SPDX-License-Identifier: Apache-2.0
//
// Decode attention of the Qwen3-235B MXFP4 TP4 mono layer (Xe3p / CRI):
// fp8 DPAS on the cache bytes as they are, all 16 query heads of the rank
// (one KV head) per unit.
//
//   QK  S^T [32 tokens][16 heads] = K [tokens][128] x q^T [128][16 heads]
//       A = K, a 2D block load of the cache rows (no conversion)
//       B = q^T: lane = head, the head's fp8 q row (SLM)
//       -> lane = head: the softmax runs inside the lane (no reductions)
//   PV  O [16 heads][128] += P [heads][32 tokens] x V [tokens][128]
//       A = P: e4m3 of the probabilities (as stock), transposed through SLM
//       B = V, a 2D block load with the VNNI transform (no conversion)
//
// Work split: the cached tokens of all rows in tiles of 32; every row gets a
// number of sub-groups in proportion to its tiles (each sub-group one row, a
// contiguous tile range); the sub-groups of one row inside a work-group are
// merged in SLM, so a row has one partial per work-group. The merge stage
// adds the new token and the partials of the row's work-groups.
//
// Numerics follow the full-fp8 paged decode (q, K, V, P in e4m3, fp32
// accumulation, P summed before its rounding); the new token is merged in
// fp32 (stock reads it from the cache as one more token).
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

namespace mono_attn {

constexpr int NWG = 32, WGS = 256, NSG = 16, SGS = 16;
constexpr int NSG_ALL = NWG * NSG;  // 512
constexpr int NQ = 16, HD = 128;
constexpr int ATT = NQ * HD;       // 2048
constexpr int K_ROW = ATT;         // first k row of qkv
constexpr int V_ROW = K_ROW + HD;  // first v row of qkv
constexpr int QKV_N = V_ROW + HD;  // 2304
constexpr int MAXR = 16;
constexpr int TILE = 32;  // tokens a tile (fp8 DPAS depth)
constexpr int KV_TOKEN_BYTES = 2 * HD;
constexpr float EPS = 1e-6f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float SM_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float FP8_MAX = 448.0f;

struct Args {
  const float* qkv;  // [rows][2304] (BF16-rounded GEMM output)
  const uint16_t *q_norm_w, *k_norm_w;  // [128] BF16
  const uint16_t* cos_sin;              // [max_pos][128] BF16
  const int64_t* pos;                   // [rows]
  const int* block_table;               // [rows][bt_stride]
  const int* seq_lens;                  // [rows] cached + 1 (0: padding)
  const int64_t* slot;                  // [rows] (< 0: padding)
  uint8_t* kv;                          // fp8, K | V a token (256 B)
  int64_t kv_blk_stride;                // bytes a block
  const float *q_scale, *k_scale, *v_scale;
  float* att_ml;    // [MAXR * NWG][16][2]
  float* att_o;     // [MAXR * NWG][16][128]
  uint32_t* rowcnt; // [MAXR * 64] zeroed: a counter a row (256 B apart)
  int bt_stride;
  int bs;  // tokens a block (multiple of 32)
};

// SLM (bytes)
// header: the split tables (in SLM: register arrays indexed at run time go
// to private memory)
constexpr int H_S0 = 0, H_LC = 128, H_POS = 192, H_SLOT = 320, H_LAST = 448;
// int[17]: first sub-group of a row (s0[R] = total); int[16] cached tokens;
// i64[16] position, slot; int[16] last-arriver flags
constexpr int SLM_HDR = 512;
constexpr int A_QS = SLM_HDR;                       // fp8 q [MAXR][16][128]
constexpr int A_KN = A_QS + MAXR * NQ * HD;         // new K | V [MAXR][256]
constexpr int A_PB = A_KN + MAXR * KV_TOKEN_BYTES;  // [16 SG][16][32] fp8 P
constexpr int A_ML = A_PB + NSG * NQ * TILE;        // [16 SG][16][2] float
constexpr int A_OS = A_ML + NSG * NQ * 2 * 4;       // [16 SG][16][128] float
constexpr int SLM_BYTES = A_OS + NSG * ATT * 4;
static_assert(SLM_BYTES <= 216 * 1024);

using Item = sycl::nd_item<3>;
// a barrier that only orders SLM (group_barrier also fences global memory: it
// waits for the work-group's in-flight global loads)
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

inline float bfu(uint16_t u) {
  return sycl::bit_cast<float>((uint32_t)u << 16);
}
inline uint16_t tobf(float f) { return sycl::bit_cast<uint16_t>(bf16(f)); }
inline float rbf(float f) { return bfu(tobf(f)); }
inline float e4m3_val(uint32_t b) {  // e4m3fn -> float, exact
  const uint16_t h = (uint16_t)(((b & 0x80u) << 8) | ((b & 0x7fu) << 7));
  return (float)sycl::bit_cast<half>(h) * 256.f;
}
inline uint32_t e4m3_code(float x) {  // RNE, saturating at 448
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
// e4m3 codes of 8 values a lane by the hardware: float -> half -> fcvt
// (RNE), saturating at 448; element i in byte i % 4 of word i / 4.
// Vectors are SoA in registers (element e of the 16 lanes in 32 B / 16 B).
typedef uint16_t u16x8 __attribute__((ext_vector_type(8)));
typedef uint8_t u8x8 __attribute__((ext_vector_type(8)));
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
// e4m3 of p in [0, 1] (RNE), branch-free
inline uint32_t e4m3_prob(float p) {
  const uint32_t u = sycl::bit_cast<uint32_t>(p);
  const uint32_t r = u + 0x7ffffu + ((u >> 20) & 1u);
  const uint32_t nrm = (r >> 20) - (120u << 3);
  const uint32_t sub = (uint32_t)sycl::rint(p * 512.f);
  return p < 0x1p-6f ? sub : nrm;
}

// ----------------------------------------------------------------------------
// matrix engine and block loads (vISA)
// D [8][16] += A [8 rows][32 fp8] x B [32 fp8][16]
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
// K rows: 32 tokens x 64 bytes (two 32-byte blocks): per lane 32 dwords,
// block b at dword 16 b, rows 8 i .. 8 i + 7 at dwords 16 b + 4 i (A layout)
inline u32x32 load_k(const uint8_t* base, int rows, int x, int y) {
  u32x32 r;
#ifdef __SYCL_DEVICE_ONLY__
  int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      (long)base, KV_TOKEN_BYTES - 1, rows - 1, KV_TOKEN_BYTES - 1, x, y, 32,
      32, 2);
  asm volatile(
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d8.2x32x32nn flat[%1+(0,0)]"
      : "=rw"(r)
      : "rw.u"(pl));
#endif
  return r;
}
// V: 32 tokens x 64 bytes as four 16-column blocks, VNNI: per lane 32
// dwords, block b (columns 16 b ..) at dword 8 b = the B operand
inline u32x32 load_v(const uint8_t* base, int rows, int x, int y) {
  u32x32 r;
#ifdef __SYCL_DEVICE_ONLY__
  int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      (long)base, KV_TOKEN_BYTES - 1, rows - 1, KV_TOKEN_BYTES - 1, x, y, 16,
      32, 4);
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

// ----------------------------------------------------------------------------
// per-head RMSNorm + NeoX RoPE (fused_qk_norm_rope); lanes hold dims
// lane*8 .. +8; one BF16 rounding at the end
inline void norm_rope_head(
    sycl::sub_group sg,
    int lane,
    const float* x_src,
    const uint16_t* w,
    const uint16_t* cs,
    float (&o)[8]) {
  float x[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] = x_src[lane * 8 + i];
    ss += x[i] * x[i];
  }
  ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
  const float rs = sycl::rsqrt(ss / (float)HD + EPS);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane * 8 + i;
    const float y = x[i] * rs * bfu(w[d]);
    const float py = sycl::permute_group_by_xor(sg, y, 8);  // dim d ^ 64
    const int dd = d & 63;
    const float c = bfu(cs[dd]), s = bfu(cs[64 + dd]);
    o[i] = rbf(lane < 8 ? y * c - py * s : y * c + py * s);
  }
}

using cnt_ref = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

// ----------------------------------------------------------------------------
// work split: every row gets >= 1 sub-group (the first one also takes the
// new token), the rest in proportion to the row's 32-token tiles; padding
// rows (seq_len 0) get none and no output. Sub-group 0 computes it
// lane-parallel (lane = row) into the SLM header.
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
    const float f = tt > 0 ? (float)(NSG_ALL - R) / (float)tt : 0.f;
    const int n = row ? sycl::clamp((int)((float)nt * f), 1, sycl::max(nt, 1))
                      : 0;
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
// rows [r0, r1] of the sub-groups g0 .. g1 - 1 (r1 < r0: none):
// lane = row, one SLM load each, a ballot
template <int R>
inline void rows_of(sycl::sub_group sg, const uint8_t* slm, int g0, int g1,
                    int& r0, int& r1) {
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  const int m = sg.get_local_linear_id();
  const sycl::int2 ab = m < R ? *reinterpret_cast<const sycl::int2*>(s0 + m)
                              : sycl::int2(0, 0);
  const bool in = m < R && ab[0] < g1 && ab[1] > g0;
  const uint32_t mask =
      ballot16(sg, in);
  r0 = mask ? sycl::ctz(mask) : R;
  r1 = mask ? 31 - sycl::clz(mask) : -1;
}

// q (fp8 codes) of the rows of this WG and the new token's K | V codes to
// SLM: jobs (row, 0..15 = q head, 16 = k / v) spread over the sub-groups,
// up to three a sub-group with all their loads issued first
template <int R>
inline void q_rows(Item it, const Args& A, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  constexpr int NJ = NQ + 1, U = 3;
  int r0, r1;
  rows_of<R>(sg, slm, wg * NSG, wg * NSG + NSG, r0, r1);
  const int jobs = (r1 - r0 + 1) * NJ;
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
#pragma unroll 1
  for (int jb = s; jb < jobs; jb += U * NSG) {
    float x[U][8], v[U][8], c[U][8], sn[U][8];
    int mm[U], wh[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int j = sycl::min(jb + u * NSG, jobs - 1);
      mm[u] = r0 + j / NJ;
      wh[u] = j % NJ;
      const float* row = A.qkv + (size_t)mm[u] * QKV_N;
      const float* src = row + (wh[u] < NQ ? wh[u] * HD : K_ROW) + lane * 8;
      const sycl::float4 x0 = reinterpret_cast<const sycl::float4*>(src)[0];
      const sycl::float4 x1 = reinterpret_cast<const sycl::float4*>(src)[1];
      sycl::float4 v0(0.f), v1(0.f);
      if (wh[u] == NQ) {
        v0 = reinterpret_cast<const sycl::float4*>(row + V_ROW + lane * 8)[0];
        v1 = reinterpret_cast<const sycl::float4*>(row + V_ROW + lane * 8)[1];
      }
      // rope table: dims (lane * 8 + i) & 63, cos then sin
      const uint16_t* cs = A.cos_sin + hpos[mm[u]] * HD + (lane & 7) * 8;
      const sycl::vec<uint16_t, 8> cc =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(cs);
      const sycl::vec<uint16_t, 8> ss =
          *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(cs + 64);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[u][i] = x0[i];
        x[u][4 + i] = x1[i];
        v[u][i] = v0[i];
        v[u][4 + i] = v1[i];
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[u][i] = bfu(cc[i]);
        sn[u][i] = bfu(ss[i]);
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (jb + u * NSG >= jobs) break;  // uniform over the sub-group
      const bool isk = wh[u] == NQ;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ss += x[u][i] * x[u][i];
      ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
      const float rs = sycl::rsqrt(ss / (float)HD + EPS);
      const float inv = isk ? inv_ks : inv_qs;
      float o[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float y = x[u][i] * rs * (isk ? wk[i] : wq[i]);
        const float py = sycl::permute_group_by_xor(sg, y, 8);  // dim ^ 64
        o[i] = rbf(lane < 8 ? y * c[u][i] - py * sn[u][i]
                            : y * c[u][i] + py * sn[u][i]);
      }
      uint32_t lo, hi;
      e4m3x8_hw(o, inv, lo, hi);
      uint8_t* dst = isk ? slm + A_KN + mm[u] * KV_TOKEN_BYTES
                         : slm + A_QS + (mm[u] * NQ + wh[u]) * HD;
      *reinterpret_cast<sycl::uint2*>(dst + lane * 8) = sycl::uint2(lo, hi);
      if (isk) {
        uint32_t vlo, vhi;
        e4m3x8_hw(v[u], inv_vs, vlo, vhi);
        *reinterpret_cast<sycl::uint2*>(dst + HD + lane * 8) =
            sycl::uint2(vlo, vhi);
      }
    }
  }
}

// one 32-token tile: online softmax (lane = head) and O += P V
struct Tile {
  f32x8 O[2][8];  // [heads / 8][dims / 16]: row = head, lane = dim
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
    int nvalid,  // valid tokens of the tile (from its start)
    float scale2,
    uint32_t* pb) {
  f32x8 S[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) S[i] = 0.f;
#define MONO_QK(I)                               \
  dpas_hf8(S[I], sub4<4 * I>(k0), qb[0]);        \
  dpas_hf8(S[I], sub4<16 + 4 * I>(k0), qb[1]);   \
  dpas_hf8(S[I], sub4<4 * I>(k1), qb[2]);        \
  dpas_hf8(S[I], sub4<16 + 4 * I>(k1), qb[3]);
  MONO_QK(0) MONO_QK(1) MONO_QK(2) MONO_QK(3)
#undef MONO_QK
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      S[i][r] = (i * 8 + r < nvalid) ? S[i][r] * scale2 : -INFINITY;
      mx = sycl::fmax(mx, S[i][r]);
    }
  const float mnew = sycl::fmax(T.mrun, mx);
  const float alpha = sycl::exp2(T.mrun - mnew);  // 0 on the first tile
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
  // P (lane = head, 32 tokens) -> A layout through SLM
#pragma unroll
  for (int w = 0; w < 8; ++w)
    pb[lane * 8 + w] = pw[w];
  sycl::group_barrier(sg);
  u32x4 pa[2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
      pa[h][jj] = pb[h * 64 + jj * 16 + lane];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float a = sycl::select_from_group(sg, alpha, h * 8 + r);
#pragma unroll
      for (int c = 0; c < 8; ++c)
        T.O[h][c][r] *= a;
    }
#define MONO_PV(C, V, OFF)                     \
  dpas_hf8(T.O[0][C], pa[0], sub8<OFF>(V));    \
  dpas_hf8(T.O[1][C], pa[1], sub8<OFF>(V));
  MONO_PV(0, v0, 0) MONO_PV(1, v0, 8) MONO_PV(2, v0, 16) MONO_PV(3, v0, 24)
  MONO_PV(4, v1, 0) MONO_PV(5, v1, 8) MONO_PV(6, v1, 16) MONO_PV(7, v1, 24)
#undef MONO_PV
  sycl::group_barrier(sg);
}

// a sub-group's work: row m (-1: none), tiles [ta, tb), first of its row
struct SgWork {
  int m, ta, tb, L;
  bool first;
};
template <int R>
inline SgWork sg_work(sycl::sub_group sg, const uint8_t* slm, int g) {
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  SgWork w{-1, 0, 0, 0, false};
  const int lane = sg.get_local_linear_id();
  const sycl::int2 ab = lane < R
                            ? *reinterpret_cast<const sycl::int2*>(s0 + lane)
                            : sycl::int2(0, 0);
  const int lc = lane < R ? reinterpret_cast<const int*>(slm + H_LC)[lane] : 0;
  const bool in = lane < R && g >= ab[0] && g < ab[1];
  const uint32_t mask =
      ballot16(sg, in);
  if (!mask) return w;
  w.m = sycl::ctz(mask);
  const int a = sycl::select_from_group(sg, ab[0], w.m);
  const int b = sycl::select_from_group(sg, ab[1], w.m);
  w.L = sycl::select_from_group(sg, lc, w.m);
  const int n = b - a, j = g - a;
  const int ntm = (w.L + TILE - 1) / TILE;
  w.ta = j * ntm / n;  // the first range is the shortest (floor)
  w.tb = (j + 1) * ntm / n;
  w.first = j == 0;
  return w;
}
struct KvRegs {
  u32x32 k0, k1, v0, v1;
};
inline KvRegs load_tile(const Args& A, const int* bt, int L, int ti) {
  const int t0 = ti * TILE;
  const int page = t0 / A.bs, y = t0 - page * A.bs;
  const uint8_t* base = A.kv + (int64_t)bt[page] * A.kv_blk_stride;
  const int rows = sycl::min(A.bs, L - page * A.bs);  // valid rows
  KvRegs r;
  r.k0 = load_k(base, rows, 0, y);
  r.k1 = load_k(base, rows, 64, y);
  r.v0 = load_v(base, rows, HD, y);
  r.v1 = load_v(base, rows, HD + 64, y);
  return r;
}

// one sub-group: its tile range of one row (+ the new token if it is the
// row's first) -> (max, sum, O) of 16 heads in SLM
template <int R>
inline void sg_attn(Item it, const Args& A, const SgWork& w, uint8_t* slm) {
  const int wg = it.get_group_linear_id();
  auto sg = it.get_sub_group();
  const int s = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  float* os = reinterpret_cast<float*>(slm + A_OS) + s * ATT;
  uint32_t* pb = reinterpret_cast<uint32_t*>(slm + A_PB + s * NQ * TILE);
  const int g = wg * NSG + s;
  if (w.m < 0) return;
  const int m = w.m, L = w.L;
  const float scale2 = A.q_scale[0] * A.k_scale[0] * SM_SCALE * LOG2E;

  // q^T (B operand of QK): lane = head, its 128 fp8 codes
  u32x8 qb[4];
  {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(
        slm + A_QS + (m * NQ + lane) * HD);
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int x = 0; x < 8; ++x)
        qb[k][x] = qp[k * 8 + x];
  }
  Tile T;
  T.mrun = -INFINITY;
  T.lrun = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int c = 0; c < 8; ++c)
      T.O[h][c] = 0.f;
  if (w.first) {
    // the new token as a tile of one token in the K / V register layouts:
    // K as A (row 0, lanes 0..7: dword sl * 8 + lane of the K row),
    // V as B (VNNI: token 0 = byte 0 of dword 0, lane = dim)
    const uint8_t* kn = slm + A_KN + m * KV_TOKEN_BYTES;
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
    if (sl >= 0) {  // its row to the cache (16 B a lane)
      uint8_t* dst = A.kv + (sl / A.bs) * A.kv_blk_stride +
                     (sl % A.bs) * KV_TOKEN_BYTES + lane * 16;
      *reinterpret_cast<sycl::uint4*>(dst) =
          *reinterpret_cast<const sycl::uint4*>(kn + lane * 16);
    }
    tile_step(sg, lane, T, qb, nw.k0, nw.k1, nw.v0, nw.v1, 1, scale2, pb);
  }
  // one tile in flight a sub-group: 512 sub-groups x 8 KB keep the memory
  // busy; loading the next tile early (or the first one before the q
  // phase) only queued the latency-bound loads behind it (measured slower)
  const int* bt = A.block_table + (size_t)m * A.bt_stride;
#pragma unroll 1
  for (int ti = w.ta; ti < w.tb; ++ti) {
    const KvRegs cur = load_tile(A, bt, L, ti);
    tile_step(sg, lane, T, qb, cur.k0, cur.k1, cur.v0, cur.v1, L - ti * TILE,
              scale2, pb);
  }
  // (max, sum) of head `lane`: staged [head][sub-group]
  reinterpret_cast<sycl::float2*>(slm + A_ML)[lane * NSG + s] =
      sycl::float2(T.mrun, T.lrun);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        os[(h * 8 + r) * HD + c * 16 + lane] = T.O[h][c][r];
}

// An item of the combine / merge holds (head h = its sub-group, dims
// d0 .. d0 + 4 and d0 + 64 .. d0 + 68), d0 = 4 * lane: lane-contiguous 16 B
// accesses. The output y = O / l * v_scale goes to a writer, called by every
// item of the WG: out(sg, m, h, d0, y).
template <typename Out>
inline void write_out(const Args& A, const Out& out, sycl::sub_group sg,
                      int m, int h, int d0, const float (&o)[8], float l) {
  const float sc = A.v_scale[0] / l;
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    y[i] = o[i] * sc;
  out(sg, m, h, d0, y);
}

// the WG's sub-groups of row m (SLM) -> (M, l, o) of item (h, d0)
inline void slm_combine(const uint8_t* slm, int a, int b, int h, int d0,
                        float& M, float& l, float (&o)[8]) {
  const float* os = reinterpret_cast<const float*>(slm + A_OS);
  // all loads first (distinct registers), then the math; sub-groups out of
  // [a, b) get weight 0
  const sycl::float4* mlv =
      reinterpret_cast<const sycl::float4*>(slm + A_ML) + h * (NSG / 2);
  sycl::float4 e[NSG / 2];
#pragma unroll
  for (int k = 0; k < NSG / 2; ++k)
    e[k] = mlv[k];
  sycl::float4 x0[NSG], x1[NSG];
#pragma unroll
  for (int q = 0; q < NSG; ++q) {
    const float* src = os + q * ATT + h * HD + d0;
    x0[q] = *reinterpret_cast<const sycl::float4*>(src);
    x1[q] = *reinterpret_cast<const sycl::float4*>(src + 64);
  }
  M = -INFINITY;
#pragma unroll
  for (int q = 0; q < NSG; ++q)
    if (q >= a && q < b) M = sycl::fmax(M, e[q / 2][(q % 2) * 2]);
  l = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    o[i] = 0.f;
#pragma unroll
  for (int q = 0; q < NSG; ++q) {
    const float mv = e[q / 2][(q % 2) * 2], lv = e[q / 2][(q % 2) * 2 + 1];
    const float f =
        (q >= a && q < b && M != -INFINITY) ? sycl::exp2(mv - M) : 0.f;
    l += lv * f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o[i] += f * x0[q][i];
      o[4 + i] += f * x1[q][i];
    }
  }
}

// The WG's sub-groups of a row -> the output (row inside the WG) or a
// partial (row, WG); the last WG to write a partial of a row (counter, 256 B
// apart a row) adds the row's partials. Tried: a ticket before the combine
// so the last WG keeps its own partial in registers (+0.5 us: its spin and
// the extra counter traffic delayed the other WGs).
template <int R, typename Out>
inline void wg_combine(Item it, const Args& A, const Out& out, uint8_t* slm) {
  const int wg = it.get_group_linear_id(), lid = it.get_local_linear_id();
  int* last = reinterpret_cast<int*>(slm + H_LAST);  // [R]
  const int* s0 = reinterpret_cast<const int*>(slm + H_S0);
  const int g0 = wg * NSG, g1 = g0 + NSG;
  const int h = lid / 16, d0 = (lid % 16) * 4;
  int r0, r1;
  rows_of<R>(it.get_sub_group(), slm, g0, g1, r0, r1);
  auto whole = [&](int m) { return s0[m] >= g0 && s0[m + 1] <= g1; };
  bool any_partial = false;
#pragma unroll 1
  for (int m = r0; m <= r1; ++m) {
    if (s0[m] == s0[m + 1]) continue;  // padding row: no output
    float M, l, o[8];
    slm_combine(slm, sycl::max(s0[m], g0) - g0, sycl::min(s0[m + 1], g1) - g0,
                h, d0, M, l, o);
    if (whole(m)) {
      write_out(A, out, it.get_sub_group(), m, h, d0, o, l);
      continue;
    }
    any_partial = true;
    const size_t p = (size_t)m * NWG + wg;
    float* dst = A.att_o + p * ATT + h * HD + d0;
    *reinterpret_cast<sycl::float4*>(dst) = sycl::float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<sycl::float4*>(dst + 64) =
        sycl::float4(o[4], o[5], o[6], o[7]);
    if ((lid % 16) == 0)
      *reinterpret_cast<sycl::float2*>(A.att_ml + (p * NQ + h) * 2) =
          sycl::float2(M, l);
  }
  if (!any_partial) return;  // uniform over the WG
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (lid < R) {
    const int m = lid;
    int fl = 0;
    if (m >= r0 && m <= r1 && !whole(m)) {
      const uint32_t nw = (uint32_t)((s0[m + 1] - 1) / NSG - s0[m] / NSG + 1);
      uint32_t* c = A.rowcnt + m * 64;
      const uint32_t old =
          cnt_ref(*c).fetch_add(1u, sycl::memory_order::acq_rel);
      if (old == nw - 1) {
        cnt_ref(*c).store(0u);
        fl = 1;
      }
    }
    last[m] = fl;
  }
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
#pragma unroll 1
  for (int m = r0; m <= r1; ++m) {
    if (!last[m]) continue;
    const int w0 = s0[m] / NSG, w1 = (s0[m + 1] - 1) / NSG;
    float M = -INFINITY, l = 0.f, o[8] = {};
    // groups of 8 partials, all loads of a group issued together
#pragma unroll 1
    for (int wb = w0; wb <= w1; wb += 8) {
      sycl::float2 e[8];
      sycl::float4 x0[8], x1[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (wb + k <= w1) {
          const int w = wb + k;
          const size_t p = (size_t)m * NWG + w;
          e[k] = *reinterpret_cast<const sycl::float2*>(A.att_ml +
                                                       (p * NQ + h) * 2);
          const float* src = A.att_o + p * ATT + h * HD + d0;
          x0[k] = *reinterpret_cast<const sycl::float4*>(src);
          x1[k] = *reinterpret_cast<const sycl::float4*>(src + 64);
        }
      }
      float Mn = M;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if (wb + k <= w1) Mn = sycl::fmax(Mn, e[k][0]);
      const float a = sycl::exp2(M - Mn);
      l *= a;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        o[i] *= a;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (wb + k > w1) continue;
        const float f = sycl::exp2(e[k][0] - Mn);
        l += e[k][1] * f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i] += f * x0[k][i];
          o[4 + i] += f * x1[k][i];
        }
      }
      M = Mn;
    }
    write_out(A, out, it.get_sub_group(), m, h, d0, o, l);
  }
}

// Everything after the split table (in SLM): q, the tiles, the combine and
// the output. `slm` is the attention's SLM area (SLM_BYTES).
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

}  // namespace mono_attn
