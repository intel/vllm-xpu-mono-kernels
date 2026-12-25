// SPDX-License-Identifier: Apache-2.0
//
// Shapes, arguments and device-state layout of the Qwen3-30B-A3B MXFP8 TP1
// mono decode layer (Xe3p / CRI). Host and device; no SYCL-TLA dependency.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace mono_q3moe_30b {

// Geometry: 32 work-groups x 256 work-items (16 SIMD16 sub-groups, 512 GRF),
// one resident work-group per Xe core on CRI.
constexpr int NWG = 32, WGS = 256, NSG = 16, SGS = 16;

// Qwen3-30B-A3B (TP=1)
constexpr int HID = 2048;
constexpr int NQ = 32, NKV = 4, GQA = NQ / NKV, HD = 128;  // 8 Q heads / KV head
constexpr int K_ROW = NQ * HD;               // 4096: first K row of qkv
constexpr int V_ROW = K_ROW + NKV * HD;      // 4608: first V row of qkv
constexpr int QKV_N = V_ROW + NKV * HD;      // 5120
constexpr int ATT = NQ * HD;                 // 4096: o_proj K
constexpr int NE = 128, TOPK = 8, INTER = 768, W13N = 2 * INTER;  // 1536
constexpr int MAXR = 16, MAXPAIRS = MAXR * TOPK;                  // 128
constexpr float EPS = 1e-6f;
constexpr int COLS_PER_WG = HID / NWG;       // 64 output columns (o_proj, w2)
constexpr int KV_TOKEN_BYTES = 2 * HD;       // 256 B per (token, kv_head): K|V
constexpr int MAX_UNITS = MAXR * NKV;        // 64 (row, kv_head) units
constexpr int MAX_CHUNKS = MAX_UNITS * NWG;  // 2048 attention partials
// MXFP8 A scale surfaces: rows of an expert padded to 4 (greedy::padded_rows),
// MN-major per expert.
constexpr int SC_ROWS = MAXPAIRS + 3 * NE;   // 512
static_assert(COLS_PER_WG * NWG == HID);
static_assert(GQA * NKV == NQ);
constexpr int SLM_BYTES = 216 * 1024;        // CRI has 384 KB SLM / Xe core

constexpr int padded_rows(int r) { return (r + 3) & ~3; }

// Device state: stage hand-off counters (256 B apart = CRI cache line), call
// epoch, and per-(row, kv_head) attention last-arriver counters.
enum {
  C_S0 = 0,  // S0 MXFP8 x written
  C_QKV,     // qkv rows written
  C_MRG,     // attention output (o_proj MXFP8 A) written
  C_O,       // o_proj, residual, router partials done
  C_RT,      // routing of every row written (S5a)
  C_X,       // expert table rows of MXFP8 x2 written (S5b)
  C_ACT,     // w13 + SiLU-mul + MXFP8 activations written
  C_W2,      // w2 outputs written
  NCNT
};
constexpr int CSTRIDE = 64;  // 64 u32 = 256 B (CRI cache line)
constexpr int EPOCH = NCNT * CSTRIDE;
constexpr int ROWCNT = EPOCH + 64;
constexpr int CNT_WORDS = ROWCNT + MAX_UNITS * CSTRIDE;
enum { H_FAILED = 0, H_TIMEOUTS, H_WORDS = 8 };

struct Ptrs {
  const uint16_t *hs_in, *res_in;           // [rows][2048] BF16
  uint16_t *hid_out, *res_out;              // [rows][2048] BF16
  const int64_t* pos;                       // [rows]
  const int* block_table;                   // [rows][bt_stride]
  int bt_stride;
  const int* seq_lens;                      // [rows] cached + 1 (0: padding)
  const int64_t* slot;                      // [rows] (< 0: padding)
  const uint16_t *in_norm_w, *post_norm_w;  // [2048] BF16
  const void* qkv_wp;                       // prepacked MXFP8 [1, 2048, 5120]
  const uint8_t* qkv_s;                     // [64, 5120] e8m0 (N-major)
  const uint16_t *q_norm_w, *k_norm_w;      // [128] BF16
  const uint16_t* cos_sin;                  // [max_pos][128] BF16
  uint8_t* kv;                              // fp8 K|V (256 B per token,head)
  int64_t kv_blk_stride;                    // bytes per block
  int64_t kv_head_stride;                   // bytes between kv heads
  int64_t kv_tok_stride;                    // bytes between tokens in a block
  int bs;                                   // tokens per block (multiple of 32)
  const float *q_scale, *k_scale, *v_scale; // f32 [1]
  const void* o_wp;                         // prepacked MXFP8 [1, 4096, 2048]
  const uint8_t* o_s;                       // [128, 2048] e8m0 (N-major)
  const uint16_t* router_w;                 // [128][2048] BF16
  const void* w13;                          // prepacked MXFP8 [128, 2048, 1536]
  const uint8_t* w13_s;                     // [128, 64, 1536] e8m0 (N-major)
  const void* w2;                           // prepacked MXFP8 [128, 768, 2048]
  const uint8_t* w2_s;                      // [128, 24, 2048] e8m0 (N-major)
  int debug;  // MONO_Q3MOE_30B_DEBUG: bits 8..11 = stop k for stage timing
};

struct Scratch {
  uint32_t* cnt;      // CNT_WORDS
  uint8_t* s0_q;      // [MAXR][2048] MXFP8 x (qkv_proj A)
  uint8_t* s0_s;      // [64][MAXR] e8m0 (pitch padded_rows(R))
  uint16_t* qkv;      // [MAXR][5120] BF16 qkv_proj output
  int* rt_e;          // [MAXPAIRS] routed expert ids (-1: padding)
  float* rt_w;        // [MAXPAIRS] routed expert weights
  float* rt_rs;       // [MAXR] post-attention RMSNorm scale
  float* att_ml;      // [MAX_CHUNKS][8][2]: attention partials (unit, WG)
  float* att_o;       // [MAX_CHUNKS][8][128]
  uint8_t* ao_q;      // [MAXR][4096] MXFP8 attention output (o_proj A)
  uint8_t* ao_s;      // [128][MAXR] e8m0 (pitch padded_rows(R))
  uint16_t* o_out;    // [MAXR][2048] BF16 o_proj output
  float* part_ss;     // [NWG][MAXR]
  float* part_rt;     // [NWG][MAXR][128]
  uint8_t* x_q;       // [MAXPAIRS][2048] MXFP8 x2 grouped by expert
  uint8_t* x_s;       // [SC_ROWS][64] e8m0
  uint16_t* g13;      // [MAXPAIRS][1536] BF16 w13 output
  uint8_t* a_q;       // [MAXPAIRS][768] MXFP8 SiLU-mul activation
  uint8_t* a_s;       // [SC_ROWS][24] e8m0
  uint16_t* y2;       // [MAXPAIRS][2048] BF16 w2 output
};

inline size_t align256(size_t b) { return (b + 255) & ~size_t(255); }
#define MONO_Q3MOE_30B_SCRATCH(X)                \
  X(cnt, uint32_t, (size_t)CNT_WORDS)            \
  X(s0_q, uint8_t, (size_t)MAXR * HID)           \
  X(s0_s, uint8_t, (size_t)(HID / 32) * MAXR)    \
  X(qkv, uint16_t, (size_t)MAXR * QKV_N)         \
  X(rt_e, int, (size_t)MAXPAIRS)                 \
  X(rt_w, float, (size_t)MAXPAIRS)               \
  X(rt_rs, float, (size_t)MAXR)                  \
  X(att_ml, float, (size_t)MAX_CHUNKS * GQA * 2) \
  X(att_o, float, (size_t)MAX_CHUNKS * GQA * HD) \
  X(ao_q, uint8_t, (size_t)MAXR * ATT)           \
  X(ao_s, uint8_t, (size_t)(ATT / 32) * MAXR)    \
  X(o_out, uint16_t, (size_t)MAXR * HID)         \
  X(part_ss, float, (size_t)NWG * MAXR)          \
  X(part_rt, float, (size_t)NWG * MAXR * NE)     \
  X(x_q, uint8_t, (size_t)MAXPAIRS * HID)        \
  X(x_s, uint8_t, (size_t)SC_ROWS * (HID / 32))  \
  X(g13, uint16_t, (size_t)MAXPAIRS * W13N)      \
  X(a_q, uint8_t, (size_t)MAXPAIRS * INTER)      \
  X(a_s, uint8_t, (size_t)SC_ROWS * (INTER / 32)) \
  X(y2, uint16_t, (size_t)MAXPAIRS * HID)

inline size_t scratch_bytes() {
  size_t n = 0;
#define MONO_ADD(name, T, cnt) n += align256((cnt) * sizeof(T));
  MONO_Q3MOE_30B_SCRATCH(MONO_ADD)
#undef MONO_ADD
  return n;
}

inline Scratch scratch_carve(void* base) {
  Scratch S{};
  uint8_t* p = static_cast<uint8_t*>(base);
#define MONO_TAKE(name, T, cnt)        \
  S.name = reinterpret_cast<T*>(p);    \
  p += align256((cnt) * sizeof(T));
  MONO_Q3MOE_30B_SCRATCH(MONO_TAKE)
#undef MONO_TAKE
  return S;
}

template <int R>
void launch(sycl::queue& q, const Ptrs& P, const Scratch& S);

}  // namespace mono_q3moe_30b
