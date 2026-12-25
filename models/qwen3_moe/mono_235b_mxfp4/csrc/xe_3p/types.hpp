// SPDX-License-Identifier: Apache-2.0
//
// Shapes, arguments and device-state layout of the Qwen3-235B MXFP4 TP4 mono
// decode layer (Xe3p / CRI). Host and device; no SYCL-TLA dependency.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace mono_q3moe {

// geometry: one work-group of 256 work-items (16 sub-groups, 512 GRF) per Xe
// core, all 32 resident (the MXFP4 tiles of the grouped GEMM run on it)
constexpr int NWG = 32, WGS = 256, NSG = 16, SGS = 16;
// model (per rank, TP4)
constexpr int HID = 4096, NQ = 16, HD = 128;
constexpr int K_ROW = NQ * HD;     // 2048: first k row of qkv
constexpr int V_ROW = K_ROW + HD;  // 2176: first v row of qkv
constexpr int QKV_N = V_ROW + HD;  // 2304
constexpr int ATT = NQ * HD;       // 2048: o_proj input
constexpr int NE = 128, TOPK = 8, INTER = 384, W13N = 2 * INTER;
constexpr int MAXR = 16, MAXPAIRS = MAXR * TOPK;
constexpr int TPMAX = 4;
constexpr float EPS = 1e-6f;
constexpr int QKV_PER_WG = QKV_N / NWG;  // 72 = 9 DPAS M tiles
constexpr int COLS_PER_WG = HID / NWG;   // 128 output columns (o_proj, w2)
constexpr int KV_TOKEN_BYTES = 2 * HD;   // fp8: K (128 B) | V (128 B)
constexpr int MAX_CHUNKS = 1024 + MAXR;  // attention chunks of one call
// MXFP4 A operands (rows x K/2 bytes) and their scale surfaces: rows of an
// expert padded to 4 (greedy::padded_rows), the surface MN-major per expert
constexpr int SC_ROWS = MAXPAIRS + 3 * NE;  // bound of sum(padded rows)
static_assert(QKV_PER_WG * NWG == QKV_N && COLS_PER_WG * NWG == HID);
constexpr int SLM_BYTES = 216 * 1024;  // shared local memory a work-group

constexpr int padded_rows(int r) { return (r + 3) & ~3; }

// device state: the stage hand-off counters (in execution order), the call
// epoch, the health pointer
enum {
  C_S0 = 0,  // S0 parts written
  C_QKV,     // qkv rows written
  C_MRG,     // attention output (o_proj A) written
  C_O,       // all-reduce #1, residual, router partials done
  C_RT,      // routing of every row written (S5a)
  C_X,       // expert table rows of x2 written (S5b)
  C_ACT,     // w13 + SiLU-mul activations written
  C_W2,      // w2 outputs written
  NCNT
};
constexpr int CSTRIDE = 64;  // 256 B between counters (CRI cache line)
constexpr int EPOCH = NCNT * CSTRIDE;
constexpr int HEALTH_PTR = EPOCH + 16;  // two words: int* of the health words
// attention: a last-arriver counter a row, 256 B apart (reset by its user)
constexpr int ROWCNT = EPOCH + 64;
constexpr int CNT_WORDS = ROWCNT + MAXR * CSTRIDE;
// health words: FAILED (sticky), TIMEOUTS (waits that gave up)
enum { H_FAILED = 0, H_TIMEOUTS, H_WORDS = 8 };

// mailbox (see allreduce in kernel.hpp): 64-bit words of 4 BF16,
// per row bucket (1, 2, 4, 8, 16 rows), all-reduce (2), source rank, row
// A/B double-buffered mailbox + per-WG signal pad (32-bit tags, 256 B apart per WG)
constexpr int NBUCKET = 5;
constexpr size_t MB_ROW_WORDS = HID / 4;                 // 1024
constexpr size_t MB_PER_ROW = 2 * TPMAX * MB_ROW_WORDS;  // 8192
constexpr size_t mb_base(int bi) {
  return (((size_t)1 << bi) - 1) * MB_PER_ROW;
}
constexpr size_t MBOX_SLOT_WORDS = mb_base(NBUCKET);     // 31 x 8192 (2 MB / slot)
// Signal pad after 2 payload slots: [ar:2][phase:2][slot:2][src:4][wg:32] x 64 u32 (256B/wg)
constexpr size_t SIG_STRIDE_U32 = 64;
constexpr size_t SIG_BASE_WORDS = 2 * MBOX_SLOT_WORDS;   // in uint64_t units (4 MB)
constexpr size_t SIG_U32_COUNT = 2 * 2 * 2 * TPMAX * NWG * SIG_STRIDE_U32;
constexpr size_t MBOX_WORDS = SIG_BASE_WORDS + (SIG_U32_COUNT + 1) / 2;

// arguments. 16-bit activations / weights are BF16 bit patterns (uint16_t).
struct Ptrs {
  const uint16_t *hs_in, *res_in;  // [rows][4096]
  uint16_t *hid_out, *res_out;
  const int64_t* pos;      // [rows]
  const int* block_table;  // [rows][bt_stride]
  int bt_stride;
  const int* seq_lens;  // [rows] cached + 1 (0: padding)
  const int64_t* slot;  // [rows] (< 0: padding)
  const uint16_t *in_norm_w, *post_norm_w;  // [4096]
  const uint16_t* qkv_w;                    // [2304][4096]
  const uint16_t *q_norm_w, *k_norm_w;      // [128]
  const uint16_t* cos_sin;                  // [max_pos][128]
  uint8_t* kv;                              // fp8, 256 B per token
  int64_t kv_blk_stride;                    // bytes per block
  int bs;                                   // tokens per block
  const float *q_scale, *k_scale, *v_scale;
  const void* o_wp;     // o_proj prepacked (1 expert, N 4096, K 2048)
  const uint8_t* o_s;   // [64][4096] e8m0 (N-major)
  const uint16_t* router_w;  // [128][4096]
  const void* w13;      // prepacked [E][768][2048 B]
  const uint8_t* w13_s; // [E][128][768] e8m0 (N-major)
  const void* w2;       // prepacked [E][4096][192 B]
  const uint8_t* w2_s;  // [E][12][4096]
  int rank, tp;         // tp 1: no all-reduce (tests on one card)
  int fault;  // tests (fault_inject): != 0, send no all-reduce data
  int debug;  // benchmarks (MONO_Q3MOE_DEBUG): bit 0 skips all-reduce #2;
              // bits 8..11 = k > 0: leave at stop k (stage timing, see
              // layer() in kernel.hpp)
};

struct Scratch {
  uint32_t* cnt;      // CNT_WORDS
  float* qkv;         // [MAXR][2304] (BF16-rounded GEMM output)
  uint16_t* s0_x;     // [MAXR][4096] BF16 x = RMSNorm(h + r) * w (S0)
  int* rt_e;          // [MAXR][8] experts of a row (-1: padding row) (S5a)
  float* rt_w;        // [MAXR][8] their weights
  float* rt_rs;       // [MAXR] post-attention RMSNorm scale
  float* att_ml;      // [MAX_CHUNKS][16][2]: attention partials (row, WG)
  float* att_o;       // [MAX_CHUNKS][16][128]
  uint8_t* ao_q;      // [MAXR][1024]: MXFP4 attention output (o_proj A)
  uint8_t* ao_s;      // [64][16]: its scales (pitch padded_rows(R))
  uint16_t* o_out;    // [MAXR][4096] o_proj output (BF16)
  float* part_ss;     // [NWG][MAXR]
  float* part_rt;     // [NWG][MAXR][128]
  uint8_t* x_q;       // [MAXPAIRS][2048]: MXFP4 x2, rows grouped by expert
  uint8_t* x_s;       // [SC_ROWS][128]
  uint16_t* g13;      // [MAXPAIRS][768] w13 output (BF16)
  uint8_t* a_q;       // [MAXPAIRS][192]: MXFP4 SiLU-mul activation
  uint8_t* a_s;       // [SC_ROWS][12]
  uint16_t* y2;       // [MAXPAIRS][4096] w2 output (BF16)
  uint64_t* mbox;     // own mailbox region (MBOX_WORDS)
  uint64_t* peer[TPMAX];
};

inline size_t align256(size_t b) { return (b + 255) & ~size_t(255); }
#define MONO_Q3MOE_SCRATCH(X)                    \
  X(cnt, uint32_t, (size_t)CNT_WORDS)            \
  X(qkv, float, (size_t)MAXR * QKV_N)            \
  X(s0_x, uint16_t, (size_t)MAXR * HID)          \
  X(rt_e, int, (size_t)MAXPAIRS)                 \
  X(rt_w, float, (size_t)MAXPAIRS)               \
  X(rt_rs, float, (size_t)MAXR)                  \
  X(att_ml, float, (size_t)MAX_CHUNKS * NQ * 2)  \
  X(att_o, float, (size_t)MAX_CHUNKS * NQ * HD)  \
  X(ao_q, uint8_t, (size_t)MAXR * ATT / 2)       \
  X(ao_s, uint8_t, (size_t)(ATT / 32) * MAXR)    \
  X(o_out, uint16_t, (size_t)MAXR * HID)         \
  X(part_ss, float, (size_t)NWG * MAXR)          \
  X(part_rt, float, (size_t)NWG * MAXR * NE)     \
  X(x_q, uint8_t, (size_t)MAXPAIRS * HID / 2)    \
  X(x_s, uint8_t, (size_t)SC_ROWS * (HID / 32))  \
  X(g13, uint16_t, (size_t)MAXPAIRS * W13N)      \
  X(a_q, uint8_t, (size_t)MAXPAIRS * INTER / 2)  \
  X(a_s, uint8_t, (size_t)SC_ROWS * (INTER / 32)) \
  X(y2, uint16_t, (size_t)MAXPAIRS * HID)

inline size_t scratch_bytes() {
  size_t n = 0;
#define MONO_ADD(name, T, cnt) n += align256((cnt) * sizeof(T));
  MONO_Q3MOE_SCRATCH(MONO_ADD)
#undef MONO_ADD
  return n;
}
// carve a zero-initialized buffer of scratch_bytes() (counters first)
inline Scratch scratch_carve(void* base) {
  Scratch S{};
  uint8_t* p = static_cast<uint8_t*>(base);
#define MONO_TAKE(name, T, cnt)        \
  S.name = reinterpret_cast<T*>(p);    \
  p += align256((cnt) * sizeof(T));
  MONO_Q3MOE_SCRATCH(MONO_TAKE)
#undef MONO_TAKE
  return S;
}

// one instance per row bucket (r<R>.cpp)
template <int R>
void launch(sycl::queue& q, const Ptrs& P, const Scratch& S);

}  // namespace mono_q3moe
