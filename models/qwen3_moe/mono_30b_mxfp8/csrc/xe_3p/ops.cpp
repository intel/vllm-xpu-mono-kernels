// SPDX-License-Identifier: Apache-2.0
//
// Host side of the Qwen3-30B-A3B MXFP8 TP1 mono decode layer (CRI / Xe3p):
// per-device scratch & counters, per-layer tensor registration (with one-time
// Xe3 MXFP8 prepacking of qkv_proj and o_proj weights), and per-step launch.
#include <sycl/sycl.hpp>

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "types.hpp"
#include "xe3p.h"

namespace mono_q3moe_30b {
extern template void launch<1>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<2>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<4>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<8>(sycl::queue&, const Ptrs&, const Scratch&);
extern template void launch<16>(sycl::queue&, const Ptrs&, const Scratch&);
}  // namespace mono_q3moe_30b

namespace vllm::mono_q3moe_30b_mxfp8::xe3 {

namespace K = ::mono_q3moe_30b;

int64_t slm_bytes() { return K::SLM_BYTES; }
int64_t resident_work_groups() { return K::NWG; }
int64_t max_rows() { return K::MAXR; }
int64_t max_context() { return 262144; }

namespace {

struct DeviceState {
  void* scratch = nullptr;
  int* health = nullptr;
  K::Scratch S{};
};
std::mutex g_dev_mu;
std::unordered_map<int, DeviceState> g_dev;

DeviceState& device_state(int device) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  DeviceState& d = g_dev[device];
  if (!d.scratch) {
    sycl::queue& q = c10::xpu::getCurrentXPUStream(device).queue();
    d.health = sycl::malloc_device<int>(K::H_WORDS, q);
    TORCH_CHECK(d.health, "mono_q3moe_30b: health allocation failed");
    q.memset(d.health, 0, K::H_WORDS * sizeof(int)).wait();
    d.scratch = sycl::malloc_device(K::scratch_bytes(), q);
    TORCH_CHECK(d.scratch, "mono_q3moe_30b: scratch allocation failed");
    q.memset(d.scratch, 0, K::scratch_bytes()).wait();
    d.S = K::scratch_carve(d.scratch);
  }
  return d;
}

struct Layer {
  K::Ptrs P{};
  torch::Tensor qkv_wp;  // qkv_proj weight prepacked at registration (owned)
  torch::Tensor o_wp;    // o_proj weight prepacked at registration (owned)
  int device = -1;
};
std::mutex g_layer_mu;
std::unordered_map<int64_t, Layer> g_layers;

const uint16_t* bf(
    const torch::Tensor& t,
    std::initializer_list<int64_t> shape,
    const char* name) {
  TORCH_CHECK(
      t.scalar_type() == at::kBFloat16 && t.is_contiguous() &&
          t.sizes().vec() == std::vector<int64_t>(shape),
      "mono_q3moe_30b: ",
      name,
      " must be contiguous bfloat16 ",
      c10::IntArrayRef(shape),
      ", got ",
      t.scalar_type(),
      " ",
      t.sizes(),
      " strides ",
      t.strides());
  return reinterpret_cast<const uint16_t*>(t.data_ptr());
}

const float* scalar_f32(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == at::kFloat && t.numel() == 1,
      "mono_q3moe_30b: ",
      name,
      " must be one float32");
  return t.data_ptr<float>();
}

const uint8_t* bytes_as(
    const torch::Tensor& t,
    std::initializer_list<int64_t> shape,
    std::initializer_list<int64_t> strides,
    const char* name) {
  TORCH_CHECK(
      t.element_size() == 1 &&
          t.sizes().vec() == std::vector<int64_t>(shape) &&
          t.strides().vec() == std::vector<int64_t>(strides),
      "mono_q3moe_30b: ",
      name,
      " must be 1-byte tensor of shape ",
      c10::IntArrayRef(shape),
      " strides ",
      c10::IntArrayRef(strides),
      ", got ",
      t.scalar_type(),
      " ",
      t.sizes(),
      " strides ",
      t.strides());
  return static_cast<const uint8_t*>(t.data_ptr());
}

// Accepts either [N, K/32] stride (1, N) (vLLM .t() view) or [K/32, N] stride (N, 1).
const uint8_t* scale_2d_nmajor(
    const torch::Tensor& t, int64_t N, int64_t K32, const char* name) {
  const bool nk_view = t.element_size() == 1 && t.dim() == 2 &&
                       t.size(0) == N && t.size(1) == K32 && t.stride(0) == 1 &&
                       t.stride(1) == N;
  const bool kn_contig = t.element_size() == 1 && t.dim() == 2 &&
                         t.size(0) == K32 && t.size(1) == N &&
                         t.stride(0) == N && t.stride(1) == 1;
  TORCH_CHECK(
      nk_view || kn_contig,
      "mono_q3moe_30b: ",
      name,
      " must be N-major 1-byte [",
      N,
      ", ",
      K32,
      "] stride (1, ",
      N,
      ") or [",
      K32,
      ", ",
      N,
      "] contiguous, got ",
      t.scalar_type(),
      " ",
      t.sizes(),
      " strides ",
      t.strides());
  return static_cast<const uint8_t*>(t.data_ptr());
}

// Prepacks 2D MXFP8 weight ([N, K] or [K, N]) into Xe3 MXFP8 DPAS B layout
// (atom group = 2, pack = 4, k_group = 64): matches
// prepack_xe3_grouped_gemm_weight(..., "mxfp8") in fused_moe_interface.py.
torch::Tensor prepack_mxfp8_2d(
    const torch::Tensor& w, int64_t N, int64_t K, const char* name) {
  const bool is_nk = w.element_size() == 1 && w.dim() == 2 && w.size(0) == N &&
                     w.size(1) == K;
  const bool is_kn = w.element_size() == 1 && w.dim() == 2 && w.size(0) == K &&
                     w.size(1) == N;
  TORCH_CHECK(
      is_nk || is_kn,
      "mono_q3moe_30b: ",
      name,
      " must be 1-byte [",
      N,
      ", ",
      K,
      "] or [",
      K,
      ", ",
      N,
      "], got ",
      w.scalar_type(),
      " ",
      w.sizes(),
      " strides ",
      w.strides());
  const torch::Tensor kn = (is_nk ? w.t() : w).contiguous().view(at::kByte);
  return kn.view({1, K / 64, 2, 8, 4, N / 16, 16})
      .permute({0, 1, 5, 2, 3, 6, 4})
      .contiguous();
}

}  // namespace

torch::Tensor health(int64_t device) {
  const int d = device < 0 ? (int)c10::xpu::current_device() : (int)device;
  DeviceState& st = device_state(d);
  return torch::from_blob(
      st.health,
      {K::H_WORDS},
      torch::TensorOptions().dtype(torch::kInt32).device(torch::kXPU, d));
}

// Tensors (18):
//   0 input_layernorm.weight            bf16 [2048]
//   1 post_attention_layernorm.weight   bf16 [2048]
//   2 qkv_proj.weight                   fp8  [5120, 2048]
//   3 qkv_proj.weight_scale             e8m0 [5120, 64] N-major (or [64, 5120])
//   4 q_norm.weight, 5 k_norm.weight    bf16 [128]
//   6 rotary cos_sin_cache              bf16 [max_pos, 128]
//   7 kv cache                          fp8/u8 [blocks, 4, bs, 256] (LBNHC or BHNC)
//                                       or     [blocks, bs, 4, 256] (BNHC)
//   8 _q_scale, 9 _k_scale, 10 _v_scale f32  [1]
//  11 o_proj.weight                     fp8  [2048, 4096]
//  12 o_proj.weight_scale               e8m0 [2048, 128] N-major (or [128, 2048])
//  13 mlp.gate.weight                   bf16 [128, 2048]
//  14 w13_weight (prepacked)            fp8  [128, 2048, 1536]
//  15 w13_weight_scale (N-major)        e8m0 [128, 1536, 64]
//  16 w2_weight (prepacked)             fp8  [128, 768, 2048]
//  17 w2_weight_scale (N-major)         e8m0 [128, 2048, 24]
void register_layer(int64_t layer, const std::vector<torch::Tensor>& t) {
  TORCH_CHECK(t.size() == 18u, "mono_q3moe_30b: a layer takes 18 tensors");
  Layer L;
  L.device = t[0].get_device();
  for (const auto& x : t)
    TORCH_CHECK(
        x.is_xpu() && x.get_device() == L.device,
        "mono_q3moe_30b: all tensors of a layer must be on one XPU device");

  K::Ptrs& P = L.P;
  P.in_norm_w = bf(t[0], {K::HID}, "input_layernorm.weight");
  P.post_norm_w = bf(t[1], {K::HID}, "post_attention_layernorm.weight");
  L.qkv_wp = prepack_mxfp8_2d(t[2], K::QKV_N, K::HID, "qkv_proj.weight");
  P.qkv_wp = L.qkv_wp.data_ptr();
  P.qkv_s =
      scale_2d_nmajor(t[3], K::QKV_N, K::HID / 32, "qkv_proj.weight_scale");
  P.q_norm_w = bf(t[4], {K::HD}, "q_norm.weight");
  P.k_norm_w = bf(t[5], {K::HD}, "k_norm.weight");
  TORCH_CHECK(
      t[6].scalar_type() == at::kBFloat16 && t[6].is_contiguous() &&
          t[6].dim() == 2 && t[6].size(1) == K::HD,
      "mono_q3moe_30b: cos_sin_cache must be contiguous bf16 [max_pos, 128]");
  P.cos_sin = reinterpret_cast<const uint16_t*>(t[6].data_ptr());

  {
    const torch::Tensor& kv = t[7];
    TORCH_CHECK(
        kv.element_size() == 1 && kv.dim() == 4 && kv.size(3) == 2 * K::HD &&
            kv.stride(3) == 1,
        "mono_q3moe_30b: kv cache must be 1-byte 4D with dim3=256 stride 1, got ",
        kv.sizes(),
        " strides ",
        kv.strides());
    int tok_dim = -1, head_dim = -1;
    if (kv.size(1) == K::NKV && kv.size(2) % 32 == 0) {
      head_dim = 1;
      tok_dim = 2;
    } else if (kv.size(2) == K::NKV && kv.size(1) % 32 == 0) {
      tok_dim = 1;
      head_dim = 2;
    }
    TORCH_CHECK(
        tok_dim > 0 && kv.stride(tok_dim) >= 2 * K::HD &&
            kv.stride(tok_dim) % 64 == 0 && kv.stride(head_dim) >= 2 * K::HD &&
            kv.stride(head_dim) % 64 == 0,
        "mono_q3moe_30b: kv cache must have 4 kv heads, block size multiple of "
        "32, and 64B-aligned head/token strides; got ",
        kv.sizes(),
        " strides ",
        kv.strides());
    P.kv = static_cast<uint8_t*>(kv.data_ptr());
    P.kv_blk_stride = kv.stride(0);
    P.kv_head_stride = kv.stride(head_dim);
    P.kv_tok_stride = kv.stride(tok_dim);
    P.bs = (int)kv.size(tok_dim);
  }

  P.q_scale = scalar_f32(t[8], "q_scale");
  P.k_scale = scalar_f32(t[9], "k_scale");
  P.v_scale = scalar_f32(t[10], "v_scale");
  L.o_wp = prepack_mxfp8_2d(t[11], K::HID, K::ATT, "o_proj.weight");
  P.o_wp = L.o_wp.data_ptr();
  P.o_s = scale_2d_nmajor(t[12], K::HID, K::ATT / 32, "o_proj.weight_scale");
  P.router_w = bf(t[13], {K::NE, K::HID}, "mlp.gate.weight");
  P.w13 = static_cast<const void*>(bytes_as(
      t[14],
      {K::NE, K::HID, K::W13N},
      {(int64_t)K::HID * K::W13N, K::W13N, 1},
      "w13_weight (prepacked)"));
  P.w13_s = bytes_as(
      t[15],
      {K::NE, K::W13N, K::HID / 32},
      {(int64_t)K::W13N * (K::HID / 32), 1, K::W13N},
      "w13_weight_scale (N-major)");
  P.w2 = static_cast<const void*>(bytes_as(
      t[16],
      {K::NE, K::INTER, K::HID},
      {(int64_t)K::INTER * K::HID, K::HID, 1},
      "w2_weight (prepacked)"));
  P.w2_s = bytes_as(
      t[17],
      {K::NE, K::HID, K::INTER / 32},
      {(int64_t)K::HID * (K::INTER / 32), 1, K::HID},
      "w2_weight_scale (N-major)");

  if (const char* d = std::getenv("MONO_Q3MOE_30B_DEBUG"))
    P.debug = std::atoi(d);
  device_state(L.device);
  std::lock_guard<std::mutex> lk(g_layer_mu);
  g_layers[layer] = L;
}

bool decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping) {
  Layer L;
  {
    std::lock_guard<std::mutex> lk(g_layer_mu);
    auto it = g_layers.find(layer);
    TORCH_CHECK(
        it != g_layers.end(), "mono_q3moe_30b: layer ", layer, " not registered");
    L = it->second;
  }
  TORCH_CHECK(
      hidden.get_device() == L.device,
      "mono_q3moe_30b: layer ",
      layer,
      " registered on another device");
  const int64_t rows = hidden.dim() == 2 ? hidden.size(0) : 1;
  if (!(rows == 1 || rows == 2 || rows == 4 || rows == 8 || rows == 16))
    return false;
  auto act = [&](const torch::Tensor& x, const char* name) {
    TORCH_CHECK(
        x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
            x.numel() == rows * K::HID && x.get_device() == L.device,
        "mono_q3moe_30b: ",
        name,
        " must be contiguous bf16 [",
        rows,
        ", 2048] on the layer's device");
    return reinterpret_cast<uint16_t*>(x.data_ptr());
  };
  K::Ptrs P = L.P;
  P.hs_in = act(hidden, "hidden");
  P.res_in = act(residual, "residual");
  P.hid_out = act(hid_out, "hid_out");
  P.res_out = act(res_out, "res_out");
  TORCH_CHECK(
      positions.scalar_type() == at::kLong && positions.numel() >= rows &&
          positions.is_contiguous(),
      "mono_q3moe_30b: positions must be contiguous int64 [rows]");
  TORCH_CHECK(
      block_table.scalar_type() == at::kInt && block_table.dim() == 2 &&
          block_table.size(0) >= rows && block_table.stride(1) == 1,
      "mono_q3moe_30b: block_table must be int32 [rows, n] with unit col stride");
  TORCH_CHECK(
      seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= rows &&
          seq_lens.is_contiguous(),
      "mono_q3moe_30b: seq_lens must be contiguous int32 [rows]");
  TORCH_CHECK(
      slot_mapping.scalar_type() == at::kLong &&
          slot_mapping.numel() >= rows && slot_mapping.is_contiguous(),
      "mono_q3moe_30b: slot_mapping must be contiguous int64 [rows]");
  P.pos = positions.data_ptr<int64_t>();
  P.block_table = block_table.data_ptr<int>();
  P.bt_stride = (int)block_table.stride(0);
  P.seq_lens = seq_lens.data_ptr<int>();
  P.slot = slot_mapping.data_ptr<int64_t>();

  DeviceState& st = device_state(L.device);
  sycl::queue& q = c10::xpu::getCurrentXPUStream(L.device).queue();
  switch (rows) {
    case 1:
      K::launch<1>(q, P, st.S);
      break;
    case 2:
      K::launch<2>(q, P, st.S);
      break;
    case 4:
      K::launch<4>(q, P, st.S);
      break;
    case 8:
      K::launch<8>(q, P, st.S);
      break;
    default:
      K::launch<16>(q, P, st.S);
      break;
  }
  return true;
}

}  // namespace vllm::mono_q3moe_30b_mxfp8::xe3
