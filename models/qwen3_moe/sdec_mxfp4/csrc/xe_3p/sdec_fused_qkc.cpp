// SPDX-License-Identifier: Apache-2.0
// #2C: Vectorized 1-head/subgroup QK-Norm + NeoX RoPE + FP8 Q + FP8 KV write.
// Uses Xe3p fcvt hardware FP8 instruction (via fp8_quant_asm.h) and lives in
// vllm::sdec namespace so it never collides with vllm-xpu-kernels symbols.

#include <sycl/sycl.hpp>
#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <cstdint>

#include "quantization/fp8/fp8_quant_asm.h"
#include "sdec_ops.h"
#include "sycl_launch.h"

namespace vllm::sdec {

namespace {

struct SdecFusedQkcArgs {
  sycl::queue* queue;
  void* qkv;
  uint8_t* q_out;
  const float* q_scale;
  uint8_t* key_cache;
  uint8_t* value_cache;
  const int64_t* slot_mapping;
  const float* k_scale;
  const float* v_scale;
  int64_t block_stride;
  int64_t page_stride;
  int64_t head_stride;
  int block_size;
  int num_heads_q;
  int num_heads_k;
  int num_heads_v;
  float eps;
  const void* q_weight;
  const void* k_weight;
  const void* cos_sin_cache;
  const int64_t* positions;
  int num_tokens;
  bool write_bf16;
};

constexpr int kSub = 32;
constexpr int kHd = 128;
constexpr int kNept = kHd / kSub;      // 4 elements per lane
constexpr int kHalfNept = kNept / 2;   // 2 elements per half per lane
constexpr int kHalfDim = kHd / 2;
constexpr int kBlock = 256;

template <bool WRITE_BF16>
class SdecFusedQkNormRopeQuantCache {
 public:
  using bf16 = sycl::ext::oneapi::bfloat16;

  explicit SdecFusedQkNormRopeQuantCache(const SdecFusedQkcArgs& a) : a(a) {}

  void operator()
      [[sycl::reqd_sub_group_size(kSub)]] (const sycl::nd_item<1>& item) const {
    auto sg = item.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int gsg = item.get_group(0) * sg.get_group_linear_range() +
                    sg.get_group_linear_id();
    const int tqk = a.num_heads_q + a.num_heads_k;
    const int nheads = tqk + a.num_heads_v;
    const int tok = gsg / nheads;
    if (tok >= a.num_tokens) return;
    const int head = gsg - tok * nheads;
    bf16* qkv = static_cast<bf16*>(a.qkv);

    const int64_t slot = a.slot_mapping[tok];
    const int64_t blk = slot >= 0 ? slot / a.block_size : 0;
    const int64_t off = slot >= 0 ? slot % a.block_size : 0;

    if (head >= tqk) {
      if (slot < 0) return;
      const int vh = head - tqk;
      const float inv_v = 1.0f / *a.v_scale;
      const bf16* src = qkv +
                        (static_cast<int64_t>(tok) * nheads + head) * kHd +
                        lane * kNept;
      const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(src);
      const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(src + 2);
      const bf16 v0 = sycl::bit_cast<bf16>(static_cast<uint16_t>(raw0 & 0xFFFFu));
      const bf16 v1 = sycl::bit_cast<bf16>(static_cast<uint16_t>(raw0 >> 16));
      const bf16 v2 = sycl::bit_cast<bf16>(static_cast<uint16_t>(raw1 & 0xFFFFu));
      const bf16 v3 = sycl::bit_cast<bf16>(static_cast<uint16_t>(raw1 >> 16));
      const uint32_t q0 =
          vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(v0, inv_v);
      const uint32_t q1 =
          vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(v1, inv_v);
      const uint32_t q2 =
          vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(v2, inv_v);
      const uint32_t q3 =
          vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(v3, inv_v);
      uint8_t* vdst = a.value_cache + blk * a.block_stride +
                      off * a.page_stride + vh * a.head_stride + lane * kNept;
      *reinterpret_cast<uint32_t*>(vdst) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      return;
    }

    const bool is_q = head < a.num_heads_q;
    const bf16* w = static_cast<const bf16*>(is_q ? a.q_weight : a.k_weight);
    const bf16* cp =
        static_cast<const bf16*>(a.cos_sin_cache) + a.positions[tok] * kHd;
    const bf16* sp = cp + kHalfDim;
    const int d0 = lane * kHalfNept;
    const int d1 = d0 + kHalfDim;

    const uint32_t wf_raw = *reinterpret_cast<const uint32_t*>(w + d0);
    const uint32_t wp_raw = *reinterpret_cast<const uint32_t*>(w + d1);
    const uint32_t cs_raw = *reinterpret_cast<const uint32_t*>(cp + d0);
    const uint32_t sn_raw = *reinterpret_cast<const uint32_t*>(sp + d0);

    const int64_t qkv_base =
        (static_cast<int64_t>(tok) * nheads + head) * kHd;
    const uint32_t ef_raw =
        *reinterpret_cast<const uint32_t*>(qkv + qkv_base + d0);
    const uint32_t ep_raw =
        *reinterpret_cast<const uint32_t*>(qkv + qkv_base + d1);

    const float wf0 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(wf_raw & 0xFFFFu)));
    const float wf1 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(wf_raw >> 16)));
    const float wp0 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(wp_raw & 0xFFFFu)));
    const float wp1 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(wp_raw >> 16)));
    const float cos0 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(cs_raw & 0xFFFFu)));
    const float cos1 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(cs_raw >> 16)));
    const float sin0 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(sn_raw & 0xFFFFu)));
    const float sin1 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(sn_raw >> 16)));

    const float ef0 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(ef_raw & 0xFFFFu)));
    const float ef1 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(ef_raw >> 16)));
    const float ep0 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(ep_raw & 0xFFFFu)));
    const float ep1 = static_cast<float>(
        sycl::bit_cast<bf16>(static_cast<uint16_t>(ep_raw >> 16)));

    float sos = (ef0 * ef0 + ep0 * ep0) + (ef1 * ef1 + ep1 * ep1);
#pragma unroll
    for (int o = kSub / 2; o > 0; o >>= 1) {
      sos += sycl::permute_group_by_xor(sg, sos, o);
    }

    const float rr = sycl::rsqrt(sos / static_cast<float>(kHd) + a.eps);
    const float nf0 = ef0 * rr * wf0;
    const float np0 = ep0 * rr * wp0;
    const float nf1 = ef1 * rr * wf1;
    const float np1 = ep1 * rr * wp1;

    const bf16 o00 = static_cast<bf16>(nf0 * cos0 - np0 * sin0);
    const bf16 o10 = static_cast<bf16>(nf0 * sin0 + np0 * cos0);
    const bf16 o01 = static_cast<bf16>(nf1 * cos1 - np1 * sin1);
    const bf16 o11 = static_cast<bf16>(nf1 * sin1 + np1 * cos1);

    if constexpr (WRITE_BF16) {
      const uint32_t out0 =
          static_cast<uint32_t>(sycl::bit_cast<uint16_t>(o00)) |
          (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(o01)) << 16);
      const uint32_t out1 =
          static_cast<uint32_t>(sycl::bit_cast<uint16_t>(o10)) |
          (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(o11)) << 16);
      *reinterpret_cast<uint32_t*>(qkv + qkv_base + d0) = out0;
      *reinterpret_cast<uint32_t*>(qkv + qkv_base + d1) = out1;
    }

    if (is_q) {
      const float inv_q = 1.0f / *a.q_scale;
      const uint16_t q0 =
          static_cast<uint16_t>(
              vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o00, inv_q)) |
          (static_cast<uint16_t>(
               vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o01, inv_q))
           << 8);
      const uint16_t q1 =
          static_cast<uint16_t>(
              vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o10, inv_q)) |
          (static_cast<uint16_t>(
               vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o11, inv_q))
           << 8);
      uint8_t* qo =
          a.q_out + (static_cast<int64_t>(tok) * a.num_heads_q + head) * kHd;
      *reinterpret_cast<uint16_t*>(qo + d0) = q0;
      *reinterpret_cast<uint16_t*>(qo + d1) = q1;
    } else if (slot >= 0) {
      const float inv_k = 1.0f / *a.k_scale;
      const uint16_t k0 =
          static_cast<uint16_t>(
              vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o00, inv_k)) |
          (static_cast<uint16_t>(
               vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o01, inv_k))
           << 8);
      const uint16_t k1 =
          static_cast<uint16_t>(
              vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o10, inv_k)) |
          (static_cast<uint16_t>(
               vllm::fp8::scaled_quant_asm<bf16, at::Float8_e4m3fn>(o11, inv_k))
           << 8);
      uint8_t* kd = a.key_cache + blk * a.block_stride + off * a.page_stride +
                    (head - a.num_heads_q) * a.head_stride;
      *reinterpret_cast<uint16_t*>(kd + d0) = k0;
      *reinterpret_cast<uint16_t*>(kd + d1) = k1;
    }
  }

 private:
  SdecFusedQkcArgs a;
};

}  // namespace

void fused_qk_norm_rope_quant_cache(
    torch::Tensor& qkv,
    torch::Tensor& q_out,
    torch::Tensor& q_scale,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    torch::Tensor& k_scale,
    torch::Tensor& v_scale,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    torch::Tensor& cos_sin_cache,
    torch::Tensor& position_ids,
    bool write_bf16) {
  TORCH_CHECK(qkv.is_xpu(),
              "xpu_sdec::fused_qk_norm_rope_quant_cache: qkv must be on XPU");
  const auto dev_expected = qkv.device();
  TORCH_CHECK(
      q_out.device() == dev_expected && q_scale.device() == dev_expected &&
          key_cache.device() == dev_expected &&
          value_cache.device() == dev_expected &&
          slot_mapping.device() == dev_expected &&
          k_scale.device() == dev_expected &&
          v_scale.device() == dev_expected &&
          q_weight.device() == dev_expected &&
          k_weight.device() == dev_expected &&
          cos_sin_cache.device() == dev_expected &&
          position_ids.device() == dev_expected,
      "xpu_sdec::fused_qk_norm_rope_quant_cache: all tensors must be on the same XPU device as qkv");
  const at::DeviceGuard device_guard(dev_expected);
  TORCH_CHECK(
      qkv.scalar_type() == torch::kBFloat16 && qkv.is_contiguous() &&
          qkv.dim() == 2,
      "xpu_sdec::fused_qk_norm_rope_quant_cache: qkv must be contiguous 2-D bf16");
  const int64_t num_tokens = qkv.size(0);
  TORCH_CHECK(
      num_heads_q > 0 && num_heads_k > 0 && num_heads_v == num_heads_k,
      "xpu_sdec::fused_qk_norm_rope_quant_cache: requires num_heads_q > 0, "
      "num_heads_k > 0, and num_heads_v == num_heads_k");
  TORCH_CHECK(
      qkv.size(1) == (num_heads_q + num_heads_k + num_heads_v) * kHd,
      "xpu_sdec::fused_qk_norm_rope_quant_cache: bad qkv width");
  TORCH_CHECK(
      q_weight.scalar_type() == torch::kBFloat16 &&
          k_weight.scalar_type() == torch::kBFloat16 &&
          q_weight.numel() == kHd && k_weight.numel() == kHd &&
          q_weight.is_contiguous() && k_weight.is_contiguous(),
      "xpu_sdec::fused_qk_norm_rope_quant_cache: q_weight/k_weight must be contiguous bf16 [128]");
  TORCH_CHECK(
      cos_sin_cache.scalar_type() == torch::kBFloat16 &&
          cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == kHd &&
          cos_sin_cache.is_contiguous(),
      "xpu_sdec::fused_qk_norm_rope_quant_cache: bad cos_sin_cache");
  TORCH_CHECK(
      position_ids.scalar_type() == torch::kInt64 &&
          position_ids.numel() == num_tokens && position_ids.is_contiguous(),
      "xpu_sdec::fused_qk_norm_rope_quant_cache: bad position_ids");
  TORCH_CHECK(
      slot_mapping.scalar_type() == torch::kInt64 &&
          slot_mapping.numel() == num_tokens && slot_mapping.is_contiguous(),
      "xpu_sdec::fused_qk_norm_rope_quant_cache: bad slot_mapping");
  TORCH_CHECK(
      q_out.element_size() == 1 && q_out.is_contiguous() &&
          q_out.numel() == num_tokens * num_heads_q * kHd,
      "xpu_sdec::fused_qk_norm_rope_quant_cache: bad q_out");
  TORCH_CHECK(
      key_cache.element_size() == 1 && value_cache.element_size() == 1 &&
          key_cache.dim() == 4 && key_cache.size(2) == num_heads_k &&
          key_cache.size(3) == kHd && key_cache.stride(3) == 1 &&
          value_cache.sizes() == key_cache.sizes() &&
          value_cache.strides() == key_cache.strides(),
      "xpu_sdec::fused_qk_norm_rope_quant_cache: bad key_cache / value_cache");
  TORCH_CHECK(
      q_scale.numel() >= 1 && k_scale.numel() >= 1 && v_scale.numel() >= 1 &&
          q_scale.scalar_type() == torch::kFloat &&
          k_scale.scalar_type() == torch::kFloat &&
          v_scale.scalar_type() == torch::kFloat,
      "xpu_sdec::fused_qk_norm_rope_quant_cache: scales must be float32");
  if (num_tokens == 0) return;

  sycl::queue& queue =
      c10::xpu::getCurrentXPUStream(qkv.device().index()).queue();
  SdecFusedQkcArgs a{
      &queue,
      qkv.data_ptr(),
      reinterpret_cast<uint8_t*>(q_out.data_ptr()),
      q_scale.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(key_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(value_cache.data_ptr()),
      slot_mapping.data_ptr<int64_t>(),
      k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(),
      key_cache.stride(0),
      key_cache.stride(1),
      key_cache.stride(2),
      static_cast<int>(key_cache.size(1)),
      static_cast<int>(num_heads_q),
      static_cast<int>(num_heads_k),
      static_cast<int>(num_heads_v),
      static_cast<float>(eps),
      q_weight.data_ptr(),
      k_weight.data_ptr(),
      cos_sin_cache.data_ptr(),
      position_ids.data_ptr<int64_t>(),
      static_cast<int>(num_tokens),
      write_bf16};

  const int nheads = a.num_heads_q + a.num_heads_k + a.num_heads_v;
  const int sgs = a.num_tokens * nheads;
  const int sg_per_wg = kBlock / kSub;
  const int grid = (sgs + sg_per_wg - 1) / sg_per_wg;
  const sycl::nd_range<1> range(static_cast<size_t>(grid) * kBlock, kBlock);
  if (a.write_bf16) {
    vllm::xpu::sycl_kernel_submit(
        queue, range, SdecFusedQkNormRopeQuantCache<true>(a));
  } else {
    vllm::xpu::sycl_kernel_submit(
        queue, range, SdecFusedQkNormRopeQuantCache<false>(a));
  }
}

}  // namespace vllm::sdec
