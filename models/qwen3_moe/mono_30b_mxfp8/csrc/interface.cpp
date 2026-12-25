// SPDX-License-Identifier: Apache-2.0
//
// Device checks and dispatch of the Qwen3-30B-A3B MXFP8 TP1 mono decode ops.
#include <array>
#include <atomic>

#include "csrc/utils.h"  // vllm-xpu-kernels: vllm::xpu::is_cri
#include "interface.h"
#include "xe_3p/xe3p.h"

namespace vllm::mono_q3moe_30b_mxfp8 {

namespace {

bool supported_device(at::DeviceIndex d) {
  if (!vllm::xpu::is_cri(d)) return false;
  const auto& dev = c10::xpu::get_raw_device(d);
  const int64_t xe_cores =
      dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  const int64_t slm = dev.get_info<sycl::info::device::local_mem_size>();
  const int64_t wg = dev.get_info<sycl::info::device::max_work_group_size>();
  return xe_cores >= xe3::resident_work_groups() && slm >= xe3::slm_bytes() &&
         wg >= 256;
}

bool known_device(int64_t device) {
  static std::array<std::atomic<int8_t>, 64> known{};  // 0 unknown, 1 / -1
  const at::DeviceIndex d =
      device < 0 ? c10::xpu::current_device() : (at::DeviceIndex)device;
  if (d < 0 || d >= (at::DeviceIndex)known.size()) return supported_device(d);
  int8_t v = known[d].load(std::memory_order_relaxed);
  if (v == 0) {
    v = supported_device(d) ? 1 : -1;
    known[d].store(v, std::memory_order_relaxed);
  }
  return v == 1;
}

void check_device(const char* op, int64_t device = -1) {
  TORCH_CHECK(
      known_device(device),
      op,
      ": unsupported device (the Qwen3-30B MXFP8 mono decode kernel needs a "
      "CRI (Xe3p) GPU with at least 32 Xe cores).");
}

}  // namespace

bool mono_q3moe_30b_supported(int64_t device) { return known_device(device); }
int64_t mono_q3moe_30b_max_rows() { return xe3::max_rows(); }
int64_t mono_q3moe_30b_max_context() { return xe3::max_context(); }

torch::Tensor mono_q3moe_30b_health(int64_t device) {
  check_device("mono_q3moe_30b_health", device);
  return xe3::health(device);
}

void mono_q3moe_30b_register_layer(
    int64_t layer,
    const std::vector<torch::Tensor>& tensors) {
  TORCH_CHECK(
      !tensors.empty() && tensors[0].is_xpu(),
      "mono_q3moe_30b_register_layer: XPU tensors expected");
  check_device("mono_q3moe_30b_register_layer", tensors[0].get_device());
  xe3::register_layer(layer, tensors);
}

bool mono_q3moe_30b_decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping) {
  TORCH_CHECK(
      hidden.is_xpu(), "mono_q3moe_30b_decode_layer: hidden must be XPU");
  check_device("mono_q3moe_30b_decode_layer", hidden.get_device());
  return xe3::decode_layer(
      layer,
      hidden,
      residual,
      hid_out,
      res_out,
      positions,
      block_table,
      seq_lens,
      slot_mapping);
}

}  // namespace vllm::mono_q3moe_30b_mxfp8
