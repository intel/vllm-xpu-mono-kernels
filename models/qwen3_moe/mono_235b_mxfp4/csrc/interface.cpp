// SPDX-License-Identifier: Apache-2.0
//
// Device checks and dispatch of the mono_q3moe ops. The kernel keeps 32
// work-groups of 256 work-items resident, one per Xe core, that wait on each
// other: the device must be CRI (Xe3p) with at least 32 Xe cores and enough
// shared local memory per work-group. The result is cached per device.
#include <array>
#include <atomic>

#include "csrc/utils.h"  // vllm-xpu-kernels: vllm::xpu::is_cri
#include "interface.h"
#include "xe_3p/xe3p.h"

namespace vllm::mono_q3moe {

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
      ": unsupported device (the Qwen3 MoE mono decode kernel needs a CRI "
      "(Xe3p) GPU with at least 32 Xe cores; check mono_q3moe_supported() "
      "first).");
}

}  // namespace

bool mono_q3moe_supported(int64_t device) { return known_device(device); }
int64_t mono_q3moe_max_rows() { return xe3::max_rows(); }
int64_t mono_q3moe_max_context() { return xe3::max_context(); }

torch::Tensor mono_q3moe_health(int64_t device) {
  check_device("mono_q3moe_health", device);
  return xe3::health(device);
}

void mono_q3moe_fault_inject(int64_t device, int64_t delta) {
  check_device("mono_q3moe_fault_inject", device);
  xe3::fault_inject(device, delta);
}

int64_t mono_q3moe_ipc_create(int64_t bytes) {
  check_device("mono_q3moe_ipc_create");
  return xe3::ipc_create(bytes);
}

std::vector<int64_t> mono_q3moe_ipc_export(int64_t handle) {
  return xe3::ipc_export(handle);
}

int64_t mono_q3moe_ipc_open(
    int64_t handle,
    int64_t peer_rank,
    std::vector<int64_t> peer_info,
    int64_t local_fd) {
  check_device("mono_q3moe_ipc_open");
  return xe3::ipc_open(handle, peer_rank, std::move(peer_info), local_fd);
}

int64_t mono_q3moe_ipc_ptr(int64_t handle, int64_t peer_rank) {
  return xe3::ipc_ptr(handle, peer_rank);
}

int64_t mono_q3moe_mbox_bytes() { return xe3::mbox_bytes(); }

void mono_q3moe_register_layer(
    int64_t layer,
    int64_t rank,
    int64_t tp,
    int64_t mbox,
    std::vector<int64_t> peers,
    const std::vector<torch::Tensor>& tensors) {
  TORCH_CHECK(
      !tensors.empty() && tensors[0].is_xpu(),
      "mono_q3moe_register_layer: XPU tensors expected");
  check_device("mono_q3moe_register_layer", tensors[0].get_device());
  xe3::register_layer(layer, rank, tp, mbox, peers, tensors);
}

bool mono_q3moe_decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping) {
  TORCH_CHECK(hidden.is_xpu(), "mono_q3moe_decode_layer: hidden must be XPU");
  check_device("mono_q3moe_decode_layer", hidden.get_device());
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

}  // namespace vllm::mono_q3moe
