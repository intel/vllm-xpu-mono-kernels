// SPDX-License-Identifier: Apache-2.0
#include <sycl/sycl.hpp>
#include <c10/xpu/XPUStream.h>

#include "sdec_ops.h"

namespace vllm::sdec {

bool supported(int64_t device) {
  const int dev_idx =
      device < 0 ? static_cast<int>(c10::xpu::current_device()) : static_cast<int>(device);
  sycl::queue& q = c10::xpu::getCurrentXPUStream(dev_idx).queue();
  const sycl::device dev = q.get_device();
  if (!dev.is_gpu()) {
    return false;
  }
  namespace syclex = sycl::ext::oneapi::experimental;
  const auto arch = dev.get_info<syclex::info::device::architecture>();
  return arch == syclex::architecture::intel_gpu_cri;
}

}  // namespace vllm::sdec
