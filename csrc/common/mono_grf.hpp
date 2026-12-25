// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __has_include(<sycl/ext/intel/experimental/maximum_registers_properties.hpp>) &&     defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260200
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
namespace mono {
inline constexpr auto grf_512 = sycl::ext::intel::experimental::maximum_registers<512>;
}
#else
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
namespace mono {
inline constexpr auto grf_512 = sycl::ext::intel::experimental::grf_size<512>;
}
#endif
