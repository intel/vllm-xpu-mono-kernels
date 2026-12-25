// SPDX-License-Identifier: Apache-2.0
#pragma once

// CRI LSC signal & cache-coherence primitives for peer-to-peer
// symmetric-memory collectives.
#include <sycl/sycl.hpp>
#include <cstdint>

namespace vllm::sdec::comm {

template <int32_t SubgroupSize = 32>
inline void store_signal_sys(uint32_t* addr, uint32_t val) {
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (SubgroupSize == 16) {
    asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32"
                 :
                 : "rw"(addr), "rw"(val)
                 : "memory");
  } else {
    static_assert(SubgroupSize == 32);
    asm volatile("lsc_store.ugm.uc.wb (M1, 32) flat[%0]:a64 %1:d32"
                 :
                 : "rw"(addr), "rw"(val)
                 : "memory");
  }
#else
  *addr = val;
#endif
}

inline void flush_ugm_sys_release() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_fence.ugm.clean.gpu" ::: "memory");
#else
  sycl::atomic_fence(
      sycl::memory_order::release, sycl::memory_scope::system);
#endif
}

inline void fence_ugm_none_gpu() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_fence.ugm.none.gpu" ::: "memory");
#else
  sycl::atomic_fence(
      sycl::memory_order::release, sycl::memory_scope::device);
#endif
}

inline void invalidate_ugm_gpu() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_fence.ugm.invalidate.gpu" ::: "memory");
#else
  sycl::atomic_fence(
      sycl::memory_order::acquire, sycl::memory_scope::device);
#endif
}

inline void invalidate_ugm_sys_acquire() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
  sycl::atomic_fence(
      sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
}

template <int32_t SubgroupSize = 32>
inline void wait_eq_fast(uint32_t* addr, uint32_t val) {
  for (;;) {
#if defined(__SYCL_DEVICE_ONLY__)
    static_assert(SubgroupSize == 32);
    uint32_t cur;
    asm volatile("lsc_load.ugm.uc.ca (M1, 32) %0:d32 flat[%1]:a64"
                 : "=rw"(cur)
                 : "rw"(addr)
                 : "memory");
    if (cur == val) break;
#else
    if (*addr == val) break;
#endif
  }
}

template <int32_t SubgroupSize = 32>
inline void wait_eq_sys(uint32_t* addr, uint32_t val) {
  for (;;) {
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t cur;
    if constexpr (SubgroupSize == 16) {
      asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64"
                   : "=rw"(cur)
                   : "rw"(addr));
    } else {
      static_assert(SubgroupSize == 32);
      asm volatile("lsc_load.ugm.uc.ca (M1, 32) %0:d32 flat[%1]:a64"
                   : "=rw"(cur)
                   : "rw"(addr));
    }
    if (cur == val) break;
#else
    if (*addr == val) break;
#endif
  }
  sycl::atomic_fence(
      sycl::memory_order::acquire, sycl::memory_scope::system);
}

}  // namespace vllm::sdec::comm
