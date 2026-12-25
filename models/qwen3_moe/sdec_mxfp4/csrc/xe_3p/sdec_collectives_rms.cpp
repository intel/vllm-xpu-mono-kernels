// SPDX-License-Identifier: Apache-2.0
// Self-contained fused TP2/TP4 decode collectives for _sdec_C.so:
//   1) v9   : TwoShotAllReduceRmsFastKernel (AR + Residual Add + RMSNorm)
//   2) 3in1 : TwoShotMoeGatherAllReduceRmsFastKernel (v2fix Helper-Push
//             MoE Gather + AR + Residual Add + RMSNorm)
// Both use 256B CRI cache-line isolated per-WG iteration_state with
// device-scope atomic_ref for XPU-Graph replay safety.

#include <sycl/sycl.hpp>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include "sdec_ops.h"
#include "sdec_ring_signal.hpp"

namespace vllm::sdec {

namespace {

using comm::fence_ugm_none_gpu;
using comm::flush_ugm_sys_release;
using comm::invalidate_ugm_gpu;
using comm::invalidate_ugm_sys_acquire;
using comm::store_signal_sys;
using comm::wait_eq_fast;
using comm::wait_eq_sys;

constexpr int64_t kThreads = 256;
constexpr int32_t kMaxWorkGroups = 256;
constexpr int32_t kVectorBytes = 16;
constexpr int32_t kBufferSlots = 2;
constexpr int32_t kGraphIterationStride = 32;  // 256B CRI cache-line stride
constexpr int32_t kSubgroupSize = 32;
constexpr int64_t kRmsScalarStrideVec = 16;    // 256B CRI cache-line stride

struct alignas(kVectorBytes) PayloadVector {
  uint32_t values[4];
};

#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
using DevicePayloadVector = uint32_t __attribute__((ext_vector_type(4)));
enum StoreCacheControl {
  kL1WriteBackL3WriteBack = 7,
};
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(
    __attribute__((opencl_global)) DevicePayloadVector* base,
    int offset,
    DevicePayloadVector value,
    StoreCacheControl cache_control);
#endif

inline void store_remote_vector(
    PayloadVector* destination, const PayloadVector& value) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
  DevicePayloadVector packed;
  __builtin_memcpy(&packed, &value, sizeof(packed));
  __builtin_IB_lsc_store_global_uint4(
      (__attribute__((opencl_global)) DevicePayloadVector*)(destination),
      0,
      packed,
      kL1WriteBackL3WriteBack);
#else
  *destination = value;
#endif
}

template <int32_t kCacheMode>
inline void store_remote_vec(
    PayloadVector* destination, const PayloadVector& value) {
  store_remote_vector(destination, value);
}

template <int32_t kCacheMode>
inline PayloadVector load_inbox_vec(const PayloadVector* src) {
  return *src;
}

template <int32_t kCacheMode>
inline void release_remote_writes() {
  // Single-SG release fence is issued after the local WG barrier right before signaling.
}

template <int32_t kCacheMode>
inline void pre_signal_fence() {
  flush_ugm_sys_release();  // 1-SG lsc_fence.ugm.clean.gpu
}

template <int32_t kCacheMode>
inline void store_sig(uint32_t* addr, uint32_t val) {
  store_signal_sys<kSubgroupSize>(addr, val);
}

template <int32_t kCacheMode>
inline void wait_sig(uint32_t* addr, uint32_t val) {
  wait_eq_fast<kSubgroupSize>(addr, val);
}

template <int32_t kCacheMode>
inline void post_wait_acquire(sycl::nd_item<1> item) {
  item.barrier(sycl::access::fence_space::local_space);
  if (item.get_local_id(0) == 0) {
    invalidate_ugm_gpu();
  }
  item.barrier(sycl::access::fence_space::local_space);
}

template <int32_t kCacheMode>
inline uint32_t load_peer_rs_bits(const uint32_t* addr) {
  return *addr;
}

inline uint32_t load_iteration_tag(const int64_t* iteration_flag) {
  sycl::atomic_ref<
      int64_t,
      sycl::memory_order::relaxed,
      sycl::memory_scope::device,
      sycl::access::address_space::global_space>
      ref(*const_cast<int64_t*>(iteration_flag));
  return static_cast<uint32_t>(ref.load());
}

inline void store_iteration_tag(int64_t* iteration_flag, uint32_t next_tag) {
  sycl::atomic_ref<
      int64_t,
      sycl::memory_order::relaxed,
      sycl::memory_scope::device,
      sycl::access::address_space::global_space>
      ref(*iteration_flag);
  ref.store(static_cast<int64_t>(next_tag));
}

inline void invalidate_once_per_group(sycl::nd_item<1> item) {
  if (item.get_local_id(0) == 0) {
    invalidate_ugm_sys_acquire();
  }
  item.barrier(sycl::access::fence_space::local_space);
}

template <typename KernelT>
inline void submit_1d(
    sycl::range<1> global,
    sycl::range<1> local,
    sycl::queue& queue,
    KernelT kernel) {
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(global, local), kernel);
  });
}

inline int32_t env_int_clamped(
    const char* name, int32_t fallback, int32_t maximum) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  TORCH_CHECK(
      end != value && *end == '\0' && parsed >= 1 && parsed <= maximum,
      name,
      " must be an integer in [1, ",
      maximum,
      "]");
  return static_cast<int32_t>(parsed);
}

inline int32_t env_oneshot_mode() {
  // 0 = force two-shot, 1 = auto one-shot (<=128 KiB), 2 = force one-shot
  const char* v = std::getenv("SDEC_AR_ONESHOT");
  if (v == nullptr) return 1;
  if (v[0] == '0') return 0;
  if (v[0] == '2') return 2;
  return 1;
}

struct SqPartials {
  float v[32];
};

template <typename scalar_t>
inline PayloadVector pack_payload(
    const scalar_t (&vals)[kVectorBytes / sizeof(scalar_t)]) {
  PayloadVector res;
  __builtin_memcpy(&res, vals, sizeof(res));
  return res;
}

template <typename scalar_t>
inline void unpack_payload(
    PayloadVector packed, scalar_t (&vals)[kVectorBytes / sizeof(scalar_t)]) {
  __builtin_memcpy(vals, &packed, sizeof(packed));
}

template <typename scalar_t>
struct TwoShotBase {
  const scalar_t* input;
  const int64_t* rank_buffers;
  const int64_t* signal_pads;
  scalar_t* local_buffer;
  scalar_t* output;
  int64_t chunk_numel;
  int64_t input_region_numel;
  int64_t slot_stride;
  int32_t rank;
  int32_t world_size;
  int32_t num_work_groups;
  int32_t buffer_slot;
  uint32_t tag;

  inline scalar_t* peer_slot_base(int32_t peer) const {
    auto* base = reinterpret_cast<scalar_t*>(rank_buffers[peer]);
    return base + static_cast<int64_t>(buffer_slot) * slot_stride;
  }

  inline scalar_t* local_slot_base() const {
    return local_buffer + static_cast<int64_t>(buffer_slot) * slot_stride;
  }

  inline scalar_t* peer_inbox(int32_t peer, int32_t source) const {
    return peer_slot_base(peer) + static_cast<int64_t>(source) * chunk_numel;
  }

  inline scalar_t* local_inbox(int32_t source) const {
    return local_slot_base() + static_cast<int64_t>(source) * chunk_numel;
  }

  inline scalar_t* peer_gather(int32_t peer, int32_t owner) const {
    return peer_slot_base(peer) + input_region_numel +
           static_cast<int64_t>(owner) * chunk_numel;
  }

  inline scalar_t* local_gather(int32_t owner) const {
    return local_slot_base() + input_region_numel +
           static_cast<int64_t>(owner) * chunk_numel;
  }

  void ready_barrier(sycl::nd_item<1> item, int32_t phase) const {
    const int32_t wg = static_cast<int32_t>(item.get_group(0));
    const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
    const int64_t two_shot_region = static_cast<int64_t>(buffer_slot) * 2 + phase;
    const int64_t region_offset = (kBufferSlots + two_shot_region) *
                                  static_cast<int64_t>(world_size) *
                                  kMaxWorkGroups;
    item.barrier(sycl::access::fence_space::local_space);
    if (lid < world_size && lid != rank) {
      auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[lid]);
      store_signal_sys<kSubgroupSize>(
          peer_pad + region_offset + static_cast<int64_t>(rank) * kMaxWorkGroups +
              wg,
          tag);
    }
    if (lid < world_size && lid != rank) {
      auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
      wait_eq_sys<kSubgroupSize>(
          local_pad + region_offset +
              static_cast<int64_t>(lid) * kMaxWorkGroups + wg,
          tag);
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    invalidate_once_per_group(item);
  }
};

// ============================================================================
// One-Shot Fused AllReduce + Residual Add + RMSNorm (single cross-GPU barrier)
// ============================================================================
// Launches `rows` WGs (one row per WG). Every rank pushes its full `rows`
// payload directly to the (kWorld - 1) peers' A/B inbox slots, executes ONE
// cross-GPU signal barrier, and reduces all kWorld ranks locally in
// deterministic rank order (0..kWorld-1) -> residual add -> RMSNorm in 1 pass.
template <typename scalar_t, int32_t kWorld, int32_t kVecPerThread, int32_t kCacheMode = 0>
struct SdecOneShotAllReduceRmsKernel {
  const scalar_t* input;
  const int64_t* rank_buffers;
  const int64_t* signal_pads;
  scalar_t* local_buffer;
  const scalar_t* residual;
  const scalar_t* weight;
  scalar_t* norm_out;
  scalar_t* residual_out;
  int64_t total_numel;
  int64_t slot_stride;
  float eps;
  int64_t hidden;
  int32_t rank;
  int64_t* iteration_state;

  static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    const int32_t row = static_cast<int32_t>(item.get_group(0));
    int64_t* iteration_flag = iteration_state + row * kGraphIterationStride;
    const uint32_t tag = load_iteration_tag(iteration_flag);
    const int32_t buffer_slot = static_cast<int32_t>((tag - 1) % kBufferSlots);
    const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
    const int32_t threads = static_cast<int32_t>(item.get_local_range(0));
    const int64_t hv = hidden / kElementsPerVector;
    const int64_t slot_off = static_cast<int64_t>(buffer_slot) * slot_stride;
    const auto* in_row =
        reinterpret_cast<const PayloadVector*>(input) +
        static_cast<int64_t>(row) * hv;

    // Step 1: Load local vector into registers and push directly to (kWorld-1) peers.
    PayloadVector my_vec[kVecPerThread];
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        const PayloadVector val = in_row[v];
        my_vec[i] = val;
#pragma unroll
        for (int32_t step = 1; step < kWorld; ++step) {
          const int32_t dst = (rank + step) % kWorld;
          const int32_t pslot = (rank < dst) ? rank : (rank - 1);
          auto* dst_base = reinterpret_cast<scalar_t*>(rank_buffers[dst]) +
                           slot_off +
                           static_cast<int64_t>(pslot) * total_numel;
          auto* inbox = reinterpret_cast<PayloadVector*>(dst_base) +
                        static_cast<int64_t>(row) * hv;
          store_remote_vec<kCacheMode>(inbox + v, val);
        }
      }
    }
    release_remote_writes<kCacheMode>();

    // Step 2: Single cross-GPU barrier (regions 0..1, disjoint from two-shot 2..5).
    const int64_t reg_off = static_cast<int64_t>(buffer_slot) *
                            static_cast<int64_t>(kWorld) * kMaxWorkGroups;
    item.barrier(sycl::access::fence_space::local_space);
    if (tid < kWorld && tid != rank) {
      pre_signal_fence<kCacheMode>();
      auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[tid]);
      store_sig<kCacheMode>(
          peer_pad + reg_off + static_cast<int64_t>(rank) * kMaxWorkGroups +
              row,
          tag);
      auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
      wait_sig<kCacheMode>(
          local_pad + reg_off + static_cast<int64_t>(tid) * kMaxWorkGroups +
              row,
          tag);
    }
    post_wait_acquire<kCacheMode>(item);

    // Step 3: Local deterministic reduction (rank 0..kWorld-1) + residual + RMSNorm.
    const auto* res_row =
        reinterpret_cast<const PayloadVector*>(residual) +
        static_cast<int64_t>(row) * hv;
    auto* rout =
        reinterpret_cast<PayloadVector*>(residual_out) +
        static_cast<int64_t>(row) * hv;
    auto* nout =
        reinterpret_cast<PayloadVector*>(norm_out) +
        static_cast<int64_t>(row) * hv;
    const auto* w = reinterpret_cast<const PayloadVector*>(weight);
    const scalar_t* local_slot = local_buffer + slot_off;

    PayloadVector hreg[kVecPerThread];
    float sq = 0.f;
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        float sums[kElementsPerVector] = {};
#pragma unroll
        for (int32_t src_rank = 0; src_rank < kWorld; ++src_rank) {
          PayloadVector pv;
          if (src_rank == rank) {
            pv = my_vec[i];
          } else {
            const int32_t pslot =
                (src_rank < rank) ? src_rank : (src_rank - 1);
            const auto* src =
                reinterpret_cast<const PayloadVector*>(
                    local_slot + static_cast<int64_t>(pslot) * total_numel) +
                static_cast<int64_t>(row) * hv;
            pv = load_inbox_vec<kCacheMode>(src + v);
          }
          scalar_t vals[kElementsPerVector];
          unpack_payload<scalar_t>(pv, vals);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            sums[l] += static_cast<float>(vals[l]);
        }
        scalar_t rv[kElementsPerVector];
        unpack_payload<scalar_t>(res_row[v], rv);
        scalar_t h[kElementsPerVector];
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l) {
          const scalar_t reduced = static_cast<scalar_t>(sums[l]);
          h[l] = static_cast<scalar_t>(
              static_cast<float>(reduced) + static_cast<float>(rv[l]));
          const float f = static_cast<float>(h[l]);
          sq += f * f;
        }
        hreg[i] = pack_payload<scalar_t>(h);
        rout[v] = hreg[i];
      }
    }

    auto partials_ptr =
        sycl::ext::oneapi::group_local_memory_for_overwrite<SqPartials>(
            item.get_group());
    SqPartials& partials = *partials_ptr;
    const float sg_sq =
        sycl::reduce_over_group(item.get_sub_group(), sq, sycl::plus<float>());
    if (item.get_sub_group().get_local_linear_id() == 0)
      partials.v[item.get_sub_group().get_group_linear_id()] = sg_sq;
    item.barrier(sycl::access::fence_space::local_space);
    float total_sq = 0.f;
    const int32_t num_sg = (threads + kSubgroupSize - 1) / kSubgroupSize;
    for (int32_t k = 0; k < num_sg; ++k) total_sq += partials.v[k];
    const float rs = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);

#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        scalar_t h[kElementsPerVector], wv[kElementsPerVector],
            nv[kElementsPerVector];
        unpack_payload<scalar_t>(hreg[i], h);
        unpack_payload<scalar_t>(w[v], wv);
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l)
          nv[l] = static_cast<scalar_t>(
              static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
        nout[v] = pack_payload<scalar_t>(nv);
      }
    }

    if (tid == 0) {
      store_iteration_tag(iteration_flag, tag + 1);
    }
  }
};

// ============================================================================
// v9: Fused Two-Shot AllReduce + Residual Add + RMSNorm (Fast & Generic)
// ============================================================================
template <typename scalar_t, int32_t kWorld, int32_t kVecPerThread, int32_t kCacheMode = 0>
struct SdecTwoShotAllReduceRmsFastKernel {
  TwoShotBase<scalar_t> base;
  const scalar_t* residual;
  const scalar_t* weight;
  scalar_t* norm_out;
  float eps;
  int64_t hidden;
  int64_t rows_per_chunk;
  int64_t* iteration_state;

  static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    const int32_t group = static_cast<int32_t>(item.get_group(0));
    int64_t* iteration_flag = iteration_state + group * kGraphIterationStride;
    const uint32_t tag = load_iteration_tag(iteration_flag);
    const int32_t buffer_slot = static_cast<int32_t>((tag - 1) % kBufferSlots);
    const int32_t rank = base.rank;
    const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
    const int32_t threads = static_cast<int32_t>(item.get_local_range(0));
    const int64_t hv = hidden / kElementsPerVector;
    const int64_t own_row = static_cast<int64_t>(rank) * rows_per_chunk + group;
    const int64_t slot_off = static_cast<int64_t>(buffer_slot) * base.slot_stride;
    const int64_t chunk_numel = base.chunk_numel;
    const int64_t input_region_numel = base.input_region_numel;
    const int64_t scalar_region = 2 * input_region_numel;
    const auto* rank_bufs = base.rank_buffers;
    const auto* sig_pads = base.signal_pads;
    const bool is_peer_lane = (tid < kWorld && tid != rank);

    // Phase 1: interleaved peer push
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        for (int32_t step = 1; step < kWorld; ++step) {
          const int32_t dst = (rank + step) % kWorld;
          const auto* src = reinterpret_cast<const PayloadVector*>(base.input) +
                            (dst * rows_per_chunk + group) * hv;
          auto* dst_base = reinterpret_cast<scalar_t*>(rank_bufs[dst]) +
                           slot_off + static_cast<int64_t>(rank) * chunk_numel;
          auto* inbox = reinterpret_cast<PayloadVector*>(dst_base) + group * hv;
          store_remote_vec<kCacheMode>(inbox + v, src[v]);
        }
      }
    }
    release_remote_writes<kCacheMode>();

    // Barrier 0
    const int64_t reg0_off =
        (kBufferSlots + static_cast<int64_t>(buffer_slot) * 2) *
        static_cast<int64_t>(kWorld) * kMaxWorkGroups;
    item.barrier(sycl::access::fence_space::local_space);
    if (is_peer_lane) {
      pre_signal_fence<kCacheMode>();
      auto* peer_pad = reinterpret_cast<uint32_t*>(sig_pads[tid]);
      store_sig<kCacheMode>(
          peer_pad + reg0_off + static_cast<int64_t>(rank) * kMaxWorkGroups +
              group,
          tag);
      auto* local_pad = reinterpret_cast<uint32_t*>(sig_pads[rank]);
      wait_sig<kCacheMode>(
          local_pad + reg0_off + static_cast<int64_t>(tid) * kMaxWorkGroups +
              group,
          tag);
    }
    post_wait_acquire<kCacheMode>(item);

    // Phase 2: reduce + residual add + push sums
    auto* residual_out = reinterpret_cast<PayloadVector*>(base.output);
    auto* nout = reinterpret_cast<PayloadVector*>(norm_out);
    const auto* res_row =
        reinterpret_cast<const PayloadVector*>(residual) + own_row * hv;
    scalar_t* local_slot = base.local_buffer + slot_off;
    PayloadVector hreg[kVecPerThread];
    float sq = 0.f;
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        float sums[kElementsPerVector] = {};
        for (int32_t src_rank = 0; src_rank < kWorld; ++src_rank) {
          PayloadVector pv;
          if (src_rank == rank) {
            const auto* src =
                reinterpret_cast<const PayloadVector*>(base.input) +
                own_row * hv;
            pv = src[v];
          } else {
            const auto* src =
                reinterpret_cast<const PayloadVector*>(
                    local_slot +
                    static_cast<int64_t>(src_rank) * chunk_numel) +
                group * hv;
            pv = load_inbox_vec<kCacheMode>(src + v);
          }
          scalar_t vals[kElementsPerVector];
          unpack_payload<scalar_t>(pv, vals);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            sums[l] += static_cast<float>(vals[l]);
        }
        scalar_t rv[kElementsPerVector];
        unpack_payload<scalar_t>(res_row[v], rv);
        scalar_t h[kElementsPerVector];
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l) {
          const scalar_t reduced = static_cast<scalar_t>(sums[l]);
          h[l] = static_cast<scalar_t>(
              static_cast<float>(reduced) + static_cast<float>(rv[l]));
          const float f = static_cast<float>(h[l]);
          sq += f * f;
        }
        hreg[i] = pack_payload<scalar_t>(h);
        residual_out[own_row * hv + v] = hreg[i];
        for (int32_t step = 1; step < kWorld; ++step) {
          const int32_t d = (rank + step) % kWorld;
          auto* dst_base = reinterpret_cast<scalar_t*>(rank_bufs[d]) +
                           slot_off + input_region_numel +
                           static_cast<int64_t>(rank) * chunk_numel;
          store_remote_vec<kCacheMode>(
              reinterpret_cast<PayloadVector*>(dst_base) + group * hv + v,
              hreg[i]);
        }
      }
    }
    release_remote_writes<kCacheMode>();

    auto partials_ptr =
        sycl::ext::oneapi::group_local_memory_for_overwrite<SqPartials>(
            item.get_group());
    SqPartials& partials = *partials_ptr;
    const float sg_sq =
        sycl::reduce_over_group(item.get_sub_group(), sq, sycl::plus<float>());
    if (item.get_sub_group().get_local_linear_id() == 0)
      partials.v[item.get_sub_group().get_group_linear_id()] = sg_sq;
    item.barrier(sycl::access::fence_space::local_space);
    float total_sq = 0.f;
    const int32_t num_sg = (threads + kSubgroupSize - 1) / kSubgroupSize;
    for (int32_t k = 0; k < num_sg; ++k) total_sq += partials.v[k];
    const float rs = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);

    // Split Barrier 1
    const int64_t reg1_off =
        (kBufferSlots + static_cast<int64_t>(buffer_slot) * 2 + 1) *
        static_cast<int64_t>(kWorld) * kMaxWorkGroups;
    if (is_peer_lane) {
      pre_signal_fence<kCacheMode>();
      uint32_t rs_bits;
      __builtin_memcpy(&rs_bits, &rs, sizeof(uint32_t));
      auto* peer_rs = reinterpret_cast<uint32_t*>(
          reinterpret_cast<PayloadVector*>(
              reinterpret_cast<scalar_t*>(rank_bufs[tid]) + slot_off +
              scalar_region) +
          own_row * kRmsScalarStrideVec);
      store_sig<kCacheMode>(peer_rs, rs_bits);
      fence_ugm_none_gpu();
      auto* peer_pad = reinterpret_cast<uint32_t*>(sig_pads[tid]);
      store_sig<kCacheMode>(
          peer_pad + reg1_off + static_cast<int64_t>(rank) * kMaxWorkGroups +
              group,
          tag);
    }

    const auto* w = reinterpret_cast<const PayloadVector*>(weight);
    PayloadVector wreg[kVecPerThread];
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        wreg[i] = w[v];
        scalar_t h[kElementsPerVector], wv[kElementsPerVector],
            o[kElementsPerVector];
        unpack_payload<scalar_t>(hreg[i], h);
        unpack_payload<scalar_t>(wreg[i], wv);
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l)
          o[l] = static_cast<scalar_t>(
              static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
        hreg[i] = pack_payload<scalar_t>(o);
      }
    }

    if (is_peer_lane) {
      auto* local_pad = reinterpret_cast<uint32_t*>(sig_pads[rank]);
      wait_sig<kCacheMode>(
          local_pad + reg1_off + static_cast<int64_t>(tid) * kMaxWorkGroups +
              group,
          tag);
    }
    post_wait_acquire<kCacheMode>(item);

    // Phase 3: store precomputed local norm_out + gather/normalise peer rows
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) nout[own_row * hv + v] = hreg[i];
    }
    const auto* ssrc =
        reinterpret_cast<const PayloadVector*>(local_slot + scalar_region);
    for (int32_t step = 1; step < kWorld; ++step) {
      const int32_t c = (rank + step) % kWorld;
      const auto* hsrc =
          reinterpret_cast<const PayloadVector*>(
              local_slot + input_region_numel +
              static_cast<int64_t>(c) * chunk_numel) +
          group * hv;
      const int64_t row = static_cast<int64_t>(c) * rows_per_chunk + group;
      const uint32_t peer_rs_bits = load_peer_rs_bits<kCacheMode>(
          reinterpret_cast<const uint32_t*>(ssrc + row * kRmsScalarStrideVec));
      float peer_rs;
      __builtin_memcpy(&peer_rs, &peer_rs_bits, sizeof(float));
      for (int32_t i = 0; i < kVecPerThread; ++i) {
        const int64_t v = tid + static_cast<int64_t>(i) * threads;
        if (v < hv) {
          const PayloadVector packed = load_inbox_vec<kCacheMode>(hsrc + v);
          residual_out[row * hv + v] = packed;
          scalar_t h[kElementsPerVector], wv[kElementsPerVector],
              o[kElementsPerVector];
          unpack_payload<scalar_t>(packed, h);
          unpack_payload<scalar_t>(wreg[i], wv);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            o[l] = static_cast<scalar_t>(
                static_cast<float>(h[l]) * peer_rs * static_cast<float>(wv[l]));
          nout[row * hv + v] = pack_payload<scalar_t>(o);
        }
      }
    }

    if (tid == 0) {
      store_iteration_tag(iteration_flag, tag + 1);
    }
  }
};

template <typename scalar_t>
struct SdecTwoShotAllReduceRmsKernel {
  TwoShotBase<scalar_t> base;
  const scalar_t* residual;
  const scalar_t* weight;
  scalar_t* norm_out;
  float eps;
  int64_t hidden;
  int64_t rows_per_chunk;
  int64_t* iteration_state;

  static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);
  static constexpr int32_t kMaxVecPerThread = 4;

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    auto cur = base;
    const int32_t group = static_cast<int32_t>(item.get_group(0));
    int64_t* iteration_flag = iteration_state + group * kGraphIterationStride;
    cur.tag = load_iteration_tag(iteration_flag);
    cur.buffer_slot = static_cast<int32_t>((cur.tag - 1) % kBufferSlots);
    const int32_t ws = cur.world_size;
    const int32_t rank = cur.rank;
    const int64_t groups = cur.num_work_groups;
    const int64_t tid = static_cast<int64_t>(item.get_local_id(0));
    const int64_t threads = static_cast<int64_t>(item.get_local_range(0));
    const int64_t hv = hidden / kElementsPerVector;

    for (int64_t j = group; j < rows_per_chunk; j += groups) {
      for (int32_t step = 1; step < ws; ++step) {
        const int32_t dst = (rank + step) % ws;
        const auto* src = reinterpret_cast<const PayloadVector*>(cur.input) +
                          (dst * rows_per_chunk + j) * hv;
        auto* inbox =
            reinterpret_cast<PayloadVector*>(cur.peer_inbox(dst, rank)) +
            j * hv;
        for (int64_t v = tid; v < hv; v += threads)
          store_remote_vector(inbox + v, src[v]);
      }
    }
    flush_ugm_sys_release();
    cur.ready_barrier(item, 0);

    auto* residual_out = reinterpret_cast<PayloadVector*>(cur.output);
    const auto* w = reinterpret_cast<const PayloadVector*>(weight);
    auto* nout = reinterpret_cast<PayloadVector*>(norm_out);
    const int64_t scalar_region = 2 * cur.input_region_numel;
    for (int64_t j = group; j < rows_per_chunk; j += groups) {
      const int64_t row = rank * rows_per_chunk + j;
      const auto* res_row =
          reinterpret_cast<const PayloadVector*>(residual) + row * hv;
      PayloadVector hreg[kMaxVecPerThread];
      float sq = 0.f;
#pragma unroll
      for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
        const int64_t v = tid + i * threads;
        if (v < hv) {
          float sums[kElementsPerVector] = {};
          for (int32_t src_rank = 0; src_rank < ws; ++src_rank) {
            const auto* src =
                src_rank == rank
                    ? reinterpret_cast<const PayloadVector*>(cur.input) +
                          row * hv
                    : reinterpret_cast<const PayloadVector*>(
                          cur.local_inbox(src_rank)) +
                          j * hv;
            scalar_t vals[kElementsPerVector];
            unpack_payload<scalar_t>(src[v], vals);
#pragma unroll
            for (int32_t l = 0; l < kElementsPerVector; ++l)
              sums[l] += static_cast<float>(vals[l]);
          }
          scalar_t rv[kElementsPerVector];
          unpack_payload<scalar_t>(res_row[v], rv);
          scalar_t h[kElementsPerVector];
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l) {
            const scalar_t reduced = static_cast<scalar_t>(sums[l]);
            h[l] = static_cast<scalar_t>(
                static_cast<float>(reduced) + static_cast<float>(rv[l]));
            const float f = static_cast<float>(h[l]);
            sq += f * f;
          }
          hreg[i] = pack_payload<scalar_t>(h);
          residual_out[row * hv + v] = hreg[i];
          for (int32_t d = 0; d < ws; ++d) {
            if (d == rank) continue;
            store_remote_vector(
                reinterpret_cast<PayloadVector*>(cur.peer_gather(d, rank)) +
                    j * hv + v,
                hreg[i]);
          }
        }
      }
      auto partials_ptr =
          sycl::ext::oneapi::group_local_memory_for_overwrite<SqPartials>(
              item.get_group());
      SqPartials& partials = *partials_ptr;
      const float sg_sq =
          sycl::reduce_over_group(item.get_sub_group(), sq, sycl::plus<float>());
      if (item.get_sub_group().get_local_linear_id() == 0)
        partials.v[item.get_sub_group().get_group_linear_id()] = sg_sq;
      item.barrier(sycl::access::fence_space::local_space);
      float total_sq = 0.f;
      const int32_t num_sg =
          static_cast<int32_t>((threads + kSubgroupSize - 1) / kSubgroupSize);
      for (int32_t k = 0; k < num_sg; ++k) total_sq += partials.v[k];
      item.barrier(sycl::access::fence_space::local_space);
      if (tid == 0) {
        PayloadVector msg = {};
        __builtin_memcpy(&msg, &total_sq, sizeof(float));
        for (int32_t d = 0; d < ws; ++d) {
          if (d == rank) continue;
          auto* dst = reinterpret_cast<PayloadVector*>(
              cur.peer_slot_base(d) + scalar_region);
          store_remote_vector(dst + row, msg);
        }
      }
      const float rs = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);
#pragma unroll
      for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
        const int64_t v = tid + i * threads;
        if (v < hv) {
          scalar_t h[kElementsPerVector], wv[kElementsPerVector],
              o[kElementsPerVector];
          unpack_payload<scalar_t>(hreg[i], h);
          unpack_payload<scalar_t>(w[v], wv);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            o[l] = static_cast<scalar_t>(
                static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
          nout[row * hv + v] = pack_payload<scalar_t>(o);
        }
      }
    }
    flush_ugm_sys_release();
    cur.ready_barrier(item, 1);

    PayloadVector wreg[kMaxVecPerThread];
#pragma unroll
    for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
      const int64_t v = tid + i * threads;
      if (v < hv) wreg[i] = w[v];
    }
    for (int32_t c = 0; c < ws; ++c) {
      if (c == rank) continue;
      const auto* hsrc =
          reinterpret_cast<const PayloadVector*>(cur.local_gather(c));
      const auto* ssrc = reinterpret_cast<const PayloadVector*>(
          cur.local_slot_base() + scalar_region);
      for (int64_t j = group; j < rows_per_chunk; j += groups) {
        const int64_t row = c * rows_per_chunk + j;
        PayloadVector msg = ssrc[row];
        float total_sq;
        __builtin_memcpy(&total_sq, &msg, sizeof(float));
        const float rs =
            sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
          const int64_t v = tid + i * threads;
          if (v < hv) {
            const PayloadVector packed = hsrc[j * hv + v];
            residual_out[row * hv + v] = packed;
            scalar_t h[kElementsPerVector], wv[kElementsPerVector],
                o[kElementsPerVector];
            unpack_payload<scalar_t>(packed, h);
            unpack_payload<scalar_t>(wreg[i], wv);
#pragma unroll
            for (int32_t l = 0; l < kElementsPerVector; ++l)
              o[l] = static_cast<scalar_t>(
                  static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
            nout[row * hv + v] = pack_payload<scalar_t>(o);
          }
        }
      }
    }

    if (item.get_local_id(0) == 0) {
      store_iteration_tag(iteration_flag, cur.tag + 1);
    }
  }
};

// ============================================================================
// 3-in-1 v2fix: MoE Weighted Gather + Two-Shot AllReduce + Residual + RMSNorm
// ============================================================================
template <typename scalar_t, int32_t kTopK>
inline PayloadVector gather_row_vector(
    const PayloadVector* moe_output_vecs,
    const float* topk_weights,
    const int32_t* row_map,
    int64_t row,
    int64_t v,
    int64_t src_stride_vecs,
    int32_t runtime_topk) {
  constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);
  float acc[kElementsPerVector] = {};
  if constexpr (kTopK > 0) {
    const int64_t base = row * static_cast<int64_t>(kTopK);
    int32_t src_rows[kTopK];
    float weights[kTopK];
    int32_t min_row = 0;
#pragma unroll
    for (int32_t k = 0; k < kTopK; ++k) {
      src_rows[k] = row_map[base + k];
      weights[k] = topk_weights[base + k];
      min_row = sycl::min(min_row, src_rows[k]);
    }
    if (min_row >= 0) {
#pragma unroll
      for (int32_t k = 0; k < kTopK; ++k) {
        scalar_t vals[kElementsPerVector];
        unpack_payload<scalar_t>(
            moe_output_vecs[static_cast<int64_t>(src_rows[k]) *
                                src_stride_vecs +
                            v],
            vals);
        const float w = weights[k];
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l)
          acc[l] = sycl::fma(static_cast<float>(vals[l]), w, acc[l]);
      }
    } else {
#pragma unroll
      for (int32_t k = 0; k < kTopK; ++k) {
        if (src_rows[k] >= 0) {
          scalar_t vals[kElementsPerVector];
          unpack_payload<scalar_t>(
              moe_output_vecs[static_cast<int64_t>(src_rows[k]) *
                                  src_stride_vecs +
                              v],
              vals);
          const float w = weights[k];
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            acc[l] = sycl::fma(static_cast<float>(vals[l]), w, acc[l]);
        }
      }
    }
  } else {
    const int64_t base = row * static_cast<int64_t>(runtime_topk);
    for (int32_t k = 0; k < runtime_topk; ++k) {
      const int32_t src_row = row_map[base + k];
      if (src_row >= 0) {
        const float w = topk_weights[base + k];
        scalar_t vals[kElementsPerVector];
        unpack_payload<scalar_t>(
            moe_output_vecs[static_cast<int64_t>(src_row) * src_stride_vecs + v],
            vals);
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l)
          acc[l] = sycl::fma(static_cast<float>(vals[l]), w, acc[l]);
      }
    }
  }
  scalar_t out[kElementsPerVector];
#pragma unroll
  for (int32_t l = 0; l < kElementsPerVector; ++l)
    out[l] = static_cast<scalar_t>(acc[l]);
  return pack_payload<scalar_t>(out);
}

// ============================================================================
// One-Shot 3-in-1: MoE Weighted Gather + One-Shot AllReduce + Residual + RMS
// ============================================================================
template <typename scalar_t, int32_t kWorld, int32_t kVecPerThread, int32_t kTopK, int32_t kCacheMode = 0>
struct SdecOneShotMoeGatherAllReduceRmsKernel {
  const scalar_t* moe_output;
  const int64_t* rank_buffers;
  const int64_t* signal_pads;
  scalar_t* local_buffer;
  const float* topk_weights;
  const int32_t* row_map;
  const scalar_t* residual;
  const scalar_t* weight;
  scalar_t* norm_out;
  scalar_t* residual_out;
  int64_t total_numel;
  int64_t slot_stride;
  float eps;
  int64_t hidden;
  int64_t src_stride;
  int32_t topk;
  int32_t rank;
  int64_t* iteration_state;

  static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    const int32_t row = static_cast<int32_t>(item.get_group(0));
    int64_t* iteration_flag = iteration_state + row * kGraphIterationStride;
    const uint32_t tag = load_iteration_tag(iteration_flag);
    const int32_t buffer_slot = static_cast<int32_t>((tag - 1) % kBufferSlots);
    const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
    const int32_t threads = static_cast<int32_t>(item.get_local_range(0));
    const int64_t hv = hidden / kElementsPerVector;
    const int64_t src_stride_vecs = src_stride / kElementsPerVector;
    const int64_t slot_off = static_cast<int64_t>(buffer_slot) * slot_stride;
    const auto* moe_vecs = reinterpret_cast<const PayloadVector*>(moe_output);

    // Step 1: Gather 1 row from MoE expert outputs into registers & push to peers.
    PayloadVector my_vec[kVecPerThread];
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        const PayloadVector val = gather_row_vector<scalar_t, kTopK>(
            moe_vecs, topk_weights, row_map, row, v, src_stride_vecs, topk);
        my_vec[i] = val;
#pragma unroll
        for (int32_t step = 1; step < kWorld; ++step) {
          const int32_t dst = (rank + step) % kWorld;
          const int32_t pslot = (rank < dst) ? rank : (rank - 1);
          auto* dst_base = reinterpret_cast<scalar_t*>(rank_buffers[dst]) +
                           slot_off +
                           static_cast<int64_t>(pslot) * total_numel;
          auto* inbox = reinterpret_cast<PayloadVector*>(dst_base) +
                        static_cast<int64_t>(row) * hv;
          store_remote_vec<kCacheMode>(inbox + v, val);
        }
      }
    }
    release_remote_writes<kCacheMode>();

    // Step 2: Single cross-GPU barrier.
    const int64_t reg_off = static_cast<int64_t>(buffer_slot) *
                            static_cast<int64_t>(kWorld) * kMaxWorkGroups;
    item.barrier(sycl::access::fence_space::local_space);
    if (tid < kWorld && tid != rank) {
      pre_signal_fence<kCacheMode>();
      auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[tid]);
      store_sig<kCacheMode>(
          peer_pad + reg_off + static_cast<int64_t>(rank) * kMaxWorkGroups +
              row,
          tag);
      auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
      wait_sig<kCacheMode>(
          local_pad + reg_off + static_cast<int64_t>(tid) * kMaxWorkGroups +
              row,
          tag);
    }
    post_wait_acquire<kCacheMode>(item);

    // Step 3: Local deterministic reduction (rank 0..kWorld-1) + residual + RMSNorm.
    const auto* res_row =
        reinterpret_cast<const PayloadVector*>(residual) +
        static_cast<int64_t>(row) * hv;
    auto* rout =
        reinterpret_cast<PayloadVector*>(residual_out) +
        static_cast<int64_t>(row) * hv;
    auto* nout =
        reinterpret_cast<PayloadVector*>(norm_out) +
        static_cast<int64_t>(row) * hv;
    const auto* w = reinterpret_cast<const PayloadVector*>(weight);
    const scalar_t* local_slot = local_buffer + slot_off;

    PayloadVector hreg[kVecPerThread];
    float sq = 0.f;
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        float sums[kElementsPerVector] = {};
#pragma unroll
        for (int32_t src_rank = 0; src_rank < kWorld; ++src_rank) {
          PayloadVector pv;
          if (src_rank == rank) {
            pv = my_vec[i];
          } else {
            const int32_t pslot =
                (src_rank < rank) ? src_rank : (src_rank - 1);
            const auto* src =
                reinterpret_cast<const PayloadVector*>(
                    local_slot + static_cast<int64_t>(pslot) * total_numel) +
                static_cast<int64_t>(row) * hv;
            pv = load_inbox_vec<kCacheMode>(src + v);
          }
          scalar_t vals[kElementsPerVector];
          unpack_payload<scalar_t>(pv, vals);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            sums[l] += static_cast<float>(vals[l]);
        }
        scalar_t rv[kElementsPerVector];
        unpack_payload<scalar_t>(res_row[v], rv);
        scalar_t h[kElementsPerVector];
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l) {
          const scalar_t reduced = static_cast<scalar_t>(sums[l]);
          h[l] = static_cast<scalar_t>(
              static_cast<float>(reduced) + static_cast<float>(rv[l]));
          const float f = static_cast<float>(h[l]);
          sq += f * f;
        }
        hreg[i] = pack_payload<scalar_t>(h);
        rout[v] = hreg[i];
      }
    }

    auto partials_ptr =
        sycl::ext::oneapi::group_local_memory_for_overwrite<SqPartials>(
            item.get_group());
    SqPartials& partials = *partials_ptr;
    const float sg_sq =
        sycl::reduce_over_group(item.get_sub_group(), sq, sycl::plus<float>());
    if (item.get_sub_group().get_local_linear_id() == 0)
      partials.v[item.get_sub_group().get_group_linear_id()] = sg_sq;
    item.barrier(sycl::access::fence_space::local_space);
    float total_sq = 0.f;
    const int32_t num_sg = (threads + kSubgroupSize - 1) / kSubgroupSize;
    for (int32_t k = 0; k < num_sg; ++k) total_sq += partials.v[k];
    const float rs = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);

#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        scalar_t h[kElementsPerVector], wv[kElementsPerVector],
            nv[kElementsPerVector];
        unpack_payload<scalar_t>(hreg[i], h);
        unpack_payload<scalar_t>(w[v], wv);
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l)
          nv[l] = static_cast<scalar_t>(
              static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
        nout[v] = pack_payload<scalar_t>(nv);
      }
    }

    if (tid == 0) {
      store_iteration_tag(iteration_flag, tag + 1);
    }
  }
};

template <typename scalar_t, int32_t kWorld, int32_t kVecPerThread, int32_t kTopK, int32_t kCacheMode = 0>
struct SdecTwoShotMoeGatherAllReduceRmsFastKernel {
  TwoShotBase<scalar_t> base;
  const float* topk_weights;
  const int32_t* row_map;
  const scalar_t* residual;
  const scalar_t* weight;
  scalar_t* norm_out;
  float eps;
  int64_t hidden;
  int64_t src_stride;
  int64_t rows_per_chunk;
  int32_t topk;
  int64_t* iteration_state;

  static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    const int32_t wg = static_cast<int32_t>(item.get_group(0));
    const int32_t rpc = static_cast<int32_t>(rows_per_chunk);
    const int32_t owner_rank = wg / rpc;
    const int32_t group = wg - owner_rank * rpc;
    const int64_t row = static_cast<int64_t>(wg);
    int64_t* iteration_flag = iteration_state + wg * kGraphIterationStride;
    const uint32_t tag = load_iteration_tag(iteration_flag);
    const int32_t buffer_slot = static_cast<int32_t>((tag - 1) % kBufferSlots);
    const int32_t rank = base.rank;
    const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
    const int32_t threads = static_cast<int32_t>(item.get_local_range(0));
    const int64_t hv = hidden / kElementsPerVector;
    const int64_t src_stride_vecs = src_stride / kElementsPerVector;
    const int64_t slot_off = static_cast<int64_t>(buffer_slot) * base.slot_stride;
    const int64_t chunk_numel = base.chunk_numel;
    const int64_t input_region_numel = base.input_region_numel;
    const int64_t scalar_region = 2 * input_region_numel;
    const auto* rank_bufs = base.rank_buffers;
    const auto* sig_pads = base.signal_pads;
    const auto* moe_vecs = reinterpret_cast<const PayloadVector*>(base.input);
    const int64_t reg0_off =
        (kBufferSlots + static_cast<int64_t>(buffer_slot) * 2) *
        static_cast<int64_t>(kWorld) * kMaxWorkGroups;

    PayloadVector hreg[kVecPerThread];
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        hreg[i] = gather_row_vector<scalar_t, kTopK>(
            moe_vecs, topk_weights, row_map, row, v, src_stride_vecs, topk);
      }
    }

    if (owner_rank != rank) {
      auto* dst_base = reinterpret_cast<scalar_t*>(rank_bufs[owner_rank]) +
                       slot_off + static_cast<int64_t>(rank) * chunk_numel;
      auto* inbox = reinterpret_cast<PayloadVector*>(dst_base) + group * hv;
#pragma unroll
      for (int32_t i = 0; i < kVecPerThread; ++i) {
        const int64_t v = tid + static_cast<int64_t>(i) * threads;
        if (v < hv) store_remote_vec<kCacheMode>(inbox + v, hreg[i]);
      }
      release_remote_writes<kCacheMode>();
      item.barrier(sycl::access::fence_space::local_space);
      if (tid == 0) {
        pre_signal_fence<kCacheMode>();
        auto* peer_pad = reinterpret_cast<uint32_t*>(sig_pads[owner_rank]);
        store_sig<kCacheMode>(
            peer_pad + reg0_off + static_cast<int64_t>(rank) * kMaxWorkGroups +
                group,
            tag);
        store_iteration_tag(iteration_flag, tag + 1);
      }
      return;
    }

    const int64_t own_row = row;
    const bool is_peer_lane = (tid < kWorld && tid != rank);
    if (is_peer_lane) {
      auto* local_pad = reinterpret_cast<uint32_t*>(sig_pads[rank]);
      wait_sig<kCacheMode>(
          local_pad + reg0_off + static_cast<int64_t>(tid) * kMaxWorkGroups +
              group,
          tag);
    }
    post_wait_acquire<kCacheMode>(item);

    auto* residual_out = reinterpret_cast<PayloadVector*>(base.output);
    auto* nout = reinterpret_cast<PayloadVector*>(norm_out);
    const auto* res_row =
        reinterpret_cast<const PayloadVector*>(residual) + own_row * hv;
    scalar_t* local_slot = base.local_buffer + slot_off;
    float sq = 0.f;
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        float sums[kElementsPerVector] = {};
        for (int32_t src_rank = 0; src_rank < kWorld; ++src_rank) {
          scalar_t vals[kElementsPerVector];
          if (src_rank == rank) {
            unpack_payload<scalar_t>(hreg[i], vals);
          } else {
            const auto* src =
                reinterpret_cast<const PayloadVector*>(
                    local_slot + static_cast<int64_t>(src_rank) * chunk_numel) +
                group * hv;
            unpack_payload<scalar_t>(load_inbox_vec<kCacheMode>(src + v), vals);
          }
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            sums[l] += static_cast<float>(vals[l]);
        }
        scalar_t rv[kElementsPerVector];
        unpack_payload<scalar_t>(res_row[v], rv);
        scalar_t h[kElementsPerVector];
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l) {
          const scalar_t reduced = static_cast<scalar_t>(sums[l]);
          h[l] = static_cast<scalar_t>(
              static_cast<float>(reduced) + static_cast<float>(rv[l]));
          const float f = static_cast<float>(h[l]);
          sq += f * f;
        }
        const PayloadVector hpacked = pack_payload<scalar_t>(h);
        hreg[i] = hpacked;
        residual_out[own_row * hv + v] = hpacked;
        for (int32_t step = 1; step < kWorld; ++step) {
          const int32_t d = (rank + step) % kWorld;
          auto* dst_base = reinterpret_cast<scalar_t*>(rank_bufs[d]) +
                           slot_off + input_region_numel +
                           static_cast<int64_t>(rank) * chunk_numel;
          store_remote_vec<kCacheMode>(
              reinterpret_cast<PayloadVector*>(dst_base) + group * hv + v,
              hpacked);
        }
      }
    }
    release_remote_writes<kCacheMode>();

    auto partials_ptr =
        sycl::ext::oneapi::group_local_memory_for_overwrite<SqPartials>(
            item.get_group());
    SqPartials& partials = *partials_ptr;
    const float sg_sq =
        sycl::reduce_over_group(item.get_sub_group(), sq, sycl::plus<float>());
    if (item.get_sub_group().get_local_linear_id() == 0)
      partials.v[item.get_sub_group().get_group_linear_id()] = sg_sq;
    item.barrier(sycl::access::fence_space::local_space);
    float total_sq = 0.f;
    const int32_t num_sg = (threads + kSubgroupSize - 1) / kSubgroupSize;
    for (int32_t k = 0; k < num_sg; ++k) total_sq += partials.v[k];
    const float rs = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);

    const int64_t reg1_off =
        (kBufferSlots + static_cast<int64_t>(buffer_slot) * 2 + 1) *
        static_cast<int64_t>(kWorld) * kMaxWorkGroups;
    if (is_peer_lane) {
      pre_signal_fence<kCacheMode>();
      uint32_t rs_bits;
      __builtin_memcpy(&rs_bits, &rs, sizeof(uint32_t));
      auto* peer_rs = reinterpret_cast<uint32_t*>(
          reinterpret_cast<PayloadVector*>(
              reinterpret_cast<scalar_t*>(rank_bufs[tid]) + slot_off +
              scalar_region) +
          own_row * kRmsScalarStrideVec);
      store_sig<kCacheMode>(peer_rs, rs_bits);
      fence_ugm_none_gpu();
      auto* peer_pad = reinterpret_cast<uint32_t*>(sig_pads[tid]);
      store_sig<kCacheMode>(
          peer_pad + reg1_off + static_cast<int64_t>(rank) * kMaxWorkGroups +
              group,
          tag);
    }

    const auto* w = reinterpret_cast<const PayloadVector*>(weight);
    PayloadVector wreg[kVecPerThread];
#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) {
        const PayloadVector wpacked = w[v];
        wreg[i] = wpacked;
        scalar_t h[kElementsPerVector], wv[kElementsPerVector],
            o[kElementsPerVector];
        unpack_payload<scalar_t>(hreg[i], h);
        unpack_payload<scalar_t>(wpacked, wv);
#pragma unroll
        for (int32_t l = 0; l < kElementsPerVector; ++l)
          o[l] = static_cast<scalar_t>(
              static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
        hreg[i] = pack_payload<scalar_t>(o);
      }
    }

    if (is_peer_lane) {
      auto* local_pad = reinterpret_cast<uint32_t*>(sig_pads[rank]);
      wait_sig<kCacheMode>(
          local_pad + reg1_off + static_cast<int64_t>(tid) * kMaxWorkGroups +
              group,
          tag);
    }
    post_wait_acquire<kCacheMode>(item);

#pragma unroll
    for (int32_t i = 0; i < kVecPerThread; ++i) {
      const int64_t v = tid + static_cast<int64_t>(i) * threads;
      if (v < hv) nout[own_row * hv + v] = hreg[i];
    }
    const auto* ssrc =
        reinterpret_cast<const PayloadVector*>(local_slot + scalar_region);
    for (int32_t step = 1; step < kWorld; ++step) {
      const int32_t c = (rank + step) % kWorld;
      const auto* hsrc =
          reinterpret_cast<const PayloadVector*>(
              local_slot + input_region_numel +
              static_cast<int64_t>(c) * chunk_numel) +
          group * hv;
      const int64_t peer_row = static_cast<int64_t>(c) * rows_per_chunk + group;
      const uint32_t peer_rs_bits = load_peer_rs_bits<kCacheMode>(
          reinterpret_cast<const uint32_t*>(
              ssrc + peer_row * kRmsScalarStrideVec));
      float peer_rs;
      __builtin_memcpy(&peer_rs, &peer_rs_bits, sizeof(float));
#pragma unroll
      for (int32_t i = 0; i < kVecPerThread; ++i) {
        const int64_t v = tid + static_cast<int64_t>(i) * threads;
        if (v < hv) {
          const PayloadVector packed = load_inbox_vec<kCacheMode>(hsrc + v);
          residual_out[peer_row * hv + v] = packed;
          scalar_t h[kElementsPerVector], wv[kElementsPerVector],
              o[kElementsPerVector];
          unpack_payload<scalar_t>(packed, h);
          unpack_payload<scalar_t>(wreg[i], wv);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            o[l] = static_cast<scalar_t>(
                static_cast<float>(h[l]) * peer_rs * static_cast<float>(wv[l]));
          nout[peer_row * hv + v] = pack_payload<scalar_t>(o);
        }
      }
    }

    if (tid == 0) {
      store_iteration_tag(iteration_flag, tag + 1);
    }
  }
};

template <typename scalar_t>
struct SdecTwoShotMoeGatherAllReduceRmsKernel {
  TwoShotBase<scalar_t> base;
  const float* topk_weights;
  const int32_t* row_map;
  const scalar_t* residual;
  const scalar_t* weight;
  scalar_t* norm_out;
  float eps;
  int64_t hidden;
  int64_t src_stride;
  int64_t rows_per_chunk;
  int32_t topk;
  int64_t* iteration_state;

  static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);
  static constexpr int32_t kMaxVecPerThread = 4;

  [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(
      sycl::nd_item<1> item) const {
    auto cur = base;
    const int32_t group = static_cast<int32_t>(item.get_group(0));
    int64_t* iteration_flag = iteration_state + group * kGraphIterationStride;
    cur.tag = load_iteration_tag(iteration_flag);
    cur.buffer_slot = static_cast<int32_t>((cur.tag - 1) % kBufferSlots);
    const int32_t ws = cur.world_size;
    const int32_t rank = cur.rank;
    const int64_t groups = cur.num_work_groups;
    const int64_t tid = static_cast<int64_t>(item.get_local_id(0));
    const int64_t threads = static_cast<int64_t>(item.get_local_range(0));
    const int64_t hv = hidden / kElementsPerVector;
    const int64_t src_stride_vecs = src_stride / kElementsPerVector;
    const auto* moe_vecs = reinterpret_cast<const PayloadVector*>(cur.input);

    for (int64_t j = group; j < rows_per_chunk; j += groups) {
      for (int32_t step = 1; step < ws; ++step) {
        const int32_t dst = (rank + step) % ws;
        const int64_t peer_row = static_cast<int64_t>(dst) * rows_per_chunk + j;
        auto* inbox =
            reinterpret_cast<PayloadVector*>(cur.peer_inbox(dst, rank)) +
            j * hv;
        for (int64_t v = tid; v < hv; v += threads) {
          const PayloadVector gathered = gather_row_vector<scalar_t, 0>(
              moe_vecs, topk_weights, row_map, peer_row, v, src_stride_vecs,
              topk);
          store_remote_vector(inbox + v, gathered);
        }
      }
    }
    flush_ugm_sys_release();
    cur.ready_barrier(item, 0);

    auto* residual_out = reinterpret_cast<PayloadVector*>(cur.output);
    const auto* w = reinterpret_cast<const PayloadVector*>(weight);
    auto* nout = reinterpret_cast<PayloadVector*>(norm_out);
    const int64_t scalar_region = 2 * cur.input_region_numel;
    for (int64_t j = group; j < rows_per_chunk; j += groups) {
      const int64_t row = rank * rows_per_chunk + j;
      const auto* res_row =
          reinterpret_cast<const PayloadVector*>(residual) + row * hv;
      PayloadVector hreg[kMaxVecPerThread];
      float sq = 0.f;
#pragma unroll
      for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
        const int64_t v = tid + i * threads;
        if (v < hv) {
          float sums[kElementsPerVector] = {};
          for (int32_t src_rank = 0; src_rank < ws; ++src_rank) {
            const PayloadVector packed =
                (src_rank == rank)
                    ? gather_row_vector<scalar_t, 0>(
                          moe_vecs, topk_weights, row_map, row, v,
                          src_stride_vecs, topk)
                    : (reinterpret_cast<const PayloadVector*>(
                           cur.local_inbox(src_rank)) +
                       j * hv)[v];
            scalar_t vals[kElementsPerVector];
            unpack_payload<scalar_t>(packed, vals);
#pragma unroll
            for (int32_t l = 0; l < kElementsPerVector; ++l)
              sums[l] += static_cast<float>(vals[l]);
          }
          scalar_t rv[kElementsPerVector];
          unpack_payload<scalar_t>(res_row[v], rv);
          scalar_t h[kElementsPerVector];
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l) {
            const scalar_t reduced = static_cast<scalar_t>(sums[l]);
            h[l] = static_cast<scalar_t>(
                static_cast<float>(reduced) + static_cast<float>(rv[l]));
            const float f = static_cast<float>(h[l]);
            sq += f * f;
          }
          hreg[i] = pack_payload<scalar_t>(h);
          residual_out[row * hv + v] = hreg[i];
          for (int32_t d = 0; d < ws; ++d) {
            if (d == rank) continue;
            store_remote_vector(
                reinterpret_cast<PayloadVector*>(cur.peer_gather(d, rank)) +
                    j * hv + v,
                hreg[i]);
          }
        }
      }
      auto partials_ptr =
          sycl::ext::oneapi::group_local_memory_for_overwrite<SqPartials>(
              item.get_group());
      SqPartials& partials = *partials_ptr;
      const float sg_sq =
          sycl::reduce_over_group(item.get_sub_group(), sq, sycl::plus<float>());
      if (item.get_sub_group().get_local_linear_id() == 0)
        partials.v[item.get_sub_group().get_group_linear_id()] = sg_sq;
      item.barrier(sycl::access::fence_space::local_space);
      float total_sq = 0.f;
      const int32_t num_sg =
          static_cast<int32_t>((threads + kSubgroupSize - 1) / kSubgroupSize);
      for (int32_t k = 0; k < num_sg; ++k) total_sq += partials.v[k];
      item.barrier(sycl::access::fence_space::local_space);
      if (tid == 0) {
        PayloadVector msg = {};
        __builtin_memcpy(&msg, &total_sq, sizeof(float));
        for (int32_t d = 0; d < ws; ++d) {
          if (d == rank) continue;
          auto* dst = reinterpret_cast<PayloadVector*>(
              cur.peer_slot_base(d) + scalar_region);
          store_remote_vector(dst + row, msg);
        }
      }
      const float rs = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);
#pragma unroll
      for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
        const int64_t v = tid + i * threads;
        if (v < hv) {
          scalar_t h[kElementsPerVector], wv[kElementsPerVector],
              o[kElementsPerVector];
          unpack_payload<scalar_t>(hreg[i], h);
          unpack_payload<scalar_t>(w[v], wv);
#pragma unroll
          for (int32_t l = 0; l < kElementsPerVector; ++l)
            o[l] = static_cast<scalar_t>(
                static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
          nout[row * hv + v] = pack_payload<scalar_t>(o);
        }
      }
    }
    flush_ugm_sys_release();
    cur.ready_barrier(item, 1);

    PayloadVector wreg[kMaxVecPerThread];
#pragma unroll
    for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
      const int64_t v = tid + i * threads;
      if (v < hv) wreg[i] = w[v];
    }
    for (int32_t c = 0; c < ws; ++c) {
      if (c == rank) continue;
      const auto* hsrc =
          reinterpret_cast<const PayloadVector*>(cur.local_gather(c));
      const auto* ssrc = reinterpret_cast<const PayloadVector*>(
          cur.local_slot_base() + scalar_region);
      for (int64_t j = group; j < rows_per_chunk; j += groups) {
        const int64_t row = c * rows_per_chunk + j;
        PayloadVector msg = ssrc[row];
        float total_sq;
        __builtin_memcpy(&total_sq, &msg, sizeof(float));
        const float rs =
            sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int32_t i = 0; i < kMaxVecPerThread; ++i) {
          const int64_t v = tid + i * threads;
          if (v < hv) {
            const PayloadVector packed = hsrc[j * hv + v];
            residual_out[row * hv + v] = packed;
            scalar_t h[kElementsPerVector], wv[kElementsPerVector],
                o[kElementsPerVector];
            unpack_payload<scalar_t>(packed, h);
            unpack_payload<scalar_t>(wreg[i], wv);
#pragma unroll
            for (int32_t l = 0; l < kElementsPerVector; ++l)
              o[l] = static_cast<scalar_t>(
                  static_cast<float>(h[l]) * rs * static_cast<float>(wv[l]));
            nout[row * hv + v] = pack_payload<scalar_t>(o);
          }
        }
      }
    }

    if (item.get_local_id(0) == 0) {
      store_iteration_tag(iteration_flag, cur.tag + 1);
    }
  }
};

template <typename scalar_t>
void launch_two_shot_rms_typed(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t capacity_bytes,
    torch::Tensor norm_out,
    torch::Tensor residual_out,
    int64_t rank,
    int64_t world_size,
    sycl::queue& queue,
    int64_t* iteration_state) {
  constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
  const int64_t rows = input.size(0);
  const int64_t hidden = input.size(1);
  TORCH_CHECK(rows >= 1, "xpu_sdec::two_shot_all_reduce_rms: rows must be >= 1");
  TORCH_CHECK(hidden <= 4 * kThreads * elements_per_vector,
              "xpu_sdec::two_shot_all_reduce_rms: hidden too large");
  TORCH_CHECK(hidden % elements_per_vector == 0,
              "xpu_sdec::two_shot_all_reduce_rms: hidden must be a multiple of ",
              elements_per_vector);

  const int64_t input_region_numel = input.numel();
  const int64_t slot_stride = input_region_numel * 3;
  const int64_t needed_bytes =
      slot_stride * kBufferSlots * static_cast<int64_t>(sizeof(scalar_t));
  TORCH_CHECK(capacity_bytes >= needed_bytes,
              "xpu_sdec::two_shot_all_reduce_rms: IPC workspace too small (",
              capacity_bytes,
              " < ",
              needed_bytes,
              ")");

  const int64_t hv = hidden / elements_per_vector;
  const int32_t default_sg = static_cast<int32_t>(
      std::clamp<int64_t>((hv + kSubgroupSize - 1) / kSubgroupSize, 8, 16));
  const int32_t subgroups =
      env_int_clamped("SDEC_RMS_SUBGROUPS_PER_WG", default_sg, 32);
  const int64_t threads = static_cast<int64_t>(subgroups) * kSubgroupSize;
  TORCH_CHECK(
      hv <= 4 * threads,
      "xpu_sdec::two_shot_all_reduce_rms: hidden width exceeds 4 * threads (hv=",
      hv,
      ", threads=",
      threads,
      ")");
  const auto local = sycl::range<1>(threads);

  const int32_t oneshot_mode = env_oneshot_mode();
  const int64_t msg_bytes = input_region_numel * static_cast<int64_t>(sizeof(scalar_t));
  const bool rows_divisible = (rows >= world_size) && (rows % world_size == 0);
  // Auto One-Shot: <= 64 KiB (e.g. M <= 8 @ hidden=4096 bf16, saving 0.55-0.82 ms/step)
  // OR any non-divisible small decode bucket (M=1,2,3,5,6,7).
  const bool use_oneshot =
      (rows <= kMaxWorkGroups) && (hv <= 2 * threads) &&
      ((!rows_divisible && msg_bytes <= 64 * 1024) ||
       (oneshot_mode > 0 && (oneshot_mode == 2 || msg_bytes <= 64 * 1024)));
  if (use_oneshot) {
    const auto os_global = sycl::range<1>(static_cast<size_t>(rows) * threads);
    auto submit_os = [&](auto world_tag, auto vec_tag) {
      constexpr int32_t kW = decltype(world_tag)::value;
      constexpr int32_t kV = decltype(vec_tag)::value;
      submit_1d(
          os_global,
          local,
          queue,
          SdecOneShotAllReduceRmsKernel<scalar_t, kW, kV, 0>{
              input.data_ptr<scalar_t>(),
              rank_buffers.data_ptr<int64_t>(),
              signal_pads.data_ptr<int64_t>(),
              reinterpret_cast<scalar_t*>(static_cast<uintptr_t>(local_data_ptr)),
              residual.data_ptr<scalar_t>(),
              weight.data_ptr<scalar_t>(),
              norm_out.data_ptr<scalar_t>(),
              residual_out.data_ptr<scalar_t>(),
              input_region_numel,
              slot_stride,
              static_cast<float>(eps),
              hidden,
              static_cast<int32_t>(rank),
              iteration_state});
    };
    if (world_size == 4) {
      if (hv <= threads)
        submit_os(std::integral_constant<int32_t, 4>{}, std::integral_constant<int32_t, 1>{});
      else
        submit_os(std::integral_constant<int32_t, 4>{}, std::integral_constant<int32_t, 2>{});
    } else {
      if (hv <= threads)
        submit_os(std::integral_constant<int32_t, 2>{}, std::integral_constant<int32_t, 1>{});
      else
        submit_os(std::integral_constant<int32_t, 2>{}, std::integral_constant<int32_t, 2>{});
    }
    return;
  }

  TORCH_CHECK(rows_divisible,
              "xpu_sdec::two_shot_all_reduce_rms: rows must be divisible by world_size for two-shot");
  const int64_t rows_per_chunk = rows / world_size;
  const int64_t chunk_numel = input.numel() / world_size;
  const int32_t default_groups =
      static_cast<int32_t>(std::min<int64_t>(rows_per_chunk, 32));
  const int32_t requested_groups =
      env_int_clamped("SDEC_RMS_NUM_WG", default_groups, kMaxWorkGroups);
  const int32_t groups =
      static_cast<int32_t>(std::min<int64_t>(requested_groups, rows_per_chunk));

  auto base = TwoShotBase<scalar_t>{
      input.data_ptr<scalar_t>(),
      rank_buffers.data_ptr<int64_t>(),
      signal_pads.data_ptr<int64_t>(),
      reinterpret_cast<scalar_t*>(static_cast<uintptr_t>(local_data_ptr)),
      residual_out.data_ptr<scalar_t>(),
      chunk_numel,
      input_region_numel,
      slot_stride,
      static_cast<int32_t>(rank),
      static_cast<int32_t>(world_size),
      groups,
      0,
      1};
  const auto global = sycl::range<1>(static_cast<size_t>(groups) * threads);

  const bool use_fast = (rows_per_chunk <= groups) && (hv <= 2 * threads) &&
                        (hidden >= kRmsScalarStrideVec * elements_per_vector);
  if (use_fast) {
    auto submit_fast = [&](auto world_tag, auto vec_tag) {
      constexpr int32_t kW = decltype(world_tag)::value;
      constexpr int32_t kV = decltype(vec_tag)::value;
      submit_1d(
          global,
          local,
          queue,
          SdecTwoShotAllReduceRmsFastKernel<scalar_t, kW, kV, 0>{
              base,
              residual.data_ptr<scalar_t>(),
              weight.data_ptr<scalar_t>(),
              norm_out.data_ptr<scalar_t>(),
              static_cast<float>(eps),
              hidden,
              rows_per_chunk,
              iteration_state});
    };
    if (world_size == 4) {
      if (hv <= threads)
        submit_fast(
            std::integral_constant<int32_t, 4>{},
            std::integral_constant<int32_t, 1>{});
      else
        submit_fast(
            std::integral_constant<int32_t, 4>{},
            std::integral_constant<int32_t, 2>{});
    } else {
      if (hv <= threads)
        submit_fast(
            std::integral_constant<int32_t, 2>{},
            std::integral_constant<int32_t, 1>{});
      else
        submit_fast(
            std::integral_constant<int32_t, 2>{},
            std::integral_constant<int32_t, 2>{});
    }
    return;
  }
  submit_1d(
      global,
      local,
      queue,
      SdecTwoShotAllReduceRmsKernel<scalar_t>{
          base,
          residual.data_ptr<scalar_t>(),
          weight.data_ptr<scalar_t>(),
          norm_out.data_ptr<scalar_t>(),
          static_cast<float>(eps),
          hidden,
          rows_per_chunk,
          iteration_state});
}

template <typename scalar_t>
void launch_two_shot_moe_gather_rms_typed(
    const torch::Tensor& moe_output,
    const torch::Tensor& topk_weights,
    const torch::Tensor& row_map,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t capacity_bytes,
    torch::Tensor norm_out,
    torch::Tensor residual_out,
    int64_t rank,
    int64_t world_size,
    sycl::queue& queue,
    int64_t* iteration_state) {
  constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
  const int64_t rows = residual.size(0);
  const int64_t hidden = residual.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t src_stride = moe_output.stride(0);
  TORCH_CHECK(rows >= 1,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: rows must be >= 1");
  TORCH_CHECK(hidden <= 4 * kThreads * elements_per_vector,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: hidden too large");
  TORCH_CHECK(hidden % elements_per_vector == 0,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: hidden alignment");
  TORCH_CHECK(src_stride >= hidden && src_stride % elements_per_vector == 0,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: moe_output stride");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(moe_output.data_ptr()) % kVectorBytes == 0,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: moe_output alignment");
  TORCH_CHECK(topk > 0 && topk <= std::numeric_limits<int32_t>::max(),
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: invalid topk");

  const int64_t input_region_numel = rows * hidden;
  const int64_t slot_stride = input_region_numel * 3;
  const int64_t needed_bytes =
      slot_stride * kBufferSlots * static_cast<int64_t>(sizeof(scalar_t));
  TORCH_CHECK(capacity_bytes >= needed_bytes,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: IPC workspace too small");

  const int64_t hv = hidden / elements_per_vector;
  const int32_t default_sg = static_cast<int32_t>(
      std::clamp<int64_t>((hv + kSubgroupSize - 1) / kSubgroupSize, 8, 16));
  const int32_t subgroups =
      env_int_clamped("SDEC_RMS_SUBGROUPS_PER_WG", default_sg, 32);
  const int64_t threads = static_cast<int64_t>(subgroups) * kSubgroupSize;
  TORCH_CHECK(
      hv <= 4 * threads,
      "xpu_sdec::two_shot_moe_gather_all_reduce_rms: hidden width exceeds 4 * threads (hv=",
      hv,
      ", threads=",
      threads,
      ")");
  const auto local = sycl::range<1>(threads);

  const int32_t oneshot_mode = env_oneshot_mode();
  const int64_t msg_bytes = input_region_numel * static_cast<int64_t>(sizeof(scalar_t));
  const bool rows_divisible = (rows >= world_size) && (rows % world_size == 0);
  const bool use_oneshot =
      (rows <= kMaxWorkGroups) && (hv <= 2 * threads) &&
      ((!rows_divisible && msg_bytes <= 64 * 1024) ||
       (oneshot_mode > 0 && (oneshot_mode == 2 || msg_bytes <= 64 * 1024)));
  if (use_oneshot) {
    const auto os_global = sycl::range<1>(static_cast<size_t>(rows) * threads);
    auto submit_os = [&](auto world_tag, auto vec_tag, auto topk_tag) {
      constexpr int32_t kW = decltype(world_tag)::value;
      constexpr int32_t kV = decltype(vec_tag)::value;
      constexpr int32_t kK = decltype(topk_tag)::value;
      submit_1d(
          os_global,
          local,
          queue,
          SdecOneShotMoeGatherAllReduceRmsKernel<scalar_t, kW, kV, kK, 0>{
              moe_output.data_ptr<scalar_t>(),
              rank_buffers.data_ptr<int64_t>(),
              signal_pads.data_ptr<int64_t>(),
              reinterpret_cast<scalar_t*>(static_cast<uintptr_t>(local_data_ptr)),
              topk_weights.data_ptr<float>(),
              row_map.data_ptr<int32_t>(),
              residual.data_ptr<scalar_t>(),
              weight.data_ptr<scalar_t>(),
              norm_out.data_ptr<scalar_t>(),
              residual_out.data_ptr<scalar_t>(),
              input_region_numel,
              slot_stride,
              static_cast<float>(eps),
              hidden,
              src_stride,
              static_cast<int32_t>(topk),
              static_cast<int32_t>(rank),
              iteration_state});
    };
    auto dispatch_os_topk = [&](auto world_tag, auto vec_tag) {
      if (topk == 8)
        submit_os(world_tag, vec_tag, std::integral_constant<int32_t, 8>{});
      else
        submit_os(world_tag, vec_tag, std::integral_constant<int32_t, 0>{});
    };
    if (world_size == 4) {
      if (hv <= threads)
        dispatch_os_topk(std::integral_constant<int32_t, 4>{}, std::integral_constant<int32_t, 1>{});
      else
        dispatch_os_topk(std::integral_constant<int32_t, 4>{}, std::integral_constant<int32_t, 2>{});
    } else {
      if (hv <= threads)
        dispatch_os_topk(std::integral_constant<int32_t, 2>{}, std::integral_constant<int32_t, 1>{});
      else
        dispatch_os_topk(std::integral_constant<int32_t, 2>{}, std::integral_constant<int32_t, 2>{});
    }
    return;
  }

  TORCH_CHECK(rows_divisible,
              "xpu_sdec::two_shot_moe_gather_all_reduce_rms: rows must be divisible by world_size for two-shot");
  const int64_t rows_per_chunk = rows / world_size;
  const int64_t chunk_numel = input_region_numel / world_size;
  const int32_t default_groups =
      static_cast<int32_t>(std::min<int64_t>(rows_per_chunk, 32));
  const int32_t requested_groups =
      env_int_clamped("SDEC_RMS_NUM_WG", default_groups, kMaxWorkGroups);
  const int32_t groups =
      static_cast<int32_t>(std::min<int64_t>(requested_groups, rows_per_chunk));

  auto base = TwoShotBase<scalar_t>{
      moe_output.data_ptr<scalar_t>(),
      rank_buffers.data_ptr<int64_t>(),
      signal_pads.data_ptr<int64_t>(),
      reinterpret_cast<scalar_t*>(static_cast<uintptr_t>(local_data_ptr)),
      residual_out.data_ptr<scalar_t>(),
      chunk_numel,
      input_region_numel,
      slot_stride,
      static_cast<int32_t>(rank),
      static_cast<int32_t>(world_size),
      groups,
      0,
      1};

  const bool use_fast = (rows <= kMaxWorkGroups) && (rows_per_chunk <= groups) &&
                        (hv <= 2 * threads) &&
                        (hidden >= kRmsScalarStrideVec * elements_per_vector);
  if (use_fast) {
    const auto fast_global = sycl::range<1>(static_cast<size_t>(rows) * threads);
    auto submit_fast = [&](auto world_tag, auto vec_tag, auto topk_tag) {
      constexpr int32_t kW = decltype(world_tag)::value;
      constexpr int32_t kV = decltype(vec_tag)::value;
      constexpr int32_t kK = decltype(topk_tag)::value;
      submit_1d(
          fast_global,
          local,
          queue,
          SdecTwoShotMoeGatherAllReduceRmsFastKernel<scalar_t, kW, kV, kK, 0>{
              base,
              topk_weights.data_ptr<float>(),
              row_map.data_ptr<int32_t>(),
              residual.data_ptr<scalar_t>(),
              weight.data_ptr<scalar_t>(),
              norm_out.data_ptr<scalar_t>(),
              static_cast<float>(eps),
              hidden,
              src_stride,
              rows_per_chunk,
              static_cast<int32_t>(topk),
              iteration_state});
    };
    auto dispatch_topk = [&](auto world_tag, auto vec_tag) {
      if (topk == 8)
        submit_fast(world_tag, vec_tag, std::integral_constant<int32_t, 8>{});
      else
        submit_fast(world_tag, vec_tag, std::integral_constant<int32_t, 0>{});
    };
    if (world_size == 4) {
      if (hv <= threads)
        dispatch_topk(
            std::integral_constant<int32_t, 4>{},
            std::integral_constant<int32_t, 1>{});
      else
        dispatch_topk(
            std::integral_constant<int32_t, 4>{},
            std::integral_constant<int32_t, 2>{});
    } else {
      if (hv <= threads)
        dispatch_topk(
            std::integral_constant<int32_t, 2>{},
            std::integral_constant<int32_t, 1>{});
      else
        dispatch_topk(
            std::integral_constant<int32_t, 2>{},
            std::integral_constant<int32_t, 2>{});
    }
    return;
  }
  const auto global = sycl::range<1>(static_cast<size_t>(groups) * threads);
  submit_1d(
      global,
      local,
      queue,
      SdecTwoShotMoeGatherAllReduceRmsKernel<scalar_t>{
          base,
          topk_weights.data_ptr<float>(),
          row_map.data_ptr<int32_t>(),
          residual.data_ptr<scalar_t>(),
          weight.data_ptr<scalar_t>(),
          norm_out.data_ptr<scalar_t>(),
          static_cast<float>(eps),
          hidden,
          src_stride,
          rows_per_chunk,
          static_cast<int32_t>(topk),
          iteration_state});
}

void validate_ipc_common(
    const char* op_name,
    const torch::Tensor& ref,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t rank,
    int64_t world_size,
    const torch::Tensor& iteration_state) {
  TORCH_CHECK(ref.is_xpu() && ref.is_contiguous(),
              op_name, ": tensor must be contiguous XPU");
  TORCH_CHECK(world_size == 2 || world_size == 4,
              op_name, ": only TP2 / TP4 supported");
  TORCH_CHECK(rank >= 0 && rank < world_size, op_name, ": invalid rank");
  TORCH_CHECK(local_data_ptr != 0, op_name, ": null local_data_ptr");
  TORCH_CHECK(
      rank_buffers.device() == ref.device() &&
          rank_buffers.scalar_type() == at::kLong &&
          rank_buffers.is_contiguous() && rank_buffers.numel() == world_size,
      op_name, ": bad rank_buffers");
  TORCH_CHECK(
      signal_pads.device() == ref.device() &&
          signal_pads.scalar_type() == at::kLong &&
          signal_pads.is_contiguous() && signal_pads.numel() == world_size,
      op_name, ": bad signal_pads");
  TORCH_CHECK(
      iteration_state.device() == ref.device() &&
          iteration_state.scalar_type() == at::kLong &&
          iteration_state.is_contiguous() &&
          iteration_state.numel() == kMaxWorkGroups * kGraphIterationStride,
      op_name,
      ": iteration_state must be contiguous int64 [8192] on ref device");
}

}  // namespace

torch::Tensor two_shot_all_reduce_rms(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t capacity_bytes,
    torch::Tensor norm_out,
    torch::Tensor residual_out,
    int64_t rank,
    int64_t world_size,
    const torch::Tensor& iteration_state) {
  constexpr const char* op_name = "xpu_sdec::two_shot_all_reduce_rms";
  validate_ipc_common(
      op_name, input, rank_buffers, signal_pads, local_data_ptr, rank,
      world_size, iteration_state);
  TORCH_CHECK(input.dim() == 2, op_name, ": input must be [rows, hidden]");
  TORCH_CHECK(
      residual.sizes() == input.sizes() && residual.is_contiguous() &&
          residual.scalar_type() == input.scalar_type() &&
          residual.device() == input.device(),
      op_name, ": residual mismatch");
  TORCH_CHECK(
      residual_out.sizes() == input.sizes() &&
          norm_out.sizes() == input.sizes() && norm_out.is_contiguous() &&
          residual_out.is_contiguous() &&
          norm_out.scalar_type() == input.scalar_type() &&
          residual_out.scalar_type() == input.scalar_type() &&
          norm_out.device() == input.device() &&
          residual_out.device() == input.device(),
      op_name, ": output mismatch");
  TORCH_CHECK(
      weight.dim() == 1 && weight.size(0) == input.size(1) &&
          weight.is_contiguous() && weight.scalar_type() == input.scalar_type() &&
          weight.device() == input.device(),
      op_name, ": weight mismatch");
  TORCH_CHECK(
      residual_out.data_ptr() != input.data_ptr() &&
          norm_out.data_ptr() != input.data_ptr(),
      op_name, ": outputs must not alias input");

  c10::DeviceGuard guard(input.device());
  sycl::queue& queue =
      c10::xpu::getCurrentXPUStream(input.device().index()).queue();
  auto* state = iteration_state.data_ptr<int64_t>();
  AT_DISPATCH_SWITCH(
      input.scalar_type(),
      op_name,
      AT_DISPATCH_CASE(
          at::kBFloat16,
          [&]() {
            launch_two_shot_rms_typed<scalar_t>(
                input, residual, weight, eps, rank_buffers, signal_pads,
                local_data_ptr, capacity_bytes, norm_out, residual_out, rank,
                world_size, queue, state);
          });
      AT_DISPATCH_CASE(
          at::kHalf,
          [&]() {
            launch_two_shot_rms_typed<scalar_t>(
                input, residual, weight, eps, rank_buffers, signal_pads,
                local_data_ptr, capacity_bytes, norm_out, residual_out, rank,
                world_size, queue, state);
          }));
  return norm_out;
}

torch::Tensor two_shot_moe_gather_all_reduce_rms(
    const torch::Tensor& moe_output,
    const torch::Tensor& topk_weights,
    const torch::Tensor& unpermuted_row_to_permuted_row,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t capacity_bytes,
    torch::Tensor norm_out,
    torch::Tensor residual_out,
    int64_t rank,
    int64_t world_size,
    const torch::Tensor& iteration_state) {
  constexpr const char* op_name = "xpu_sdec::two_shot_moe_gather_all_reduce_rms";
  validate_ipc_common(
      op_name, residual, rank_buffers, signal_pads, local_data_ptr, rank,
      world_size, iteration_state);
  TORCH_CHECK(residual.dim() == 2, op_name, ": residual must be [rows, hidden]");
  TORCH_CHECK(
      moe_output.dim() == 2 && moe_output.device() == residual.device() &&
          moe_output.scalar_type() == residual.scalar_type() &&
          moe_output.stride(1) == 1 && moe_output.size(1) == residual.size(1),
      op_name, ": bad moe_output");
  TORCH_CHECK(
      topk_weights.dim() == 2 && topk_weights.is_contiguous() &&
          topk_weights.scalar_type() == at::kFloat &&
          topk_weights.device() == residual.device() &&
          topk_weights.size(0) == residual.size(0),
      op_name, ": bad topk_weights");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.sizes() == topk_weights.sizes() &&
          unpermuted_row_to_permuted_row.is_contiguous() &&
          unpermuted_row_to_permuted_row.scalar_type() == at::kInt &&
          unpermuted_row_to_permuted_row.device() == residual.device(),
      op_name, ": bad unpermuted_row_to_permuted_row");
  TORCH_CHECK(
      residual_out.sizes() == residual.sizes() &&
          norm_out.sizes() == residual.sizes() && norm_out.is_contiguous() &&
          residual_out.is_contiguous() &&
          norm_out.scalar_type() == residual.scalar_type() &&
          residual_out.scalar_type() == residual.scalar_type() &&
          norm_out.device() == residual.device() &&
          residual_out.device() == residual.device(),
      op_name, ": output mismatch");
  TORCH_CHECK(
      weight.dim() == 1 && weight.size(0) == residual.size(1) &&
          weight.is_contiguous() &&
          weight.scalar_type() == residual.scalar_type() &&
          weight.device() == residual.device(),
      op_name, ": weight mismatch");
  TORCH_CHECK(
      residual_out.data_ptr() != moe_output.data_ptr() &&
          norm_out.data_ptr() != moe_output.data_ptr(),
      op_name, ": outputs must not alias moe_output");

  c10::DeviceGuard guard(residual.device());
  sycl::queue& queue =
      c10::xpu::getCurrentXPUStream(residual.device().index()).queue();
  auto* state = iteration_state.data_ptr<int64_t>();
  AT_DISPATCH_SWITCH(
      residual.scalar_type(),
      op_name,
      AT_DISPATCH_CASE(
          at::kBFloat16,
          [&]() {
            launch_two_shot_moe_gather_rms_typed<scalar_t>(
                moe_output, topk_weights, unpermuted_row_to_permuted_row,
                residual, weight, eps, rank_buffers, signal_pads,
                local_data_ptr, capacity_bytes, norm_out, residual_out, rank,
                world_size, queue, state);
          });
      AT_DISPATCH_CASE(
          at::kHalf,
          [&]() {
            launch_two_shot_moe_gather_rms_typed<scalar_t>(
                moe_output, topk_weights, unpermuted_row_to_permuted_row,
                residual, weight, eps, rank_buffers, signal_pads,
                local_data_ptr, capacity_bytes, norm_out, residual_out, rank,
                world_size, queue, state);
          }));
  return norm_out;
}

}  // namespace vllm::sdec
