// SPDX-License-Identifier: Apache-2.0
// Fused MXFP4 input quantisation + MoE hidden-state remap + decode plan
// using Xe3p dnscl hardware FP4 quantisation (mxfp4_quant_group32).
// Defined in vllm::sdec namespace so it never collides with vllm-xpu-kernels.

#include <sycl/sycl.hpp>
#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <cstdint>

// Inlined from legacy remap_common.h so specialized_decode is self-contained.
namespace vllm::moe {

static inline int to_local_expert_id(
    int global_expert_id, const int* expert_map) {
  if (global_expert_id < 0) {
    return -1;
  }
  return expert_map == nullptr ? global_expert_id
                               : expert_map[global_expert_id];
}

constexpr int kPlanRowBits = 21;

inline void expert_prefix_scan(
    const sycl::nd_item<1>& item,
    const int* counts,
    const int n,
    int32_t* raw,
    int32_t* pad,
    int* plan = nullptr) {
  const int lid = item.get_local_id(0);
  const int lr = item.get_local_range(0);
  const int per = (n + lr - 1) / lr;
  const int begin = sycl::min(n, lid * per);
  const int end = sycl::min(n, begin + per);
  constexpr uint64_t kMask = (uint64_t(1) << kPlanRowBits) - 1;
  const int pad_shift = plan != nullptr ? kPlanRowBits : 32;
  uint64_t sum = 0;
  for (int i = begin; i < end; ++i) {
    const uint32_t c = counts[i];
    raw[i] = c;
    sum += (static_cast<uint64_t>((c + 3) & ~3u) << pad_shift) | c;
    if (plan != nullptr) sum += uint64_t(c > 0) << (2 * kPlanRowBits);
  }
  const uint64_t excl = sycl::exclusive_scan_over_group(
      item.get_group(), sum, sycl::plus<uint64_t>());
  uint32_t r, p;
  int slot = 0;
  if (plan != nullptr) {
    r = static_cast<uint32_t>(excl & kMask);
    p = static_cast<uint32_t>((excl >> kPlanRowBits) & kMask);
    slot = static_cast<int>(excl >> (2 * kPlanRowBits));
  } else {
    r = static_cast<uint32_t>(excl);
    p = static_cast<uint32_t>(excl >> 32);
  }
  for (int i = begin; i < end; ++i) {
    const uint32_t c = raw[i];
    raw[i] = r;
    if (pad != nullptr) {
      pad[i] = p;
    }
    if (plan != nullptr && c > 0) {
      reinterpret_cast<sycl::vec<int, 4>*>(plan)[slot++] =
          sycl::vec<int, 4>(i, int(r), int(p), int(c));
    }
    r += c;
    p += (c + 3) & ~3u;
  }
  if (lid == lr - 1) {
    raw[n] = r;
    if (pad != nullptr) {
      pad[n] = p;
    }
    if (plan != nullptr) {
      plan[4 * n] = slot;
      plan[4 * n + 1] = 0;
    }
  }
  sycl::group_barrier(item.get_group());
}

}  // namespace vllm::moe
#include "quantization/fp4/mxfp4_quant.h"
#include "quantization/moe_scale_layout.h"
#include "quantization/utils.h"
#include "sdec_ops.h"

namespace vllm::sdec {

namespace {

constexpr int kRemapQuantMaxPairs = 512;
constexpr int kMxGroup = 32;
constexpr int kRemapQuantMaxExperts = 1024;

struct SdecRemapQuantArgs {
  sycl::queue* queue;
  const void* hidden;
  uint8_t* out_q;
  uint8_t* out_scales;
  const int* expert_map;
  int* u2p;
  int* rows_per_expert;
  int* expert_scale_desc;
  int* expert_plan;
  const void* topk_ids;
  bool topk_ids_int32;
  int num_rows;
  int hidden_size;
  int top_k;
  int local_experts_num;
};

template <int TopK>
class SdecRemapQuantMxfp4 {
 public:
  static constexpr int kSubGroup = 32;
  static constexpr int kMaxSubGroups = 32;

  static sycl::nd_range<1> get_nd_range(int num_rows, int hidden_size) {
    sycl::range<1> local(hidden_size / kMxGroup + kSubGroup);
    return sycl::nd_range<1>(local * sycl::range<1>(num_rows), local);
  }

  static int slm_size(int num_rows, int local_experts_num) {
    auto r4 = [](int x) { return (x + 3) & ~3; };
    const int pairs = num_rows * TopK;
    return 2 * r4(local_experts_num + 1) + r4(pairs) + r4(TopK) + kMaxSubGroups;
  }

  SdecRemapQuantMxfp4(
      sycl::local_accessor<int32_t, 1> slm, const SdecRemapQuantArgs& a)
      : slm(slm),
        hidden(a.hidden),
        out_q(a.out_q),
        out_scales(a.out_scales),
        expert_map(a.expert_map),
        u2p(a.u2p),
        rows_per_expert(a.rows_per_expert),
        desc(a.expert_scale_desc),
        plan(a.expert_plan),
        topk_ids(a.topk_ids),
        topk_ids_int32(a.topk_ids_int32),
        num_rows(a.num_rows),
        hidden_size(a.hidden_size),
        E(a.local_experts_num) {}

  void operator()
      [[sycl::reqd_sub_group_size(kSubGroup)]] (sycl::nd_item<1> item) const {
    const int lid = item.get_local_id(0);
    const int lr = item.get_local_range(0);
    const int row = item.get_group(0);
    const int pairs = num_rows * TopK;
    auto r4 = [](int x) { return (x + 3) & ~3; };

    int32_t* cum = static_cast<int32_t*>(
        slm.template get_multi_ptr<sycl::access::decorated::no>().get());
    int32_t* pad_cum = cum + r4(E + 1);
    int32_t* pe = pad_cum + r4(E + 1);
    int32_t* prank = pe + r4(pairs);
    int32_t* tot = prank + r4(TopK);

    const bool owner = lid >= kSubGroup;
    const int blk = lid - kSubGroup;
    vec_n_t<uint32_t, 4> packed{};
    uint8_t scale_byte = 0;
    if (owner) {
      vec_n_t<at::BFloat16, 8> hv[4];
      const auto* hp =
          reinterpret_cast<const vec_n_t<at::BFloat16, 8>*>(hidden) +
          (static_cast<int64_t>(row) * hidden_size / 8) + blk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) hv[j] = hp[j];
      const float y_s = vllm::mxfp4::mxfp4_quant_group32<at::BFloat16>(
          hv, true, 1e-10f, packed);
      scale_byte = vllm::MoEScaleLayout::encode(y_s);
    }

    for (int i = lid; i < E; i += lr) cum[i] = 0;
    if (topk_ids_int32 && (pairs & 3) == 0) {
      const sycl::int4* ids4 = reinterpret_cast<const sycl::int4*>(topk_ids);
      for (int q4 = lid; q4 < pairs / 4; q4 += lr) {
        const sycl::int4 v = ids4[q4];
        reinterpret_cast<sycl::int4*>(pe)[q4] = sycl::int4(
            vllm::moe::to_local_expert_id(v.x(), expert_map),
            vllm::moe::to_local_expert_id(v.y(), expert_map),
            vllm::moe::to_local_expert_id(v.z(), expert_map),
            vllm::moe::to_local_expert_id(v.w(), expert_map));
      }
    } else {
      for (int q = lid; q < r4(pairs); q += lr) {
        int g = -2;
        if (q < pairs) {
          g = topk_ids_int32
                  ? reinterpret_cast<const int32_t*>(topk_ids)[q]
                  : static_cast<int>(
                        reinterpret_cast<const int64_t*>(topk_ids)[q]);
          g = vllm::moe::to_local_expert_id(g, expert_map);
        }
        pe[q] = g;
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    int lei[TopK];
#pragma unroll
    for (int i = 0; i < TopK; ++i) lei[i] = pe[row * TopK + i];

    for (int q = lid; q < pairs; q += lr) {
      const int e = pe[q];
      if (e != -1) {
        sycl::atomic_ref<
            int,
            sycl::memory_order_relaxed,
            sycl::memory_scope_work_group,
            sycl::access::address_space::local_space>(cum[e])
            .fetch_add(1);
      }
    }
    {
      auto sg = item.get_sub_group();
      const int sub = lid & 15;
      const int groups = lr >> 4;
      const sycl::int4* pe4 = reinterpret_cast<const sycl::int4*>(pe);
      for (int g = lid >> 4; g < ((TopK + groups - 1) / groups) * groups;
           g += groups) {
        const int p = g < TopK ? (row * TopK + g) : 0;
        const int e = g < TopK ? pe[p] : -3;
        int cnt = 0;
        for (int k = sub; 4 * k < p; k += 16) {
          const sycl::int4 v = pe4[k];
          cnt += (4 * k + 0 < p) & (v.x() == e);
          cnt += (4 * k + 1 < p) & (v.y() == e);
          cnt += (4 * k + 2 < p) & (v.z() == e);
          cnt += (4 * k + 3 < p) & (v.w() == e);
        }
#pragma unroll
        for (int o = 8; o >= 1; o >>= 1)
          cnt += sycl::permute_group_by_xor(sg, cnt, o);
        if (sub == 0 && g < TopK) prank[g] = cnt;
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    {
      const int per = (E + lr - 1) / lr;
      const int begin = sycl::min(E, lid * per);
      const int end = sycl::min(E, begin + per);
      auto sg = item.get_sub_group();
      const int sg_id = sg.get_group_linear_id();
      const int n_sg = sg.get_group_linear_range();
      const int lane = sg.get_local_linear_id();
      uint32_t w = 0;
      for (int i = begin; i < end; ++i) {
        const uint32_t c = cum[i];
        w += c | (r4(c) << 10) | (uint32_t(c > 0) << 22);
      }
      uint32_t incl = w;
#pragma unroll
      for (int d = 1; d < kSubGroup; d <<= 1) {
        const uint32_t y = sycl::shift_group_right(sg, incl, d);
        if (lane >= d) incl += y;
      }
      if (lane == kSubGroup - 1) tot[sg_id] = incl;
      item.barrier(sycl::access::fence_space::local_space);
      uint32_t base = 0;
      for (int k = 0; k < n_sg; ++k) {
        if (k < sg_id) base += tot[k];
      }
      const uint32_t excl = incl - w + base;
      uint32_t raw = excl & 1023u, pad = (excl >> 10) & 4095u, act = excl >> 22;
      int* plan_row = row == 0 ? plan : nullptr;
      for (int i = begin; i < end; ++i) {
        const uint32_t c = cum[i];
        cum[i] = raw;
        pad_cum[i] = pad;
        if (plan_row != nullptr && c > 0) {
          reinterpret_cast<sycl::vec<int, 4>*>(plan_row)[act++] =
              sycl::vec<int, 4>(i, int(raw), int(pad), int(c));
        }
        raw += c;
        pad += r4(c);
      }
      if (lid == lr - 1) {
        cum[E] = raw;
        pad_cum[E] = pad;
        if (plan_row != nullptr) {
          plan_row[4 * E] = act;
          plan_row[4 * E + 1] = 0;
        }
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    if (row == 0) {
      for (int i = lid; i < E + 1; i += lr) {
        desc[i] = cum[i];
        desc[E + 1 + i] = pad_cum[i];
      }
      for (int i = lid; i < E; i += lr) rows_per_expert[i] = cum[i + 1] - cum[i];
    }

    const int scale_k = hidden_size / kMxGroup;
    if (owner || lid == 0) {
#pragma unroll
      for (int i = 0; i < TopK; ++i) {
        const int e = lei[i];
        if (e == -1) {
          if (lid == 0) u2p[row * TopK + i] = -1;
          continue;
        }
        const int local_row = prank[i];
        const int dest_row = local_row + cum[e];
        if (lid == 0) u2p[row * TopK + i] = dest_row;
        if (!owner) continue;
        reinterpret_cast<vec_n_t<uint32_t, 4>*>(
            out_q + static_cast<int64_t>(dest_row) * (hidden_size / 2))[blk] =
            packed;

        const int ld = pad_cum[e + 1] - pad_cum[e];
        const int rows_e = cum[e + 1] - cum[e];
        const int dst = pad_cum[e] * scale_k + blk * ld + local_row;
        if (rows_e == 1) {
          *reinterpret_cast<uint32_t*>(out_scales + dst) = scale_byte;
        } else {
          out_scales[dst] = scale_byte;
          if (local_row == rows_e - 1) {
            for (int m = rows_e; m < ld; ++m)
              out_scales[dst + (m - local_row)] = 0;
          }
        }
      }
    }
  }

 private:
  sycl::local_accessor<int32_t, 1> slm;
  const void* hidden;
  uint8_t* out_q;
  uint8_t* out_scales;
  const int* expert_map;
  int* u2p;
  int* rows_per_expert;
  int* desc;
  int* plan;
  const void* topk_ids;
  bool topk_ids_int32;
  int num_rows;
  int hidden_size;
  int E;
};

template <int TopK>
void launch_remap_quant_topk(const SdecRemapQuantArgs& a) {
  using K = SdecRemapQuantMxfp4<TopK>;
  a.queue->submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> slm(
        sycl::range<1>(K::slm_size(a.num_rows, a.local_experts_num)), cgh);
    cgh.parallel_for(K::get_nd_range(a.num_rows, a.hidden_size), K{slm, a});
  });
}

}  // namespace

void remap_quant_mxfp4(
    torch::Tensor& hidden_states,
    torch::Tensor& remapped_hidden_states,
    torch::Tensor& remapped_hidden_states_scales,
    const c10::optional<torch::Tensor>& expert_map,
    torch::Tensor& rows_per_expert,
    torch::Tensor& unpermuted_row_to_permuted_row,
    torch::Tensor& topk_ids,
    int64_t local_experts_num,
    torch::Tensor& expert_scale_desc,
    const c10::optional<torch::Tensor>& expert_plan) {
  const at::DeviceGuard device_guard(hidden_states.device());
  TORCH_CHECK(
      hidden_states.scalar_type() == torch::kBFloat16 &&
          hidden_states.is_contiguous() && hidden_states.dim() == 2,
      "xpu_sdec::remap_quant_mxfp4: hidden_states must be contiguous 2-D bf16");
  const int num_rows = static_cast<int>(hidden_states.size(0));
  const int hidden_size = static_cast<int>(hidden_states.size(1));
  TORCH_CHECK(
      topk_ids.dim() == 2 && topk_ids.size(0) == num_rows &&
          topk_ids.is_contiguous() &&
          (topk_ids.scalar_type() == torch::kInt32 ||
           topk_ids.scalar_type() == torch::kInt64),
      "xpu_sdec::remap_quant_mxfp4: bad topk_ids");
  const int top_k = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK(
      hidden_size % (32 * kMxGroup) == 0 &&
          hidden_size / kMxGroup + SdecRemapQuantMxfp4<8>::kSubGroup <= 1024,
      "xpu_sdec::remap_quant_mxfp4: unsupported hidden_size ",
      hidden_size);
  TORCH_CHECK(
      static_cast<int64_t>(num_rows) * top_k <= kRemapQuantMaxPairs,
      "xpu_sdec::remap_quant_mxfp4: too many pairs");
  TORCH_CHECK(
      local_experts_num > 0 && local_experts_num <= kRemapQuantMaxExperts,
      "xpu_sdec::remap_quant_mxfp4: local_experts_num out of range");
  TORCH_CHECK(
      remapped_hidden_states.element_size() == 1 &&
          remapped_hidden_states.is_contiguous() &&
          remapped_hidden_states.numel() ==
              static_cast<int64_t>(num_rows) * top_k * (hidden_size / 2),
      "xpu_sdec::remap_quant_mxfp4: bad remapped_hidden_states");
  TORCH_CHECK(
      remapped_hidden_states_scales.element_size() == 1 &&
          remapped_hidden_states_scales.is_contiguous() &&
          remapped_hidden_states_scales.numel() >=
              (static_cast<int64_t>(num_rows) * top_k +
               3 * local_experts_num) *
                  (hidden_size / kMxGroup),
      "xpu_sdec::remap_quant_mxfp4: bad remapped_hidden_states_scales");
  TORCH_CHECK(
      hidden_states.is_xpu() &&
          remapped_hidden_states.device() == hidden_states.device() &&
          remapped_hidden_states_scales.device() == hidden_states.device() &&
          rows_per_expert.device() == hidden_states.device() &&
          unpermuted_row_to_permuted_row.device() == hidden_states.device() &&
          topk_ids.device() == hidden_states.device() &&
          expert_scale_desc.device() == hidden_states.device(),
      "xpu_sdec::remap_quant_mxfp4: all tensors must be on the same XPU device as hidden_states");
  TORCH_CHECK(
      rows_per_expert.scalar_type() == torch::kInt32 &&
          rows_per_expert.is_contiguous() &&
          rows_per_expert.numel() >= local_experts_num,
      "xpu_sdec::remap_quant_mxfp4: bad rows_per_expert");
  TORCH_CHECK(
      unpermuted_row_to_permuted_row.scalar_type() == torch::kInt32 &&
          unpermuted_row_to_permuted_row.is_contiguous() &&
          unpermuted_row_to_permuted_row.numel() ==
              static_cast<int64_t>(num_rows) * top_k,
      "xpu_sdec::remap_quant_mxfp4: bad unpermuted_row_to_permuted_row");
  TORCH_CHECK(
      expert_scale_desc.scalar_type() == torch::kInt32 &&
          expert_scale_desc.is_contiguous() &&
          expert_scale_desc.numel() >= 2 * (local_experts_num + 1),
      "xpu_sdec::remap_quant_mxfp4: bad expert_scale_desc");
  if (expert_map.has_value()) {
    TORCH_CHECK(
        expert_map->device() == hidden_states.device() &&
            expert_map->scalar_type() == torch::kInt32 &&
            expert_map->is_contiguous(),
        "xpu_sdec::remap_quant_mxfp4: expert_map must be contiguous int32 on hidden_states.device()");
  }
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(remapped_hidden_states.data_ptr()) % 16 == 0,
      "xpu_sdec::remap_quant_mxfp4: remapped_hidden_states must be 16B aligned");
  if (expert_plan.has_value()) {
    TORCH_CHECK(
        expert_plan->device() == hidden_states.device() &&
            expert_plan->scalar_type() == torch::kInt32 &&
            expert_plan->is_contiguous() &&
            expert_plan->numel() >= 4 * (local_experts_num + 1) &&
            reinterpret_cast<uintptr_t>(expert_plan->data_ptr()) % 16 == 0,
        "xpu_sdec::remap_quant_mxfp4: bad expert_plan");
  }

  sycl::queue& queue =
      c10::xpu::getCurrentXPUStream(hidden_states.device().index()).queue();
  int* plan_ptr = expert_plan.has_value()
                      ? reinterpret_cast<int*>(expert_plan->data_ptr())
                      : nullptr;
  int* desc_ptr = reinterpret_cast<int*>(expert_scale_desc.data_ptr());

  if (num_rows == 0) {
    queue.memset(
        rows_per_expert.data_ptr(), 0, local_experts_num * sizeof(int));
    queue.memset(desc_ptr, 0, 2 * (local_experts_num + 1) * sizeof(int));
    if (plan_ptr != nullptr) {
      queue.memset(plan_ptr + 4 * local_experts_num, 0, 2 * sizeof(int));
    }
    return;
  }

  SdecRemapQuantArgs args{
      &queue,
      hidden_states.data_ptr(),
      reinterpret_cast<uint8_t*>(remapped_hidden_states.data_ptr()),
      reinterpret_cast<uint8_t*>(remapped_hidden_states_scales.data_ptr()),
      expert_map.has_value() ? reinterpret_cast<int*>(expert_map->data_ptr())
                             : nullptr,
      reinterpret_cast<int*>(unpermuted_row_to_permuted_row.data_ptr()),
      reinterpret_cast<int*>(rows_per_expert.data_ptr()),
      desc_ptr,
      plan_ptr,
      topk_ids.data_ptr(),
      topk_ids.scalar_type() == torch::kInt32,
      num_rows,
      hidden_size,
      top_k,
      static_cast<int>(local_experts_num)};

  switch (top_k) {
    case 1: launch_remap_quant_topk<1>(args); break;
    case 2: launch_remap_quant_topk<2>(args); break;
    case 4: launch_remap_quant_topk<4>(args); break;
    case 6: launch_remap_quant_topk<6>(args); break;
    case 8: launch_remap_quant_topk<8>(args); break;
    case 10: launch_remap_quant_topk<10>(args); break;
    default:
      TORCH_CHECK(false, "xpu_sdec::remap_quant_mxfp4: unsupported top_k ", top_k);
  }
}

}  // namespace vllm::sdec
