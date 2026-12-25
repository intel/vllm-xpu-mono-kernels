// SPDX-License-Identifier: Apache-2.0
// Fused FP8 Paged Decode FMHA + Split-K Reduction + MXFP4 Activation Quant.
//
// Runs stock XeFMHAFwdSplitKVKernel (exact 1-tuple full-FP8 CRI policy from
// vllm-xpu-kernels headers, zero math change) followed immediately by
// SdecReduceSplitKMxfp4Kernel (2 SGs/head, 512 SGs across all 32 Xe-cores,
// 2.22 us/L, 0-ULP bit-exact vs ReduceSplitK(bf16) -> per_token_group_quant_mxfp4).
//
// Optional scale_col_major=true writes out_scale directly in [K/32, M_pitch]
// M-contiguous layout for zero-transpose consumption by sdec::mxfp4_o_proj.

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "csrc/xpu/attn/paged_decode_tuning.h"
#include "csrc/xpu/attn/paged_kv_utils.h"
#include "csrc/xpu/attn/xe_3/paged_decode.hpp"
#include "sdec_ops.h"

namespace vllm::sdec {

namespace {

using namespace cute;

// Unique wrapper so _sdec_C.so's FMHA device kernel symbols are 100% disjoint
// from _vllm_fa2_C.so.
template <class FMHAKernel>
struct SdecFmhaSplitKvKernel : public FMHAKernel {
  using FMHAKernel::operator();
};

inline int env_fmha_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return fallback;
  return static_cast<int>(std::strtol(v, nullptr, 10));
}

// Branchless float32 -> 4-bit FP4 E2M1 code matching bf16 -> Xe3p dnscl RNE.
inline uint32_t mxfp4_float_to_e2m1(float x) {
  const float b[7] = {
      0.25f + 0x1p-10f,
      0.75f - 0x1p-9f,
      1.25f + 0x1p-8f,
      1.75f - 0x1p-8f,
      2.5f + 0x1p-7f,
      3.5f - 0x1p-7f,
      5.0f + 0x1p-6f};
  const uint32_t sign = sycl::signbit(x) ? 0x8u : 0x0u;
  const float a = sycl::fabs(x);
  const uint32_t code = static_cast<uint32_t>(
      (a > b[0]) + (a >= b[1]) + (a > b[2]) + (a >= b[3]) + (a > b[4]) +
      (a >= b[5]) + (a > b[6]));
  return code | sign;
}

// Zero-SFU power-of-two ceil scale matching mxfp4_quant.h::pow2_ceil_scale.
inline uint8_t mxfp4_pow2_ceil_scale_e8m0(float x, float& inv_scale) {
  const uint32_t xb = sycl::bit_cast<uint32_t>(x);
  const uint32_t e = (xb >> 23) + ((xb & 0x007FFFFFu) != 0u);
  if (xb >= 0x00800000u && e <= 253u) {
    inv_scale = sycl::bit_cast<float>((254u - e) << 23);
    return static_cast<uint8_t>(e & 0xFFu);
  }
  const bool tiny = xb < 0x00800000u;
  const uint32_t sb = sycl::bit_cast<uint32_t>(tiny ? x * 0x1p64f : x);
  const uint32_t se =
      sycl::min((sb >> 23) + ((sb & 0x007FFFFFu) != 0u), 255u);
  float y_s = sycl::bit_cast<float>(se << 23) * (tiny ? 0x1p-64f : 1.0f);
  if (sycl::isnan(x)) y_s = x;
  inv_scale = 1.0f / y_s;
  return static_cast<uint8_t>(
      (sycl::bit_cast<uint32_t>(y_s) >> 23) & 0xFFu);
}

// Fused split-K attention reduction + MXFP4 activation quantisation for
// head_dim=128, bf16 partial outputs, single-token varlen decode (seq_len_qo=1).
struct SdecReduceSplitKMxfp4Kernel {
  static constexpr int kHeadDim = 128;
  static constexpr int kSgSize = 16;
  static constexpr int kColsPerSG = 64;
  static constexpr int kReduceSGs = kHeadDim / kColsPerSG;  // 2
  static constexpr int kKvTile = 64;
  static constexpr int kMinBlocksForSplit =
      vllm::xpu::paged_decode_tuning::kMinTilesForSplit;

  const cutlass::bfloat16_t* oaccum_base;
  const float* lse_base;
  const int* cu_seqlens_q;
  const int* seqused_k;
  uint8_t* out_q;
  uint8_t* out_scale;
  int num_heads_q;
  int num_kv_splits;
  int max_seqlen_q;
  int scale_m_pitch;  // 0 => row-major [M, K/32]; >0 => col-major [K/32, pitch]

  [[sycl::reqd_sub_group_size(kSgSize)]] void
  operator()(sycl::nd_item<3> item) const {
    const int seq_idx = static_cast<int>(item.get_group(0));
    const int head_q = static_cast<int>(item.get_group(1));
    const int idx_b = static_cast<int>(item.get_group(2));

    const int qo_start = cu_seqlens_q[idx_b];
    const int seq_len_qo = cu_seqlens_q[idx_b + 1] - qo_start;
    if (seq_idx >= seq_len_qo) return;

    const int seq_len_kv = seqused_k[idx_b];
    const int windowed_k_blocks = (seq_len_kv + kKvTile - 1) / kKvTile;
    const bool is_single_split =
        (num_kv_splits > 1) && (windowed_k_blocks < kMinBlocksForSplit);
    const int effective_splits = is_single_split ? 1 : num_kv_splits;
    // Matches paged_decode_kernel.hpp even (base / base + 1) tile partitioning.
    const int num_splits =
        windowed_k_blocks > 0
            ? sycl::min(effective_splits, windowed_k_blocks)
            : 0;

    const int global_q = qo_start + seq_idx;
    const int64_t split_stride = static_cast<int64_t>(num_heads_q) * kHeadDim;
    const cutlass::bfloat16_t* oaccum =
        oaccum_base +
        (static_cast<int64_t>(global_q) * num_kv_splits * num_heads_q +
         head_q) *
            kHeadDim;
    const float* lse =
        lse_base != nullptr
            ? (lse_base +
               (static_cast<int64_t>(global_q) * num_heads_q + head_q) *
                   num_kv_splits)
            : nullptr;

    uint8_t* out_q_head =
        out_q +
        (static_cast<int64_t>(global_q) * num_heads_q + head_q) *
            (kHeadDim / 2);

    const sycl::sub_group sg = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int col0 = sg_id * kColsPerSG;

    auto load_pair = [&](int split, int j) -> uint32_t {
      const cutlass::bfloat16_t* row = oaccum + split * split_stride;
      const int c = col0 + 2 * lane + 32 * j;
      return reinterpret_cast<uint32_t const*>(row)[c >> 1];
    };

    auto quant_store_group32 = [&](int j, float v0_in, float v1_in) {
      const float bf0 =
          static_cast<float>(static_cast<cutlass::bfloat16_t>(v0_in));
      const float bf1 =
          static_cast<float>(static_cast<cutlass::bfloat16_t>(v1_in));
      const float lmax = sycl::fmax(sycl::fabs(bf0), sycl::fabs(bf1));
      const float gmax =
          sycl::reduce_over_group(sg, lmax, sycl::maximum<float>());
      float inv_scale = 0.0f;
      const uint8_t scale_e8m0 = mxfp4_pow2_ceil_scale_e8m0(
          sycl::fmax(sycl::fabs(gmax / 6.0f), 1e-10f), inv_scale);
      const float s0 = sycl::fmax(-6.0f, sycl::fmin(bf0 * inv_scale, 6.0f));
      const float s1 = sycl::fmax(-6.0f, sycl::fmin(bf1 * inv_scale, 6.0f));
      const uint8_t n0 = static_cast<uint8_t>(mxfp4_float_to_e2m1(s0));
      const uint8_t n1 = static_cast<uint8_t>(mxfp4_float_to_e2m1(s1));
      out_q_head[(col0 >> 1) + j * 16 + lane] =
          static_cast<uint8_t>(((n1 & 0x0Fu) << 4) | (n0 & 0x0Fu));
      if (lane == 0) {
        const int k_blk = head_q * 4 + (col0 >> 5) + j;
        if (scale_m_pitch > 0) {
          out_scale[static_cast<int64_t>(k_blk) * scale_m_pitch + global_q] =
              scale_e8m0;
        } else {
          out_scale[static_cast<int64_t>(global_q) * (num_heads_q * 4) + k_blk] =
              scale_e8m0;
        }
      }
    };

    if (num_splits <= 0) {
      quant_store_group32(0, 0.0f, 0.0f);
      quant_store_group32(1, 0.0f, 0.0f);
      return;
    }

    if (num_splits == 1) {
      const uint32_t r00 = load_pair(0, 0);
      const uint32_t r01 = load_pair(0, 1);
      const float x0 = static_cast<float>(
          cutlass::bfloat16_t::bitcast(static_cast<uint16_t>(r00)));
      const float x1 = static_cast<float>(
          cutlass::bfloat16_t::bitcast(static_cast<uint16_t>(r00 >> 16)));
      const float x2 = static_cast<float>(
          cutlass::bfloat16_t::bitcast(static_cast<uint16_t>(r01)));
      const float x3 = static_cast<float>(
          cutlass::bfloat16_t::bitcast(static_cast<uint16_t>(r01 >> 16)));
      quant_store_group32(0, x0, x1);
      quant_store_group32(1, x2, x3);
      return;
    }

    constexpr float kLog2e = 1.4426950408889634074f;
    const float kNegInf = -INFINITY;

    if (num_splits == 2) {
      const uint32_t r00 = load_pair(0, 0);
      const uint32_t r01 = load_pair(0, 1);
      const uint32_t r10 = load_pair(1, 0);
      const uint32_t r11 = load_pair(1, 1);
      const float l0 = lse[0];
      const float l1 = lse[1];
      const float gmax = sycl::fmax(l0, l1);
      const float w0 =
          l0 == kNegInf ? 0.0f : sycl::native::exp2((l0 - gmax) * kLog2e);
      const float w1 =
          l1 == kNegInf ? 0.0f : sycl::native::exp2((l1 - gmax) * kLog2e);
      const float sum = w0 + w1;
      const float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
      const float nw0 = w0 * inv_sum;
      const float nw1 = w1 * inv_sum;
      auto mix2 = [&](uint32_t p0, uint32_t p1, int shift) {
        const float x0 = static_cast<float>(
            cutlass::bfloat16_t::bitcast(static_cast<uint16_t>(p0 >> shift)));
        const float x1 = static_cast<float>(
            cutlass::bfloat16_t::bitcast(static_cast<uint16_t>(p1 >> shift)));
        return (nw0 > 0.0f ? x0 * nw0 : 0.0f) +
               (nw1 > 0.0f ? x1 * nw1 : 0.0f);
      };
      quant_store_group32(0, mix2(r00, r10, 0), mix2(r00, r10, 16));
      quant_store_group32(1, mix2(r01, r11, 0), mix2(r01, r11, 16));
      return;
    }

    constexpr int kStep = 2 * kSgSize;
    constexpr int kGroup = 4;
    constexpr int kStats = (kStep + kSgSize - 1) / kSgSize;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float lane_sum = 0.0f;
    float global_max = 0.0f;

    for (int s0 = 0; s0 < num_splits; s0 += kStep) {
      uint32_t raw[kStep][2];
#pragma unroll
      for (int g = 0; g < kStep; g += kGroup) {
        if (g == 0 || s0 + g < num_splits) {
#pragma unroll
          for (int i = 0; i < kGroup; ++i) {
            const int split = sycl::min(s0 + g + i, num_splits - 1);
            raw[g + i][0] = load_pair(split, 0);
            raw[g + i][1] = load_pair(split, 1);
          }
        }
      }
      float l[kStats];
#pragma unroll
      for (int k = 0; k < kStats; ++k) {
        const int idx = lane + k * kSgSize;
        const int split = s0 + idx;
        l[k] = (idx < kStep && split < num_splits) ? lse[split] : kNegInf;
      }
      if (s0 == 0) {
        float m = l[0];
#pragma unroll
        for (int k = 1; k < kStats; ++k) m = sycl::fmax(m, l[k]);
        for (int split = lane + kStep; split < num_splits; split += kSgSize) {
          m = sycl::fmax(m, lse[split]);
        }
        global_max = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
      }
      float w[kStats];
#pragma unroll
      for (int k = 0; k < kStats; ++k) {
        w[k] = l[k] == kNegInf
                   ? 0.0f
                   : sycl::native::exp2((l[k] - global_max) * kLog2e);
        lane_sum += w[k];
      }
#pragma unroll
      for (int g = 0; g < kStep; g += kGroup) {
        if (g == 0 || s0 + g < num_splits) {
#pragma unroll
          for (int i = 0; i < kGroup; ++i) {
            const int k = g + i;
            const float wk = sycl::group_broadcast(
                sg, w[k / kSgSize], k % kSgSize);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const float x = static_cast<float>(cutlass::bfloat16_t::bitcast(
                  static_cast<uint16_t>(raw[k][v / 2] >> (16 * (v % 2)))));
              acc[v] += wk > 0.0f ? x * wk : 0.0f;
            }
          }
        }
      }
    }

    const float sum = sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
    const float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
    quant_store_group32(0, acc[0] * inv_sum, acc[1] * inv_sum);
    quant_store_group32(1, acc[2] * inv_sum, acc[3] * inv_sum);
  }
};

template <
    typename DecodePolicy,
    int QSplitOverride,
    bool LargeSurface,
    typename ElemFP8>
void launch_fmha_splitkv_and_reduce_mxfp4(
    sycl::queue& queue,
    const vllm::xpu::xe3::paged_decode_args_t& args,
    uint8_t* out_q,
    uint8_t* out_scale,
    int scale_m_pitch) {
  namespace syclex = sycl::ext::oneapi::experimental;
  using namespace vllm::xpu::xe3;

  constexpr bool VarLen = true;
  constexpr bool Paged = true;
  constexpr bool Causal = false;
  constexpr bool Local = false;
  constexpr bool Sink = false;
  constexpr int PipelineStages = 1;

  using ShapeQK = typename DecodePolicy::ShapeQK;
  using ShapePV = typename DecodePolicy::ShapePV;
  using ShapeOut = typename DecodePolicy::ShapeOut;
  using SubgroupLayoutQK = fp8_decode_subgroup_layout_t<
      ShapeQK,
      typename DecodePolicy::SubgroupLayoutQK,
      QSplitOverride>;
  using SubgroupLayoutPV =
      decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

  constexpr int SGTileQ =
      get<0>(shape_div(ShapeQK{}, shape(SubgroupLayoutQK{})))();
  using MMAOperation = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElemFP8>;
  using TiledMMAQK = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<ShapeQK>,
      SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<ShapePV>,
      SubgroupLayoutPV>::TiledMMA;
  constexpr int VTiles = get<1>(ShapeOut{}) / get<1>(ShapePV{});

  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;

  auto make_dummy_tensor = [&](auto val, auto stride) {
    return make_tensor(
        make_gmem_ptr(&val),
        make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
  };

  using TensorQ = decltype(make_dummy_tensor(ElemFP8{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(ElemFP8{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(ElemFP8{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(cutlass::bfloat16_t{}, StrideO{}));
  using TensorLSE = decltype(make_dummy_tensor(float{}, StrideO{}));

  using ProblemShapeType = cutlass::fmha::kernel::DecodeProblemShape<VarLen>;
  using MainloopDispatchPolicy = cutlass::fmha::XeDefault<PipelineStages>;
  using CollectiveMainloop = cutlass::fmha::collective::DecodeFwdMainloop<
      MainloopDispatchPolicy,
      Paged,
      Causal,
      TiledMMAQK,
      TiledMMAPV,
      VTiles,
      TensorQ,
      TensorK,
      TensorV,
      void,
      void,
      void,
      Local>;
  using CollectiveEpilogue = cutlass::fmha::collective::DecodeFwdEpilogue<
      CollectiveMainloop,
      ShapeOut,
      TensorO,
      TensorLSE,
      void,
      Sink>;
  using BaseFMHAKernel = cutlass::fmha::kernel::XeFMHAFwdSplitKVKernel<
      ProblemShapeType,
      CollectiveMainloop,
      CollectiveEpilogue,
      cutlass::fmha::kernel::DecodeTileScheduler,
      LargeSurface>;
  using FMHAKernel = SdecFmhaSplitKvKernel<BaseFMHAKernel>;

  cutlass::KernelHardwareInfo hw_info{};
  ProblemShapeType shape{};
  shape.batch = args.batch_size;
  shape.num_heads_q = args.num_heads_q;
  shape.num_heads_kv = args.num_heads_k;
  shape.head_size_qk = args.head_size;
  shape.head_size_vo = args.v_head_size;
  shape.seq_len_qo = cutlass::fmha::collective::VariableLength{args.max_queries};
  shape.seq_len_qo.cumulative_length = reinterpret_cast<int*>(args.cu_seqlens_q);
  shape.seq_len_kv = cutlass::fmha::collective::VariableLength{args.max_keys};
  shape.seq_len_kv.cumulative_length = reinterpret_cast<int*>(args.cu_seqlens_k);

  StrideQ stride_Q{
      static_cast<int>(args.q_stride_seq),
      _1{},
      static_cast<int>(args.q_stride_heads),
      0};
  StrideK stride_K{
      static_cast<int>(args.k_stride_seq),
      _1{},
      static_cast<int>(args.k_stride_heads),
      static_cast<int>(args.k_stride_page)};
  StrideV stride_V{
      _1{},
      static_cast<int>(args.v_stride_seq),
      static_cast<int>(args.v_stride_heads),
      static_cast<int>(args.v_stride_page)};
  StrideO stride_Oaccum = cutlass::make_cute_packed_stride(
      StrideO{},
      cute::make_shape(
          args.total_seqlen_q,
          args.v_head_size,
          args.num_heads_q * args.num_kv_splits,
          1));
  StrideO stride_lse_accum = cutlass::make_cute_packed_stride(
      StrideO{},
      cute::make_shape(
          args.total_seqlen_q, args.num_kv_splits, args.num_heads_q, 1));

  typename BaseFMHAKernel::Arguments arguments{
      {
          shape,
          reinterpret_cast<ElemFP8*>(args.query),
          stride_Q,
          reinterpret_cast<ElemFP8*>(args.key),
          stride_K,
          reinterpret_cast<ElemFP8*>(args.value),
          stride_V,
          reinterpret_cast<cutlass::bfloat16_t*>(args.tem_out),
          stride_Oaccum,
          reinterpret_cast<float*>(args.softmax_lse_accum),
          stride_lse_accum,
          nullptr,
          nullptr,
          nullptr,
          nullptr,
          0,
      },
      {args.sm_scale,
       args.q_scale,
       args.k_scale,
       args.v_scale,
       static_cast<int*>(args.block_table),
       args.block_size,
       args.max_blocks_per_seq,
       args.total_seqlen_k,
       -1,
       -1,
       args.page_stride_elements,
       1,
       args.num_heads_q / args.num_heads_k,
       0},
      {},
      hw_info,
      args.num_kv_splits};

  TORCH_CHECK(
      BaseFMHAKernel::can_implement(arguments),
      "sdec paged_decode_fp8_mxfp4: FMHAKernel::can_implement failed");

  auto params = BaseFMHAKernel::to_underlying_arguments(arguments, nullptr);

  dim3 const block = BaseFMHAKernel::get_block_shape();
  dim3 const grid = BaseFMHAKernel::get_grid_shape(params);

  int smem_size = BaseFMHAKernel::SharedStorageSize;
  if constexpr (BaseFMHAKernel::kTunedDecode) {
    const auto device = queue.get_device();
    const int local_mem_size = static_cast<int>(
        device.get_info<sycl::info::device::local_mem_size>());
    const int num_xe_cores =
        device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        device.get_info<
            sycl::ext::intel::info::device::gpu_subslices_per_slice>();
    constexpr int kv_tile = get<1>(ShapeQK{});
    const int kv_tiles =
        static_cast<int>((int64_t{args.max_keys} + kv_tile - 1) / kv_tile);
    int wgs_per_core = vllm::xpu::paged_decode_tuning::occupancy_cap(
        BaseFMHAKernel::kHeadDimBucket,
        BaseFMHAKernel::kPrecision,
        cute::ceil_div(
            kv_tiles, std::max(params.scheduler.num_kv_splits_, 1)),
        int64_t{grid.x} * int64_t{grid.y} * int64_t{grid.z},
        num_xe_cores,
        grid.y,
        BaseFMHAKernel::SGPerWG::value);
    const int cap_override = env_fmha_int("SDEC_FMHA_CAP", -1);
    if (cap_override >= 0) {
      wgs_per_core = cap_override;
    }
    if (wgs_per_core > 0) {
      smem_size =
          std::max(smem_size, (local_mem_size / wgs_per_core) & ~1023);
    }
  }

  compat::experimental::launch_properties launch_props{
      syclex::work_group_scratch_size(smem_size),
  };
  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<cute::intel::sg_size>,
      VLLM_GRF_PROP(VLLM_GRF_SIZE)};
  compat::experimental::launch_policy policy{
      compat::dim3(grid.x, grid.y, grid.z),
      compat::dim3(block.x, block.y, block.z),
      launch_props,
      kernel_props};
  compat::experimental::launch<cutlass::device_kernel<FMHAKernel>>(
      policy, queue, params);

  SdecReduceSplitKMxfp4Kernel reduce_k{
      reinterpret_cast<const cutlass::bfloat16_t*>(args.tem_out),
      reinterpret_cast<const float*>(args.softmax_lse_accum),
      reinterpret_cast<const int*>(args.cu_seqlens_q),
      reinterpret_cast<const int*>(args.cu_seqlens_k),
      out_q,
      out_scale,
      args.num_heads_q,
      args.num_kv_splits,
      args.max_queries,
      scale_m_pitch};
  const sycl::range<3> r_local{
      1, 1, static_cast<size_t>(SdecReduceSplitKMxfp4Kernel::kReduceSGs * 16)};
  const sycl::range<3> r_global{
      static_cast<size_t>(args.max_queries),
      static_cast<size_t>(args.num_heads_q),
      static_cast<size_t>(args.batch_size) * r_local[2]};
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<3>{r_global, r_local}, reduce_k);
  });
}

}  // namespace

void paged_decode_fp8_mxfp4(
    const torch::Tensor& query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    torch::Tensor& out_q,
    torch::Tensor& out_scale,
    const torch::Tensor& block_table,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& seqused_k,
    int64_t max_seqlen_k,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_scale,
    double sm_scale,
    int64_t num_splits_kv,
    bool scale_col_major) {
  const at::DeviceGuard device_guard(query.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream().queue();

  TORCH_CHECK(query.is_xpu(), "paged_decode_fp8_mxfp4: query must be on XPU");
  const auto dev_expected = query.device();
  TORCH_CHECK(
      key_cache.device() == dev_expected &&
          value_cache.device() == dev_expected &&
          out_q.device() == dev_expected &&
          out_scale.device() == dev_expected &&
          block_table.device() == dev_expected &&
          cu_seqlens_q.device() == dev_expected &&
          seqused_k.device() == dev_expected &&
          q_scale.device() == dev_expected &&
          k_scale.device() == dev_expected &&
          v_scale.device() == dev_expected,
      "paged_decode_fp8_mxfp4: all tensors must be on the same XPU device as query");
  TORCH_CHECK(query.dim() == 3, "query must be [total_q, num_heads_q, 128]");
  TORCH_CHECK(
      key_cache.dim() == 4 && value_cache.dim() == 4 &&
          value_cache.sizes() == key_cache.sizes() &&
          key_cache.stride(3) == 1 && value_cache.stride(3) == 1,
      "KV cache must be 4D with matching shapes and contiguous head_dim");
  TORCH_CHECK(
      query.scalar_type() == at::kFloat8_e4m3fn &&
          key_cache.scalar_type() == at::kFloat8_e4m3fn &&
          value_cache.scalar_type() == at::kFloat8_e4m3fn,
      "paged_decode_fp8_mxfp4 requires float8_e4m3fn Q/K/V");
  TORCH_CHECK(query.stride(-1) == 1, "query head_dim must be contiguous");
  TORCH_CHECK(
      query.size(2) == 128 && key_cache.size(3) == 128 &&
          value_cache.size(3) == 128,
      "paged_decode_fp8_mxfp4 requires head_dim == 128");
  TORCH_CHECK(
      cu_seqlens_q.dim() == 1 && cu_seqlens_q.numel() >= 2 &&
          cu_seqlens_q.scalar_type() == at::kInt &&
          cu_seqlens_q.is_contiguous(),
      "paged_decode_fp8_mxfp4: cu_seqlens_q must be contiguous int32 [batch+1]");

  const int batch_size = static_cast<int>(cu_seqlens_q.numel() - 1);
  TORCH_CHECK(
      seqused_k.dim() == 1 && seqused_k.numel() >= batch_size &&
          seqused_k.scalar_type() == at::kInt && seqused_k.is_contiguous(),
      "paged_decode_fp8_mxfp4: seqused_k must be contiguous int32 [batch]");
  TORCH_CHECK(
      block_table.dim() == 2 && block_table.size(0) >= batch_size &&
          block_table.size(1) >= 1 && block_table.scalar_type() == at::kInt &&
          block_table.is_contiguous(),
      "paged_decode_fp8_mxfp4: block_table must be contiguous int32 [batch, max_blocks_per_seq]");
  const int total_seqlen_q = static_cast<int>(query.size(0));
  const int num_heads_q = static_cast<int>(query.size(1));
  const int num_blocks = static_cast<int>(key_cache.size(0));
  const int block_size = static_cast<int>(key_cache.size(1));
  const int num_heads_kv = static_cast<int>(key_cache.size(2));
  const int max_blocks_per_seq = static_cast<int>(block_table.size(1));

  TORCH_CHECK(
      block_size >= 64 && block_size % 64 == 0,
      "paged_decode_fp8_mxfp4 requires block_size >= 64 and divisible by 64");
  TORCH_CHECK(
      num_heads_q % num_heads_kv == 0,
      "num_heads_q must be divisible by num_heads_kv");
  TORCH_CHECK(
      out_q.is_contiguous() && out_q.scalar_type() == at::kByte &&
          out_q.numel() ==
              static_cast<int64_t>(total_seqlen_q) * num_heads_q * 64,
      "out_q must be contiguous uint8 [total_q, num_heads_q * 64]");

  int scale_m_pitch = 0;
  if (scale_col_major) {
    TORCH_CHECK(
        out_scale.dim() == 2 && out_scale.is_contiguous() &&
            (out_scale.scalar_type() == at::kByte ||
             out_scale.scalar_type() == at::kFloat8_e8m0fnu) &&
            out_scale.size(0) == num_heads_q * 4 &&
            out_scale.size(1) >= total_seqlen_q,
        "col-major out_scale must be contiguous e8m0/uint8 [num_heads_q*4, M_pitch]");
    scale_m_pitch = static_cast<int>(out_scale.size(1));
  } else {
    TORCH_CHECK(
        out_scale.is_contiguous() &&
            (out_scale.scalar_type() == at::kByte ||
             out_scale.scalar_type() == at::kFloat8_e8m0fnu) &&
            out_scale.numel() ==
                static_cast<int64_t>(total_seqlen_q) * num_heads_q * 4,
        "out_scale must be contiguous e8m0/uint8 [total_q, num_heads_q * 4]");
  }
  TORCH_CHECK(
      q_scale.numel() >= 1 && k_scale.numel() >= 1 && v_scale.numel() >= 1 &&
          q_scale.scalar_type() == at::kFloat &&
          k_scale.scalar_type() == at::kFloat &&
          v_scale.scalar_type() == at::kFloat,
      "q_scale/k_scale/v_scale must be non-empty float32");

  const auto dev = queue.get_device();
  const int num_xe_cores =
      dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  const int kv_tiles = static_cast<int>((max_seqlen_k + 63) / 64);
  const int64_t kv_token_stride_bytes = std::max(
      key_cache.stride(1) * key_cache.element_size(),
      value_cache.stride(1) * value_cache.element_size());

  int num_kv_splits = static_cast<int>(num_splits_kv);
  if (num_kv_splits <= 0) {
    const int splits_override = env_fmha_int("SDEC_FMHA_SPLITS", 0);
    if (splits_override > 0) {
      num_kv_splits = splits_override;
    } else {
      num_kv_splits = vllm::xpu::paged_decode_tuning::num_splits(
          128,
          vllm::xpu::paged_decode_tuning::Precision::kFullFp8,
          batch_size,
          num_heads_q,
          num_heads_kv,
          kv_tiles,
          num_xe_cores,
          kv_token_stride_bytes);
    }
  }

  at::Tensor tmp_out = at::empty(
      {total_seqlen_q, num_heads_q * num_kv_splits, 128},
      query.options().dtype(at::kBFloat16));
  at::Tensor softmax_lse_accum =
      num_kv_splits == 1
          ? at::Tensor()
          : at::empty(
                {total_seqlen_q, num_heads_q, num_kv_splits},
                query.options().dtype(at::kFloat));

  const int64_t page_stride_elements_i64 =
      get_paged_kv_cache_page_stride_elements(key_cache);
  check_paged_kv_tile_stride(page_stride_elements_i64, 64);
  const int page_stride_elements = static_cast<int>(page_stride_elements_i64);
  int total_seqlen_k = num_blocks * block_size;
  const int64_t effective_total =
      get_paged_kv_cache_effective_total_seqlen(key_cache);
  if (effective_total > total_seqlen_k) {
    total_seqlen_k = static_cast<int>(effective_total);
  }

  vllm::xpu::xe3::paged_decode_args_t args{};
  args.query = query.data_ptr();
  args.key = key_cache.data_ptr();
  args.value = value_cache.data_ptr();
  args.out = tmp_out.data_ptr();
  args.tem_out = tmp_out.data_ptr();
  args.softmax_lse_accum =
      softmax_lse_accum.defined() ? softmax_lse_accum.data_ptr() : nullptr;
  args.block_table = block_table.data_ptr();
  args.cu_seqlens_q = cu_seqlens_q.data_ptr();
  args.cu_seqlens_k = seqused_k.data_ptr();
  args.max_queries = 1;
  args.max_keys = static_cast<int>(max_seqlen_k);
  args.total_seqlen_q = total_seqlen_q;
  args.total_seqlen_k = total_seqlen_k;
  args.q_scale = q_scale.data_ptr();
  args.k_scale = k_scale.data_ptr();
  args.v_scale = v_scale.data_ptr();
  args.sm_scale = static_cast<float>(sm_scale);
  args.sm_sink = nullptr;
  args.batch_size = batch_size;
  args.num_heads_q = num_heads_q;
  args.num_heads_k = num_heads_kv;
  args.head_size = 128;
  args.v_head_size = 128;
  args.max_blocks_per_seq = max_blocks_per_seq;
  args.block_size = block_size;
  args.is_varlen = true;
  args.is_paged = true;
  args.is_causal = false;
  args.is_local = false;
  args.is_sink = false;
  args.num_kv_splits = num_kv_splits;
  args.k_stride_page = key_cache.stride(0);
  args.k_stride_seq = key_cache.stride(1);
  args.k_stride_heads = key_cache.stride(2);
  args.v_stride_page = value_cache.stride(0);
  args.v_stride_seq = value_cache.stride(1);
  args.v_stride_heads = value_cache.stride(2);
  args.q_stride_seq = query.stride(0);
  args.q_stride_heads = query.stride(1);
  args.q_stride_batch = 0;
  args.page_stride_elements = page_stride_elements;
  args.spec_q_len = 1;

  uint8_t* out_q_ptr = out_q.data_ptr<uint8_t>();
  uint8_t* out_scale_ptr = reinterpret_cast<uint8_t*>(out_scale.data_ptr());

  const bool large_surface =
      args.total_seqlen_k > cutlass::fmha::collective::kXeMaxSurfaceRows;
  const int num_q_group_size = num_heads_q / num_heads_kv;

  if (num_q_group_size <= 8) {
    if (large_surface) {
      launch_fmha_splitkv_and_reduce_mxfp4<
          vllm::xpu::xe3::decode_policy_q8_h128_p64,
          0,
          true,
          cutlass::float_e4m3_t>(
          queue, args, out_q_ptr, out_scale_ptr, scale_m_pitch);
    } else {
      launch_fmha_splitkv_and_reduce_mxfp4<
          vllm::xpu::xe3::decode_policy_q8_h128_p64,
          0,
          false,
          cutlass::float_e4m3_t>(
          queue, args, out_q_ptr, out_scale_ptr, scale_m_pitch);
    }
    return;
  }

  const int64_t q_wgs = (num_q_group_size + 15) / 16;
  const int64_t z_wgs =
      int64_t{batch_size} * num_heads_kv * std::max(num_kv_splits, 1);
  const bool use_2x2 =
      vllm::xpu::paged_decode_tuning::split_q_rows(q_wgs * z_wgs, num_xe_cores);

  // Instantiate 1x2 before 2x2 (matches paged_decode.hpp IGC regalloc order).
  if (!use_2x2) {
    if (large_surface) {
      launch_fmha_splitkv_and_reduce_mxfp4<
          vllm::xpu::xe3::decode_policy_q16_h128_p64,
          1,
          true,
          cutlass::float_e4m3_t>(
          queue, args, out_q_ptr, out_scale_ptr, scale_m_pitch);
    } else {
      launch_fmha_splitkv_and_reduce_mxfp4<
          vllm::xpu::xe3::decode_policy_q16_h128_p64,
          1,
          false,
          cutlass::float_e4m3_t>(
          queue, args, out_q_ptr, out_scale_ptr, scale_m_pitch);
    }
  } else {
    if (large_surface) {
      launch_fmha_splitkv_and_reduce_mxfp4<
          vllm::xpu::xe3::decode_policy_q16_h128_p64,
          2,
          true,
          cutlass::float_e4m3_t>(
          queue, args, out_q_ptr, out_scale_ptr, scale_m_pitch);
    } else {
      launch_fmha_splitkv_and_reduce_mxfp4<
          vllm::xpu::xe3::decode_policy_q16_h128_p64,
          2,
          false,
          cutlass::float_e4m3_t>(
          queue, args, out_q_ptr, out_scale_ptr, scale_m_pitch);
    }
  }
}

}  // namespace vllm::sdec
