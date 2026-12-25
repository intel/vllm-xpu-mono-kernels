// SPDX-License-Identifier: Apache-2.0
// #2A-v2: Fused MXFP4 decode GEMM1 (gate+up) + SiLU*mul + MXFP4 quantisation +
// padded MN-major e8m0 scale output.
//
// Built out-of-tree against stock vllm-xpu-kernels headers only
// (xe_moe_decode_mxfp4.hpp + greedy_mxfp4_traits.hpp) with zero weight
// repacking, 512 GRF (0 spill), and 16-SG parallel epilogue.

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#include "csrc/xpu/grouped_gemm/xe_3/runner/greedy_mxfp4_traits.hpp"
#include "csrc/xpu/grouped_gemm/xe_3/kernel/xe_moe_decode_mxfp4.hpp"
#include "sdec_ops.h"

namespace vllm::sdec {

namespace {

using namespace gpu::cutlass_kernel::grouped_gemm;
using namespace gpu::cutlass_kernel::grouped_gemm::mxfp4_decode;

template <int KGroups, int Prefetch, bool Compact>
struct SdecKernelMxfp4DecodeGateUpQuant;

struct GateUpQuantArgs {
  const void* a;
  const void* sa;
  const void* b;
  const void* sb;
  uint8_t* out_q;
  uint8_t* out_scales;
  const int* counts;
  int inter, k, groups;
  int64_t total_rows;
  int b_k;
  int plan_offset;
  bool plan_ready;
};

inline bool gate_up_quant_takes(
    int inter,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens,
    bool plan_ready) {
  if (!MOE_PREPACKED_B_LOAD_MXFP4 || total_rows <= 0) return false;
  const int64_t max_rows =
      num_tokens > 0 ? std::min<int64_t>(total_rows, num_tokens) : total_rows;
  return !plan_ready && max_rows <= kMxfp4DecodeW13MaxRows &&
         groups <= kMxfp4DecodeMaxExperts && k % 256 == 0 &&
         k / 128 >= kMxfp4DecodeW13MinKTiles && inter >= 64 &&
         inter % 64 == 0 && 2 * inter <= kMxfp4DecodeW13MaxN;
}

// Branchless float32 -> 4-bit FP4 E2M1 code (RNE matching bf16 -> dnscl).
CUTE_DEVICE uint32_t mxfp4_float_to_e2m1(float x) {
  const float b[7] = {
      0.25f + 0x1p-10f,
      0.75f - 0x1p-9f,
      1.25f + 0x1p-8f,
      1.75f - 0x1p-8f,
      2.5f + 0x1p-7f,
      3.5f - 0x1p-7f,
      5.0f + 0x1p-6f};
  const uint32_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  const float a = sycl::fabs(x);
  const uint32_t code = static_cast<uint32_t>(
      (a > b[0]) + (a >= b[1]) + (a > b[2]) + (a >= b[3]) + (a > b[4]) +
      (a >= b[5]) + (a > b[6]));
  return code | sign;
}

// Zero-SFU power-of-two ceil scale matching mxfp4_quant.h::pow2_ceil_scale.
CUTE_DEVICE uint8_t mxfp4_pow2_ceil_scale_e8m0(float x, float& inv_scale) {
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
  return static_cast<uint8_t>((sycl::bit_cast<uint32_t>(y_s) >> 23) & 0xFFu);
}

CUTE_DEVICE float mxfp4_silu_mul_bf16(float gate_f, float up_f) {
  const float g =
      static_cast<float>(static_cast<sycl::ext::oneapi::bfloat16>(gate_f));
  const float u =
      static_cast<float>(static_cast<sycl::ext::oneapi::bfloat16>(up_f));
  const sycl::ext::oneapi::bfloat16 sg_v =
      static_cast<sycl::ext::oneapi::bfloat16>(g / (1.0f + sycl::exp(-g)));
  return static_cast<float>(
      static_cast<sycl::ext::oneapi::bfloat16>(static_cast<float>(sg_v) * u));
}

template <class Policy, int Prefetch, int KGroups>
CUTE_DEVICE void run_tile_gate_up_quant(
    GateUpQuantArgs const& args,
    greedy::PlanRecord rec,
    int n_tile,
    float* slm_ptr) {
  using Cfg = typename Policy::Base;
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementScaleA = typename Cfg::ElementScaleA;
  using ElementScaleB = typename Cfg::ElementScaleB;
  using TiledMma = typename Policy::TiledMma;
  static_assert(Cfg::ScaleKind == MoEScaleKind::MXBlock && Cfg::PrepackB);
  static_assert(KGroups == 2, "gate_up_quant assumes KGroups == 2");
  constexpr int kGroupThreads = Policy::Threads;
  static_assert(kGroupThreads * KGroups == kThreads);

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int kgroup = int(item.get_local_linear_id()) / kGroupThreads;
  const int local_id = int(item.get_local_linear_id()) - kgroup * kGroupThreads;
  const int sg_id = local_id / 16;
  const int lane = local_id & 15;
  const bool is_up = sg_id >= 4;
  const int sg_half = sg_id & 3;

  const int m = rec.rows;
  const int inter = args.inter;
  const int n = 2 * inter;
  const int k = args.k;
  const int b_k = args.b_k;
  const int64_t row = rec.row_offset;
  const int64_t expert = rec.expert;
  const int64_t scale_k = (int64_t(k) + Cfg::ScaleBlock - 1) / Cfg::ScaleBlock;
  const int64_t pitch = greedy::padded_rows(m);

  auto A = make_tensor(
      make_gmem_ptr(static_cast<ElementA const*>(args.a) + row * k / 2),
      make_layout(
          make_shape(m, k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideA{}, cute::make_shape(m, k, 1))))(_, _, 0);
  auto B = make_tensor(
      make_gmem_ptr(
          static_cast<ElementB const*>(args.b) + expert * n * b_k / 2),
      make_layout(
          make_shape(n, b_k, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideB{}, cute::make_shape(n, b_k, 1))))(_, _, 0);
  auto SA = make_tensor(
      make_gmem_ptr(
          static_cast<ElementScaleA const*>(args.sa) +
          rec.scale_offset * scale_k),
      make_layout(
          make_shape(m, int(scale_k), 1),
          make_stride(_1{}, pitch, pitch * scale_k)));
  auto SB = make_tensor(
      make_gmem_ptr(
          static_cast<ElementScaleB const*>(args.sb) + expert * n * scale_k),
      make_layout(
          make_shape(n, int(scale_k), 1),
          make_stride(_1{}, int64_t(n), int64_t(n) * scale_k)));

  TiledMma mma{};
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor cD = make_identity_tensor(make_shape(m, n));
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(0, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, 0, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_copy_a = tiled_copy_a.get_slice(local_id);

  using Geometry =
      gpu::cutlass_kernel::grouped_gemm::detail::MoESubgroupShape<
          TiledMma,
          decltype(wg_tile)>;
  using PrepackedB = PrepackedBLoaderFor<
      Cfg,
      Geometry::SG_N,
      Geometry::BLK_K,
      Geometry::SG_NUMS_M,
      Geometry::BLK_M,
      Geometry::BLK_N,
      Geometry::SG_NUMS_M * Geometry::SG_NUMS_N>;
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB =
      PrepackedB::make_fragment(thr_mma.partition_sg_fragment_B(gB(_, _, 0)));
  auto tCrD = thr_mma.partition_sg_fragment_C(gD);
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);

  const int n_coord = (is_up ? inter : 0) + n_tile * 64 + sg_half * 16;
  PrepackedB prepacked_b(
      raw_pointer_cast(B.data()),
      int(shape<0>(B)),
      int(shape<1>(B)),
      n_coord,
      0,
      0,
      sg_id);
  clear(tCrD);

  namespace coll = cutlass::gemm::collective;
  constexpr int GroupK = Cfg::ScaleBlock;
  constexpr int MMA_K = Geometry::MMA_K;
  constexpr int SG_M = Geometry::SG_M;
  constexpr int SG_N = Geometry::SG_N;
  constexpr int SG_K = Geometry::SG_K;
  static_assert(GroupK <= Geometry::BLK_K, "one scale copy a K tile");
  using GemmIterM = Int<decltype(size<1>(tCrA.shape()))::value>;
  using GemmIterN = Int<decltype(size<1>(tCrB.shape()))::value>;
  using GemmIterK = Int<decltype(size<2>(tCrB.shape()))::value>;
  const int k_tiles = ceil_div(k, int(get<2>(wg_tile)));
  const int m_coord = 0;
  auto [tiled_copy_scaleA, copy_iter_scaleA, fragment_scaleA] =
      coll::make_scaled_copy<
          typename Policy::ScaleCopyA,
          ElementScaleA,
          SG_M,
          SG_K,
          GroupK>(SA, m_coord, 0, k_tiles);
  auto [tiled_copy_scaleB, copy_iter_scaleB, fragment_scaleB] =
      coll::make_scaled_copy<
          typename Policy::ScaleCopyB,
          ElementScaleB,
          SG_N,
          SG_K,
          GroupK>(SB, n_coord, 0, k_tiles);
  auto [scale_m_offsets, scale_n_offsets, scale_ak_offsets, scale_bk_offsets] =
      coll::make_scaled_offsets<
          GemmIterM::value,
          GemmIterN::value,
          GemmIterK::value,
          MMA_K,
          GroupK,
          typename decltype(tiled_copy_scaleA)::BlockShape,
          typename decltype(tiled_copy_scaleB)::BlockShape>();
  using scaleA_vec_t = cute::intel::
      vector_t<ElementScaleA, decltype(size(fragment_scaleA))::value>;
  using scaleB_vec_t = cute::intel::
      vector_t<ElementScaleB, decltype(size(fragment_scaleB))::value>;

  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);
  auto [tiled_prefetch_scaleA, prefetch_iter_scaleA] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleA), SG_M, SG_K, GroupK>(
          tiled_copy_scaleA, m_coord, 0, k_tiles);
  auto [tiled_prefetch_scaleB, prefetch_iter_scaleB] = coll::
      make_scaled_prefetch<decltype(tiled_copy_scaleB), SG_N, SG_K, GroupK>(
          tiled_copy_scaleB, n_coord, 0, k_tiles);
  const int steps = k_tiles / KGroups;
  const int k_first = kgroup * steps;
  auto prefetch_step = [&](int step) {
    const int kp = k_first + step;
    prefetch(prefetch_a, pAgA(_, _, _, kp));
    prepacked_b.prefetch(kp);
    prefetch(tiled_prefetch_scaleA, prefetch_iter_scaleA(_, _, _, kp));
    prefetch(tiled_prefetch_scaleB, prefetch_iter_scaleB(_, _, _, kp));
  };
  if constexpr (Prefetch > 0) {
    CUTE_UNROLL
    for (int p = 0; p < Prefetch; ++p)
      if (p < steps) prefetch_step(p);
  }

  for (int step = 0; step < steps; ++step) {
    const int k_tile = k_first + step;
    barrier_arrive(ScopeWorkgroup);
    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    prepacked_b.load(k_tile, tCrB);
    copy(tiled_copy_scaleA, copy_iter_scaleA(_, _, _, k_tile), fragment_scaleA);
    copy(tiled_copy_scaleB, copy_iter_scaleB(_, _, _, k_tile), fragment_scaleB);
    if constexpr (Prefetch > 0)
      if (step + Prefetch < steps) prefetch_step(step + Prefetch);
    reorder(tArA, tCrA);
    Tensor scaleA = make_tensor(
        recast<scaleA_vec_t>(fragment_scaleA).data(),
        make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
    Tensor scaleB = make_tensor(
        recast<scaleB_vec_t>(fragment_scaleB).data(),
        make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));
    cute::gemm(
        mma,
        make_zip_tensor(tCrA, scaleA, scale_m_offsets, scale_ak_offsets),
        make_zip_tensor(tCrB, scaleB, scale_n_offsets, scale_bk_offsets),
        tCrD);
    barrier_wait(ScopeWorkgroup);
  }

  constexpr int kAcc = decltype(size(tCrD.layout()))::value;
  float* group_sums = slm_ptr;

  // Barrier 1: kgroup 1 publishes partial K sums to SLM.
  if (kgroup > 0) {
    CUTE_UNROLL
    for (int i = 0; i < kAcc; ++i)
      group_sums[i * kGroupThreads + local_id] = tCrD(i);
  }
  sycl::group_barrier(item.get_group());

  // Barrier 2: kgroup 0 reduces gate (sg 0..3) and up (sg 4..7) in place.
  if (kgroup == 0) {
    CUTE_UNROLL
    for (int i = 0; i < kAcc; ++i)
      group_sums[i * kGroupThreads + local_id] =
          tCrD(i) + group_sums[i * kGroupThreads + local_id];
  }
  sycl::group_barrier(item.get_group());

  // All 16 subgroups (256 threads) quantise 2*m 32-element MXFP4 groups in
  // parallel: 1 SG = 1 group (2 elems/lane), 0 extra barriers, 0 SFU scales.
  const auto sg = item.get_sub_group();
  const int wg_sg_id = int(item.get_local_linear_id()) >> 4;
  const int scale_k_out = inter / 32;
  const int64_t q_row_stride = inter / 2;

  for (int s = wg_sg_id; s < 2 * m; s += 16) {
    const int r = s >> 1;
    const int grp = s & 1;
    const int col0 = grp * 32 + lane * 2;
    const int row_base = r * kGroupThreads;

    const float act0 = mxfp4_silu_mul_bf16(
        group_sums[row_base + col0], group_sums[row_base + 64 + col0]);
    const float act1 = mxfp4_silu_mul_bf16(
        group_sums[row_base + col0 + 1], group_sums[row_base + 64 + col0 + 1]);

    const float gmax = sycl::reduce_over_group(
        sg,
        sycl::fmax(sycl::fabs(act0), sycl::fabs(act1)),
        sycl::maximum<float>());
    float inv_scale;
    const uint8_t e8m0 = mxfp4_pow2_ceil_scale_e8m0(
        sycl::fmax(gmax * (1.0f / 6.0f), 1e-10f), inv_scale);

    const uint32_t n0 = mxfp4_float_to_e2m1(
        sycl::fmax(-6.0f, sycl::fmin(act0 * inv_scale, 6.0f)));
    const uint32_t n1 = mxfp4_float_to_e2m1(
        sycl::fmax(-6.0f, sycl::fmin(act1 * inv_scale, 6.0f)));
    const uint32_t byte_val = ((n1 & 0x0Fu) << 4) | (n0 & 0x0Fu);

    const uint32_t b1 = sycl::shift_group_left(sg, byte_val, 1u);
    const uint32_t b2 = sycl::shift_group_left(sg, byte_val, 2u);
    const uint32_t b3 = sycl::shift_group_left(sg, byte_val, 3u);
    const uint32_t word = byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if ((lane & 3) == 0) {
      reinterpret_cast<uint32_t*>(
          args.out_q + (row + r) * q_row_stride + int64_t(n_tile) * 32 +
          grp * 16)[lane >> 2] = word;
    }
    if (lane == 0) {
      const int out_scale_col = n_tile * 2 + grp;
      const int64_t scale_base =
          rec.scale_offset * scale_k_out + int64_t(out_scale_col) * pitch;
      if (m == 1) {
        *reinterpret_cast<uint32_t*>(args.out_scales + scale_base) =
            static_cast<uint32_t>(e8m0);
      } else {
        args.out_scales[scale_base + r] = e8m0;
        if (r == m - 1) {
          for (int p = m; p < pitch; ++p) args.out_scales[scale_base + p] = 0;
        }
      }
    }
  }
}

template <int KGroups, int Prefetch, bool Compact>
void launch_gate_up_quant_impl(
    sycl::queue& stream, GateUpQuantArgs const& args, int plan_offset) {
  constexpr int TileN = 256 / KGroups;
  constexpr int SGN = 16 / KGroups;
  static_assert(kMxfp4DecodeW13MaxRows == 16, "row buckets of 8 and 16");
  using T8 = GreedyTilePolicy<GreedyDtype::MXFP4, 8, TileN, kTileK, true, 1, SGN>;
  using T16 =
      GreedyTilePolicy<GreedyDtype::MXFP4, 16, TileN, kTileK, true, 1, SGN>;
  const int n_tiles = args.inter / 64;
  const int slots = Compact
                        ? int(std::min<int64_t>(args.groups, args.total_rows))
                        : args.groups;
  const size_t wgs = size_t(slots) * n_tiles;
  const size_t slm_floats =
      size_t(kMxfp4DecodeW13MaxRows) * (kThreads / KGroups);
  namespace oneapi = sycl::ext::oneapi::experimental;
  const oneapi::properties properties{
      oneapi::sub_group_size<16>, VLLM_GRF_PROP(VLLM_GRF_SIZE)};
  stream.submit([&](sycl::handler& handler) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), handler);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    handler.parallel_for<SdecKernelMxfp4DecodeGateUpQuant<KGroups, Prefetch, Compact>>(
        sycl::nd_range<3>({1, 1, wgs * kThreads}, {1, 1, size_t(kThreads)}),
        properties,
        [=](sycl::nd_item<3> item) {
          const int linear = int(item.get_group_linear_id());
          if (plan_offset && linear == 0)
            greedy::build_decode_plan<false, false>(
                shared_plan(args.counts, plan_offset),
                args.counts,
                args.groups,
                item);
          if (plan_offset && linear == 0 && item.get_local_linear_id() == 0)
            shared_plan(
                args.counts, plan_offset)[shared_plan_counter(args.groups)] = 0;
          const int slot = linear / n_tiles;
          const int n_tile = linear - slot * n_tiles;
          greedy::PlanRecord rec;
          if constexpr (Compact) {
            if (!find_active(args.counts, args.groups, slot, rec)) return;
          } else {
            if (!expert_record(args.counts, slot, rec)) return;
          }
          float* slm_ptr =
              slm.template get_multi_ptr<sycl::access::decorated::no>().get();
          if (rec.rows <= 8)
            run_tile_gate_up_quant<T8, Prefetch, KGroups>(
                args, rec, n_tile, slm_ptr);
          else
            run_tile_gate_up_quant<T16, Prefetch, KGroups>(
                args, rec, n_tile, slm_ptr);
        });
#pragma clang diagnostic pop
  });
}

}  // namespace

bool mxfp4_decode_gate_up_quant(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scale,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scale,
    torch::Tensor ptr_D_q,
    torch::Tensor ptr_D_scale,
    torch::Tensor rows_per_expert,
    int64_t inter,
    int64_t K,
    int64_t num_experts,
    int64_t num_tokens,
    bool b_prepacked,
    const c10::optional<torch::Tensor>& expert_plan,
    bool expert_plan_ready) {
  TORCH_CHECK(
      ptr_A.is_xpu(),
      "xpu_sdec::mxfp4_decode_gate_up_quant: ptr_A must be on XPU");
  const auto dev_expected = ptr_A.device();
  TORCH_CHECK(
      ptr_A_scale.device() == dev_expected && ptr_B.device() == dev_expected &&
          ptr_B_scale.device() == dev_expected &&
          ptr_D_q.device() == dev_expected &&
          ptr_D_scale.device() == dev_expected &&
          rows_per_expert.device() == dev_expected &&
          (!expert_plan.has_value() || expert_plan->device() == dev_expected),
      "xpu_sdec::mxfp4_decode_gate_up_quant: all tensors must be on the same XPU device as ptr_A");
  const at::DeviceGuard device_guard(dev_expected);
  sycl::queue& dpcpp_queue =
      c10::xpu::getCurrentXPUStream(dev_expected.index()).queue();
  const int64_t N2 = 2 * inter;
  TORCH_CHECK(
      ptr_A.dtype() == at::kFloat4_e2m1fn_x2 &&
          ptr_A_scale.dtype() == at::kFloat8_e8m0fnu &&
          ptr_B.dtype() == at::kFloat4_e2m1fn_x2 &&
          ptr_B_scale.dtype() == at::kFloat8_e8m0fnu,
      "xpu_sdec::mxfp4_decode_gate_up_quant requires MXFP4 A/B and e8m0 scales");
  TORCH_CHECK(
      (ptr_D_q.dtype() == at::kFloat4_e2m1fn_x2 ||
       ptr_D_q.dtype() == at::kByte) &&
          ptr_D_q.dim() == 2 && ptr_D_q.size(0) == ptr_A.size(0) &&
          ptr_D_q.size(1) == inter / 2 && ptr_D_q.is_contiguous(),
      "xpu_sdec::mxfp4_decode_gate_up_quant: bad ptr_D_q");
  TORCH_CHECK(
      num_experts > 0 && inter > 0 && K > 0,
      "xpu_sdec::mxfp4_decode_gate_up_quant: num_experts, inter, and K must be positive");
  const int64_t min_scale_rows = ptr_A.size(0) + 3 * num_experts;
  TORCH_CHECK(
      (ptr_D_scale.dtype() == at::kFloat8_e8m0fnu ||
       ptr_D_scale.dtype() == at::kByte) &&
          ptr_D_scale.dim() == 2 && ptr_D_scale.size(1) == inter / 32 &&
          ptr_D_scale.is_contiguous() && ptr_D_scale.size(0) >= min_scale_rows,
      "xpu_sdec::mxfp4_decode_gate_up_quant: ptr_D_scale must have at least "
      "routed_rows + 3 * num_experts (",
      min_scale_rows,
      ") rows");
  TORCH_CHECK(
      b_prepacked && greedy_b_prepack_group(GreedyDtype::MXFP4) > 0,
      "xpu_sdec::mxfp4_decode_gate_up_quant requires prepacked MXFP4 weights");
  TORCH_CHECK(
      ptr_A.dim() == 2 && ptr_A.size(1) == K / 2 && ptr_A.is_contiguous(),
      "xpu_sdec::mxfp4_decode_gate_up_quant: bad ptr_A");
  TORCH_CHECK(
      ptr_B.dim() == 3 && ptr_B.size(0) == num_experts && ptr_B.size(1) == N2 &&
          ptr_B.is_contiguous(),
      "xpu_sdec::mxfp4_decode_gate_up_quant: bad ptr_B");
  const int64_t b_k = 2 * ptr_B.size(2);
  TORCH_CHECK(b_k >= K && b_k % 32 == 0,
              "xpu_sdec::mxfp4_decode_gate_up_quant: ptr_B K < K or not multiple of 32");
  TORCH_CHECK(
      ptr_A_scale.is_contiguous() &&
          ptr_A_scale.numel() >= min_scale_rows * (K / 32) &&
          (ptr_A_scale.dim() != 2 ||
           (ptr_A_scale.size(0) >= min_scale_rows &&
            ptr_A_scale.size(1) == K / 32)),
      "xpu_sdec::mxfp4_decode_gate_up_quant: bad ptr_A_scale");
  TORCH_CHECK(
      ptr_B_scale.dim() == 3 && ptr_B_scale.size(0) == num_experts &&
          ptr_B_scale.size(1) == N2 && ptr_B_scale.size(2) == b_k / 32 &&
          ptr_B_scale.stride(1) == 1 && ptr_B_scale.stride(2) == N2 &&
          ptr_B_scale.stride(0) == (b_k / 32) * N2,
      "xpu_sdec::mxfp4_decode_gate_up_quant: ptr_B_scale must be N-contiguous [E, 2*inter, b_k/32]");
  TORCH_CHECK(
      rows_per_expert.dim() == 1 && rows_per_expert.numel() == num_experts &&
          rows_per_expert.scalar_type() == at::kInt &&
          rows_per_expert.is_contiguous(),
      "xpu_sdec::mxfp4_decode_gate_up_quant: bad rows_per_expert");

  if (expert_plan.has_value()) {
    TORCH_CHECK(
        expert_plan->scalar_type() == at::kInt &&
            expert_plan->is_contiguous() &&
            expert_plan->numel() >= 4 * (num_experts + 1) &&
            reinterpret_cast<uintptr_t>(expert_plan->data_ptr()) % 16 == 0,
        "xpu_sdec::mxfp4_decode_gate_up_quant: bad expert_plan");
  }

  int plan_offset = 0;
  if (expert_plan &&
      shares_decode_plan(ptr_A.size(0), int(num_experts), num_tokens)) {
    const int64_t bytes =
        int64_t(reinterpret_cast<uintptr_t>(expert_plan->data_ptr())) -
        int64_t(reinterpret_cast<uintptr_t>(rows_per_expert.data_ptr()));
    if (bytes != 0 && bytes == int64_t(int32_t(bytes))) plan_offset = int(bytes);
  }
  const bool plan_ready = plan_offset != 0 && expert_plan_ready;

  GateUpQuantArgs args{
      ptr_A.data_ptr(),
      ptr_A_scale.data_ptr(),
      ptr_B.data_ptr(),
      ptr_B_scale.data_ptr(),
      reinterpret_cast<uint8_t*>(ptr_D_q.data_ptr()),
      reinterpret_cast<uint8_t*>(ptr_D_scale.data_ptr()),
      rows_per_expert.data_ptr<int>(),
      int(inter),
      int(K),
      int(num_experts),
      int64_t(ptr_A.size(0)),
      int(b_k),
      plan_offset,
      plan_ready};

  if (!gate_up_quant_takes(
          args.inter,
          args.k,
          args.groups,
          args.total_rows,
          int(num_tokens),
          args.plan_ready)) {
    return false;
  }
  const int eff_plan_offset = args.plan_ready ? 0 : args.plan_offset;
  if (mxfp4_decode_compact(args.groups, args.total_rows)) {
    launch_gate_up_quant_impl<2, 2, true>(dpcpp_queue, args, eff_plan_offset);
  } else {
    launch_gate_up_quant_impl<2, 2, false>(dpcpp_queue, args, eff_plan_offset);
  }
  return true;
}

}  // namespace vllm::sdec
