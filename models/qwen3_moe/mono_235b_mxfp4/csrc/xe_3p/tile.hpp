// SPDX-License-Identifier: Apache-2.0
//
// The MXFP4 decode tile of vllm-xpu-kernels' grouped GEMM (run_tile in
// csrc/xpu/grouped_gemm/xe_3/kernel/xe_moe_decode_mxfp4.hpp, used as it is
// for o_proj and w2) and run_tile_nmap, the same tile where each subgroup's
// B (and B-scale) columns come through a map: the w13 tiles read the gate and
// up columns of the same activations from the stock w13 layout
// [gate 384 | up 384] (GateUpNMap in kernel.hpp). The map sends
// the first column of a subgroup's SG_N block (tile-logical) to the first B
// column it reads (a multiple of 16); D stays tile-logical.
//
// Keep in step with run_tile of the vllm-xpu-kernels revision this plugin is
// built against: run_tile_nmap is that function with b_n_coord = nmap(...).
#pragma once

#include "csrc/xpu/grouped_gemm/xe_3/runner/greedy_mxfp4_traits.hpp"
#include "csrc/xpu/grouped_gemm/xe_3/kernel/xe_moe_decode_mxfp4.hpp"

namespace gpu::cutlass_kernel::grouped_gemm::mxfp4_decode {

// run_tile (one (expert, N tile), its K loop split over KGroups subgroup
// groups) with the B columns of each subgroup taken through `nmap`.
template <class Policy, int Prefetch, int KGroups, class NMap, class Epilogue>
CUTE_DEVICE void run_tile_nmap_epilogue(
    GreedyKernelArguments const& args,
    greedy::PlanRecord rec,
    int n_tile,
    float* group_sums,
    NMap nmap,
    Epilogue&& epilogue) {
  using Cfg = typename Policy::Base;
  using ElementA = typename Cfg::ElementA;
  using ElementB = typename Cfg::ElementB;
  using ElementOutput = typename Cfg::ElementOutput;
  using ElementScaleA = typename Cfg::ElementScaleA;
  using ElementScaleB = typename Cfg::ElementScaleB;
  using TiledMma = typename Policy::TiledMma;
  static_assert(Cfg::ScaleKind == MoEScaleKind::MXBlock && Cfg::PrepackB);
  constexpr int kGroupThreads = Policy::Threads;
  static_assert(kGroupThreads * KGroups == kThreads);

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int kgroup = int(item.get_local_linear_id()) / kGroupThreads;
  const int local_id = int(item.get_local_linear_id()) - kgroup * kGroupThreads;
  const int sg_id = local_id / 16;

  const int m = rec.rows;
  const int n = args.n;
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
  auto D = make_tensor(
      make_gmem_ptr(static_cast<ElementOutput*>(args.d) + row * n),
      make_layout(
          make_shape(m, n, 1),
          cutlass::make_cute_packed_stride(
              typename Cfg::StrideD{}, cute::make_shape(m, n, 1))))(_, _, 0);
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
  Tensor cD = make_identity_tensor(D.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(n_tile, _));
  Tensor gD =
      local_tile(cD, wg_tile, make_coord(_0{}, n_tile, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_copy_a = tiled_copy_a.get_slice(local_id);

  using Geometry = detail::MoESubgroupShape<TiledMma, decltype(wg_tile)>;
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
  // this subgroup's B columns (NMap: tile-logical -> B)
  const int b_n_coord = nmap(
      n_tile * Geometry::BLK_N + (sg_id % Geometry::SG_NUMS_N) * Geometry::SG_N);
  PrepackedB prepacked_b(
      raw_pointer_cast(B.data()),
      int(shape<0>(B)),
      int(shape<1>(B)),
      b_n_coord,
      sg_id / Geometry::SG_NUMS_N,
      n_tile * Geometry::BLK_N,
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
  const int m_coord = (sg_id / Geometry::SG_NUMS_N) * SG_M;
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
          GroupK>(SB, b_n_coord, 0, k_tiles);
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
          tiled_copy_scaleB, b_n_coord, 0, k_tiles);
  // This group's share of the K loop.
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

  // Equal step counts keep the per-K-tile workgroup barrier matched.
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

  if constexpr (KGroups > 1) {
    constexpr int kAcc = decltype(size(tCrD.layout()))::value;
    if (kgroup > 0) {
      CUTE_UNROLL
      for (int i = 0; i < kAcc; ++i)
        group_sums[((kgroup - 1) * kAcc + i) * kGroupThreads + local_id] =
            tCrD(i);
    }
    sycl::group_barrier(item.get_group());
    if (kgroup == 0) {
      CUTE_UNROLL
      for (int g = 1; g < KGroups; ++g) {
        CUTE_UNROLL
        for (int i = 0; i < kAcc; ++i)
          tCrD(i) += group_sums[((g - 1) * kAcc + i) * kGroupThreads + local_id];
      }
    }
  }
  epilogue(tCrD, D, gD, mma, local_id, kgroup);
}

template <class Policy, int Prefetch, int KGroups, class NMap>
CUTE_DEVICE void run_tile_nmap(
    GreedyKernelArguments const& args,
    greedy::PlanRecord rec,
    int n_tile,
    float* group_sums,
    NMap nmap) {
  run_tile_nmap_epilogue<Policy, Prefetch, KGroups>(
      args, rec, n_tile, group_sums, nmap,
      [&](auto& tCrD, auto& D, auto const& gD, auto const& mma, int local_id, int kgroup) {
        if (kgroup > 0) return;
        moe_greedy_epilogue<void, false, false, false>(
            tCrD, D, D, gD, mma, local_id, false, false);
      });
}

}  // namespace gpu::cutlass_kernel::grouped_gemm::mxfp4_decode
