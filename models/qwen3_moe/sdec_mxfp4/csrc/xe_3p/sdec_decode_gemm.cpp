// SPDX-License-Identifier: Apache-2.0
// Lean dedicated Xe3p (CRI) decode GEMMs built directly on SYCL-TLA headers:
//   1. mxfp4_o_proj:  [M, K/2] e2m1x2 x [N, K/2] e2m1x2 (K-contiguous) -> [M, N] bf16
//      Winner: SdecMxfp4Gemm<16, 64, 512, 8, 16, 3, true>  (5.10 us/L, 873 GB/s, 0-ULP)
//      Scalar: SdecMxfp4Gemm<16, 64, 512, 8, 16, 2, false> (M < 4, 0-ULP)
//   2. bf16_qkv_proj: [M, K] bf16 x [K, N] bf16 (N-contiguous) -> [M, N] bf16
//      Winner: Bf16Gemm<16, 32, 32, 16, 16, 5, LayoutAB>   (16.11 us/L, 1172 GB/s,
//      -1.10 us/L vs stock S2 across M=1..16).
//
// Only the 3 verified winning kernels are compiled (zero binary bloat, 0 spill).
// Reuses per-device cached dummy C & workspace buffers (zero at::empty in graphs).

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#include "csrc/xpu/gemm/sycltla/xe_3/gemm_kernel.hpp"
#include "sdec_ops.h"

namespace vllm::sdec {

namespace {

namespace xe3 = vllm::xpu::gemm::xe3;
namespace cfg = vllm::xpu::gemm::xe3::config;

template <class Kernel>
struct SdecGemmKernel : public Kernel {
  using Kernel::operator();
};

template <class GemmKernel>
void launch_sdec_gemm_kernel(
    const typename GemmKernel::Arguments& arguments,
    void* workspace,
    sycl::queue& queue) {
  namespace sycl_exp = sycl::ext::oneapi::experimental;

  auto status = GemmKernel::initialize_workspace(arguments, workspace, &queue);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "sdec GEMM workspace initialization failed: ",
      cutlassGetStatusString(status));

  auto params = GemmKernel::to_underlying_arguments(arguments, workspace);
  const auto block = GemmKernel::get_block_shape();
  const auto grid = GemmKernel::get_grid_shape(params);

  compat::experimental::launch_policy policy{
      compat::dim3(grid.x, grid.y, grid.z),
      compat::dim3(block.x, block.y, block.z),
      compat::experimental::launch_properties{
          sycl_exp::work_group_scratch_size(GemmKernel::SharedStorageSize)},
      compat::experimental::kernel_properties{
          sycl_exp::sub_group_size<GemmKernel::DispatchPolicy::SubgroupSize>,
          VLLM_GRF_PROP(VLLM_GRF_SIZE)}};

  using WrappedKernel = SdecGemmKernel<GemmKernel>;
  compat::experimental::launch<
      cutlass::device_kernel<WrappedKernel>,
      WrappedKernel,
      false>(policy, queue, params);
}

// ============================================================================
// 1. MXFP4 o_proj decode GEMM (plain GemmUniversal, no swizzle)
// ============================================================================
template <
    int WG_M,
    int WG_N,
    int WG_K,
    int SG_M,
    int SG_N,
    int Stages,
    bool Use2DBlockLoadScaleA>
struct SdecMxfp4Gemm {
  static constexpr bool kUse2DScaleA = Use2DBlockLoadScaleA;
  using TileShape =
      cute::Shape<cute::Int<WG_M>, cute::Int<WG_N>, cute::Int<WG_K>>;
  using TiledMma = cfg::XeBlockScalingTiledMMA<
      WG_M,
      WG_N,
      WG_K,
      SG_M,
      SG_N,
      float,
      xe3::Mxfp4DataType>;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopIntelXeXMX16BlockScaled<
      Stages,
      cute::Int<xe3::kMxBlockSize>,
      cutlass::gemm::KernelXe,
      Use2DBlockLoadScaleA>;
  using EpilogueDispatchPolicy = cutlass::epilogue::IntelXeGeneric;
  using StrideA = cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>;
  using StrideB = cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor>;
  using StrideScale = cute::Stride<cute::_1, int64_t, int64_t>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      GEMMDispatchPolicy,
      TileShape,
      cute::tuple<xe3::Mxfp4DataType, xe3::Mxfp4ScaleType>,
      cute::tuple<StrideA, StrideScale>,
      cute::tuple<xe3::Mxfp4DataType, xe3::Mxfp4ScaleType>,
      cute::tuple<StrideB, StrideScale>,
      TiledMma,
      cute::tuple<void, void>,
      void,
      void,
      cute::identity,
      cute::tuple<void, void>,
      void,
      void,
      cute::identity>;

  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<
      float,
      float,
      float,
      float,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using FusionCallbacks = cutlass::epilogue::fusion::FusionCallbacks<
      EpilogueDispatchPolicy,
      EpilogueOp,
      TileShape,
      decltype(cute::tile_shape(TiledMma()))>;
  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
      EpilogueDispatchPolicy,
      TileShape,
      cute::Shape<cute::_8, cute::_32>,
      float,
      cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
      cutlass::bfloat16_t,
      cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>,
      FusionCallbacks,
      void,
      void>;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <class Config>
void run_sdec_mxfp4_config(const xe3::GemmArgs& args, int device_idx) {
  using Gemm = typename Config::Gemm;
  using GemmKernel = typename Gemm::GemmKernel;
  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;
  using StrideScaleA = typename Config::CollectiveMainloop::StrideScaleA;
  using StrideScaleB = typename Config::CollectiveMainloop::StrideScaleB;

  const int m = args.m;
  const int n = args.n;
  const int k = args.k;
  const auto opts = at::TensorOptions().device(at::Device(at::kXPU, device_idx));
  at::Tensor dummy_c = at::empty({int64_t{m} * n}, opts.dtype(at::kFloat));

  typename GemmKernel::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      typename GemmKernel::ProblemShape{m, n, k, 1},
      {
          reinterpret_cast<xe3::Mxfp4DataType*>(args.a),
          cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1)),
          reinterpret_cast<xe3::Mxfp4DataType*>(args.b),
          cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1)),
          reinterpret_cast<xe3::Mxfp4ScaleType*>(args.a_scale),
          cutlass::make_cute_packed_stride(
              StrideScaleA{},
              cute::make_shape(args.scale_a_pitch, k / xe3::kMxBlockSize, 1)),
          reinterpret_cast<xe3::Mxfp4ScaleType*>(args.b_scale),
          cutlass::make_cute_packed_stride(
              StrideScaleB{},
              cute::make_shape(args.scale_b_pitch, k / xe3::kMxBlockSize, 1)),
      },
      {
          {1.0f, 0.0f},
          dummy_c.data_ptr<float>(),
          cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1)),
          reinterpret_cast<cutlass::bfloat16_t*>(args.out),
          cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1)),
      },
      cutlass::KernelHardwareInfo{},
  };
  arguments.hw_info.sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
          arguments.hw_info.device_id);
  arguments.scheduler.raster_order = xe3::raster_order_for<GemmKernel>(m, n);
  arguments.scheduler.max_swizzle_size = xe3::kGemmSwizzleSize;

  auto status = xe3::scaled_can_implement<Config>(arguments);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "sdec mxfp4_o_proj cannot implement m=",
      m,
      " n=",
      n,
      " k=",
      k,
      " scale_a_pitch=",
      args.scale_a_pitch,
      ": ",
      cutlassGetStatusString(status));

  const size_t ws_size = Gemm::get_workspace_size(arguments);
  at::Tensor workspace =
      ws_size > 0
          ? at::empty({static_cast<int64_t>(ws_size)}, opts.dtype(at::kByte))
          : at::Tensor();
  launch_sdec_gemm_kernel<GemmKernel>(
      arguments,
      workspace.defined() ? workspace.data_ptr() : nullptr,
      *args.queue);
}

using OProjCfg2D = SdecMxfp4Gemm<16, 64, 512, 8, 16, 3, true>;
using OProjCfgScalar = SdecMxfp4Gemm<16, 64, 512, 8, 16, 2, false>;

// ============================================================================
// 2. BF16 qkv_proj decode GEMM (WG_K=32, Stages=5, 2 SGs/WG = 1172-1181 GB/s)
// ============================================================================
using QkvCfgBest = xe3::Bf16Gemm<16, 32, 32, 16, 16, 5, xe3::LayoutAB>;

template <class Config>
void run_bf16_plain_config(const xe3::GemmArgs& args, int device_idx) {
  using Gemm = typename Config::Gemm;
  using GemmKernel = typename Gemm::GemmKernel;

  const auto opts = at::TensorOptions().device(at::Device(at::kXPU, device_idx));
  at::Tensor dummy_c =
      at::empty({int64_t{args.m} * args.n}, opts.dtype(at::kFloat));
  auto arguments =
      xe3::make_arguments_unscaled<Config, cutlass::bfloat16_t, cutlass::bfloat16_t>(
          args, dummy_c.data_ptr<float>());

  auto status = Gemm().can_implement(arguments);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "sdec bf16_qkv_proj cannot implement m=",
      args.m,
      " n=",
      args.n,
      " k=",
      args.k,
      ": ",
      cutlassGetStatusString(status));

  const size_t ws_size = Gemm::get_workspace_size(arguments);
  at::Tensor workspace =
      ws_size > 0
          ? at::empty({static_cast<int64_t>(ws_size)}, opts.dtype(at::kByte))
          : at::Tensor();
  launch_sdec_gemm_kernel<GemmKernel>(
      arguments,
      workspace.defined() ? workspace.data_ptr() : nullptr,
      *args.queue);
}

}  // namespace

void mxfp4_o_proj(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    torch::Tensor& out) {
  TORCH_CHECK(a.is_xpu(), "mxfp4_o_proj: a must be on XPU");
  TORCH_CHECK(
      a_scale.device() == a.device() && b.device() == a.device() &&
          b_scale.device() == a.device() && out.device() == a.device(),
      "mxfp4_o_proj: all tensors must be on the same XPU device as a");
  const at::DeviceGuard guard(a.device());
  const int device_idx = a.get_device();
  sycl::queue& queue = c10::xpu::getCurrentXPUStream().queue();

  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "a, b, out must be 2D");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous(),
              "a [M, K/2], b [N, K/2], out [M, N] must be contiguous");
  TORCH_CHECK(
      a.scalar_type() == at::kByte || a.scalar_type() == at::kFloat4_e2m1fn_x2,
      "a must be uint8 or float4_e2m1fn_x2");
  TORCH_CHECK(
      b.scalar_type() == at::kByte || b.scalar_type() == at::kFloat4_e2m1fn_x2,
      "b must be uint8 or float4_e2m1fn_x2");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");

  const int m = static_cast<int>(a.size(0));
  const int packed_k = static_cast<int>(a.size(1));
  const int k = packed_k * 2;
  const int n = static_cast<int>(b.size(0));
  TORCH_CHECK(
      b.size(1) == packed_k && out.size(0) == m && out.size(1) == n,
      "mxfp4_o_proj shape mismatch");
  TORCH_CHECK(
      k % 32 == 0 && n % 32 == 0, "mxfp4_o_proj requires K, N multiples of 32");

  TORCH_CHECK(
      (a_scale.scalar_type() == at::kByte ||
       a_scale.scalar_type() == at::kFloat8_e8m0fnu) &&
          a_scale.dim() == 2 && a_scale.size(0) == k / 32 &&
          a_scale.size(1) >= m &&
          (a_scale.stride(1) == 1 || a_scale.size(1) == 1),
      "a_scale must be M-contiguous e8m0/uint8 [K/32, M_pitch]");
  TORCH_CHECK(
      (b_scale.scalar_type() == at::kByte ||
       b_scale.scalar_type() == at::kFloat8_e8m0fnu) &&
          b_scale.dim() == 2 && b_scale.size(0) == k / 32 &&
          b_scale.size(1) == n && b_scale.is_contiguous(),
      "b_scale must be N-contiguous e8m0/uint8 [K/32, N]");

  const int scale_a_pitch = static_cast<int>(a_scale.stride(0));
  const int scale_b_pitch = static_cast<int>(b_scale.stride(0));

  xe3::GemmArgs args{};
  args.a = a.data_ptr();
  args.a_scale = a_scale.data_ptr();
  args.b = b.data_ptr();
  args.b_scale = b_scale.data_ptr();
  args.out = out.data_ptr();
  args.bias = nullptr;
  args.m = m;
  args.n = n;
  args.k = k;
  args.scale_a_pitch = scale_a_pitch;
  args.scale_b_pitch = scale_b_pitch;
  args.b_pitch = n;
  args.out_pitch = n;
  args.queue = &queue;
  args.b_layout = xe3::WeightLayout::kBA;

  if (m < 4 || (scale_a_pitch % 4) != 0) {
    run_sdec_mxfp4_config<OProjCfgScalar>(args, device_idx);
  } else {
    run_sdec_mxfp4_config<OProjCfg2D>(args, device_idx);
  }
}

void bf16_qkv_proj(
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& out) {
  TORCH_CHECK(a.is_xpu(), "bf16_qkv_proj: a must be on XPU");
  TORCH_CHECK(
      b.device() == a.device() && out.device() == a.device(),
      "bf16_qkv_proj: all tensors must be on the same XPU device as a");
  const at::DeviceGuard guard(a.device());
  const int device_idx = a.get_device();
  sycl::queue& queue = c10::xpu::getCurrentXPUStream().queue();

  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "a, b, out must be 2D");
  TORCH_CHECK(
      a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
          out.scalar_type() == at::kBFloat16,
      "bf16_qkv_proj requires bfloat16");
  TORCH_CHECK(
      a.is_contiguous() && b.is_contiguous() && out.is_contiguous(),
      "a [M, K], b [K, N] (N-contiguous), out [M, N] must be contiguous");

  const int m = static_cast<int>(a.size(0));
  const int k = static_cast<int>(a.size(1));
  const int n = static_cast<int>(b.size(1));
  TORCH_CHECK(b.size(0) == k && out.size(0) == m && out.size(1) == n,
              "bf16_qkv_proj shape mismatch");

  xe3::GemmArgs args{};
  args.a = a.data_ptr();
  args.b = b.data_ptr();
  args.out = out.data_ptr();
  args.bias = nullptr;
  args.m = m;
  args.n = n;
  args.k = k;
  args.b_pitch = n;
  args.out_pitch = n;
  args.queue = &queue;
  args.b_layout = xe3::WeightLayout::kAB;

  run_bf16_plain_config<QkvCfgBest>(args, device_idx);
}

}  // namespace vllm::sdec
