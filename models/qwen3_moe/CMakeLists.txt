# SPDX-License-Identifier: Apache-2.0
function(_resolve_qwen3_xe3p_deps name tile out_vxk out_cutlass out_grf)
  set(_vxk "${VLLM_XPU_KERNELS_SRC}")
  if(NOT _vxk AND DEFINED ENV{VLLM_XPU_KERNELS_SRC})
    set(_vxk "$ENV{VLLM_XPU_KERNELS_SRC}")
  endif()
  if(NOT EXISTS "${_vxk}/csrc/xpu/grouped_gemm/xe_3/kernel/${tile}")
    message(FATAL_ERROR "${name}: VLLM_XPU_KERNELS_SRC must provide ${tile}")
  endif()

  set(_cutlass "${CUTLASS_SYCL_SRC}")
  if(NOT _cutlass)
    set(_cutlass "$ENV{CUTLASS_SYCL_SRC}")
  endif()
  if(NOT _cutlass AND EXISTS "${_vxk}/.deps/cutlass-sycl-src/include/cute/tensor.hpp")
    set(_cutlass "${_vxk}/.deps/cutlass-sycl-src")
  endif()
  if(NOT _cutlass)
    # Match CUTLASS_REVISION in the vllm-xpu-kernels checkout in README.md.
    include(FetchContent)
    FetchContent_Declare(mono_sycl_tla
      URL https://codeload.github.com/intel/sycl-tla/tar.gz/7b112378bc05c5155a61f71156de3aa08bc153f9
      URL_HASH SHA256=aa9fd856f3bf0cf74c1e1e9b18060ed2eedd8bbbd0fe623ecb40454d19bcfbb5
      SOURCE_SUBDIR include)  # Headers only; do not configure SYCL-TLA.
    FetchContent_MakeAvailable(mono_sycl_tla)
    set(_cutlass "${mono_sycl_tla_SOURCE_DIR}")
  endif()
  if(NOT EXISTS "${_cutlass}/include/cute/tensor.hpp" OR
     NOT EXISTS "${_cutlass}/include/cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp")
    message(FATAL_ERROR "${name}: incompatible SYCL-TLA at ${_cutlass}. "
                        "Set CUTLASS_SYCL_SRC to the matching intel/sycl-tla checkout (see README.md).")
  endif()

  set(_grf "")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "2026.2")
    set(_grf BACKEND_OPTIONS "-internal_options -cl-intel-512-GRF-per-thread")
  endif()
  set(${out_vxk} "${_vxk}" PARENT_SCOPE)
  set(${out_cutlass} "${_cutlass}" PARENT_SCOPE)
  set(${out_grf} "${_grf}" PARENT_SCOPE)
endfunction()

function(add_qwen3_xe3p_variant name tile)
  if(NOT name IN_LIST MONO_SELECTED_LIBRARIES)
    return()
  endif()
  _resolve_qwen3_xe3p_deps(${name} ${tile} VXK CUTLASS _grf)
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${MONO_IMPL_${name}}/csrc")
  file(GLOB kernels CONFIGURE_DEPENDS "${src}/xe_3p/*.cpp")
  mono_add_model_library(
    NAME ${name}
    SOURCES ${kernels} ${src}/interface.cpp ${src}/torch_bindings.cpp
    INCLUDES ${src} ${src}/xe_3p ${VXK} ${VXK}/csrc ${CUTLASS}/include
             ${CUTLASS}/tools/util/include ${CUTLASS}/applications
    DEFINES VLLM_GRF_SIZE=512 CUTLASS_ENABLE_HEADERS_ONLY CUTLASS_ENABLE_SYCL
            CUTLASS_VERSIONS_GENERATED
    COMPILE_OPTIONS -include ${VXK}/csrc/sycl_first.h -fno-sycl-instrument-device-code
                    -Wno-c++20-extensions -Wno-intel-compat -Wno-pragma-once-outside-header
    ${_grf}
    LINK_OPTIONS -Wno-sycl-target -fsycl-device-code-split=per_kernel
                 "SHELL:-Xs \"-options \\\"-igc_opts 'VectorAliasBBThreshold=10000'\\\"\"")
endfunction()

function(add_qwen3_sdec_xe3p_variant name)
  if(NOT name IN_LIST MONO_SELECTED_LIBRARIES)
    return()
  endif()
  _resolve_qwen3_xe3p_deps(${name} xe_moe_decode_mxfp4.hpp VXK CUTLASS _grf)
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${MONO_IMPL_${name}}/csrc")
  file(GLOB kernels CONFIGURE_DEPENDS "${src}/xe_3p/*.cpp")
  mono_add_model_library(
    NAME ${name}
    SOURCES ${kernels} ${src}/torch_bindings.cpp
    INCLUDES ${src} ${src}/xe_3p ${VXK} ${VXK}/csrc ${CUTLASS}/include
             ${CUTLASS}/tools/util/include ${CUTLASS}/applications
    DEFINES VLLM_GRF_SIZE=512 VLLM_QUANT_ASM_BUILD=1 CUTLASS_ENABLE_HEADERS_ONLY
            CUTLASS_ENABLE_SYCL CUTLASS_VERSIONS_GENERATED
    COMPILE_OPTIONS -include ${VXK}/csrc/sycl_first.h -fno-sycl-instrument-device-code
                    -ftemplate-backtrace-limit=0 -Wno-deprecated-declarations
                    -Wno-c++20-extensions -Wno-intel-compat -Wno-pragma-once-outside-header
    ${_grf}
    LINK_OPTIONS -Wno-sycl-target -fsycl-device-code-split=per_kernel --offload-compress
                 "SHELL:-Xs \"-options \\\"-igc_opts 'VectorAliasBBThreshold=10000'\\\"\"")
endfunction()

add_qwen3_xe3p_variant(qwen3_moe_235b_mxfp4_tp4_xe3p xe_moe_decode_mxfp4.hpp)
add_qwen3_xe3p_variant(qwen3_moe_30b_mxfp8_tp1_xe3p xe_moe_decode_mxfp8.hpp)
add_qwen3_sdec_xe3p_variant(qwen3_moe_sdec_mxfp4_xe3p)
