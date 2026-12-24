# SPDX-License-Identifier: Apache-2.0
function(add_qwen3_xe3p_variant name tile)
  if(NOT name IN_LIST MONO_SELECTED_LIBRARIES)
    return()
  endif()
  set(VXK "${VLLM_XPU_KERNELS_SRC}")
  if(NOT VXK AND DEFINED ENV{VLLM_XPU_KERNELS_SRC})
    set(VXK "$ENV{VLLM_XPU_KERNELS_SRC}")
  endif()
  set(CUTLASS "${CUTLASS_SYCL_SRC}")
  if(NOT CUTLASS AND DEFINED ENV{CUTLASS_SYCL_SRC})
    set(CUTLASS "$ENV{CUTLASS_SYCL_SRC}")
  endif()
  if(NOT CUTLASS)
    set(CUTLASS "${VXK}/.deps/cutlass-sycl-src")
  endif()
  if(NOT EXISTS "${CUTLASS}/include/cute/tensor.hpp")
    message(FATAL_ERROR "qwen3_moe: set CUTLASS_SYCL_SRC to a "
                        "cutlass-sycl checkout")
  endif()
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "2026.2")
    set(_grf "-internal_options -cl-intel-512-GRF-per-thread")
  else()
    set(_grf "")  # maximum_registers<512> in the kernel properties
  endif()

  if(NOT EXISTS "${VXK}/csrc/xpu/grouped_gemm/xe_3/kernel/${tile}")
    message(FATAL_ERROR "${name}: VLLM_XPU_KERNELS_SRC must provide ${tile}")
  endif()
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
    BACKEND_OPTIONS "${_grf}"
    LINK_OPTIONS -Wno-sycl-target -fsycl-device-code-split=per_kernel
                 "SHELL:-Xs \"-options \\\"-igc_opts 'VectorAliasBBThreshold=10000'\\\"\"")
endfunction()

add_qwen3_xe3p_variant(qwen3_moe_235b_mxfp4_tp4_xe3p xe_moe_decode_mxfp4.hpp)
add_qwen3_xe3p_variant(qwen3_moe_30b_mxfp8_tp1_xe3p xe_moe_decode_mxfp8.hpp)
