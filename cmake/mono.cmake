# SPDX-License-Identifier: Apache-2.0
# Helpers for the model folders' CMakeLists.txt.
#
# mono_add_model_library(
#   NAME <model>                 # unique variant name; library libmono_<model>.so,
#                                #   ops in torch.ops.xpu_mono_<model>
#   SOURCES ... INCLUDES ... DEFINES ...
#   COMPILE_OPTIONS ... LINK_OPTIONS ...       # extra, model-specific
#   BACKEND_OPTIONS "<ocloc options>")
#
# The library is written to ${MONO_OUTPUT_DIR}/<model>/ (setup.py copies it
# into the model's Python package).
function(mono_add_model_library)
  cmake_parse_arguments(
    PARSE_ARGV 0 M "" "NAME;BACKEND_OPTIONS"
    "SOURCES;INCLUDES;DEFINES;COMPILE_OPTIONS;LINK_OPTIONS")
  # Function scope keeps profiles isolated even within one model directory.
  if(NOT M_NAME IN_LIST MONO_SELECTED_LIBRARIES)
    return()
  endif()
  set(arch "${MONO_ARCH_${M_NAME}}")
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/arch/${arch}.cmake")
  # An empty per-variant override selects JIT. Accept the legacy device name.
  set(_aot_var MONO_AOT_DEVICES_${M_NAME})
  set(_sycl_target "${MONO_SYCL_TARGET}")
  if(DEFINED ${_aot_var})
    set(_sycl_target "${${_aot_var}}")
  elseif(DEFINED ENV{${_aot_var}})
    set(_sycl_target "$ENV{${_aot_var}}")
  endif()
  if(_sycl_target STREQUAL "")
    set(_sycl_target spir64)
  elseif(MONO_SYCL_TARGET STREQUAL "intel_gpu_${_sycl_target}")
    set(_sycl_target "${MONO_SYCL_TARGET}")
  elseif(NOT _sycl_target STREQUAL MONO_SYCL_TARGET)
    message(FATAL_ERROR "${M_NAME}: expected ${MONO_SYCL_TARGET} or empty for JIT")
  endif()

  set(_target mono_${M_NAME})
  add_library(${_target} SHARED ${M_SOURCES})
  set_target_properties(
    ${_target}
    PROPERTIES OUTPUT_NAME mono_${M_NAME}
               LIBRARY_OUTPUT_DIRECTORY ${MONO_OUTPUT_DIR}/${M_NAME}
               CXX_STANDARD 20
               POSITION_INDEPENDENT_CODE ON)
  target_include_directories(${_target} PRIVATE ${M_INCLUDES} ${MONO_COMMON_DIR})
  target_compile_definitions(${_target} PRIVATE MONO_OP_NAMESPACE=xpu_mono_${M_NAME}
                                                ${MONO_ARCH_DEFINES} ${M_DEFINES})
  set(_sycl_flags -fsycl -fsycl-targets=${_sycl_target})
  target_compile_options(${_target} PRIVATE ${_sycl_flags} -O3 -DNDEBUG
                         -Wno-unused-command-line-argument ${M_COMPILE_OPTIONS})
  set(_link ${_sycl_flags} -Wno-unused-command-line-argument
      -fsycl-max-parallel-link-jobs=16 -flink-huge-device-code
      "-Xspirv-translator;-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate"
  )
  if(M_BACKEND_OPTIONS)
    list(APPEND _link "SHELL:-Xsycl-target-backend=${_sycl_target} \"${M_BACKEND_OPTIONS}\"")
  endif()
  target_link_options(${_target} PRIVATE ${_link} ${M_LINK_OPTIONS})
  if(UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    # Host-only security hardening via -Xarch_host so SYCL device
    # codegen and kernel performance remain unaffected.
    target_compile_options(
      ${_target}
      PRIVATE
        -Wformat
        -Wformat-security
        -Werror=format-security
        -Wimplicit-fallthrough
        "$<$<NOT:$<CONFIG:Debug>>:SHELL:-Xarch_host -D_FORTIFY_SOURCE=3>"
        "$<$<NOT:$<CONFIG:Debug>>:SHELL:-Xarch_host -D_GLIBCXX_ASSERTIONS>"
        "$<$<NOT:$<CONFIG:Debug>>:SHELL:-Xarch_host -fstack-protector-strong>"
        "$<$<NOT:$<CONFIG:Debug>>:SHELL:-Xarch_host -fstack-clash-protection>"
        "$<$<NOT:$<CONFIG:Debug>>:SHELL:-Xarch_host -fcf-protection=full>"
    )
    target_link_options(
      ${_target}
      PRIVATE
        "$<$<NOT:$<CONFIG:Debug>>:-Wl,-z,noexecstack>"
        "$<$<NOT:$<CONFIG:Debug>>:-Wl,-z,relro,-z,now>"
    )
  endif()
  target_link_libraries(${_target} PRIVATE ${TORCH_LIBRARIES} ${C10_XPU_LIB}
                                           ${TORCH_XPU_LIB} ze_loader)
  message(STATUS "vllm-xpu-mono-kernels: model ${M_NAME} (${_sycl_target})")
endfunction()
