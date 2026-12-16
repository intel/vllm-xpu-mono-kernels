# Qwen3.5 / Qwen3.6 35B-A3B (FP8 per-tensor) TP2 mono decode layers, Xe2
# (Battlemage, BMG-G31: 32 Xe cores). Plain SYCL + joint_matrix: no
# vllm-xpu-kernels or cutlass-sycl headers are needed.
#
# One translation unit per layer kind and dtype (xe_2/*.cpp): two layer kernels
# in one device image run slower (code layout), so the units stay separate.
file(GLOB _KERNELS ${CMAKE_CURRENT_SOURCE_DIR}/csrc_35b_a3b_fp8/xe_2/*.cpp)
mono_add_model_library(
  NAME qwen3_5_35b_a3b_fp8_tp2_xe2
  AOT_DEVICES_DEFAULT "bmg,bmg-g31-a0"
  SOURCES ${_KERNELS}
          ${CMAKE_CURRENT_SOURCE_DIR}/csrc_35b_a3b_fp8/mono_q35_interface.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/csrc_35b_a3b_fp8/torch_bindings.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/csrc_35b_a3b_fp8
           ${CMAKE_CURRENT_SOURCE_DIR}/csrc_35b_a3b_fp8/xe_2
  COMPILE_OPTIONS -fno-sycl-instrument-device-code
  BACKEND_OPTIONS "-internal_options -cl-intel-256-GRF-per-thread")
