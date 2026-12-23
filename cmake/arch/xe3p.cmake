# SPDX-License-Identifier: Apache-2.0
# Defaults scoped to a single library.
set(MONO_ARCH_AOT_DEFAULT "cri,cri-a0")
set(MONO_ARCH_DEFINES SYCL_INTEL_TARGET=35 VLLM_XPU_ENABLE_XE3
    __SYCL_TARGET_INTEL_GPU_CRI__)
