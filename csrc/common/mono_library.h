// SPDX-License-Identifier: Apache-2.0
// Registers a model's ops in its own namespace torch.ops.xpu_mono_<model>.
// MONO_OP_NAMESPACE is defined per model by mono_add_model_library (cmake).
#pragma once
#include <torch/library.h>

#ifndef MONO_OP_NAMESPACE
  #error "MONO_OP_NAMESPACE must be defined (mono_add_model_library)"
#endif
#define MONO_TORCH_LIBRARY_EXPAND(NS, M) TORCH_LIBRARY(NS, M)
#define MONO_TORCH_LIBRARY(M) MONO_TORCH_LIBRARY_EXPAND(MONO_OP_NAMESPACE, M)
