// SPDX-License-Identifier: Apache-2.0
//
// Decode-only "mono" decoder layer for Qwen3-30B-A3B MXFP8 (FP8 attention)
// (intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP8-FP8ATTN-CT-AutoRound) at TP1 on
// Xe3p (CRI): one resident kernel per decoder layer (32 work-groups x 256
// work-items, one per Xe core). No inter-GPU communication (TP=1).
#pragma once

#include <torch/all.h>

#include <cstdint>
#include <vector>

namespace vllm::mono_q3moe_30b_mxfp8 {

bool mono_q3moe_30b_supported(int64_t device);
int64_t mono_q3moe_30b_max_rows();
int64_t mono_q3moe_30b_max_context();
torch::Tensor mono_q3moe_30b_health(int64_t device);

// Registers one decoder layer (18 tensors, used in place except qkv_proj and
// o_proj weights which are prepacked once into the Xe3 MXFP8 DPAS B layout).
void mono_q3moe_30b_register_layer(
    int64_t layer,
    const std::vector<torch::Tensor>& tensors);

// One decode step of layer `layer` on the current XPU stream.
// Returns false (nothing launched) when rows is not 1, 2, 4, 8 or 16.
bool mono_q3moe_30b_decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping);

}  // namespace vllm::mono_q3moe_30b_mxfp8
