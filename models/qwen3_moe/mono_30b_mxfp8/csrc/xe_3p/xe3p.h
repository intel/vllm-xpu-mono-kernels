// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/all.h>

#include <cstdint>
#include <vector>

namespace vllm::mono_q3moe_30b_mxfp8::xe3 {

int64_t slm_bytes();
int64_t resident_work_groups();
int64_t max_rows();
int64_t max_context();
torch::Tensor health(int64_t device);

void register_layer(int64_t layer, const std::vector<torch::Tensor>& tensors);

bool decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping);

}  // namespace vllm::mono_q3moe_30b_mxfp8::xe3
