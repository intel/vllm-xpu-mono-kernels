// SPDX-License-Identifier: Apache-2.0
//
// Host side of the Qwen3-235B MXFP4 TP4 mono decode layer on Xe3p (CRI),
// the implementation library. Called from interface.cpp.
#pragma once

#include <torch/all.h>

#include <cstdint>
#include <vector>

namespace vllm::mono_q3moe::xe3 {

int64_t slm_bytes();
int64_t resident_work_groups();
int64_t max_rows();
int64_t max_context();

torch::Tensor health(int64_t device);
void fault_inject(int64_t device, int64_t delta);

int64_t ipc_create(int64_t bytes);
std::vector<int64_t> ipc_export(int64_t handle);
int64_t ipc_open(
    int64_t handle,
    int64_t peer_rank,
    std::vector<int64_t> peer_info,
    int64_t local_fd);
int64_t ipc_ptr(int64_t handle, int64_t peer_rank);
int64_t mbox_bytes();

void register_layer(
    int64_t layer,
    int64_t rank,
    int64_t tp,
    int64_t mbox,
    const std::vector<int64_t>& peers,
    const std::vector<torch::Tensor>& tensors);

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

}  // namespace vllm::mono_q3moe::xe3
