// SPDX-License-Identifier: Apache-2.0
//
// Decode-only "mono" decoder layer for Qwen3-235B-A22B MXFP4
// (intel-ai/Qwen3-235B-A22B-Instruct-2507-MXFP4) at TP4 on Xe3p (CRI): one
// resident kernel per decoder layer (32 work-groups x 256 work-items, one per
// Xe core), both tensor-parallel all-reduces done inside the kernel through
// mailboxes in the peer cards' memory (Level Zero IPC).
//
// The ops are registered into torch.ops._xpu_C (torch_bindings.cpp, a library
// fragment next to vllm-xpu-kernels' own ops). Checked here (the device must
// be CRI with at least 32 Xe cores), implemented in xe_3p/. Python wrapper:
// vllm_xpu_mono_decode.
//
// Use (one process per GPU, TP ranks 0..3, the same calls in the same order
// on every rank):
//   1. mono_q3moe_supported(device) on every rank; agree before going on.
//   2. h = mono_q3moe_ipc_create(mono_q3moe_mbox_bytes());
//      exchange mono_q3moe_ipc_export(h) between the ranks;
//      mono_q3moe_ipc_open(h, p, info_p, -1) for every peer p;
//      own = mono_q3moe_ipc_ptr(h, -1); peers[p] = mono_q3moe_ipc_ptr(h, p).
//   3. mono_q3moe_register_layer(i, rank, 4, own, peers, tensors_i) for every
//      decoder layer (after the weights are loaded and processed, and again
//      when the KV cache is re-bound).
//   4. every decode step (may be captured in an XPU graph): for each layer,
//      mono_q3moe_decode_layer(i, ...) with 1, 2, 4, 8 or 16 rows (pad the
//      batch: padding rows have seq_len 0 and slot -1); False = not launched.
//   5. mono_q3moe_health(device)[0] != 0: an in-kernel wait for a peer gave up
//      (outputs are garbage): stop every rank.
#pragma once

#include <torch/all.h>

#include <cstdint>
#include <vector>

namespace vllm::mono_q3moe {

// CRI with at least 32 Xe cores and the work-group's shared local memory
// (cached per device). The other device ops raise on any other device.
bool mono_q3moe_supported(int64_t device);
// Largest row bucket (16) and the longest context the kernels serve.
int64_t mono_q3moe_max_rows();
int64_t mono_q3moe_max_context();
// int32 [8] health words of the device: [0] FAILED (sticky), [1] waits that
// gave up.
torch::Tensor mono_q3moe_health(int64_t device);
// Tests only: delta != 0, this rank sends no all-reduce data (its peers' waits
// give up, FAILED); 0: normal again (a test re-creates the processes).
void mono_q3moe_fault_inject(int64_t device, int64_t delta);

int64_t mono_q3moe_ipc_create(int64_t bytes);
std::vector<int64_t> mono_q3moe_ipc_export(int64_t handle);
int64_t mono_q3moe_ipc_open(
    int64_t handle,
    int64_t peer_rank,
    std::vector<int64_t> peer_info,
    int64_t local_fd);
int64_t mono_q3moe_ipc_ptr(int64_t handle, int64_t peer_rank);
int64_t mono_q3moe_mbox_bytes();

// tensors: see xe_3p/ops.cpp (register_layer). tp: 4, or 1 for
// single-card tests (no all-reduce; mbox / peers unused).
void mono_q3moe_register_layer(
    int64_t layer,
    int64_t rank,
    int64_t tp,
    int64_t mbox,
    std::vector<int64_t> peers,
    const std::vector<torch::Tensor>& tensors);

// One decode step of layer `layer` on the current XPU stream. hidden /
// residual: the layer's input ([rows, 4096] bf16; residual zeros for layer
// 0); hid_out: the MoE output after the all-reduce; res_out: the residual
// after the attention. positions int64 [rows], block_table int32 [rows, n],
// seq_lens int32 [rows] (cached tokens + 1), slot_mapping int64 [rows].
// Returns false (nothing launched) when rows is not 1, 2, 4, 8 or 16.
bool mono_q3moe_decode_layer(
    int64_t layer,
    const torch::Tensor& hidden,
    const torch::Tensor& residual,
    torch::Tensor& hid_out,
    torch::Tensor& res_out,
    const torch::Tensor& positions,
    const torch::Tensor& block_table,
    const torch::Tensor& seq_lens,
    const torch::Tensor& slot_mapping);

}  // namespace vllm::mono_q3moe
