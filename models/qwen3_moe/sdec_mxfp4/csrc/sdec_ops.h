// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <c10/util/Optional.h>
#include <torch/all.h>

#include <cstdint>
#include <vector>

namespace vllm::sdec {

// Device capability probe (CRI / Xe3p).
bool supported(int64_t device);

// Self-contained Level Zero IPC symmetric memory regions (data + signal pad).
int64_t ipc_create(int64_t data_bytes, int64_t signal_bytes);
std::vector<int64_t> ipc_export(int64_t handle);
int64_t ipc_open(
    int64_t handle,
    int64_t peer_rank,
    std::vector<int64_t> peer_info,
    int64_t local_fd);
int64_t ipc_data_ptr(int64_t handle, int64_t peer_rank);
int64_t ipc_signal_ptr(int64_t handle, int64_t peer_rank);
void ipc_destroy(int64_t handle);

// #2C: 1-head/SG vectorized QK-Norm + RoPE + FP8 Q + FP8 KV-cache write.
void fused_qk_norm_rope_quant_cache(
    torch::Tensor& qkv,
    torch::Tensor& q_out,
    torch::Tensor& q_scale,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    torch::Tensor& k_scale,
    torch::Tensor& v_scale,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t num_heads_v,
    double eps,
    torch::Tensor& q_weight,
    torch::Tensor& k_weight,
    torch::Tensor& cos_sin_cache,
    torch::Tensor& position_ids,
    bool write_bf16);

// Fused FP8 Paged Decode FMHA + Split-K Reduction + MXFP4 activation quant.
void paged_decode_fp8_mxfp4(
    const torch::Tensor& query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    torch::Tensor& out_q,
    torch::Tensor& out_scale,
    const torch::Tensor& block_table,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& seqused_k,
    int64_t max_seqlen_k,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_scale,
    double sm_scale,
    int64_t num_splits_kv,
    bool scale_col_major = false);

// Dedicated SYCL-TLA Xe3p decode GEMMs (o_proj MXFP4 + qkv_proj BF16).
void mxfp4_o_proj(
    const torch::Tensor& a,
    const torch::Tensor& a_scale,
    const torch::Tensor& b,
    const torch::Tensor& b_scale,
    torch::Tensor& out);

void bf16_qkv_proj(
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& out);

// Fused MXFP4 activation quantisation + MoE hidden-state remap + decode plan.
void remap_quant_mxfp4(
    torch::Tensor& hidden_states,
    torch::Tensor& remapped_hidden_states,
    torch::Tensor& remapped_hidden_states_scales,
    const c10::optional<torch::Tensor>& expert_map,
    torch::Tensor& rows_per_expert,
    torch::Tensor& unpermuted_row_to_permuted_row,
    torch::Tensor& topk_ids,
    int64_t local_experts_num,
    torch::Tensor& expert_scale_desc,
    const c10::optional<torch::Tensor>& expert_plan);

// #2A-v2: Fused MXFP4 decode GEMM1 (gate+up) + SiLU*mul + MXFP4 quant +
// padded MN-major e8m0 scale output.
bool mxfp4_decode_gate_up_quant(
    torch::Tensor ptr_A,
    torch::Tensor ptr_A_scale,
    torch::Tensor ptr_B,
    torch::Tensor ptr_B_scale,
    torch::Tensor ptr_D_q,
    torch::Tensor ptr_D_scale,
    torch::Tensor rows_per_expert,
    int64_t inter,
    int64_t K,
    int64_t num_experts,
    int64_t num_tokens,
    bool b_prepacked,
    const c10::optional<torch::Tensor>& expert_plan,
    bool expert_plan_ready);

// v9: Graph-safe two-shot AllReduce + Residual Add + RMSNorm.
torch::Tensor two_shot_all_reduce_rms(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t capacity_bytes,
    torch::Tensor norm_out,
    torch::Tensor residual_out,
    int64_t rank,
    int64_t world_size,
    const torch::Tensor& iteration_state);

// 3-in-1 v2fix: Graph-safe MoE weighted Gather + two-shot AllReduce +
// Residual Add + RMSNorm (Helper-Push 1-row/WG architecture).
torch::Tensor two_shot_moe_gather_all_reduce_rms(
    const torch::Tensor& moe_output,
    const torch::Tensor& topk_weights,
    const torch::Tensor& unpermuted_row_to_permuted_row,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    const torch::Tensor& rank_buffers,
    const torch::Tensor& signal_pads,
    int64_t local_data_ptr,
    int64_t capacity_bytes,
    torch::Tensor norm_out,
    torch::Tensor residual_out,
    int64_t rank,
    int64_t world_size,
    const torch::Tensor& iteration_state);

}  // namespace vllm::sdec
