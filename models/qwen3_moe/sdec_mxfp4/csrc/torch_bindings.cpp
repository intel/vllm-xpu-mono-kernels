// SPDX-License-Identifier: Apache-2.0
//
// Registers the Qwen3-MoE Xe3p local-fusion specialized decode ops into
// torch.ops.xpu_mono_qwen3_moe_sdec_mxfp4_xe3p via MONO_TORCH_LIBRARY.
#include "mono_library.h"
#include "sdec_ops.h"

MONO_TORCH_LIBRARY(xpu_ops) {
  xpu_ops.def("sdec_supported(int device=-1) -> bool");
  xpu_ops.impl("sdec_supported", &vllm::sdec::supported);

  xpu_ops.def("sdec_ipc_create(int data_bytes, int signal_bytes) -> int");
  xpu_ops.impl("sdec_ipc_create", &vllm::sdec::ipc_create);
  xpu_ops.def("sdec_ipc_export(int handle) -> int[]");
  xpu_ops.impl("sdec_ipc_export", &vllm::sdec::ipc_export);
  xpu_ops.def(
      "sdec_ipc_open(int handle, int peer_rank, int[] peer_info, "
      "int local_fd=-1) -> int");
  xpu_ops.impl("sdec_ipc_open", &vllm::sdec::ipc_open);
  xpu_ops.def("sdec_ipc_data_ptr(int handle, int peer_rank=-1) -> int");
  xpu_ops.impl("sdec_ipc_data_ptr", &vllm::sdec::ipc_data_ptr);
  xpu_ops.def("sdec_ipc_signal_ptr(int handle, int peer_rank=-1) -> int");
  xpu_ops.impl("sdec_ipc_signal_ptr", &vllm::sdec::ipc_signal_ptr);
  xpu_ops.def("sdec_ipc_destroy(int handle) -> ()");
  xpu_ops.impl("sdec_ipc_destroy", &vllm::sdec::ipc_destroy);

  xpu_ops.def(
      "sdec_fused_qk_norm_rope_quant_cache("
      "Tensor(a!) qkv, Tensor(b!) q_out, Tensor q_scale, "
      "Tensor(c!) key_cache, Tensor(d!) value_cache, Tensor slot_mapping, "
      "Tensor k_scale, Tensor v_scale, "
      "int num_heads_q, int num_heads_k, int num_heads_v, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, "
      "Tensor position_ids, bool write_bf16=False) -> ()");
  xpu_ops.impl(
      "sdec_fused_qk_norm_rope_quant_cache",
      torch::kXPU,
      &vllm::sdec::fused_qk_norm_rope_quant_cache);

  xpu_ops.def(
      "sdec_paged_decode_fp8_mxfp4("
      "Tensor query, Tensor key_cache, Tensor value_cache, "
      "Tensor(a!) out_q, Tensor(b!) out_scale, "
      "Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_k, "
      "int max_seqlen_k, Tensor q_scale, Tensor k_scale, Tensor v_scale, "
      "float sm_scale, int num_splits_kv=0, bool scale_col_major=False) -> ()");
  xpu_ops.impl(
      "sdec_paged_decode_fp8_mxfp4",
      torch::kXPU,
      &vllm::sdec::paged_decode_fp8_mxfp4);

  xpu_ops.def(
      "sdec_mxfp4_o_proj("
      "Tensor a, Tensor a_scale, Tensor b, Tensor b_scale, "
      "Tensor(a!) out) -> ()");
  xpu_ops.impl("sdec_mxfp4_o_proj", torch::kXPU, &vllm::sdec::mxfp4_o_proj);

  xpu_ops.def("sdec_bf16_qkv_proj(Tensor a, Tensor b, Tensor(a!) out) -> ()");
  xpu_ops.impl("sdec_bf16_qkv_proj", torch::kXPU, &vllm::sdec::bf16_qkv_proj);

  xpu_ops.def(
      "sdec_remap_quant_mxfp4("
      "Tensor hidden_states, Tensor(a!) remapped_hidden_states, "
      "Tensor(b!) remapped_hidden_states_scales, Tensor? expert_map, "
      "Tensor(c!) rows_per_expert, Tensor(d!) unpermuted_row_to_permuted_row, "
      "Tensor topk_ids, int local_experts_num, "
      "Tensor(e!) expert_scale_desc, Tensor(f!)? expert_plan=None) -> ()");
  xpu_ops.impl(
      "sdec_remap_quant_mxfp4", torch::kXPU, &vllm::sdec::remap_quant_mxfp4);

  xpu_ops.def(
      "sdec_mxfp4_decode_gate_up_quant("
      "Tensor ptr_A, Tensor ptr_A_scale, Tensor ptr_B, Tensor ptr_B_scale, "
      "Tensor(a!) ptr_D_q, Tensor(b!) ptr_D_scale, Tensor rows_per_expert, "
      "int inter, int K, int num_experts, int num_tokens=0, "
      "bool b_prepacked=True, Tensor(c!)? expert_plan=None, "
      "bool expert_plan_ready=False) -> bool");
  xpu_ops.impl(
      "sdec_mxfp4_decode_gate_up_quant",
      torch::kXPU,
      &vllm::sdec::mxfp4_decode_gate_up_quant);

  xpu_ops.def(
      "sdec_two_shot_all_reduce_rms("
      "Tensor input, Tensor residual, Tensor weight, float eps, "
      "Tensor rank_buffers, Tensor signal_pads, "
      "int local_data_ptr, int capacity_bytes, "
      "Tensor(a!) norm_out, Tensor(b!) residual_out, "
      "int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(a!)");
  xpu_ops.impl(
      "sdec_two_shot_all_reduce_rms",
      torch::kXPU,
      &vllm::sdec::two_shot_all_reduce_rms);

  xpu_ops.def(
      "sdec_two_shot_moe_gather_all_reduce_rms("
      "Tensor moe_output, Tensor topk_weights, "
      "Tensor unpermuted_row_to_permuted_row, "
      "Tensor residual, Tensor weight, float eps, "
      "Tensor rank_buffers, Tensor signal_pads, "
      "int local_data_ptr, int capacity_bytes, "
      "Tensor(a!) norm_out, Tensor(b!) residual_out, "
      "int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(a!)");
  xpu_ops.impl(
      "sdec_two_shot_moe_gather_all_reduce_rms",
      torch::kXPU,
      &vllm::sdec::two_shot_moe_gather_all_reduce_rms);
}
