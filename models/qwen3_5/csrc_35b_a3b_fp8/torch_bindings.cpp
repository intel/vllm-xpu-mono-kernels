// SPDX-License-Identifier: Apache-2.0
//
// Registers the Qwen3.5 / Qwen3.6 35B-A3B FP8 TP2 mono decode ops in
// torch.ops.xpu_mono_qwen3_5_35b_a3b_fp8_tp2_xe2 (MONO_OP_NAMESPACE).
#include "mono_library.h"

#include "mono_q35_interface.h"

MONO_TORCH_LIBRARY(ops) {
  namespace m = vllm::mono_q35;
  ops.def("mono_q35_supported(int device) -> bool");
  ops.impl("mono_q35_supported", &m::mono_q35_supported);
  ops.def("mono_q35_max_context() -> int");
  ops.impl("mono_q35_max_context", &m::mono_q35_max_context);
  ops.def("mono_q35_health(int device) -> Tensor");
  ops.impl("mono_q35_health", &m::mono_q35_health);
  ops.def("mono_q35_fault_inject(int layer, int delta) -> ()");
  ops.impl("mono_q35_fault_inject", &m::mono_q35_fault_inject);
  ops.def("mono_q35_ipc_create(int bytes) -> int");
  ops.impl("mono_q35_ipc_create", &m::mono_q35_ipc_create);
  ops.def("mono_q35_ipc_export(int handle) -> int[]");
  ops.impl("mono_q35_ipc_export", &m::mono_q35_ipc_export);
  ops.def(
      "mono_q35_ipc_open(int handle, int[] peer_info, int local_fd=-1) -> int");
  ops.impl("mono_q35_ipc_open", &m::mono_q35_ipc_open);
  ops.def("mono_q35_ipc_ptr(int handle, bool peer) -> int");
  ops.impl("mono_q35_ipc_ptr", &m::mono_q35_ipc_ptr);
  ops.def("mono_q35_mbox_bytes() -> int");
  ops.impl("mono_q35_mbox_bytes", &m::mono_q35_mbox_bytes);
  ops.def(
      "mono_q35_register_layer(int layer, bool attn, int mbox, int peer, "
      "Tensor[] tensors) -> ()");
  ops.impl("mono_q35_register_layer", &m::mono_q35_register_layer);
  ops.def(
      "mono_q35_decode_layer(int layer, Tensor hidden, Tensor residual, "
      "Tensor(a!) hid_out, Tensor(b!) res_out, Tensor positions, Tensor m0, "
      "Tensor? m1, Tensor? m2) -> ()");
  ops.impl("mono_q35_decode_layer", torch::kXPU, &m::mono_q35_decode_layer);
  ops.def(
      "mono_q35_decode_layer_spec(int layer, int tokens, Tensor hidden, "
      "Tensor residual, Tensor(a!) hid_out, Tensor(b!) res_out, Tensor "
      "positions, Tensor m0, Tensor m1, Tensor? m2) -> bool");
  ops.impl(
      "mono_q35_decode_layer_spec",
      torch::kXPU,
      &m::mono_q35_decode_layer_spec);
  ops.def(
      "mono_q35_register_mtp(int layer, int mbox, int peer, Tensor[] tensors, "
      "int rank) -> ()");
  ops.impl("mono_q35_register_mtp", &m::mono_q35_register_mtp);
  ops.def("mono_q35_mtp_prologue(int layer, Tensor x, Tensor(a!) out) -> bool");
  ops.impl("mono_q35_mtp_prologue", torch::kXPU, &m::mono_q35_mtp_prologue);
  ops.def("mono_q35_lmhead_mbox_bytes() -> int");
  ops.impl("mono_q35_lmhead_mbox_bytes", &m::mono_q35_lmhead_mbox_bytes);
  ops.def("mono_q35_shard_topk_max_k() -> int");
  ops.impl("mono_q35_shard_topk_max_k", &m::mono_q35_shard_topk_max_k);
  ops.def(
      "mono_q35_shard_topk(Tensor(a!) vals, Tensor(b!) idx, Tensor logits, int "
      "k, int rank, int mbox, int peer) -> ()");
  ops.impl("mono_q35_shard_topk", torch::kXPU, &m::mono_q35_shard_topk);
}
