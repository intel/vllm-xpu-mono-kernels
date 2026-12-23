// SPDX-License-Identifier: Apache-2.0
//
// The mono_q3moe ops in this model's own namespace
// torch.ops.xpu_mono_qwen3_moe (MONO_OP_NAMESPACE), instead of
// the prototype's TORCH_LIBRARY_FRAGMENT(_xpu_C): no load-order dependency on
// vllm-xpu-kernels and no clash with its ops. Schemas unchanged.
#include "mono_library.h"

#include "interface.h"

MONO_TORCH_LIBRARY(ops) {
  namespace m = vllm::mono_q3moe;
  ops.def("mono_q3moe_supported(int device) -> bool");
  ops.impl("mono_q3moe_supported", &m::mono_q3moe_supported);
  ops.def("mono_q3moe_max_rows() -> int");
  ops.impl("mono_q3moe_max_rows", &m::mono_q3moe_max_rows);
  ops.def("mono_q3moe_max_context() -> int");
  ops.impl("mono_q3moe_max_context", &m::mono_q3moe_max_context);
  ops.def("mono_q3moe_health(int device) -> Tensor");
  ops.impl("mono_q3moe_health", &m::mono_q3moe_health);
  ops.def("mono_q3moe_fault_inject(int device, int delta) -> ()");
  ops.impl("mono_q3moe_fault_inject", &m::mono_q3moe_fault_inject);
  ops.def("mono_q3moe_ipc_create(int bytes) -> int");
  ops.impl("mono_q3moe_ipc_create", &m::mono_q3moe_ipc_create);
  ops.def("mono_q3moe_ipc_export(int handle) -> int[]");
  ops.impl("mono_q3moe_ipc_export", &m::mono_q3moe_ipc_export);
  ops.def(
      "mono_q3moe_ipc_open(int handle, int peer_rank, int[] peer_info, "
      "int local_fd=-1) -> int");
  ops.impl("mono_q3moe_ipc_open", &m::mono_q3moe_ipc_open);
  ops.def("mono_q3moe_ipc_ptr(int handle, int peer_rank) -> int");
  ops.impl("mono_q3moe_ipc_ptr", &m::mono_q3moe_ipc_ptr);
  ops.def("mono_q3moe_mbox_bytes() -> int");
  ops.impl("mono_q3moe_mbox_bytes", &m::mono_q3moe_mbox_bytes);
  ops.def(
      "mono_q3moe_register_layer(int layer, int rank, int tp, int mbox, "
      "int[] peers, Tensor[] tensors) -> ()");
  ops.impl("mono_q3moe_register_layer", &m::mono_q3moe_register_layer);
  ops.def(
      "mono_q3moe_decode_layer(int layer, Tensor hidden, Tensor residual, "
      "Tensor(a!) hid_out, Tensor(b!) res_out, Tensor positions, "
      "Tensor block_table, Tensor seq_lens, Tensor slot_mapping) -> bool");
  ops.impl(
      "mono_q3moe_decode_layer", torch::kXPU, &m::mono_q3moe_decode_layer);
}
