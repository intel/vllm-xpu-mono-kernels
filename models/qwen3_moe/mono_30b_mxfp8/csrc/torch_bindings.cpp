// SPDX-License-Identifier: Apache-2.0
//
// Registers the Qwen3-30B-A3B MXFP8 TP1 mono decode ops in
// torch.ops.xpu_mono_qwen3_moe_30b_mxfp8_tp1_xe3p (MONO_OP_NAMESPACE).
#include "mono_library.h"

#include "interface.h"

MONO_TORCH_LIBRARY(ops) {
  namespace m = vllm::mono_q3moe_30b_mxfp8;
  ops.def("mono_q3moe_30b_supported(int device) -> bool");
  ops.impl("mono_q3moe_30b_supported", &m::mono_q3moe_30b_supported);
  ops.def("mono_q3moe_30b_max_rows() -> int");
  ops.impl("mono_q3moe_30b_max_rows", &m::mono_q3moe_30b_max_rows);
  ops.def("mono_q3moe_30b_max_context() -> int");
  ops.impl("mono_q3moe_30b_max_context", &m::mono_q3moe_30b_max_context);
  ops.def("mono_q3moe_30b_health(int device) -> Tensor");
  ops.impl("mono_q3moe_30b_health", &m::mono_q3moe_30b_health);
  ops.def("mono_q3moe_30b_register_layer(int layer, Tensor[] tensors) -> ()");
  ops.impl("mono_q3moe_30b_register_layer", &m::mono_q3moe_30b_register_layer);
  ops.def(
      "mono_q3moe_30b_decode_layer(int layer, Tensor hidden, Tensor residual, "
      "Tensor(a!) hid_out, Tensor(b!) res_out, Tensor positions, "
      "Tensor block_table, Tensor seq_lens, Tensor slot_mapping) -> bool");
  ops.impl(
      "mono_q3moe_30b_decode_layer",
      torch::kXPU,
      &m::mono_q3moe_30b_decode_layer);
}
