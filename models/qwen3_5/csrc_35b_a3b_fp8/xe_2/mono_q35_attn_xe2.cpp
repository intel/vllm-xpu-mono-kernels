// SPDX-License-Identifier: Apache-2.0
//
// Full-attention + MoE decoder layer as one kernel (see mono_q35_layers.hpp), fp16.
// Its own translation unit, like the GDN layer.
#include "mono_q35_layers_b.hpp"

namespace mono_q35 {
template void launch_attn<half>(
    sycl::queue&, int, const Ptrs&, const Scratch&, const ScratchB&);
}  // namespace mono_q35
