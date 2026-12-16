// SPDX-License-Identifier: Apache-2.0
//
// Linear-attention (GatedDeltaNet) + MoE decoder layer as one kernel (see
// mono_q35_layers.hpp), fp16. Its own translation unit: the two layer kernels in
// one device image run slower (code layout); so do the two dtypes.
#include "mono_q35_layers_b.hpp"

namespace mono_q35 {
template void launch_gdn<half>(
    sycl::queue&, int, const Ptrs&, const Scratch&, const ScratchB&);
}  // namespace mono_q35
