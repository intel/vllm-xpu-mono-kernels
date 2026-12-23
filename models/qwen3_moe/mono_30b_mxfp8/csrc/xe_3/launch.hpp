// SPDX-License-Identifier: Apache-2.0
//
// Launcher of the Qwen3-30B-A3B MXFP8 TP1 mono decode layer kernel.
#pragma once

#include "mono_grf.hpp"
#include "kernel.hpp"

namespace mono_q3moe_30b {

template <int R>
void launch(sycl::queue& q, const Ptrs& P, const Scratch& S) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> slm(sycl::range<1>(SLM_BYTES), h);
    syclex::properties props{::mono::grf_512, syclex::sub_group_size<16>};
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    h.parallel_for(
        sycl::nd_range<3>({1, 1, (size_t)NWG * WGS}, {1, 1, (size_t)WGS}),
        props,
        [=](sycl::nd_item<3> it) {
          layer<R>(
              it,
              slm.get_multi_ptr<sycl::access::decorated::no>().get(),
              P,
              S);
        });
#pragma clang diagnostic pop
  });
}

}  // namespace mono_q3moe_30b

#ifdef MONO_Q3MOE_30B_ROWS
template void mono_q3moe_30b::launch<MONO_Q3MOE_30B_ROWS>(
    sycl::queue&,
    const mono_q3moe_30b::Ptrs&,
    const mono_q3moe_30b::Scratch&);
#endif
