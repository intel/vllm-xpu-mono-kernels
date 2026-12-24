// SPDX-License-Identifier: Apache-2.0
//
// Launcher of the mono decode layer kernel. Each row bucket R is compiled in
// its own translation unit (r<R>.cpp) that defines
// MONO_Q3MOE_ROWS and includes this file.
#pragma once

#include "mono_grf.hpp"
#include "kernel.hpp"

namespace mono_q3moe {

template <int R>
void launch(sycl::queue& q, const Ptrs& P, const Scratch& S) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> slm(sycl::range<1>(SLM_BYTES), h);
    // 16 sub-groups of 16 at 512 GRF fill one Xe core: one resident WG a core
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

}  // namespace mono_q3moe

#ifdef MONO_Q3MOE_ROWS
template void mono_q3moe::launch<MONO_Q3MOE_ROWS>(
    sycl::queue&, const mono_q3moe::Ptrs&, const mono_q3moe::Scratch&);
#endif
