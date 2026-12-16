# SPDX-License-Identifier: Apache-2.0
"""The mono_q35 op contracts that need no layer: availability, the device
checks of the interface, an unregistered layer."""

import pytest
import torch

from vllm_xpu_mono.models.qwen3_5 import native_35b_a3b_fp8 as mono
from vllm_xpu_mono.models.qwen3_5.tests.mono_q35_ref import (DEVICE,
                                                             DEVICE_INDEX,
                                                             requires_mono,
                                                             rows,
                                                             use_device)


@pytest.fixture(autouse=True)
def _device():
    if torch.xpu.is_available():
        use_device()


@requires_mono
def test_available():
    assert mono.is_available()
    assert mono.supports()
    assert mono.supports(DEVICE_INDEX)
    assert mono.max_context() >= 32768
    words = mono.health(DEVICE_INDEX)
    assert words.dtype == torch.int32 and words.shape == (8, )
    assert words.device == torch.device(DEVICE)


def test_supports_needs_32_xe_cores():
    # the layer kernels keep 32 work-groups resident, one per Xe core
    if not (mono.is_available() and torch.xpu.is_available()):
        pytest.skip("needs the mono_q35 ops and an XPU")
    for i in range(torch.xpu.device_count()):
        if torch.xpu.get_device_properties(i).gpu_subslice_count < 32:
            assert not mono.supports(i)


@requires_mono
def test_rejects_host_tensors():
    with pytest.raises(RuntimeError, match="must be an XPU tensor"):
        mono.register_layer(900, False, (0, 0), [torch.zeros(4)])


@requires_mono
def test_unregistered_layer():
    hs, rs = rows(1, torch.Generator().manual_seed(0), DEVICE)
    m0 = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="not registered"):
        mono.decode_layer(901, hs, rs, torch.empty_like(hs),
                          torch.empty_like(rs), m0, m0, None, None)
