# SPDX-License-Identifier: Apache-2.0
"""vllm-xpu-mono: unified vLLM XPU plugin for mono decode kernels.

Each folder under ``models/`` implements one model/hardware scenario with its
own ``libmono_<model>.so`` and op namespace ``torch.ops.xpu_mono_<model>``.
The core in ``vllm_xpu_mono`` provides model discovery, peer-memory helpers,
static startup refusal, dynamic per-step planning, fail-stop guards, and the
``vllm.general_plugins`` integration (using vLLM's specialized decode provider
seam when available, or falling back to architecture override).
"""

__version__ = "0.2.0"
