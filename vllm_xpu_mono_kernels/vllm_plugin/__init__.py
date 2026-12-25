# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin entry point (``vllm.general_plugins: xpu_mono``).

Registers every discovered ``MonoModelSpec`` as a vLLM specialized decode
provider via ``vllm.model_executor.specialized_decode``.
"""

import logging

logger = logging.getLogger(__name__)

_registered = False


def _route_logs() -> None:
    """Attach vLLM's handlers so ``vllm_xpu_mono_kernels.*`` logs appear in vLLM output."""
    ours, theirs = logging.getLogger("vllm_xpu_mono_kernels"), logging.getLogger("vllm")
    if not ours.handlers:
        for handler in theirs.handlers:
            ours.addHandler(handler)
        ours.setLevel(theirs.level)
        ours.propagate = False


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True
    from vllm.platforms import current_platform

    if not current_platform.is_xpu():
        return
    _route_logs()
    from vllm_xpu_mono_kernels import registry

    from .provider import has_provider_seam, register_providers

    if not has_provider_seam():
        logger.warning(
            "vllm-xpu-mono-kernels: vllm.model_executor.specialized_decode not found; "
            "skipping provider registration"
        )
        return
    register_providers()
    logger.debug(
        "vllm-xpu-mono-kernels: registered decode providers: %s",
        ", ".join(registry.specs()),
    )
