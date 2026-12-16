# SPDX-License-Identifier: Apache-2.0
"""Maps each ``MonoModelSpec`` to a vLLM ``DecodeProvider``."""

import importlib.util
import logging

from torch import nn

from vllm_xpu_mono import registry
from vllm_xpu_mono.spec import MonoModelSpec

from .config import common_reasons, spec_reasons

SEAM = "vllm.model_executor.specialized_decode"
PRIORITY = {"active": 100, "deprecated": 50, "experimental": 0}


def has_provider_seam() -> bool:
    try:
        return importlib.util.find_spec(SEAM) is not None
    except ModuleNotFoundError:
        return False


def _backbone(model: nn.Module) -> nn.Module:
    lm = getattr(model, "language_model", None)
    return (lm if isinstance(lm, nn.Module) else model).model


def _provider(spec: MonoModelSpec):
    from vllm.model_executor.specialized_decode import (
        DecodeProvider,
        attach_draft_executor,
        attach_executor,
        drafters,
    )

    def config_reasons(vllm_config) -> list[str]:
        return common_reasons(vllm_config) + spec_reasons(spec, vllm_config)

    def build(model, vllm_config):
        from .decode import SpecializedDecode

        if spec.status == "deprecated":
            logging.getLogger(__name__).warning(
                "vllm-xpu-mono: model %s is deprecated", spec.name
            )
        bb = _backbone(model)
        lm = getattr(model, "language_model", model)
        predictors = drafters() if vllm_config.speculative_config else []
        decode = SpecializedDecode(
            spec, bb, vllm_config, predictors, getattr(lm, "lm_head", None)
        )
        attach_executor(bb, decode)
        if decode.draft_layers:
            for predictor in predictors:
                attach_draft_executor(predictor, decode)
        return decode

    return DecodeProvider(
        name=spec.name,
        config_reasons=config_reasons,
        build=build,
        priority=PRIORITY[spec.status],
        auto=spec.status != "experimental",
        description=spec.description,
    )


def register_providers() -> None:
    from vllm.model_executor.specialized_decode import register_decode_provider

    for spec in registry.specs().values():
        provider = _provider(spec)
        for arch in spec.architectures:
            register_decode_provider(arch, "xpu", provider)
