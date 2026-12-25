# SPDX-License-Identifier: Apache-2.0
"""Static Stage-1 gates: framework invariants and per-spec config checks."""

import torch

from vllm_xpu_mono_kernels import registry
from vllm_xpu_mono_kernels.spec import MonoModelSpec

_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _cpu_offload_enabled(vllm_config) -> bool:
    oc = getattr(vllm_config, "offload_config", None)
    if oc is None:
        return False
    uva = getattr(oc, "uva", None)
    prefetch = getattr(oc, "prefetch", None)
    return (
        getattr(uva, "cpu_offload_gb", 0) > 0
        or getattr(prefetch, "offload_group_size", 0) > 0
    )


def common_reasons(vllm_config) -> list[str]:
    """Static framework-level invariants required by every mono model."""
    from vllm.config import CompilationMode, CUDAGraphMode

    mc, cg = vllm_config.model_config, vllm_config.compilation_config
    checks = (
        (cg.mode != CompilationMode.NONE,
         f"torch.compile (compilation mode {cg.mode}; use -O0 / mode NONE)"),
        (
            not mc.enforce_eager
            and cg.cudagraph_mode is not None
            and cg.cudagraph_mode != CUDAGraphMode.NONE
            and cg.cudagraph_mode.decode_mode() != CUDAGraphMode.FULL,
            f"decode graphs other than FULL (cudagraph_mode {cg.cudagraph_mode}; "
            "use FULL_DECODE_ONLY, FULL_AND_PIECEWISE or NONE)",
        ),
    )
    return [why for bad, why in checks if bad]


def _unsupported_feature_reasons(spec: MonoModelSpec, vllm_config) -> list[str]:
    """Default-deny feature checks against ``spec.supported_features``."""
    mc, pc = vllm_config.model_config, vllm_config.parallel_config
    aux = getattr(vllm_config, "aux_output_config", None)
    supported = set(spec.supported_features)
    if spec.spec_decode:
        supported.add("spec_decode")
    feature_checks = (
        ("pp", pc.pipeline_parallel_size != 1, "pipeline parallelism"),
        ("dp", pc.data_parallel_size != 1, "data parallelism"),
        ("ep", pc.enable_expert_parallel, "expert parallelism"),
        ("eplb", pc.enable_eplb, "EPLB"),
        ("dcp", getattr(pc, "decode_context_parallel_size", 1) != 1,
         "decode context parallelism"),
        ("pcp", getattr(pc, "prefill_context_parallel_size", 1) != 1,
         "prefill context parallelism"),
        ("sp_moe", getattr(pc, "use_sequence_parallel_moe", False),
         "sequence parallel MoE"),
        ("dbo", getattr(pc, "use_ubatching", False),
         "DBO (dual-batch overlap)"),
        ("batch_sharded_sampling",
         bool(getattr(pc, "enable_batch_sharded_sampling", False)),
         "batch-sharded sampling"),
        ("lora", vllm_config.lora_config is not None, "LoRA"),
        ("kv_transfer", vllm_config.kv_transfer_config is not None,
         "KV transfer connectors"),
        ("sleep_mode", getattr(mc, "enable_sleep_mode", False), "sleep mode"),
        ("cpu_offload", _cpu_offload_enabled(vllm_config), "CPU weight offload"),
        ("weight_updates",
         getattr(vllm_config, "weight_transfer_config", None) is not None,
         "weight updates"),
        ("routed_experts",
         aux is not None and getattr(aux, "enable_return_routed_experts", False),
         "routed-expert capture"),
        ("spec_decode", vllm_config.speculative_config is not None,
         "speculative decoding"),
    )
    return [why for key, bad, why in feature_checks if bad and key not in supported]


def _eager_sp_threshold(pc) -> int | None:
    if not getattr(pc, "use_eager_sequence_parallel", False):
        return None
    try:
        from vllm.models.common.ops.sequence_parallel import (
            eager_sp_global_threshold,
        )

        return int(eager_sp_global_threshold(pc))
    except Exception:
        return int(getattr(pc, "eager_sp_threshold", 256))


def spec_reasons(spec: MonoModelSpec, vllm_config) -> list[str]:
    """Static Stage-1 checks specific to ``spec`` (empty: it can serve)."""
    mc, pc, cc = (
        vllm_config.model_config,
        vllm_config.parallel_config,
        vllm_config.cache_config,
    )
    dtype = _DTYPE_NAMES.get(mc.dtype, str(mc.dtype))
    kv_ok = {dtype if d == "model" else d for d in spec.kv_cache_dtypes}
    sp_thresh = _eager_sp_threshold(pc)
    max_rows = max(spec.decode_rows) if spec.decode_rows else 0
    checks = (
        (pc.tensor_parallel_size not in spec.tp_sizes,
         f"TP {pc.tensor_parallel_size} (TP {'/'.join(map(str, spec.tp_sizes))})"),
        (bool(spec.dtypes) and dtype not in spec.dtypes,
         f"dtype {dtype} ({'/'.join(spec.dtypes)})"),
        (spec.quantizations is not None
         and mc.quantization not in spec.quantizations,
         f"quantization {mc.quantization} ({'/'.join(spec.quantizations or ())})"),
        (cc.cache_dtype not in kv_ok,
         f"KV cache dtype {cc.cache_dtype} ({'/'.join(sorted(kv_ok))})"),
        (cc.block_size is not None and cc.block_size % spec.block_size_multiple,
         f"block size {cc.block_size} (a multiple of {spec.block_size_multiple})"),
        (sp_thresh is not None and sp_thresh <= max_rows,
         f"eager_sp_threshold {sp_thresh} must exceed max mono decode rows ({max_rows})"),
    )
    reasons = _unsupported_feature_reasons(spec, vllm_config)
    reasons += [why for bad, why in checks if bad]
    text = mc.hf_text_config
    for key, want in spec.shapes.items():
        if getattr(text, key, None) != want:
            reasons.append(f"{key} {getattr(text, key, None)} (built for {want})")
    if spec.extra_config_reasons:
        reasons += registry.load(spec.extra_config_reasons)(vllm_config)
    if not reasons:  # load the shared library only when config checks pass
        ops = registry.load(spec.ops)
        reasons += ops.platform_reasons()
        if not reasons and mc.max_model_len > ops.max_context():
            reasons.append(
                f"max_model_len {mc.max_model_len} (the kernels "
                f"serve up to {ops.max_context()} tokens)"
            )
    return reasons
