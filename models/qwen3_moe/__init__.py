# SPDX-License-Identifier: Apache-2.0
"""Qwen3-MoE mono decode variants on Xe3p (CRI).

All Qwen3-MoE variants live under ``models/qwen3_moe/`` (mirroring
``vllm/model_executor/models/qwen3_moe.py``) while each variant builds its own independent
``libmono_<name>.so`` and ``torch.ops.xpu_mono_<name>`` op namespace.
"""

from vllm_xpu_mono_kernels.spec import MonoModelSpec

NAME = "qwen3_moe"
_PKG = f"vllm_xpu_mono_kernels.models.{NAME}"

SPEC_235B_MXFP4_TP4 = MonoModelSpec(
    name="qwen3_moe_235b_mxfp4_tp4_xe3p",
    description="Qwen3-235B-A22B MXFP4, TP4, Xe3p (CRI)",
    owner="vllm-xpu",
    status="active",
    architectures={
        "Qwen3MoeForCausalLM":
        "vllm.model_executor.models.qwen3_moe:Qwen3MoeForCausalLM",
    },
    model_state="default",
    isa="xe3p",
    tp_sizes=(4,),
    dtypes=("bfloat16",),
    quantizations=None,  # MXFP4 weight layouts validated in Stage 2/3
    kv_cache_dtypes=("auto", "fp8", "fp8_e4m3"),
    shapes=dict(
        hidden_size=4096,
        num_hidden_layers=94,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=1536,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
    ),
    block_size_multiple=32,
    decode_rows=(1, 2, 4, 8, 16),
    ops=f"{_PKG}.mono_235b_mxfp4.ops",
    runtime=f"{_PKG}.mono_235b_mxfp4.runtime:Runtime",
)

# Qwen3-30B-A3B MXFP8 (FP8 attn), TP1, Xe3p (CRI)
SPEC_30B_MXFP8_TP1 = MonoModelSpec(
    name="qwen3_moe_30b_mxfp8_tp1_xe3p",
    description="Qwen3-30B-A3B MXFP8 (FP8 attn), TP1, Xe3p (CRI)",
    owner="vllm-xpu",
    status="active",
    architectures={
        "Qwen3MoeForCausalLM":
        "vllm.model_executor.models.qwen3_moe:Qwen3MoeForCausalLM",
    },
    model_state="default",
    isa="xe3p",
    tp_sizes=(1,),
    dtypes=("bfloat16",),
    quantizations=None,  # MXFP8 weight layouts validated in Stage 2/3
    kv_cache_dtypes=("auto", "fp8", "fp8_e4m3"),
    shapes=dict(
        hidden_size=2048,
        num_hidden_layers=48,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
    ),
    block_size_multiple=32,
    decode_rows=(1, 2, 4, 8),
    ops=f"{_PKG}.mono_30b_mxfp8.ops",
    runtime=f"{_PKG}.mono_30b_mxfp8.runtime:Runtime",
)

# Qwen3-MoE MXFP4 local-fusion specialized decode, TP1/2/4, Xe3p (CRI)
SPEC_SDEC_MXFP4 = MonoModelSpec(
    name="qwen3_moe_sdec_mxfp4_xe3p",
    description="Qwen3-MoE MXFP4 local-fusion specialized decode, TP1/2/4, Xe3p (CRI)",
    owner="vllm-xpu",
    status="active",
    architectures={
        "Qwen3MoeForCausalLM":
        "vllm.model_executor.models.qwen3_moe:Qwen3MoeForCausalLM",
    },
    model_state="default",
    isa="xe3p",
    tp_sizes=(1, 2, 4),
    dtypes=("bfloat16",),
    quantizations=None,  # MXFP4 weight layouts validated in Stage 2/3
    kv_cache_dtypes=("auto", "fp8", "fp8_e4m3"),
    shapes=dict(
        head_dim=128,
    ),
    block_size_multiple=1,
    decode_rows=tuple(range(1, 65)),
    ops=f"{_PKG}.sdec_mxfp4.ops",
    runtime=f"{_PKG}.sdec_mxfp4.runtime:Runtime",
)

SPEC = SPEC_235B_MXFP4_TP4
SPECS = (SPEC_235B_MXFP4_TP4, SPEC_30B_MXFP8_TP1, SPEC_SDEC_MXFP4)
