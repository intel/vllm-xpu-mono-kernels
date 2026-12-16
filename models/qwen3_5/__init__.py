# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 / Qwen3.6 mono decode variants on Xe2 (Battlemage).

All Qwen3.5 variants live under ``models/qwen3_5/`` (mirroring
``vllm/models/qwen3_5/``) while each variant builds its own independent
``libmono_<name>.so`` and ``torch.ops.xpu_mono_<name>`` op namespace.
"""

from vllm_xpu_mono.spec import MonoModelSpec

NAME = "qwen3_5"
_PKG = f"vllm_xpu_mono.models.{NAME}"

# Qwen3.5 / Qwen3.6 35B-A3B MoE (online FP8 per-tensor), TP2, Xe2 (B70)
SPEC_35B_A3B_FP8_TP2 = MonoModelSpec(
    name="qwen3_5_35b_a3b_fp8_tp2_xe2",
    description="Qwen3.5 / Qwen3.6 35B-A3B MoE (FP8 per-tensor), TP2, Xe2 (B70)",
    owner="vllm-xpu",
    status="active",
    architectures={
        "Qwen3_5MoeForConditionalGeneration":
        "vllm.models.qwen3_5:Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM":
        "vllm.models.qwen3_5:Qwen3_5MoeForCausalLM",
    },
    model_state="mamba_hybrid",
    isa="xe2",
    tp_sizes=(2,),
    dtypes=("float16", "bfloat16"),
    # online fp8 per-tensor; per-tensor scales are validated in Stage 2
    quantizations=("fp8", "fp8_per_tensor"),
    # the KV cache is of the activations' dtype (no fp16 / bf16 mix)
    kv_cache_dtypes=("auto", "model"),
    # GatedDeltaNet 16 k / 32 v heads of 128 with a width-4 conv, full attention
    # 16 q / 2 kv heads of 256, 256 experts top-8 of inter 512 + a shared expert
    shapes=dict(
        hidden_size=2048,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
    ),
    block_size_multiple=64,
    # decode rows 1, 2, 4, 8 (one token a request); verify rows (requests x
    # tokens) 2, 3, 4, 6, 8 (see runtime_35b_a3b_fp8.VERIFY)
    decode_rows=(1, 2, 3, 4, 6, 8),
    spec_decode=True,
    native=f"{_PKG}.native_35b_a3b_fp8",
    runtime=f"{_PKG}.runtime_35b_a3b_fp8:Runtime",
    extra_config_reasons=f"{_PKG}.runtime_35b_a3b_fp8:config_reasons",
)

SPEC = SPEC_35B_A3B_FP8_TP2
SPECS = (SPEC_35B_A3B_FP8_TP2,)
