# SPDX-License-Identifier: Apache-2.0
"""PyTorch operator wrappers for ``qwen3_moe_sdec_mxfp4_xe3p``."""

from __future__ import annotations

import torch

from vllm_xpu_mono_kernels.loader import load_ops

NAME = "qwen3_moe_sdec_mxfp4_xe3p"
MAX_DECODE_ROWS = 64
MAX_SDEC_GEMM_ROWS = 16
MAX_CONTEXT = 1 << 30

OPS = (
    "sdec_supported",
    "sdec_ipc_create",
    "sdec_ipc_export",
    "sdec_ipc_open",
    "sdec_ipc_data_ptr",
    "sdec_ipc_signal_ptr",
    "sdec_ipc_destroy",
    "sdec_fused_qk_norm_rope_quant_cache",
    "sdec_paged_decode_fp8_mxfp4",
    "sdec_mxfp4_o_proj",
    "sdec_bf16_qkv_proj",
    "sdec_remap_quant_mxfp4",
    "sdec_mxfp4_decode_gate_up_quant",
    "sdec_two_shot_all_reduce_rms",
    "sdec_two_shot_moe_gather_all_reduce_rms",
)


def namespace():
    return load_ops(__file__, NAME)


def is_available() -> bool:
    try:
        o = namespace()
    except (ImportError, OSError):
        return False
    return all(hasattr(o, n) for n in OPS)


def supports(device: int = -1) -> bool:
    """Whether ``device`` is an Intel CRI (Xe3p) GPU supported by ``sdec_*`` ops."""
    return is_available() and bool(namespace().sdec_supported(device))


def max_context() -> int:
    return MAX_CONTEXT


def platform_reasons() -> list[str]:
    from vllm.platforms import current_platform

    if not current_platform.is_xpu():
        return ["this platform (XPU only)"]
    if not is_available():
        return [f"libmono_{NAME}.so is not built (needs VLLM_XPU_KERNELS_SRC)"]
    if not supports():
        return ["this GPU (Xe3p / CRI only)"]
    return []


def mxfp_scale_padded_rows(num_routed_rows: int, num_experts: int) -> int:
    """Upper bound on M-padded-to-4 scale rows across ``num_experts``."""
    return int(num_routed_rows) + 3 * int(num_experts)


def fused_qk_norm_rope_quant_cache(
    qkv: torch.Tensor,
    q_out: torch.Tensor,
    q_scale: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    write_bf16: bool = False,
) -> None:
    namespace().sdec_fused_qk_norm_rope_quant_cache(
        qkv,
        q_out,
        q_scale,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        int(num_heads_q),
        int(num_heads_k),
        int(num_heads_v),
        float(eps),
        q_weight,
        k_weight,
        cos_sin_cache,
        position_ids,
        bool(write_bf16),
    )


def paged_decode_fp8_mxfp4(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out_q: torch.Tensor,
    out_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    max_seqlen_k: int,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    sm_scale: float,
    num_splits_kv: int = 0,
    scale_col_major: bool = False,
) -> None:
    namespace().sdec_paged_decode_fp8_mxfp4(
        query,
        key_cache,
        value_cache,
        out_q,
        out_scale,
        block_table,
        cu_seqlens_q,
        seqused_k,
        int(max_seqlen_k),
        q_scale,
        k_scale,
        v_scale,
        float(sm_scale),
        int(num_splits_kv),
        bool(scale_col_major),
    )


def mxfp4_o_proj(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    namespace().sdec_mxfp4_o_proj(a, a_scale, b, b_scale, out)


def bf16_qkv_proj(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    namespace().sdec_bf16_qkv_proj(a, b, out)


def remap_quant_mxfp4(
    hidden_states: torch.Tensor,
    remapped_hidden_states: torch.Tensor,
    remapped_hidden_states_scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    rows_per_expert: torch.Tensor,
    unpermuted_row_to_permuted_row: torch.Tensor,
    topk_ids: torch.Tensor,
    local_experts_num: int,
    expert_scale_desc: torch.Tensor,
    expert_plan: torch.Tensor | None = None,
) -> None:
    namespace().sdec_remap_quant_mxfp4(
        hidden_states,
        remapped_hidden_states,
        remapped_hidden_states_scales,
        expert_map,
        rows_per_expert,
        unpermuted_row_to_permuted_row,
        topk_ids,
        int(local_experts_num),
        expert_scale_desc,
        expert_plan,
    )


def mxfp4_decode_gate_up_quant(
    ptr_A: torch.Tensor,
    ptr_A_scale: torch.Tensor,
    ptr_B: torch.Tensor,
    ptr_B_scale: torch.Tensor,
    ptr_D_q: torch.Tensor,
    ptr_D_scale: torch.Tensor,
    rows_per_expert: torch.Tensor,
    inter: int,
    K: int,
    num_experts: int,
    num_tokens: int = 0,
    b_prepacked: bool = True,
    expert_plan: torch.Tensor | None = None,
    expert_plan_ready: bool = False,
) -> bool:
    return bool(
        namespace().sdec_mxfp4_decode_gate_up_quant(
            ptr_A,
            ptr_A_scale,
            ptr_B,
            ptr_B_scale,
            ptr_D_q,
            ptr_D_scale,
            rows_per_expert,
            int(inter),
            int(K),
            int(num_experts),
            int(num_tokens),
            bool(b_prepacked),
            expert_plan,
            bool(expert_plan_ready),
        )
    )
