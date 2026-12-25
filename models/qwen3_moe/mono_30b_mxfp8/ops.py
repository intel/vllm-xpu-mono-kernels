# SPDX-License-Identifier: Apache-2.0
"""PyTorch operator wrappers for ``qwen3_moe_30b_mxfp8_tp1_xe3p``."""

from typing import Optional, Sequence

import torch

from vllm_xpu_mono_kernels.loader import load_ops

NAME = "qwen3_moe_30b_mxfp8_tp1_xe3p"
ROW_BUCKETS = (1, 2, 4, 8, 16)
OPS = (
    "mono_q3moe_30b_supported",
    "mono_q3moe_30b_max_rows",
    "mono_q3moe_30b_max_context",
    "mono_q3moe_30b_health",
    "mono_q3moe_30b_register_layer",
    "mono_q3moe_30b_decode_layer",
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
    """CRI with >= 32 Xe cores."""
    return is_available() and bool(namespace().mono_q3moe_30b_supported(device))


def max_rows() -> int:
    return int(namespace().mono_q3moe_30b_max_rows())


def max_context() -> int:
    return int(namespace().mono_q3moe_30b_max_context())


def bucket(rows: int) -> Optional[int]:
    return next((b for b in ROW_BUCKETS if rows <= b), None)


def health(device: int = -1) -> torch.Tensor:
    return namespace().mono_q3moe_30b_health(device)


def platform_reasons() -> list[str]:
    from vllm.platforms import current_platform

    if not current_platform.is_xpu():
        return ["this platform (XPU only)"]
    if not is_available():
        return [f"libmono_{NAME}.so is not built (needs VLLM_XPU_KERNELS_SRC)"]
    if not supports():
        return ["this GPU (Xe3p / CRI with >= 32 Xe cores only)"]
    return []


def register_layer(layer: int, tensors: Sequence[torch.Tensor]) -> None:
    """Registers one decoder layer (18 tensors; qkv_proj and o_proj weights
    are prepacked once into the Xe3 MXFP8 DPAS B layout)."""
    namespace().mono_q3moe_30b_register_layer(layer, list(tensors))


def decode_layer(
    layer: int,
    hidden: torch.Tensor,
    residual: torch.Tensor,
    hid_out: torch.Tensor,
    res_out: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> bool:
    """False (nothing launched) if the row count is not a bucket."""
    return namespace().mono_q3moe_30b_decode_layer(
        layer,
        hidden,
        residual,
        hid_out,
        res_out,
        positions,
        block_table,
        seq_lens,
        slot_mapping,
    )
