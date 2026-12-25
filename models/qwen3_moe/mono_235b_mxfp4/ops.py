# SPDX-License-Identifier: Apache-2.0
"""PyTorch operator wrappers for ``qwen3_moe_235b_mxfp4_tp4_xe3p``."""

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from vllm_xpu_mono_kernels.loader import load_ops

NAME = "qwen3_moe_235b_mxfp4_tp4_xe3p"
ROW_BUCKETS = (1, 2, 4, 8, 16)
TP = 4
OPS = (
    "mono_q3moe_supported", "mono_q3moe_max_rows", "mono_q3moe_max_context",
    "mono_q3moe_health", "mono_q3moe_fault_inject", "mono_q3moe_ipc_create",
    "mono_q3moe_ipc_export", "mono_q3moe_ipc_open", "mono_q3moe_ipc_ptr",
    "mono_q3moe_mbox_bytes", "mono_q3moe_register_layer",
    "mono_q3moe_decode_layer",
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
    return is_available() and bool(namespace().mono_q3moe_supported(device))


def max_rows() -> int:
    return int(namespace().mono_q3moe_max_rows())


def max_context() -> int:
    return int(namespace().mono_q3moe_max_context())


def bucket(rows: int) -> Optional[int]:
    return next((b for b in ROW_BUCKETS if rows <= b), None)


def health(device: int = -1) -> torch.Tensor:
    """int32 [8]: [0] FAILED (sticky), [1] waits that gave up."""
    return namespace().mono_q3moe_health(device)


def platform_reasons() -> list[str]:
    from vllm.platforms import current_platform

    if not current_platform.is_xpu():
        return ["this platform (XPU only)"]
    if not is_available():
        return [f"libmono_{NAME}.so is not built (needs VLLM_XPU_KERNELS_SRC)"]
    if not supports():
        return ["this GPU (Xe3p / CRI with >= 32 Xe cores only)"]
    return []


@dataclass
class Mailboxes:
    """This rank's IPC mailbox region and the peers' imported regions."""

    handle: int
    own: int
    peers: list  # device addresses, [rank] = 0

    @staticmethod
    def open(group=None, rank: Optional[int] = None) -> "Mailboxes":
        """Collective over ``group`` (TP4): creates this rank's region and
        imports every peer's (raw handle, or pidfd_getfd: needs ptrace
        permission between the processes)."""
        import torch.distributed as dist

        world = dist.get_world_size(group)
        if rank is None:
            rank = dist.get_rank(group)
        assert world == TP, f"mono_q3moe is TP{TP}, the group has {world}"
        o = namespace()
        handle = o.mono_q3moe_ipc_create(o.mono_q3moe_mbox_bytes())
        info = list(o.mono_q3moe_ipc_export(handle))
        infos: list = [None] * world
        dist.all_gather_object(infos, info, group=group)
        peers = [0] * world
        for p in range(world):
            if p != rank:
                o.mono_q3moe_ipc_open(handle, p, infos[p], -1)
                peers[p] = o.mono_q3moe_ipc_ptr(handle, p)
        dist.barrier(group=group)
        return Mailboxes(handle=handle, own=o.mono_q3moe_ipc_ptr(handle, -1),
                         peers=peers)


def register_layer(layer: int, rank: int, tp: int,
                   mailboxes: Optional[Mailboxes],
                   tensors: Sequence[torch.Tensor]) -> None:
    """Registers one decoder layer (17 tensors, used in place; see
    csrc/interface.h). tp 1: single-card partial-layer tests."""
    own, peers = (0, []) if tp == 1 else (mailboxes.own, list(mailboxes.peers))
    namespace().mono_q3moe_register_layer(layer, rank, tp, own, peers, list(tensors))


def decode_layer(layer: int, hidden, residual, hid_out, res_out, positions,
                 block_table, seq_lens, slot_mapping) -> bool:
    """False (nothing launched) if the row count is not a bucket."""
    return namespace().mono_q3moe_decode_layer(layer, hidden, residual, hid_out,
                                         res_out, positions, block_table,
                                         seq_lens, slot_mapping)
