# SPDX-License-Identifier: Apache-2.0
"""Native library wrapper for Qwen3.5 / Qwen3.6 35B-A3B (FP8 per-tensor) TP2 on
Xe2 (Battlemage, B70).

Builds as ``libmono_qwen3_5_35b_a3b_fp8_tp2_xe2.so`` (op namespace
``torch.ops.xpu_mono_qwen3_5_35b_a3b_fp8_tp2_xe2``) under ``models/qwen3_5/``.
The op contracts are documented in ``csrc_35b_a3b_fp8/mono_q35_interface.h``.
"""

import os
import socket
import tempfile
from typing import Optional, Sequence

import torch

from vllm_xpu_mono.native import load_ops

NAME = "qwen3_5_35b_a3b_fp8_tp2_xe2"
TP = 2
OPS = (
    "mono_q35_supported",
    "mono_q35_max_context",
    "mono_q35_health",
    "mono_q35_ipc_create",
    "mono_q35_ipc_export",
    "mono_q35_ipc_open",
    "mono_q35_ipc_ptr",
    "mono_q35_mbox_bytes",
    "mono_q35_register_layer",
    "mono_q35_decode_layer",
    "mono_q35_decode_layer_spec",
    "mono_q35_register_mtp",
    "mono_q35_mtp_prologue",
    "mono_q35_lmhead_mbox_bytes",
    "mono_q35_shard_topk_max_k",
    "mono_q35_shard_topk",
)


def ops():
    return load_ops(__file__, NAME)


def is_available() -> bool:
    try:
        o = ops()
    except (ImportError, OSError):
        return False
    return all(hasattr(o, n) for n in OPS)


def supports(device: int = -1) -> bool:
    """Xe2 (Battlemage) with >= 32 Xe cores (BMG-G31)."""
    return is_available() and bool(ops().mono_q35_supported(device))


def max_context() -> int:
    return int(ops().mono_q35_max_context())


def health(device: int = -1) -> torch.Tensor:
    """int32[8] device words: [0] FAILED (sticky), [1] timed-out waits."""
    return ops().mono_q35_health(device)


def platform_reasons() -> list[str]:
    from vllm.platforms import current_platform

    if not current_platform.is_xpu():
        return ["this platform (XPU only)"]
    if not is_available():
        return [f"libmono_{NAME}.so is not built (MONO_MODELS must include qwen3_5)"]
    if not supports():
        return ["this GPU (Xe2 / Battlemage with >= 32 Xe cores only)"]
    return []


# ----------------------------------------------------------------- mailboxes


def _exchange_fd(fd: int, rank: int, group) -> int:
    """Swaps the dma-buf fds of the two ranks over a unix socket (SCM_RIGHTS):
    importing the peer's IPC handle needs no ptrace permission this way."""
    import torch.distributed as dist

    paths: list = [None] * dist.get_world_size(group)
    path = srv = None
    if rank == 0:
        path = os.path.join(tempfile.gettempdir(), f"vllm_xpu_mono_{os.getpid()}.sock")
        if os.path.exists(path):
            os.unlink(path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        srv.listen(1)
    dist.all_gather_object(paths, path, group=group)
    if srv is not None:
        conn, _ = srv.accept()
    else:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(paths[0])
    with conn:
        socket.send_fds(conn, [b"f"], [fd])
        _, fds, _, _ = socket.recv_fds(conn, 1, 1)
    if srv is not None:
        assert path is not None
        srv.close()
        os.unlink(path)
    return fds[0]


class Mailboxes:
    """This rank's mailbox region and the peer's, mapped: one mailbox per kernel
    slot (``names``). The constructor is collective over the TP CPU group (the
    handle and dma-buf fd exchange): every rank reaches it at the same point."""

    def __init__(self, names: Sequence[str], rank: int, group, extra_bytes: int = 0):
        import torch.distributed as dist

        assert dist.get_world_size(group) == TP, (
            f"mono_q35 is TP{TP}, the group has {dist.get_world_size(group)}"
        )
        o = ops()
        self.rank = rank
        self.mbox_bytes = int(o.mono_q35_mbox_bytes())
        self.slots = {name: i for i, name in enumerate(names)}
        self.extra_off = len(self.slots) * self.mbox_bytes
        self.handle = o.mono_q35_ipc_create(self.extra_off + extra_bytes)
        info = list(o.mono_q35_ipc_export(self.handle))
        infos: list = [None] * TP
        dist.all_gather_object(infos, info, group=group)
        peer_fd = _exchange_fd(int(info[1]), rank, group)
        self.mode = int(o.mono_q35_ipc_open(self.handle, infos[1 - rank], peer_fd))
        self.own = int(o.mono_q35_ipc_ptr(self.handle, False))
        self.peer = int(o.mono_q35_ipc_ptr(self.handle, True))

    def extra(self) -> tuple[int, int]:
        """(own, peer) addresses of the ``extra_bytes`` after the mailboxes."""
        return self.own + self.extra_off, self.peer + self.extra_off

    def mailbox(self, name: str) -> tuple[int, int]:
        """(own, peer) addresses of the mailbox of ``name``."""
        off = self.slots[name] * self.mbox_bytes
        return self.own + off, self.peer + off


# ---------------------------------------------------------------------- ops


def register_layer(
    layer: int,
    attn: bool,
    mailbox: tuple[int, int],
    tensors: Sequence[torch.Tensor],
) -> None:
    """Registers one decoder layer (weights, then caches; used in place). The
    kernel checks every shape, dtype and stride and raises RuntimeError on a
    layout it does not serve."""
    own, peer = mailbox
    ops().mono_q35_register_layer(layer, attn, own, peer, list(tensors))


def decode_layer(
    layer: int,
    hidden: torch.Tensor,
    residual: torch.Tensor,
    hid_out: torch.Tensor,
    res_out: torch.Tensor,
    positions: torch.Tensor,
    m0: torch.Tensor,
    m1: Optional[torch.Tensor] = None,
    m2: Optional[torch.Tensor] = None,
) -> None:
    """One decode step (one token a request) of a layer."""
    ops().mono_q35_decode_layer(
        layer, hidden, residual, hid_out, res_out, positions, m0, m1, m2
    )


def decode_layer_spec(
    layer: int,
    tokens: int,
    hidden: torch.Tensor,
    residual: torch.Tensor,
    hid_out: torch.Tensor,
    res_out: torch.Tensor,
    positions: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: Optional[torch.Tensor] = None,
) -> bool:
    """A speculative-decoding verify step of a layer: requests x ``tokens``
    rows. False (nothing launched) for a shape without a kernel."""
    return ops().mono_q35_decode_layer_spec(
        layer, tokens, hidden, residual, hid_out, res_out, positions, m0, m1, m2
    )


# The MTP drafter prologue and the vocabulary-parallel top-k candidates.


def register_mtp(
    layer: int, mailbox: tuple[int, int], tensors: Sequence[torch.Tensor], rank: int
) -> None:
    own, peer = mailbox
    ops().mono_q35_register_mtp(layer, own, peer, list(tensors), rank)


def mtp_prologue(layer: int, x: torch.Tensor, out: torch.Tensor) -> bool:
    return ops().mono_q35_mtp_prologue(layer, x, out)


def lmhead_mbox_bytes() -> int:
    return int(ops().mono_q35_lmhead_mbox_bytes())


def shard_topk_max_k() -> int:
    return int(ops().mono_q35_shard_topk_max_k())


def shard_topk(
    vals: torch.Tensor,
    idx: torch.Tensor,
    logits: torch.Tensor,
    k: int,
    rank: int,
    mailbox: tuple[int, int],
) -> None:
    own, peer = mailbox
    ops().mono_q35_shard_topk(vals, idx, logits, k, rank, own, peer)


def fault_inject(layer: int, delta: int) -> None:
    """Test hook: shifts the layer's mailbox tags on this rank so the peer never
    sees the words it waits for (both ranks then give up and record FAILED)."""
    ops().mono_q35_fault_inject(layer, delta)
