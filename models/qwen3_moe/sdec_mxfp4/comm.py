# SPDX-License-Identifier: Apache-2.0
"""Self-contained Level Zero IPC symmetric memory and fused decode collectives
backed by ``sdec_ops.namespace().sdec_*``."""

from __future__ import annotations

import atexit
import ctypes
import threading
from dataclasses import dataclass

import torch
import torch.distributed as dist

from . import ops as sdec_ops

_THREADS = 256
_MAX_WORK_GROUPS = 256
_BUFFER_SLOTS = 2
_SIGNAL_REGIONS = 16
_GRAPH_ITERATION_STRIDE = 32  # 256 B CRI cache-line stride per WG
_DEFAULT_DATA_BYTES = 4 * 1024 * 1024
_MAX_FUSED_BYTES = 512 * 1024
_ONESHOT_AUTO_BYTES = 64 * 1024


def _pointer_tensor(pointers: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [ctypes.c_int64(p).value for p in pointers],
        dtype=torch.int64,
        device=device,
    )


def _group_or_default(group: dist.ProcessGroup | None) -> dist.ProcessGroup:
    if not dist.is_initialized():
        raise RuntimeError(
            "specialized_decode collectives require initialized torch.distributed"
        )
    return dist.group.WORLD if group is None else group


@dataclass
class SymmWorkspace:
    """Self-contained Level Zero IPC workspace for a TP2/TP4 process group."""

    handle: int
    rank: int
    world_size: int
    device: torch.device
    capacity_bytes: int
    local_data_ptr: int
    rank_buffers: torch.Tensor
    signal_pads: torch.Tensor
    iteration_state: torch.Tensor

    @classmethod
    def open(
        cls,
        group: dist.ProcessGroup | None = None,
        data_bytes: int = _DEFAULT_DATA_BYTES,
    ) -> "SymmWorkspace":
        group = _group_or_default(group)
        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        if world_size not in (2, 4):
            raise ValueError(
                f"sdec collectives support TP2/TP4, got TP={world_size}"
            )

        device = torch.device("xpu", torch.xpu.current_device())
        signal_slots = _SIGNAL_REGIONS * world_size * _MAX_WORK_GROUPS
        signal_bytes = signal_slots * 4

        ops = sdec_ops.namespace()
        handle = int(ops.sdec_ipc_create(int(data_bytes), int(signal_bytes)))
        try:
            my_info = list(ops.sdec_ipc_export(handle))
            all_infos: list[list[int] | None] = [None] * world_size
            dist.all_gather_object(all_infos, my_info, group=group)

            data_ptrs = [0] * world_size
            sig_ptrs = [0] * world_size
            own_data = int(ops.sdec_ipc_data_ptr(handle, -1))
            own_sig = int(ops.sdec_ipc_signal_ptr(handle, -1))
            data_ptrs[rank] = own_data
            sig_ptrs[rank] = own_sig

            for peer in range(world_size):
                if peer == rank:
                    continue
                peer_info = all_infos[peer]
                assert peer_info is not None
                ops.sdec_ipc_open(handle, peer, peer_info, -1)
                data_ptrs[peer] = int(ops.sdec_ipc_data_ptr(handle, peer))
                sig_ptrs[peer] = int(ops.sdec_ipc_signal_ptr(handle, peer))

            dist.barrier(group=group)
        except Exception:
            try:
                ops.sdec_ipc_destroy(handle)
            except Exception:
                pass
            raise

        iteration_state = torch.zeros(
            (_MAX_WORK_GROUPS * _GRAPH_ITERATION_STRIDE,),
            dtype=torch.int64,
            device=device,
        )
        iteration_state[::_GRAPH_ITERATION_STRIDE] = 1

        return cls(
            handle=handle,
            rank=rank,
            world_size=world_size,
            device=device,
            capacity_bytes=int(data_bytes),
            local_data_ptr=own_data,
            rank_buffers=_pointer_tensor(data_ptrs, device),
            signal_pads=_pointer_tensor(sig_ptrs, device),
            iteration_state=iteration_state,
        )

    def close(self) -> None:
        if self.handle >= 0:
            try:
                sdec_ops.namespace().sdec_ipc_destroy(self.handle)
            except Exception:
                pass
            self.handle = -1
        with _WORKSPACES_LOCK:
            stale = [k for k, v in _WORKSPACES.items() if v is self]
            for k in stale:
                _WORKSPACES.pop(k, None)


_WORKSPACES: dict[tuple[str, int, str, int, int], SymmWorkspace] = {}
_WORKSPACES_LOCK = threading.Lock()


def _cleanup_workspaces() -> None:
    with _WORKSPACES_LOCK:
        wss = list(_WORKSPACES.values())
        _WORKSPACES.clear()
    for ws in wss:
        ws.close()


atexit.register(_cleanup_workspaces)


def get_workspace(
    group: dist.ProcessGroup | None = None,
    *,
    op_name: str = "ar_rms",
    rows: int = 0,
    data_bytes: int = _DEFAULT_DATA_BYTES,
) -> SymmWorkspace:
    group = _group_or_default(group)
    dev_idx = torch.xpu.current_device()
    alloc_bytes = int(data_bytes)
    key = (group.group_name, dev_idx, op_name, int(rows), alloc_bytes)
    with _WORKSPACES_LOCK:
        ws = _WORKSPACES.get(key)
        if ws is None or getattr(ws, "handle", 0) < 0:
            ws = SymmWorkspace.open(group=group, data_bytes=alloc_bytes)
            _WORKSPACES[key] = ws
        return ws


def prewarm_workspaces(
    group: dist.ProcessGroup | None = None,
    max_rows: int = 16,
    hidden_size: int = 4096,
    elem_bytes: int = 2,
) -> None:
    group = _group_or_default(group)
    world_size = dist.get_world_size(group)
    if (
        world_size not in (2, 4)
        or max_rows < 1
        or hidden_size <= 0
        or elem_bytes <= 0
    ):
        return
    row_bytes = hidden_size * elem_bytes
    max_oneshot_rows = min(
        max_rows, _MAX_WORK_GROUPS, _ONESHOT_AUTO_BYTES // row_bytes
    )
    max_fused_rows = min(max_rows, _MAX_FUSED_BYTES // row_bytes)
    oneshot_rows = list(range(1, max_oneshot_rows + 1))
    twoshot_rows = list(range(world_size, max_fused_rows + 1, world_size))
    row_buckets = sorted(set(oneshot_rows + twoshot_rows))
    for rows in row_buckets:
        needed = max(2 * 3 * rows * row_bytes, 64 * 1024)
        for op_name in ("ar_rms", "moe_gather_ar_rms"):
            get_workspace(group, op_name=op_name, rows=rows, data_bytes=needed)


def ar_rms_supported(
    x: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> bool:
    if not dist.is_initialized():
        return False
    group = _group_or_default(group)
    ws = dist.get_world_size(group)
    if ws not in (2, 4):
        return False
    if x.device.type != "xpu" or x.ndim != 2 or not x.is_contiguous():
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    rows, hidden = x.shape
    elem_per_vec = 16 // x.element_size()
    max_hidden = 4 * _THREADS * elem_per_vec
    msg_bytes = x.numel() * x.element_size()
    if (
        rows < 1
        or hidden < elem_per_vec
        or hidden > max_hidden
        or hidden % elem_per_vec != 0
        or msg_bytes > _MAX_FUSED_BYTES
    ):
        return False
    rows_divisible = rows >= ws and rows % ws == 0
    if not rows_divisible and (
        rows > _MAX_WORK_GROUPS or msg_bytes > _ONESHOT_AUTO_BYTES
    ):
        return False
    return True


def moe_gather_ar_rms_supported(
    moe_output: torch.Tensor,
    topk_weights: torch.Tensor,
    row_map: torch.Tensor,
    residual: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> bool:
    if not ar_rms_supported(residual, group=group):
        return False
    elem_per_vec = 16 // residual.element_size()
    if (
        moe_output.ndim != 2
        or moe_output.device != residual.device
        or moe_output.dtype != residual.dtype
        or moe_output.stride(1) != 1
        or moe_output.size(1) != residual.size(1)
        or moe_output.stride(0) < residual.size(1)
        or moe_output.stride(0) % elem_per_vec != 0
        or moe_output.data_ptr() % 16 != 0
    ):
        return False
    if (
        topk_weights.ndim != 2
        or topk_weights.device != residual.device
        or not topk_weights.is_contiguous()
        or topk_weights.dtype != torch.float32
        or topk_weights.size(0) != residual.size(0)
        or topk_weights.size(1) <= 0
        or row_map.shape != topk_weights.shape
        or row_map.device != residual.device
        or not row_map.is_contiguous()
        or row_map.dtype != torch.int32
    ):
        return False
    return True


def all_reduce_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
    workspace: SymmWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if workspace is None:
        needed = max(2 * 3 * x.numel() * x.element_size(), 64 * 1024)
        ws = get_workspace(
            group, op_name="ar_rms", rows=x.shape[0], data_bytes=needed
        )
    else:
        ws = workspace
    if norm_out is None:
        norm_out = torch.empty_like(x)
    if residual_out is None:
        residual_out = residual
    sdec_ops.namespace().sdec_two_shot_all_reduce_rms(
        x,
        residual,
        weight,
        float(eps),
        ws.rank_buffers,
        ws.signal_pads,
        ws.local_data_ptr,
        ws.capacity_bytes,
        norm_out,
        residual_out,
        ws.rank,
        ws.world_size,
        ws.iteration_state,
    )
    return norm_out, residual_out


def moe_gather_all_reduce_add_rms_norm(
    moe_output: torch.Tensor,
    topk_weights: torch.Tensor,
    row_map: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
    workspace: SymmWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if workspace is None:
        needed = max(2 * 3 * residual.numel() * residual.element_size(), 64 * 1024)
        ws = get_workspace(
            group,
            op_name="moe_gather_ar_rms",
            rows=residual.shape[0],
            data_bytes=needed,
        )
    else:
        ws = workspace
    if norm_out is None:
        norm_out = torch.empty_like(residual)
    if residual_out is None:
        residual_out = residual
    sdec_ops.namespace().sdec_two_shot_moe_gather_all_reduce_rms(
        moe_output,
        topk_weights,
        row_map,
        residual,
        weight,
        float(eps),
        ws.rank_buffers,
        ws.signal_pads,
        ws.local_data_ptr,
        ws.capacity_bytes,
        norm_out,
        residual_out,
        ws.rank,
        ws.world_size,
        ws.iteration_state,
    )
    return norm_out, residual_out
