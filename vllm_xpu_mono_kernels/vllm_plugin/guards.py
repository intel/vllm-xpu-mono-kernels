# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic guards: TP agreement, Stage-3 bind wrapper, and fail-stop."""

from collections.abc import Callable

import torch
import torch.distributed as dist


def tp_agree(ok: bool, group) -> bool:
    """True iff every rank in ``group`` passed ``ok`` true."""
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def bind_reasons(bind: Callable[[], None]) -> list[str]:
    """Binds caches, returning the kernel's refusal instead of raising."""
    try:
        bind()
    except RuntimeError as e:
        return [str(e).splitlines()[0]]
    return []


class FailStop:
    """Stops every TP rank together once any rank gives up an in-kernel wait."""

    CHECK_EVERY = 16

    def __init__(self, health: torch.Tensor, rank: int, world: int, group):
        self.failed = health[0:1]
        self.rank, self.world, self.group = rank, world, group
        self.host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.copied: torch.Event | None = None
        self.seen = False
        self.steps = 0

    def after_step(self) -> None:
        if torch.xpu.is_current_stream_capturing():
            return
        if self.copied is None or self.copied.query():
            if self.copied is not None:
                self.seen |= bool(self.host[0])
            self.host.copy_(self.failed, non_blocking=True)
            self.copied = torch.xpu.Event()
            self.copied.record()
        self.steps += 1
        if self.steps % self.CHECK_EVERY:
            return
        votes = torch.zeros(self.world, dtype=torch.int32)
        votes[self.rank] = int(self.seen)
        dist.all_reduce(votes, group=self.group)
        if votes.any():
            ranks = [r for r, v in enumerate(votes.tolist()) if v]
            raise RuntimeError(
                f"vllm-xpu-mono-kernels decode: TP ranks {ranks} gave up an in-kernel "
                "wait (a stalled peer GPU); stopping the engine"
            )
