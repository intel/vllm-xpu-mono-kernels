# SPDX-License-Identifier: Apache-2.0
"""TP4 test of the Qwen3-235B MXFP4 mono decode layer: four processes, one
CRI card each, Level Zero IPC mailboxes, both all-reduces inside the kernel.

Cards: MONO_Q3MOE_TP4_DEVICES (default "0,1,2,3"). Every process builds all
four ranks' weights from fixed seeds, so it can compute the full TP4
reference on its own card."""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

from tests import mono_q3moe_235b_mxfp4_ref as ref
from vllm_xpu_mono_kernels.models.qwen3_moe.mono_235b_mxfp4 import ops

DEVICES = [
    int(d) for d in os.environ.get("MONO_Q3MOE_TP4_DEVICES", "0,1,2,3").split(",")
]
BLOCKS = 1024
COS_ATT, COS_MOE, COS_E2E = 0.999, 0.999, 0.95
CASES = [[4000], [1, 3000], [3500, 4200, 5100, 900], [3500 + 97 * i
                                                     for i in range(15)] + [-1]]


def _available():
    return (torch.xpu.is_available() and torch.xpu.device_count() >= 4
            and ops.is_available()
            and all(ops.supports(d) for d in DEVICES))


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="needs four CRI GPUs and a build with the mono decode kernels")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, port, errq):
    import torch.distributed as dist
    try:
        dev = DEVICES[rank]
        torch.xpu.set_device(dev)
        device = f"xpu:{dev}"
        dist.init_process_group("gloo",
                                init_method=f"tcp://127.0.0.1:{port}",
                                rank=rank,
                                world_size=4)
        shared = None
        ranks = []
        for r in range(4):
            rk, shared = ref.make_rank(1000 + r, BLOCKS, device, shared)
            ranks.append(rk)
        me = ranks[rank]
        mb = ops.Mailboxes.open(None, rank)
        for layer in range(2):  # two layers: shared mailbox, advancing tags
            ops.register_layer(layer, rank, 4, mb, me.op_tensors())
        for ci, ctx in enumerate(CASES):
            st = ref.make_step(100 + ci, ctx, BLOCKS, device)
            kv0 = [rk.kv.clone() for rk in ranks]
            outs = []
            for layer in range(2):
                me.kv.copy_(kv0[rank])
                h = torch.empty_like(st.hidden)
                r = torch.empty_like(st.hidden)
                assert ops.decode_layer(layer, st.hidden, st.residual, h, r,
                                         st.positions, st.block_table,
                                         st.seq_lens, st.slot_mapping)
                torch.xpu.synchronize()
                outs.append((h, r))
            assert int(ops.health(dev)[0]) == 0, "a mailbox wait gave up"
            if os.environ.get("MONO_Q3MOE_DEBUG") == "1":
                for rk, k in zip(ranks, kv0):
                    rk.kv.copy_(k)
                h, r = outs[0]
                part = ref.reference([me], st, res_out_given=r)[0]
                print(f"DBG rank {rank} case {ci}: partial cos",
                      round(ref.cos(h, part), 6), "max", h.float().abs().max().item(),
                      flush=True)
                continue
            h, r = outs[0]
            # same bits from both layers (same weights) and on every rank
            assert torch.equal(h, outs[1][0]) and torch.equal(r, outs[1][1])
            allh = [torch.empty_like(h.cpu()) for _ in range(4)]
            dist.all_gather(allh, h.cpu())
            for x in allh[1:]:
                assert torch.equal(x, allh[0]), "ranks differ"
            for rk, k in zip(ranks, kv0):
                rk.kv.copy_(k)
            want_h, want_r, _ = ref.reference(ranks, st)
            moe_h, _, _ = ref.reference(ranks, st, res_out_given=r)
            real = (st.seq_lens > 0).to(r.device)  # padding: no output
            assert ref.cos(r[real], want_r[real]) > COS_ATT, \
                f"case {ci}: residual"
            c_moe = ref.cos(h[real], moe_h[real])
            assert c_moe > COS_MOE, f"case {ci}: MoE output {c_moe}"
            assert ref.cos(h[real], want_h[real]) > COS_E2E, \
                f"case {ci}: end to end"
        dist.barrier()
        dist.destroy_process_group()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errq.put(f"rank {rank}: {e!r}\n{traceback.format_exc()}")
        raise


def test_tp4():
    ctx = mp.get_context("spawn")
    errq = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_worker, args=(r, port, errq)) for r in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1800)
    errs = []
    while not errq.empty():
        errs.append(errq.get())
    assert not errs, "\n".join(errs)
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]


def _fault_worker(rank, port, errq):
    """Rank 0 stops sending all-reduce data (fault_inject): its three peers'
    waits give up (FAILED, TIMEOUTS > 0). Rank 0 may fail too: the peers send
    all-reduce #2 only after their #1 waits gave up, by when rank 0's own
    wait for #2 may have run out as well."""
    import torch.distributed as dist
    try:
        dev = DEVICES[rank]
        torch.xpu.set_device(dev)
        device = f"xpu:{dev}"
        dist.init_process_group("gloo",
                                init_method=f"tcp://127.0.0.1:{port}",
                                rank=rank,
                                world_size=4)
        me, _ = ref.make_rank(1000 + rank, BLOCKS, device, None)
        mb = ops.Mailboxes.open(None, rank)
        ops.register_layer(0, rank, 4, mb, me.op_tensors())
        st = ref.make_step(100, [4000, 1200], BLOCKS, device)
        h = torch.empty_like(st.hidden)
        r = torch.empty_like(st.hidden)

        def call():
            assert ops.decode_layer(0, st.hidden, st.residual, h, r,
                                     st.positions, st.block_table,
                                     st.seq_lens, st.slot_mapping)
            torch.xpu.synchronize()

        call()
        assert int(ops.health(dev)[0]) == 0
        dist.barrier()
        if rank == 0:
            ops.namespace().mono_q3moe_fault_inject(dev, 1)
            torch.xpu.synchronize()
        dist.barrier()
        call()
        hw = ops.health(dev).tolist()
        ops.namespace().mono_q3moe_fault_inject(dev, 0)
        torch.xpu.synchronize()
        allhw = [None] * 4
        dist.all_gather_object(allhw, hw)
        for p in (1, 2, 3):
            assert allhw[p][0] == 1 and allhw[p][1] > 0, \
                f"rank {p} did not give up: {allhw}"
        dist.barrier()
        dist.destroy_process_group()
    except BaseException as e:  # noqa: BLE001
        import traceback
        errq.put(f"rank {rank}: {e!r}\n{traceback.format_exc()}")
        raise


def test_tp4_fault_inject():
    ctx = mp.get_context("spawn")
    errq = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_fault_worker, args=(r, port, errq))
          for r in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=300)
    errs = []
    while not errq.empty():
        errs.append(errq.get())
    assert not errs, "\n".join(errs)
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
