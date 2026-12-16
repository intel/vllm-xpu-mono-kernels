# SPDX-License-Identifier: Apache-2.0
"""mono_q35 decode layers at TP2: device time per decoder layer.

Two processes, one per card (MONO_Q35_TP2_DEVICES, default "0,1"), share their
mailboxes through Level Zero IPC as vLLM does. Each case registers one
GatedDeltaNet and one full-attention layer (Qwen3.5 / 3.6 35B-A3B shapes, one
TP2 rank's shards, random weights) and times back-to-back launches with XPU
events on rank 0: decode steps of 1, 2, 4 and 8 rows and verify steps (rows x
tokens), at the given attention context, with fp16 or bf16 activations and
caches.

Not collected by pytest. Usage, from models/qwen3_5:
    PYTHONPATH=. python tests/bench_mono_q35.py [--iters N] [--context T]
        [--dtype float16|bfloat16]
"""

import argparse
import socket

import torch
import torch.multiprocessing as mp

from vllm_xpu_mono.models.qwen3_5 import native_35b_a3b_fp8 as mono
from vllm_xpu_mono.models.qwen3_5.tests.mono_q35_ref import (
    TP2_DEVICES, layer_tensors, mono_available, rows)

BLOCK = 64
# (requests, tokens a request): decode steps (1 token), then every verify
# kernel (rows x tokens: 2x2, 4x2, 8x2, 3x3, 6x3, 4x4, 8x4, 8x8)
CASES = [(1, 1), (2, 1), (4, 1), (8, 1), (1, 2), (2, 2), (4, 2), (1, 3),
         (2, 3), (1, 4), (2, 4), (1, 8)]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(layer, tokens, bufs, meta):
    if tokens == 1:
        mono.decode_layer(layer, *bufs, *meta)
    else:
        assert mono.decode_layer_spec(layer, tokens, *bufs, *meta)


def _worker(rank, port, conn, args):
    import torch.distributed as dist
    card = TP2_DEVICES[rank]
    torch.xpu.set_device(card)
    dev = f"xpu:{card}"
    dist.init_process_group("gloo",
                            init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank,
                            world_size=mono.TP)
    cases = CASES
    nl = 2 * len(cases)
    names = [f"l{i}" for i in range(nl)]
    boxes = mono.Mailboxes(names, rank, None)
    nblk = (args.context + 64 + BLOCK - 1) // BLOCK
    results = []
    lid = 0
    dtype = getattr(torch, args.dtype)
    for nb, tokens in cases:
        n = nb * tokens
        for attn in (False, True):
            t = layer_tensors(attn, 1 + rank, dev, nb, tokens, nb * nblk,
                              dtype)
            mono.register_layer(lid, attn, boxes.mailbox(names[lid]), t)
            gen = torch.Generator().manual_seed(5)
            hs, rs = rows(n, gen, dev, dtype)
            ho, ro = torch.empty_like(hs), torch.empty_like(rs)
            ctx = args.context
            if attn:
                pos = torch.tensor([ctx + j % tokens for j in range(n)],
                                   device=dev)
                bt = torch.arange(nb * nblk, dtype=torch.int32,
                                  device=dev).view(nb, nblk)
                seq = torch.full((nb, ), ctx + tokens, dtype=torch.int32,
                                 device=dev)
                slots = torch.tensor([b * nblk * BLOCK + ctx + j
                                      for b in range(nb)
                                      for j in range(tokens)], device=dev)
                meta = (pos, bt, seq, slots)
            elif tokens == 1:
                meta = (torch.zeros(1, dtype=torch.int32, device=dev),
                        torch.arange(nb, dtype=torch.int32, device=dev), None,
                        None)
            else:
                meta = (torch.zeros(1, dtype=torch.int32, device=dev),
                        torch.arange(n, dtype=torch.int32,
                                     device=dev).view(nb, tokens),
                        torch.ones(nb, dtype=torch.int32, device=dev), None)

            for _ in range(20):
                _launch(lid, tokens, (hs, rs, ho, ro), meta)
            torch.xpu.synchronize()
            start = torch.xpu.Event(enable_timing=True)
            end = torch.xpu.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                _launch(lid, tokens, (hs, rs, ho, ro), meta)
            end.record()
            torch.xpu.synchronize()
            us = start.elapsed_time(end) * 1e3 / args.iters
            results.append((nb, tokens, "attention" if attn else "gdn", us))
            lid += 1
    health = mono.health(card)[:2].tolist()
    conn.send((results, health))
    dist.barrier()  # keep both ranks alive until both are done
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--context", type=int, default=1024,
                        help="cached tokens of each request (attention)")
    parser.add_argument("--dtype",
                        choices=["float16", "bfloat16"],
                        default="float16",
                        help="activations, KV cache and conv state")
    args = parser.parse_args()
    if args.iters <= 0 or args.context < 0:
        parser.error("--iters must be positive, --context non-negative")
    if len(TP2_DEVICES) != 2 or not all(mono_available(d)
                                        for d in TP2_DEVICES):
        raise SystemExit("needs the mono_q35 kernels and two Xe2 GPUs "
                         "(MONO_Q35_TP2_DEVICES)")
    ctx = mp.get_context("spawn")
    port = _free_port()
    pipes = [ctx.Pipe() for _ in range(2)]
    procs = [
        ctx.Process(target=_worker, args=(r, port, pipes[r][1], args))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    a, b = pipes[0][0], pipes[1][0]
    (res, health0), (_, health1) = a.recv(), b.recv()
    for p in procs:
        p.join()
    assert health0 == [0, 0] and health1 == [0, 0], (health0, health1)
    print(f"context {args.context}, {args.dtype}, {args.iters} launches per "
          "case (device time per layer, rank 0)")
    print(f"{'requests':>8} {'tokens':>6} {'layer':>10} {'us':>8}")
    for nb, tokens, kind, us in res:
        print(f"{nb:>8} {tokens:>6} {kind:>10} {us:>8.1f}")


if __name__ == "__main__":
    main()
