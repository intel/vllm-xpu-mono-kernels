# SPDX-License-Identifier: Apache-2.0
"""Single-card tests of the Qwen3-235B MXFP4 TP4 mono decode layer (CRI).

tp=1: the layer runs without the all-reduces, so the kernel's output is one
rank's partial computation; it is compared with a torch reference of the same
numerics (tests/mono_q3moe_ref.py). The TP4 test with IPC
mailboxes is test_mono_q3moe_tp4.py."""

import os

import pytest
import torch

from tests import mono_q3moe_235b_mxfp4_ref as ref
from vllm_xpu_mono_kernels.models.qwen3_moe.mono_235b_mxfp4 import ops

DEVICE = int(os.environ.get("MONO_Q3MOE_TEST_DEVICE", "0"))

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not ops.is_available()
    or not ops.supports(DEVICE),
    reason="needs a CRI GPU and a build with the mono decode kernels")

BLOCKS = 2048
COS_ATT = 0.999  # residual after the attention vs the reference
COS_MOE = 0.999  # MoE output from the kernel's residual (bdpas accumulates in
#                   another order: a requantized code flips now and then)
COS_E2E = 0.99  # MoE output from the reference's own residual (loose)


@pytest.fixture(scope="module")
def rank():
    torch.xpu.set_device(DEVICE)
    rk, _ = ref.make_rank(1234, BLOCKS, f"xpu:{DEVICE}")
    return rk


def run(layer, rk, st, kv_layout="bhnc"):
    ops.register_layer(layer, 0, 1, None, rk.op_tensors(kv_layout))
    hid_out = torch.empty_like(st.hidden)
    res_out = torch.empty_like(st.hidden)
    ok = ops.decode_layer(layer, st.hidden, st.residual, hid_out, res_out,
                           st.positions, st.block_table, st.seq_lens,
                           st.slot_mapping)
    torch.xpu.synchronize()
    assert ok
    return hid_out, res_out


def check(rk, st, hid_out, res_out, kv_before):
    want_h, want_r, kv_new = ref.reference([rk], st)
    moe_h, _, _ = ref.reference([rk], st, res_out_given=res_out)
    # padding rows (seq_len 0) have no defined output
    real = st.seq_lens > 0
    assert ref.cos(res_out[real], want_r[real]) > COS_ATT, \
        "residual after the attention"
    assert ref.cos(hid_out[real], moe_h[real]) > COS_MOE, "MoE output"
    assert ref.cos(hid_out[real], want_h[real]) > COS_E2E, \
        "layer output end to end"
    for m in range(st.hidden.shape[0]):
        if int(st.seq_lens[m]) == 0:
            continue
        assert ref.cos(res_out[m], want_r[m]) > COS_ATT, f"row {m}"
        assert ref.cos(hid_out[m], moe_h[m]) > COS_MOE, f"row {m}"
        # the new K / V row in the cache (codes may differ by one step where
        # the rounding of the norm differs)
        sl = int(st.slot_mapping[m])
        row = rk.kv[sl // ref.BS, 0, sl % ref.BS]
        kc, vc = kv_new[0][m]
        for got, want, name in ((row[:ref.HD], kc, "K"), (row[ref.HD:], vc,
                                                          "V")):
            # e4m3 codes are monotonic in the magnitude: at most one step
            # apart (the qkv / norm sums run in another order), mostly equal
            g, w = got.int(), want.int()
            step = ((g & 0x80) == (w & 0x80)) & ((g - w).abs() <= 1)
            tiny = (fp(got).abs() < 2**-6) & (fp(want).abs() < 2**-6)
            assert bool((step | tiny).all()), f"{name} row {m}"
            assert (got == want).float().mean() > 0.9, f"{name} row {m}"
    # nothing else of the cache changed
    changed = (rk.kv != kv_before).any(-1).nonzero()
    slots = {int(s) for s in st.slot_mapping if int(s) >= 0}
    for b, _, t in changed.tolist():
        assert b * ref.BS + t in slots, f"cache block {b} token {t} written"


def fp(c):
    return ref.fp8_vals(c)


@pytest.mark.parametrize("ctx", [
    [5],
    [1000],
    [0, 4097],
    [63, 64, 65, 3000],
    [3500, 4200, 5100, 3700, 4000, 4500, 3600, 4999],
    [3500 + 97 * i for i in range(15)] + [-1],
])
def test_layer_vs_reference(rank, ctx):
    st = ref.make_step(len(ctx) * 7 + 1, ctx, BLOCKS, f"xpu:{DEVICE}")
    kv_before = rank.kv.clone()
    try:
        hid_out, res_out = run(0, rank, st)
        check(rank, st, hid_out, res_out, kv_before)
        assert int(ops.health(DEVICE)[0]) == 0
    finally:
        rank.kv.copy_(kv_before)


def test_kv_layout_bnhc(rank):
    """[blocks, bs, 1, 256] view of the same cache gives the same output."""
    st = ref.make_step(77, [700, 1300], BLOCKS, f"xpu:{DEVICE}")
    kv_before = rank.kv.clone()
    try:
        a = run(1, rank, st, "bhnc")
        rank.kv.copy_(kv_before)
        b = run(2, rank, st, "bnhc")
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    finally:
        rank.kv.copy_(kv_before)


def test_repeat_is_bitwise_stable(rank):
    """Back-to-back calls (counters and tags advance) give the same bits."""
    st = ref.make_step(91, [2000, 2500, 3000, 100], BLOCKS, f"xpu:{DEVICE}")
    kv_before = rank.kv.clone()
    try:
        outs = []
        for _ in range(3):
            rank.kv.copy_(kv_before)
            outs.append(run(3, rank, st))
        for o in outs[1:]:
            assert torch.equal(o[0], outs[0][0])
            assert torch.equal(o[1], outs[0][1])
    finally:
        rank.kv.copy_(kv_before)


def test_bucket_rows_only(rank):
    st = ref.make_step(5, [10, 20, 30], BLOCKS, f"xpu:{DEVICE}")
    ops.register_layer(4, 0, 1, None, rank.op_tensors())
    out = torch.empty_like(st.hidden)
    assert not ops.decode_layer(4, st.hidden, st.residual, out,
                                 out.clone(), st.positions, st.block_table,
                                 st.seq_lens, st.slot_mapping)


def test_rejects_wrong_layout(rank):
    t = list(rank.op_tensors())
    t[14] = rank.w13_s  # the scales must be N-major
    with pytest.raises(RuntimeError, match="N-major"):
        ops.register_layer(5, 0, 1, None, t)
