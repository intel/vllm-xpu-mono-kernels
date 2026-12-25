# SPDX-License-Identifier: Apache-2.0
"""Single-card tests for the Qwen3-30B-A3B MXFP8 TP1 mono decode layer (CRI)."""

import os

import pytest
import torch

from tests import mono_q3moe_30b_mxfp8_ref as ref
from vllm_xpu_mono_kernels.models.qwen3_moe.mono_30b_mxfp8 import ops

DEVICE = int(os.environ.get("MONO_Q3MOE_TEST_DEVICE", "0"))

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not ops.is_available()
    or not ops.supports(DEVICE),
    reason="needs a CRI GPU and a built libmono_qwen3_moe_30b_mxfp8_tp1_xe3p.so",
)

BLOCKS = 2048
COS_ATT = 0.999
COS_MOE = 0.999
COS_E2E = 0.99


@pytest.fixture(scope="module")
def layer_data():
    torch.xpu.set_device(DEVICE)
    return ref.make_layer(1234, BLOCKS, f"xpu:{DEVICE}")


def run(layer, ld, st, kv_layout="lbnhc"):
    ops.register_layer(layer, ld.op_tensors(kv_layout))
    hid_out = torch.empty_like(st.hidden)
    res_out = torch.empty_like(st.hidden)
    ok = ops.decode_layer(
        layer,
        st.hidden,
        st.residual,
        hid_out,
        res_out,
        st.positions,
        st.block_table,
        st.seq_lens,
        st.slot_mapping,
    )
    torch.xpu.synchronize()
    assert ok
    return hid_out, res_out


def check(ld, st, hid_out, res_out, kv_before, kv_layout="lbnhc"):
    want_h, want_r, kv_new = ref.reference(ld, st)
    moe_h, _, _ = ref.reference(ld, st, res_out_given=res_out)
    real = st.seq_lens > 0
    assert ref.cos(res_out[real], want_r[real]) > COS_ATT, "residual after attention"
    assert ref.cos(hid_out[real], moe_h[real]) > COS_MOE, "MoE output"
    assert ref.cos(hid_out[real], want_h[real]) > COS_E2E, "layer output E2E"
    kv_cur = ld.kv_view(kv_layout)
    for m in range(st.hidden.shape[0]):
        if int(st.seq_lens[m]) == 0:
            continue
        assert ref.cos(res_out[m], want_r[m]) > COS_ATT, f"row {m}"
        assert ref.cos(hid_out[m], moe_h[m]) > COS_MOE, f"row {m}"
        sl = int(st.slot_mapping[m])
        blk, tok = sl // ref.BS, sl % ref.BS
        kc, vc = kv_new[m]
        for kh in range(ref.NKV):
            row = kv_cur[blk, kh, tok] if kv_layout != "bnhc" else kv_cur[blk, tok, kh]
            for got, want, name in ((row[: ref.HD], kc[kh], "K"), (row[ref.HD :], vc[kh], "V")):
                g, w = got.int(), want.int()
                step = ((g & 0x80) == (w & 0x80)) & ((g - w).abs() <= 1)
                tiny = (ref.fp8_vals(got).abs() < 2**-6) & (ref.fp8_vals(want).abs() < 2**-6)
                assert bool((step | tiny).all()), f"{name} row {m} kh {kh}"
                assert (got == want).float().mean() > 0.9, f"{name} row {m} kh {kh}"
    changed = (kv_cur != kv_before).any(-1).nonzero()
    slots = {int(s) for s in st.slot_mapping if int(s) >= 0}
    for idx in changed.tolist():
        b = idx[0]
        t = idx[2] if kv_layout != "bnhc" else idx[1]
        assert b * ref.BS + t in slots, f"unexpected cache write block {b} tok {t}"


@pytest.mark.parametrize(
    "ctx",
    [
        [5],
        [1000],
        [3500],
        [0, 4097],
        [63, 64, 65, 3000],
        [1000, -1, 2000, -1],
        [3500] * 8,
        [3500, 4200, 5100, 3700, 4000, 4500, 3600, 4999],
        [3500] * 16,
        [3500 + 97 * i for i in range(15)] + [-1],
    ],
)
def test_layer_vs_reference(layer_data, ctx):
    st = ref.make_step(len(ctx) * 7 + 1, ctx, BLOCKS, f"xpu:{DEVICE}")
    layer_data.sync_kv_from_bhnc()
    kv_before = layer_data.kv_view("lbnhc").clone()
    try:
        hid_out, res_out = run(0, layer_data, st, "lbnhc")
        check(layer_data, st, hid_out, res_out, kv_before, "lbnhc")
        assert int(ops.health(DEVICE)[0]) == 0
    finally:
        layer_data.kv_view("lbnhc").copy_(kv_before)


def test_kv_layouts_match(layer_data):
    """LBNHC, BHNC, and BNHC views of the same cache produce identical outputs."""
    st = ref.make_step(77, [700, 1300], BLOCKS, f"xpu:{DEVICE}")
    kv_orig = layer_data.kv.clone()
    try:
        layer_data.sync_kv_from_bhnc()
        a = run(1, layer_data, st, "lbnhc")
        layer_data.kv.copy_(kv_orig)
        b = run(2, layer_data, st, "bhnc")
        layer_data.kv.copy_(kv_orig)
        layer_data.sync_kv_from_bhnc()
        c = run(3, layer_data, st, "bnhc")
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        assert torch.equal(a[0], c[0]) and torch.equal(a[1], c[1])
    finally:
        layer_data.kv.copy_(kv_orig)
        layer_data.sync_kv_from_bhnc()


def test_repeat_is_bitwise_stable(layer_data):
    st = ref.make_step(91, [2000, 2500, 3000, 100], BLOCKS, f"xpu:{DEVICE}")
    layer_data.sync_kv_from_bhnc()
    kv_before = layer_data.kv_view("lbnhc").clone()
    try:
        outs = []
        for _ in range(3):
            layer_data.kv_view("lbnhc").copy_(kv_before)
            outs.append(run(4, layer_data, st, "lbnhc"))
        for o in outs[1:]:
            assert torch.equal(o[0], outs[0][0])
            assert torch.equal(o[1], outs[0][1])
    finally:
        layer_data.kv_view("lbnhc").copy_(kv_before)


def test_bucket_rows_only(layer_data):
    st = ref.make_step(5, [10, 20, 30], BLOCKS, f"xpu:{DEVICE}")
    ops.register_layer(5, layer_data.op_tensors("lbnhc"))
    out = torch.empty_like(st.hidden)
    assert not ops.decode_layer(
        5,
        st.hidden,
        st.residual,
        out,
        out.clone(),
        st.positions,
        st.block_table,
        st.seq_lens,
        st.slot_mapping,
    )


def test_rejects_wrong_layout(layer_data):
    t = list(layer_data.op_tensors("lbnhc"))
    t[15] = layer_data.w13_s  # must be N-major
    with pytest.raises(RuntimeError, match="N-major"):
        ops.register_layer(6, t)
