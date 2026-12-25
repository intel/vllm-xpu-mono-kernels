# SPDX-License-Identifier: Apache-2.0
"""CRI-gated correctness, graph-replay, and validation tests for the
specialized decode operators under ``torch.ops._xpu_C.sdec_*`` and
``vllm_xpu_kernels.specialized_decode_temp``."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vllm_xpu_kernels._C  # noqa: F401
import vllm_xpu_kernels._moe_C  # noqa: F401
import vllm_xpu_kernels._xpu_C  # noqa: F401
from vllm_xpu_mono_kernels.models.qwen3_moe.sdec_mxfp4 import ops as sdec
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func
from vllm_xpu_kernels.fused_moe_interface import (
    fused_act_quant_xpu,
    prepack_xe3_grouped_gemm_weight,
)
from vllm_xpu_mono_kernels.models.qwen3_moe.sdec_mxfp4 import comm as sdec_comm

HD = 128
BLOCK_SIZE = 64
NUM_BLOCKS = 64
EPS = 1e-6


def _sdec_supported() -> bool:
    try:
        return torch.xpu.is_available() and sdec.supports()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _sdec_supported(),
    reason="CRI (Xe3p) GPU with sdec_* ops required",
)


def _make_caches(layout: str, nkv: int, dev: str = "xpu"):
    if layout == "flash":
        kc = torch.zeros(
            NUM_BLOCKS, BLOCK_SIZE, nkv, HD, device=dev, dtype=torch.uint8
        )
        vc = torch.zeros_like(kc)
        return kc, vc, (kc, vc)
    kv = torch.zeros(
        NUM_BLOCKS, nkv, BLOCK_SIZE, 2 * HD, device=dev, dtype=torch.uint8
    )
    kc, vc = kv.transpose(1, 2).split(HD, dim=-1)
    return kc, vc, (kv,)


def _quant_mxfp4(x_bf16: torch.Tensor):
    m, k = x_bf16.shape
    x_q = torch.empty((m, k // 2), dtype=torch.uint8, device=x_bf16.device)
    x_s = torch.empty(
        (m, k // 32), dtype=torch.float8_e8m0fnu, device=x_bf16.device
    )
    torch.ops._C.per_token_group_quant_mxfp4(x_bf16, x_q, x_s, 32, 1e-10)
    return x_q, x_s


def _make_col_major_scale(s_row: torch.Tensor) -> torch.Tensor:
    m, sk = s_row.shape
    pitch = ((m + 3) // 4) * 4 if m >= 4 else m
    out = torch.zeros((sk, pitch), dtype=s_row.dtype, device=s_row.device)
    out[:, :m].copy_(s_row.t())
    return out


def _fp4_nibble_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if torch.equal(a, b):
        return True
    lo_a, hi_a = a & 0xF, (a >> 4) & 0xF
    lo_b, hi_b = b & 0xF, (b >> 4) & 0xF
    lo_a = torch.where(lo_a == 8, torch.zeros_like(lo_a), lo_a)
    lo_b = torch.where(lo_b == 8, torch.zeros_like(lo_b), lo_b)
    hi_a = torch.where(hi_a == 8, torch.zeros_like(hi_a), hi_a)
    hi_b = torch.where(hi_b == 8, torch.zeros_like(hi_b), hi_b)
    return bool(torch.equal(lo_a, lo_b) and torch.equal(hi_a, hi_b))


# ---------------------------------------------------------------------------
# 1. sdec_fused_qk_norm_rope_quant_cache
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("nq,nkv", [(16, 1), (32, 2)])
@pytest.mark.parametrize("layout", ["flash", "vllm"])
@pytest.mark.parametrize("write_bf16", [False, True])
@torch.inference_mode()
def test_sdec_fused_qkc_bit_exact(
    num_tokens: int,
    nq: int,
    nkv: int,
    layout: str,
    write_bf16: bool,
) -> None:
    dev = "xpu"
    torch.manual_seed(10 + num_tokens)
    qkv = (
        torch.randn(num_tokens, (nq + 2 * nkv) * HD, device=dev) * 2
    ).to(torch.bfloat16)
    pos = torch.randint(0, 2048, (num_tokens,), device=dev, dtype=torch.int64)
    qw = (1 + 0.1 * torch.randn(HD, device=dev)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(HD, device=dev)).to(torch.bfloat16)
    inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, device=dev).float() / HD))
    freqs = torch.arange(2048, device=dev).float()[:, None] * inv[None]
    cs = torch.cat([freqs.cos(), freqs.sin()], -1).to(torch.bfloat16)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device=dev)[:num_tokens].to(
        torch.int64
    )
    if num_tokens > 2:
        slots[-1] = -1  # padded slot must not touch cache

    qs = torch.tensor([0.05], device=dev, dtype=torch.float32)
    ks = torch.tensor([0.37], device=dev, dtype=torch.float32)
    vs = torch.tensor([0.21], device=dev, dtype=torch.float32)

    ref_qkv, out_qkv = qkv.clone(), qkv.clone()
    ref_q = torch.empty(num_tokens, nq * HD, device=dev, dtype=torch.uint8)
    out_q = torch.empty_like(ref_q)
    ref_kc, ref_vc, ref_backing = _make_caches(layout, nkv, dev)
    out_kc, out_vc, out_backing = _make_caches(layout, nkv, dev)

    torch.ops._C.fused_qk_norm_rope(
        ref_qkv, nq, nkv, nkv, HD, EPS, qw, kw, cs, True, pos, -1
    )
    torch.ops._C.static_scaled_fp8_quant(
        ref_q.view(torch.float8_e4m3fn), ref_qkv[:, : nq * HD], qs, None
    )
    _, ref_k, ref_v = ref_qkv.split([nq * HD, nkv * HD, nkv * HD], dim=-1)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        ref_k.view(-1, nkv, HD),
        ref_v.view(-1, nkv, HD),
        ref_kc.view(torch.float8_e4m3fn),
        ref_vc.view(torch.float8_e4m3fn),
        slots,
        "fp8_e4m3",
        ks,
        vs,
    )

    sdec.fused_qk_norm_rope_quant_cache(
        out_qkv,
        out_q,
        qs,
        out_kc,
        out_vc,
        slots,
        ks,
        vs,
        nq,
        nkv,
        nkv,
        EPS,
        qw,
        kw,
        cs,
        pos,
        write_bf16=write_bf16,
    )
    torch.xpu.synchronize()

    assert torch.equal(out_q, ref_q)
    for o_buf, r_buf in zip(out_backing, ref_backing):
        assert torch.equal(o_buf, r_buf)
    if write_bf16:
        assert torch.equal(out_qkv, ref_qkv)


@pytest.mark.parametrize("write_bf16", [False, True])
@torch.inference_mode()
def test_sdec_fused_qkc_xpu_graph(write_bf16: bool) -> None:
    dev = "xpu"
    num_tokens, nq, nkv = 16, 16, 1
    torch.manual_seed(21)
    qkv = (
        torch.randn(num_tokens, (nq + 2 * nkv) * HD, device=dev) * 2
    ).to(torch.bfloat16)
    pos = torch.randint(0, 2048, (num_tokens,), device=dev, dtype=torch.int64)
    qw = (1 + 0.1 * torch.randn(HD, device=dev)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(HD, device=dev)).to(torch.bfloat16)
    cs = torch.randn(2048, HD, device=dev, dtype=torch.bfloat16)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device=dev)[:num_tokens].to(
        torch.int64
    )
    slots[-1] = -1
    qs = torch.tensor([0.05], device=dev, dtype=torch.float32)
    ks = torch.tensor([0.37], device=dev, dtype=torch.float32)
    vs = torch.tensor([0.21], device=dev, dtype=torch.float32)

    out_q = torch.empty(num_tokens, nq * HD, device=dev, dtype=torch.uint8)
    out_kc, out_vc, out_backing = _make_caches("vllm", nkv, dev)

    sdec.fused_qk_norm_rope_quant_cache(
        qkv, out_q, qs, out_kc, out_vc, slots, ks, vs,
        nq, nkv, nkv, EPS, qw, kw, cs, pos, write_bf16=write_bf16,
    )
    torch.xpu.synchronize()

    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        sdec.fused_qk_norm_rope_quant_cache(
            qkv, out_q, qs, out_kc, out_vc, slots, ks, vs,
            nq, nkv, nkv, EPS, qw, kw, cs, pos, write_bf16=write_bf16,
        )

    for step in range(4):
        new_qkv = (torch.randn_like(qkv) * (step + 1)).to(torch.bfloat16)
        qkv.copy_(new_qkv)
        out_backing[0].zero_()
        g.replay()
        torch.xpu.synchronize()

        ref_qkv = new_qkv.clone()
        ref_q = torch.empty_like(out_q)
        ref_kc, ref_vc, ref_backing = _make_caches("vllm", nkv, dev)
        torch.ops._C.fused_qk_norm_rope(
            ref_qkv, nq, nkv, nkv, HD, EPS, qw, kw, cs, True, pos, -1
        )
        torch.ops._C.static_scaled_fp8_quant(
            ref_q.view(torch.float8_e4m3fn), ref_qkv[:, : nq * HD], qs, None
        )
        _, ref_k, ref_v = ref_qkv.split([nq * HD, nkv * HD, nkv * HD], dim=-1)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            ref_k.view(-1, nkv, HD),
            ref_v.view(-1, nkv, HD),
            ref_kc.view(torch.float8_e4m3fn),
            ref_vc.view(torch.float8_e4m3fn),
            slots,
            "fp8_e4m3",
            ks,
            vs,
        )
        assert torch.equal(out_q, ref_q)
        assert torch.equal(out_backing[0], ref_backing[0])
        if write_bf16:
            assert torch.equal(qkv, ref_qkv)


@torch.inference_mode()
def test_sdec_fused_qkc_invalid_inputs() -> None:
    dev = "xpu"
    n, nq, hk, hv = 4, 16, 1, 2
    qkv = torch.zeros(n, (nq + hk + hv) * HD, device=dev, dtype=torch.bfloat16)
    q_out = torch.zeros(n, nq * HD, device=dev, dtype=torch.uint8)
    kc, vc, _ = _make_caches("flash", hk, dev)
    w = torch.ones(HD, device=dev, dtype=torch.bfloat16)
    cs = torch.zeros(64, HD, device=dev, dtype=torch.bfloat16)
    idx = torch.arange(n, device=dev, dtype=torch.int64)
    s = torch.ones(1, device=dev, dtype=torch.float32)

    # num_heads_v != num_heads_k must be rejected
    with pytest.raises(RuntimeError, match="num_heads_v == num_heads_k"):
        sdec.fused_qk_norm_rope_quant_cache(
            qkv, q_out, s, kc, vc, idx, s, s, nq, hk, hv, EPS, w, w, cs, idx
        )

    # Bad qkv width must be rejected
    bad_qkv = torch.zeros(n, (nq + 2 * hk) * HD - 16, device=dev, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="bad qkv width"):
        sdec.fused_qk_norm_rope_quant_cache(
            bad_qkv, q_out, s, kc, vc, idx, s, s, nq, hk, hk, EPS, w, w, cs, idx
        )


# ---------------------------------------------------------------------------
# 2. sdec_mxfp4_o_proj & sdec_bf16_qkv_proj
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("scale_as_uint8", [False, True])
@torch.inference_mode()
def test_sdec_mxfp4_o_proj_accuracy_and_graph(
    m: int, scale_as_uint8: bool
) -> None:
    k, n = 2048, 4096
    torch.manual_seed(30 + m)
    w_q, w_s = _quant_mxfp4(
        torch.randn((n, k), dtype=torch.bfloat16, device="xpu") * 0.2
    )
    w_s_col = w_s.t().contiguous()
    a_q, a_s = _quant_mxfp4(
        torch.randn((m, k), dtype=torch.bfloat16, device="xpu") * 0.5
    )
    a_s_col = _make_col_major_scale(a_s)

    ref = torch.ops._xpu_C.fp4_gemm(
        a_q.view(torch.float4_e2m1fn_x2),
        w_q.view(torch.float4_e2m1fn_x2).t(),
        a_s,
        w_s_col,
        torch.bfloat16,
        None,
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device="xpu")
    a_s_in = a_s_col.view(torch.uint8) if scale_as_uint8 else a_s_col
    w_s_in = w_s_col.view(torch.uint8) if scale_as_uint8 else w_s_col
    sdec.mxfp4_o_proj(a_q, a_s_in, w_q, w_s_in, out)
    torch.xpu.synchronize()
    assert torch.equal(out, ref)

    if m == 16 and not scale_as_uint8:
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            sdec.mxfp4_o_proj(a_q, a_s_in, w_q, w_s_in, out)
        a_q2, a_s2 = _quant_mxfp4(
            torch.randn((m, k), dtype=torch.bfloat16, device="xpu") * 0.5
        )
        a_q.copy_(a_q2)
        a_s_col.copy_(_make_col_major_scale(a_s2))
        g.replay()
        torch.xpu.synchronize()
        ref2 = torch.ops._xpu_C.fp4_gemm(
            a_q.view(torch.float4_e2m1fn_x2),
            w_q.view(torch.float4_e2m1fn_x2).t(),
            a_s2,
            w_s_col,
            torch.bfloat16,
            None,
        )
        assert torch.equal(out, ref2)


@torch.inference_mode()
def test_sdec_mxfp4_o_proj_rejects_float32_scales() -> None:
    m, k, n = 4, 2048, 4096
    a_q = torch.zeros((m, k // 2), dtype=torch.uint8, device="xpu")
    w_q = torch.zeros((n, k // 2), dtype=torch.uint8, device="xpu")
    a_s_u8 = torch.ones((k // 32, m), dtype=torch.uint8, device="xpu")
    w_s_u8 = torch.ones((k // 32, n), dtype=torch.uint8, device="xpu")
    a_s_f32 = torch.ones((k // 32, m), dtype=torch.float32, device="xpu")
    w_s_f32 = torch.ones((k // 32, n), dtype=torch.float32, device="xpu")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="xpu")

    with pytest.raises(RuntimeError, match="a_scale"):
        sdec.mxfp4_o_proj(a_q, a_s_f32, w_q, w_s_u8, out)
    with pytest.raises(RuntimeError, match="b_scale"):
        sdec.mxfp4_o_proj(a_q, a_s_u8, w_q, w_s_f32, out)


@pytest.mark.parametrize("m", [1, 4, 16])
@torch.inference_mode()
def test_sdec_bf16_qkv_proj_accuracy_and_graph(m: int) -> None:
    k, n = 4096, 2304
    torch.manual_seed(40 + m)
    w_ab = (
        torch.randn((k, n), dtype=torch.bfloat16, device="xpu") * 0.05
    ).contiguous()
    a = torch.randn((m, k), dtype=torch.bfloat16, device="xpu") * 0.5
    out = torch.empty((m, n), dtype=torch.bfloat16, device="xpu")
    sdec.bf16_qkv_proj(a, w_ab, out)
    torch.xpu.synchronize()
    ref = F.linear(a, w_ab.t())
    rel_err = (out.float() - ref.float()).abs().max().item() / (
        ref.float().abs().max().item() + 1e-6
    )
    assert rel_err < 0.02

    if m == 16:
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            sdec.bf16_qkv_proj(a, w_ab, out)
        a.copy_(torch.randn((m, k), dtype=torch.bfloat16, device="xpu") * 0.5)
        g.replay()
        torch.xpu.synchronize()
        ref2 = F.linear(a, w_ab.t())
        rel_err2 = (out.float() - ref2.float()).abs().max().item() / (
            ref2.float().abs().max().item() + 1e-6
        )
        assert rel_err2 < 0.02


# ---------------------------------------------------------------------------
# 3. sdec_paged_decode_fp8_mxfp4
# ---------------------------------------------------------------------------
def _make_paged_decode_inputs(
    batch: int, hq: int, hkv: int, kv_len: int, block_size: int
):
    bps = (kv_len + block_size - 1) // block_size
    num_blocks = batch * bps + 4
    torch.manual_seed(50 + batch + kv_len)
    q = (
        torch.randn(batch, hq, HD, device="xpu", dtype=torch.bfloat16) * 0.5
    ).to(torch.float8_e4m3fn)
    kv_raw = (
        torch.randn(
            num_blocks, hkv, block_size, 2 * HD, device="xpu", dtype=torch.bfloat16
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    kc, vc = kv_raw.transpose(1, 2).split(HD, dim=-1)
    if hkv == 1:
        ks, vs = list(kc.stride()), list(vc.stride())
        ks[2] = vs[2] = HD
        kc = kc.as_strided(kc.shape, ks)
        vc = vc.as_strided(vc.shape, vs)
    bt = torch.arange(batch * bps, dtype=torch.int32, device="xpu").view(
        batch, bps
    )
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device="xpu")
    seq_k = torch.full((batch,), kv_len, dtype=torch.int32, device="xpu")
    qs = torch.tensor([0.85], dtype=torch.float32, device="xpu")
    ks_t = torch.tensor([0.75], dtype=torch.float32, device="xpu")
    vs_t = torch.tensor([0.90], dtype=torch.float32, device="xpu")
    return q, kc, vc, bt, cu_q, seq_k, qs, ks_t, vs_t, HD**-0.5


@pytest.mark.parametrize(
    "batch,hq,hkv,kv_len,bs",
    [(1, 16, 1, 128, 64), (1, 16, 1, 576, 64), (4, 16, 1, 512, 64), (8, 8, 1, 512, 64)],
)
@pytest.mark.parametrize("scale_col_major", [False, True])
@torch.inference_mode()
def test_sdec_paged_decode_fp8_mxfp4_accuracy_and_graph(
    batch: int, hq: int, hkv: int, kv_len: int, bs: int, scale_col_major: bool
) -> None:
    q, kc, vc, bt, cu_q, seq_k, qs, ks, vs, sm = _make_paged_decode_inputs(
        batch, hq, hkv, kv_len, bs
    )
    ref_bf16 = torch.empty((batch, hq, HD), dtype=torch.bfloat16, device="xpu")
    flash_attn_varlen_func(
        q=q,
        k=kc,
        v=vc,
        out=ref_bf16,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        seqused_k=seq_k,
        max_seqlen_k=kv_len,
        softmax_scale=sm,
        causal=True,
        window_size=[-1, -1],
        block_table=bt,
        softcap=0.0,
        fa_version=2,
        q_descale=qs.expand(batch, hkv),
        k_descale=ks.expand(batch, hkv),
        v_descale=vs.expand(batch, hkv),
        is_mix_batch=False,
    )
    ref_q, ref_s = _quant_mxfp4(ref_bf16.view(batch, hq * HD))

    out_q = torch.empty((batch, hq * 64), dtype=torch.uint8, device="xpu")
    if scale_col_major:
        pitch = ((batch + 3) // 4) * 4 if batch >= 4 else batch
        out_s = torch.zeros(
            (hq * 4, pitch), dtype=torch.float8_e8m0fnu, device="xpu"
        )
    else:
        out_s = torch.empty(
            (batch, hq * 4), dtype=torch.float8_e8m0fnu, device="xpu"
        )

    sdec.paged_decode_fp8_mxfp4(
        q, kc, vc, out_q, out_s, bt, cu_q, seq_k, kv_len, qs, ks, vs, sm,
        num_splits_kv=0, scale_col_major=scale_col_major,
    )
    torch.xpu.synchronize()

    assert _fp4_nibble_equal(out_q, ref_q)
    if scale_col_major:
        assert torch.equal(
            out_s[:, :batch].view(torch.uint8), ref_s.view(torch.uint8).t()
        )
    else:
        assert torch.equal(out_s.view(torch.uint8), ref_s.view(torch.uint8))

    if batch == 4 and hq == 16 and not scale_col_major:
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            sdec.paged_decode_fp8_mxfp4(
                q, kc, vc, out_q, out_s, bt, cu_q, seq_k, kv_len, qs, ks, vs, sm,
                num_splits_kv=0, scale_col_major=False,
            )
        q_new = (
            torch.randn(batch, hq, HD, device="xpu", dtype=torch.bfloat16) * 0.5
        ).to(torch.float8_e4m3fn)
        q.copy_(q_new)
        g.replay()
        torch.xpu.synchronize()
        flash_attn_varlen_func(
            q=q, k=kc, v=vc, out=ref_bf16, cu_seqlens_q=cu_q, max_seqlen_q=1,
            seqused_k=seq_k, max_seqlen_k=kv_len, softmax_scale=sm, causal=True,
            window_size=[-1, -1], block_table=bt, softcap=0.0, fa_version=2,
            q_descale=qs.expand(batch, hkv), k_descale=ks.expand(batch, hkv),
            v_descale=vs.expand(batch, hkv), is_mix_batch=False,
        )
        ref_q2, ref_s2 = _quant_mxfp4(ref_bf16.view(batch, hq * HD))
        assert _fp4_nibble_equal(out_q, ref_q2)
        assert torch.equal(out_s.view(torch.uint8), ref_s2.view(torch.uint8))


@torch.inference_mode()
def test_sdec_paged_decode_fp8_mxfp4_rejects_bad_metadata() -> None:
    batch, hq, hkv, kv_len, bs = 2, 16, 1, 128, 64
    q, kc, vc, bt, cu_q, seq_k, qs, ks, vs, sm = _make_paged_decode_inputs(
        batch, hq, hkv, kv_len, bs
    )
    out_q = torch.empty((batch, hq * 64), dtype=torch.uint8, device="xpu")
    out_s = torch.empty(
        (batch, hq * 4), dtype=torch.float8_e8m0fnu, device="xpu"
    )

    # int64 cu_seqlens_q / seqused_k / block_table must be rejected
    with pytest.raises(RuntimeError, match="cu_seqlens_q"):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, vc, out_q, out_s, bt, cu_q.to(torch.int64), seq_k,
            kv_len, qs, ks, vs, sm,
        )
    with pytest.raises(RuntimeError, match="seqused_k"):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, vc, out_q, out_s, bt, cu_q, seq_k.to(torch.int64),
            kv_len, qs, ks, vs, sm,
        )
    with pytest.raises(RuntimeError, match="block_table"):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, vc, out_q, out_s, bt.to(torch.int64), cu_q, seq_k,
            kv_len, qs, ks, vs, sm,
        )
    # Non-contiguous metadata must be rejected
    with pytest.raises(RuntimeError, match="cu_seqlens_q"):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, vc, out_q, out_s, bt,
            torch.arange(2 * (batch + 1), dtype=torch.int32, device="xpu")[::2],
            seq_k, kv_len, qs, ks, vs, sm,
        )
    # CPU metadata must be rejected
    with pytest.raises(RuntimeError, match="same XPU device"):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, vc, out_q, out_s, bt, cu_q.cpu(), seq_k,
            kv_len, qs, ks, vs, sm,
        )


# ---------------------------------------------------------------------------
# 4. sdec_remap_quant_mxfp4 & sdec_mxfp4_decode_gate_up_quant
# ---------------------------------------------------------------------------
def _ref_remap_quant_mxfp4(
    hidden: torch.Tensor, topk_ids: torch.Tensor, num_experts: int
):
    rows, hidden_size = hidden.shape
    topk = topk_ids.shape[1]
    scale_k = hidden_size // 32
    q_unperm, s_unperm = _quant_mxfp4(hidden)
    q_unperm_cpu = q_unperm.cpu()
    s_unperm_cpu = s_unperm.view(torch.uint8).cpu()
    ids_cpu = topk_ids.cpu().tolist()

    per_expert: list[list[tuple[int, int]]] = [[] for _ in range(num_experts)]
    for r in range(rows):
        for k in range(topk):
            e = int(ids_cpu[r][k])
            if e >= 0:
                per_expert[e].append((r, k))

    rpe = [len(per_expert[e]) for e in range(num_experts)]
    cum = [0]
    pad_cum = [0]
    for c in rpe:
        cum.append(cum[-1] + c)
        pad_cum.append(pad_cum[-1] + ((c + 3) & ~3))

    num_moe = rows * topk
    rq = torch.zeros((num_moe, hidden_size // 2), dtype=torch.uint8)
    rs = torch.zeros((pad_cum[-1], scale_k), dtype=torch.uint8)
    u2p = torch.full((rows, topk), -1, dtype=torch.int32)
    plan_entries: list[int] = []

    for e in range(num_experts):
        c = rpe[e]
        if c == 0:
            continue
        ld = (c + 3) & ~3
        plan_entries.extend([e, cum[e], pad_cum[e], c])
        base_s = pad_cum[e] * scale_k
        rs_flat = rs.view(-1)
        for local_r, (src_r, src_k) in enumerate(per_expert[e]):
            dest = cum[e] + local_r
            u2p[src_r, src_k] = dest
            rq[dest].copy_(q_unperm_cpu[src_r])
            for blk in range(scale_k):
                rs_flat[base_s + blk * ld + local_r] = s_unperm_cpu[src_r, blk]

    desc = torch.tensor([cum, pad_cum], dtype=torch.int32, device=hidden.device)
    return (
        rq.to(hidden.device),
        rs.to(hidden.device),
        torch.tensor(rpe, dtype=torch.int32, device=hidden.device),
        u2p.to(hidden.device),
        desc,
        torch.tensor(plan_entries, dtype=torch.int32, device=hidden.device),
        len(plan_entries) // 4,
    )


@pytest.mark.parametrize(
    "rows,hidden_size,topk,num_experts",
    [(1, 4096, 8, 128), (4, 4096, 8, 128), (16, 4096, 8, 128), (1, 31744, 1, 8)],
)
@torch.inference_mode()
def test_sdec_remap_quant_mxfp4_accuracy_and_graph(
    rows: int, hidden_size: int, topk: int, num_experts: int
) -> None:
    dev = "xpu"
    torch.manual_seed(60 + rows + hidden_size)
    hidden = torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=dev)
    topk_ids = torch.stack(
        [
            torch.randperm(num_experts, device=dev, dtype=torch.int32)[:topk]
            for _ in range(rows)
        ]
    ).contiguous()
    num_moe = rows * topk
    padded = sdec.mxfp_scale_padded_rows(num_moe, num_experts)

    rq_s = torch.empty(
        (num_moe, hidden_size // 2), dtype=torch.float4_e2m1fn_x2, device=dev
    )
    rs_s = torch.empty(
        (padded, hidden_size // 32), dtype=torch.float8_e8m0fnu, device=dev
    )
    rpe_s = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    u2p_s = torch.empty((rows, topk), dtype=torch.int32, device=dev)
    desc_s = torch.empty((2, num_experts + 1), dtype=torch.int32, device=dev)
    plan_s = torch.empty((4 * (num_experts + 1),), dtype=torch.int32, device=dev)

    sdec.remap_quant_mxfp4(
        hidden, rq_s, rs_s, None, rpe_s, u2p_s, topk_ids, num_experts,
        desc_s, plan_s,
    )
    torch.xpu.synchronize()
    rq_r, rs_r, rpe_r, u2p_r, desc_r, plan_r, act_cnt = _ref_remap_quant_mxfp4(
        hidden, topk_ids, num_experts
    )

    assert _fp4_nibble_equal(rq_s.view(torch.uint8), rq_r)
    assert torch.equal(rpe_s, rpe_r)
    assert torch.equal(u2p_s, u2p_r)
    assert torch.equal(desc_s, desc_r)
    pad_total = int(desc_r[1, -1].item())
    assert torch.equal(rs_s.view(torch.uint8)[:pad_total], rs_r)
    assert int(plan_s[4 * num_experts].item()) == act_cnt
    assert torch.equal(plan_s[: 4 * act_cnt], plan_r)

    if rows == 4 and hidden_size == 4096:
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            sdec.remap_quant_mxfp4(
                hidden, rq_s, rs_s, None, rpe_s, u2p_s, topk_ids, num_experts,
                desc_s, plan_s,
            )
        hidden.copy_(
            torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=dev)
        )
        g.replay()
        torch.xpu.synchronize()
        rq_r2, rs_r2, _, _, desc_r2, _, _ = _ref_remap_quant_mxfp4(
            hidden, topk_ids, num_experts
        )
        assert _fp4_nibble_equal(rq_s.view(torch.uint8), rq_r2)
        pad2 = int(desc_r2[1, -1].item())
        assert torch.equal(rs_s.view(torch.uint8)[:pad2], rs_r2)


@pytest.mark.parametrize("rows", [1, 4, 16])
@torch.inference_mode()
def test_sdec_mxfp4_decode_gate_up_quant_accuracy_and_graph(rows: int) -> None:
    dev = "xpu"
    e, topk, k, inter = 128, 8, 4096, 384
    torch.manual_seed(70 + rows)
    w13_raw = torch.randint(
        0, 256, (e, 2 * inter, k // 2), dtype=torch.uint8, device=dev
    ).view(torch.float4_e2m1fn_x2)
    w13 = prepack_xe3_grouped_gemm_weight(w13_raw, "mxfp4")
    w13_scales = (
        torch.randint(
            120, 134, (e, k // 32, 2 * inter), dtype=torch.uint8, device=dev
        )
        .view(torch.float8_e8m0fnu)
        .transpose(1, 2)
    )
    hidden = torch.randn((rows, k), dtype=torch.bfloat16, device=dev)
    topk_ids = torch.stack(
        [
            torch.randperm(e, device=dev, dtype=torch.int32)[:topk]
            for _ in range(rows)
        ]
    ).contiguous()
    num_moe = rows * topk
    padded = sdec.mxfp_scale_padded_rows(num_moe, e)

    rem_q = torch.empty(
        (num_moe, k // 2), dtype=torch.float4_e2m1fn_x2, device=dev
    )
    rem_s = torch.empty(
        (padded, k // 32), dtype=torch.float8_e8m0fnu, device=dev
    )
    rpe = torch.empty((e,), dtype=torch.int32, device=dev)
    u2p = torch.empty((rows, topk), dtype=torch.int32, device=dev)
    desc = torch.empty((2, e + 1), dtype=torch.int32, device=dev)
    plan_s = torch.empty((4 * (e + 1),), dtype=torch.int32, device=dev)
    plan_r = torch.empty_like(plan_s)

    sdec.remap_quant_mxfp4(
        hidden, rem_q, rem_s, None, rpe, u2p, topk_ids, e, desc, None
    )

    out_q = torch.empty(
        (num_moe, inter // 2), dtype=torch.float4_e2m1fn_x2, device=dev
    )
    out_s = torch.empty(
        (padded, inter // 32), dtype=torch.float8_e8m0fnu, device=dev
    )
    ok = sdec.mxfp4_decode_gate_up_quant(
        rem_q, rem_s, w13, w13_scales, out_q, out_s, rpe, inter, k, e,
        num_tokens=rows, b_prepacked=True, expert_plan=plan_s,
        expert_plan_ready=False,
    )
    assert ok

    gemm1_out = torch.empty(
        (num_moe, 2 * inter), dtype=torch.bfloat16, device=dev
    )
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        ptr_A=rem_q,
        ptr_A_scale=rem_s,
        ptr_B=w13,
        ptr_B_scale=w13_scales,
        ptr_bias=None,
        ptr_D=gemm1_out,
        rows_per_expert=rpe,
        N=2 * inter,
        K=k,
        num_experts=e,
        scheduler="default",
        num_tokens=rows,
        b_prepacked=True,
        expert_plan=plan_r,
        expert_plan_ready=False,
    )
    ref_q, ref_s = fused_act_quant_xpu("silu", gemm1_out, "mxfp4", desc, padded)
    torch.xpu.synchronize()

    assert _fp4_nibble_equal(out_q.view(torch.uint8), ref_q.view(torch.uint8))
    pad_total = int(desc[1, -1].item())
    assert torch.equal(
        out_s.view(torch.uint8)[:pad_total], ref_s.view(torch.uint8)[:pad_total]
    )
    act_cnt = int(plan_r[4 * e].item())
    assert int(plan_s[4 * e].item()) == act_cnt
    assert torch.equal(plan_s[: 4 * act_cnt], plan_r[: 4 * act_cnt])

    if rows == 4:
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            sdec.mxfp4_decode_gate_up_quant(
                rem_q, rem_s, w13, w13_scales, out_q, out_s, rpe, inter, k, e,
                num_tokens=rows, b_prepacked=True, expert_plan=plan_s,
                expert_plan_ready=False,
            )
        out_q.view(torch.uint8).zero_()
        g.replay()
        torch.xpu.synchronize()
        assert _fp4_nibble_equal(out_q.view(torch.uint8), ref_q.view(torch.uint8))


@torch.inference_mode()
def test_sdec_mxfp4_decode_gate_up_quant_rejects_unpadded_scale() -> None:
    dev = "xpu"
    e, k, inter, routed = 8, 512, 256, 8
    w13_raw = torch.zeros(
        (e, 2 * inter, k // 2), dtype=torch.uint8, device=dev
    ).view(torch.float4_e2m1fn_x2)
    w13 = prepack_xe3_grouped_gemm_weight(w13_raw, "mxfp4")
    w13_s = torch.ones(
        (e, 2 * inter, k // 32), dtype=torch.uint8, device=dev
    ).view(torch.float8_e8m0fnu)
    a_q = torch.zeros((routed, k // 2), dtype=torch.uint8, device=dev).view(
        torch.float4_e2m1fn_x2
    )
    a_s = torch.ones(
        (sdec.mxfp_scale_padded_rows(routed, e), k // 32),
        dtype=torch.uint8,
        device=dev,
    ).view(torch.float8_e8m0fnu)
    rpe = torch.ones((e,), dtype=torch.int32, device=dev)
    d_q = torch.empty((routed, inter // 2), dtype=torch.uint8, device=dev).view(
        torch.float4_e2m1fn_x2
    )
    # Unpadded [8, 8] scale buffer (needs 8 + 3*8 = 32 rows) must be rejected
    d_s_small = torch.empty(
        (routed, inter // 32), dtype=torch.uint8, device=dev
    ).view(torch.float8_e8m0fnu)

    with pytest.raises(RuntimeError, match="routed_rows \\+ 3 \\* num_experts"):
        sdec.mxfp4_decode_gate_up_quant(
            a_q, a_s, w13, w13_s, d_q, d_s_small, rpe, inter, k, e,
            num_tokens=routed, b_prepacked=True,
        )


# ---------------------------------------------------------------------------
# 5. sdec_ipc lifecycle + thread safety, and comm.py probes / workspace cache
# ---------------------------------------------------------------------------
@torch.inference_mode()
def test_sdec_ipc_lifecycle_and_concurrent_destroy() -> None:
    ops = sdec.namespace()
    h = int(ops.sdec_ipc_create(65536, 4096))
    info = list(ops.sdec_ipc_export(h))
    assert len(info) > 4
    assert int(ops.sdec_ipc_data_ptr(h, -1)) != 0
    assert int(ops.sdec_ipc_signal_ptr(h, -1)) != 0

    ops.sdec_ipc_destroy(h)
    ops.sdec_ipc_destroy(h)  # idempotent
    with pytest.raises(RuntimeError, match="invalid IPC handle"):
        ops.sdec_ipc_data_ptr(h, -1)

    # Concurrent access vs destroy smoke test (must never crash/UAF)
    for _ in range(16):
        hc = int(ops.sdec_ipc_create(4096, 4096))
        barrier = threading.Barrier(3)

        def reader() -> None:
            barrier.wait()
            for _ in range(20):
                try:
                    ops.sdec_ipc_data_ptr(hc, -1)
                    ops.sdec_ipc_signal_ptr(hc, -1)
                except RuntimeError:
                    break

        def destroyer() -> None:
            barrier.wait()
            ops.sdec_ipc_destroy(hc)

        t1 = threading.Thread(target=reader)
        t2 = threading.Thread(target=reader)
        t3 = threading.Thread(target=destroyer)
        for t in (t1, t2, t3):
            t.start()
        for t in (t1, t2, t3):
            t.join()


@torch.inference_mode()
def test_sdec_comm_probes_and_workspace_cache(monkeypatch) -> None:
    fake_group = SimpleNamespace(group_name="test_tp4")
    monkeypatch.setattr(sdec_comm.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(sdec_comm.dist, "get_world_size", lambda g=None: 4)

    # Issue #9: mirror native hidden-size (<=8192) and one-shot WG (<=256) limits
    assert sdec_comm.ar_rms_supported(
        torch.empty((3, 4096), dtype=torch.bfloat16, device="xpu"),
        group=fake_group,
    )
    assert sdec_comm.ar_rms_supported(
        torch.empty((16, 8192), dtype=torch.bfloat16, device="xpu"),
        group=fake_group,
    )
    assert not sdec_comm.ar_rms_supported(
        torch.empty((1, 16384), dtype=torch.bfloat16, device="xpu"),
        group=fake_group,
    )
    assert not sdec_comm.ar_rms_supported(
        torch.empty((257, 8), dtype=torch.bfloat16, device="xpu"),
        group=fake_group,
    )

    # Issue #10: validate topk_weights/row_map device and topk > 0
    res = torch.empty((4, 4096), dtype=torch.bfloat16, device="xpu")
    moe_out = torch.empty((32, 4096), dtype=torch.bfloat16, device="xpu")
    w_xpu = torch.ones((4, 8), dtype=torch.float32, device="xpu")
    rm_xpu = torch.zeros((4, 8), dtype=torch.int32, device="xpu")
    assert sdec_comm.moe_gather_ar_rms_supported(
        moe_out, w_xpu, rm_xpu, res, group=fake_group
    )
    assert not sdec_comm.moe_gather_ar_rms_supported(
        moe_out, w_xpu.cpu(), rm_xpu, res, group=fake_group
    )
    assert not sdec_comm.moe_gather_ar_rms_supported(
        moe_out, w_xpu, rm_xpu.cpu(), res, group=fake_group
    )
    assert not sdec_comm.moe_gather_ar_rms_supported(
        moe_out,
        torch.empty((4, 0), dtype=torch.float32, device="xpu"),
        torch.empty((4, 0), dtype=torch.int32, device="xpu"),
        res,
        group=fake_group,
    )

    # Issues #7 & #8: workspace cache key includes data_bytes and prewarm
    # covers all eligible one-shot row counts + two-shot multiples
    opened: list[int] = []
    saved_cache = dict(sdec_comm._WORKSPACES)
    sdec_comm._WORKSPACES.clear()
    try:
        def fake_open(cls, group=None, data_bytes=0):
            opened.append(int(data_bytes))
            return SimpleNamespace(capacity_bytes=int(data_bytes), close=lambda: None)

        monkeypatch.setattr(
            sdec_comm.SymmWorkspace, "open", classmethod(fake_open)
        )
        ws1 = sdec_comm.get_workspace(
            fake_group, op_name="ar_rms", rows=8, data_bytes=2 * 3 * 8 * 4096 * 2
        )
        ws2 = sdec_comm.get_workspace(
            fake_group, op_name="ar_rms", rows=8, data_bytes=2 * 3 * 8 * 8192 * 2
        )
        assert ws1 is not ws2
        assert ws1.capacity_bytes < ws2.capacity_bytes
        # Old allocation remains cached for captured graphs
        ws1_again = sdec_comm.get_workspace(
            fake_group, op_name="ar_rms", rows=8, data_bytes=2 * 3 * 8 * 4096 * 2
        )
        assert ws1_again is ws1

        sdec_comm._WORKSPACES.clear()
        sdec_comm.prewarm_workspaces(
            fake_group, max_rows=16, hidden_size=4096, elem_bytes=2
        )
        prewarmed_ar_rows = sorted(
            k[3] for k in sdec_comm._WORKSPACES if k[2] == "ar_rms"
        )
        assert prewarmed_ar_rows == [1, 2, 3, 4, 5, 6, 7, 8, 12, 16]
    finally:
        sdec_comm._WORKSPACES.clear()
        sdec_comm._WORKSPACES.update(saved_cache)


def test_sdec_rejects_cpu_and_bad_kv_layout():
    dev = "xpu"
    # mxfp4_o_proj rejects CPU tensor
    a_cpu = torch.zeros(4, 128, dtype=torch.uint8)
    a_s = torch.ones(8, 4, device=dev, dtype=torch.uint8)
    b = torch.zeros(64, 128, device=dev, dtype=torch.uint8)
    b_s = torch.ones(8, 64, device=dev, dtype=torch.uint8)
    out = torch.zeros(4, 64, device=dev, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        sdec.mxfp4_o_proj(a_cpu, a_s, b, b_s, out)

    # bf16_qkv_proj rejects CPU tensor
    with pytest.raises(RuntimeError):
        sdec.bf16_qkv_proj(
            torch.zeros(4, 128, dtype=torch.bfloat16),
            torch.zeros(128, 64, device=dev, dtype=torch.bfloat16),
            out,
        )

    # paged_decode_fp8_mxfp4 rejects mismatched KV shapes & empty scales
    q = torch.zeros(1, 16, HD, device=dev, dtype=torch.float8_e4m3fn)
    kc = torch.zeros(4, BLOCK_SIZE, 1, HD, device=dev, dtype=torch.float8_e4m3fn)
    vc_bad = torch.zeros(4, BLOCK_SIZE, 2, HD, device=dev, dtype=torch.float8_e4m3fn)
    out_q = torch.zeros(1, 16 * 64, device=dev, dtype=torch.uint8)
    out_s = torch.zeros(1, 16 * 4, device=dev, dtype=torch.uint8)
    bt = torch.zeros(1, 4, device=dev, dtype=torch.int32)
    cu_q = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    seq_k = torch.tensor([16], device=dev, dtype=torch.int32)
    one = torch.ones(1, device=dev, dtype=torch.float32)
    empty_s = torch.empty(0, device=dev, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, vc_bad, out_q, out_s, bt, cu_q, seq_k, 16, one, one, one, 1.0
        )
    with pytest.raises(RuntimeError):
        sdec.paged_decode_fp8_mxfp4(
            q, kc, kc, out_q, out_s, bt, cu_q, seq_k, 16, empty_s, one, one, 1.0
        )
