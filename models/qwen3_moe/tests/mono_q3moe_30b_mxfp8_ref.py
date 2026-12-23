# SPDX-License-Identifier: Apache-2.0
"""Torch reference for the Qwen3-30B-A3B MXFP8 TP1 mono decode layer (CRI)."""

import math
from dataclasses import dataclass

import torch

HID, NQ, NKV, HD, NE, TOPK, INTER = 2048, 32, 4, 128, 128, 8, 768
GQA = NQ // NKV
K_ROW = NQ * HD
V_ROW = K_ROW + NKV * HD
QKV_N = V_ROW + NKV * HD  # 5120
ATT = NQ * HD             # 4096
W13N = 2 * INTER          # 1536
EPS = 1e-6
BS = 64
MAX_POS = 65536
THETA = 5.0e6
FP8_MAX = 448.0
FP8_MIN_SCALE = 1.0 / (448.0 * 512.0)


def bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def fp8_codes(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = (x.float() * (1.0 / scale)).clamp(-FP8_MAX, FP8_MAX)
    return y.to(torch.float8_e4m3fn).view(torch.uint8)


def fp8_vals(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(torch.float8_e4m3fn).float()


def mx_qdq_fp8(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 quantize-dequantize along the last dim in groups of 32."""
    shp = x.shape
    g = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    s = (amax / FP8_MAX).clamp(min=FP8_MIN_SCALE)
    m, e = torch.frexp(s)
    ys = torch.ldexp(torch.ones_like(s), torch.where(m == 0.5, e - 1, e))
    q = (g / ys).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return (q * ys).reshape(shp)


def mx_dequant_fp8(w_fp8: torch.Tensor, scales_e8m0: torch.Tensor) -> torch.Tensor:
    """[N, K] e4m3fn + [N, K/32] uint8 e8m0 -> [N, K] float."""
    v = w_fp8.view(torch.float8_e4m3fn).float()
    sc = torch.ldexp(
        torch.ones_like(scales_e8m0, dtype=torch.float),
        scales_e8m0.view(torch.uint8).int() - 127,
    )
    return (v.reshape(v.shape[0], -1, 32) * sc[..., None]).reshape(v.shape)


def prepack_mxfp8(w_nk: torch.Tensor) -> torch.Tensor:
    """Matches prepack_xe3_grouped_gemm_weight(..., 'mxfp8') with group=2, pack=4:
    input [E, N, K] -> transpose to [E, K, N] -> prepack -> [E, K, N] contiguous."""
    e, n, k = w_nk.shape
    kn = w_nk.transpose(1, 2).contiguous().view(torch.uint8)
    packed = (
        kn.view(e, k // 64, 2, 8, 4, n // 16, 16)
        .permute(0, 1, 5, 2, 3, 6, 4)
        .contiguous()
        .view(e, k, n)
        .view(torch.float8_e4m3fn)
    )
    return packed


def n_major(s: torch.Tensor) -> torch.Tensor:
    return s.transpose(-1, -2).contiguous().transpose(-1, -2)


def cos_sin_cache(device) -> torch.Tensor:
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float) / HD))
    f = torch.outer(torch.arange(MAX_POS, dtype=torch.float), inv)
    return torch.cat([f.cos(), f.sin()], -1).to(torch.bfloat16).to(device)


@dataclass
class LayerData:
    in_w: torch.Tensor
    post_w: torch.Tensor
    qkv_w: torch.Tensor      # [5120, 2048] e4m3fn
    qkv_s: torch.Tensor      # [5120, 64] uint8 e8m0
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    cs: torch.Tensor
    kv: torch.Tensor         # [blocks, 4, BS, 256] uint8 (BHNC base storage)
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    o_w: torch.Tensor        # [2048, 4096] e4m3fn
    o_s: torch.Tensor        # [2048, 128] uint8 e8m0
    router: torch.Tensor     # [128, 2048] bf16
    w13: torch.Tensor        # [128, 1536, 2048] e4m3fn (unpacked [E, N, K])
    w13_s: torch.Tensor      # [128, 1536, 64] uint8 e8m0
    w2: torch.Tensor         # [128, 2048, 768] e4m3fn (unpacked [E, N, K])
    w2_s: torch.Tensor       # [128, 2048, 24] uint8 e8m0
    w13_p: torch.Tensor = None
    w2_p: torch.Tensor = None
    qkv_sn: torch.Tensor = None
    o_sn: torch.Tensor = None
    w13_sn: torch.Tensor = None
    w2_sn: torch.Tensor = None
    kv_lbnhc: torch.Tensor = None

    def kv_view(self, layout: str = "lbnhc") -> torch.Tensor:
        if layout == "bhnc":
            return self.kv
        if layout == "bnhc":
            # [blocks, BS, 4, 256] contiguous
            if self.kv_lbnhc is None:
                self.kv_lbnhc = self.kv.permute(0, 2, 1, 3).contiguous()
            return self.kv_lbnhc
        if layout == "lbnhc":
            # vLLM LBNHC view: shape [blocks, 4, BS, 256] stride (4*BS*256, 256, 1024, 1)
            if self.kv_lbnhc is None:
                self.kv_lbnhc = self.kv.permute(0, 2, 1, 3).contiguous()
            return self.kv_lbnhc.transpose(1, 2)
        raise ValueError(layout)

    def sync_kv_from_bhnc(self):
        if self.kv_lbnhc is not None:
            self.kv_lbnhc.copy_(self.kv.permute(0, 2, 1, 3))

    def op_tensors(self, kv_layout: str = "lbnhc"):
        if self.w13_p is None:
            self.w13_p = prepack_mxfp8(self.w13)
            self.w2_p = prepack_mxfp8(self.w2)
            self.qkv_sn = n_major(self.qkv_s).view(torch.float8_e8m0fnu)
            self.o_sn = n_major(self.o_s).view(torch.float8_e8m0fnu)
            self.w13_sn = n_major(self.w13_s).view(torch.float8_e8m0fnu)
            self.w2_sn = n_major(self.w2_s).view(torch.float8_e8m0fnu)
        return [
            self.in_w,
            self.post_w,
            self.qkv_w,
            self.qkv_sn,
            self.q_norm,
            self.k_norm,
            self.cs,
            self.kv_view(kv_layout),
            self.q_scale,
            self.k_scale,
            self.v_scale,
            self.o_w,
            self.o_sn,
            self.router,
            self.w13_p,
            self.w13_sn,
            self.w2_p,
            self.w2_sn,
        ]


def make_layer(seed: int, blocks: int, device) -> LayerData:
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape, s=1.0):
        return torch.randn(*shape, generator=g) * s

    def ri(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=g)

    def rand_fp8(*shape):
        return (rn(*shape, s=2.0).clamp(-30.0, 30.0)).to(torch.float8_e4m3fn)

    kvf = rn(blocks, NKV, BS, 2 * HD, s=1.0)
    k_scale, v_scale = 0.02, 0.015
    kv = torch.cat(
        [
            fp8_codes(kvf[..., :HD], k_scale * 30),
            fp8_codes(kvf[..., HD:], v_scale * 30),
        ],
        -1,
    )
    return LayerData(
        in_w=(1.0 + rn(HID, s=0.1)).to(torch.bfloat16).to(device),
        post_w=(1.0 + rn(HID, s=0.1)).to(torch.bfloat16).to(device),
        qkv_w=rand_fp8(QKV_N, HID).to(device),
        qkv_s=ri(118, 122, QKV_N, HID // 32).to(torch.uint8).to(device),
        q_norm=(1.0 + rn(HD, s=0.1)).to(torch.bfloat16).to(device),
        k_norm=(1.0 + rn(HD, s=0.1)).to(torch.bfloat16).to(device),
        cs=cos_sin_cache(device),
        kv=kv.to(device),
        q_scale=torch.tensor([0.02], device=device),
        k_scale=torch.tensor([k_scale], device=device),
        v_scale=torch.tensor([v_scale], device=device),
        o_w=rand_fp8(HID, ATT).to(device),
        o_s=ri(118, 122, HID, ATT // 32).to(torch.uint8).to(device),
        router=rn(NE, HID, s=0.02).to(torch.bfloat16).to(device),
        w13=rand_fp8(NE, W13N, HID).to(device),
        w13_s=ri(118, 122, NE, W13N, HID // 32).to(torch.uint8).to(device),
        w2=rand_fp8(NE, HID, INTER).to(device),
        w2_s=ri(118, 122, NE, HID, INTER // 32).to(torch.uint8).to(device),
    )


@dataclass
class Step:
    hidden: torch.Tensor
    residual: torch.Tensor
    positions: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor


def make_step(seed: int, ctx: list, blocks: int, device, max_blocks_per_row: int = 160) -> Step:
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = len(ctx)
    perm = torch.randperm(blocks, generator=g)
    bt = torch.zeros(r, max_blocks_per_row, dtype=torch.int32)
    seq, pos, slot = [], [], []
    used = 0
    for m, c in enumerate(ctx):
        if c < 0:
            seq.append(0)
            pos.append(0)
            slot.append(-1)
            continue
        nb = (c + 1 + BS - 1) // BS
        bt[m, :nb] = perm[used : used + nb].int()
        used += nb
        seq.append(c + 1)
        pos.append(c)
        slot.append(int(bt[m, c // BS]) * BS + c % BS)
    assert used <= blocks
    h = torch.randn(r, HID, generator=g).to(torch.bfloat16)
    res = torch.randn(r, HID, generator=g).to(torch.bfloat16)
    return Step(
        h.to(device),
        res.to(device),
        torch.tensor(pos, dtype=torch.int64, device=device),
        bt.to(device),
        torch.tensor(seq, dtype=torch.int32, device=device),
        torch.tensor(slot, dtype=torch.int64, device=device),
    )


def rms(x, w):
    rs = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return bf(x * rs * w.float())


def norm_rope(x, w, cs, pos):
    rs = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    y = x * rs * w.float()
    c = cs[pos, : HD // 2].float()
    s = cs[pos, HD // 2 :].float()
    y1, y2 = y[..., : HD // 2], y[..., HD // 2 :]
    return bf(torch.cat([y1 * c - y2 * s, y2 * c + y1 * s], -1))


def reference(ld: LayerData, st: Step, res_out_given=None):
    rows = st.hidden.shape[0]
    device = st.hidden.device
    res1 = bf(st.hidden.float() + st.residual.float())
    x = rms(res1, ld.in_w)
    xq = mx_qdq_fp8(x)
    qkv_wf = mx_dequant_fp8(ld.qkv_w, ld.qkv_s)
    qkv = bf(xq @ qkv_wf.t())

    qs = float(ld.q_scale.item())
    ks = float(ld.k_scale.item())
    vs = float(ld.v_scale.item())
    ao = torch.zeros(rows, ATT, device=device)
    kv_new = []
    for m in range(rows):
        sl = int(st.seq_lens[m])
        if sl <= 0:
            kv_new.append(None)
            continue
        lc = sl - 1
        pos = int(st.positions[m])
        qm = qkv[m, :K_ROW].view(NQ, HD)
        km = qkv[m, K_ROW:V_ROW].view(NKV, HD)
        vm = qkv[m, V_ROW:QKV_N].view(NKV, HD)
        qn = norm_rope(qm, ld.q_norm, ld.cs, pos)
        kn = norm_rope(km, ld.k_norm, ld.cs, pos)
        qc = fp8_codes(qn, qs)
        kc = fp8_codes(kn, ks)
        vc = fp8_codes(vm, vs)
        kv_new.append((kc, vc))

        qv = fp8_vals(qc)  # [32, 128]
        # Gather cached tokens from BHNC base storage
        nb = (lc + BS - 1) // BS
        if lc > 0:
            blks = st.block_table[m, :nb].long()
            raw = ld.kv[blks]  # [nb, 4, BS, 256]
            raw = raw.permute(1, 0, 2, 3).reshape(NKV, nb * BS, 2 * HD)[:, :lc, :]
            k_all = torch.cat([raw[:, :, :HD], kc[:, None, :]], dim=1)
            v_all = torch.cat([raw[:, :, HD:], vc[:, None, :]], dim=1)
        else:
            k_all = kc[:, None, :]
            v_all = vc[:, None, :]

        kv_f = fp8_vals(k_all)  # [4, sl, 128]
        vv_f = fp8_vals(v_all)  # [4, sl, 128]
        out_heads = []
        for kh in range(NKV):
            qh = qv[kh * GQA : (kh + 1) * GQA]  # [8, 128]
            scores = (qh @ kv_f[kh].t()) * (qs * ks / math.sqrt(HD))
            p = torch.softmax(scores, dim=-1)
            p_fp8 = p.to(torch.float8_e4m3fn).float()
            oh = (p_fp8 @ vv_f[kh]) * vs  # [8, 128]
            out_heads.append(bf(oh))
        ao[m] = torch.cat(out_heads, dim=0).reshape(ATT)

    ao_q = mx_qdq_fp8(ao)
    o_wf = mx_dequant_fp8(ld.o_w, ld.o_s)
    o_out = bf(ao_q @ o_wf.t())
    res_out = bf(o_out + res1) if res_out_given is None else res_out_given.float()

    x2 = rms(res_out, ld.post_w)
    logits = bf(x2 @ ld.router.float().t())
    topv, topi = torch.topk(logits, TOPK, dim=-1)
    topw = torch.softmax(topv.float(), dim=-1)

    x2_q = mx_qdq_fp8(x2)
    hid_out = torch.zeros(rows, HID, device=device)
    for m in range(rows):
        if int(st.seq_lens[m]) <= 0:
            continue
        acc = torch.zeros(HID, device=device)
        for k in range(TOPK):
            e = int(topi[m, k])
            w13f = mx_dequant_fp8(ld.w13[e], ld.w13_s[e])
            g13 = bf(x2_q[m] @ w13f.t())
            gate, up = g13[:INTER], g13[INTER:]
            act = bf(bf(gate * torch.sigmoid(gate)) * up)
            act_q = mx_qdq_fp8(act)
            w2f = mx_dequant_fp8(ld.w2[e], ld.w2_s[e])
            y2 = bf(act_q @ w2f.t())
            acc += topw[m, k] * y2
        hid_out[m] = bf(acc)
    return hid_out.to(torch.bfloat16), res_out.to(torch.bfloat16), kv_new


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(1, -1), b.float().reshape(1, -1)
        ).item()
    )
