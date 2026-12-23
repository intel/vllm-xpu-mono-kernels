# SPDX-License-Identifier: Apache-2.0
"""Torch reference of the Qwen3-235B MXFP4 TP4 mono decode layer and helpers
to build one rank's layer in the layouts vLLM keeps after loading."""

import math
from dataclasses import dataclass

import torch

HID, NQ, HD, NE, TOPK, INTER = 4096, 16, 128, 128, 8, 384
QKV_N, ATT, W13N = NQ * HD + 2 * HD, NQ * HD, 2 * INTER
EPS = 1e-6
BS = 64
MAX_POS = 65536
THETA = 5.0e6

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


# ---------------------------------------------------------------------------
# number formats
def fp8_codes(x: torch.Tensor, scale: float) -> torch.Tensor:
    """e4m3fn codes (uint8) of x / scale, saturating (as the cache / q quant)."""
    y = (x.float() * (1.0 / scale)).clamp(-448.0, 448.0)
    return y.to(torch.float8_e4m3fn).view(torch.uint8)


def fp8_vals(codes: torch.Tensor) -> torch.Tensor:
    return codes.view(torch.float8_e4m3fn).float()


def e2m1_codes(s: torch.Tensor) -> torch.Tensor:
    """RNE e2m1 of the bf16-rounded value (vllm::mxfp4::float_to_fp4_e2m1)."""
    b = torch.tensor([
        0.25 + 2**-10, 0.75 - 2**-9, 1.25 + 2**-8, 1.75 - 2**-8, 2.5 + 2**-7,
        3.5 - 2**-7, 5.0 + 2**-6
    ],
                     device=s.device)
    a = s.abs()
    code = ((a > b[0]).int() + (a >= b[1]).int() + (a > b[2]).int() +
            (a >= b[3]).int() + (a > b[4]).int() + (a >= b[5]).int() +
            (a > b[6]).int())
    return code + (s < 0).int() * 8


def e2m1_vals(codes: torch.Tensor) -> torch.Tensor:
    v = E2M1.to(codes.device)[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -v, v)


def mx_qdq(x: torch.Tensor) -> torch.Tensor:
    """MXFP4 quantize-dequantize along the last dim in groups of 32
    (per_token_group_quant_mxfp4: pow2-ceil scale of absmax / 6)."""
    shp = x.shape
    g = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    amax = g.abs().amax(-1, keepdim=True)
    s = torch.clamp(amax / 6.0, min=1e-10)
    m, e = torch.frexp(s)  # s = m * 2^e, m in [0.5, 1)
    ys = torch.ldexp(torch.ones_like(s), torch.where(m == 0.5, e - 1, e))
    q = torch.clamp(g / ys, -6.0, 6.0)
    return (e2m1_vals(e2m1_codes(q)) * ys).reshape(shp)


def mx_dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[N, K/2] uint8 (low nibble first) + [N, K/32] e8m0 -> [N, K] float."""
    lo = (packed & 0xF).int()
    hi = (packed >> 4).int()
    codes = torch.stack([lo, hi], -1).reshape(packed.shape[0], -1)
    v = e2m1_vals(codes)
    sc = torch.ldexp(torch.ones_like(scales, dtype=torch.float),
                     scales.int() - 127)
    return (v.reshape(v.shape[0], -1, 32) * sc[..., None]).reshape(v.shape)


def prepack_mxfp4(w: torch.Tensor) -> torch.Tensor:
    """prepack_xe3_grouped_gemm_weight(w, "mxfp4") with atom group 1:
    [E, N, K/2] -> dwords [E][K/64][N/16][1][8][16], same shape and dtype."""
    e, n, kh = w.shape
    k = 2 * kh
    d = w.contiguous().view(torch.int32)
    p = d.view(e, n // 16, 16, k // 64, 1, 8).permute(0, 3, 1, 4, 5,
                                                      2).contiguous()
    return p.view(torch.uint8).view(w.shape)


def n_major(s: torch.Tensor) -> torch.Tensor:
    return s.transpose(-1, -2).contiguous().transpose(-1, -2)


def cos_sin_cache(device) -> torch.Tensor:
    inv = 1.0 / (THETA**(torch.arange(0, HD, 2, dtype=torch.float) / HD))
    f = torch.outer(torch.arange(MAX_POS, dtype=torch.float), inv)
    return torch.cat([f.cos(), f.sin()], -1).to(torch.bfloat16).to(device)


# ---------------------------------------------------------------------------
@dataclass
class Rank:
    """One rank's layer weights (raw, for the reference) and the tensors the
    op takes (vLLM layouts)."""
    in_w: torch.Tensor
    post_w: torch.Tensor
    qkv_w: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    cs: torch.Tensor
    kv: torch.Tensor  # [blocks, 1, BS, 256] uint8
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    o_w: torch.Tensor  # [4096, 1024] uint8
    o_s: torch.Tensor  # [4096, 64] uint8
    router: torch.Tensor
    w13: torch.Tensor  # [E, 768, 2048] uint8 (unpacked)
    w13_s: torch.Tensor  # [E, 768, 128] uint8
    w2: torch.Tensor  # [E, 4096, 192]
    w2_s: torch.Tensor  # [E, 4096, 12]
    w13_p: torch.Tensor = None
    w2_p: torch.Tensor = None
    o_s_kn: torch.Tensor = None
    w13_sn: torch.Tensor = None
    w2_sn: torch.Tensor = None

    def op_tensors(self, kv_layout: str = "bhnc"):
        """The op keeps raw pointers: every converted tensor is kept on self
        (a temporary would be freed, and its memory reused, after the call)."""
        kv = self.kv if kv_layout == "bhnc" else self.kv.transpose(1, 2)
        if self.w13_p is None:
            self.w13_p = prepack_mxfp4(self.w13)
            self.w2_p = prepack_mxfp4(self.w2)
            self.o_s_kn = self.o_s.t().contiguous()
            self.w13_sn = n_major(self.w13_s)
            self.w2_sn = n_major(self.w2_s)
        return [
            self.in_w, self.post_w, self.qkv_w, self.q_norm, self.k_norm,
            self.cs, kv, self.q_scale, self.k_scale, self.v_scale,
            self.o_w.t(), self.o_s_kn, self.router, self.w13_p, self.w13_sn,
            self.w2_p, self.w2_sn
        ]


def make_rank(seed: int, blocks: int, device, shared=None) -> Rank:
    """Random weights of one rank. `shared`: the replicated tensors (norms,
    router, rope table) of rank 0, which every rank holds the same."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape, s=1.0):
        return (torch.randn(*shape, generator=g) * s)

    def ri(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=g)

    if shared is None:
        shared = dict(
            in_w=(1.0 + rn(HID, s=0.1)).to(torch.bfloat16).to(device),
            post_w=(1.0 + rn(HID, s=0.1)).to(torch.bfloat16).to(device),
            router=rn(NE, HID, s=0.02).to(torch.bfloat16).to(device),
            cs=cos_sin_cache(device))
    kvf = rn(blocks, 1, BS, 2 * HD, s=1.0)
    k_scale, v_scale = 0.02, 0.015
    kv = torch.cat([
        fp8_codes(kvf[..., :HD], k_scale * 30),
        fp8_codes(kvf[..., HD:], v_scale * 30)
    ], -1)  # values within the fp8 range
    return Rank(
        in_w=shared["in_w"],
        post_w=shared["post_w"],
        qkv_w=rn(QKV_N, HID, s=0.02).to(torch.bfloat16).to(device),
        q_norm=(1.0 + rn(HD, s=0.1)).to(torch.bfloat16).to(device),
        k_norm=(1.0 + rn(HD, s=0.1)).to(torch.bfloat16).to(device),
        cs=shared["cs"],
        kv=kv.to(device),
        q_scale=torch.tensor([0.01], device=device),
        k_scale=torch.tensor([k_scale], device=device),
        v_scale=torch.tensor([v_scale], device=device),
        o_w=ri(0, 256, HID, ATT // 2).to(torch.uint8).to(device),
        o_s=ri(118, 122, HID, ATT // 32).to(torch.uint8).to(device),
        router=shared["router"],
        w13=ri(0, 256, NE, W13N, HID // 2).to(torch.uint8).to(device),
        w13_s=ri(118, 122, NE, W13N, HID // 32).to(torch.uint8).to(device),
        w2=ri(0, 256, NE, HID, INTER // 2).to(torch.uint8).to(device),
        w2_s=ri(119, 123, NE, HID, INTER // 32).to(torch.uint8).to(device),
    ), shared


@dataclass
class Step:
    hidden: torch.Tensor
    residual: torch.Tensor
    positions: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor


def make_step(seed: int, ctx: list, blocks: int, device,
              max_blocks_per_row: int = 160) -> Step:
    """One decode step of len(ctx) rows; ctx[m] cached tokens (< 0: padding
    row: seq_len 0, slot -1). Block tables are random disjoint blocks."""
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
        bt[m, :nb] = perm[used:used + nb].int()
        used += nb
        seq.append(c + 1)
        pos.append(c)
        slot.append(int(bt[m, c // BS]) * BS + c % BS)
    assert used <= blocks
    h = (torch.randn(r, HID, generator=g)).to(torch.bfloat16)
    res = (torch.randn(r, HID, generator=g)).to(torch.bfloat16)
    return Step(h.to(device), res.to(device),
                torch.tensor(pos, dtype=torch.int64, device=device),
                bt.to(device),
                torch.tensor(seq, dtype=torch.int32, device=device),
                torch.tensor(slot, dtype=torch.int64, device=device))


# ---------------------------------------------------------------------------
# reference
def rms(x, w):
    rs = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return bf(x * rs * w.float())


def norm_rope(x, w, cs, pos):
    """x [..., 128] (bf16 values), per-head RMSNorm + NeoX RoPE, one bf16
    rounding at the end (fused_qk_norm_rope)."""
    rs = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    y = x * rs * w.float()
    c = cs[pos, :HD // 2].float()
    s = cs[pos, HD // 2:].float()
    y1, y2 = y[..., :HD // 2], y[..., HD // 2:]
    return bf(torch.cat([y1 * c - y2 * s, y2 * c + y1 * s], -1))


def ref_attention_partial(rk: Rank, st: Step, m: int, res: torch.Tensor):
    """(o_proj output of row m, bf16 [4096], new K / V fp8 codes) of a rank."""
    xn = rms(res[m:m + 1], rk.in_w)
    qkv = bf(xn @ rk.qkv_w.float().t())[0]
    pos = int(st.positions[m])
    qs, ks, vs = (float(rk.q_scale), float(rk.k_scale), float(rk.v_scale))
    q = norm_rope(qkv[:ATT].view(NQ, HD), rk.q_norm, rk.cs, pos)
    k = norm_rope(qkv[ATT:ATT + HD], rk.k_norm, rk.cs, pos)
    v = qkv[ATT + HD:]
    q8 = fp8_vals(fp8_codes(q, qs))
    kc, vc = fp8_codes(k, ks), fp8_codes(v, vs)
    seq = int(st.seq_lens[m])
    L = max(seq - 1, 0)
    if L:
        tok = torch.arange(L, device=res.device)
        blk = st.block_table[m, tok // BS].long()
        rows = rk.kv[blk, 0, tok % BS]  # [L, 256]
        K8 = torch.cat([fp8_vals(rows[:, :HD]), fp8_vals(kc)[None]], 0)
        V8 = torch.cat([fp8_vals(rows[:, HD:]), fp8_vals(vc)[None]], 0)
    else:
        K8, V8 = fp8_vals(kc)[None], fp8_vals(vc)[None]
    s = (q8 @ K8.t()) * (qs * ks / math.sqrt(HD))
    p = torch.softmax(s, -1)
    att = bf((p @ V8) * vs).reshape(ATT)
    wo = mx_dequant(rk.o_w, rk.o_s)
    o = bf(mx_qdq(att[None]) @ wo.t())[0]
    return o, kc, vc


def ref_moe_partial(rk: Rank, x2q: torch.Tensor, ids, wts):
    """MoE output (bf16 [4096]) of one row on one rank."""
    out = torch.zeros(HID, device=x2q.device)
    for e, w in zip(ids, wts):
        w13 = mx_dequant(rk.w13[e], rk.w13_s[e])  # [768, 4096]
        gu = bf(x2q @ w13.t())
        gate, up = gu[:INTER], gu[INTER:]
        act = bf(bf(gate / (1 + torch.exp(-gate))) * up)
        hq = mx_qdq(act[None])[0]
        w2 = mx_dequant(rk.w2[e], rk.w2_s[e])  # [4096, 384]
        y = bf(hq @ w2.t())
        out += y * w
    return bf(out)


def reference(ranks: list, st: Step, res_out_given=None):
    """(hid_out, res_out, new K / V codes of every rank) for TP = len(ranks).
    The all-reduces add the ranks' bf16 partials in rank order (fp32).

    res_out_given: run the MoE half from this residual (the kernel's) instead
    of the reference's own: the MXFP4 requantization of x2 turns the tiny
    attention differences (bf16 P in the kernel) into whole quantization
    steps, so the halves are checked separately."""
    r = st.hidden.shape[0]
    res = bf(st.hidden.float() + st.residual.float())
    hid_out = torch.zeros(r, HID, device=res.device)
    res_out = torch.zeros(r, HID, device=res.device)
    kv_new = [[None] * r for _ in ranks]
    for m in range(r):
        o = torch.zeros(HID, device=res.device)
        for i, rk in enumerate(ranks):
            oi, kc, vc = ref_attention_partial(rk, st, m, res)
            o += oi
            kv_new[i][m] = (kc, vc)
        r2 = bf(bf(o) + res[m])
        res_out[m] = r2
        if res_out_given is not None:
            r2 = res_out_given[m].float()
        rk0 = ranks[0]
        rs2 = torch.rsqrt(r2.pow(2).mean() + EPS)
        x2 = bf(r2 * rs2 * rk0.post_w.float())
        logits = bf(((r2 * rk0.post_w.float()) @ rk0.router.float().t()) *
                    rs2)
        order = torch.sort(-logits, stable=True).indices[:TOPK]
        sel = logits[order]
        e = torch.exp(sel - sel[0])
        wts = (e / e.sum()).tolist()
        x2q = mx_qdq(x2[None])[0]
        y = torch.zeros(HID, device=res.device)
        for rk in ranks:
            y += ref_moe_partial(rk, x2q, order.tolist(), wts)
        hid_out[m] = bf(y)
    return hid_out, res_out, kv_new


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))
