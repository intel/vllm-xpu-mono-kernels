# SPDX-License-Identifier: Apache-2.0
"""``ModelRuntime`` of Qwen3-235B-A22B MXFP4 on CRI (TP4): vLLM's
Qwen3MoeDecoderLayer -> one mono_q3moe kernel per layer.

Weights and KV caches are used in place (no copies). Stage-2 refusal validates
dtypes and Xe3 weight prepacking; Stage-3 refusal validates every tensor's
shape/stride inside ``mono_q3moe_register_layer``.
"""

from typing import Any

import torch
from torch import nn

from vllm.forward_context import get_forward_context

from . import ops


def _kv(attn) -> torch.Tensor:
    kv = attn.kv_cache
    kv = kv[0] if isinstance(kv, (list, tuple)) else kv
    # In vLLM, fp8_e4m3 KV caches are allocated as raw uint8 bytes.
    if isinstance(kv, torch.Tensor) and kv.dtype == torch.uint8:
        kv = kv.view(torch.float8_e4m3fn)
    return kv



def _is_xe3_prepacked(experts: Any, w13: torch.Tensor) -> bool:
    if getattr(w13, "xpu_b_prepacked", False):
        return True
    for holder in (experts, getattr(experts, "routed_experts", None)):
        qm = getattr(holder, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None)
        fe = getattr(mk, "fused_experts", None)
        impl = getattr(fe, "fused_moe_impl", None)
        if impl is not None and getattr(impl, "b_prepacked", False):
            impl_w13 = getattr(impl, "w13", None)
            if impl_w13 is None or impl_w13.data_ptr() == w13.data_ptr():
                return True
    return False

class Layer:
    def __init__(self, layer: nn.Module, kid: int, runtime: "Runtime"):
        self.layer, self.kid, self.rt = layer, kid, runtime
        self.name = f"layer.{kid}"
        self.prefix = layer.self_attn.attn.layer_name

    def caches(self) -> list[torch.Tensor]:
        return [_kv(self.layer.self_attn.attn)]

    def weights(self) -> list[torch.Tensor]:
        """The 17 tensors of mono_q3moe_register_layer, in order."""
        layer, a, mlp = self.layer, self.layer.self_attn, self.layer.mlp
        experts = getattr(mlp.experts, "routed_experts", mlp.experts)
        return [
            layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
            a.qkv_proj.weight, a.q_norm.weight, a.k_norm.weight,
            a.rotary_emb.cos_sin_cache, _kv(a.attn),
            a.attn._q_scale, a.attn._k_scale, a.attn._v_scale,
            a.o_proj.weight, a.o_proj.weight_scale, mlp.gate.weight,
            experts.w13_weight, experts.w13_weight_scale,
            experts.w2_weight, experts.w2_weight_scale,
        ]

    def weight_reasons(self) -> list[str]:
        try:
            t = self.weights()
        except AttributeError as e:
            return [f"{self.name}: not a Qwen3-MoE MXFP4 decoder layer ({e})"]
        reasons = []
        if any(w.dtype != torch.bfloat16 for w in t[:5]):
            reasons.append(f"{self.name}: norms / qkv_proj other than bf16")
        if any(w.element_size() != 1 for w in (t[10], t[13], t[15])):
            reasons.append(f"{self.name}: o_proj / experts other than MXFP4")
        if not _is_xe3_prepacked(self.layer.mlp.experts, t[13]):
            reasons.append(
                f"{self.name}: w13_weight is not Xe3 prepacked "
                "(requires XpuFusedMoe.prepack_weights in process_weights_after_loading)"
            )
        return reasons

    def bind(self) -> None:
        rt = self.rt
        ops.register_layer(
            self.kid, rt.rank, rt.world, rt.mailboxes, self.weights()
        )

    def launch(self, md, positions, hidden_states, residual):
        if residual is None:
            residual = torch.zeros_like(hidden_states)
        rows = hidden_states.shape[0]
        out = torch.empty_like(hidden_states)
        res = torch.empty_like(hidden_states)
        m = md[self.prefix]
        # Under replayed FULL XPU graphs, ctx.slot_mapping is updated in place
        # by the runner; md.slot_mapping may hold the capture-time dummy.
        ctx = get_forward_context()
        sm = getattr(ctx, "slot_mapping", None)
        slot_mapping = sm.get(self.prefix) if isinstance(sm, dict) else None
        if slot_mapping is None:
            slot_mapping = m.slot_mapping
        served = ops.decode_layer(
            self.kid,
            hidden_states,
            residual,
            out,
            res,
            positions,
            m.block_table[:rows],
            m.seq_lens[:rows],
            slot_mapping[:rows],
        )
        assert served, f"no mono_q3moe bucket for {rows} rows"
        return out, res


class Runtime:
    def __init__(self, backbone: nn.Module, rank: int, world: int, cpu_group: Any):
        ops.namespace()
        self.rank, self.world, self.group = rank, world, cpu_group
        self.layers = {
            i: Layer(backbone.layers[i], i, self)
            for i in range(backbone.start_layer, backbone.end_layer)
        }
        self.attn_prefix = next(iter(self.layers.values())).prefix
        self.mailboxes: ops.Mailboxes | None = None

    def weight_reasons(self) -> list[str]:
        return [r for k in self.layers.values() for r in k.weight_reasons()]

    def setup_peer(self) -> None:
        self.mailboxes = ops.Mailboxes.open(self.group, self.rank)

    def caches(self) -> list[torch.Tensor]:
        return [c for k in self.layers.values() for c in k.caches()]

    def bind(self) -> None:
        for k in self.layers.values():
            k.bind()

    def is_decode_step(self, md, rows: int) -> bool:
        """Dynamic gate: pure one-token decode step (no prefill / mixed rows),
        decided solely from TP-consistent host metadata."""
        a = md.get(self.attn_prefix)
        return (
            a is not None
            and getattr(a, "max_query_len", None) == 1
            and not getattr(a, "num_prefills", 0)
        )

    def health(self) -> torch.Tensor:
        return ops.health(-1)
