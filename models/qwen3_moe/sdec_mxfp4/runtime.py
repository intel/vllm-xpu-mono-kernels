# SPDX-License-Identifier: Apache-2.0
"""``ModelRuntime`` for Qwen3-MoE MXFP4 local-fusion specialized decode on Xe3p (CRI).

Implements the ``ModelRuntime`` / ``LayerKernel`` protocols defined in
``vllm_xpu_mono_kernels.spec`` using the ``sdec_*`` operators in
``torch.ops.xpu_mono_qwen3_moe_sdec_mxfp4_xe3p``:
  1. ``sdec_bf16_qkv_proj`` (dedicated Xe3p SYCL-TLA BF16 decode GEMM)
  2. ``sdec_fused_qk_norm_rope_quant_cache`` (QK-Norm + RoPE + FP8 Q + KV write)
  3. ``sdec_paged_decode_fp8_mxfp4`` (FP8 FMHA + SplitK reduce + MXFP4 quant)
  4. ``sdec_mxfp4_o_proj`` (dedicated Xe3p SYCL-TLA MXFP4 decode GEMM)
  5. ``sdec_two_shot_all_reduce_rms`` (graph-safe AR + Residual + RMSNorm)
  6. ``sdec_remap_quant_mxfp4`` (MXFP4 quant + MoE remap)
  7. ``sdec_mxfp4_decode_gate_up_quant`` (GEMM1 + SiLU*mul + MXFP4 quant)
  8. ``sdec_two_shot_moe_gather_all_reduce_rms`` (cross-layer MoE exit)

Zero weight copies: every kernel reads canonical model weights in place.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.platforms import current_platform

from . import comm, ops

logger = logging.getLogger(__name__)

_HEAD_DIM = 128


def _kv(attn) -> torch.Tensor:
    kv = attn.kv_cache
    kv = kv[0] if isinstance(kv, (list, tuple)) else kv
    return kv


@dataclass
class _LayerBinding:
    """In-place references to one decoder layer's canonical loaded tensors."""

    layer: nn.Module
    qkc_ok: bool
    moe_ok: bool
    num_experts: int
    inter_size: int
    top_k: int
    w13: torch.Tensor | None
    w13_scales: torch.Tensor | None
    w2: torch.Tensor | None
    w2_scales: torch.Tensor | None
    b_prepacked: bool
    gate_direct_linear: bool = False
    attn_mxfp4_ok: bool = False
    qkv_sdec_ok: bool = False
    oproj_sdec_ok: bool = False


def _bind_layer(layer: nn.Module) -> _LayerBinding:
    """Inspect canonical tensors of one layer without duplicating weights."""
    attn = layer.self_attn
    qkc_ok = (
        attn.head_dim == _HEAD_DIM
        and getattr(attn.rotary_emb, "is_neox_style", False)
        and hasattr(attn.rotary_emb, "cos_sin_cache")
        and attn.rotary_emb.cos_sin_cache.dtype == torch.bfloat16
        and attn.rotary_emb.cos_sin_cache.shape[-1] == _HEAD_DIM
        and attn.attn.query_quant is not None
        and attn.attn.kv_cache_dtype in ("fp8", "fp8_e4m3")
        and attn.attn._q_scale.numel() == 1
        and attn.attn._k_scale.numel() == 1
        and attn.attn._v_scale.numel() == 1
    )

    o_proj = attn.o_proj
    o_w = getattr(o_proj, "weight", None)
    o_ws = getattr(o_proj, "weight_scale", None)
    attn_impl = getattr(attn.attn, "impl", None)
    attn_mxfp4_ok = (
        qkc_ok
        and current_platform.fp8_dtype() == torch.float8_e4m3fn
        and attn_impl is not None
        and getattr(attn_impl, "sliding_window", None) == (-1, -1)
        and getattr(attn_impl, "sinks", None) is None
        and getattr(attn_impl, "dcp_world_size", 1) == 1
        and getattr(attn_impl, "logits_soft_cap", 0) == 0
        and attn.num_heads % attn.num_kv_heads == 0
        and attn.num_heads // attn.num_kv_heads <= 16
        and isinstance(o_w, torch.Tensor)
        and o_w.dtype == torch.float4_e2m1fn_x2
        and isinstance(o_ws, torch.Tensor)
        and o_ws.dtype == torch.float8_e8m0fnu
        and hasattr(torch.ops._xpu_C, "fp4_gemm")
    )

    moe_ok = False
    num_experts = 0
    inter_size = 0
    top_k = 0
    w13 = w13_scales = w2 = w2_scales = None
    b_prepacked = False
    gate_direct_linear = False

    if (
        hasattr(layer.mlp, "experts")
        and getattr(layer.mlp, "shared_expert", None) is None
    ):
        runner = layer.mlp.experts
        routed = getattr(runner, "routed_experts", runner)
        qm = getattr(routed, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None)
        fe = getattr(mk, "fused_experts", None)
        impl = getattr(fe, "fused_moe_impl", None)
        if (
            impl is not None
            and getattr(impl, "recipe", None) == "mxfp4"
            and getattr(impl, "b_prepacked", False)
            and impl.w13_bias is None
            and impl.w2_bias is None
            and impl.gemm1_clamp_limit in (None, 0, 0.0)
            and impl.expert_map is None
            and impl.ep_size == 1
            and impl.inter_size >= 64
            and impl.inter_size % 64 == 0
            and 2 * impl.inter_size <= 1024
            and impl.num_experts <= 128
            and getattr(runner, "routed_scaling_factor", 1.0) == 1.0
            and getattr(runner, "routed_output_transform", None) is None
        ):
            moe_ok = True
            num_experts = int(impl.num_experts)
            inter_size = int(impl.inter_size)
            top_k = int(impl.n_experts_per_token)
            w13 = impl.w13
            w13_scales = impl.gemm1_wei_scales
            w2 = impl.w2
            w2_scales = impl.gemm2_wei_scales
            b_prepacked = bool(impl.b_prepacked)

        gate_mod = getattr(layer.mlp, "gate", None)
        gate_w = getattr(gate_mod, "weight", None)
        if (
            gate_mod is not None
            and isinstance(gate_w, torch.Tensor)
            and gate_w.dtype == torch.bfloat16
            and gate_w.ndim == 2
            and type(getattr(gate_mod, "quant_method", None)).__name__
            == "UnquantizedLinearMethod"
        ):
            if not torch.xpu.is_current_stream_capturing() and gate_w.stride(1) != 1:
                gate_w.data = gate_w.data.contiguous()
            if gate_w.stride(1) == 1:
                gate_direct_linear = True

    qkv_mod = attn.qkv_proj
    w_qkv = getattr(qkv_mod, "weight", None)
    qkv_bias = getattr(qkv_mod, "bias", None)
    if (
        not torch.xpu.is_current_stream_capturing()
        and isinstance(w_qkv, torch.Tensor)
        and w_qkv.dtype == torch.bfloat16
        and w_qkv.ndim == 2
        and qkv_bias is None
        and type(getattr(qkv_mod, "quant_method", None)).__name__
        == "UnquantizedLinearMethod"
        and w_qkv.shape[0] % 32 == 0
        and w_qkv.shape[1] % 32 == 0
        and w_qkv.stride(0) != 1
    ):
        w_qkv.data = w_qkv.t().contiguous().t()

    ns = ops.namespace()
    qkv_sdec_ok = (
        hasattr(ns, "sdec_bf16_qkv_proj")
        and isinstance(w_qkv, torch.Tensor)
        and w_qkv.dtype == torch.bfloat16
        and w_qkv.ndim == 2
        and qkv_bias is None
        and type(getattr(qkv_mod, "quant_method", None)).__name__
        == "UnquantizedLinearMethod"
        and w_qkv.t().is_contiguous()
        and w_qkv.shape[0] % 32 == 0
        and w_qkv.shape[1] % 32 == 0
    )

    o_bias = None if (o_proj.tp_rank > 0 or o_proj.skip_bias_add) else o_proj.bias
    oproj_sdec_ok = (
        attn_mxfp4_ok
        and hasattr(ns, "sdec_mxfp4_o_proj")
        and o_bias is None
        and o_w is not None
        and o_w.ndim == 2
        and o_w.shape[0] == attn.q_size // 2
        and o_w.t().is_contiguous()
        and o_ws is not None
        and o_ws.ndim == 2
        and o_ws.shape[0] == attn.q_size // 32
        and o_ws.shape[1] == o_w.shape[1]
        and o_ws.is_contiguous()
        and attn.q_size % 512 == 0
        and o_w.shape[1] % 64 == 0
    )

    return _LayerBinding(
        layer=layer,
        qkc_ok=qkc_ok,
        moe_ok=moe_ok,
        num_experts=num_experts,
        inter_size=inter_size,
        top_k=top_k,
        w13=w13,
        w13_scales=w13_scales,
        w2=w2,
        w2_scales=w2_scales,
        b_prepacked=b_prepacked,
        gate_direct_linear=gate_direct_linear,
        attn_mxfp4_ok=attn_mxfp4_ok,
        qkv_sdec_ok=qkv_sdec_ok,
        oproj_sdec_ok=oproj_sdec_ok,
    )


class Layer:
    """``LayerKernel`` for one Qwen3-MoE decoder layer."""

    def __init__(
        self,
        layer: nn.Module,
        idx: int,
        runtime: "Runtime",
        *,
        is_last: bool,
    ) -> None:
        self.layer = layer
        self.idx = idx
        self.rt = runtime
        self.is_last = is_last
        self.prefix = layer.self_attn.attn.layer_name
        self.binding: _LayerBinding | None = None

    def caches(self) -> list[torch.Tensor]:
        return [_kv(self.layer.self_attn.attn)]

    def weight_reasons(self) -> list[str]:
        for attr in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn",
            "mlp",
        ):
            if not hasattr(self.layer, attr):
                return [f"layer.{self.idx}: missing {attr}"]
        return []

    def bind(self) -> _LayerBinding:
        self.binding = _bind_layer(self.layer)
        return self.binding

    def launch(
        self,
        attn_metadata: dict[str, Any],
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rt = self.rt
        b = self.binding
        assert b is not None, f"layer.{self.idx} was not bound"
        layer = b.layer

        # 1) Input RMSNorm (fused with previous layer's MoE gather + TP AR)
        if residual is None:
            rt._pending_gather = None
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        elif rt._pending_gather is not None:
            hidden_states, residual = rt._run_moe_exit_add_rms(
                rt._pending_gather, residual, layer.input_layernorm
            )
            rt._pending_gather = None
        else:
            hidden_states, residual = layer.input_layernorm(
                hidden_states, residual
            )

        # 2) Attention returning unreduced TP partial
        attn_partial = rt._run_attention(b, positions, hidden_states)

        # 3) Fused TP AllReduce + Residual + Post-Attn RMSNorm
        hidden_states, residual = rt._run_ar_add_rms(
            attn_partial, residual, layer.post_attention_layernorm
        )

        # 4) MoE block
        if b.moe_ok:
            pending = rt._run_moe_deferred(b, hidden_states)
            if not self.is_last:
                rt._pending_gather = pending
            else:
                rt._pending_gather = None
                moe_out, topk_w, row_map, num_experts = pending
                gathered = torch.empty_like(residual)
                torch.ops._moe_C.moe_gather(
                    gathered, moe_out, topk_w, row_map, num_experts
                )
                if rt.world > 1:
                    gathered = tensor_model_parallel_all_reduce(gathered)
                hidden_states = gathered
        else:
            hidden_states = layer.mlp(hidden_states)

        return hidden_states, residual


class Runtime:
    """``ModelRuntime`` for ``qwen3_moe_sdec_mxfp4_xe3p``."""

    def __init__(
        self,
        backbone: nn.Module,
        rank: int,
        world: int,
        cpu_group: Any,
    ) -> None:
        ops.namespace()
        self.backbone = backbone
        self.rank = rank
        self.world = world
        self.group = cpu_group
        self._ws_ready = False
        self._pending_gather: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None
        ) = None
        last_idx = backbone.end_layer - 1
        self.layers = {
            i: Layer(backbone.layers[i], i, self, is_last=(i == last_idx))
            for i in range(backbone.start_layer, backbone.end_layer)
        }
        first_layer = next(iter(self.layers.values()))
        self.attn_prefix = first_layer.prefix
        dev = first_layer.layer.input_layernorm.weight.device
        self._health = torch.zeros(1, dtype=torch.int32, device=dev)

    def weight_reasons(self) -> list[str]:
        return [r for k in self.layers.values() for r in k.weight_reasons()]

    def setup_peer(self) -> None:
        if self.world in (2, 4):
            hidden_size = int(self.backbone.config.hidden_size)
            comm.prewarm_workspaces(
                self.group,
                max_rows=ops.MAX_DECODE_ROWS,
                hidden_size=hidden_size,
            )
            self._ws_ready = True

    def caches(self) -> list[torch.Tensor]:
        return [c for k in self.layers.values() for c in k.caches()]

    def bind(self) -> None:
        bindings = [k.bind() for k in self.layers.values()]
        qkv_cnt = sum(1 for b in bindings if b.qkv_sdec_ok)
        qkc_cnt = sum(1 for b in bindings if b.qkc_ok)
        attn_mxfp4_cnt = sum(1 for b in bindings if b.attn_mxfp4_ok)
        oproj_cnt = sum(1 for b in bindings if b.oproj_sdec_ok)
        moe_cnt = sum(1 for b in bindings if b.moe_ok)
        gate_cnt = sum(1 for b in bindings if b.gate_direct_linear)
        logger.info(
            "vllm-xpu-mono-kernels [%s]: bound %d layers (qkv_sdec=%d, qkc=%d, "
            "attn_mxfp4=%d, oproj_sdec=%d, moe_mxfp4=%d, gate_direct=%d, "
            "TP=%d, max_rows=%d)",
            ops.NAME,
            len(bindings),
            qkv_cnt,
            qkc_cnt,
            attn_mxfp4_cnt,
            oproj_cnt,
            moe_cnt,
            gate_cnt,
            self.world,
            ops.MAX_DECODE_ROWS,
        )

    def is_decode_step(self, md: dict[str, Any], rows: int) -> bool:
        if getattr(self.backbone, "aux_hidden_state_layers", ()):
            return False
        a = md.get(self.attn_prefix)
        return (
            a is not None
            and getattr(a, "max_query_len", None) == 1
            and not getattr(a, "num_prefills", getattr(a, "num_prefill_reqs", 0))
        )

    def health(self) -> torch.Tensor:
        return self._health

    def _run_ar_add_rms(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._ws_ready
            and comm.ar_rms_supported(x, group=self.group)
            and norm.weight.dtype == x.dtype
        ):
            norm_out = torch.empty_like(x)
            return comm.all_reduce_add_rms_norm(
                x,
                residual,
                norm.weight,
                norm.variance_epsilon,
                norm_out=norm_out,
                residual_out=residual,
                group=self.group,
            )
        if self.world > 1:
            x = tensor_model_parallel_all_reduce(x)
        return norm(x, residual)

    def _run_moe_exit_add_rms(
        self,
        pending_gather: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
        residual: torch.Tensor,
        norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        moe_out, topk_w, row_map, num_experts = pending_gather
        if (
            self._ws_ready
            and comm.moe_gather_ar_rms_supported(
                moe_out,
                topk_w,
                row_map,
                residual,
                group=self.group,
            )
            and norm.weight.dtype == residual.dtype
        ):
            norm_out = torch.empty_like(residual)
            return comm.moe_gather_all_reduce_add_rms_norm(
                moe_out,
                topk_w,
                row_map,
                residual,
                norm.weight,
                norm.variance_epsilon,
                norm_out=norm_out,
                residual_out=residual,
                group=self.group,
            )
        gathered = torch.empty_like(residual)
        torch.ops._moe_C.moe_gather(
            gathered, moe_out, topk_w, row_map, num_experts
        )
        return self._run_ar_add_rms(gathered, residual, norm)

    def _run_attention(
        self,
        b: _LayerBinding,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        attn_mod = b.layer.self_attn
        num_tokens = hidden_states.shape[0]
        if b.qkv_sdec_ok and num_tokens <= ops.MAX_SDEC_GEMM_ROWS:
            w_ab = attn_mod.qkv_proj.weight.t()
            qkv = torch.empty(
                (num_tokens, w_ab.shape[1]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            ops.bf16_qkv_proj(hidden_states, w_ab, qkv)
        else:
            qkv, _ = attn_mod.qkv_proj(hidden_states)

        if b.qkc_ok:
            attn_metadata, attn_layer, kv_cache, slot_mapping = (
                get_attention_context(attn_mod.attn.layer_name)
            )
            if isinstance(kv_cache, (list, tuple)):
                kv_cache = kv_cache[0]
            if (
                attn_metadata is not None
                and slot_mapping is not None
                and kv_cache.numel() > 0
            ):
                q_fp8 = torch.empty(
                    (num_tokens, attn_mod.q_size),
                    dtype=current_platform.fp8_dtype(),
                    device=qkv.device,
                )
                key_cache, value_cache = kv_cache.transpose(1, 2).split(
                    _HEAD_DIM, dim=-1
                )
                ops.fused_qk_norm_rope_quant_cache(
                    qkv,
                    q_fp8.view(torch.uint8),
                    attn_layer._q_scale,
                    key_cache,
                    value_cache,
                    slot_mapping[:num_tokens],
                    attn_layer._k_scale,
                    attn_layer._v_scale,
                    attn_mod.num_heads,
                    attn_mod.num_kv_heads,
                    attn_mod.num_kv_heads,
                    attn_mod.q_norm.variance_epsilon,
                    attn_mod.q_norm.weight,
                    attn_mod.k_norm.weight,
                    attn_mod.rotary_emb.cos_sin_cache,
                    positions[:num_tokens],
                    write_bf16=False,
                )
                key_cache_fp8 = key_cache.view(current_platform.fp8_dtype())
                value_cache_fp8 = value_cache.view(current_platform.fp8_dtype())
                if (
                    b.attn_mxfp4_ok
                    and q_fp8.dtype == torch.float8_e4m3fn
                    and getattr(attn_metadata, "decode_query_start_loc", None) is None
                    and getattr(
                        attn_metadata,
                        "num_prefills",
                        getattr(attn_metadata, "num_prefill_reqs", 0),
                    ) == 0
                    and attn_metadata.max_query_len == 1
                    and not getattr(attn_metadata, "use_cascade", False)
                    and attn_metadata.num_actual_tokens == num_tokens
                    and key_cache_fp8.size(1) >= 64
                    and key_cache_fp8.size(1) % 64 == 0
                ):
                    from vllm.utils.torch_utils import (
                        canonicalize_singleton_dim_strides,
                    )

                    k_c = canonicalize_singleton_dim_strides(key_cache_fp8)
                    v_c = canonicalize_singleton_dim_strides(value_cache_fp8)
                    use_sdec_oproj = (
                        b.oproj_sdec_ok and num_tokens <= ops.MAX_DECODE_ROWS
                    )
                    out_q = torch.empty(
                        (num_tokens, attn_mod.q_size // 2),
                        dtype=torch.uint8,
                        device=qkv.device,
                    )
                    if use_sdec_oproj:
                        scale_pitch = (
                            ((num_tokens + 3) // 4) * 4
                            if num_tokens >= 4
                            else num_tokens
                        )
                        out_scale = torch.empty(
                            (attn_mod.q_size // 32, scale_pitch),
                            dtype=torch.float8_e8m0fnu,
                            device=qkv.device,
                        )
                    else:
                        out_scale = torch.empty(
                            (num_tokens, attn_mod.q_size // 32),
                            dtype=torch.float8_e8m0fnu,
                            device=qkv.device,
                        )
                    q_s = attn_layer._q_scale
                    k_s = attn_layer._k_scale
                    v_s = attn_layer._v_scale
                    if q_s.dtype != torch.float32:
                        q_s = q_s.to(torch.float32)
                    if k_s.dtype != torch.float32:
                        k_s = k_s.to(torch.float32)
                    if v_s.dtype != torch.float32:
                        v_s = v_s.to(torch.float32)
                    ops.paged_decode_fp8_mxfp4(
                        q_fp8.view(num_tokens, attn_mod.num_heads, _HEAD_DIM),
                        k_c,
                        v_c,
                        out_q,
                        out_scale,
                        attn_metadata.block_table[:num_tokens],
                        attn_metadata.query_start_loc[: num_tokens + 1],
                        attn_metadata.seq_lens[:num_tokens],
                        attn_metadata.max_seq_len,
                        q_s,
                        k_s,
                        v_s,
                        attn_layer.impl.scale,
                        num_splits_kv=0,
                        scale_col_major=use_sdec_oproj,
                    )
                    o_proj = attn_mod.o_proj
                    if use_sdec_oproj:
                        out_bf16 = torch.empty(
                            (num_tokens, o_proj.weight.shape[1]),
                            dtype=qkv.dtype,
                            device=qkv.device,
                        )
                        ops.mxfp4_o_proj(
                            out_q,
                            out_scale,
                            o_proj.weight.t(),
                            o_proj.weight_scale,
                            out_bf16,
                        )
                        return out_bf16
                    bias_ = (
                        None
                        if (o_proj.tp_rank > 0 or o_proj.skip_bias_add)
                        else o_proj.bias
                    )
                    return torch.ops._xpu_C.fp4_gemm(
                        out_q.view(torch.float4_e2m1fn_x2),
                        o_proj.weight,
                        out_scale,
                        o_proj.weight_scale,
                        qkv.dtype,
                        bias_,
                    )

                attn_output = torch.empty(
                    (num_tokens, attn_mod.q_size),
                    dtype=qkv.dtype,
                    device=qkv.device,
                )
                attn_layer.impl.forward(
                    attn_layer,
                    q_fp8.view(-1, attn_mod.num_heads, _HEAD_DIM),
                    None,
                    None,
                    kv_cache,
                    attn_metadata,
                    output=attn_output.view(-1, attn_mod.num_heads, _HEAD_DIM),
                )
            else:
                attn_output = self._run_attention_unfused_core(
                    attn_mod, qkv, positions
                )
        else:
            attn_output = self._run_attention_unfused_core(
                attn_mod, qkv, positions
            )

        o_proj = attn_mod.o_proj
        bias_ = (
            None
            if (o_proj.tp_rank > 0 or o_proj.skip_bias_add)
            else o_proj.bias
        )
        return o_proj.quant_method.apply(o_proj, attn_output, bias_)

    @staticmethod
    def _run_attention_unfused_core(attn_mod, qkv, positions):
        from vllm import _custom_ops as ops_vllm

        ops_vllm.fused_qk_norm_rope(
            qkv,
            attn_mod.num_heads,
            attn_mod.num_kv_heads,
            attn_mod.num_kv_heads,
            attn_mod.head_dim,
            attn_mod.q_norm.variance_epsilon,
            attn_mod.q_norm.weight,
            attn_mod.k_norm.weight,
            attn_mod.rotary_emb.cos_sin_cache,
            attn_mod.rotary_emb.is_neox_style,
            positions,
        )
        q, k, v = qkv.split(
            [attn_mod.q_size, attn_mod.kv_size, attn_mod.kv_size], dim=-1
        )
        return attn_mod.attn(q, k, v)

    def _run_moe_deferred(
        self,
        b: _LayerBinding,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        mlp = b.layer.mlp
        runner = mlp.experts
        num_rows, hidden_size = hidden_states.shape
        num_moe = num_rows * b.top_k
        padded_rows = ops.mxfp_scale_padded_rows(num_moe, b.num_experts)

        if b.gate_direct_linear:
            router_logits = torch.nn.functional.linear(
                hidden_states, mlp.gate.weight, mlp.gate.bias
            )
        else:
            router_logits, _ = mlp.gate(hidden_states)
        topk_weights, topk_ids = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=runner.routed_experts.quant_method.topk_indices_dtype,
            input_ids=None,
        )
        topk_weights_f32 = (
            topk_weights
            if topk_weights.dtype == torch.float32
            and topk_weights.is_contiguous()
            else topk_weights.to(torch.float32).contiguous()
        )
        topk_ids_c = topk_ids.contiguous()

        remapped_q = torch.empty(
            (num_moe, hidden_size // 2),
            dtype=torch.float4_e2m1fn_x2,
            device=hidden_states.device,
        )
        remapped_scales = torch.empty(
            (padded_rows, hidden_size // 32),
            dtype=torch.float8_e8m0fnu,
            device=hidden_states.device,
        )
        rows_per_expert = torch.empty(
            (b.num_experts,), dtype=torch.int32, device=hidden_states.device
        )
        u2p = torch.empty(
            (num_rows, b.top_k), dtype=torch.int32, device=hidden_states.device
        )
        scale_desc = torch.empty(
            (2, b.num_experts + 1),
            dtype=torch.int32,
            device=hidden_states.device,
        )
        expert_plan = torch.empty(
            (4 * (b.num_experts + 1),),
            dtype=torch.int32,
            device=hidden_states.device,
        )
        ops.remap_quant_mxfp4(
            hidden_states,
            remapped_q,
            remapped_scales,
            None,
            rows_per_expert,
            u2p,
            topk_ids_c,
            b.num_experts,
            scale_desc,
            None,
        )

        if num_rows <= ops.MAX_SDEC_GEMM_ROWS:
            act_q = torch.empty(
                (num_moe, b.inter_size // 2),
                dtype=torch.float4_e2m1fn_x2,
                device=hidden_states.device,
            )
            act_scales = torch.empty(
                (padded_rows, b.inter_size // 32),
                dtype=torch.float8_e8m0fnu,
                device=hidden_states.device,
            )
            ok = ops.mxfp4_decode_gate_up_quant(
                remapped_q,
                remapped_scales,
                b.w13,
                b.w13_scales,
                act_q,
                act_scales,
                rows_per_expert,
                b.inter_size,
                hidden_size,
                b.num_experts,
                num_tokens=num_rows,
                b_prepacked=b.b_prepacked,
                expert_plan=expert_plan,
                expert_plan_ready=False,
            )
            assert ok, (
                "sdec_mxfp4_decode_gate_up_quant unexpectedly returned False"
            )
            w2_plan = expert_plan
        else:
            from vllm_xpu_kernels.fused_moe_interface import fused_act_quant_xpu

            gemm1_out = torch.empty(
                (num_moe, 2 * b.inter_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops._xpu_C.cutlass_grouped_gemm_interface(
                ptr_A=remapped_q,
                ptr_A_scale=remapped_scales,
                ptr_B=b.w13,
                ptr_B_scale=b.w13_scales,
                ptr_bias=None,
                ptr_D=gemm1_out,
                rows_per_expert=rows_per_expert,
                N=2 * b.inter_size,
                K=hidden_size,
                num_experts=b.num_experts,
                scheduler="default",
                num_tokens=num_rows,
                b_prepacked=b.b_prepacked,
                expert_plan=None,
                expert_plan_ready=False,
            )
            act_q, act_scales = fused_act_quant_xpu(
                "silu",
                gemm1_out,
                "mxfp4",
                expert_scale_desc=scale_desc,
                scale_rows=padded_rows,
            )
            w2_plan = None

        gemm2_out = torch.empty(
            (num_moe, hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops._xpu_C.cutlass_grouped_gemm_w2_interface(
            ptr_A=act_q,
            ptr_A_scale=act_scales,
            ptr_B=b.w2,
            ptr_B_scale=b.w2_scales,
            ptr_bias=None,
            ptr_D=gemm2_out,
            rows_per_expert=rows_per_expert,
            N=hidden_size,
            K=b.inter_size,
            num_experts=b.num_experts,
            scheduler="default",
            num_tokens=num_rows,
            b_prepacked=b.b_prepacked,
            expert_plan=w2_plan,
        )
        return (gemm2_out, topk_weights_f32, u2p, b.num_experts)
