# SPDX-License-Identifier: Apache-2.0
"""CPU integration tests for the vllm-xpu-mono-kernels plugin <-> vLLM seam."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor import specialized_decode as sd
from vllm_xpu_mono_kernels import registry
from vllm_xpu_mono_kernels.models.qwen3_moe import SPEC
from vllm_xpu_mono_kernels.models.qwen3_moe.mono_235b_mxfp4 import ops, runtime
from vllm_xpu_mono_kernels.models.qwen3_moe.sdec_mxfp4 import ops as sdec_ops
from vllm_xpu_mono_kernels.vllm_plugin import provider as plugin_provider


def _q3moe_config(**overrides):
    hf_text = SimpleNamespace(
        hidden_size=4096,
        num_hidden_layers=94,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=1536,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
    )
    mc = SimpleNamespace(
        architectures=["Qwen3MoeForCausalLM"],
        dtype=torch.bfloat16,
        quantization="compressed-tensors",
        hf_text_config=hf_text,
        max_model_len=8192,
        enable_sleep_mode=False,
        enforce_eager=False,
    )
    pc = SimpleNamespace(
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        use_sequence_parallel_moe=False,
        use_eager_sequence_parallel=False,
        eager_sp_threshold=256,
        use_ubatching=False,
        enable_batch_sharded_sampling=False,
    )
    cc = SimpleNamespace(cache_dtype="fp8_e4m3", block_size=64)
    cg = SimpleNamespace(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    oc = SimpleNamespace(
        uva=SimpleNamespace(cpu_offload_gb=0),
        prefetch=SimpleNamespace(offload_group_size=0),
    )
    cfg = SimpleNamespace(
        model_config=mc,
        parallel_config=pc,
        cache_config=cc,
        compilation_config=cg,
        offload_config=oc,
        lora_config=None,
        kv_transfer_config=None,
        weight_transfer_config=None,
        speculative_config=None,
        aux_output_config=None,
        kernel_config=SimpleNamespace(monokernel=True),
        additional_config={},
    )
    for k, v in overrides.items():
        if "." in k:
            obj_name, attr = k.split(".", 1)
            setattr(getattr(cfg, obj_name), attr, v)
        else:
            setattr(cfg, k, v)
    return cfg


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(sd, "_providers", {})
    if hasattr(sd, "_selected"):
        monkeypatch.setattr(sd, "_selected", {})
    monkeypatch.setattr(sd, "_platform", lambda: "xpu")
    monkeypatch.setattr(ops, "platform_reasons", lambda: [])
    monkeypatch.setattr(ops, "max_context", lambda: 32768)
    monkeypatch.setattr(sdec_ops, "platform_reasons", lambda: [])
    monkeypatch.setattr(sdec_ops, "max_context", lambda: 1 << 30)


def test_registry_discovers_qwen3_235b_spec():
    specs = registry.specs()
    assert "qwen3_moe_235b_mxfp4_tp4_xe3p" in specs
    spec = specs["qwen3_moe_235b_mxfp4_tp4_xe3p"]
    assert spec.status == "active"
    assert spec.decode_rows == (1, 2, 4, 8, 16)
    assert "Qwen3MoeForCausalLM" in spec.architectures


def test_provider_seam_registration_and_static_selection():
    assert plugin_provider.has_provider_seam()
    plugin_provider.register_providers()
    providers = sd.decode_providers("Qwen3MoeForCausalLM", "xpu")
    assert [p.name for p in providers] == ["qwen3_moe_235b_mxfp4_tp4_xe3p", "qwen3_moe_30b_mxfp8_tp1_xe3p", "qwen3_moe_sdec_mxfp4_xe3p"]
    assert providers[0].priority == 100
    assert providers[0].auto is True

    # Valid TP4 config -> selected under --monokernel
    selected = sd.resolve_decode_provider(_q3moe_config())
    assert selected is not None
    assert selected.name == "qwen3_moe_235b_mxfp4_tp4_xe3p"


def test_static_gate_eager_sp_tpsp_compatibility():
    plugin_provider.register_providers()

    # Eager SP (TPSP) with threshold 256 (> max decode_rows 4): ALLOWED
    cfg_ok = _q3moe_config(**{
        "parallel_config.use_eager_sequence_parallel": True,
        "parallel_config.eager_sp_threshold": 256,
    })
    assert sd.resolve_decode_provider(cfg_ok).name == "qwen3_moe_235b_mxfp4_tp4_xe3p"

    # Eager SP with threshold <= 4: REFUSED
    cfg_bad = _q3moe_config(**{
        "parallel_config.use_eager_sequence_parallel": True,
        "parallel_config.eager_sp_threshold": 1,
    })
    with pytest.raises(ValueError, match="eager_sp_threshold"):
        sd.resolve_decode_provider(cfg_bad)


def test_static_gate_refuses_all_incompatible_settings():
    plugin_provider.register_providers()
    cfg = _q3moe_config(**{
        "parallel_config.tensor_parallel_size": 2,
        "parallel_config.pipeline_parallel_size": 2,
        "model_config.dtype": torch.float16,
        "compilation_config.cudagraph_mode": CUDAGraphMode.PIECEWISE,
        "lora_config": object(),
    })
    with pytest.raises(ValueError) as exc:
        sd.resolve_decode_provider(cfg)
    msg = str(exc.value)
    assert "TP 2" in msg
    assert "pipeline parallelism" in msg
    assert "dtype float16" in msg
    assert "LoRA" in msg
    assert "PIECEWISE" in msg


def test_cri_runtime_kv_view_prepack_and_slot_mapping(monkeypatch):
    # 1. uint8 KV cache -> zero-copy float8_e4m3fn view
    raw_kv = torch.zeros((4, 1, 32, 256), dtype=torch.uint8)
    attn = SimpleNamespace(kv_cache=[raw_kv], layer_name="layer.0.attn",
                           _q_scale=torch.ones(1), _k_scale=torch.ones(1),
                           _v_scale=torch.ones(1))
    kv_view = runtime._kv(attn)
    assert kv_view.dtype == torch.float8_e4m3fn
    assert kv_view.data_ptr() == raw_kv.data_ptr()

    # 2. weight_reasons checks xpu_b_prepacked
    w13 = torch.zeros((128, 768, 2048), dtype=torch.uint8)
    w2 = torch.zeros((128, 4096, 192), dtype=torch.uint8)
    o_proj = SimpleNamespace(
        weight=torch.zeros((1024, 4096), dtype=torch.uint8),
        weight_scale=torch.zeros((64, 4096), dtype=torch.uint8),
    )
    fake_layer = SimpleNamespace(
        input_layernorm=SimpleNamespace(weight=torch.zeros(4096, dtype=torch.bfloat16)),
        post_attention_layernorm=SimpleNamespace(weight=torch.zeros(4096, dtype=torch.bfloat16)),
        self_attn=SimpleNamespace(
            attn=attn,
            qkv_proj=SimpleNamespace(weight=torch.zeros((2304, 4096), dtype=torch.bfloat16)),
            q_norm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16)),
            k_norm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16)),
            rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros((16, 128), dtype=torch.bfloat16)),
            o_proj=o_proj,
        ),
        mlp=SimpleNamespace(
            gate=SimpleNamespace(weight=torch.zeros((128, 4096), dtype=torch.bfloat16)),
            experts=SimpleNamespace(
                w13_weight=w13,
                w13_weight_scale=torch.zeros((128, 768, 128), dtype=torch.uint8),
                w2_weight=w2,
                w2_weight_scale=torch.zeros((128, 4096, 12), dtype=torch.uint8),
            ),
        ),
    )
    layer_wrap = runtime.Layer(fake_layer, 0, SimpleNamespace(rank=0, world=4, mailboxes=None))
    reasons_unpacked = layer_wrap.weight_reasons()
    assert any("prepacked" in r for r in reasons_unpacked)

    # Upstream vLLM passes a float4_e2m1fn_x2 view of w13 to XpuFusedMoe so
    # prepacking is tracked on fused_moe_impl rather than on w13_weight itself.
    fake_layer.mlp.experts.routed_experts = SimpleNamespace(
        w13_weight=w13,
        w13_weight_scale=fake_layer.mlp.experts.w13_weight_scale,
        w2_weight=w2,
        w2_weight_scale=fake_layer.mlp.experts.w2_weight_scale,
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(
                fused_experts=SimpleNamespace(
                    fused_moe_impl=SimpleNamespace(b_prepacked=True, w13=w13.view(torch.uint8))
                )
            )
        ),
    )
    assert layer_wrap.weight_reasons() == []
    delattr(fake_layer.mlp.experts, "routed_experts")

    w13.xpu_b_prepacked = True
    assert layer_wrap.weight_reasons() == []

    # 3. is_decode_step rejects num_prefills > 0
    rt = object.__new__(runtime.Runtime)
    rt.attn_prefix = "layer.0.attn"
    assert rt.is_decode_step({"layer.0.attn": SimpleNamespace(max_query_len=1, num_prefills=0)}, 2)
    assert not rt.is_decode_step({"layer.0.attn": SimpleNamespace(max_query_len=1, num_prefills=1)}, 2)
    assert not rt.is_decode_step({"layer.0.attn": SimpleNamespace(max_query_len=4, num_prefills=0)}, 4)

    # 4. launch uses ctx.slot_mapping and slices to rows
    captured = {}

    def fake_decode_layer(kid, h, r, out, res, pos, bt, sl, sm):
        captured["bt"] = bt
        captured["sl"] = sl
        captured["sm"] = sm
        return True

    monkeypatch.setattr(ops, "decode_layer", fake_decode_layer)
    ctx_sm = torch.tensor([10, 20, 30, 40], dtype=torch.long)
    md_sm = torch.tensor([99, 99, 99, 99], dtype=torch.long)
    monkeypatch.setattr(
        runtime,
        "get_forward_context",
        lambda: SimpleNamespace(slot_mapping={"layer.0.attn": ctx_sm}),
    )
    md = {
        "layer.0.attn": SimpleNamespace(
            block_table=torch.zeros((4, 8), dtype=torch.int32),
            seq_lens=torch.tensor([5, 6, 7, 8], dtype=torch.int32),
            slot_mapping=md_sm,
        )
    }
    layer_wrap.launch(md, torch.zeros(2, dtype=torch.long), torch.zeros((2, 4096), dtype=torch.bfloat16), None)
    assert captured["bt"].shape == (2, 8)
    assert torch.equal(captured["sl"], torch.tensor([5, 6], dtype=torch.int32))
    assert torch.equal(captured["sm"], torch.tensor([10, 20], dtype=torch.long))


def test_sdec_mxfp4_spec_registration_and_selection():
    specs = registry.specs()
    assert "qwen3_moe_sdec_mxfp4_xe3p" in specs
    spec = specs["qwen3_moe_sdec_mxfp4_xe3p"]
    assert spec.status == "active"
    assert spec.tp_sizes == (1, 2, 4)
    assert spec.decode_rows == tuple(range(1, 65))

    plugin_provider.register_providers()
    # Explicit backend selection picks sdec_mxfp4 on TP4
    cfg_explicit = _q3moe_config(
        additional_config={"decode_backend": "qwen3_moe_sdec_mxfp4_xe3p"}
    )
    assert sd.resolve_decode_provider(cfg_explicit).name == "qwen3_moe_sdec_mxfp4_xe3p"

    # TP2 (not served by mono_235b TP4 or mono_30b TP1) auto-selects sdec_mxfp4
    cfg_tp2 = _q3moe_config(**{"parallel_config.tensor_parallel_size": 2})
    assert sd.resolve_decode_provider(cfg_tp2).name == "qwen3_moe_sdec_mxfp4_xe3p"
