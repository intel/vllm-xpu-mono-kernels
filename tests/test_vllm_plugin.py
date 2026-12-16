# SPDX-License-Identifier: Apache-2.0
"""CPU integration tests for the vllm-xpu-mono plugin <-> vLLM provider seam, on
the Qwen3.5 35B-A3B FP8 TP2 model."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor import specialized_decode as sd
from vllm_xpu_mono import registry
from vllm_xpu_mono.models.qwen3_5 import (
    native_35b_a3b_fp8 as native,
    runtime_35b_a3b_fp8 as runtime,
)
from vllm_xpu_mono.vllm_plugin import provider as plugin_provider

NAME = "qwen3_5_35b_a3b_fp8_tp2_xe2"
ARCH = "Qwen3_5MoeForConditionalGeneration"


def _config(**overrides):
    hf_text = SimpleNamespace(
        hidden_size=2048,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
    )
    mc = SimpleNamespace(
        architectures=[ARCH],
        dtype=torch.float16,
        quantization="fp8_per_tensor",
        hf_text_config=hf_text,
        max_model_len=40960,
        enable_sleep_mode=False,
        enforce_eager=False,
    )
    pc = SimpleNamespace(
        tensor_parallel_size=2,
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
    cc = SimpleNamespace(
        cache_dtype="auto",
        block_size=64,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="float32",
    )
    cg = SimpleNamespace(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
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
        use_v2_model_runner=True,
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


def _mtp(tokens: int, method: str = "mtp"):
    return SimpleNamespace(
        method=method,
        num_speculative_tokens=tokens,
        enable_adaptive_verification=False,
        uses_dynamic_speculative_decoding=lambda: False,
    )


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(sd, "_providers", {})
    monkeypatch.setattr(sd, "_selected", {})
    monkeypatch.setattr(sd, "_platform", lambda: "xpu")
    monkeypatch.setattr(native, "platform_reasons", lambda: [])
    monkeypatch.setattr(native, "max_context", lambda: 524288)


# ------------------------------------------------------------ registry / seam


def test_registry_discovers_the_spec():
    spec = registry.specs()[NAME]
    assert spec.status == "active"
    assert spec.decode_rows == (1, 2, 3, 4, 6, 8)
    assert spec.spec_decode and spec.tp_sizes == (2,)
    assert set(spec.architectures) == {
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    }


def test_provider_registration_and_static_selection():
    assert plugin_provider.has_provider_seam()
    plugin_provider.register_providers()
    for arch in ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"):
        (provider,) = sd.decode_providers(arch, "xpu")
        assert provider.name == NAME
        assert provider.priority == 100 and provider.auto is True
    assert sd.resolve_decode_provider(_config()).name == NAME


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dtypes_served(dtype):
    plugin_provider.register_providers()
    assert sd.resolve_decode_provider(_config(**{"model_config.dtype": dtype}))


# ----------------------------------------------------------- Stage-1 refusals


def test_static_gate_refuses_all_incompatible_settings():
    plugin_provider.register_providers()
    cfg = _config(
        **{
            "parallel_config.tensor_parallel_size": 4,
            "parallel_config.pipeline_parallel_size": 2,
            "model_config.dtype": torch.float32,
            "compilation_config.cudagraph_mode": CUDAGraphMode.PIECEWISE,
            "cache_config.block_size": 16,
            "cache_config.mamba_ssm_cache_dtype": "float16",
            "lora_config": object(),
        }
    )
    with pytest.raises(ValueError) as exc:
        sd.resolve_decode_provider(cfg)
    msg = str(exc.value)
    for part in (
        "TP 4",
        "pipeline parallelism",
        "dtype float32",
        "PIECEWISE",
        "block size 16",
        "recurrent state dtype float16",
        "LoRA",
    ):
        assert part in msg, msg


def test_static_gate_refuses_other_shapes():
    plugin_provider.register_providers()
    cfg = _config()
    cfg.model_config.hf_text_config.num_experts = 128
    with pytest.raises(ValueError, match="num_experts 128 .built for 256."):
        sd.resolve_decode_provider(cfg)


def test_static_gate_refuses_a_context_beyond_the_kernels():
    # checked once the configuration passed: it needs the native library
    plugin_provider.register_providers()
    cfg = _config(**{"model_config.max_model_len": 1 << 20})
    with pytest.raises(ValueError, match="max_model_len 1048576"):
        sd.resolve_decode_provider(cfg)


def test_mtp_speculative_tokens():
    plugin_provider.register_providers()
    for k in (1, 3, 7):
        assert sd.resolve_decode_provider(_config(speculative_config=_mtp(k)))
        sd._selected.clear()
    for cfg, text in (
        (_config(speculative_config=_mtp(8)), "8 speculative tokens"),
        (_config(speculative_config=_mtp(2, "eagle3")), "speculative method"),
    ):
        with pytest.raises(ValueError, match=text):
            sd.resolve_decode_provider(cfg)


def test_eager_sp_threshold():
    plugin_provider.register_providers()
    ok = _config(
        **{
            "parallel_config.use_eager_sequence_parallel": True,
            "parallel_config.eager_sp_threshold": 256,
        }
    )
    assert sd.resolve_decode_provider(ok).name == NAME
    bad = _config(
        **{
            "parallel_config.use_eager_sequence_parallel": True,
            "parallel_config.eager_sp_threshold": 1,
        }
    )
    with pytest.raises(ValueError, match="eager_sp_threshold"):
        sd.resolve_decode_provider(bad)


def test_default_backend_selects_nothing():
    plugin_provider.register_providers()
    cfg = _config(**{"kernel_config.monokernel": False})
    assert sd.resolve_decode_provider(cfg) is None


# ----------------------------------------------------------- the model runtime


def _gdn(num_prefills=0, num_decodes=0, num_spec_decodes=0, q=None):
    return SimpleNamespace(
        num_prefills=num_prefills,
        num_decodes=num_decodes,
        num_spec_decodes=num_spec_decodes,
        spec_state_indices_tensor=None if q is None else torch.zeros(4, q),
        uniform_spec_sequence_length=q,
    )


def _md(gdn, max_query_len):
    return {"gdn": gdn, "attn": SimpleNamespace(max_query_len=max_query_len)}


@pytest.mark.parametrize(
    "gdn, qlen, rows, want",
    [
        # pure decode steps
        (_gdn(num_decodes=1), 1, 1, 1),
        (_gdn(num_decodes=3), 1, 4, 1),
        (_gdn(num_decodes=8), 1, 8, 1),
        (_gdn(num_decodes=3), 1, 3, None),  # 3 rows: no decode kernel
        (_gdn(num_decodes=9), 1, 16, None),  # wider than the kernels
        (_gdn(num_prefills=1, num_decodes=3), 1, 4, None),  # mixed step
        (_gdn(num_decodes=2), 2, 2, None),  # attention sees a prefill chunk
        # pure verify steps of whole requests
        (_gdn(num_spec_decodes=1, q=2), 2, 2, 2),
        (_gdn(num_spec_decodes=1, q=3), 3, 3, 3),
        (_gdn(num_spec_decodes=2, q=4), 4, 8, 4),
        (_gdn(num_spec_decodes=1, q=6), 6, 6, None),  # no 1 x 6 kernel
        (_gdn(num_spec_decodes=3, q=3), 3, 8, None),  # rows not whole requests
        (_gdn(num_decodes=1, num_spec_decodes=1, q=2), 2, 3, None),  # mixed
        (_gdn(num_spec_decodes=1, q=2), 3, 2, None),  # width disagreement
    ],
)
def test_step_tokens(gdn, qlen, rows, want):
    assert runtime.step_tokens(_md(gdn, qlen), "gdn", "attn", rows) == want


def test_step_tokens_without_metadata():
    assert runtime.step_tokens(None, "gdn", "attn", 1) is None
    assert runtime.step_tokens({"gdn": _gdn(num_decodes=1)}, "gdn", "attn", 1) is None


def _fake_layer(kind: str, dtype=torch.float16, linear=torch.float8_e4m3fn):
    def lin(n=1):
        return SimpleNamespace(
            weight=torch.zeros(4, 4).to(linear), weight_scale=torch.ones(n)
        )

    experts = SimpleNamespace(
        w13_weight=torch.zeros(8, 4, 4).to(linear),
        w13_weight_scale=torch.ones(8),
        w2_weight=torch.zeros(8, 4, 4).to(linear),
        w2_weight_scale=torch.ones(8),
    )
    mlp = SimpleNamespace(
        gate=SimpleNamespace(weight=torch.zeros(8, 4, dtype=dtype)),
        shared_expert_gate=SimpleNamespace(weight=torch.zeros(1, 4, dtype=dtype)),
        experts=experts,
        shared_expert=SimpleNamespace(gate_up_proj=lin(), down_proj=lin()),
    )
    common = dict(
        input_layernorm=SimpleNamespace(weight=torch.zeros(4, dtype=dtype)),
        post_attention_layernorm=SimpleNamespace(weight=torch.zeros(4, dtype=dtype)),
        mlp=mlp,
    )
    if kind == "attn":
        mixer = SimpleNamespace(
            o_proj=lin(),
            qkv_proj=lin(),
            q_norm=SimpleNamespace(weight=torch.zeros(4, dtype=dtype)),
            k_norm=SimpleNamespace(weight=torch.zeros(4, dtype=dtype)),
            attn=SimpleNamespace(layer_name="model.layers.3.self_attn.attn"),
        )
        return SimpleNamespace(layer_type="full_attention", self_attn=mixer, **common)
    mixer = SimpleNamespace(
        out_proj=lin(),
        in_proj_qkvz=lin(),
        in_proj_ba=lin(),
        conv1d=SimpleNamespace(weight=torch.zeros(4, 1, 4, dtype=dtype)),
        A_log=torch.zeros(4),
        dt_bias=torch.zeros(4, dtype=dtype),
        norm=SimpleNamespace(weight=torch.zeros(4)),
        prefix="model.layers.0.linear_attn",
    )
    return SimpleNamespace(layer_type="linear_attention", linear_attn=mixer, **common)


@pytest.mark.parametrize("kind", ["attn", "gdn"])
def test_weight_reasons_accept_fp8_per_tensor(kind):
    assert runtime.Layer(_fake_layer(kind), 0).weight_reasons() == []


def test_weight_reasons_refuse_other_formats():
    bf16 = runtime.Layer(_fake_layer("attn", linear=torch.bfloat16), 3)
    assert any("fp8 e4m3" in r for r in bf16.weight_reasons())
    mixed = _fake_layer("gdn")
    mixed.mlp.experts.w13_weight_scale = torch.ones(1)
    reasons = runtime.Layer(mixed, 0).weight_reasons()
    assert any("one per expert" in r for r in reasons)
    f32 = runtime.Layer(_fake_layer("gdn", dtype=torch.float32), 0)
    assert any("float16 / bfloat16" in r for r in f32.weight_reasons())
    broken = SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace(prefix="p"))
    assert any("not a Qwen3.5" in r for r in runtime.Layer(broken, 0).weight_reasons())


def test_layer_launch_routes_decode_and_verify(monkeypatch):
    calls = []
    monkeypatch.setattr(native, "decode_layer", lambda *a: calls.append(("decode", a)))
    monkeypatch.setattr(
        native, "decode_layer_spec", lambda *a: calls.append(("spec", a)) or True
    )
    gdn = runtime.Layer(_fake_layer("gdn"), 0)
    attn = runtime.Layer(_fake_layer("attn"), 3)
    h = torch.zeros(2, 4)
    pos = torch.zeros(2, dtype=torch.long)

    # decode step: non-spec state indices
    md = {
        gdn.prefix: SimpleNamespace(
            num_spec_decodes=0,
            spec_state_indices_tensor=None,
            non_spec_state_indices_tensor=torch.arange(2),
        )
    }
    out, res = gdn.launch(md, pos, h, None)  # layer 0: residual None
    kind, args = calls.pop()
    assert kind == "decode" and args[0] == 0 and out.shape == res.shape == h.shape
    assert torch.equal(args[6], torch.arange(2))  # m0

    # verify step of 1 request x 2 tokens: spec state indices + accepted tokens
    md = {
        attn.prefix: SimpleNamespace(
            max_query_len=2,
            block_table=torch.zeros(1, 4),
            seq_lens=torch.ones(1),
            slot_mapping=torch.zeros(2),
        )
    }
    attn.launch(md, pos, h, h)
    kind, args = calls.pop()
    assert kind == "spec" and args[0] == 3 and args[1] == 2  # layer, tokens


# --------------------------------------------------------- MTP drafter, candidates


def _draft_md(max_query_len, num_decode_tokens=0, num_prefill_tokens=0):
    return {
        "mtp": SimpleNamespace(
            max_query_len=max_query_len,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
        )
    }


@pytest.mark.parametrize(
    "md, rows, q, want",
    [
        (_draft_md(1, num_decode_tokens=4), 4, 3, 1),  # a later one-token pass
        (_draft_md(1, num_decode_tokens=5), 4, 3, None),  # wider than the rows
        (_draft_md(3), 6, 3, 3),  # the first pass of a verify step
        (_draft_md(3), 7, 3, None),  # rows not whole requests
        (_draft_md(2), 6, 3, None),  # not the target's width
        (_draft_md(1, num_prefill_tokens=1), 1, 3, None),  # a prefill
        (None, 1, 3, None),
    ],
)
def test_draft_tokens(md, rows, q, want):
    assert runtime.draft_tokens(md, "mtp", rows, q) == want


def _runtime_with_drafter(q):
    rt = runtime.Runtime.__new__(runtime.Runtime)
    rt.q = q
    rt.draft_layers = {0: SimpleNamespace(prefix="mtp")}
    return rt


@pytest.mark.parametrize(
    "md, rows, q, want",
    [
        (_draft_md(1, num_decode_tokens=4), 4, 3, True),
        (_draft_md(1, num_decode_tokens=3), 3, 3, False),  # no 3-row decode kernel
        (_draft_md(3), 6, 3, True),  # 6 x 3 verify kernel
        (_draft_md(3), 9, 3, False),  # no prologue for 9 rows
        (_draft_md(2), 4, 3, False),
    ],
)
def test_is_draft_step(md, rows, q, want):
    assert _runtime_with_drafter(q).is_draft_step(md, rows) is want


def test_no_drafter_serves_no_draft_step():
    rt = runtime.Runtime.__new__(runtime.Runtime)
    rt.draft_layers, rt.q = {}, 3
    assert not rt.is_draft_step(_draft_md(1, num_decode_tokens=1), 1)


def _sp(**kw):
    base = dict(
        logprobs=None, presence_penalty=0.0, frequency_penalty=0.0,
        repetition_penalty=1.0, logit_bias=None, bad_words=None,
        allowed_token_ids=None, min_tokens=0, min_p=0.0,
        thinking_token_budget=None, structured_outputs=None,
        temperature=0.0, seed=None, top_k=0,
    )
    return SimpleNamespace(**{**base, **kw})


def test_candidates_request_gate():
    from vllm_xpu_mono.vllm_plugin.sampling import _request_ok

    assert _request_ok(_sp(), 64)  # greedy
    assert _request_ok(_sp(temperature=1.0, top_k=20), 64)
    assert not _request_ok(_sp(temperature=1.0, top_k=0), 64)  # whole vocabulary
    assert not _request_ok(_sp(temperature=1.0, top_k=65), 64)
    assert not _request_ok(_sp(temperature=1.0, top_k=20, seed=1), 64)
    assert not _request_ok(_sp(logprobs=1), 64)
    assert not _request_ok(_sp(min_p=0.1, temperature=1.0, top_k=5), 64)


def test_draft_positions_map_drafts_to_candidates():
    from vllm_xpu_mono.vllm_plugin.sampling import draft_positions

    # two rows of candidates; the draft of row 1 is verified by row 0's
    idx = torch.tensor([[7, 9, 3], [5, 6, 8]])
    draft = torch.tensor([-1, 9])  # row 1's draft = candidate 1 of row 0
    assert draft_positions(idx, draft).tolist() == [-1, 1]
    draft = torch.tensor([-1, 42])  # not a candidate: the last (-inf) column
    assert draft_positions(idx, draft).tolist() == [-1, 2]
