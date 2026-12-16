# SPDX-License-Identifier: Apache-2.0
"""``ModelRuntime`` of Qwen3.5 / Qwen3.6 35B-A3B (FP8 per-tensor) on Xe2, TP2:
vLLM's Qwen3.5 decoder layers (GatedDeltaNet or full attention, then the MoE with
the shared expert) -> one mono kernel per layer, both TP all-reduces inside the
kernel through mailboxes in the peer GPU's memory.

The kernels read vLLM's loaded weights and caches in place; nothing is copied or
re-quantized. A step is served when it is a pure one-token decode step of
1 / 2 / 4 / 8 rows, or a pure speculative verify step of whole requests with a
verify kernel (``VERIFY``); every other step runs vLLM's layers."""

from typing import Any

import torch
from torch import nn

from . import native_35b_a3b_fp8 as native

FP8 = torch.float8_e4m3fn
# rows of the decode kernels (one token a request)
DECODE_ROWS = (1, 2, 4, 8)
# (rows, tokens a request) of the verify kernels: rows = requests x tokens
VERIFY = frozenset({(2, 2), (3, 3), (4, 2), (4, 4), (6, 3), (8, 2), (8, 4), (8, 8)})
# speculative tokens the verify kernels serve: 1 .. 7 (8 tokens a request)
MAX_SPEC_TOKENS = 7
# rows of the MTP prologue kernel
MTP_ROWS = (1, 2, 3, 4, 6, 8)
# kernel-side ids of the MTP drafter's layer and prologue
MTP_LAYER_ID, MTP_PROLOGUE_ID = 1000, 2000
_DTYPES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}


def config_reasons(vllm_config) -> list[str]:
    """Stage-1 checks the ``MonoModelSpec`` data fields do not express."""
    cc, spec = vllm_config.cache_config, vllm_config.speculative_config
    mc = vllm_config.model_config
    dtype = _DTYPES.get(mc.dtype)
    checks = (
        # activations, KV cache and conv state in one dtype (no fp16 / bf16 mix)
        (
            cc.mamba_cache_dtype not in ("auto", dtype),
            f"conv state dtype {cc.mamba_cache_dtype} (the model dtype only)",
        ),
        (
            cc.mamba_ssm_cache_dtype not in ("auto", "float32"),
            f"recurrent state dtype {cc.mamba_ssm_cache_dtype} (float32 only)",
        ),
        (
            spec is not None and spec.method != "mtp",
            f"speculative method {spec.method if spec else None!r} (mtp only)",
        ),
        (
            spec is not None
            and not 1 <= spec.num_speculative_tokens <= MAX_SPEC_TOKENS,
            f"{spec.num_speculative_tokens if spec else 0} speculative tokens "
            f"(1 .. {MAX_SPEC_TOKENS})",
        ),
        (
            spec is not None and spec.enable_adaptive_verification,
            "adaptive verification",
        ),
        (
            spec is not None and spec.uses_dynamic_speculative_decoding(),
            "dynamic speculative decoding",
        ),
        # the executor is built by the model runner state (Model Runner V2; V1
        # is gone in newer vLLM, which has no such attribute)
        (
            not getattr(vllm_config, "use_v2_model_runner", True),
            "the V1 model runner (VLLM_USE_V2_MODEL_RUNNER=1)",
        ),
        (getattr(mc.hf_text_config, "layer_scale", False), "layer_scale"),
    )
    return [why for bad, why in checks if bad]


def _kv(attn) -> torch.Tensor:
    kv = attn.kv_cache
    return kv[0] if isinstance(kv, (list, tuple)) else kv


class Layer:
    """One decoder layer (``LayerKernel``). ``kid``: its kernel-side id (the
    scratch and mailbox slot) = the decoder layer index."""

    def __init__(self, layer: nn.Module, kid: int):
        self.layer, self.kid = layer, kid
        self.name = f"layer.{kid}"
        self.attn = layer.layer_type == "full_attention"
        # the key of this layer's metadata in the forward context
        self.prefix = (
            layer.self_attn.attn.layer_name if self.attn else layer.linear_attn.prefix
        )
        self.mailbox: tuple[int, int] | None = None

    def caches(self) -> list[torch.Tensor]:
        if self.attn:
            return [_kv(self.layer.self_attn.attn)]
        state = self.layer.linear_attn.kv_cache
        return [state[0], state[1]]

    def weights(self) -> list[torch.Tensor]:
        """The kernel's tensor list: norms, router, shared gate, the mixer's
        output projection, routed and shared experts, then the mixer."""
        layer, mlp = self.layer, self.layer.mlp
        experts = getattr(mlp.experts, "routed_experts", mlp.experts)
        mixer = layer.self_attn if self.attn else layer.linear_attn
        out = mixer.o_proj if self.attn else mixer.out_proj
        t = [
            layer.input_layernorm.weight,
            layer.post_attention_layernorm.weight,
            mlp.gate.weight,
            mlp.shared_expert_gate.weight,
            out.weight,
            out.weight_scale,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            mlp.shared_expert.gate_up_proj.weight,
            mlp.shared_expert.gate_up_proj.weight_scale,
            mlp.shared_expert.down_proj.weight,
            mlp.shared_expert.down_proj.weight_scale,
        ]
        if self.attn:
            return t + [
                mixer.qkv_proj.weight,
                mixer.qkv_proj.weight_scale,
                mixer.q_norm.weight,
                mixer.k_norm.weight,
            ]
        return t + [
            mixer.in_proj_qkvz.weight,
            mixer.in_proj_qkvz.weight_scale,
            mixer.in_proj_ba.weight,
            mixer.in_proj_ba.weight_scale,
            mixer.conv1d.weight,
            mixer.A_log,
            mixer.dt_bias,
            mixer.norm.weight,
        ]

    def weight_reasons(self) -> list[str]:
        """Why the loaded layer cannot run the kernel (empty: it can): fp8
        per-tensor linears and experts, norms and router in the model dtype
        (float16 or bfloat16). The kernel checks every shape and stride again
        when the layer is bound."""
        where = self.name
        try:
            t = self.weights()
        except AttributeError as e:
            return [f"{where}: not a Qwen3.5 MoE decoder layer ({e})"]
        reasons: list[str] = []
        # (norm, norm, router, shared gate, out, scale, w13, scale, w2, scale,
        #  shared gate_up, scale, shared down, scale, mixer ...)
        if any(w.dtype != FP8 for w in (t[4], t[6], t[8], t[10], t[12], t[14])):
            reasons.append(f"{where}: linear or expert weights other than fp8 e4m3")
        if any(s.numel() != 1 for s in (t[5], t[11], t[13], t[15])):
            reasons.append(f"{where}: fp8 scales other than per-tensor")
        experts = self.layer.mlp.experts
        routed = getattr(experts, "routed_experts", experts)
        if t[7].numel() != routed.w13_weight.shape[0]:
            reasons.append(f"{where}: expert scales other than one per expert")
        dtypes = {w.dtype for w in (t[0], t[1], t[2])}
        if len(dtypes) != 1 or dtypes - {torch.float16, torch.bfloat16}:
            reasons.append(
                f"{where}: norms or router other than one float16 / bfloat16"
            )
        return reasons

    def bind(self) -> None:
        """Registers the weights and the current caches (registering a layer
        again only updates its pointers)."""
        assert self.mailbox is not None, "bind before setup_peer"
        native.register_layer(
            self.kid, self.attn, self.mailbox, self.weights() + self.caches()
        )

    def _metadata(self, md, verify: bool):
        m = md[self.prefix]
        if self.attn:
            return m.block_table, m.seq_lens, m.slot_mapping
        if verify:
            return m.spec_state_indices_tensor, m.num_accepted_tokens, None
        return m.non_spec_state_indices_tensor, None, None

    def launch(
        self,
        attn_metadata,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's (hidden_states, residual) out, like the stock layer's
        forward. A decode step or a verify step: ``is_decode_step`` checked the
        metadata and the width."""
        q = _tokens_per_request(attn_metadata, self)
        if residual is None:
            # layer 0: the stock layer takes the input as the residual
            residual = torch.zeros_like(hidden_states)
        out = torch.empty_like(hidden_states)
        res = torch.empty_like(hidden_states)
        m0, m1, m2 = self._metadata(attn_metadata, q > 1)
        if q > 1:
            served = native.decode_layer_spec(
                self.kid, q, hidden_states, residual, out, res, positions, m0, m1, m2
            )
            assert served, f"no verify kernel for {hidden_states.shape[0]} rows x {q}"
        else:
            native.decode_layer(
                self.kid, hidden_states, residual, out, res, positions, m0, m1, m2
            )
        return out, res


def _tokens_per_request(md, layer: "Layer") -> int:
    """1 for a decode step, else the tokens a request verifies."""
    m = md[layer.prefix]
    if layer.attn:
        return int(m.max_query_len)
    return int(m.spec_state_indices_tensor.size(-1)) if m.num_spec_decodes else 1


def step_tokens(md, gdn_prefix: str, attn_prefix: str, rows: int) -> int | None:
    """Tokens a request of a served step: 1 for a pure one-token decode step of
    ``rows`` rows, q for a pure verify step of whole requests of q tokens filling
    ``rows`` rows; None for any other step. The metadata fields are host fields,
    the same on every TP rank."""
    if not isinstance(md, dict):
        return None
    g: Any = md.get(gdn_prefix)
    a: Any = md.get(attn_prefix)
    if g is None or a is None or g.num_prefills:
        return None
    if g.num_spec_decodes:
        q = int(a.max_query_len)
        s = g.spec_state_indices_tensor
        if g.num_decodes or s is None or s.size(-1) != q:
            return None
        if g.uniform_spec_sequence_length != q:
            return None
        if rows % q or g.num_spec_decodes * q > rows:
            return None
        return q if (rows, q) in VERIFY else None
    if rows not in DECODE_ROWS or not 1 <= g.num_decodes <= rows:
        return None
    return 1 if a.max_query_len == 1 else None


class MtpPrologue:
    """``fc([norm_e(e); norm_h(h)])`` of the MTP predictor on ``[e; h]``: one
    kernel for 1, 2, 3, 4, 6 or 8 rows."""

    def __init__(self, predictor: nn.Module, kid: int):
        self.kid, self.name = kid, "mtp.prologue"
        self.norm_e = predictor.pre_fc_norm_embedding
        self.norm_h = predictor.pre_fc_norm_hidden
        self.fc = predictor.fc
        self.mailbox: tuple[int, int] | None = None

    def weights(self) -> list[torch.Tensor]:
        return [
            self.norm_e.weight,
            self.norm_h.weight,
            self.fc.weight,
            self.fc.weight_scale,
        ]

    def bind(self, rank: int) -> None:
        assert self.mailbox is not None, "bind before setup_peer"
        native.register_mtp(self.kid, self.mailbox, self.weights(), rank)

    def launch(self, embeds: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        x = torch.cat([embeds, hidden], dim=-1)
        out = x.new_empty(x.shape[0], hidden.shape[-1])
        served = native.mtp_prologue(self.kid, x, out)
        assert served, f"no MTP prologue kernel for {x.shape[0]} rows"
        return out


class CandidateExchange:
    """The k largest logits of this rank's vocabulary shard, swapped with the
    peer's (``shard_topk``) instead of all-gathering the logits."""

    def __init__(self, mailboxes: native.Mailboxes, rank: int):
        self.mailboxes, self.rank = mailboxes, rank
        self.max_k = native.shard_topk_max_k()

    def exchange(self, vals, idx, shard, k: int) -> None:
        native.shard_topk(vals, idx, shard, k, self.rank, self.mailboxes.extra())


def draft_tokens(md, attn_prefix: str, rows: int, q: int) -> int | None:
    """The MTP drafter's pass: q for its first pass of a verify step (the
    target's shape, q tokens a request), 1 for the later one-token passes. Only
    the drafter's attention metadata is seen here: a batch of short prompts of at
    most q tokens can look like a verify step. Its drafts may then be wrong,
    which costs acceptance, never correctness (the target verifies them), and
    the kernels stay within the step's rows."""
    if not isinstance(md, dict):
        return None
    a: Any = md.get(attn_prefix)
    if a is None or a.num_prefill_tokens:
        return None
    if a.max_query_len == 1 and a.num_decode_tokens <= rows:
        return 1
    if q > 1 and a.max_query_len == q and rows % q == 0:
        return q
    return None


class Runtime:
    """``ModelRuntime``: built by the plugin after the weights load."""

    def __init__(self, backbone: nn.Module, rank: int, world: int, cpu_group: Any):
        native.ops()
        self.rank, self.world, self.group = rank, world, cpu_group
        self.layers = {
            i: Layer(backbone.layers[i], i)
            for i in range(backbone.start_layer, backbone.end_layer)
        }
        if not self.layers:
            raise RuntimeError(
                "Qwen3.5 mono decode: no decoder layer to replace in "
                f"{type(backbone).__name__}"
            )
        kinds = {k.attn for k in self.layers.values()}
        if kinds != {True, False}:
            raise RuntimeError(
                "Qwen3.5 mono decode: expected GatedDeltaNet and full-attention layers"
            )
        self.gdn_prefix = next(k.prefix for k in self.layers.values() if not k.attn)
        self.attn_prefix = next(k.prefix for k in self.layers.values() if k.attn)
        self.mailboxes: native.Mailboxes | None = None
        # the MTP drafter (``attach_drafter``) and the candidate exchange
        self.draft_layers: dict[int, Layer] = {}
        self.prologue: MtpPrologue | None = None
        self.q = 1
        self.candidates: CandidateExchange | None = None

    def attach_drafter(self, predictor: nn.Module, q: int) -> None:
        """Runs the MTP predictor's layer and prologue on the kernels too
        (``q``: tokens a request of a verify step)."""
        if len(predictor.layers) != 1 or self.prologue is not None:
            raise RuntimeError(
                "Qwen3.5 mono decode: one MTP drafter of one layer only"
            )
        self.draft_layers = {0: Layer(predictor.layers[0], MTP_LAYER_ID)}
        self.draft_layers[0].name = "mtp.layer"
        self.prologue = MtpPrologue(predictor, MTP_PROLOGUE_ID)
        self.q = q

    def _all(self) -> list["Layer"]:
        return [*self.layers.values(), *self.draft_layers.values()]

    def draft_prologue(self, embeds: torch.Tensor, hidden: torch.Tensor):
        assert self.prologue is not None
        return self.prologue.launch(embeds, hidden)

    def is_draft_step(self, attn_metadata, rows: int) -> bool:
        """The drafter's pass the kernels serve: its first pass of a verify step
        (the target's rows) or a later one-token pass."""
        if not self.draft_layers or rows not in MTP_ROWS:
            return False
        kind = draft_tokens(attn_metadata, self.draft_layers[0].prefix, rows, self.q)
        if kind is None:
            return False
        if kind == 1:
            return rows in DECODE_ROWS
        return kind == self.q and (rows, kind) in VERIFY

    def weight_reasons(self) -> list[str]:
        return [r for k in self._all() for r in k.weight_reasons()]

    def setup_peer(self) -> None:
        names = [k.name for k in self._all()]
        if self.prologue is not None:
            names.append(self.prologue.name)
        self.mailboxes = native.Mailboxes(
            names, self.rank, self.group, native.lmhead_mbox_bytes()
        )
        for k in self._all():
            k.mailbox = self.mailboxes.mailbox(k.name)
        if self.prologue is not None:
            self.prologue.mailbox = self.mailboxes.mailbox(self.prologue.name)
        self.candidates = CandidateExchange(self.mailboxes, self.rank)

    def caches(self) -> list[torch.Tensor]:
        return [c for k in self._all() for c in k.caches()]

    def bind(self) -> None:
        for k in self._all():
            k.bind()
        if self.prologue is not None:
            self.prologue.bind(self.rank)

    def is_decode_step(self, attn_metadata, rows: int) -> bool:
        """Pure decode or pure verify step the kernels serve (host metadata
        only, identical on every TP rank: the kernels' mailboxes need every rank
        on one path)."""
        return (
            step_tokens(attn_metadata, self.gdn_prefix, self.attn_prefix, rows)
            is not None
        )

    def health(self) -> torch.Tensor:
        return native.health(-1)
