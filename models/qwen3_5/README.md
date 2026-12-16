# qwen3_5_35b_a3b_fp8_tp2_xe2

Qwen3.5 / Qwen3.6 35B-A3B MoE, online FP8 per-tensor weights, TP2 on two Xe2
(Battlemage, BMG-G31: 32 Xe cores) GPUs. Each decoder layer (GatedDeltaNet or
full attention, then the MoE with the shared expert) of a decode or MTP verify
step runs as one persistent kernel of 32 work-groups; both TP all-reduces run
inside the kernel through mailboxes in the peer GPU's memory (Level Zero IPC).
Every other step runs vLLM's layers.

Owner: `vllm-xpu`. Status: `active`. Spec: `__init__.py`.

## Supported deployments

Stage 1 (before any weight is allocated) refuses everything else with one
`ValueError` that lists every reason (`vllm_xpu_mono/vllm_plugin/config.py`,
this spec's data fields, and `runtime_35b_a3b_fp8.config_reasons`):

- Qwen3.5 MoE checkpoints with the 35B-A3B shapes (`SPEC.shapes`), TP2 on two
  BMG-G31 GPUs, Model Runner V2, no torch.compile, FULL decode graphs.
- float16 or bfloat16 activations, online `fp8_per_tensor` weights, a KV cache
  and conv state of the activations' dtype (no fp16 / bf16 mix), float32
  recurrent state, a block size that is a multiple of 64, `max_model_len` up to
  `mono_q35_max_context()`.
- No speculative decoding, or MTP with 1 .. 7 speculative tokens.
- Features not listed in `supported_features` are refused (default deny).

Stage 2 (loaded weights): fp8 e4m3 per-tensor linears and experts, one scale per
expert, norms and router in the model dtype. Stage 3 (at every KV cache bind):
the kernels check every weight and cache shape, dtype and stride.

## Steps

`Runtime.is_decode_step` serves a step when its GatedDeltaNet and attention
metadata (host fields, the same on every TP rank) say it is

- a pure one-token decode step of 1 / 2 / 4 / 8 rows, or
- a pure verify step of whole requests of q tokens filling the rows, with a
  verify kernel for (rows, q): 2x2, 3x3, 4x2, 4x4, 6x3, 8x2, 8x4, 8x8.

Prefill, mixed, wider and PIECEWISE steps, and steps before a KV cache is bound,
run vLLM's layers. Under FULL graphs the plan is baked in at capture; a replay
with fewer requests than its graph pads whole requests, which the kernels serve
like real ones.

## Fail-stop

Every in-kernel wait for the peer gives up after about 12 s. The rank records it
in its health words (`native_35b_a3b_fp8.health`, sticky: its later waits exit
at once) and goes on with garbage, so a stalled peer fails every rank instead of
hanging them. The plugin's `FailStop` (`vllm_xpu_mono/vllm_plugin/guards.py`)
reads the word each step and stops all TP ranks at the same step.

## MTP drafter and candidate sampling

With MTP the same executor also serves the drafter and the sampling (both are
optional parts of the runtime, `vllm_xpu_mono/spec.py`):

- the drafter's decoder layer and its pre-fc norms + fc prologue
  (`Runtime.attach_drafter`, `draft_layers`, `draft_prologue`, `is_draft_step`):
  its first pass of a verify step (the target's rows x q) and the later
  one-token passes of 1 / 2 / 3 / 4 / 6 / 8 rows. Its predicate sees only the
  drafter's attention metadata; a wrong draft costs acceptance, never
  correctness (the target verifies every draft).
- the vocabulary-parallel top-k candidates (`Runtime.candidates`,
  `shard_topk`): on a step of at most 8 rows whose requests are greedy or take a
  top-k within the kernel's limit and need nothing over the whole vocabulary
  (no logprobs, penalties, bad words, min_p, structured output, seed, ...), each
  rank sends its k best logits of its vocabulary shard instead of all-gathering
  the logits, and vLLM's sampler / rejection sampler run on the candidates. Any
  other step all-gathers the logits.

## Files

- `csrc_35b_a3b_fp8/`: op contracts (`mono_q35_interface.h`), device checks
  (`mono_q35_interface.cpp`), registration (`torch_bindings.cpp`) and the Xe2
  kernels (`xe_2/`). One translation unit per layer kind and dtype: two layer
  kernels in one device image run slower (code layout).
- `native_35b_a3b_fp8.py`: op wrappers, `platform_reasons`, the IPC mailboxes
  (dma-buf fds are passed over a unix socket, so no ptrace permission is needed).
- `runtime_35b_a3b_fp8.py`: `Runtime` (the `ModelRuntime`), one `Layer` per
  decoder layer, the MTP prologue and the candidate exchange, the step
  predicates, the extra Stage-1 checks.
- `tests/`: `test_mono_q35_{interface,layers,shard_topk}.py` (one card,
  `MONO_Q35_TEST_DEVICE`), `test_mono_q35_tp2.py` (two cards,
  `MONO_Q35_TP2_DEVICES`, mailboxes + fault injection), `bench_mono_q35.py`
  (device time per decoder layer at TP2).
