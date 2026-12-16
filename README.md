# vllm-xpu-mono

Out-of-tree vLLM XPU plugin for specialized (mono) decode kernels, aligned with
vLLM RFC #60904. Each model lives in `models/<model>_<isa>/`, builds an
independent `libmono_<model>.so`, and registers its ops in its own namespace
`torch.ops.xpu_mono_<model>` (no `_xpu_C` dependency).

## Models

| Model folder | Target | Status | Dynamic decode rows |
|---|---|---|---|
| `qwen3_5_35b_a3b_fp8_tp2_xe2` | Qwen3.5 / Qwen3.6 35B-A3B MoE (online FP8 per-tensor), TP2, Xe2 (B70) | `active` | `1, 2, 4, 8` decode and MTP verify steps of 2x2 .. 8x8 rows x tokens (larger batches & prefill run stock) |

## Layout

```
vllm_xpu_mono/
  spec.py                  # MonoModelSpec (incl. supported_features) + Protocols
  registry.py              # discovers models/*/SPEC and entry points
  native.py                # loads libmono_<model>.so -> torch.ops.xpu_mono_<model>
  vllm_plugin/             # vllm.general_plugins entry point (xpu_mono)
    __init__.py            #   register()
    provider.py            #   MonoModelSpec -> vLLM DecodeProvider
    config.py              #   Stage-1 static gates (common + per-spec)
    decode.py              #   Per-step dynamic plan() / Step.layer(i) / stats()
    guards.py              #   tp_agree, bind_reasons, FailStop
models/
  <family>/                # one folder per model family (mirrors vllm/models/<family>)
    __init__.py            #   SPEC (or SPECS)
    build.json, CMakeLists.txt
    csrc_<variant>/        #   SYCL kernels + op registration of one variant
    native_<variant>.py, runtime_<variant>.py  #   op wrappers & vLLM ModelRuntime
    tests/                 #   kernel tests
tests/
  test_vllm_plugin.py      # plugin <-> vLLM provider seam integration tests
```

## Build & Install

Requires Intel DPC++ (`icpx`) and PyTorch XPU. Each model folder lists what else
it needs in its `build.json` (`requires_env`: environment variables such as the
path of a source checkout it builds against); a model whose requirements are
missing is skipped. `MONO_MODELS=<folder>[,<folder>...]` builds only those
folders (`qwen3_5` needs nothing else: plain SYCL + joint_matrix, DPC++ 2026.1 or newer).

```bash
pip install --no-build-isolation --no-deps -e .
```

## Usage with vLLM

Requires a vLLM with the specialized decode provider seam
(`vllm/model_executor/specialized_decode.py`). Enable with `--monokernel` (and
ensure `VLLM_PLUGINS` includes `xpu_mono` or is unset):

```bash
VLLM_PLUGINS=xpu_mono vllm serve <model> <the model's deployment flags> --monokernel
```

## Tests

```bash
# Plugin <-> vLLM seam integration tests (CPU)
pytest -v --noconftest tests/test_vllm_plugin.py
```

```bash
# Qwen3.5 35B-A3B FP8 TP2: single-card kernel tests, then TP2 + fault injection (2x B70)
cd models/qwen3_5
PYTHONPATH=. MONO_Q35_TEST_DEVICE=0 pytest -v --noconftest tests/test_mono_q35_interface.py tests/test_mono_q35_layers.py tests/test_mono_q35_shard_topk.py
PYTHONPATH=. MONO_Q35_TP2_DEVICES=0,1 pytest -v --noconftest tests/test_mono_q35_tp2.py

# End to end (two B70 GPUs, a vLLM with the provider seam, a Qwen3.6-35B-A3B checkpoint)
VLLM_XPU_MONO_TEST_MODEL=<path> PYTHONPATH=. pytest -v --noconftest tests/test_e2e_q35.py
```

Each model folder has its own README with its supported deployments.
