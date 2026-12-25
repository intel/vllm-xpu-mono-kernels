# vllm-xpu-mono

Out-of-tree vLLM XPU plugin for specialized (mono) decode kernels, aligned with
vLLM RFC #60904. Each model family lives in `models/<model>/`. Each
variant builds its own `libmono_<variant>.so` and registers ops under
`torch.ops.xpu_mono_<variant>` (no `_xpu_C` dependency).

## Models

| Variant | Target | Status | Dynamic decode rows |
|---|---|---|---|
| `qwen3_moe_235b_mxfp4_tp4_xe3p` | Qwen3-235B-A22B MXFP4, TP4, Xe3p (CRI) | `active` | `1, 2, 4, 8, 16` (larger batches & prefill run stock) |
| `qwen3_moe_30b_mxfp8_tp1_xe3p` | Qwen3-30B-A3B MXFP8 (FP8 attn), TP1, Xe3p (CRI) | `active` | `1, 2, 4, 8` (larger batches & prefill run stock) |

## Layout

```
vllm_xpu_mono/
  spec.py                  # MonoModelSpec (incl. supported_features) + Protocols
  registry.py              # discovers SPEC/SPECS and entry points
  loader.py                # loads libmono_<variant>.so -> torch.ops.xpu_mono_<variant>
  vllm_plugin/             # vllm.general_plugins entry point (xpu_mono)
    __init__.py            #   register()
    provider.py            #   MonoModelSpec -> vLLM DecodeProvider
    config.py              #   Stage-1 static gates (common + per-spec)
    decode.py              #   Per-step dynamic plan() / Step.layer(i) / stats()
    guards.py              #   tp_agree, bind_reasons, FailStop
models/
  qwen3_moe/
    __init__.py            #   SPECS
    build.json, CMakeLists.txt  # all variants of this model family
    mono_235b_mxfp4/       # 235B MXFP4 TP4
      ops.py               # PyTorch operator wrappers
      runtime.py           # vLLM model and layer integration
      csrc/                # bindings, interface and xe_3p/ kernels
    mono_30b_mxfp8/        # 30B MXFP8 TP1 (same layout)
    tests/                 #   single-card & TP4 kernel tests
tests/
  test_vllm_plugin.py      # plugin <-> vLLM provider seam integration tests
```

## Build & Install

Build in your vLLM environment with its existing **PyTorch XPU**. For a fresh
environment, set `TORCH_VERSION` to the version required by vLLM and install:

```bash
python -m pip install "torch==$TORCH_VERSION" --index-url https://download.pytorch.org/whl/xpu
```

Native builds require Python >= 3.10, setuptools >= 64, CMake >= 3.26, Ninja,
Intel DPC++ (`icpx` >= 2026.2) and the kernel sources:

```bash
export VLLM_XPU_KERNELS_SRC=/path/to/vllm-xpu-kernels
# Set CUTLASS_SYCL_SRC if not using $VLLM_XPU_KERNELS_SRC/.deps/cutlass-sycl-src
MONO_ARCHS=xe3p python -m pip install --no-build-isolation --no-deps -e .

# Verify both libraries load without starting vLLM.
python - <<'PY'
from vllm_xpu_mono.models.qwen3_moe.mono_235b_mxfp4 import ops as fp4
from vllm_xpu_mono.models.qwen3_moe.mono_30b_mxfp8 import ops as fp8
print(fp4.namespace(), fp8.namespace())
PY
```

### Architecture selection

`MONO_MODELS` selects model folders and `MONO_ARCHS` selects kernel ISAs
using the same names as `MonoModelSpec.isa`. Both accept comma- or semicolon-separated names. For direct CMake builds:

```bash
cmake -S . -B build-xe3p -DCMAKE_CXX_COMPILER=icpx -DMONO_ARCHS=xe3p
```

By default setuptools selects implementations whose required environment
variables are set; direct CMake selects all registered implementations.
Only `xe3p` kernels targeting CRI are currently registered. An unknown ISA is an
error, not a fallback to another architecture. Use a fresh build directory
when changing architecture sets. `MONO_AOT_DEVICES_<variant>` narrows a variant's
AOT device list (empty for JIT); it does not port a kernel to another GPU.

Each model has one `build.json` and one `CMakeLists.txt` across architectures.
Register each library in the model manifest with its `implementation` package, `isa` and optional
`requires_env`. In the model CMake file, guard variant-specific dependency
checks with `MONO_SELECTED_LIBRARIES` and call `mono_add_model_library`.
The helper loads `cmake/arch/<isa>.cmake` in function scope for
that target only. Device names such as `cri` are AOT targets, not ISA names.
Register matching runtime specs and device guards separately; building a library does
not enable dispatch on another platform.

## Usage with `vLLM`

Requires `vLLM` with the specialized decode provider seam
(`vllm/model_executor/specialized_decode.py`). Enable with `--monokernel` (and
ensure `VLLM_PLUGINS` includes `xpu_mono` or is unset):

```bash
VLLM_PLUGINS=xpu_mono vllm serve intel-ai/Qwen3-235B-A22B-Instruct-2507-MXFP4 \
  -tp 4 --block-size 64 --compilation-config '{"mode":0, "cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --monokernel
```

## Tests

Install pytest separately when using `--no-deps`. For CPU-only development,
leave the build variables unset and run `python -m pip install -e '.[test]'`
in an environment with CPU PyTorch. This installs no native libraries.

```bash
# Implementation package discovery (CPU)
pytest -v --import-mode=append --noconftest tests/test_implementations.py

# Plugin <-> vLLM seam integration tests (CPU)
pytest -v --import-mode=append --noconftest tests/test_vllm_plugin.py

# TP4 kernel + fault-injection tests (4x CRI)
cd models/qwen3_moe
PYTHONPATH=. MONO_Q3MOE_TP4_DEVICES=0,1,2,3 pytest -v --import-mode=append --noconftest tests/test_mono_q3moe_235b_mxfp4_tp4.py
```
