# vLLM XPU Mono Kernels

`vllm-xpu-mono-kernels` is an out-of-tree vLLM plugin for specialized (mono) decode kernels on Intel XPU.

See [Supported Models](docs/supported_models.md) for hardware requirements,
quantization formats, tensor parallel sizes, and decode row counts.

## Build & Install

Build in your vLLM environment with its existing **PyTorch XPU**. For a fresh
environment, set `TORCH_VERSION` to the version required by vLLM and install:

```bash
python -m pip install "torch==$TORCH_VERSION" --index-url https://download.pytorch.org/whl/xpu
```

Native builds require Python >= 3.10, setuptools >= 64, CMake >= 3.26, Ninja,
Intel DPC++ (`icpx` >= 2026.2) and a [vLLM XPU Kernels](https://github.com/vllm-project/vllm-xpu-kernels) source checkout:

```bash
export VLLM_XPU_KERNELS_SRC=/path/to/vllm-xpu-kernels
# Set CUTLASS_SYCL_SRC if not using $VLLM_XPU_KERNELS_SRC/.deps/cutlass-sycl-src
MONO_ARCHS=xe3p python -m pip install --no-build-isolation --no-deps -e .

# Verify the Qwen3-MoE libraries load without starting vLLM.
python - <<'PY'
from vllm_xpu_mono_kernels.models.qwen3_moe.mono_235b_mxfp4 import ops as fp4
from vllm_xpu_mono_kernels.models.qwen3_moe.mono_30b_mxfp8 import ops as fp8
print(fp4.namespace(), fp8.namespace())
PY
```

## Usage with vLLM

Requires the specialized decode provider API from
[vLLM PR #74887](https://github.com/vllm-project/vllm/pull/74887). Enable with `--monokernel` (and
ensure `VLLM_PLUGINS` includes `xpu_mono` or is unset):

```bash
VLLM_PLUGINS=xpu_mono vllm serve intel-ai/Qwen3-235B-A22B-Instruct-2507-MXFP4 \
  -tp 4 --block-size 64 --compilation-config '{"mode":0, "cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --monokernel
```

## Development

### Project Layout

- `vllm_xpu_mono_kernels/` defines model specs, discovers implementations, and loads native libraries.
- `vllm_xpu_mono_kernels/vllm_plugin/` registers decode providers and handles dispatch.
- `models/<model>/` contains the build manifest, implementations, and kernel tests.
- `tests/` covers package discovery and vLLM integration.

Each variant builds its own `libmono_<variant>.so` and registers operators under
`torch.ops.xpu_mono_<variant>` without depending on `_xpu_C`.

### Architecture Selection

`MONO_MODELS` selects model folders and `MONO_ARCHS` selects kernel ISAs
using the same names as `MonoModelSpec.isa`. Both accept comma- or semicolon-separated names. For direct CMake builds:

```bash
cmake -S . -B build-xe3p -DCMAKE_CXX_COMPILER=icpx -DMONO_ARCHS=xe3p
```

By default setuptools selects implementations whose required environment
variables are set; direct CMake selects all registered implementations.
Each implementation is compiled and linked independently. The `xe3p` profile
uses `-fsycl-targets=intel_gpu_cri`. Set `MONO_AOT_DEVICES_<variant>` to an
empty string for JIT. Use a fresh build directory when changing architectures.

### Adding a Model

Each model has one `build.json` and one `CMakeLists.txt` across architectures.
Register each library in the model manifest with its `implementation` package, `isa` and optional
`requires_env`. In the model CMake file, guard variant-specific dependency
checks with `MONO_SELECTED_LIBRARIES` and call `mono_add_model_library`.
The helper loads `cmake/arch/<isa>.cmake` in function scope for
that target only. Set `MONO_SYCL_TARGET` in the ISA profile.
Register matching runtime specs and device guards separately; building a library does
not enable dispatch on another platform.
Document the configuration in [Supported Models](docs/supported_models.md).

### Tests

Install pytest separately when using `--no-deps`. For CPU-only development,
leave the build variables unset and run `python -m pip install -e '.[test]'`
in an environment with CPU PyTorch. This installs no native libraries.

```bash
# Implementation package discovery (CPU)
pytest -v --import-mode=append --noconftest tests/test_implementations.py

# Plugin integration (CPU, requires the vLLM provider API above)
pytest -v --import-mode=append --noconftest tests/test_vllm_plugin.py

# TP4 kernel + fault-injection tests (4x CRI)
cd models/qwen3_moe
PYTHONPATH=. MONO_Q3MOE_TP4_DEVICES=0,1,2,3 pytest -v --import-mode=append --noconftest tests/test_mono_q3moe_235b_mxfp4_tp4.py
```
