# SPDX-License-Identifier: Apache-2.0
"""One folder per model / scenario (installed as ``vllm_xpu_mono.models``).

Each folder ``<model>_<isa>/`` holds everything of one implementation and is
owned, built, tested, released and retired on its own:

  __init__.py      SPEC = MonoModelSpec(...)  (identity, what it serves)
  build.json       build requirements (isa, required env, AOT default)
  CMakeLists.txt   mono_add_model_library(NAME <model> ...)
  csrc/            kernels + op registration (MONO_TORCH_LIBRARY)
  native.py        loads libmono_<model>.so: platform_reasons(), max_context()
  runtime.py       ModelRuntime: vLLM layer -> kernel, peer, step check
  tests/           kernel tests (pytest models/<model>/tests)
  README.md        scope, status, results, owner
"""
