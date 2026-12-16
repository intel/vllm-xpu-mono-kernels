# SPDX-License-Identifier: Apache-2.0
"""Loading a model folder's native library.

Each model builds ``libmono_<name>.so`` into its own package directory and
registers its ops in its own namespace ``torch.ops.xpu_mono_<name>``, so
models are installed, loaded and removed independently and never clash."""

from pathlib import Path

import torch

_loaded: set[str] = set()


def library_path(package_file: str, name: str) -> Path | None:
    libs = sorted(Path(package_file).parent.glob(f"libmono_{name}*.so"))
    return libs[0] if libs else None


def load_ops(package_file: str, name: str):
    """``torch.ops.xpu_mono_<name>`` (loads the library once); raises
    ImportError when the model's library was not built."""
    ns = f"xpu_mono_{name}"
    if name not in _loaded:
        lib = library_path(package_file, name)
        if lib is None:
            raise ImportError(
                f"vllm-xpu-mono: libmono_{name}.so is not built (build with "
                f"MONO_MODELS including {name})")
        torch.ops.load_library(str(lib))
        _loaded.add(name)
    return getattr(torch.ops, ns)
