# SPDX-License-Identifier: Apache-2.0
"""Load each implementation's shared library next to its ops module."""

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
                f"vllm-xpu-mono-kernels: libmono_{name}.so is not built (build with "
                f"MONO_MODELS including {Path(package_file).parent.parent.name})")
        torch.ops.load_library(str(lib))
        _loaded.add(name)
    return getattr(torch.ops, ns)
