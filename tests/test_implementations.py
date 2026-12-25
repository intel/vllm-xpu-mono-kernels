# SPDX-License-Identifier: Apache-2.0
"""Check that model registration and packaging agree without requiring a GPU."""

import json
from pathlib import Path

import pytest

from vllm_xpu_mono_kernels import loader, registry


MODELS = Path(__file__).parents[1] / "models"


@pytest.mark.parametrize("manifest", sorted(MODELS.glob("*/build.json")))
def test_implementation_packages(manifest):
    model = manifest.parent.name
    for name, cfg in json.loads(manifest.read_text())["libraries"].items():
        spec = registry.specs()[name]
        package = f"vllm_xpu_mono_kernels.models.{model}.{cfg['implementation']}"
        assert spec.package == package
        assert spec.isa == cfg["isa"]
        assert spec.runtime == f"{package}.runtime:Runtime"
        ops = registry.load(spec.ops)
        assert ops.NAME == name
        assert ops.__package__ == package


def test_loader_looks_next_to_ops(tmp_path):
    package = tmp_path / "implementation"
    package.mkdir()
    module = str(package / "ops.py")
    (tmp_path / "libmono_example.so").touch()
    assert loader.library_path(module, "example") is None
    library = package / "libmono_example.cpython-312-x86_64-linux-gnu.so"
    library.touch()
    assert loader.library_path(module, "example") == library
