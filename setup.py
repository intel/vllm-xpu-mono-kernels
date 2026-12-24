# SPDX-License-Identifier: Apache-2.0
"""vllm-xpu-mono: unified vLLM XPU plugin for mono decode kernels.

  VLLM_XPU_KERNELS_SRC=/path/to/vllm-xpu-kernels pip install --no-build-isolation --no-deps -e .
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).parent.resolve()
MODELS = ROOT / "models"


def selection(key):
    return {v.strip() for v in os.getenv(key, "").replace(";", ",").split(",") if v.strip()}


def extensions():
    models = selection("MONO_MODELS")
    architectures = {p.lower() for p in selection("MONO_ARCHS")}
    result = []
    available = set()
    for path in sorted(MODELS.glob("*/build.json")):
        model = path.parent.name
        if models and model not in models:
            continue
        for lib, cfg in json.loads(path.read_text())["libraries"].items():
            arch = cfg["isa"]
            available.add(arch)
            if architectures and arch not in architectures:
                continue
            missing = [e for e in cfg.get("requires_env", []) if not os.getenv(e)]
            if missing and not (architectures or models):
                print(f"vllm-xpu-mono: skipping {lib} (needs {', '.join(missing)})")
                continue
            if missing and not os.getenv("VLLM_XPU_MONO_SKIP_BUILD"):
                raise ValueError(f"{lib} needs {', '.join(missing)}")
            result.append(ModelLibrary(model, cfg["implementation"], lib))
    if architectures - available:
        raise ValueError(f"Unregistered architectures: {sorted(architectures - available)}")
    if not result and (models or architectures):
        raise ValueError("No matching mono kernel implementations")
    return result


class ModelLibrary(Extension):
    def __init__(self, model: str, implementation: str, lib_name: str):
        super().__init__(
            f"vllm_xpu_mono.models.{model}.{implementation}.libmono_{lib_name}", sources=[]
        )
        self.lib_name = lib_name


class CMakeBuild(build_ext):
    def run(self):
        build_dir = ROOT / "build"
        if self.extensions and not os.environ.get("VLLM_XPU_MONO_SKIP_BUILD"):
            build_dir.mkdir(exist_ok=True)
            libs = ";".join(e.lib_name for e in self.extensions)
            subprocess.check_call([
                "cmake", "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
                "-DCMAKE_CXX_COMPILER=icpx", "-DMONO_MODELS=", "-DMONO_ARCHS=",
                f"-DMONO_LIBRARIES={libs}",
            ])
            jobs = os.environ.get("MAX_JOBS", str(os.cpu_count() or 8))
            subprocess.check_call(["cmake", "--build", str(build_dir), "-j", jobs])
        super().run()

    def build_extension(self, ext):
        lib = ROOT / "build" / "models" / ext.lib_name / f"libmono_{ext.lib_name}.so"
        if not lib.exists():
            raise RuntimeError(f"vllm-xpu-mono: {lib} was not built")
        dest = Path(self.get_ext_fullpath(ext.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lib, dest)


packages = [
    "vllm_xpu_mono",
    "vllm_xpu_mono.vllm_plugin",
    "vllm_xpu_mono.models",
]
packages.extend(
    f"vllm_xpu_mono.models.{pkg}"
    for pkg in find_packages(
        where=str(MODELS), exclude=("_*", "tests", "tests.*", "*.tests", "*.tests.*")
    )
)

setup(
    name="vllm-xpu-mono",
    version="0.1.0",
    packages=packages,
    package_dir={"vllm_xpu_mono.models": "models"},
    ext_modules=extensions(),
    cmdclass={"build_ext": CMakeBuild},
    entry_points={
        "vllm.general_plugins": [
            "xpu_mono = vllm_xpu_mono.vllm_plugin:register"
        ],
    },
    python_requires=">=3.10",
)
