# SPDX-License-Identifier: Apache-2.0
"""vllm-xpu-mono: unified vLLM XPU plugin for mono decode kernels.

  pip install --no-build-isolation --no-deps -e .
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).parent.resolve()
MODELS = ROOT / "models"


def model_dirs() -> list[str]:
    return sorted(
        d.name
        for d in MODELS.iterdir()
        if (d / "__init__.py").exists() and not d.name.startswith("_")
    )


def models_to_build() -> list[str]:
    if os.environ.get("MONO_MODELS"):
        return [
            m
            for m in os.environ["MONO_MODELS"].replace(";", ",").split(",")
            if m
        ]
    out = []
    for m in model_dirs():
        cfg = MODELS / m / "build.json"
        if not (MODELS / m / "CMakeLists.txt").exists():
            continue
        need = (
            json.loads(cfg.read_text()).get("requires_env", [])
            if cfg.exists()
            else []
        )
        missing = [e for e in need if not os.environ.get(e)]
        if missing:
            print(f"vllm-xpu-mono: not building {m} (needs {', '.join(missing)})")
            continue
        out.append(m)
    return out


def model_libraries(model: str) -> list[str]:
    cfg = MODELS / model / "build.json"
    if cfg.exists():
        libs = json.loads(cfg.read_text()).get("libraries")
        if libs:
            return list(libs)
    return [model]


class ModelLibrary(Extension):
    def __init__(self, model: str, lib_name: str):
        super().__init__(
            f"vllm_xpu_mono.models.{model}.libmono_{lib_name}", sources=[]
        )
        self.model = model
        self.lib_name = lib_name


class CMakeBuild(build_ext):
    def run(self):
        build_dir = ROOT / "build"
        if self.extensions and not os.environ.get("VLLM_XPU_MONO_SKIP_BUILD"):
            build_dir.mkdir(exist_ok=True)
            models = ";".join(dict.fromkeys(e.model for e in self.extensions))
            subprocess.check_call([
                "cmake", "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
                "-DCMAKE_CXX_COMPILER=icpx", f"-DMONO_MODELS={models}",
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
packages += [f"vllm_xpu_mono.models.{m}" for m in model_dirs()]

setup(
    name="vllm-xpu-mono",
    version="0.2.0",
    packages=packages,
    package_dir={"vllm_xpu_mono.models": "models"},
    ext_modules=[
        ModelLibrary(m, lib)
        for m in models_to_build()
        for lib in model_libraries(m)
    ],
    cmdclass={"build_ext": CMakeBuild},
    entry_points={
        "vllm.general_plugins": [
            "xpu_mono = vllm_xpu_mono.vllm_plugin:register"
        ],
    },
    python_requires=">=3.10",
)
