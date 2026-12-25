# SPDX-License-Identifier: Apache-2.0
"""Model registry: discovers every ``MonoModelSpec``.

Two sources, merged by spec name:

- the repo's own ``models/<name>/`` folders (installed as
  ``vllm_xpu_mono_kernels.models.<name>``), each exporting ``SPEC`` or ``SPECS``;
- the ``vllm_xpu_mono_kernels.models`` entry-point group, so another team can ship a
  model in its own package (``name = "pkg.module:SPEC"``) without touching
  this repo.

Discovery imports only the spec modules (no torch library is loaded).
"""

import importlib
import logging
import pkgutil
from collections.abc import Iterable
from importlib.metadata import entry_points

from .spec import API_VERSION, MonoModelSpec

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "vllm_xpu_mono_kernels.models"

_specs: dict[str, MonoModelSpec] | None = None


def register_model_spec(spec: MonoModelSpec) -> None:
    """Adds a spec at runtime (tests, notebooks). Same name: replaced."""
    _validate(spec)
    specs()[spec.name] = spec


def _validate(spec: MonoModelSpec) -> None:
    if spec.api_version != API_VERSION:
        raise ValueError(
            f"vllm-xpu-mono-kernels model {spec.name}: api_version {spec.api_version}, "
            f"this core implements {API_VERSION}")
    if not spec.architectures or not spec.runtime or not spec.ops:
        raise ValueError(
            f"vllm-xpu-mono-kernels model {spec.name}: architectures, runtime and "
            "ops are required")


def _builtin() -> Iterable[MonoModelSpec]:
    from . import models

    for info in pkgutil.iter_modules(models.__path__):
        if not info.ispkg or info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"{models.__name__}.{info.name}")
        except Exception as e:  # a broken model must not break the others
            logger.warning("vllm-xpu-mono-kernels: skipping model %s: %s", info.name, e)
            continue
        specs_attr = getattr(mod, "SPECS", None)
        if specs_attr is not None:
            for spec in specs_attr:
                if isinstance(spec, MonoModelSpec):
                    yield spec
            continue
        spec = getattr(mod, "SPEC", None)
        if isinstance(spec, MonoModelSpec):
            yield spec


def _external() -> Iterable[MonoModelSpec]:
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            spec = ep.load()
        except Exception as e:
            logger.warning("vllm-xpu-mono-kernels: skipping model entry point %s: %s",
                           ep.name, e)
            continue
        if isinstance(spec, MonoModelSpec):
            yield spec


def specs() -> dict[str, MonoModelSpec]:
    """name -> spec of every discovered model (cached)."""
    global _specs
    if _specs is None:
        found: dict[str, MonoModelSpec] = {}
        for spec in (*_builtin(), *_external()):
            try:
                _validate(spec)
            except ValueError as e:
                logger.warning("%s", e)
                continue
            if spec.name in found:
                logger.warning("vllm-xpu-mono-kernels: model %s registered twice; "
                               "keeping the first", spec.name)
                continue
            found[spec.name] = spec
        _specs = found
    return _specs


def get(name: str) -> MonoModelSpec:
    try:
        return specs()[name]
    except KeyError:
        raise KeyError(
            f"vllm-xpu-mono-kernels: no model {name!r} (known: {', '.join(specs())})"
        ) from None


def for_architecture(arch: str) -> list[MonoModelSpec]:
    return [s for s in specs().values() if arch in s.architectures]


def architectures() -> dict[str, str]:
    """arch -> the vLLM base class every spec of that arch extends. All specs
    of one architecture must extend the same class."""
    out: dict[str, str] = {}
    for spec in specs().values():
        for arch, base in spec.architectures.items():
            if out.setdefault(arch, base) != base:
                raise ValueError(
                    f"vllm-xpu-mono-kernels: models disagree on the vLLM class of "
                    f"{arch}: {out[arch]} vs {base} ({spec.name})")
    return out


def load(path: str):
    """Imports "module:attr" (or a module)."""
    module, _, attr = path.partition(":")
    mod = importlib.import_module(module)
    return getattr(mod, attr) if attr else mod
