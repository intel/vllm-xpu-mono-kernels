# SPDX-License-Identifier: Apache-2.0
"""The model-level contract of vllm-xpu-mono-kernels.

Each package under ``models/`` represents a model family. Its ``__init__.py``
exports a ``MonoModelSpec`` as ``SPEC`` or multiple variants as ``SPECS``. The
core (``vllm_xpu_mono_kernels.vllm_plugin``) is model-agnostic: it reads the spec to

1. decide which vLLM architectures to override (``architectures``),
2. refuse deployments the model cannot serve (the data fields, plus
   ``extra_config_reasons``), before any weight is allocated,
3. build the model's ``ModelRuntime`` after load (``runtime``), and
4. route each decoder layer to the runtime on the steps it serves.

Everything model-specific (kernels, op ABI, tensor lists, peer memory,
metadata) lives in the model folder behind ``ModelRuntime`` / ``LayerKernel``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import torch

API_VERSION = 1

Status = Literal["active", "experimental", "deprecated"]


@dataclass(frozen=True)
class MonoModelSpec:
    # identity -------------------------------------------------------------
    name: str
    """Unique variant identifier, independent of the model folder name."""
    description: str
    owner: str
    status: Status = "active"
    """``active``: selected automatically when the switch is on.
    ``experimental``: only when requested by name
    (``{"xpu_mono_decode": "<name>"}``). ``deprecated``: still selectable,
    logs a warning (the exit path of the model lifecycle)."""
    api_version: int = API_VERSION

    # what it overrides ----------------------------------------------------
    architectures: Mapping[str, str] = field(default_factory=dict)
    """vLLM architecture -> the vLLM class to extend ("module:Class")."""
    model_state: Literal["default", "mamba_hybrid"] = "default"
    """The vLLM MRV2 ModelState the mono state extends."""

    # what it serves (data-driven refusal, stage 1) ------------------------
    isa: str = ""  # Matches the variant ISA in build.json.
    tp_sizes: tuple[int, ...] = ()
    dtypes: tuple[str, ...] = ()  # model dtypes, e.g. ("float16", "bfloat16")
    quantizations: tuple[str, ...] | None = None  # None: not checked here
    kv_cache_dtypes: tuple[str, ...] = ("auto",)  # "model" = the model dtype
    shapes: Mapping[str, Any] = field(default_factory=dict)
    """hf_text_config attributes that must match exactly."""
    block_size_multiple: int = 1
    decode_rows: tuple[int, ...] = (1, 2, 4, 8)
    spec_decode: bool = False  # speculative decoding served
    supported_features: frozenset[str] = frozenset()
    """Deployment features this model opts into (default-deny: any feature
    in use that is not listed here is refused at Stage 1). Known keys:
    pp, dp, ep, eplb, dcp, pcp, sp_moe, dbo, batch_sharded_sampling, lora,
    kv_transfer, sleep_mode, cpu_offload, weight_updates, routed_experts,
    spec_decode."""

    # model-specific hooks ("module:attr", imported lazily) ----------------
    ops: str = ""
    """Module with ``platform_reasons() -> list[str]`` (library built, device
    supported) and ``max_context() -> int``."""
    runtime: str = ""
    """``ModelRuntime`` class."""
    extra_config_reasons: str | None = None
    """Optional ``f(vllm_config) -> list[str]`` for checks the data fields do
    not express."""

    @property
    def package(self) -> str:
        return self.ops.rpartition(".")[0]


class LayerKernel(Protocol):
    """Executes one decoder layer on a planned step.

    The contract is the layer result, not the number of GPU kernel launches.
    The implementation owns scheduling and intermediate buffers.
    """

    def launch(
        self,
        attn_metadata: Mapping[str, Any],
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class ModelRuntime(Protocol):
    """A model folder's runtime, built by the core after the weights load
    (before memory profiling and graph capture), on every TP rank."""

    layers: Mapping[int, LayerKernel]
    """Decoder layer index -> implementation. Missing layers use stock vLLM."""

    def __init__(self, backbone: torch.nn.Module, rank: int, world: int,
                 cpu_group: Any) -> None: ...

    def weight_reasons(self) -> list[str]:
        """Stage-2 refusal: why the loaded weights cannot run (empty: ok)."""

    def setup_peer(self) -> None:
        """Collective over ``cpu_group``: map the peers' mailboxes."""

    def caches(self) -> list[torch.Tensor]:
        """Every cache tensor the kernels read (re-bind detection)."""

    def bind(self) -> None:
        """Stage 3: register weights + current caches with the kernels;
        raises RuntimeError on a layout the kernels do not serve."""

    def is_decode_step(self, attn_metadata: Mapping[str, Any], rows: int) -> bool:
        """Whether the step (host metadata only, identical on every rank) is
        one the kernels serve."""

    def health(self) -> torch.Tensor:
        """int32 device words, [0] = sticky FAILED."""
