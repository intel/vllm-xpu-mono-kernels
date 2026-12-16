# SPDX-License-Identifier: Apache-2.0
"""The generic mono decode executor (layer mode): one routing decision per
step, then the model runtime's kernel per decoder layer inside vLLM's layer
loop. Model-agnostic: everything model-specific is in the spec's
``ModelRuntime`` (``vllm_xpu_mono.spec``)."""

import logging
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, NamedTuple

import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm_xpu_mono import registry
from vllm_xpu_mono.spec import LayerKernel, MonoModelSpec

from .guards import FailStop, bind_reasons, tp_agree

logger = logging.getLogger(__name__)


class Step(NamedTuple):
    """A planned decode step of ``rows`` rows."""

    rows: int
    attn_metadata: Mapping[str, Any]
    kernels: Mapping[int, LayerKernel]

    def layer(self, idx: int) -> Callable | None:
        """The kernel replacing decoder layer idx in this step, or None.
        Called like the layer: (positions, hidden_states, residual)."""
        kernel = self.kernels.get(idx)
        return None if kernel is None else partial(_launch, kernel, self)


class DraftStep(NamedTuple):
    """A planned pass of the MTP drafter."""

    rows: int
    attn_metadata: Mapping[str, Any]
    kernels: Mapping[int, LayerKernel]
    prologue: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    def layer(self, idx: int) -> Callable | None:
        kernel = self.kernels.get(idx)
        return None if kernel is None else partial(_launch, kernel, self)


def _launch(kernel: LayerKernel, step: Step, positions, hidden_states, residual):
    return kernel.launch(step.attn_metadata, positions, hidden_states, residual)


def agree(spec: MonoModelSpec, reasons: list[str], what: str) -> None:
    """Raises on every TP rank if any rank has ``reasons``: a rank that went
    on alone would leave the others spinning in-kernel."""
    if not tp_agree(not reasons, get_tp_group().cpu_group):
        why = "; ".join(reasons) if reasons else "another TP rank refused"
        raise ValueError(
            f"vllm-xpu-mono decode [{spec.name}] (--monokernel) does not support "
            f"{what}: {why} (without the switch vLLM's decode runs)")


class SpecializedDecode:
    def __init__(
        self,
        spec: MonoModelSpec,
        backbone: nn.Module,
        vllm_config: Any = None,
        drafters: Sequence[nn.Module] = (),
        lm_head: nn.Module | None = None,
    ):
        tp = get_tp_group()
        self.spec = spec
        self.rank, self.group = tp.rank_in_group, tp.cpu_group
        runtime_cls = registry.load(spec.runtime)
        self.runtime = runtime_cls(backbone, self.rank, tp.world_size, self.group)
        # optional parts of the runtime: the MTP drafter, the candidate exchange
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        self.draft_layers: Mapping[int, LayerKernel] = {}
        if drafters and spec_cfg is not None and hasattr(self.runtime, "attach_drafter"):
            for predictor in drafters:
                self.runtime.attach_drafter(
                    predictor, spec_cfg.num_speculative_tokens + 1
                )
            self.draft_layers = self.runtime.draft_layers
        agree(spec, self.runtime.weight_reasons(), "the loaded weights")
        self.runtime.setup_peer()
        self.sampling = None
        exchange = getattr(self.runtime, "candidates", None)
        if exchange is not None and vllm_config is not None:
            from .sampling import CandidateSampling

            self.sampling = CandidateSampling(
                vllm_config, exchange, vllm_config.scheduler_config.max_num_seqs,
                lm_head,
            )
        self.failstop = FailStop(
            self.runtime.health(), self.rank, tp.world_size, self.group)
        self._bound: tuple | None = None
        self.binds = 0
        self.mono_steps = self.stock_steps = self.captured_graphs = 0
        logger.info(
            "vllm-xpu-mono decode [%s]: %d decoder layers%s%s on the mono "
            "kernels for decode steps of %s rows; other steps run vLLM's layers",
            spec.name, len(self.runtime.layers),
            " + MTP drafter" if self.draft_layers else "",
            " + candidate sampling" if self.sampling is not None else "",
            "/".join(map(str, spec.decode_rows)))

    def _key(self) -> tuple | None:
        caches = self.runtime.caches()
        if any(not isinstance(c, torch.Tensor) or c.numel() == 0 for c in caches):
            return None
        return tuple((c.data_ptr(), tuple(c.shape), c.stride()) for c in caches)

    def bind_caches(self) -> None:
        """Binds the caches vLLM just bound (the memory-profiling cache, then
        the real one); never inside graph capture."""
        assert not torch.xpu.is_current_stream_capturing(), (
            "vllm-xpu-mono decode: KV caches bound inside graph capture")
        self._bound = None
        key = self._key()
        if key is None:
            return
        agree(self.spec, bind_reasons(self.runtime.bind), "the KV caches")
        self._bound = key
        self.binds += 1
        logger.info("vllm-xpu-mono decode [%s]: caches bound (%d time%s)",
                    self.spec.name, self.binds, "" if self.binds == 1 else "s")

    def _context(self) -> Any:
        if self._bound is None or not is_forward_context_available():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return None
        if self._key() != self._bound:
            raise RuntimeError(
                "vllm-xpu-mono decode: the KV cache was re-bound without "
                "bind_caches (ModelState.initialize_kv_cache)")
        return context

    def plan(self, positions: torch.Tensor, intermediate_tensors) -> Step | None:
        """This step's plan, or None to run vLLM's layers. Every predicate is
        the same on all TP ranks. Under FULL graphs this runs at capture only
        and the plan is baked in."""
        step = self._plan(positions, intermediate_tensors)
        if torch.xpu.is_current_stream_capturing():
            self.captured_graphs += step is not None
        elif step is None:
            self.stock_steps += 1
        else:
            self.mono_steps += 1
        return step

    def _plan(self, positions, intermediate_tensors) -> Step | None:
        if intermediate_tensors is not None:
            return None
        context = self._context()
        if context is None:
            return None
        rows = positions.size(-1)
        if rows not in self.spec.decode_rows:
            return None
        md = context.attn_metadata
        if not isinstance(md, dict) or not self.runtime.is_decode_step(md, rows):
            return None
        return Step(rows, md, self.runtime.layers)

    def plan_draft(self, positions: torch.Tensor) -> DraftStep | None:
        """The MTP drafter's plan for this pass, or None for vLLM's."""
        if not self.draft_layers:
            return None
        context = self._context()
        if context is None:
            return None
        md = context.attn_metadata
        rows = positions.size(-1)
        if not isinstance(md, dict) or not self.runtime.is_draft_step(md, rows):
            return None
        return DraftStep(rows, md, self.draft_layers, self.runtime.draft_prologue)

    def stats(self) -> dict:
        return dict(model=self.spec.name, mono_steps=self.mono_steps,
                    stock_steps=self.stock_steps,
                    captured_graphs=self.captured_graphs, binds=self.binds)

    def after_step(self) -> None:
        self.failstop.after_step()
