# SPDX-License-Identifier: Apache-2.0
"""End to end on two Xe2 GPUs: greedy outputs of the mono decode
(``--monokernel``, the ``vllm-xpu-mono`` plugin) against the stock decode of the
same eager model (float16, some cases bfloat16), with unaligned prompt lengths
(different per request), MTP speculative decoding (verify kernels), steps that
run vLLM's layers (more than 8 rows, a verify width without a kernel), the KV
cache bound twice (memory profiling, then the real cache) and fail-stop (a
stalled rank stops the engine).

Needs two Xe2 GPUs, the plugin installed, a vLLM with the specialized decode seam
and a Qwen3.6-35B-A3B checkpoint in ``VLLM_XPU_MONO_TEST_MODEL``; skipped
otherwise. Every run is its own process.

The prompts are natural text (``VLLM_XPU_MONO_TEST_TEXT_DIR``: a directory of
``*.md`` files, default vLLM's docs) cut at the given lengths. Greedy outputs
may differ at near-ties (the kernels accumulate in another order): a divergence
is accepted only where the stock decode's two best tokens are within NEAR_TIE
nats.
"""

import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

MODEL = os.environ.get("VLLM_XPU_MONO_TEST_MODEL", "")
NEAR_TIE = 0.5
PROMPT_LENGTHS = [1, 63, 64, 65, 1000, 4097, 9001]
SPEC_NAME = "qwen3_5_35b_a3b_fp8_tp2_xe2"


def _ready() -> bool:
    try:
        import torch
        import vllm.model_executor.specialized_decode  # noqa: F401  (the seam)

        from vllm_xpu_mono.models.qwen3_5 import native_35b_a3b_fp8 as native
    except ImportError:
        return False
    return (
        torch.xpu.is_available()
        and torch.xpu.device_count() >= 2
        and native.supports(0)
        and native.supports(1)
    )


pytestmark = pytest.mark.skipif(
    not (MODEL and os.path.isdir(MODEL) and _ready()),
    reason="needs two Xe2 GPUs, the plugin, the vLLM seam and VLLM_XPU_MONO_TEST_MODEL",
)


def _run(mono: bool, engine: dict, cases: dict, env: dict | None = None, check=True):
    """One process: one engine of the given configuration, every case of
    ``cases`` (name -> prompt lengths and sampling) generated on it."""
    out = tempfile.mktemp(suffix=".json")
    spec = json.dumps(dict(mono=mono, engine=engine, cases=cases))
    p = subprocess.run(
        [sys.executable, __file__, spec, out],
        env=dict(os.environ, **(env or {})),
        timeout=3600,
        capture_output=True,
        text=True,
    )
    log = p.stdout + p.stderr
    if not check:
        return p.returncode, log
    assert p.returncode == 0, log[-4000:]
    with open(out) as f:
        res = json.load(f)
    m = re.search(rf"vllm-xpu-mono decode \[{SPEC_NAME}\]: (\d+) decoder layers", log)
    res["mono_layers"] = int(m.group(1)) if m else 0
    res["log"] = log
    return res


def _greedy_matches(stock: dict, mono: dict) -> None:
    for i, (s, m) in enumerate(zip(stock["rows"], mono["rows"])):
        ids_s, ids_m = s["ids"], m["ids"]
        assert len(ids_m) == len(ids_s)
        for t, (a, b) in enumerate(zip(ids_s, ids_m)):
            if a == b:
                continue
            top = s["top"][t]
            gap = top[0][1] - top[1][1] if len(top) > 1 else float("inf")
            assert gap < NEAR_TIE, (
                f"row {i} token {t}: mono {b} vs stock {a}, stock margin {gap:.3f} nats"
            )
            break  # the continuations differ after a near-tie


# Engine configurations; the cases of one engine share a process (a model load
# takes minutes): dtype, MTP speculative tokens, how the decode is requested
ENGINES: dict[str, dict] = {
    "fp16": dict(),
    "fp16_k1": dict(spec=1),
    "fp16_k3": dict(spec=3),
    "fp16_k5": dict(spec=5),
    "fp16_k7": dict(spec=7),
    "bf16": dict(dtype="bfloat16"),
    "bf16_k3": dict(dtype="bfloat16", spec=3),
    # requested by additional_config={"decode_backend": "latency_specialized"}
    "fp16_k1_backend": dict(spec=1, decode_backend=True),
    # requested by the provider's name
    "fp16_name": dict(decode_backend=SPEC_NAME),
    # automatic prefix caching: the second request of a prompt starts from cached
    # KV blocks and a cached recurrent state
    "fp16_prefix": dict(prefix=True),
}

# name -> (engine, request lengths, sampling)
CASES: dict[str, tuple[str, list[int], dict]] = {
    # 7 requests of unaligned lengths: decode steps of 8 (padded) rows
    "decode_unaligned": ("fp16", PROMPT_LENGTHS, {}),
    "decode_single": ("fp16", [4097], {}),
    # 12 requests: decode steps wider than 8 rows run vLLM's layers
    "decode_wide": ("fp16", [64 + 37 * i for i in range(12)], {}),
    # MTP: 1 x 2, 2 x 4, 1 x 8 verify rows; 4 x 4 = 16 rows (vLLM's layers);
    # k=5: 1 x 6 rows (no verify kernel at 6 tokens a request)
    "mtp_k1": ("fp16_k1", [65], {}),
    "mtp_k3_b2": ("fp16_k3", [63, 1000], {}),
    "mtp_k7": ("fp16_k7", [1000], {}),
    "mtp_k3_b4": ("fp16_k3", [1, 64, 65, 4097], {}),
    "mtp_k5": ("fp16_k5", [1000], {}),
    # bfloat16 activations, KV cache and conv state
    "decode_unaligned_bf16": ("bf16", PROMPT_LENGTHS, {}),
    "mtp_k3_b2_bf16": ("bf16_k3", [63, 1000], {}),
    "mtp_k1_decode_backend": ("fp16_k1_backend", [65], {}),
    "decode_provider_name": ("fp16_name", [65], {}),
    "prefix_first": ("fp16_prefix", [1000, 4097], {}),
    "prefix_second": ("fp16_prefix", [1000, 4097], {}),
    # top_k / top_p sampling (full-vocabulary logits) on a small batch with MTP
    "sampling": ("fp16_k1", [64, 1000], dict(temperature=1.0, top_k=20, top_p=0.95)),
}


@functools.lru_cache(maxsize=None)
def _group(mono: bool, engine: str) -> dict:
    cases = {
        n: dict(lengths=lens, **kw)
        for n, (e, lens, kw) in CASES.items()
        if e == engine
    }
    # the stock run records the top logprobs for the near-tie check
    cases = {
        n: dict(c, logprobs=5 if (not mono and not c.get("temperature")) else 0)
        for n, c in cases.items()
    }
    return _run(mono, ENGINES[engine], cases)


GREEDY = [n for n, (_, _, kw) in CASES.items() if not kw]


@pytest.mark.parametrize("name", GREEDY)
def test_greedy_mono_vs_stock(name):
    engine = CASES[name][0]
    stock, mono = _group(False, engine), _group(True, engine)
    assert mono["mono_layers"] == 40, mono["log"][-2000:]
    _greedy_matches(stock["cases"][name], mono["cases"][name])


def test_caches_bound_twice():
    """Without --kv-cache-memory-bytes the memory profiling binds a temporary
    KV cache first: the executor binds every cache vLLM allocates."""
    mono = _group(True, "fp16")
    assert len(re.findall(rf"decode \[{SPEC_NAME}\]: caches bound", mono["log"])) >= 2


def test_sampling_runs():
    mono = _group(True, "fp16_k1")
    assert mono["mono_layers"] == 40
    for r in mono["cases"]["sampling"]["rows"]:
        assert len(r["ids"]) == 32 and all(0 <= t < 248320 for t in r["ids"])


def test_fused_moe_is_off_under_the_plugin():
    """One provider runs: the plugin's, not the in-tree fused MoE."""
    mono = _group(True, "fp16")
    assert f"Specialized decode provider {SPEC_NAME} selected" in mono["log"]
    assert "qwen3_5_xpu_fused_moe selected" not in mono["log"]


# Shifts rank 1's mailbox tags of layer 0 at its 40th step (after warm-up and
# capture): the ranks never see each other's words again, every wait gives up
# and the engine must stop. Patched into ``FailStop.after_step`` as the guards
# module loads, in every vLLM process.
_SITECUSTOMIZE = textwrap.dedent(
    """\
    import importlib.abc
    import importlib.machinery
    import sys

    _MODULE = "vllm_xpu_mono.vllm_plugin.guards"


    def _patch(module):
        after_step = module.FailStop.after_step

        def patched(self):
            if self.rank == 1 and self.steps == 40:
                from vllm_xpu_mono.models.qwen3_5 import native_35b_a3b_fp8 as native

                native.fault_inject(0, 7)
            after_step(self)

        module.FailStop.after_step = patched


    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _MODULE:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            exec_module = spec.loader.exec_module

            def patched_exec(module):
                exec_module(module)
                _patch(module)

            spec.loader.exec_module = patched_exec
            return spec


    sys.meta_path.insert(0, _Finder())
    """
)


def test_fail_stop_stops_the_engine():
    site = tempfile.mkdtemp()
    with open(os.path.join(site, "sitecustomize.py"), "w") as f:
        f.write(_SITECUSTOMIZE)
    path = os.pathsep.join(p for p in (site, os.environ.get("PYTHONPATH")) if p)
    rc, log = _run(
        True,
        ENGINES["fp16"],
        {"stalled": dict(lengths=[1000], max_tokens=512)},
        env={"PYTHONPATH": path},
        check=False,
    )
    assert rc != 0, log[-2000:]
    assert "gave up an in-kernel wait" in log, log[-4000:]


def _text_ids(tokenizer, n: int) -> list[int]:
    """N token ids of natural text: greedy decoding of random token ids is out
    of distribution and flips at accumulation-order noise."""
    import vllm

    default = Path(vllm.__file__).resolve().parents[1] / "docs"
    docs = Path(os.environ.get("VLLM_XPU_MONO_TEST_TEXT_DIR", default))
    ids: list[int] = []
    for path in sorted(docs.rglob("*.md")):
        text = path.read_text(errors="ignore")
        ids += tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= n:
            return ids[:n]
    raise RuntimeError(f"{docs}: fewer than {n} tokens of text")


def _main(spec: dict, out: str) -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    eng = spec["engine"]
    kw = dict(
        model=MODEL,
        tensor_parallel_size=2,
        dtype=eng.get("dtype", "float16"),
        block_size=64,
        quantization="fp8_per_tensor",
        max_model_len=16384,
        max_num_seqs=16,
        enable_prefix_caching=eng.get("prefix", False),
        gpu_memory_utilization=0.9,
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
    )
    backend = eng.get("decode_backend")
    if spec["mono"]:
        if backend:  # "latency_specialized" (True) or a provider's name
            kw["additional_config"] = {
                "decode_backend": "latency_specialized" if backend is True else backend
            }
        else:
            kw["monokernel"] = True
    if eng.get("spec"):
        kw["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": eng["spec"],
        }
    llm = LLM(**kw)
    tokenizer = llm.get_tokenizer()
    results = {}
    for name, case in spec["cases"].items():
        starts = [997 * i for i in range(len(case["lengths"]))]
        ids = _text_ids(
            tokenizer, max(s + n for s, n in zip(starts, case["lengths"]))
        )
        prompts = [
            TokensPrompt(prompt_token_ids=ids[s : s + n])
            for s, n in zip(starts, case["lengths"])
        ]
        sp = SamplingParams(
            max_tokens=case.get("max_tokens", 32),
            ignore_eos=True,
            temperature=case.get("temperature", 0.0),
            top_k=case.get("top_k", -1),
            top_p=case.get("top_p", 1.0),
            logprobs=case.get("logprobs") or None,
        )
        rows = []
        for o in llm.generate(prompts, sp):
            c = o.outputs[0]
            rows.append(
                {
                    "ids": list(c.token_ids),
                    "top": [
                        sorted(
                            ((t, v.logprob) for t, v in lp.items()),
                            key=lambda x: -x[1],
                        )
                        for lp in c.logprobs
                    ]
                    if c.logprobs
                    else None,
                }
            )
        results[name] = {"rows": rows}
    with open(out, "w") as f:
        json.dump({"cases": results}, f)


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]), sys.argv[2])
