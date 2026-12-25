# Supported Models

## Qwen3-MoE

| Model | Implementation | Quantization | TP | ISA | Decode rows |
|---|---|---|---|---|---|
| Qwen3-235B-A22B | [Mono](../models/qwen3_moe/mono_235b_mxfp4/) | MXFP4 | 4 | Xe3p (CRI) | 1, 2, 4, 8, 16 |
| Qwen3-30B-A3B | [Mono](../models/qwen3_moe/mono_30b_mxfp8/) | MXFP8 (FP8 attention) | 1 | Xe3p (CRI) | 1, 2, 4, 8 |
| Qwen3-MoE (e.g. 235B-A22B) | [SDEC (Local-Fusion)](../models/qwen3_moe/sdec_mxfp4/) | MXFP4 | 1, 2, 4 | Xe3p (CRI) | 1–64 |

Prefill and decode batches larger than the largest supported row count use the
standard vLLM execution path.
