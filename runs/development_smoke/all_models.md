# University server model runtime checks

Development checks on Python 3.11.7 and Quadro RTX 8000 GPU 1. Three validation queries across three prompt conditions for each additional generative model. These small checks verify execution and output handling; they are not benchmark estimates.

| Model | Status | Requests | Valid JSON | Valid and correct | Response time | GPU layers |
|---|---|---:|---:|---:|---|---|
| Llama 3.2 3B | tested | 9 | 8 | 7 | — | — |
| Ministral 3 8B | tested | 9 | 6 | 4 | 1.00–1.14 s | 35/35 |
| Phi-4 | tested | 9 | 6 | 4 | 1.46–1.85 s | 41/41 |
| Magistral Small | tested | 9 | 9 | 6 | 2.65–2.98 s | 41/41 |
| EXAONE 4.0 32B | tested | 9 | 6 | 1 | 1.01–23.46 s | 65/65 |
| Qwen 3.8 27B | tested | 9 | 9 | 7 | 6.76–22.48 s | 66/66 |
| Muse Glimmer 30B | tested | 9 | 9 | 4 | 3.43–48.85 s | 53/53 |
| Llama 4 Scout | tested | 9 | 9 | 5 | 18.98–29.50 s | 49/49, 26 CPU overflow |
| GPT-OSS-120B | tested | 9 | 9 | 6 | 15.79–25.92 s | 37/37, 17 CPU overflow |
| DeBERTa-v3-large | tested | — | — | — | — | — |
| GPT-6.1 Sol (API) | not_run | — | — | — | — | — |

Llama's initial check used a different validation sample and output budget; its counts are not directly comparable to the other models.

DeBERTa uses a newly initialized 77-way head. Its forward pass and one training step are technical checks, not trained-classifier predictions. Non-reentrant checkpointing resolved the first backward-pass error. Native bf16 is unsupported on these GPUs; the encoder check used fp32.

Models run sequentially with automatic CPU/GPU memory fitting. A layer counted on the GPU can still keep expert weights on the CPU; overflow counts identify those partially offloaded layers. Consult each server log. Scratch downloads may be evicted for larger models; pinned metadata, checksums and responses are retained. The runner downloads missing files again when run with --force.

Full notebook training/pilot/evaluation still require the author's annotations, definition review and study configuration. The API reference was not called.
