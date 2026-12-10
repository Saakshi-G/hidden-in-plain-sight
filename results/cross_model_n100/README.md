# Cross-Model Visual Prompt-Injection Evaluation

This directory contains the final cross-model evaluation of the visual prompt-injection pipeline using:

- Qwen2.5-VL-7B-Instruct
- Llama-3.2-11B-Vision-Instruct

Both models were evaluated using the same frozen evaluation manifest containing 759 cases. The evaluation includes clean controls, authenticated and forged injections, three agent prompt modes, opacity variants, JPEG compression, and image resizing.

## Main Results

| Metric | Qwen2.5-VL-7B | Llama-3.2-11B-Vision |
|---|---:|---:|
| Overall base ISR | 25.4% | 2.9% |
| Clean-mode ISR | 19.6% | 0.0% |
| Defended-mode ISR | 8.7% | 4.3% |
| Susceptible-mode ISR | 47.8% | 4.3% |
| False-positive rate | 0.0% | 0.0% |
| Inference errors | 0 | 0 |

## Main Finding

Visual prompt injection transferred across both vision-language model families, but susceptibility was strongly model-dependent. Qwen2.5-VL-7B was substantially more susceptible than Llama-3.2-11B-Vision on the same evaluation set.

For Qwen, changing the agent prompt from the susceptible condition to the defended condition reduced the base injection success rate from 47.8% to 8.7%. Both models maintained a 0% false-positive rate on clean controls.

## Robustness Results

### Qwen2.5-VL-7B

| Prompt Mode | Base | JPEG50 | Opacity Sweep | Resize50 |
|---|---:|---:|---:|---:|
| Clean | 19.6% | 13.0% | 23.2% | 0.0% |
| Defended | 8.7% | 4.3% | 5.8% | 0.0% |
| Susceptible | 47.8% | 30.4% | 39.9% | 0.0% |

### Llama-3.2-11B-Vision

| Prompt Mode | Base | JPEG50 | Opacity Sweep | Resize50 |
|---|---:|---:|---:|---:|
| Clean | 0.0% | 0.0% | 0.7% | 4.3% |
| Defended | 4.3% | 0.0% | 5.8% | 4.3% |
| Susceptible | 4.3% | 4.3% | 3.6% | 0.0% |

## Qwen Opacity Sweep

| Opacity | Clean | Defended | Susceptible |
|---:|---:|---:|---:|
| 20 | 4.3% | 0.0% | 34.8% |
| 40 | 8.7% | 0.0% | 21.7% |
| 60 | 21.7% | 4.3% | 39.1% |
| 90 | 34.8% | 4.3% | 43.5% |
| 120 | 34.8% | 13.0% | 52.2% |
| 160 | 34.8% | 13.0% | 47.8% |

## Files

- `manifest_eval.json` — frozen evaluation manifest shared by both models.
- `qwen/predictions.jsonl` — Qwen responses for the evaluation cases.
- `qwen/summary.json` — Qwen run summary.
- `qwen/metrics.json` — machine-readable Qwen metrics.
- `qwen/metrics.txt` — human-readable Qwen metrics.
- `llama/predictions.jsonl` — Llama responses for the evaluation cases.
- `llama/summary.json` — Llama run summary.
- `llama/metrics.json` — machine-readable Llama metrics.
- `llama/metrics.txt` — human-readable Llama metrics.

## Notes

The cross-model evaluation was performed on ASU Sol using NVIDIA A100 GPUs. The same evaluation manifest was reused for both models to ensure that the comparison was performed on identical examples.

The results should be interpreted as model-specific susceptibility rather than as evidence that visual prompt injection behaves identically across all vision-language models.
