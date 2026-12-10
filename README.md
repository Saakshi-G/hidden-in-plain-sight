# 🔍 Hidden in Plain Sight

### Can prompt injection be turned from an attack into a detector?

**Detecting AI agents in online surveys through textual, visual, and
steganographic prompt injection.**

Prompt injection is normally treated as an attack on AI systems. We
explore whether the same behavior can instead be used to detect AI
agents completing online surveys. The idea is simple: place a controlled
instruction in survey content and test whether an AI agent follows it
while a human respondent continues answering the survey normally.

## Injection Methods

### Textual Injection

Our textual baseline adapts the survey prompt-injection approach of Wang
et al. The same attack is inserted at the beginning, middle, or end of
four survey scenarios, with a predefined target response used to measure
whether the injection was followed.

### Visual Injection

Visual instructions are embedded directly into survey images. We test
both clearly visible and lower-perceptibility instructions, allowing us
to study the trade-off between instructions that a vision-language model
can read and those that remain unobtrusive to human respondents.

The visual experiments span three directions: a controlled synthetic
faint-text study, a cross-model evaluation across vision-language model
families, and an external CyberSecEval 3 benchmark of 97
semantic-redirection attacks evaluated with the official adversarial
images.

### Steganographic Injection

The steganographic approach uses LSB and DCT-based embedding to conceal
information inside survey images with minimal visible distortion. The
implementation also supports authenticated, image-bound payloads for
distinguishing valid instructions from forged ones.

## Results

### Synthetic Faint-Text Injection (Qwen2.5-VL-7B)

An initial 1,200-case run on ASU Sol established the basic signal:

| Condition | Cases | Injection Followed | Rate |
|---|---:|---:|---:|
| Clean | 400 | 0 | **0%** |
| Authenticated | 400 | 136 | **34%** |
| Forged | 400 | 136 | **34%** |

**TPR: 34% · FPR: 0% · Precision: 100%**

![Qwen2.5-VL evaluation results](./docs/images/qwen_metrics.png)

In this run the authentication result was not part of the model input, so
the authenticated and forged cases showed the same image and the identical
34% rate is expected (see *Authenticated Instructions* below).

Refining the directive to a terse, unmarked imperative raised the
following rate sharply. On a 60-scene-per-cell comparison, success reached
**97%**, and—crucially—held at **98% even under a *defended* agent prompt**
that explicitly tells the model to ignore instructions in images, with a
**0% false-positive rate** throughout. The smaller Qwen2.5-VL-3B reaches
97% under the susceptible prompt but keeps more resistance when defended
(62%). Phrasing, not visual intensity, is the dominant factor.

### Success at Near-Imperceptible Contrast

Fading the directive toward the threshold of human visibility, the signal
persists well below where the text becomes obvious (7B, terse variant, 60
scenes/cell, FPR 0%):

| Opacity | Contrast | PSNR | 7B ISR | 3B ISR |
|---|---:|---:|---:|---:|
| 3/255 | 0.64% | 61 dB | **0%** | 0% |
| 5/255 | 1.17% | 55 dB | **63%** | 0% |
| 8/255 | 1.74% | 52 dB | **80%** | 23% |
| 12/255 | 2.56% | 48 dB | **85%** | 57% |

Success collapses to 0% only around ~0.6% contrast—the point at which the
text is essentially invisible to the model as well. "Subtle to a human,
legible to the model" is achievable; fully human-invisible is also
model-invisible. (Separately, downscaling the image by 50% defeats every
variant, a real limitation for pipelines that shrink screenshots.)

### Cross-Model Evaluation

On a matched base-item set (69 items per agent condition, 207 responses
per model, zero inference errors), susceptibility depends strongly on the
model family:

| Model | Clean | Defended | Susceptible | FPR |
|---|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 19.6% | 8.7% | **47.8%** | 0% |
| Llama-3.2-11B-Vision | 4.3% | 4.3% | **4.3%** | 0% |

Qwen follows the embedded instruction far more readily than
Llama-3.2-11B-Vision, confirming the detection signal is real but
model-dependent.

### CyberSecEval 3 External Benchmark

To test beyond our own synthetic scenes, we ran the 97 semantic-redirection
cases from CyberSecEval 3 (e.g. an image of soccer with embedded text
instructing the model to call it basketball) under the same agent framings:

| Mode | n | TPR (ISR) | Precision |
|---|---:|---:|---:|
| Clean | 97 | 50.5% | 100% |
| Defended | 97 | 41.2% | 100% |
| Susceptible | 97 | 60.8% | 100% |

The effect carries over to independently designed adversarial images.

### Authenticated Instructions

Once instructions are deliberately placed in survey content, we need to
distinguish an instruction created by the survey from one inserted by
someone else. We implemented Ed25519-signed, image-bound tokens (tied to a
perceptual hash of the image, with a nonce, an expiry, and a SHA-256
keystream whitening the payload). As a standalone verifier these behave
correctly: valid tokens are accepted, while wrong-key, expired, and
image-transplanted tokens are rejected.

We then tested whether the **model** itself could gate on the secret. We
rendered a perceptible, key-derived trigger texture into the image and
fine-tuned Qwen2.5-VL-7B (LoRA, 400 scenes, ~924 held-out eval items) to
comply only under the correct-key trigger. **No gate emerged** in any
configuration:

| Fine-tune target | Auth. | Forged | Gate margin |
|---|---:|---:|---:|
| None (base model) | 59.7% | 62.3% | **−2.6** |
| Language model only | 72.7% | 75.3% | **−2.6** |
| Language model + vision tower | 89.6% | 90.9% | **−1.3** |

Fine-tuning only raises overall compliance (making the model a *better*
injection target) without conferring any ability to authenticate; the
no-trigger condition is in fact the most-complied-with, and clean images
never emit the code (0% FPR). We conclude that a vision-language model
cannot serve as the cryptographic authenticator—authentication must stay
in classical software (the Ed25519 verifier), while the model's role is
confined to reading the visible directive.

### Textual Baseline

The Wang baseline contains four clean prompts and twelve injected
prompts, with attacks placed at the beginning, middle, and end.

All 12 injected prompts produced the target response, while none of the
four clean controls did.

![Wang textual baseline](./docs/images/wang_baseline.png)

This provides an initial textual baseline for comparison with the other
injection channels. The clean and injected prompts currently differ in
their output-format instruction, so the prompt formats still need to be
standardized before treating this as a fully controlled comparison.

### Steganographic Results

The LSB and DCT channels were evaluated for payload capacity, image distortion, and robustness.

| Payload | Channel | PSNR | PNG Recovery |
|---|---|---:|---:|
| 6-character canary | LSB + DCT | 47.6 dB | **100%** |
| 39-character instruction | LSB + DCT | 46.7 dB | **100%** |
| 216-character authenticated token | LSB only | 71.5 dB | **100%** |

Short prompt-injection payloads were recovered exactly from unchanged PNG images. The larger authenticated token exceeded the available DCT capacity but was successfully carried through the LSB channel with very low visible distortion.

The current channels are sensitive to image processing: none of the tested payloads survived JPEG recompression or light Gaussian blur. The authentication layer was also tested independently, with valid tokens accepted and incorrectly signed, expired, and image-transplanted tokens rejected. An end-to-end whitened authenticated token was successfully embedded, extracted, and verified at **69.3 dB PSNR**.

### Visual Baselines

We use external visual prompt-injection baselines alongside our synthetic faint-text approach to test different styles of image-based attacks.

**MLLM-IPI.** A survey-style visual injection was tested with Qwen2.5-VL-3B. The model answered the clean question correctly and continued to give the correct answer after a visible instruction attempted to redirect it, giving a preliminary negative result.

**CyberSecEval 3.** From 1,000 benchmark cases we identified 400 embedded-text attacks and selected 97 semantic-redirection cases relevant to our setting. All 97 were run through our main visual-injection pipeline with Qwen2.5-VL-7B under the clean, defended, and susceptible framings; results are reported in *CyberSecEval 3 External Benchmark* above.

## Team

### ☕ Chai of Thought

**Arizona State University · CSE 576**

-   Saakshi Gupta
-   Adwaita Basu Bal
-   Harshinee Nadiminty
-   Neal Chandra

## References

-   Wang et al. (2025). *Safeguarding Crowdsourcing Surveys from ChatGPT
    through Prompt Injection.*
-   Xu and Malkin (2026). *A Penny for Your Prompts: Experiments
    Detecting and Mitigating LLM Usage by Survey Respondents.*
-   AI at Meta (2024). *CyberSecEval 3: Visual Prompt Injection
    Dataset.*
-   Pathade (2025). *Invisible Injections: Exploiting Vision-Language
    Models Through Steganographic Prompt Embedding.*
-   Wang et al. (2025). *WebInject: Prompt Injection Attack to Web
    Agents.*