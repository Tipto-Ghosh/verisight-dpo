# Verisight-DPO: Hallucination-Resistant VLM via Multimodal DPO

**Target Hardware:** NVIDIA RTX 5060 Ti (16 GB VRAM, Blackwell architecture with native `bf16` support)  
**Training Budget:** 2.5 to 3.5 hours end-to-end  
**Core Competencies Showcased:** Multimodal Learning, Synthetic Data Engineering & Hard-Negative Mining, Parameter-Efficient Fine-Tuning (QLoRA), RLHF / Direct Preference Optimization (DPO), Rigorous Benchmarking, and Open-Source Release on Hugging Face.

---

## 1. Problem Statement

### What Problem Are We Solving?
Small Vision-Language Models (VLMs in the 2B–4B parameter range) have become remarkably capable at general image captioning and visual question answering (VQA), making them attractive for edge devices and low-cost production deployments. However, they suffer severely from **visual hallucination**—generating plausible, fluent text that directly contradicts the visual evidence in the image.

Visual hallucinations in compact VLMs typically manifest in four ways:
1. **Object Existence Hallucination:** Claiming an object is present simply because it frequently co-occurs with the scene (e.g., predicting a "fork" or "chair" just because the image shows a "dining table").
2. **Attribute & Counting Errors:** Misreporting colors, materials, or exact object counts (e.g., stating "4 bicycles" when only 3 are visible).
3. **Spatial Relation Confusion:** Swapping positional relationships (`left` vs. `right`, `in front of` vs. `behind`).
4. **Fine-Grained OCR & Quantitative Drift:** Guessing plausible numbers, dates, or labels on documents, receipts, and charts instead of faithfully reading the pixels.

### Why Standard Supervised Fine-Tuning (SFT) Is Not Enough
Standard SFT trains a VLM using next-token cross-entropy loss solely on positive `(image, prompt, ground_truth)` examples. While SFT teaches the model formatting and domain knowledge, it has two structural blind spots:
* **Language Prior Dominance:** Because the LLM backbone is pretrained on trillions of text tokens, its text-to-text statistical priors easily overpower the comparatively smaller set of visual tokens.
* **No Contrastive Negative Signal:** SFT increases the probability of the right answer, but it never explicitly teaches the model to *suppress* a fluent, nearly identical, factually wrong answer.

**Our Objective:** Transform a fast, open-weight 2B–4B VLM into a **visually grounded, hallucination-resistant model** by aligning it on a compact, high-signal multimodal preference dataset built specifically around hard visual negatives—all within a single 16 GB GPU and a 3–4 hour training window.

---

## 2. How We Will Solve It: Multimodal DPO (mDPO)

Instead of classical PPO-based RLHF—which requires training a separate reward model and keeping four models in memory (policy, reference, reward, critic)—we use **Direct Preference Optimization (DPO)** adapted for vision-language inputs.

### The Mathematical Formulation
Given a dataset $\mathcal{D}$ of tuples $(I, x, y_w, y_l)$ where $I$ is the image, $x$ is the text prompt, $y_w$ is the visually grounded (`chosen`) response, and $y_l$ is the hallucinated (`rejected`) response, DPO optimizes the policy model $\pi_{\theta}$ directly against a frozen reference policy $\pi_{\text{ref}}$:

$$
\mathcal{L}_{\text{DPO}}(\pi_{\theta}; \pi_{\text{ref}}) = -\mathbb{E}_{(I, x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_{\theta}(y_w \mid I, x)}{\pi_{\text{ref}}(y_w \mid I, x)} - \beta \log \frac{\pi_{\theta}(y_l \mid I, x)}{\pi_{\text{ref}}(y_l \mid I, x)} \right) \right]
$$

Where:
* $\sigma(\cdot)$ is the logistic sigmoid function.
* $\beta$ (typically $\beta = 0.1$) controls the strength of the KL-divergence penalty keeping $\pi_{\theta}$ close to $\pi_{\text{ref}}$.
* The implicit reward margin increases whenever the model assigns higher relative probability to the visually faithful answer $y_w$ and lower relative probability to the hallucinated answer $y_l$.

### Solving the "Likelihood Displacement" Trap in Multimodal DPO
A well-known failure mode in standard DPO—especially on multimodal data where $y_w$ and $y_l$ share 80%–90% of the same tokens—is **likelihood displacement**: the model satisfies the DPO objective by pushing the log-probabilities of *both* $y_w$ and $y_l$ downward (as long as $y_l$ drops faster than $y_w$). This degrades generation quality and causes weird repetitions or overly terse outputs.

We prevent this with two deliberate engineering choices:
1. **SFT Regularization Anchor (RPO Loss):** In Hugging Face `TRL`, we enable `rpo_alpha=0.1` alongside the DPO loss. This adds a lightweight negative log-likelihood (NLL) term on $y_w$:
   $$
   \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DPO}} + \alpha \cdot \mathcal{L}_{\text{NLL}}(y_w \mid I, x)
   $$
   This anchors the probability of the correct grounded response while DPO pushes down the hallucinated response.
2. **PEFT Reference-Free Memory Sharing:** By training with QLoRA and passing `ref_model=None` to `DPOTrainer`, TRL computes $\pi_{\text{ref}}$ log-probabilities by temporarily disabling the LoRA adapter weights on the exact same base model in VRAM. This cuts base-model VRAM usage in half without any approximation.

---

## 3. Building the Transformed Dataset (`VisGround-DPO-3K`)

Our goal is to contribute a genuinely valuable, original dataset to Hugging Face—**not** a copy-paste mirror of existing benchmarks. We achieve this through **programmatic transformation**: taking open, well-licensed VQA datasets and constructing verified, adversarial preference pairs with metadata explaining *what* was hallucinated.

### 3.1 Source Dataset Mix & Licensing
We sample **4,500 raw examples** across three complementary visual domains so that after strict filtering, we retain **~2,500–2,800 high-signal training pairs** and a **300-pair held-out evaluation split**:

| Domain | Source Dataset(s) | Share | Grounding Skill Targeted |
| :--- | :--- | :---: | :--- |
| **Natural Scenes & Spatial Reasoning** | GQA / COCO Captions / VQA v2 | 40% | Object existence, exact counting, color/attribute accuracy, spatial relations (`left`/`right`/`above`). |
| **Document & Scene Text (OCR)** | DocVQA / TextVQA | 35% | Reading exact dates, invoice totals, street signs, and labels without guessing digits. |
| **Charts & Structured Visuals** | ChartQA / PlotQA | 25% | Reading bar heights, legend mappings, trends, and comparative values accurately. |

> **Dataset Hygiene Note:** Ensure all sampled rows come strictly from the official `train` splits of the source datasets so there is zero data leakage into evaluation benchmarks (POPE, HallusionBench, or validation splits). Document every upstream source license clearly in the Hugging Face Dataset Card.

### 3.2 Dual-Track Hard-Negative Generation
To make the dataset both **precise** and **model-relevant**, we generate rejected responses using two complementary strategies:

#### Track A: Targeted Atomic Edits (60% of dataset)
Instead of hoping a model hallucinates randomly, we take the verified ground-truth answer (`chosen`) and prompt a fast local text LLM (e.g., `Qwen3-8B-Instruct` in 4-bit, running locally on the RTX 5060 Ti) to make **exactly one subtle, plausible factual corruption** while preserving grammar, tone, and sentence length.

We assign each sample one targeted corruption type from a structured **Hallucination Taxonomy**:
* `count_error`: Perturb an integer by $\pm 1$ or $\pm 2$ (e.g., `"3 bicycles"` to `"4 bicycles"`).
* `attribute_swap`: Swap a visual attribute such as color, material, or state (e.g., `"red jacket"` to `"blue jacket"`).
* `spatial_flip`: Invert a spatial preposition (e.g., `"to the left of"` to `"to the right of"`).
* `object_hallucination`: Insert one contextually plausible but absent object (e.g., adding `"next to a coffee mug"` on a desk scene) or swap an entity with a visual neighbor (`"dog"` to `"cat"`).
* `ocr_drift`: Perturb a single digit, date, or currency amount (e.g., `"$14.50"` to `"$19.50"` or `"2021"` to `"2024"`).

#### Track B: On-Policy Mistake Mining (40% of dataset)
DPO works best when a substantial fraction of `rejected` samples represent mistakes the **target base VLM actually tends to make** (on-policy data).
1. Run our base VLM (`Qwen3-VL-4B-Instruct`) on the sampled `(image, prompt)` inputs with `temperature=0.7`, `top_p=0.9`, generating $N = 4$ candidate responses per image.
2. Score each candidate against the ground-truth `chosen` answer using our contradiction filter below.
3. If at least one candidate is fluent yet factually contradicts the ground truth, select the **highest-probability wrong generation** as `rejected`.

### 3.3 The 4-Stage Automated Hard-Negative Filter
Every generated `(chosen, rejected)` pair must pass all four automated quality gates before entering the final dataset:

1. **Stage 1 — Structural & Length-Bias Gate (Pure Python):**
   * Enforce a strict token/word length ratio so DPO cannot exploit length shortcuts:
     $$
     0.75 \le \frac{\text{len}(y_l)}{\text{len}(y_w)} \le 1.25
     $$
   * Reject empty strings, refusal boilerplates (`"I cannot determine"`, `"As an AI"`), or degenerate n-gram loops (any 4-gram repeating $\ge 3$ times).

2. **Stage 2 — Semantic Similarity Bandpass Filter (Embedding Model):**
   * Encode $y_w$ and $y_l$ using `BAAI/bge-small-en-v1.5` (runs through 4,500 pairs in $< 15$ seconds on GPU).
   * Compute cosine similarity $s = \cos(\mathbf{e}_w, \mathbf{e}_l)$ and retain only the hard-negative band:
     $$
     0.70 \le s \le 0.96
     $$
   * Pairs with $s < 0.70$ are discarded as off-topic nonsense; pairs with $s > 0.96$ are discarded as near-identical paraphrases.

3. **Stage 3 — Factual Contradiction Verification (NLI Model):**
   * Run `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` bidirectionally on $(y_w, y_l)$.
   * Keep the pair only if:
     $$
     P(\text{contradiction}) > 0.70 \quad \text{and} \quad P(\text{entailment}) < 0.20
     $$
   * This mathematically separates true factual flips (`"3 red bikes"` vs. `"4 blue bikes"`) from harmless synonyms (`"3 red bikes"` vs. `"three crimson bicycles"`).

4. **Stage 4 — Base-VLM Plausibility Check (Log-Probability Filter):**
   * Run a single forward pass of the base VLM over `(image, prompt, rejected)` to measure average per-token negative log-likelihood (perplexity).
   * Drop the bottom 10% highest-perplexity outliers: if the base model already considers a rejected answer wildly improbable, it contributes almost zero useful DPO gradient.

### 3.4 Final Hugging Face Dataset Schema
Formatting the dataset natively for Hugging Face `TRL` `DPOTrainer` (conversational multimodal format) makes it plug-and-play for the community:

```json
{
  "images": ["<PIL.Image>"],
  "prompt": [
    {
      "role": "user",
      "content": [
        {"type": "image"},
        {"type": "text", "text": "How many red bicycles are parked in front of the storefront, and what is the sign color?"}
      ]
    }
  ],
  "chosen": [
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "There are 3 red bicycles parked in front of the storefront beneath a green sign."}
      ]
    }
  ],
  "rejected": [
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "There are 4 red bicycles parked in front of the storefront beneath a blue sign."}
      ]
    }
  ],
  "source_dataset": "gqa",
  "error_type": "count_error+attribute_swap",
  "neg_method": "atomic_edit",
  "cosine_similarity": 0.91,
  "nli_contradiction": 0.94
}
```

---

## 4. Model Selection & Hardware Strategy

### Primary Base Model Choice
We select **`Qwen/Qwen3-VL-4B-Instruct`** (loaded in 4-bit NF4 via Unsloth or `bitsandbytes`).

* **Why `Qwen3-VL-4B-Instruct`?**
  * **High Signal-to-Size Ratio:** State-of-the-art OCR, spatial perception, and dynamic resolution handling in the sub-5B class.
  * **High Community Demand:** Strong ecosystem support across `transformers`, `trl`, `unsloth`, `vLLM`, and `llama.cpp`/Ollama (making GGUF release effortless).
  * **Hardware Fit:** At 4B parameters in 4-bit QLoRA (~3.0 GB base weights), it leaves ~13 GB of VRAM headroom on the RTX 5060 Ti for vision activations, optimizer states, and DPO forward/backward passes.
* **Fast-Iteration Alternative:** **`Qwen/Qwen3-VL-2B-Instruct`** (or **`Qwen/Qwen2.5-VL-3B-Instruct`**) if you want sub-90-minute iteration cycles for running multiple hyperparameter ablations ($\beta \in \{0.05, 0.1, 0.2\}$).

### What Parts of the VLM Should We Fine-Tune?
A VLM consists of three components: **Vision Encoder (ViT)**, **Multimodal Projector / Merger**, and **Language Model Backbone (LLM)**.

For a 2,500-example DPO run targeting hallucination reduction:
* **Freeze the Vision Encoder (ViT):** The pretrained ViT already extracts rich visual features. Unfreezing it on a small preference dataset risks destabilizing low-level feature extraction and drastically increases VRAM usage.
* **Adapt the Multimodal Projector + LLM Linear Layers:** Attach LoRA adapters to the LLM attention and MLP layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) **and** the vision-to-language merger/projector layers. This directly recalibrates how the LLM attends to visual tokens versus text priors.

---

## 5. End-to-End Implementation & Training Configuration

### 5.1 Software Stack
* **Core Training:** `torch` (CUDA 12.8+ for Blackwell/RTX 50-series), `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `unsloth` (for fused kernels and 50%+ VRAM reduction).
* **Data Pipeline:** `datasets`, `sentence-transformers` (filtering), `vllm` or `transformers` (on-policy rollout generation).
* **Tracking & Evaluation:** `wandb` (or TensorBoard) + `lmms-eval` (standardized VLM benchmarking).

### 5.2 Image Resolution & Token Control (Critical for Speed & VRAM)
Dynamic-resolution VLMs can generate thousands of visual tokens for a single 4K image, causing sudden OOM spikes during DPO.
* **Cap image resolution during preprocessing:** Set processor bounds to `min_pixels = 256 * 28 * 28` and `max_pixels = 512 * 28 * 28` (roughly $512 \times 512$ effective resolution, capping images around ~250–350 vision tokens).
* **TRL VLM Gotcha:** Always set `max_length=None` in `DPOConfig`. If TRL truncates a sequence from the left or right, it can slice off special `<|image_pad|>` tokens and crash the vision-text alignment tensor shapes. Instead, filter out any text prompts longer than 512 text tokens during dataset preparation.

### 5.3 Hyperparameters (Optimized for RTX 5060 Ti 16 GB)

| Category | Parameter | Value | Rationale |
| :--- | :--- | :--- | :--- |
| **Quantization** | `load_in_4bit` / `quant_type` | `True` / `nf4` | Keeps base model footprint $\approx 3.0\text{ GB}$ VRAM. |
| **Compute Precision** | `bf16` | `True` | Native on RTX 5060 Ti; avoids `fp16` gradient overflow in RLHF. |
| **LoRA Config** | `r` / `lora_alpha` / `dropout` | `16` / `32` / `0.05` | Balanced capacity to shift grounding behavior without overfitting. |
| **DPO Objective** | `beta` | `0.1` | Standard KL penalty; prevents straying too far from base fluency. |
| **Anchor Loss** | `rpo_alpha` | `0.1` | Prevents multimodal likelihood displacement on `chosen` tokens. |
| **Optimization** | `learning_rate` / scheduler | $5 \times 10^{-6}$ / `cosine` | DPO requires $10\times$–$20\times$ lower LR than SFT to stay stable. |
| **Batching** | `per_device_batch` $\times$ `grad_accum` | $1 \times 16 = 16$ | Stable preference gradient estimate within 16 GB VRAM. |
| **Optimizer** | `optim` | `paged_adamw_8bit` | Cuts optimizer state memory by 75% with negligible quality loss. |
| **Memory Saver** | `gradient_checkpointing` | `True` (Unsloth mode) | Essential to keep peak VRAM under ~12–13 GB. |
| **Duration** | `num_train_epochs` | `2` (~312 steps for 2.5K pairs) | More than 2–3 epochs on 2.5K DPO pairs typically overfits. |

### 5.4 Time & VRAM Budget Breakdown (RTX 5060 Ti 16 GB)

| Pipeline Stage | Peak VRAM | Estimated Wall Time |
| :--- | :---: | :---: |
| 1. Raw sampling & atomic negative generation (2,700 pairs via local 8B LLM) | ~7 GB | ~25–35 min |
| 2. On-policy rollout mining (1,800 images $\times$ 4 rollouts via base 4B VLM) | ~8 GB | ~35–45 min |
| 3. 4-Stage Automated Hard-Negative Filtering (Embeddings + NLI + Log-Prob) | ~5 GB | ~15–20 min |
| 4. Multimodal DPO Training (2,500 pairs, 2 epochs, QLoRA 4-bit) | ~11–13 GB | **~1.5–2.2 hours** |
| 5. Benchmark Evaluation (POPE + Held-out Split + Sanity Check) | ~8 GB | ~25–35 min |
| **Total End-to-End Pipeline** | **$< 14$ GB** | **~3.0–4.0 hours** |

*(Note: Training alone takes only ~1.5–2.2 hours, leaving plenty of room to run an ablation comparing Track A only vs. Track A + Track B!)*

### 5.5 Diagnostics: What to Watch During Training
Log these four curves to Weights & Biases (or TensorBoard) to verify healthy DPO convergence:
1. **`rewards/margins`** ($\text{reward}_{\text{chosen}} - \text{reward}_{\text{rejected}}$): Should climb steadily from $0.0$ to $1.5$–$3.5$. If it skyrockets past $10.0$ quickly, lower the learning rate or increase `beta`.
2. **`rewards/accuracies`**: Should rise from ~50% (random) to 75%–88% on the validation split.
3. **`logps/chosen` vs. `logps/rejected`**: `logps/rejected` should drop cleanly, while `logps/chosen` should stay flat or rise slightly. If `logps/chosen` plunges steeply alongside `logps/rejected`, increase `rpo_alpha` (e.g., from `0.1` to `0.25`).
4. **Qualitative Spot-Checks:** Every 100 steps, run greedy decoding on 5 fixed tricky images (counting, OCR, absent object probe) to ensure the model hasn't developed degenerate repetition or overly short "yes/no" collapse.

---

## 6. Evaluation & Proof of Impact

Never release a fine-tuned model without quantitative before-and-after metrics. We evaluate three checkpoints side-by-side:
1. **Baseline:** `Qwen/Qwen3-VL-4B-Instruct` (zero-shot)
2. **SFT-Only Control (Optional Ablation):** Trained only on the `chosen` split (~40 min run) to prove that DPO specifically outperforms SFT at reducing hallucinations.
3. **Final Model:** `Qwen3-VL-4B-VisGround-DPO`

### Benchmark Suite
1. **POPE (Polling-based Object Probing Evaluation):** The gold-standard hallucination benchmark using `Yes/No` probes across three splits (`Random`, `Popular`, `Adversarial`). Report **Accuracy**, **F1 Score**, and **Yes-Ratio** (a balanced model stays close to 50% Yes-Ratio rather than saying "Yes" to everything).
2. **HallusionBench:** Tests whether the model relies on visual pixels versus memorized language biases on deceptive/edited images. Report **aAcc** (all accuracy) and **fAcc** (figure-level consistency).
3. **VisGround Held-Out Eval (300 pairs):**
   * *Pairwise Win Rate:* Percentage of held-out pairs where our DPO model assigns higher log-probability to `chosen` than `rejected`.
   * *LLM-as-a-Judge / Exact Match* on OCR and counting accuracy.
4. **General Capability Retention Check (Anti-Forgetting):** Run a quick 300-sample subset of **DocVQA** or **MMStar** to confirm general reasoning did not regress.

### Model Card Results Table Template
```markdown
| Model | POPE (Adv. F1) ↑ | POPE (Yes-Ratio) | HallusionBench (aAcc) ↑ | VisGround-Eval Acc ↑ | DocVQA Retention ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-4B-Instruct (Base) | -- | -- | -- | -- | -- |
| Qwen3-VL-4B-SFT (Control) | -- | -- | -- | -- | -- |
| **Qwen3-VL-4B-VisGround-DPO (Ours)** | **--** | **--** | **--** | **--** | **--** |
```

---

## 7. Hugging Face Release & Portfolio Showcase Plan

To make this project stand out to ML engineers and hiring teams, release it as a cohesive **3-part Hugging Face Collection**:

### 1. The Dataset Repo (`your-username/VisGround-DPO-3K`)
* Upload cleanly formatted Parquet files (`train` and `eval` splits) so the **Hugging Face Dataset Viewer** renders images, prompts, `chosen`, and `rejected` columns out of the box.
* Write a thorough **Dataset Card (`README.md`)** explaining:
  * The exact error taxonomy (`count_error`, `ocr_drift`, etc.) with real visual examples.
  * Filtering funnel statistics (e.g., `4,500 raw -> 3,620 length/struct -> 3,110 embedding band -> 2,840 NLI verified -> 2,800 final`).
  * Full citations and license compatibility notes for COCO, GQA, DocVQA, and ChartQA.

### 2. The Model Repos (`your-username/Qwen3-VL-4B-VisGround-DPO`)
* Push the **LoRA Adapter** (`adapter_model.safetensors`), the **Merged `bf16` Model** (using `model.merge_and_unload()`), and quantized **GGUF weights** (`Q4_K_M`, `Q8_0` + `mmproj` vision projector file) so users can test it locally in Ollama or LM Studio immediately.
* Include copy-pasteable `transformers` inference code, training hyperparameters, W&B loss/margin plots, and the before-vs-after benchmark table in the Model Card.

### 3. The Interactive Demo Space (`your-username/VisGround-DPO-Arena`)
* Build a clean **Gradio Space** where a user uploads an image (or clicks pre-loaded tricky counting/OCR examples) and sees **Base Model vs. VisGround-DPO** responses side by side.
* Highlight failure cases where the base model hallucinates an object or misreads a receipt total while your DPO-aligned model stays visually grounded.

---

## 8. Suggested 5-Day Execution Roadmap

| Day | Milestone | Key Deliverable |
| :--- | :--- | :--- |
| **Day 1** | Environment setup & baseline benchmarking | Run `lmms-eval` on `Qwen3-VL-4B-Instruct` (POPE + HallusionBench) to lock in baseline numbers. |
| **Day 2** | Dataset transformation & hard-negative mining | Run Track A (atomic edits) + Track B (on-policy rollouts) on 4,500 raw samples. |
| **Day 3** | 4-Stage filtering & Hugging Face dataset release | Filter down to ~2,800 pairs, manually inspect 50 random samples, and publish `VisGround-DPO-3K` on HF. |
| **Day 4** | Multimodal DPO training & ablation | Run 2-epoch QLoRA DPO (+ optional SFT control), inspect W&B reward margins and qualitative outputs. |
| **Day 5** | Final evaluation, GGUF export & HF launch | Benchmark final model, merge & quantize to GGUF, publish Model Card + side-by-side Gradio Space. |