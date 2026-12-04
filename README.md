# VeriSight-DPO: End-to-End Multimodal Preference Alignment for Visual Hallucination Mitigation

[![Dataset on Hugging Face](https://img.shields.io/badge/🤗%20Dataset-verisight--dpo--3k-blue)](https://huggingface.co/datasets/tiptoghosh/verisight-dpo-3k)
[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Model-SmolVLM--500M--VeriSight--DPO-yellow)](https://huggingface.co/tiptoghosh/SmolVLM-500M-VeriSight-DPO)
[![Live Demo Space](https://img.shields.io/badge/🤗%20Space-VeriSight--DPO--Arena-green)](https://huggingface.co/spaces/tiptoghosh/VeriSight-DPO-Arena)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](https://opensource.org/licenses/Apache-2.0)

**VeriSight-DPO** is an end-to-end open-source pipeline for curating hard-negative multimodal preference data, aligning compact Vision-Language Models (VLMs) via **Direct Preference Optimization (DPO)** with NLL regularization (`loss_type=["sigmoid", "sft"]`), and benchmarking visual hallucination reduction across object counting, spatial reasoning, document OCR, and object attributes.

Built and trained end-to-end on a single consumer **NVIDIA RTX 5060 Ti (16GB VRAM)**, the pipeline produces three public Hugging Face artifacts:

| Artifact | Repository | Description |
| :--- | :--- | :--- |
| **Preference Dataset** | [`tiptoghosh/verisight-dpo-3k`](https://huggingface.co/datasets/tiptoghosh/verisight-dpo-3k) | 3,011 length-matched, NLI-verified multimodal preference pairs (`2,411` train / `300` val / `300` test) |
| **Aligned VLM (Merged `bf16`)** | [`tiptoghosh/SmolVLM-500M-VeriSight-DPO`](https://huggingface.co/tiptoghosh/SmolVLM-500M-VeriSight-DPO) | `SmolVLM-500M-Instruct` aligned via Multimodal DPO + SFT regularization |
| **Interactive Arena Demo** | [`tiptoghosh/VeriSight-DPO-Arena`](https://huggingface.co/spaces/tiptoghosh/VeriSight-DPO-Arena) | Side-by-side Gradio Space comparing Baseline vs. Post-DPO outputs in real time |

---

## Key Results at a Glance

Evaluated deterministically (`do_sample=False`) on the held-out **300-pair test split** of `tiptoghosh/verisight-dpo-3k`:

* **+12.34% Pairwise Preference Accuracy:** Rose from **84.33% → 96.67%** (length-normalized log-probability), while the mean log-probability margin (`chosen - rejected`) widened more than 3× from **+0.6010 → +1.9532**.
* **+11.33% Free-Form Grounded Rate:** Semantic entailment against ground truth (`DeBERTa-v3-base-mnli-fever-anli`, `entailment >= 0.70`) climbed from **62.67% → 74.00%**, with Token F1 increasing from **0.4695 → 0.7468 (+0.2773)**.
* **-59.5% Relative Reduction in Counting Hallucinations:** On `count` (`tallyqa`, N = 95), preference accuracy jumped **+24.21%** (`69.47% → 93.68%`) and free-form hallucinations fell from **38.95% → 15.79% (-23.16%)**—eliminating the base model's bias toward defaulting single-object scenes to *"There are two..."*.
* **+14.92% Spatial Preference Accuracy:** On `spatial` (`vsr`, N = 67), preference accuracy increased from **82.09% → 97.01%**.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│                     STAGE 1: HARD-NEGATIVE DATASET CURATION                      │
│                                                                                  │
│  HuggingFaceM4/the_cauldron (4,500 raw image-QA pairs)                           │
│   ├── tallyqa (1,500) · docvqa (1,500) · vsr (750) · cocoqa (750)                │
│         │                                                                        │
│         ▼                                                                        │
│  [Prompt Cleaning + Atomic-Edit Synthesis via local Ollama qwen2.5:7b-instruct]   │
│   ├── chosen  : Ground-truth 1-sentence visual statement (mean 7.83 words)        │
│   └── rejected: Single-fact contradiction, length-matched (mean 7.81 words)      │
│         │                                                                        │
│         ▼                                                                        │
│  [Multi-Stage Automated Verification Funnel]                                     │
│   ├── Gate 1: Structural & Length Parity (0.75–1.25 ratio / <=2w delta) -> 4,436 │
│   ├── Gate 2: BAAI/bge-small-en-v1.5 Cosine Bandpass [0.70, 0.985]      -> 4,309 │
│   ├── Gate 3: DeBERTa-v3 NLI Contradiction >= 0.70 & Entailment <= 0.20 -> 3,990 │
│   └── Gate 4: Source Balancing (cap 850/subset) + Stratified Split      -> 3,011 │
│         │                                                                        │
│         ▼                                                                        │
│  tiptoghosh/verisight-dpo-3k  [train: 2,411 | val: 300 | test: 300]              │
└──────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│               STAGE 2: MULTIMODAL DPO ALIGNMENT & EVALUATION                     │
│                                                                                  │
│  HuggingFaceTB/SmolVLM-500M-Instruct                                             │
│   ├── SigLIP Vision Encoder: Frozen                                              │
│   └── Llama Text Decoder   : LoRA (r=16, alpha=32) on all linear projections     │
│         │                                                                        │
│         ▼                                                                        │
│  TRL DPOTrainer (beta=0.1, loss_type=["sigmoid", "sft"], loss_weights=[1.0, 0.2])│
│   ├── Single-model PEFT reference toggle (ref_model=None)                        │
│   └── Full-resolution visual tokens preserved (max_length=None, bf16)            │
│         │                                                                        │
│         ▼                                                                        │
│  Evaluation Suite (Assistant-Token Log-Prob Masking + DeBERTa NLI Grounding)     │
│   ├── tiptoghosh/SmolVLM-500M-VeriSight-DPO (Merged bf16 Model)                  │
│   └── tiptoghosh/VeriSight-DPO-Arena (Gradio Side-by-Side Comparison Space)      │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Dataset Curation Pipeline (`tiptoghosh/verisight-dpo-3k`)

Synthetic preference datasets often suffer from **length bias** (`chosen` noticeably longer than `rejected`) or **easy negatives** (off-topic or ungrammatical rejections that teach surface style shortcuts rather than visual grounding). **VeriSight-DPO-3K** enforces strict length parity and automated NLI contradiction verification on every pair.

### Filtering Funnel

| Pipeline Stage | Retained Pairs | % of Raw Input | Verification Criteria |
| :--- | ---: | ---: | :--- |
| Raw Candidates (`the_cauldron`) | 4,500 | 100.00% | Streamed `tallyqa` (1,500), `docvqa` (1,500), `vsr` (750), `cocoqa` (750); images resized to `max_side <= 1024px` RGB |
| Stage 1: Structural & Length Parity | 4,436 | 98.58% | Full sentences (`>= 3` words), length ratio `0.75–1.25` or `<= 2` word delta, no refusals or n-gram loops |
| Stage 2: Semantic Similarity Bandpass | 4,309 | 95.76% | `BAAI/bge-small-en-v1.5` cosine similarity in `[0.70, 0.985]` (removes off-topic edits while retaining subtle 1-token flips) |
| Stage 3: NLI Contradiction Gate | 3,990 | 88.67% | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` `contradiction >= 0.70` and `entailment <= 0.20` |
| **Final Balanced Dataset** | **3,011** | **66.91%** | Capped at `850` per source (highest contradiction scores) and stratified into `2,411` train / `300` val / `300` test |

### Dataset Quality & Composition Statistics

| Metric / Breakdown | Value / Distribution |
| :--- | :--- |
| **Mean Response Word Length** | `chosen`: **7.83 words** · `rejected`: **7.81 words** (`0.02`-word delta eliminates length hacking) |
| **Mean Embedding Similarity** | **0.896** (`BAAI/bge-small-en-v1.5`) |
| **Mean NLI Contradiction Score** | **0.997** (`DeBERTa-v3-base-mnli-fever-anli`) |
| **By Source Subset** | `tallyqa`: 850 (28.23%) · `docvqa`: 850 (28.23%) · `vsr`: 668 (22.19%) · `cocoqa`: 643 (21.35%) |
| **By Perturbation Type** | `count`: 938 (31.15%) · `spatial`: 694 (23.05%) · `ocr`: 642 (21.32%) · `attribute`: 482 (16.01%) · `existence`: 178 (5.91%) · `other`: 77 (2.56%) |

---

## 2. Multimodal DPO Training Setup

To align `HuggingFaceTB/SmolVLM-500M-Instruct` without degrading its pretrained visual representations or causing likelihood displacement on concise answers:

* **Selective Text-Decoder LoRA:** Applied LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) exclusively to `text_model` linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) while keeping the SigLIP vision encoder frozen.
* **Hybrid DPO + NLL Loss:** Used TRL's `DPOTrainer` with `beta=0.1`, `loss_type=["sigmoid", "sft"]`, and `loss_weights=[1.0, 0.2]` to jointly maximize the preference margin and anchor log-likelihood on ground-truth `chosen` tokens.
* **Unclipped Vision Context:** Set `max_length=None` and `remove_unused_columns=False` so multi-tile vision patch tokens are never truncated mid-image, using `ref_model=None` to compute reference log-probabilities via adapter toggling.
* **Schedule & Hardware:** Effective batch size `16` (`per_device_train_batch_size=2`, `gradient_accumulation_steps=8`), cosine learning rate `5e-5` (`15` warmup steps), `2` epochs (`302` steps) in `bfloat16` with activation checkpointing on a single **NVIDIA RTX 5060 Ti (16GB VRAM)**.

---

## 3. Evaluation Methodology & Complete Benchmarks

### Dual-Axis Evaluation Protocol

1. **Assistant-Token-Only Pairwise Preference Scoring:** Locates the exact token boundary between `apply_chat_template(prompt, add_generation_prompt=True)` and `prompt + response`, masking out all image patch tokens and user prompt tokens so log-probabilities are measured strictly over assistant answer tokens.
2. **Free-Form Grounding & Hallucination Scoring:** Generates deterministic greedy outputs (`do_sample=False`, `max_new_tokens=64`) and scores `(premise=chosen, hypothesis=generated)` with `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, classifying responses as **Grounded** (`entailment >= 0.70`) or **Hallucinated** (`contradiction >= 0.70`), alongside normalized **Token F1**.

### Overall Test Results (`tiptoghosh/verisight-dpo-3k`, N = 300)

| Metric | Baseline (`SmolVLM-500M-Instruct`) | Post-DPO (`SmolVLM-500M-VeriSight-DPO`) | Delta |
| :--- | ---: | ---: | ---: |
| **Pairwise Pref. Accuracy (Length-Norm)** | 84.33% | **96.67%** | **+12.34%** |
| **Pairwise Pref. Accuracy (Total Log-Prob)** | 86.67% | **96.67%** | **+10.00%** |
| **Mean Log-Prob Margin (`chosen - rejected`)** | +0.6010 | **+1.9532** | **+1.3522** |
| **Token F1 (vs. Ground Truth)** | 0.4695 | **0.7468** | **+0.2773** |
| **Free-Form Grounded Rate (`Entailment >= 0.70`)** | 62.67% | **74.00%** | **+11.33%** |
| **Free-Form Hallucination Rate (`Contra >= 0.70`)** | 15.67% | **10.33%** | **-5.34%** |

### Breakdown by Hallucination (`perturbation_type`)

| Perturbation Type | Count | Base Pref Acc | Post-DPO Pref Acc | Pref Delta | Base Hallucinated | Post-DPO Hallucinated | Halluc. Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `count` | 95 | 69.47% | **93.68%** | **+24.21%** | 38.95% | **15.79%** | **-23.16%** |
| `spatial` | 67 | 82.09% | **97.01%** | **+14.92%** | 5.97% | **5.97%** | 0.00% |
| `attribute` | 50 | 88.00% | **98.00%** | **+10.00%** | 8.00% | 10.00% | +2.00% |
| `ocr` | 61 | 100.00% | **100.00%** | 0.00% | 0.00% | 4.92% | +4.92% |
| `existence` | 17 | 100.00% | **100.00%** | 0.00% | 5.88% | 17.65% | +11.77% |
| `other` | 10 | 100.00% | 90.00% | -10.00% | 10.00% | **10.00%** | 0.00% |

### Qualitative Before vs. After Examples (27 Hallucination-to-Grounded Fixes)

| Source / Type | Question | Ground Truth | Baseline Output | Post-DPO Output |
| :--- | :--- | :--- | :--- | :--- |
| `tallyqa` / `count` | How many people at the beach? | 1 person at the beach. | There are two people at the beach. | **1 person is at the beach.** |
| `tallyqa` / `count` | How many kites are shown? | 1 kite is shown. | There are two kites in the image. | **1 kite is shown.** |
| `tallyqa` / `count` | How many oven mitts are there? | There is 1 oven mitt. | There are two oven mitts. | **There is one oven mitt.** |
| `tallyqa` / `count` | How many people riding a horse? | 1 person is riding a horse. | There are two people riding a horse. | **1 person is riding the horse.** |
| `vsr` / `spatial` | Is the caption "The pizza is behind the sandwich." a true representation of the image? | No, the pizza is not behind the sandwich in the image. | No, there is no pizza or sandwich present in the image. | **No, the pizza is not behind the sandwich in the image.** |

---

## 4. Repository Structure

```text
verisight-dpo/
├── scripts/
│   ├── 01_sample_sources.py           # Stream & standardize 4,500 samples from HuggingFaceM4/the_cauldron
│   ├── 02_generate_negatives.py       # Synthesize chosen & atomic-edit rejected pairs via Ollama
│   ├── 02b_fix_short_candidates.py    # Repair short replies & strip benchmark brevity suffixes
│   └── 03_filter_hard_negatives.py    # 3-stage structural, BGE similarity & DeBERTa NLI filtering funnel
├── notebooks/
│   ├── 01_sampling_dataset.ipynb      # Interactive source sampling from HuggingFaceM4/the_cauldron
│   ├── 02_generate_negatives.ipynb    # Interactive hard-negative pair synthesis via Ollama
│   ├── 03_build_and_push.ipynb        # Stratified split, HF DatasetDict creation & Hub upload
│   ├── 04_baseline_evaluation.ipynb   # Baseline evaluation on held-out test split (300 pairs)
│   ├── 05_dpo_training.ipynb          # TRL DPOTrainer fine-tuning & training curve visualization
│   ├── 06_evaluation_dpo_model.ipynb  # Post-DPO evaluation & side-by-side Before-vs-After comparison
│   └── 07_publish_model.ipynb         # LoRA merge, Model Card generation & Hugging Face Hub upload
├── demo/
│   ├── app.py                         # Gradio side-by-side comparison app (VeriSight-DPO-Arena)
│   ├── requirements.txt               # Hugging Face Space dependencies
│   └── README.md                      # Space YAML metadata & documentation
├── docs/
│   └── hallucination_resistant_vlm_via_multimodal_dpo.md  # Project design & architecture documentation
├── results/
│   ├── baseline_smolvlm_500m.json     # Full baseline metrics & per-sample predictions
│   └── post_dpo_smolvlm_500m.json     # Full post-DPO metrics & per-sample predictions
├── pyproject.toml                     # Project metadata & dependencies (uv)
├── uv.lock                            # Locked dependency versions
├── LICENSE                            # Apache 2.0 license
└── README.md
```

---

## 5. Quickstart & Reproduction

### Installation

```bash
git clone [https://github.com/Tipto-Ghosh/verisight-dpo.git](https://github.com/Tipto-Ghosh/verisight-dpo.git)
cd verisight-dpo
uv sync
```

### Run Inference with `SmolVLM-500M-VeriSight-DPO`

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "tiptoghosh/SmolVLM-500M-VeriSight-DPO"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

image = Image.open("example.jpg").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "How many people are shown in the image?"},
        ],
    }
]

prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)

with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)

print(processor.decode(output_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### Reproduce Dataset, Training & Evaluation

1. **Dataset Construction (requires local Ollama with `qwen2.5:7b-instruct`):**
   ```bash
   uv run python scripts/01_sample_sources.py
   uv run python scripts/02_generate_negatives.py
   uv run python scripts/02b_fix_short_candidates.py
   uv run python scripts/03_filter_hard_negatives.py
   ```
   Then run `notebooks/03_build_and_push.ipynb` to build the stratified `DatasetDict` and push it to the Hugging Face Hub.
2. **Baseline Eval, DPO Alignment, Post-DPO Eval & Publishing:** Run `notebooks/04_baseline_evaluation.ipynb` → `notebooks/05_dpo_training.ipynb` → `notebooks/06_evaluation_dpo_model.ipynb` → `notebooks/07_publish_model.ipynb`.
3. **Launch the Local Gradio Comparison Arena:**
   ```bash
   uv run python demo/app.py
   ```

---

## Limitations & Future Work

* **Concise Response Style:** Responses in `verisight-dpo-3k` average ~7.8 words; the model is optimized for concise, grounded factual verification rather than multi-paragraph visual storytelling.
* **500M Vision Backbone Capacity:** While counting and spatial grounding improve substantially, dense multi-field OCR and rare existence queries (`existence`, N = 17) remain bounded by the 500M model's vision encoder resolution. Scaling the exact same `verisight-dpo-3k` recipe to `Qwen/Qwen3-VL-2B-Instruct` or `Qwen/Qwen3-VL-4B-Instruct` is a direct next step.

---

## Citation

```bibtex
@misc{ghosh2026verisightdpo,
  title        = {VeriSight-DPO: Hard-Negative Multimodal Preference Alignment for Visual Hallucination Mitigation},
  author       = {Ghosh, Tipto},
  year         = {2026},
  howpublished = {\url{[https://github.com/Tipto-Ghosh/verisight-dpo](https://github.com/Tipto-Ghosh/verisight-dpo)}}
}
```