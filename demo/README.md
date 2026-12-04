---
title: SmolVLM VeriSight DPO Arena
emoji: 👁️
colorFrom: indigo
colorTo: pink
sdk: gradio
app_file: app.py
pinned: false
suggested_hardware: zero-a10g
license: apache-2.0
short_description: Baseline vs DPO-aligned SmolVLM on visual hallucinations
models:
  - HuggingFaceTB/SmolVLM-500M-Instruct
  - tiptoghosh/SmolVLM-500M-VeriSight-DPO
datasets:
  - tiptoghosh/verisight-dpo-3k
---

# VeriSight-DPO: Visual Hallucination Mitigation Arena

Side-by-side comparison of the baseline
[SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) and
[SmolVLM-500M-VeriSight-DPO](https://huggingface.co/tiptoghosh/SmolVLM-500M-VeriSight-DPO),
which was aligned with hard-negative multimodal DPO on
[verisight-dpo-3k](https://huggingface.co/datasets/tiptoghosh/verisight-dpo-3k).

## Results (held-out test split, N = 300)

| Metric | Baseline | Post-DPO | Change |
|---|---|---|---|
| Pairwise preference accuracy | 84.33% | 96.67% | +12.34% |
| Counting hallucination rate | 38.95% | 15.79% | -23.16% |

## How to use

1. Click a preset example (count / spatial / OCR / attribute, drawn from the test split), or upload your own image and type a question.
2. Press **Compare Baseline vs. Post-DPO**.
3. Both models answer with greedy decoding (max 64 new tokens); latency is shown for each.

The "Dataset Ground Truth" box shows the reference answer for preset examples.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Runs on GPU (bfloat16) if available, otherwise CPU (float32, slower).

## Notes

- Images are downscaled to at most 768×768 before inference.
- A 500M-parameter model can still make mistakes; this demo is for research and illustration only.
- Project source: the VeriSight-DPO pipeline (hard-negative mining, QLoRA DPO alignment, POPE evaluation).
