import time

import gradio as gr
import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

try:  # ZeroGPU on Hugging Face Spaces; no-op locally
    import spaces
    gpu_decorator = spaces.GPU(duration=60)
except ImportError:
    def gpu_decorator(fn):
        return fn

BASE_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
DPO_MODEL_ID = "tiptoghosh/SmolVLM-500M-VeriSight-DPO"
DATASET_ID = "tiptoghosh/verisight-dpo-3k"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

print(f"Loading models on {DEVICE} ({DTYPE})...")
processor = AutoProcessor.from_pretrained(DPO_MODEL_ID)

base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_ID, dtype=DTYPE, low_cpu_mem_usage=True
).to(DEVICE)
base_model.eval()

dpo_model = AutoModelForImageTextToText.from_pretrained(
    DPO_MODEL_ID, dtype=DTYPE, low_cpu_mem_usage=True
).to(DEVICE)
dpo_model.eval()


def load_preset_examples() -> list[list]:
    """Fetches up to 4 diverse count/spatial/ocr/attribute examples from the held-out test split."""
    try:
        ds = load_dataset(DATASET_ID, split="test")
    except Exception as e:  # keep the demo usable even if the dataset is unreachable
        print(f"Could not load preset examples: {e}")
        return []
    picked_types = set()
    examples = []
    for row in ds:
        ptype = row["perturbation_type"]
        if ptype in {"count", "spatial", "ocr", "attribute"} and ptype not in picked_types:
            picked_types.add(ptype)
            img = row["images"][0].convert("RGB")
            img.thumbnail((768, 768))
            q_text = next(c["text"] for c in row["prompt"][0]["content"] if c["type"] == "text")
            gt_text = row["chosen"][0]["content"][0]["text"]
            examples.append([img, q_text, gt_text])
        if len(examples) == 4:
            break
    return examples


def run_single_model(model, image: Image.Image, question: str) -> tuple[str, float]:
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question.strip()}],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(DEVICE)
    if DEVICE == "cuda":
        inputs = {k: v.to(DTYPE) if v.is_floating_point() else v for k, v in inputs.items()}

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    elapsed = time.perf_counter() - t0

    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    answer = processor.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, elapsed


@gpu_decorator
def compare_models(image: Image.Image | None, question: str):
    if image is None:
        msg = "Please upload an image or click an example below."
        return msg, msg
    if not question or not question.strip():
        msg = "Please enter a visual question."
        return msg, msg

    rgb_img = image.convert("RGB")
    rgb_img.thumbnail((768, 768))

    base_ans, base_sec = run_single_model(base_model, rgb_img, question)
    dpo_ans, dpo_sec = run_single_model(dpo_model, rgb_img, question)

    base_out = f"{base_ans}\n\n---\n*Latency: {base_sec:.2f}s ({DEVICE.upper()})*"
    dpo_out = f"**{dpo_ans}**\n\n---\n*Latency: {dpo_sec:.2f}s ({DEVICE.upper()})*"
    return base_out, dpo_out


def clear_reference_on_upload():
    return ""


preset_examples = load_preset_examples()

with gr.Blocks(title="SmolVLM-500M-VeriSight-DPO Arena") as demo:
    gr.Markdown(
        """
        # VeriSight-DPO: Visual Hallucination Mitigation Arena
        Compare **[HuggingFaceTB/SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct)** (Baseline) against **[tiptoghosh/SmolVLM-500M-VeriSight-DPO](https://huggingface.co/tiptoghosh/SmolVLM-500M-VeriSight-DPO)** aligned with hard-negative Multimodal DPO on **[tiptoghosh/verisight-dpo-3k](https://huggingface.co/datasets/tiptoghosh/verisight-dpo-3k)**.

        **Test Split Highlights (N = 300):** Pairwise Preference Accuracy **84.33% → 96.67% (+12.34%)** · Counting Hallucinations **38.95% → 15.79% (-23.16%)**
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Input Image", height=340)
            question_input = gr.Textbox(
                label="Visual Question",
                placeholder="e.g., How many people are shown in the image?",
                lines=2,
            )
            gt_reference = gr.Textbox(
                label="Dataset Ground Truth (for preset test examples)",
                placeholder="Shown automatically when clicking a preset example below",
                interactive=False,
            )
            run_btn = gr.Button("Compare Baseline vs. Post-DPO", variant="primary")

        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### Baseline (`SmolVLM-500M-Instruct`)")
                base_box = gr.Markdown("*Click a preset example or upload an image to compare.*")

            with gr.Group():
                gr.Markdown("### Post-DPO (`SmolVLM-500M-VeriSight-DPO`)")
                dpo_box = gr.Markdown("*Click a preset example or upload an image to compare.*")

    image_input.upload(fn=clear_reference_on_upload, outputs=[gt_reference])

    run_btn.click(fn=compare_models, inputs=[image_input, question_input], outputs=[base_box, dpo_box])
    question_input.submit(fn=compare_models, inputs=[image_input, question_input], outputs=[base_box, dpo_box])

    if preset_examples:
        gr.Examples(
            examples=preset_examples,
            inputs=[image_input, question_input, gt_reference],
            label="Held-Out Test Split Examples (Click any row to load)",
        )

if __name__ == "__main__":
    demo.launch()
