import html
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

CUSTOM_CSS = """
.vs-hero {
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 12px;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(16, 185, 129, 0.05));
}
.vs-hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
}
.vs-title {
    margin: 0 !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}
.vs-subtitle {
    margin: 4px 0 0 0 !important;
    font-size: 0.94rem;
    opacity: 0.85;
}
.vs-links {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.vs-pill {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    text-decoration: none !important;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-primary);
    color: var(--body-text-color) !important;
}
.vs-pill:hover {
    border-color: #6366f1;
}
.vs-stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
}
.vs-stat-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 10px 14px;
    background: var(--background-fill-primary);
}
.vs-stat-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.72;
    font-weight: 600;
}
.vs-stat-val {
    font-size: 1.05rem;
    font-weight: 700;
    margin-top: 2px;
}
.vs-delta {
    color: #10b981;
    font-size: 0.82rem;
    font-weight: 600;
    margin-left: 4px;
}
.vs-out-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 16px 18px;
    background: var(--background-fill-primary);
    margin-bottom: 12px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}
.vs-out-card.dpo {
    border-color: rgba(99, 102, 241, 0.55);
    background: linear-gradient(180deg, rgba(99, 102, 241, 0.05), var(--background-fill-primary) 55%);
}
.vs-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border-color-primary);
}
.vs-model-name {
    font-weight: 700;
    font-size: 0.95rem;
}
.vs-badge {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.vs-badge-base {
    background: rgba(148, 163, 184, 0.18);
    color: var(--body-text-color);
}
.vs-badge-dpo {
    background: rgba(99, 102, 241, 0.16);
    color: #6366f1;
}
.vs-answer-text {
    font-size: 1.05rem;
    line-height: 1.55;
    min-height: 54px;
    margin: 0;
}
.vs-placeholder {
    opacity: 0.6;
    font-style: italic;
    font-size: 0.95rem;
}
.vs-card-footer {
    margin-top: 12px;
    padding-top: 8px;
    border-top: 1px dashed var(--border-color-primary);
    font-size: 0.78rem;
    opacity: 0.75;
    display: flex;
    justify-content: space-between;
}
.vs-gt-box {
    border: 1px solid rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.08);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.9rem;
    margin-top: 4px;
}
.vs-gt-title {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #10b981;
    margin-bottom: 3px;
}
"""

CATEGORY_LABELS = {
    "count": "Counting (TallyQA)",
    "spatial": "Spatial (VSR)",
    "ocr": "Document OCR (DocVQA)",
    "attribute": "Attribute (COCO-QA)",
}

# Prioritized questions from the held-out test split that showcase hallucination fixes
SHOWCASE_QUERIES = (
    "How many people at the beach?",
    "How many kites are shown?",
    "How many oven mitts are there?",
    "Is the caption \"The pizza is behind the sandwich.\" a true representation of the image?",
)


def render_model_card(
    title: str,
    badge_text: str,
    is_dpo: bool,
    answer: str | None = None,
    latency: float | None = None,
    placeholder: str = "Upload an image or select a test example on the left, then click Compare Models.",
) -> str:
    card_cls = "vs-out-card dpo" if is_dpo else "vs-out-card"
    badge_cls = "vs-badge vs-badge-dpo" if is_dpo else "vs-badge vs-badge-base"

    if answer is None:
        body_html = f'<p class="vs-answer-text vs-placeholder">{html.escape(placeholder)}</p>'
        footer_html = "<span>Ready for inference</span><span>Max tokens: 64 · Greedy</span>"
    else:
        weight = "600" if is_dpo else "400"
        body_html = f'<p class="vs-answer-text" style="font-weight:{weight};">{html.escape(answer)}</p>'
        footer_html = (
            f"<span>Latency: <b>{latency:.2f}s</b> ({DEVICE.upper()})</span>"
            f"<span>Precision: {str(DTYPE).replace('torch.', '')}</span>"
        )

    return f"""
    <div class="{card_cls}">
        <div class="vs-card-header">
            <span class="vs-model-name">{html.escape(title)}</span>
            <span class="{badge_cls}">{html.escape(badge_text)}</span>
        </div>
        {body_html}
        <div class="vs-card-footer">{footer_html}</div>
    </div>
    """


def render_gt_banner(gt_text: str) -> gr.update:
    if not gt_text or not gt_text.strip():
        return gr.update(value="", visible=False)
    banner_html = f"""
    <div class="vs-gt-box">
        <div class="vs-gt-title">Held-Out Test Ground Truth</div>
        <div>{html.escape(gt_text.strip())}</div>
    </div>
    """
    return gr.update(value=banner_html, visible=True)


def load_preset_examples() -> list[list]:
    """Fetches 4 diverse examples prioritizing clear hallucination-to-grounded test cases."""
    try:
        ds = load_dataset(DATASET_ID, split="test")
    except Exception as e:
        print(f"Could not load preset examples: {e}")
        return []

    picked_types = set()
    examples_by_type = {}

    # Pass 1: Look for high-contrast showcase examples first
    for row in ds:
        ptype = row["perturbation_type"]
        if ptype not in CATEGORY_LABELS or ptype in picked_types:
            continue
        q_text = next(c["text"] for c in row["prompt"][0]["content"] if c["type"] == "text")
        if q_text in SHOWCASE_QUERIES:
            picked_types.add(ptype)
            img = row["images"][0].convert("RGB")
            img.thumbnail((768, 768))
            gt_text = row["chosen"][0]["content"][0]["text"]
            examples_by_type[ptype] = [CATEGORY_LABELS[ptype], img, q_text, gt_text]

    # Pass 2: Fill any remaining domains (ocr, attribute, etc.)
    for row in ds:
        ptype = row["perturbation_type"]
        if ptype in CATEGORY_LABELS and ptype not in picked_types:
            picked_types.add(ptype)
            img = row["images"][0].convert("RGB")
            img.thumbnail((768, 768))
            q_text = next(c["text"] for c in row["prompt"][0]["content"] if c["type"] == "text")
            gt_text = row["chosen"][0]["content"][0]["text"]
            examples_by_type[ptype] = [CATEGORY_LABELS[ptype], img, q_text, gt_text]
        if len(examples_by_type) == 4:
            break

    order = ["count", "spatial", "ocr", "attribute"]
    return [examples_by_type[k] for k in order if k in examples_by_type]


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
        warn = "Please upload an image or click a preset test example below."
        return (
            render_model_card("SmolVLM-500M-Instruct", "Baseline · Unaligned", False, placeholder=warn),
            render_model_card("SmolVLM-500M-VeriSight-DPO", "Post-DPO · VeriSight Aligned", True, placeholder=warn),
        )
    if not question or not question.strip():
        warn = "Please enter a visual question before running comparison."
        return (
            render_model_card("SmolVLM-500M-Instruct", "Baseline · Unaligned", False, placeholder=warn),
            render_model_card("SmolVLM-500M-VeriSight-DPO", "Post-DPO · VeriSight Aligned", True, placeholder=warn),
        )

    rgb_img = image.convert("RGB")
    rgb_img.thumbnail((768, 768))

    base_ans, base_sec = run_single_model(base_model, rgb_img, question)
    dpo_ans, dpo_sec = run_single_model(dpo_model, rgb_img, question)

    return (
        render_model_card("SmolVLM-500M-Instruct", "Baseline · Unaligned", False, base_ans, base_sec),
        render_model_card("SmolVLM-500M-VeriSight-DPO", "Post-DPO · VeriSight Aligned", True, dpo_ans, dpo_sec),
    )


def reset_arena():
    return (
        None,
        "",
        "",
        render_model_card("SmolVLM-500M-Instruct", "Baseline · Unaligned", False),
        render_model_card("SmolVLM-500M-VeriSight-DPO", "Post-DPO · VeriSight Aligned", True),
    )


preset_examples = load_preset_examples()

with gr.Blocks(title="VeriSight-DPO Arena") as demo:
    gr.HTML(f"<style>{CUSTOM_CSS}</style>")

    gr.HTML(
        """
        <div class="vs-hero">
            <div class="vs-hero-top">
                <div>
                    <h1 class="vs-title">VeriSight-DPO: Visual Hallucination Arena</h1>
                    <p class="vs-subtitle">
                        Side-by-side comparison of <b>SmolVLM-500M-Instruct</b> before and after Multimodal DPO alignment on hard-negative preference pairs.
                    </p>
                </div>
                <div class="vs-links">
                    <a class="vs-pill" href="https://huggingface.co/tiptoghosh/SmolVLM-500M-VeriSight-DPO" target="_blank">Aligned Model</a>
                    <a class="vs-pill" href="https://huggingface.co/datasets/tiptoghosh/verisight-dpo-3k" target="_blank">VeriSight-DPO-3K Dataset</a>
                    <a class="vs-pill" href="https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct" target="_blank">Base Model</a>
                </div>
            </div>
            <div class="vs-stats">
                <div class="vs-stat-card">
                    <div class="vs-stat-label">Pairwise Pref. Accuracy</div>
                    <div class="vs-stat-val">84.33% → 96.67% <span class="vs-delta">+12.34%</span></div>
                </div>
                <div class="vs-stat-card">
                    <div class="vs-stat-label">Count Hallucinations</div>
                    <div class="vs-stat-val">38.95% → 15.79% <span class="vs-delta">-23.16%</span></div>
                </div>
                <div class="vs-stat-card">
                    <div class="vs-stat-label">Free-Form Grounded</div>
                    <div class="vs-stat-val">62.67% → 74.00% <span class="vs-delta">+11.33%</span></div>
                </div>
                <div class="vs-stat-card">
                    <div class="vs-stat-label">Log-Prob Margin</div>
                    <div class="vs-stat-val">+0.60 → +1.95 <span class="vs-delta">3.2× wider</span></div>
                </div>
            </div>
        </div>
        """
    )

    gt_state = gr.State("")
    category_holder = gr.Textbox(visible=False)

    with gr.Row():
        with gr.Column(scale=5):
            image_input = gr.Image(type="pil", label="Input Image", height=320)
            gt_banner = gr.HTML(visible=False)
            question_input = gr.Textbox(
                label="Visual Question",
                placeholder="e.g., How many people are at the beach?",
                lines=2,
            )
            with gr.Row():
                run_btn = gr.Button("Compare Models", variant="primary", scale=3)
                clear_btn = gr.Button("Clear", variant="secondary", scale=1)

        with gr.Column(scale=6):
            base_card = gr.HTML(
                value=render_model_card("SmolVLM-500M-Instruct", "Baseline · Unaligned", False)
            )
            dpo_card = gr.HTML(
                value=render_model_card("SmolVLM-500M-VeriSight-DPO", "Post-DPO · VeriSight Aligned", True)
            )

    gt_state.change(fn=render_gt_banner, inputs=[gt_state], outputs=[gt_banner])
    image_input.upload(fn=lambda: "", outputs=[gt_state])

    run_btn.click(fn=compare_models, inputs=[image_input, question_input], outputs=[base_card, dpo_card])
    question_input.submit(fn=compare_models, inputs=[image_input, question_input], outputs=[base_card, dpo_card])
    clear_btn.click(
        fn=reset_arena,
        outputs=[image_input, question_input, gt_state, base_card, dpo_card],
    )

    if preset_examples:
        gr.Markdown("### Held-Out Test Split Examples (Click any row to load)")
        gr.Examples(
            examples=preset_examples,
            inputs=[category_holder, image_input, question_input, gt_state],
            label="Curated Test Split Benchmarks (N = 300)",
        )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"))