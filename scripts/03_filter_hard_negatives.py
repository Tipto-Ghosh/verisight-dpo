import gc
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

IN_FILE = Path("data/02_candidates_fixed.jsonl")
OUT_FILE = Path("data/03_filtered_dpo.jsonl")
STATS_FILE = Path("data/filter_stats.json")

REFUSAL_PHRASES = (
    "as an ai",
    "i cannot see",
    "i can't see",
    "not provided in the image",
    "cannot determine",
)

PERTURBATION_MAP = {
    "count": "count",
    "attribute": "attribute",
    "spatial": "spatial",
    "existence": "existence",
    "ocr": "ocr",
    "other": "other",
    "direction": "spatial",
    "position": "spatial",
    "location": "spatial",
    "date": "ocr",
    "year": "ocr",
    "month": "ocr",
    "time": "ocr",
    "title": "ocr",
    "activity": "attribute",
    "action": "attribute",
    "color": "attribute",
    "gender": "attribute",
}

MAX_PER_SOURCE = {
    "tallyqa": 850,
    "docvqa": 850,
    "cocoqa": 750,
    "vsr": 750,
}


def has_ngram_loop(text: str, n: int = 4, max_repeats: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n * max_repeats:
        return False
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return Counter(ngrams).most_common(1)[0][1] >= max_repeats


def stage1_structural_filter(rows: list[dict]) -> list[dict]:
    kept = []
    seen_pairs = set()
    for r in rows:
        c, rej = r["chosen"].strip(), r["rejected"].strip()
        if not c or not rej or c.lower() == rej.lower():
            continue

        c_words, r_words = c.split(), rej.split()
        if len(c_words) < 3 or len(r_words) < 3:
            continue

        ratio = len(r_words) / len(c_words)
        word_diff = abs(len(r_words) - len(c_words))
        if not (0.75 <= ratio <= 1.25 or word_diff <= 2):
            continue

        lower_rej = rej.lower()
        if any(p in lower_rej for p in REFUSAL_PHRASES):
            continue

        if has_ngram_loop(c) or has_ngram_loop(rej):
            continue

        key = (r["image_path"], r["question"].lower(), c.lower(), rej.lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        kept.append(r)
    return kept


def stage2_embedding_bandpass(
    rows: list[dict], low: float = 0.70, high: float = 0.985, batch_size: int = 128
) -> list[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)

    chosen_texts = [r["chosen"] for r in rows]
    rejected_texts = [r["rejected"] for r in rows]

    emb_c = model.encode(
        chosen_texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True
    )
    emb_r = model.encode(
        rejected_texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True
    )

    sims = (emb_c * emb_r).sum(dim=-1).cpu().tolist()

    kept = []
    for r, sim in zip(rows, sims):
        if low <= sim <= high:
            r["sim_score"] = round(float(sim), 4)
            kept.append(r)

    del model, emb_c, emb_r
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return kept


def stage3_nli_contradiction(
    rows: list[dict],
    min_contradiction: float = 0.70,
    max_entailment: float = 0.20,
    batch_size: int = 64,
) -> list[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)
    model.eval()

    label2id = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    ent_idx = label2id["entailment"]
    con_idx = label2id["contradiction"]

    kept = []
    with torch.no_grad():
        for i in tqdm(range(0, len(rows), batch_size), desc="Stage 3 NLI"):
            batch = rows[i : i + batch_size]
            premises = [r["chosen"] for r in batch]
            hypotheses = [r["rejected"] for r in batch]

            enc = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)

            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1).cpu()

            for r, p in zip(batch, probs):
                con_score = float(p[con_idx])
                ent_score = float(p[ent_idx])
                if con_score >= min_contradiction and ent_score <= max_entailment:
                    r["contradiction_score"] = round(con_score, 4)
                    r["entailment_score"] = round(ent_score, 4)
                    kept.append(r)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return kept


def normalize_and_balance(rows: list[dict], seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    by_src = defaultdict(list)
    for r in rows:
        raw_type = str(r.get("perturbation_type", "other")).strip().lower()
        r["perturbation_type"] = PERTURBATION_MAP.get(raw_type, "other")
        by_src[r["source"]].append(r)

    balanced = []
    for src, items in by_src.items():
        items.sort(key=lambda x: x["contradiction_score"], reverse=True)
        cap = MAX_PER_SOURCE.get(src, len(items))
        balanced.extend(items[:cap])

    rng.shuffle(balanced)
    return balanced


def main():
    raw_rows = [json.loads(line) for line in IN_FILE.open("r", encoding="utf-8")]
    s1 = stage1_structural_filter(raw_rows)
    s2 = stage2_embedding_bandpass(s1)
    s3 = stage3_nli_contradiction(s2)
    final_rows = normalize_and_balance(s3)

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "input_candidates": len(raw_rows),
        "after_stage1_structural": len(s1),
        "after_stage2_embedding_bandpass": len(s2),
        "after_stage3_nli_contradiction": len(s3),
        "final_after_balancing": len(final_rows),
        "survival_rate_pct": round(100 * len(s3) / max(len(raw_rows), 1), 2),
        "by_source": dict(Counter(r["source"] for r in final_rows)),
        "by_perturbation_type": dict(Counter(r["perturbation_type"] for r in final_rows)),
    }
    STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nFiltering Funnel:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()