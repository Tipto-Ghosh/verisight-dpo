import json
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm

RAW_FILE = Path("data/01_raw_samples.jsonl")
OUT_FILE = Path("data/02_candidates.jsonl")

# Local Ollama OpenAI-compatible server
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL_NAME = "qwen2.5:7b-instruct"

SYSTEM_PROMPT = """You construct hard-negative preference pairs for Vision-Language Model DPO training.
Given a visual question and its verified ground-truth answer, return a JSON object with exactly three keys:
1. "chosen": A concise, natural 1-sentence answer strictly stating the ground-truth answer to the question. DO NOT invent any extra objects, colors, or details not mentioned in the question or ground truth.
2. "rejected": A sentence with nearly identical wording and length to "chosen", but containing EXACTLY ONE subtle factual hallucination (e.g., wrong count by 1-2, wrong color/attribute, opposite spatial direction, flipped yes/no, or altered OCR digit/word).
3. "perturbation_type": One of ["count", "attribute", "spatial", "existence", "ocr", "other"].

Rules:
- "rejected" must directly contradict "chosen".
- Keep word counts nearly identical between "chosen" and "rejected".
- Output valid JSON only."""


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def main():
    done_ids = load_done_ids(OUT_FILE)
    raw_rows = [json.loads(line) for line in RAW_FILE.open("r", encoding="utf-8")]
    pending = [r for r in raw_rows if r["id"] not in done_ids]
    print(f"Total raw: {len(raw_rows)} | Already done: {len(done_ids)} | Pending: {len(pending)}")

    with OUT_FILE.open("a", encoding="utf-8") as out_f:
        for row in tqdm(pending, desc="Generating pairs"):
            user_msg = (
                f"Category: {row['category']}\n"
                f"Question: {row['question']}\n"
                f"Ground-Truth Answer: {row['ground_truth']}"
            )

            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    temperature=0.4,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                )
                parsed = json.loads(resp.choices[0].message.content)
                chosen = str(parsed.get("chosen", "")).strip()
                rejected = str(parsed.get("rejected", "")).strip()
                ptype = str(parsed.get("perturbation_type", "other")).strip().lower()

                if not chosen or not rejected:
                    continue

                out_record = {
                    **row,
                    "chosen": chosen,
                    "rejected": rejected,
                    "perturbation_type": ptype,
                    "generation_track": "atomic_edit",
                }
                out_f.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                out_f.flush()
            except Exception:
                continue


if __name__ == "__main__":
    main()