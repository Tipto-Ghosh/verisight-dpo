import json
import re
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm

IN_FILE = Path("data/02_candidates.jsonl")
OUT_FILE = Path("data/02_candidates_fixed.jsonl")

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL_NAME = "qwen2.5:7b-instruct"

BOILERPLATE_PATTERNS = [
    r"(?i)\s*answer the question using a single word or phrase\.?",
    r"(?i)\s*answer the question with a single word or phrase\.?",
    r"(?i)\s*answer using a single word or phrase\.?",
    r"(?i)\s*answer with a single word or phrase\.?",
    r"(?i)\s*give a very brief answer\.?",
    r"(?i)\s*answer briefly\.?",
    r"(?i)\s*provide a brief answer\.?",
    r"(?i)\s*answer (?:with )?(?:yes or no|true or false)\.?",
]

SYSTEM_PROMPT = """You construct full-sentence hard-negative preference pairs for Vision-Language Model DPO training.
Given a visual question and its verified ground-truth answer, return a JSON object with exactly three keys:
1. "chosen": A COMPLETE 1-sentence answer (6 to 20 words) that restates the subject from the question and states the ground-truth answer. NEVER output 1-2 word replies like "Yes.", "No.", "True.", "Red.", or a bare number. Do NOT invent visual details not in the question or ground truth.
2. "rejected": A COMPLETE 1-sentence answer with nearly identical wording and length to "chosen", containing EXACTLY ONE clear factual contradiction (flipped yes/no + negated claim, swapped spatial relation, wrong color/object, wrong count, or altered OCR value).
3. "perturbation_type": Strictly one of ["count", "attribute", "spatial", "existence", "ocr", "other"].

Example (spatial/boolean):
Question: Is the statement "The cat is to the left of the laptop." true? | Ground-Truth: False
Output: {"chosen": "No, the statement is false because the cat is not to the left of the laptop.", "rejected": "Yes, the statement is true because the cat is to the left of the laptop.", "perturbation_type": "spatial"}

Example (attribute):
Question: What color is the bus? | Ground-Truth: red
Output: {"chosen": "The bus shown in the image is red.", "rejected": "The bus shown in the image is blue.", "perturbation_type": "attribute"}

Output valid JSON only."""


def clean_question(q: str) -> str:
    cleaned = q
    for pat in BOILERPLATE_PATTERNS:
        cleaned = re.sub(pat, "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def needs_fix(r: dict) -> bool:
    c, rej = r["chosen"].strip(), r["rejected"].strip()
    return c.lower() == rej.lower() or len(c.split()) < 3 or len(rej.split()) < 3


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


def regenerate_pair(row: dict, cleaned_q: str) -> dict | None:
    user_msg = (
        f"Category: {row['category']}\n"
        f"Question: {cleaned_q}\n"
        f"Ground-Truth Answer: {row['ground_truth']}"
    )
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.35,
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
            if len(chosen.split()) >= 3 and len(rejected.split()) >= 3 and chosen.lower() != rejected.lower():
                return {"chosen": chosen, "rejected": rejected, "perturbation_type": ptype}
        except Exception as e:
            print(f"\n[ERR {row['id']} attempt {attempt + 1}]: {e}")
            continue
    return None


def main():
    done_ids = load_done_ids(OUT_FILE)
    rows = [json.loads(line) for line in IN_FILE.open("r", encoding="utf-8")]
    pending = [r for r in rows if r["id"] not in done_ids]

    to_fix = sum(1 for r in pending if needs_fix(r))
    print(f"Pending: {len(pending)} | Keep as-is: {len(pending) - to_fix} | Regenerate: {to_fix}")

    regenerated = 0
    failed = 0

    with OUT_FILE.open("a", encoding="utf-8") as out_f:
        for row in tqdm(pending, desc="Repairing short pairs"):
            cleaned_q = clean_question(row["question"])
            updated = {**row, "question": cleaned_q}

            if needs_fix(row):
                fixed = regenerate_pair(row, cleaned_q)
                if not fixed:
                    failed += 1
                    continue
                updated.update(fixed)
                regenerated += 1

            out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
            out_f.flush()

    print(f"\nFinished -> Regenerated: {regenerated} | Failed: {failed}")


if __name__ == "__main__":
    main()