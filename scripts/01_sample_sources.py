import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

OUT_DIR = Path("data")
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

# 1,500 per category -> 4,500 raw candidates
SOURCES = {
    "tallyqa": ("counting", 1500),
    "vsr": ("spatial", 750),
    "cocoqa": ("attribute_object", 750),
    "docvqa": ("ocr_document", 1500),
}

MAX_IMAGE_SIDE = 1024


def resize_and_save(pil_img, save_path: Path):
    img = pil_img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    img.save(save_path, format="JPEG", quality=90)


def main():
    out_file = OUT_DIR / "01_raw_samples.jsonl"
    total_saved = 0

    with out_file.open("w", encoding="utf-8") as f:
        for subset, (category, target_n) in SOURCES.items():
            print(f"\nStreaming {subset} ({category}) -> target {target_n}")
            ds = load_dataset(
                "HuggingFaceM4/the_cauldron",
                subset,
                split="train",
                streaming=True,
            )

            count = 0
            pbar = tqdm(total=target_n, desc=subset)
            for row in ds:
                if count >= target_n:
                    break

                images = row.get("images") or []
                texts = row.get("texts") or []
                if not images or not texts:
                    continue

                # Take the first Q&A turn for clean single-turn DPO
                turn = texts[0]
                question = (turn.get("user") or "").strip()
                answer = (turn.get("assistant") or "").strip()

                if not question or not answer or len(question) < 10:
                    continue

                sample_id = f"{subset}_{count:05d}"
                img_path = IMG_DIR / f"{sample_id}.jpg"

                try:
                    resize_and_save(images[0], img_path)
                except Exception:
                    continue

                record = {
                    "id": sample_id,
                    "source": subset,
                    "category": category,
                    "image_path": str(img_path.as_posix()),
                    "question": question,
                    "ground_truth": answer,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                total_saved += 1
                pbar.update(1)

            pbar.close()

    print(f"\nDone. Saved {total_saved} samples to {out_file}")


if __name__ == "__main__":
    main()