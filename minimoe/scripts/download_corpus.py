import json
import hashlib
import re
from pathlib import Path
from datasets import load_dataset

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = [
    {
        "name": "Skywork/SkyPile-150B",
        "config": None,
        "language": "zh",
        "target_chars": 12_000_000
    },
    {
        "name": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "language": "en",
        "target_chars": 20_000_000
    }
]

seen = set()


def clean_text(text):
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


for source in SOURCES:

    print("Loading:", source["name"], flush=True)

    dataset = load_dataset(
        source["name"],
        name=source["config"],
        split="train",
        streaming=True
    )

    total_chars = 0
    count = 0

    output_path = OUTPUT_DIR / (
        source["language"] + ".jsonl"
    )

    with open(output_path, "w", encoding="utf-8") as f:

        for sample in dataset:

            text = clean_text(sample["text"])

            if len(text) < 100:
                continue

            digest = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            if digest in seen:
                continue

            seen.add(digest)

            record = {
                "text": text,
                "language": source["language"],
                "source": source["name"]
            }

            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

            total_chars += len(text)
            count += 1

            if count % 100 == 0:
                print(
                    f"Language: {source['language']} | "
                    f"Documents: {count} | "
                    f"Characters: {total_chars:,}",
                    flush=True
                )

            if total_chars >= source["target_chars"]:
                break

    print(
        f"Finished: {output_path} | "
        f"Documents: {count} | "
        f"Characters: {total_chars:,}"
    )
