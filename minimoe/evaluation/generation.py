import argparse
import json
import torch
from pathlib import Path
from minimoe.infer.engine import load, encode, generate
from tokenizers import Tokenizer

PROMPTS = [
    ("zh_completion", "人工智能是一种"),
    ("zh_completion", "中国的首都是"),
    ("zh_completion", "深度学习的基本原理是"),
    ("en_completion", "Machine learning is"),
    ("en_completion", "The capital of France is"),
    ("en_completion", "The main advantages of renewable energy are"),
    ("zh_instruction", "请解释什么是机器学习。"),
    ("zh_instruction", "请介绍三个学习Python的方法。"),
    ("zh_instruction", "将以下句子翻译成英文：我喜欢学习人工智能。"),
    ("zh_instruction", "请计算25加37等于多少。"),
    ("en_instruction", "Explain what a neural network is."),
    ("en_instruction", "List three benefits of exercise."),
    ("en_instruction", "Translate into Chinese: I love programming."),
    ("en_instruction", "What is 15 plus 27?")
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--tokenizer",
        default="data/processed/pretrain_1b/tokenizer.json"
    )
    a = p.parse_args()

    device = "cuda"
    tok = Tokenizer.from_file(a.tokenizer)

    model = load(
        a.model,
        device,
        precision="bf16"
    )

    results = []

    for category, prompt in PROMPTS:

        chat = category.endswith("instruction")

        ids = torch.tensor(
            [encode(tok, prompt, chat=chat)],
            device=device
        )

        output = generate(
            model,
            ids,
            n=128,
            use_cache=True,
            temperature=0,
            eos=tok.token_to_id("<eos>")
        )

        answer = tok.decode(
            output[0].tolist()
        )

        record = {
            "category": category,
            "prompt": prompt,
            "response": answer
        }

        results.append(record)

        print("=" * 60)
        print("Category:", category)
        print("Prompt:", prompt)
        print("Response:", answer)

    path = Path(a.output)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf8"
    )

if __name__ == "__main__":
    main()
