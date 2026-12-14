import json
import re
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from tokenizers import Tokenizer

from minimoe.infer.engine import load, encode
from minimoe.infer.generation import generate_advanced
from minimoe.infer.sampling import SamplingConfig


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
    ("zh_math", "请计算25加37等于多少。"),

    ("en_instruction", "Explain what a neural network is."),
    ("en_instruction", "List three benefits of exercise."),
    ("en_instruction", "Translate into Chinese: I love programming."),
    ("en_math", "What is 15 plus 27?")
]


CONFIGS = {
    "A_greedy": SamplingConfig(
        temperature=0
    ),

    "B_temperature": SamplingConfig(
        temperature=0.8
    ),

    "C_top_k": SamplingConfig(
        temperature=0.8,
        top_k=40
    ),

    "D_top_p": SamplingConfig(
        temperature=0.8,
        top_p=0.9
    ),

    "E_top_k_p": SamplingConfig(
        temperature=0.8,
        top_k=40,
        top_p=0.9
    ),

    "F_repetition": SamplingConfig(
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.2
    ),

    "G_combined": SamplingConfig(
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3
    )
}


def ngrams(tokens, n):
    return [
        tuple(tokens[i:i+n])
        for i in range(len(tokens)-n+1)
    ]


def distinct(tokens, n):

    grams = ngrams(tokens, n)

    if not grams:
        return None

    return len(set(grams))/len(grams)


def repeated_ngram_ratio(tokens, n=3):

    grams = ngrams(tokens, n)

    if not grams:
        return None

    counts = Counter(grams)

    repeated = sum(
        count-1
        for count in counts.values()
        if count > 1
    )

    return repeated/len(grams)


def math_correct(category, text):

    answers = {
        "zh_math": "62",
        "en_math": "42"
    }

    if category not in answers:
        return None

    numbers = re.findall(r"\d+", text)

    return bool(
        numbers and numbers[-1] == answers[category]
    )


def mean_field(rows, key):

    values = [
        r[key] for r in rows
        if r[key] is not None
    ]

    if not values:
        return None

    return float(np.mean(values))


def summarize(rows):

    return {
        "samples": len(rows),

        "mean_generated_tokens":
            mean_field(rows, "generated_tokens"),

        "distinct_1":
            mean_field(rows, "distinct_1"),

        "distinct_2":
            mean_field(rows, "distinct_2"),

        "repeated_3gram_ratio":
            mean_field(rows, "repeated_3gram_ratio"),

        "eos_rate":
            sum(r["finish_reason"] == "eos" for r in rows)
            / len(rows),

        "math_accuracy":
            mean_field(rows, "math_correct"),

        "mean_ttft_ms":
            mean_field(rows, "ttft_ms"),

        "mean_tpot_ms":
            mean_field(rows, "tpot_ms"),

        "mean_decode_tokens_per_sec":
            mean_field(rows, "decode_tokens_per_sec"),

        "replacement_character_rate":
            sum(r["replacement_character"] for r in rows)
            / len(rows)
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max_new_tokens", type=int, default=128)

    a = p.parse_args()

    model = load(
        a.model,
        "cuda",
        precision="bf16"
    )

    tok = Tokenizer.from_file(a.tokenizer)

    eos = tok.token_to_id("<eos>")

    banned = [
        tok.token_to_id(t)
        for t in ["<pad>", "<bos>", "<user>", "<assistant>"]
    ]

    assert all(t is not None for t in banned)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # GPU Warmup

    ids = torch.tensor(
        [encode(tok, "Hello", chat=True)],
        device="cuda",
        dtype=torch.long
    )

    for _ in range(3):

        generate_advanced(
            model,
            ids,
            config=SamplingConfig(temperature=0),
            max_new_tokens=16,
            eos_id=eos,
            use_cache=True,
            banned_token_ids=banned
        )

    summary = {}

    for name, config in CONFIGS.items():

        rows = []

        seeds = [42] if config.temperature == 0 else [42, 43, 44]

        for seed in seeds:

            for index, (category, prompt) in enumerate(
                tqdm(PROMPTS, desc=f"{name} seed={seed}")
            ):

                torch.manual_seed(seed+index*1000)
                torch.cuda.manual_seed_all(seed+index*1000)

                chat = not category.endswith("completion")

                ids = torch.tensor(
                    [encode(tok, prompt, chat=chat)],
                    dtype=torch.long,
                    device="cuda"
                )

                result = generate_advanced(
                    model,
                    ids,
                    config=config,
                    max_new_tokens=a.max_new_tokens,
                    eos_id=eos,
                    use_cache=True,
                    banned_token_ids=banned
                )

                tokens = [
                    t for t in result["token_ids"]
                    if t != eos
                ]

                response = tok.decode(
                    tokens,
                    skip_special_tokens=True
                )

                row = {
                    "strategy": name,
                    "seed": seed,
                    "category": category,
                    "prompt": prompt,
                    "response": response,
                    **result,

                    "distinct_1":
                        distinct(tokens, 1),

                    "distinct_2":
                        distinct(tokens, 2),

                    "repeated_3gram_ratio":
                        repeated_ngram_ratio(tokens),

                    "math_correct":
                        math_correct(category, response),

                    "replacement_character":
                        "\ufffd" in response
                }

                rows.append(row)

        summary[name] = {
            "config": asdict(config),
            **summarize(rows)
        }

        (out/f"{name}.json").write_text(
            json.dumps(
                rows,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf8"
        )

        print(
            name,
            json.dumps(summary[name], indent=2)
        )

    (out/"summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("Decoding evaluation completed.")


if __name__ == "__main__":
    main()
