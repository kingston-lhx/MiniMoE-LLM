"""Interactive command-line interface for MiniMoE."""

import argparse
import torch

from tokenizers import Tokenizer
from minimoe.infer.engine import load, encode
from minimoe.infer.generation import generate_advanced
from minimoe.infer.sampling import SamplingConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="MiniMoE interactive chat"
    )

    # Model configuration
    parser.add_argument(
        "--model",
        default="runs/sft_full_v1/best.pt"
    )
    parser.add_argument(
        "--tokenizer",
        default="data/processed/sft_v1/tokenizer.json"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="bf16"
    )
    parser.add_argument(
        "--backend",
        choices=["sdpa", "manual", "flash"],
        default=None
    )
    parser.add_argument("--triton", action="store_true")

    # Generation configuration
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--min_new_tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--frequency_penalty", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=0.0)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0)
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not 0 <= args.min_new_tokens <= args.max_new_tokens:
        parser.error("Invalid generation length")

    if args.max_new_tokens <= 0:
        parser.error("max_new_tokens must be positive")

    if args.temperature < 0:
        parser.error("temperature must be non-negative")

    if args.top_k < 0:
        parser.error("top_k must be non-negative")

    if not 0 < args.top_p <= 1:
        parser.error("top_p must be in (0, 1]")

    if args.repetition_penalty <= 0:
        parser.error("repetition_penalty must be positive")

    if args.no_repeat_ngram_size < 0:
        parser.error("no_repeat_ngram_size must be non-negative")

    return args


def main():
    args = parse_args()

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = load(
        args.model,
        args.device,
        backend=args.backend,
        precision=args.precision,
        triton=args.triton
    )

    tok = Tokenizer.from_file(args.tokenizer)

    eos = tok.token_to_id("<eos>")

    if eos is None:
        raise ValueError("Tokenizer has no <eos> token")

    banned = [
        tok.token_to_id(t)
        for t in ["<pad>", "<bos>", "<user>", "<assistant>"]
    ]

    banned = [t for t in banned if t is not None]

    config = SamplingConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size
    )

    print("MiniMoE Chat Ready.")
    print("Type exit to quit.")
    print("Model:", args.model)
    print("Device:", args.device)
    print("Precision:", args.precision)
    print("Attention Backend:", model.c.backend)
    print("KV Cache:", not args.no_cache)
    print("Sampling:", config)

    while True:
        try:
            prompt = input("\nUser: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nChat closed.")
            break

        if prompt.lower() in ["exit", "quit"]:
            break

        if not prompt:
            continue

        ids = torch.tensor(
            [encode(tok, prompt, chat=True)],
            dtype=torch.long,
            device=args.device
        )

        result = generate_advanced(
            model,
            ids,
            config=config,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            eos_id=eos,
            use_cache=not args.no_cache,
            banned_token_ids=banned
        )

        response = tok.decode(
            result["token_ids"],
            skip_special_tokens=True
        )

        print("\nAssistant:", response)
        print(f"\nTTFT: {result['ttft_ms']:.2f} ms")
        print("TPOT:", result["tpot_ms"])
        print("Decode Tokens/s:", result["decode_tokens_per_sec"])
        print("Finish reason:", result["finish_reason"])


if __name__ == "__main__":
    main()
