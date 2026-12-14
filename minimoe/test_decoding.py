import torch
from inference import load, encode, generate
from tokenizers import Tokenizer

torch.manual_seed(42)

device = "cuda"

tok = Tokenizer.from_file(
    "data/processed/pretrain_1b/tokenizer.json"
)

model = load(
    "runs/moe_final_1b/best.pt",
    device,
    precision="bf16"
)

prompts = [
    "人工智能是一种",
    "中国的首都是",
    "Machine learning is",
    "The capital of France is"
]

strategies = [
    ("Greedy without cache", False, 0.0, 40),
    ("Greedy with cache", True, 0.0, 40),
    ("Temperature 0.7 + Top-K 40", True, 0.7, 40),
    ("Temperature 0.9 + Top-K 50", True, 0.9, 50)
]

for prompt in prompts:
    print("\n" + "="*70)
    print("Prompt:", prompt)

    ids = torch.tensor(
        [encode(tok, prompt)],
        device=device
    )

    for name, cache, temperature, top_k in strategies:

        torch.manual_seed(42)

        output = generate(
            model,
            ids,
            n=128,
            use_cache=cache,
            temperature=temperature,
            top_k=top_k,
            eos=tok.token_to_id("<eos>")
        )

        print("\nStrategy:", name)
        print(tok.decode(output[0].tolist()))
