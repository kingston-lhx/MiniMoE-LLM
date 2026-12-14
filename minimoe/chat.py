import torch

from tokenizers import Tokenizer
from inference import load, encode
from generation import generate_advanced

model = load(
    "runs/sft_full_v1/best.pt",
    "cuda",
    precision="bf16"
)

tok = Tokenizer.from_file(
    "data/processed/sft_v1/tokenizer.json"
)

eos = tok.token_to_id("<eos>")

banned = [
    tok.token_to_id(t)
    for t in ["<pad>", "<bos>", "<user>", "<assistant>"]
]

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

print("MiniMoE Chat Ready.")
print("Type exit to quit.")

while True:

    prompt = input("\nUser: ").strip()

    if prompt.lower() in ["exit", "quit"]:
        break

    if not prompt:
        continue

    ids = torch.tensor(
        [encode(tok, prompt, chat=True)],
        dtype=torch.long,
        device="cuda"
    )

    result = generate_advanced(
        model,
        ids,
        max_new_tokens=128,
        eos_id=eos,
        use_cache=True,
        banned_token_ids=banned
    )

    response = tok.decode(
        result["token_ids"],
        skip_special_tokens=True
    )

    print("\nAssistant:", response)

    print(
        f"\nTTFT: {result['ttft_ms']:.2f} ms"
    )

    print("TPOT:", result["tpot_ms"])
    print("Decode Tokens/s:", result["decode_tokens_per_sec"])
    print("Finish reason:", result["finish_reason"])
