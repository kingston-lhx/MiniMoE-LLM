import torch

from tokenizers import Tokenizer
from inference import load, encode, generate
from generation import generate_advanced
from sampling import SamplingConfig

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model = load(
    "runs/sft_full_v1/best.pt",
    "cuda",
    precision="fp32"
)

tok = Tokenizer.from_file(
    "data/processed/sft_v1/tokenizer.json"
)

eos = tok.token_to_id("<eos>")

prompt = "请解释什么是机器学习。"

ids = torch.tensor(
    [encode(tok, prompt, chat=True)],
    dtype=torch.long,
    device="cuda"
)

config = SamplingConfig(temperature=0)

cached = generate_advanced(
    model,
    ids,
    config=config,
    max_new_tokens=16,
    eos_id=eos,
    use_cache=True
)

uncached = generate_advanced(
    model,
    ids,
    config=config,
    max_new_tokens=16,
    eos_id=eos,
    use_cache=False
)

assert 0 < cached["generated_tokens"] <= 16
assert 0 < uncached["generated_tokens"] <= 16

print(
    "Cache vs no-cache exact match:",
    cached["token_ids"] == uncached["token_ids"]
)

print("Cache result:", cached)
print("No-cache result:", uncached)

config = SamplingConfig(
    temperature=0.8,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3
)

result = generate_advanced(
    model,
    ids,
    config=config,
    max_new_tokens=128,
    min_new_tokens=8,
    eos_id=eos,
    use_cache=True,
    banned_token_ids=[
        tok.token_to_id(t)
        for t in ["<pad>", "<bos>", "<user>", "<assistant>"]
    ]
)

assert 8 <= result["generated_tokens"] <= 128
assert eos not in result["token_ids"][:8]

tokens = result["token_ids"]

ngrams = [
    tuple(tokens[i:i+3])
    for i in range(len(tokens)-2)
]

assert len(ngrams) == len(set(ngrams))

print("\nPrompt:", prompt)

print(
    "Response:",
    tok.decode(
        result["token_ids"],
        skip_special_tokens=True
    )
)

print("Metrics:", result)

print("All generation assertions passed.")
