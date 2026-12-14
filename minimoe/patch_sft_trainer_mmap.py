from pathlib import Path

p = Path("train_sft.py")
s = p.read_text()

old = """    SFTDataset,
    SFTCollator,"""

new = """    SFTDataset,
    PretokenizedSFTDataset,
    SFTCollator,"""

assert s.count(old) == 1
s = s.replace(old, new)

start = s.index("    train_ds = SFTDataset(")
end = s.index("    collator = SFTCollator(", start)

new = '''    meta = json.loads((data/"meta.json").read_text())

    use_mmap = (
        meta.get("storage") == "flattened_sft_v1"
    )

    if use_mmap:

        train_ds = PretokenizedSFTDataset(
            data, "train"
        )

        val_ds = PretokenizedSFTDataset(
            data, "val"
        )

        assert meta["context"] <= c.context
        assert meta["vocab_size"] == c.vocab_size

        assert hashlib.sha256(
            Path(a.tokenizer).read_bytes()
        ).hexdigest() == meta["tokenizer_sha256"]

        print("Data backend: Memory Mapping")

    else:

        train_ds = SFTDataset(
            data/"train.jsonl",
            a.tokenizer,
            context=c.context
        )

        val_ds = SFTDataset(
            data/"val.jsonl",
            a.tokenizer,
            context=c.context
        )

        print("Data backend: Raw JSONL")

'''

s = s[:start] + new + s[end:]

old = '''    a.data_fingerprint = fingerprint([
        data/"train.jsonl",
        data/"val.jsonl",
        a.tokenizer
    ])'''

new = '''    if use_mmap:

        files = [data/"meta.json", Path(a.tokenizer)]

        for split in ["train", "val"]:
            for suffix in ["ids", "mask", "offsets"]:
                files.append(
                    data/f"{split}_{suffix}.npy"
                )

        a.data_fingerprint = fingerprint(files)

        for name, digest in meta["file_hashes"].items():
            if name in a.data_fingerprint:
                assert a.data_fingerprint[name] == digest, name

    else:

        a.data_fingerprint = fingerprint([
            data/"train.jsonl",
            data/"val.jsonl",
            a.tokenizer
        ])'''

assert s.count(old) == 1
s = s.replace(old, new)

compile(s, str(p), "exec")
p.write_text(s)

print("Memory Mapping trainer patch installed.")
