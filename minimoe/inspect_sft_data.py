import json
from datasets import (
    load_dataset,
    get_dataset_config_names,
    get_dataset_split_names
)

repos = [
    "m-a-p/COIG-CQIA",
    "HuggingFaceH4/ultrachat_200k"
]

for repo in repos:
    print("\n" + "=" * 70)
    print("Dataset:", repo)

    try:
        configs = get_dataset_config_names(repo)
        print("Configs:", configs)

        for config in configs[:3]:
            print("\nConfig:", config)

            splits = get_dataset_split_names(
                repo, config
            )
            print("Splits:", splits)

            split = next(
                (s for s in splits if s.startswith("train")),
                splits[0]
            )

            ds = load_dataset(
                repo,
                name=config,
                split=split,
                streaming=True
            )

            print("Features:", ds.features)

            row = next(iter(ds))

            print("Sample:")
            print(json.dumps(
                row,
                ensure_ascii=False,
                indent=2,
                default=str
            )[:5000])

    except Exception as e:
        print(type(e).__name__, str(e))
