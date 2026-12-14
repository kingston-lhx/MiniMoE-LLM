import hashlib
import json

from types import SimpleNamespace

from minimoe.data_pipeline import pretrain


class LocalStream:

    def __init__(self, rows):
        self.rows = rows
        self.cursor = 0

    def __iter__(self):
        while self.cursor < len(self.rows):

            row = self.rows[self.cursor]
            self.cursor += 1

            yield row

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


def make_documents(lang):

    rows = []

    for i in range(256):

        text = f"{lang} hello world question answer {i}"

        digest = hashlib.sha256(
            json.dumps(
                text,
                ensure_ascii=False,
            ).encode()
        ).digest()

        if int.from_bytes(digest, "big") % 100 == 0:
            continue

        rows.append({"text": text})

        # Repeated documents for deduplication.
        if i % 3 == 0:
            rows.append({"text": text})

    return rows


def fake_load_dataset(
    repo,
    name=None,
    revision=None,
    split=None,
    streaming=False,
):
    assert split == "train"
    assert streaming is True
    assert revision == "offline-v1"

    lang = "zh" if "SkyPile" in repo else "en"

    return LocalStream(make_documents(lang))


class FakeHfApi:

    def dataset_info(self, repo):
        return SimpleNamespace(sha="offline-v1")


pretrain.HfApi = FakeHfApi
pretrain.load_dataset = fake_load_dataset


if __name__ == "__main__":
    pretrain.main()
