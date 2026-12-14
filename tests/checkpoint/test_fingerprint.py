import hashlib

import pytest

from minimoe.training.common import fingerprint

pytestmark = pytest.mark.cpu


def test_sha256_correctness(tmp_path):

    path = tmp_path / "data.jsonl"
    path.write_bytes(b"hello world")

    expected = hashlib.sha256(
        b"hello world"
    ).hexdigest()

    assert fingerprint([path]) == {
        "data.jsonl": expected
    }


def test_multiple_files(tmp_path):

    a = tmp_path / "train.jsonl"
    b = tmp_path / "val.jsonl"

    a.write_bytes(b"train")
    b.write_bytes(b"validation")

    result = fingerprint([a, b])

    assert set(result) == {
        "train.jsonl",
        "val.jsonl",
    }

    assert result[a.name] != result[b.name]


def test_modified_data_detected(tmp_path):

    path = tmp_path / "data.jsonl"

    path.write_bytes(b"version 1")

    before = fingerprint([path])

    path.write_bytes(b"version 2")

    after = fingerprint([path])

    assert before != after


def test_missing_file_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):

        fingerprint([
            tmp_path / "missing.jsonl"
        ])
