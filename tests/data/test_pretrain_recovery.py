import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest


pytestmark = [
    pytest.mark.cpu,
    pytest.mark.integration,
]

ROOT = Path(__file__).resolve().parents[2]

RUNNER = ROOT / "tests/helpers/run_pretrain_offline.py"

CONTEXT = 8
TRAIN_TOKENS = 96


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def base_data(tmp_path, toy_tokenizer):

    root = tmp_path / "base"
    root.mkdir()

    shutil.copyfile(
        toy_tokenizer,
        root / "tokenizer.json",
    )

    x = np.arange(
        16, dtype=np.uint16
    ).reshape(2, 8) % 12

    y = (x + 1) % 12

    np.save(root / "val_x.npy", x)
    np.save(root / "val_y.npy", y)

    return root


def run_builder(
    base,
    out,
    extra=(),
    fault=None,
    expected_code=0,
):

    env = os.environ.copy()

    env["PYTHONPATH"] = str(ROOT)
    env.pop("FAULT_INJECT_SHARD", None)

    if fault is not None:
        env["FAULT_INJECT_SHARD"] = fault

    command = [
        sys.executable,
        str(RUNNER),
        "--base", str(base),
        "--out", str(out),
        "--context", str(CONTEXT),
        "--train_tokens", str(TRAIN_TOKENS),
        "--zh_ratio", "0.5",
        "--encode_batch", "4",
        "--shard_rows", "2",
        *extra,
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == expected_code, (
        f"Expected: {expected_code}\n"
        f"Actual: {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    return result


def read_json(path):
    return json.loads(path.read_text())


def database_snapshot(root):

    with sqlite3.connect(
        root / "dedup.sqlite"
    ) as conn:

        documents = conn.execute(
            "SELECT digest FROM documents ORDER BY digest"
        ).fetchall()

        shards = conn.execute(
            "SELECT * FROM shards ORDER BY name"
        ).fetchall()

        progress = conn.execute(
            "SELECT * FROM progress ORDER BY lang"
        ).fetchall()

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

    assert integrity == "ok"

    return {
        "documents": documents,
        "shards": shards,
        "progress": progress,
    }


@pytest.fixture
def completed_dataset(base_data, tmp_path):

    out = tmp_path / "continuous"

    run_builder(base_data, out)

    return out


def assert_equivalent(a, b):

    assert read_json(a / "meta.json") == (
        read_json(b / "meta.json")
    )

    manifest = read_json(a / "manifest.json")

    assert manifest == read_json(
        b / "manifest.json"
    )

    for shard in manifest:

        name = shard["file"]

        assert sha256(a / name) == sha256(b / name)

        np.testing.assert_array_equal(
            np.load(a / name),
            np.load(b / name),
        )

    for name in [
        "tokenizer.json",
        "val_x.npy",
        "val_y.npy",
    ]:
        assert sha256(a / name) == sha256(b / name)

    assert database_snapshot(a) == database_snapshot(b)


def test_sharded_dataset_integrity(completed_dataset):

    root = completed_dataset

    meta = read_json(root / "meta.json")
    manifest = read_json(root / "manifest.json")

    assert meta["storage"] == "uint16_sharded"
    assert meta["context"] == CONTEXT

    assert len(manifest) == 6

    total_rows = 0
    language_rows = {"zh": 0, "en": 0}

    for shard in manifest:

        array = np.load(
            root / shard["file"],
            mmap_mode="r",
        )

        assert array.dtype == np.uint16

        assert array.shape == (
            shard["rows"],
            CONTEXT + 1,
        )

        assert array.max() < meta["vocab_size"]
        assert not np.any(np.all(array == 0, axis=1))

        total_rows += len(array)

        language_rows[shard["lang"]] += len(array)

    assert language_rows == {
        "zh": 6,
        "en": 6,
    }

    assert total_rows * CONTEXT == TRAIN_TOKENS

    assert (
        meta["statistics"]["train"]["total_tokens"]
        == TRAIN_TOKENS
    )

    snapshot = database_snapshot(root)

    assert len(snapshot["documents"]) == (
        meta["unique_documents"]
    )


def test_normal_stop_resume(
    base_data,
    completed_dataset,
    tmp_path,
):

    out = tmp_path / "interrupted"

    run_builder(
        base_data,
        out,
        extra=["--stop_after_shards", "2"],
    )

    assert not (out / "meta.json").exists()

    snapshot = database_snapshot(out)

    assert len(snapshot["shards"]) == 2

    run_builder(
        base_data,
        out,
        extra=["--resume"],
    )

    assert_equivalent(completed_dataset, out)


@pytest.mark.parametrize(
    "fault,committed_shards",
    [
        ("zh_000000.npy", 0),
        ("zh_000001.npy", 1),
        ("en_000000.npy", 3),
    ],
)
def test_sigkill_recovery(
    base_data,
    completed_dataset,
    tmp_path,
    fault,
    committed_shards,
):

    out = tmp_path / "crashed"

    result = run_builder(
        base_data,
        out,
        fault=fault,
        expected_code=-signal.SIGKILL,
    )

    assert "Injecting crash" in result.stdout

    # The shard file exists, but its SQLite transaction
    # must not have been committed.
    assert (out / "shards" / fault).exists()

    snapshot = database_snapshot(out)

    assert len(snapshot["shards"]) == committed_shards

    committed_names = {
        row[0] for row in snapshot["shards"]
    }

    assert fault not in committed_names

    run_builder(
        base_data,
        out,
        extra=["--resume"],
    )

    assert_equivalent(completed_dataset, out)


def test_resume_config_mismatch(
    base_data,
    tmp_path,
):

    out = tmp_path / "mismatch"

    run_builder(
        base_data,
        out,
        extra=["--stop_after_shards", "1"],
    )

    result = run_builder(
        base_data,
        out,
        extra=[
            "--resume",
            "--encode_batch", "8",
        ],
        expected_code=1,
    )

    assert "Resume config mismatch" in result.stderr

    snapshot = database_snapshot(out)

    assert len(snapshot["shards"]) == 1
