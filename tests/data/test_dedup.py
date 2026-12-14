import hashlib

import pytest

from minimoe.data_pipeline.dedup import DedupStore
from minimoe.data_pipeline.pretrain_utils import clean

pytestmark = pytest.mark.cpu


def digest(text):
    return hashlib.sha256(text.encode()).digest()


@pytest.fixture
def store(tmp_path):

    db = DedupStore(tmp_path / "dedup.sqlite")

    try:
        yield db
    finally:
        db.close()


def test_duplicate_rejected(store):

    value = digest("hello")

    assert store.add(value)
    assert not store.add(value)
    assert store.count() == 1


def test_distinct_documents(store):

    assert store.add(digest("hello"))
    assert store.add(digest("world"))

    assert store.count() == 2


def test_commit_persistence(tmp_path):

    path = tmp_path / "dedup.sqlite"

    db = DedupStore(path)

    try:
        assert db.add(digest("hello"))
        db.commit()
    finally:
        db.close()

    reopened = DedupStore(path)

    try:
        assert reopened.count() == 1
        assert not reopened.add(digest("hello"))
    finally:
        reopened.close()


def test_transaction_rollback(store):

    assert store.add(digest("committed"))
    store.commit()

    assert store.add(digest("uncommitted"))
    assert store.count() == 2

    store.rollback()

    assert store.count() == 1
    assert store.add(digest("uncommitted"))


def test_sqlite_configuration(store):

    assert store.conn.execute(
        "PRAGMA journal_mode"
    ).fetchone()[0] == "wal"

    assert store.conn.execute(
        "PRAGMA synchronous"
    ).fetchone()[0] == 2


@pytest.mark.parametrize(
    "text,expected",
    [
        ("  hello   world  ", "hello world"),
        ("hello\n\tworld", "hello world"),
        ("ｈｅｌｌｏ", "hello"),
        (" \n\t ", ""),
    ],
)
def test_text_normalization(text, expected):

    assert clean(text) == expected


def test_normalized_deduplication(store):

    a = clean("  hello   world ")
    b = clean("hello\nworld")

    assert store.add(digest(a))
    assert not store.add(digest(b))
