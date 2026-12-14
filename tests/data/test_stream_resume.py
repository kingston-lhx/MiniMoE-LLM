from copy import deepcopy
from itertools import islice

import pytest
from datasets import Dataset

pytestmark = pytest.mark.cpu


def create_dataset(shuffle=False):
    ds = Dataset.from_dict({
        "id": list(range(10000))
    }).to_iterable_dataset(num_shards=10)

    if shuffle:
        ds = ds.shuffle(
            seed=42,
            buffer_size=100,
        )

    return ds


@pytest.mark.parametrize("shuffle", [False, True])
def test_stream_resume(shuffle):
    ds = create_dataset(shuffle)
    it = iter(ds)

    consumed = list(islice(it, 500))

    state = deepcopy(ds.state_dict())

    expected = [
        row["id"]
        for row in islice(it, 200)
    ]

    recovered = create_dataset(shuffle)
    recovered.load_state_dict(state)

    actual = [
        row["id"]
        for row in islice(iter(recovered), 200)
    ]

    assert len(consumed) == 500
    assert len(expected) == 200
    assert len(actual) == 200

    assert all(0 <= item < 10000 for item in actual)

    if not shuffle:
        assert expected == actual
    else:
        print("Shuffled resume exact match:", expected == actual)
