from datasets import Dataset
from copy import deepcopy
from itertools import islice


def create_dataset(shuffle=False):
    ds = Dataset.from_dict({
        "id": list(range(10000))
    }).to_iterable_dataset(num_shards=10)

    if shuffle:
        ds = ds.shuffle(seed=42, buffer_size=100)

    return ds


def test(shuffle):
    ds = create_dataset(shuffle)
    it = iter(ds)

    # 模拟已经处理500条文档
    consumed = list(islice(it, 500))

    # 保存处理状态
    state = deepcopy(ds.state_dict())

    # 连续处理后续200条
    expected = [
        row["id"] for row in islice(it, 200)
    ]

    # 模拟程序重启
    recovered = create_dataset(shuffle)
    recovered.load_state_dict(state)

    actual = [
        row["id"]
        for row in islice(iter(recovered), 200)
    ]

    print("=" * 50)
    print("Shuffle:", shuffle)
    print("Consumed:", len(consumed))
    print("Expected first 10:", expected[:10])
    print("Recovered first 10:", actual[:10])
    print("Exact match:", expected == actual)

    if not shuffle:
        assert expected == actual


test(False)
test(True)

print("Streaming resume test completed.")
