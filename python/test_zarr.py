import json

import numpy as np
import pytest
from datago import DatagoClient

zarr = pytest.importorskip("zarr", minversion="3")


def client(store, array, **partition):
    return DatagoClient(
        json.dumps(
            {
                "source_type": "zarr",
                "source_config": {"store": str(store), "array": array, **partition},
                "limit": 100,
                "samples_buffer_size": 2,
            }
        )
    )


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("auto", [True, False])
def test_slices_match_zarr_python(tmp_path, version, auto):
    group = zarr.open_group(str(tmp_path), mode="w", zarr_format=version)
    a = group.create_array(
        "field", shape=(5, 3, 5), chunks=(2, 2, 3), dtype="int32", fill_value=-7
    )
    # Each slice crosses chunks, including a ragged edge and unwritten fill.
    a[:3, :2, :] = np.arange(30, dtype="int32").reshape(3, 2, 5)
    reader = client(tmp_path, "field")
    read = reader.get_sample_auto_convert if auto else reader.get_sample
    arrays = {}
    while (sample := read(timeout=10)) is not None:
        key, value = (
            (sample["id"], sample["array"]) if auto else (sample.id, sample.array)
        )
        assert key not in arrays
        arrays[key] = value
    reader.stop()
    del reader, read
    assert arrays.keys() == {f"field/{i}" for i in range(5)}
    for i in range(5):
        view = arrays[f"field/{i}"]
        assert not view.flags.writeable
        np.testing.assert_array_equal(view, a[i], strict=True)


def test_rank_one_root_and_partition(tmp_path):
    a = zarr.create_array(store=str(tmp_path), shape=(6,), chunks=(2,), dtype="float64")
    a[:] = np.arange(6) + 0.5
    reader = client(tmp_path, "/", rank=1, world_size=2)
    seen = []
    while (sample := reader.get_sample(timeout=10)) is not None:
        i = int(sample.id.removeprefix("/"))
        assert isinstance(sample.array, np.ndarray)
        assert sample.array.shape == ()
        assert sample.array[()] == a[i]
        seen.append(i)
    assert sorted(seen) == [1, 3, 5]


@pytest.mark.parametrize("shape", [(0, 3), (2, 0)])
def test_empty_axes(tmp_path, shape):
    zarr.create_array(store=str(tmp_path), shape=shape, chunks=(1, 1), dtype="uint8")
    reader = client(tmp_path, "/")
    for _ in range(shape[0]):
        assert reader.get_sample(timeout=10).array.shape == (0,)
    assert reader.get_sample(timeout=10) is None


def test_rejects_missing_array_and_scalar(tmp_path):
    zarr.create_array(store=str(tmp_path), shape=(), chunks=(), dtype="int16")
    with pytest.raises(ValueError, match="leading sample axis"):
        client(tmp_path, "/").start()
    with pytest.raises(ValueError, match="cannot open /missing"):
        client(tmp_path, "missing").start()
