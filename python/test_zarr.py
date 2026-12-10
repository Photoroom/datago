import json

import numpy as np
import pytest
from datago import DatagoClient

zarr = pytest.importorskip("zarr", minversion="3")


def client(store, array=None, *, image_config=None, image_format="pil", **options):
    if array is not None:
        options["array"] = array
    return DatagoClient(
        json.dumps(
            {
                "source_type": "zarr",
                "source_config": {"store": str(store), **options},
                "image_config": image_config,
                "image_format": image_format,
                "limit": 100,
                "samples_buffer_size": 2,
            }
        )
    )


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("auto", [True, False])
@pytest.mark.parametrize("chunk_samples", [1, 2])
def test_slices_match_zarr_python(tmp_path, version, auto, chunk_samples):
    group = zarr.open_group(str(tmp_path), mode="w", zarr_format=version)
    a = group.create_array(
        "field",
        shape=(5, 3, 5),
        chunks=(chunk_samples, 2, 3),
        dtype="int32",
        fill_value=-7,
    )
    # Each slice crosses chunks, including a ragged edge and unwritten fill.
    a[:3, :2, :] = np.arange(30, dtype="int32").reshape(3, 2, 5)
    reader = client(tmp_path, "field", whole_array=False)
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
    reader = client(tmp_path, "/", whole_array=False, rank=1, world_size=2)
    seen = []
    while (sample := reader.get_sample(timeout=10)) is not None:
        i = int(sample.id.removeprefix("/"))
        assert isinstance(sample.array, np.ndarray)
        assert sample.array.shape == ()
        assert sample.array[()] == a[i]
        seen.append(i)
    assert sorted(seen) == [1, 3, 5]


@pytest.mark.parametrize("seed", [None, 73])
def test_random_sampling_shuffles_each_rank_each_pass(tmp_path, monkeypatch, seed):
    # One load at a time makes the observed order match the enumeration order.
    monkeypatch.setenv("DATAGO_MAX_TASKS", "1")
    zarr.create_array(store=str(tmp_path), shape=(49,), chunks=(4,), dtype="uint8")
    for rank in range(2):
        reader = client(
            tmp_path,
            "/",
            whole_array=False,
            random_sampling=True,
            seed=seed,
            rank=rank,
            world_size=2,
        )
        passes = []
        for _ in range(2):
            reader.start()
            indices = []
            while (sample := reader.get_sample(timeout=10)) is not None:
                indices.append(int(sample.id.removeprefix("/")))
            assert sorted(indices) == list(range(rank, 49, 2))
            passes.append(indices)
        if seed is None:
            assert passes[0] != passes[1]
        else:
            assert passes[0] == passes[1]


@pytest.mark.parametrize("shape", [(0, 3), (2, 0)])
def test_empty_axes(tmp_path, shape):
    zarr.create_array(store=str(tmp_path), shape=shape, chunks=(1, 1), dtype="uint8")
    reader = client(tmp_path, "/", whole_array=False)
    for _ in range(shape[0]):
        assert reader.get_sample(timeout=10).array.shape == (0,)
    assert reader.get_sample(timeout=10) is None


def test_rejects_missing_array_and_scalar(tmp_path):
    zarr.create_array(store=str(tmp_path), shape=(), chunks=(), dtype="int16")
    with pytest.raises(ValueError, match="leading sample axis"):
        client(tmp_path, "/", whole_array=False).start()
    with pytest.raises(ValueError, match="cannot open /missing"):
        client(tmp_path, "missing").start()


@pytest.mark.parametrize("version", [2, 3])
def test_whole_array_is_one_multichannel_sample(tmp_path, version):
    image = np.arange(4 * 5 * 6, dtype="uint16").reshape(4, 5, 6)
    group = zarr.open_group(str(tmp_path), mode="w", zarr_format=version)
    group.create_array("0", data=image, chunks=(1, 3, 4))

    reader = client(tmp_path, "0", rank=0, world_size=2)
    sample = reader.get_sample(timeout=10)
    assert sample.id == "/0"
    np.testing.assert_array_equal(sample.array, image, strict=True)
    assert not sample.array.flags.writeable
    assert reader.get_sample(timeout=10) is None
    assert client(tmp_path, "0", rank=1, world_size=2).get_sample(timeout=10) is None


@pytest.mark.parametrize("shape", [(), (0, 3), (2, 0)])
def test_whole_root_array_preserves_shape(tmp_path, shape):
    a = zarr.create_array(
        store=str(tmp_path),
        shape=shape,
        chunks=(1,) * len(shape),
        dtype="int16",
        fill_value=42,
    )
    reader = client(tmp_path, "/", whole_array=True, random_sampling=True)
    sample = reader.get_sample_auto_convert(timeout=10)
    assert sample["id"] == "/"
    np.testing.assert_array_equal(sample["array"], a[...], strict=True)
    assert reader.get_sample(timeout=10) is None


@pytest.mark.parametrize("manifest", [False, True])
@pytest.mark.parametrize("whole", [True, False])
def test_multi_store_default_level_and_read_only_channels(tmp_path, manifest, whole):
    expected = {}
    for i, name in enumerate(["cells.ome.zarr", "tissue.zarr"]):
        image = np.arange(24, dtype="uint16").reshape(3, 2, 4) + i * 100
        group = zarr.open_group(str(tmp_path / name), mode="w")
        group.create_array("0", data=image, chunks=(1, 2, 2))
        if whole:
            expected[f"{name}/0"] = image
        else:
            expected.update(
                {f"{name}/0/{c}": channel for c, channel in enumerate(image)}
            )

    # Unusable stores do not prevent later entries from yielding samples.
    group = zarr.open_group(str(tmp_path / "complex.zarr"), mode="w")
    group.create_array("0", shape=(2,), dtype="complex64")
    (tmp_path / "empty.zarr").mkdir()
    store = tmp_path
    if manifest:
        store = tmp_path / "stores.txt"
        store.write_text("cells.ome.zarr\n empty.zarr \n\ncomplex.zarr\n tissue.zarr/ ")
    reader = client(store, **({} if whole else {"whole_array": False}))
    arrays = {}
    while (sample := reader.get_sample(timeout=10)) is not None:
        assert sample.id not in arrays
        arrays[sample.id] = sample.array
    assert arrays.keys() == expected.keys()
    for key, value in arrays.items():
        assert not value.flags.writeable
        np.testing.assert_array_equal(value, expected[key], strict=True)


@pytest.mark.parametrize("encoding", ["png", "jpeg"])
def test_image_transforms_match_file_source(tmp_path, encoding):
    from PIL import Image

    # Asymmetric RGBA pixels catch channel-order, crop alignment, and alpha errors.
    pixels = np.arange(6 * 10 * 4, dtype="uint8").reshape(6, 10, 4)
    files = tmp_path / "files"
    files.mkdir()
    Image.fromarray(pixels).save(files / "image.png")
    store = tmp_path / "image.zarr"
    chw = pixels.transpose(2, 0, 1)
    zarr.create_array(store=str(store), data=chw.copy())
    settings = {
        "crop_and_resize": True,
        "default_image_size": 4,
        "downsampling_ratio": 2,
        "min_aspect_ratio": 1.0,
        "max_aspect_ratio": 1.0,
        "image_to_rgb8": True,
        "pre_encode_images": True,
        "encode_format": encoding,
        "jpeg_quality": 63,
    }
    reference = DatagoClient(
        json.dumps(
            {
                "source_type": "file",
                "source_config": {"root_path": str(files), "random_sampling": False},
                "image_config": settings,
                "limit": 1,
                "samples_buffer_size": 1,
            }
        )
    ).get_sample(timeout=10)
    sample = client(store, "/", image_config=settings).get_sample(timeout=10)
    assert sample.array is None
    payload = sample.image.get_payload()
    assert (payload.original_width, payload.original_height) == (10, 6)
    assert (payload.width, payload.height) == (4, 4)
    assert payload.is_encoded
    assert payload.data == reference.image.get_payload().data


@pytest.mark.parametrize("layout", ["chw", "hwc"])
@pytest.mark.parametrize("dtype,channels", [("uint16", 2), ("float32", 3)])
def test_zarr_image_layout_after_slicing(tmp_path, layout, dtype, channels):
    pixels = np.arange(4 * 4 * channels, dtype=dtype).reshape(4, 4, channels)
    frame = pixels if layout == "hwc" else pixels.transpose(2, 0, 1)
    zarr.create_array(store=str(tmp_path), data=np.stack([frame]))
    sample = client(
        tmp_path,
        "/",
        whole_array=False,
        image_layout=layout,
        image_format="numpy",
        image_config={
            "crop_and_resize": True,
            "default_image_size": 4,
            "downsampling_ratio": 2,
            "min_aspect_ratio": 1.0,
            "max_aspect_ratio": 1.0,
        },
    ).get_sample_auto_convert(timeout=10)
    assert "array" not in sample
    np.testing.assert_array_equal(sample["image"], pixels, strict=True)
    assert not sample["image"].flags.writeable


@pytest.mark.parametrize(
    "shape,dtype", [((5, 6, 7), "uint8"), ((3, 5), "int32"), ((0, 5), "uint8")]
)
def test_unsupported_image_remains_a_valid_array(tmp_path, shape, dtype):
    zarr.create_array(store=str(tmp_path), shape=shape, dtype=dtype)
    sample = client(
        tmp_path, "/", image_layout="chw", image_config={"crop_and_resize": False}
    ).get_sample_auto_convert(timeout=10)
    assert sample["image"] is None
    assert sample["array"].shape == shape
    with pytest.raises(ValueError, match="Zarr image"):
        client(
            tmp_path,
            "/",
            image_config={"crop_and_resize": False, "image_to_rgb8": True},
        ).start()


def test_collection_as_rgb_images_skips_incompatible_stores(tmp_path):
    gray = np.arange(15, dtype="uint8").reshape(3, 5)
    for name, pixels in [("bad", gray.astype("int32")), ("good", gray)]:
        group = zarr.open_group(str(tmp_path / f"{name}.zarr"), mode="w")
        group.create_array("0", data=pixels)
    reader = client(
        tmp_path, image_config={"crop_and_resize": False, "image_to_rgb8": True}
    )
    sample = reader.get_sample_auto_convert(timeout=10)
    assert sample["id"] == "good.zarr/0"
    assert "array" not in sample
    assert sample["image"].mode == "RGB"
    np.testing.assert_array_equal(
        np.asarray(sample["image"]), np.repeat(gray[..., None], 3, axis=2)
    )
    assert reader.get_sample(timeout=10) is None


def test_zarr_pyramidal_rescale_and_tile_std_gate(tmp_path):
    store = tmp_path / "fov.ome.zarr"
    arr = zarr.create_array(
        store=str(store),
        name="0",
        shape=(4, 64, 64),
        chunks=(4, 64, 64),
        dtype="uint16",
    )
    data = np.zeros((4, 64, 64), dtype=np.uint16)
    # High-contrast checkerboard in top-left 16x16 tile only.
    yy, xx = np.indices((16, 16))
    data[0, :16, :16] = np.where((xx + yy) % 2 == 0, 60000, 0)
    arr[:] = data

    # Default multicrop_min_tile_std (-1.0) emits 1 full + 4 mid (32->16) + 16 native (16) = 21.
    cfg = {
        "source_type": "zarr",
        "source_config": {"store": str(store), "array": "0", "whole_array": True},
        "image_config": {"pyramidal_rescale": {"img_size": 16}},
        "image_format": "numpy",
        "samples_buffer_size": 32,
        "limit": 100,
    }
    reader = DatagoClient(json.dumps(cfg))
    samples = []
    while (sample := reader.get_sample_auto_convert(timeout=10)) is not None:
        samples.append(sample)
    assert len(samples) == 21
    assert samples[0]["id"].endswith("#full")
    for s in samples:
        assert s["image"].shape == (16, 16, 4)
        assert s["image"].dtype == np.uint16

    # With multicrop_min_tile_std=0.05, barren tiles are dropped (full + 1 mid + 1 native = 3).
    cfg["image_config"]["pyramidal_rescale"]["multicrop_min_tile_std"] = 0.05
    gated = DatagoClient(json.dumps(cfg))
    gated_ids = []
    while (sample := gated.get_sample_auto_convert(timeout=10)) is not None:
        gated_ids.append(sample["id"].split("#", 1)[1])
    assert gated_ids == ["full", "s32_r0_c0", "s16_r0_c0"]

    # Invalid configs are rejected.
    bad_zero = DatagoClient(
        json.dumps(
            {
                **cfg,
                "image_config": {"pyramidal_rescale": {"img_size": 0}},
            }
        )
    )
    with pytest.raises(ValueError, match="img_size"):
        bad_zero.start()

    bad_both = DatagoClient(
        json.dumps(
            {
                **cfg,
                "image_config": {
                    "crop_and_resize": True,
                    "default_image_size": 16,
                    "downsampling_ratio": 1,
                    "min_aspect_ratio": 1.0,
                    "max_aspect_ratio": 1.0,
                    "pyramidal_rescale": {"img_size": 16},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        bad_both.start()
