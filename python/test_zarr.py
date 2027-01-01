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

    def run_two_passes(rank):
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
        return passes

    for rank in range(2):
        passes = run_two_passes(rank)
        assert passes[0] != passes[1]
        if seed is not None:
            assert run_two_passes(rank) == passes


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

    # Opaque RGBA shares the same resize semantics across sources.
    pixels = np.arange(6 * 10 * 4, dtype="uint8").reshape(6, 10, 4)
    pixels[..., 3] = 255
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
    sample = client(store, "/", image_layout="chw", image_config=settings).get_sample(
        timeout=10
    )
    assert sample.array is None
    payload = sample.image.get_payload()
    assert (payload.original_width, payload.original_height) == (10, 6)
    assert (payload.width, payload.height) == (4, 4)
    assert payload.is_encoded
    assert payload.data == reference.image.get_payload().data


@pytest.mark.parametrize("channels", [2, 4])
def test_zarr_resize_preserves_independent_channels_with_zero_alpha(tmp_path, channels):
    pixels = np.zeros((channels, 7, 11), dtype="uint8")
    pixels[0] = np.arange(77, dtype="uint8").reshape(7, 11)
    zarr.create_array(store=str(tmp_path), data=pixels)
    cfg = {
        "crop_and_resize": True,
        "default_image_size": 4,
        "downsampling_ratio": 1,
        "min_aspect_ratio": 1.0,
        "max_aspect_ratio": 1.0,
        "encode_format": "png",
    }

    def resize(encoded):
        return client(
            tmp_path,
            "/",
            image_layout="chw",
            image_format="numpy",
            image_config={**cfg, "pre_encode_images": encoded},
        ).get_sample_auto_convert(timeout=10)["image"]

    raw = resize(False)
    assert raw[..., 0].max() > 0
    assert not raw[..., -1].any()
    np.testing.assert_array_equal(resize(True), raw)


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
    ).get_sample_auto_convert(timeout=10)
    assert "array" not in sample
    np.testing.assert_array_equal(sample["image"], pixels, strict=True)
    assert not sample["image"].flags.writeable


def test_zarr_high_bit_depth_resize_and_alpha_to_rgb8(tmp_path):
    # 6x8 -> 4x4 exercises crop+resize and 16-bit / float32 -> RGB8 scaling + alpha compositing.
    u16_store = tmp_path / "la16.zarr"
    la16 = np.zeros((6, 8, 2), dtype="uint16")
    la16[:, :4, :] = [50_000, 65_535]  # opaque bright gray (~195)
    la16[:, 4:, :] = [0, 0]  # fully transparent -> gray background (128)
    zarr.create_array(store=str(u16_store), data=la16.transpose(2, 0, 1).copy())

    f32_store = tmp_path / "rgba32f.zarr"
    rgba32f = np.zeros((6, 8, 4), dtype="float32")
    rgba32f[:, :, :3] = [1.0, 0.0, 0.0]
    rgba32f[:, :, 3] = 0.0  # fully transparent -> gray background (128)
    zarr.create_array(store=str(f32_store), data=rgba32f.transpose(2, 0, 1).copy())

    cfg = {
        "crop_and_resize": True,
        "default_image_size": 4,
        "downsampling_ratio": 2,
        "min_aspect_ratio": 1.0,
        "max_aspect_ratio": 1.0,
        "image_to_rgb8": True,
    }
    u16_sample = client(
        u16_store, "/", image_layout="chw", image_format="numpy", image_config=cfg
    ).get_sample_auto_convert(timeout=10)
    assert u16_sample["image"].shape == (4, 4, 3)
    assert u16_sample["image"].dtype == np.uint8
    # Leftmost column is opaque (~195), rightmost column is transparent (~128).
    assert u16_sample["image"][:, 0, 0].mean() > 170
    assert np.allclose(u16_sample["image"][:, -1], 128, atol=2)

    f32_sample = client(
        f32_store, "/", image_layout="chw", image_format="numpy", image_config=cfg
    ).get_sample_auto_convert(timeout=10)
    assert f32_sample["image"].shape == (4, 4, 3)
    assert f32_sample["image"].dtype == np.uint8
    assert np.all(f32_sample["image"] == 128)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((4, 8, 8), "float32"),
        ((5, 6, 7), "uint8"),
        ((3, 5), "int32"),
        ((0, 5), "uint8"),
    ],
)
def test_image_mode_is_explicit_opt_in(tmp_path, shape, dtype):
    zarr.create_array(store=str(tmp_path), shape=shape, dtype=dtype)
    # Without image_layout, image_config does not switch Zarr arrays to image mode.
    sample = client(
        tmp_path,
        "/",
        image_config={
            "crop_and_resize": True,
            "default_image_size": 4,
            "downsampling_ratio": 2,
            "min_aspect_ratio": 1.0,
            "max_aspect_ratio": 1.0,
            "image_to_rgb8": True,
            "pre_encode_images": True,
        },
    ).get_sample_auto_convert(timeout=10)
    assert sample["image"] is None
    assert sample["array"].shape == shape
    if shape != (4, 8, 8):
        with pytest.raises(ValueError, match="Zarr image"):
            client(
                tmp_path,
                "/",
                image_layout="chw",
                image_config={"crop_and_resize": False, "image_to_rgb8": True},
            ).start()


@pytest.mark.parametrize(
    "shape,dtype,encode_format",
    [
        ((3, 4, 4), "uint16", "jpeg"),
        ((4, 4, 4), "uint8", "jpeg"),
        ((3, 4, 4), "float32", "png"),
        ((3, 4, 4), "float32", "jpeg"),
    ],
)
def test_rejected_zarr_image_encoding(tmp_path, shape, dtype, encode_format):
    zarr.create_array(store=str(tmp_path), shape=shape, dtype=dtype)
    with pytest.raises(ValueError, match="image_to_rgb8"):
        client(
            tmp_path,
            "/",
            image_layout="chw",
            image_config={
                "crop_and_resize": False,
                "image_to_rgb8": False,
                "pre_encode_images": True,
                "encode_format": encode_format,
            },
        ).start()


def test_collection_as_rgb_images_skips_incompatible_stores(tmp_path):
    gray = np.arange(15, dtype="uint8").reshape(3, 5)
    for name, pixels in [("bad", gray.astype("int32")), ("good", gray)]:
        group = zarr.open_group(str(tmp_path / f"{name}.zarr"), mode="w")
        group.create_array("0", data=pixels)
    reader = client(
        tmp_path,
        image_layout="chw",
        image_config={"crop_and_resize": False, "image_to_rgb8": True},
    )
    sample = reader.get_sample_auto_convert(timeout=10)
    assert sample["id"] == "good.zarr/0"
    assert "array" not in sample
    assert sample["image"].mode == "RGB"
    np.testing.assert_array_equal(
        np.asarray(sample["image"]), np.repeat(gray[..., None], 3, axis=2)
    )
    assert reader.get_sample(timeout=10) is None


@pytest.mark.parametrize("whole_array", [True, False])
def test_collection_fails_when_all_stores_incompatible(tmp_path, whole_array):
    # HWC arrays opened as CHW fail schema validation on every store.
    shape = (8, 8, 3) if whole_array else (2, 8, 8, 3)
    for name in ["a", "b"]:
        group = zarr.open_group(str(tmp_path / f"{name}.zarr"), mode="w")
        group.create_array("0", shape=shape, dtype="uint8")
    reader = client(
        tmp_path,
        whole_array=whole_array,
        image_layout="chw",
        image_config={"crop_and_resize": False, "image_to_rgb8": True},
    )
    with pytest.raises(RuntimeError, match="no readable Zarr stores found"):
        reader.get_sample(timeout=10)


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
        "source_config": {"store": str(store), "array": "0", "image_layout": "chw"},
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
    gated = client(
        store,
        "0",
        image_layout="chw",
        image_format="numpy",
        image_config={
            "pyramidal_rescale": {"img_size": 16, "multicrop_min_tile_std": 0.05}
        },
    )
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


def test_pyramid_limits_layout_and_small_frames(tmp_path):
    pixels = np.arange(11 * 15, dtype="uint8").reshape(11, 15)
    zarr.create_array(store=str(tmp_path), data=pixels)
    cfg = {
        "source_type": "zarr",
        "source_config": {"store": str(tmp_path), "array": "/", "image_layout": "hwc"},
        "image_config": {"pyramidal_rescale": {"img_size": 4}},
        "image_format": "numpy",
        "limit": 2,
        "samples_buffer_size": 1,
    }
    reader = DatagoClient(json.dumps(cfg))
    assert reader.get_sample(timeout=10).id.endswith("#full")
    tile = reader.get_sample_auto_convert(timeout=10)
    assert tile["id"].endswith("#s4_r0_c0")
    np.testing.assert_array_equal(tile["image"], pixels[1:5, 1:5])
    assert reader.get_sample(timeout=10) is None
    with pytest.raises(ValueError, match="requires a Zarr source"):
        DatagoClient(json.dumps({**cfg, "source_type": "file"})).start()
    large = {"pyramidal_rescale": {"img_size": 12}}
    with pytest.raises(ValueError, match="cannot fit"):
        client(tmp_path, "/", image_layout="hwc", image_config=large).start()
    with pytest.raises(ValueError, match="requires image_layout"):
        client(tmp_path, "/", image_config=large).start()


def test_pyramid_float_gate_checks_periodic_pixels_and_invalid_values(tmp_path):
    frame = np.zeros((128, 128, 3), dtype="float32")
    frame[::2, :, 1] = 1
    arr = zarr.create_array(store=str(tmp_path), data=frame)
    cfg = {"pyramidal_rescale": {"img_size": 128, "multicrop_min_tile_std": 0.4}}

    def read():
        return client(
            tmp_path, "/", image_config=cfg, image_layout="hwc", image_format="numpy"
        ).get_sample_auto_convert(timeout=10)

    np.testing.assert_array_equal(read()["image"], frame)
    arr[1, 1, 0] = np.nan
    with pytest.raises(RuntimeError, match="finite"):
        read()


@pytest.mark.parametrize("layout", ["chw", "hwc"])
def test_pyramid_resize_keeps_neighboring_tiles_separate(tmp_path, layout):
    # A Lanczos kernel extending past the crop picks up the white neighbor.
    frame = np.zeros((32, 64, 3), dtype="uint16")
    frame[:, 32:] = 65535
    data = frame.transpose(2, 0, 1) if layout == "chw" else frame
    zarr.create_array(store=str(tmp_path), data=data)
    reader = client(
        tmp_path,
        "/",
        image_config={"pyramidal_rescale": {"img_size": 16}},
        image_layout=layout,
        image_format="numpy",
    )
    assert reader.get_sample(timeout=10).id.endswith("#full")
    for col, value in enumerate([0, 65535]):
        tile = reader.get_sample_auto_convert(timeout=10)
        assert tile["id"].endswith(f"#s32_r0_c{col}")
        np.testing.assert_array_equal(tile["image"], value)


@pytest.mark.parametrize(
    ("height", "width", "duplicate"),
    [(16, 21, "s16_r0_c0"), (48, 16, "s16_r1_c0"), (32, 96, "s32_r0_c1")],
)
def test_pyramid_overview_does_not_duplicate_a_grid_crop(
    tmp_path, height, width, duplicate
):
    pixels = np.arange(height * width, dtype="uint16").reshape(height, width)
    zarr.create_array(store=str(tmp_path), data=pixels)
    reader = client(
        tmp_path,
        "/",
        image_layout="hwc",
        image_format="numpy",
        image_config={"pyramidal_rescale": {"img_size": 16}},
    )
    full = reader.get_sample_auto_convert(timeout=10)
    assert full["id"] == "/#full"
    ids = []
    while (tile := reader.get_sample_auto_convert(timeout=10)) is not None:
        assert not np.array_equal(tile["image"], full["image"])
        ids.append(tile["id"])
    assert f"/#{duplicate}" not in ids
    assert (
        len(ids) == (height // 16) * (width // 16) + (height // 32) * (width // 32) - 1
    )


@pytest.mark.parametrize("layout", ["chw", "hwc"])
def test_pyramid_float_resize_stays_normalized(tmp_path, layout):
    frame = np.zeros((32, 32, 4), dtype="float32")
    frame[:, 16:, :] = 1
    data = frame.transpose(2, 0, 1) if layout == "chw" else frame
    zarr.create_array(store=str(tmp_path), data=data)
    reader = client(
        tmp_path,
        "/",
        image_layout=layout,
        image_format="numpy",
        image_config={"pyramidal_rescale": {"img_size": 16}},
    )
    overview = reader.get_sample_auto_convert(timeout=10)["image"]
    assert overview.dtype == np.float32
    assert overview.min() == 0 and overview.max() == 1
    for y in (0, 16):
        for x in (0, 16):
            np.testing.assert_array_equal(
                reader.get_sample_auto_convert(timeout=10)["image"],
                frame[y : y + 16, x : x + 16],
            )
    assert reader.get_sample(timeout=10) is None


def test_pyramid_contrast_at_threshold_and_flat_floats(tmp_path):
    frame = np.zeros((128, 128), dtype="uint8")
    frame[::2] = 51  # normalized population std is exactly 0.1
    zarr.create_array(store=str(tmp_path / "int"), data=frame)
    zarr.create_array(
        store=str(tmp_path / "float"), data=np.full((128, 128, 3), 0.3, dtype="float32")
    )

    def read(store, threshold):
        return client(
            tmp_path / store,
            "/",
            image_layout="hwc",
            image_format="numpy",
            image_config={
                "pyramidal_rescale": {
                    "img_size": 128,
                    "multicrop_min_tile_std": threshold,
                }
            },
        ).get_sample(timeout=10)

    assert read("int", 0.1) is not None
    assert read("int", 0.100000001) is None
    assert read("float", 1e-10) is None


@pytest.mark.parametrize(
    "options",
    [
        {"multicrop_min_tile_std": -0.01},
        {"multicrop_min_tile_std": 0.51},
        {"multicrop_min_title_std": 0.1},
    ],
)
def test_pyramid_rejects_invalid_thresholds_and_typos(tmp_path, options):
    cfg = {"pyramidal_rescale": {"img_size": 4, **options}}
    with pytest.raises(ValueError, match="multicrop_min_tile_std|unknown field"):
        client(tmp_path, "/", image_layout="hwc", image_config=cfg).start()


@pytest.mark.parametrize("tasks", ["0", "4"])
def test_pyramid_concurrent_slice_limit_and_restart(tmp_path, monkeypatch, tasks):
    monkeypatch.setenv("DATAGO_MAX_TASKS", tasks)
    # More tiles per frame than the producer can prefetch. Stop in the
    # second frame while other producers may still be blocked.
    tiles_per_frame = 1 + 4 + 16 + 64
    limit = tiles_per_frame + 2
    pixels = np.broadcast_to(
        np.arange(5, dtype="uint8")[:, None, None], (5, 64, 64)
    ).copy()
    zarr.create_array(store=str(tmp_path), data=pixels, chunks=(1, 64, 64))
    reader = DatagoClient(
        json.dumps(
            {
                "source_type": "zarr",
                "source_config": {
                    "store": str(tmp_path),
                    "array": "/",
                    "image_layout": "hwc",
                    "whole_array": False,
                },
                "image_config": {
                    "pyramidal_rescale": {"img_size": 8},
                    "pre_encode_images": True,
                },
                "limit": limit,
                "samples_buffer_size": 1,
                "image_format": "numpy",
            }
        )
    )
    # Stop with an active producer and a full output queue, then read a fresh pass.
    try:
        assert reader.get_sample(timeout=10).id.endswith("#full")
        reader.stop()
        for _ in range(2):
            reader.start()
            ids = []
            while (sample := reader.get_sample_auto_convert(timeout=10)) is not None:
                frame, tile = sample["id"].split("#")
                np.testing.assert_array_equal(sample["image"], int(frame[1:]))
                ids.append((frame, tile))
            assert len(ids) == len(set(ids)) == limit
            assert ids[0][1] == ids[tiles_per_frame][1] == "full"
            assert ids[0][0] != ids[tiles_per_frame][0]
            assert all(frame == ids[0][0] for frame, _ in ids[:tiles_per_frame])
            assert ids[-1] == (ids[tiles_per_frame][0], "s32_r0_c0")
    finally:
        reader.stop()
