"""Exercise S3 ranged reads and errors through the Python client."""

import json
import multiprocessing
import os
import signal
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from datago import DatagoClient

zarr = pytest.importorskip("zarr", minversion="3")


def serve_store(root, port, gated_key, failure_status, release):
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.serve_object()

        def do_GET(self):
            self.serve_object()

        def serve_object(self):
            path = root / self.path.removeprefix("/bucket/")
            if gated_key and self.path.endswith(gated_key):
                if not release.wait(10):
                    self.send_error(408)
                    return
                if failure_status:
                    self.send_error(failure_status)
                    return
            if not path.resolve().is_relative_to(root) or not path.is_file():
                self.send_error(404)
                return
            data = path.read_bytes()
            size = len(data)
            if requested := self.headers.get("Range"):
                start, end = map(int, requested.removeprefix("bytes=").split("-"))
                data = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Last-Modified", "Mon, 01 Jan 2024 00:00:00 GMT")
            self.send_header("ETag", '"fixture"')
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        port.send(server.server_port)
        port.close()
        server.serve_forever()


@pytest.fixture
def s3_store(tmp_path, monkeypatch, request):
    ctx = multiprocessing.get_context("spawn")
    port_rx, port_tx = ctx.Pipe(duplex=False)
    release = ctx.Event()
    gated_key, status = request.param or (None, None)
    server = ctx.Process(
        target=serve_store, args=(tmp_path, port_tx, gated_key, status, release)
    )
    server.start()
    port_tx.close()
    try:
        assert port_rx.poll(10), "S3 fixture did not start"
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{port_rx.recv()}")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        monkeypatch.setenv("DATAGO_MAX_TASKS", "1")
        yield release, status
    finally:
        release.set()
        server.terminate()
        server.join()
        port_rx.close()


def client(source_config):
    return DatagoClient(
        json.dumps(
            {
                "source_type": "zarr",
                "source_config": source_config,
                "limit": 100,
                "samples_buffer_size": 1,
            }
        )
    )


def slice_reader(**options):
    return client(
        {
            "store": "s3://bucket/images",
            "array": "field",
            "whole_array": False,
            **options,
        }
    )


@pytest.mark.parametrize("s3_store", [("/a.zarr/0/zarr.json", None)], indirect=True)
def test_s3_manifest_loads_whole_stores_concurrently(tmp_path, s3_store, monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_TASKS", "2")
    stores = ["s3://bucket/a.zarr", "s3://bucket/b.ome.zarr"]
    (tmp_path / "stores.txt").write_text("\n".join(stores))
    expected = {}
    for n, store in enumerate(stores):
        image = np.arange(24, dtype="uint16").reshape(2, 3, 4) + n * 100
        group = zarr.open_group(str(tmp_path / store.rsplit("/", 1)[1]), mode="w")
        group.create_array("0", data=image, chunks=(1, 2, 2))
        expected[store + "/0"] = image
    reader = client({"store": "s3://bucket/stores.txt"})
    # Opening the first store is gated. The second image must arrive independently.
    release, _ = s3_store
    for store in reversed(stores):
        sample = reader.get_sample(timeout=5)
        assert sample.id == store + "/0"
        assert not sample.array.flags.writeable
        np.testing.assert_array_equal(sample.array, expected[sample.id], strict=True)
        release.set()
    assert reader.get_sample(timeout=5) is None


@pytest.mark.parametrize("s3_store", [("/c/2/0", 403), ("/c/2/0", 503)], indirect=True)
def test_sharded_s3_failure_after_valid_and_missing_chunks(tmp_path, s3_store):
    arr = zarr.create_array(
        store=str(tmp_path / "images"),
        name="field",
        shape=(6, 6),
        chunks=(1, 3),
        shards=(2, 6),
        dtype="uint16",
        compressors=[zarr.codecs.ZstdCodec()],
        fill_value=7,
    )
    arr[:2] = np.arange(12, dtype="uint16").reshape(2, 6)
    reader = slice_reader()
    for i in range(4):
        sample = reader.get_sample(timeout=10)
        assert sample.id == f"field/{i}"
        np.testing.assert_array_equal(sample.array, arr[i], strict=True)
    release, status = s3_store
    release.set()
    with pytest.raises(
        RuntimeError, match=r"array /field in s3://bucket/images"
    ) as error:
        reader.get_sample(timeout=180)
    assert str(status) in str(error.value)


@pytest.mark.parametrize("s3_store", [None], indirect=True)
def test_corrupt_s3_chunk_skips_only_its_slices(tmp_path, s3_store):
    arr = zarr.create_array(
        store=str(tmp_path / "images"),
        name="field",
        shape=(4, 6),
        chunks=(2, 6),
        dtype="uint16",
        compressors=[zarr.codecs.ZstdCodec()],
    )
    arr[:] = np.arange(24, dtype="uint16").reshape(4, 6)
    (tmp_path / "images/field/c/0/0").write_bytes(b"invalid zstd frame")
    reader = slice_reader()
    for i in (2, 3):
        sample = reader.get_sample(timeout=10)
        assert sample.id == f"field/{i}"
        np.testing.assert_array_equal(sample.array, arr[i], strict=True)
    assert reader.get_sample(timeout=10) is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize("s3_store", [None], indirect=True)
def test_fork_after_cached_pass(tmp_path, s3_store):
    arr = zarr.create_array(
        store=str(tmp_path / "images"),
        name="field",
        shape=(2, 2),
        chunks=(1, 2),
        dtype="uint16",
    )
    arr[:] = [[1, 2], [3, 4]]
    cache_dir = tmp_path / "cache"
    reader = slice_reader(cache_dir=str(cache_dir), cache_max_bytes=8192)
    assert reader.get_sample(timeout=10) is not None

    pid = os.fork()
    if pid == 0:
        # Bound a regression even if an inherited native mutex never wakes up.
        signal.alarm(10)
        status = 1
        try:
            for operation in (reader.get_sample, reader.start):
                with pytest.raises(RuntimeError, match="before fork"):
                    operation()
            reader.stop()
            del reader
            status = 0
        finally:
            os._exit(status)

    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert reader.get_sample(timeout=10) is not None
    assert reader.get_sample(timeout=10) is None
    assert list(cache_dir.iterdir()) == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize("s3_store", [None], indirect=True)
def test_worker_can_start_idle_client_and_exit_without_cleanup(tmp_path, s3_store):
    arr = zarr.create_array(
        store=str(tmp_path / "images"),
        name="field",
        shape=(2,),
        dtype="uint16",
    )
    arr[:] = [1, 2]
    cache_dir = tmp_path / "cache"
    config = {
        "source_type": "zarr",
        "source_config": {
            "store": "s3://bucket/images",
            "array": "field",
            "cache_dir": str(cache_dir),
            "cache_max_bytes": 8192,
        },
        "samples_buffer_size": 1,
        "limit": 1,
    }
    # Start from an interpreter that has not initialized any native worker pools.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os, sys
from datago import DatagoClient
client = DatagoClient(sys.argv[1])
pid = os.fork()
if pid == 0:
    assert client.get_sample(timeout=10).array.tolist() == [1, 2]
    os._exit(0)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
""",
            json.dumps(config),
        ],
        check=True,
        timeout=20,
    )
    assert list(cache_dir.iterdir()) == []


@pytest.mark.parametrize("s3_store", [None], indirect=True)
def test_shared_chunks_require_version_and_fresh_metadata(tmp_path, s3_store):
    import time

    arr = zarr.create_array(
        store=str(tmp_path / "images"),
        name="field",
        shape=(1, 2),
        chunks=(1, 2),
        dtype="uint16",
    )
    arr[:] = [[1, 2]]
    cache = tmp_path / "cache"
    options = {"cache_dir": str(cache), "cache_max_bytes": 1024}
    reader = slice_reader(**options, cache_namespace="v1")
    assert reader.get_sample(timeout=10).array.tolist() == [1, 2]
    assert reader.get_sample(timeout=10) is None
    deadline = time.monotonic() + 5
    while not any(len(p.name) == 64 for p in (cache / ".datago-v1").iterdir()):
        assert time.monotonic() < deadline
        time.sleep(0.01)

    # A worker in another process reuses the published chunk.
    arr[:] = [[3, 4]]
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from datago import DatagoClient
assert DatagoClient(sys.argv[1]).get_sample(timeout=10).array.tolist() == [1, 2]
""",
            json.dumps(
                {
                    "source_type": "zarr",
                    "source_config": {
                        **options,
                        "cache_namespace": "v1",
                        "store": "s3://bucket/images",
                        "array": "field",
                        "whole_array": False,
                    },
                    "samples_buffer_size": 1,
                    "limit": 1,
                }
            ),
        ],
        check=True,
        timeout=20,
    )
    fresh = slice_reader(**options, cache_namespace="v2")
    assert fresh.get_sample(timeout=10).array.tolist() == [3, 4]
    # Even a warm namespace cannot satisfy an open without remote metadata.
    (tmp_path / "images/field/zarr.json").write_text("invalid")
    with pytest.raises(ValueError, match="cannot open"):
        slice_reader(**options, cache_namespace="v1").start()


@pytest.mark.parametrize(
    "s3_store",
    [("/fov_0403.zarr/0/c/0/0/0", status) for status in (None, 403, 503)],
    indirect=True,
)
def test_pyramid_s3_slow_or_failed_frame(tmp_path, s3_store, monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_TASKS", "2")
    stores = ["fov_0403.zarr", "second.zarr"]
    (tmp_path / "stores.txt").write_text(
        "\n".join(f"s3://bucket/{store}" for store in stores)
    )
    for i, store in enumerate(stores):
        frame = np.full((4, 32, 32), i, dtype="uint16")
        group = zarr.open_group(str(tmp_path / store), mode="w", zarr_format=3)
        group.create_array("0", data=frame, chunks=frame.shape)
    reader = DatagoClient(
        json.dumps(
            {
                "source_type": "zarr",
                "source_config": {
                    "store": "s3://bucket/stores.txt",
                    "image_layout": "chw",
                },
                "image_config": {"pyramidal_rescale": {"img_size": 8}},
                "image_format": "numpy",
                "limit": 100,
                "samples_buffer_size": 1,
            }
        )
    )
    release, status = s3_store

    def check_frame(i):
        for suffix in ["full"] + [
            f"s{side}_r{row}_c{col}"
            for side in (16, 8)
            for row in range(32 // side)
            for col in range(32 // side)
        ]:
            sample = reader.get_sample_auto_convert(timeout=5)
            assert sample["id"] == f"s3://bucket/{stores[i]}/0#{suffix}"
            np.testing.assert_array_equal(
                sample["image"], np.full((8, 8, 4), i, dtype="uint16"), strict=True
            )

    try:
        # The first frame's chunk is blocked. The second must still stream.
        check_frame(1)
        release.set()
        if status:
            with pytest.raises(RuntimeError, match="fov_0403.zarr") as error:
                reader.get_sample(timeout=180)
            assert str(status) in str(error.value)
        else:
            check_frame(0)
            assert reader.get_sample(timeout=5) is None
    finally:
        release.set()
        reader.stop()
