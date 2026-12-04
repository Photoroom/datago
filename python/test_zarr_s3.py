"""Exercise S3 ranged reads and errors through the Python client."""

import json
import multiprocessing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from datago import DatagoClient

zarr = pytest.importorskip("zarr", minversion="3")


def serve_store(root, port, failure_status, release_failure):
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.serve_object()

        def do_GET(self):
            self.serve_object()

        def serve_object(self):
            path = root / self.path.removeprefix("/bucket/")
            if self.path.endswith("/c/2/0") and failure_status:
                # Let Python consume the preceding slices before the worker fails.
                release_failure.wait(10)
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
    server = ctx.Process(
        target=serve_store, args=(tmp_path, port_tx, request.param, release)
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
        yield release, request.param
    finally:
        release.set()
        server.terminate()
        server.join()
        port_rx.close()


def slice_reader():
    return DatagoClient(
        json.dumps(
            {
                "source_type": "zarr",
                "source_config": {
                    "store": "s3://bucket/images",
                    "array": "field",
                    "whole_array": False,
                },
                "limit": 100,
                "samples_buffer_size": 1,
            }
        )
    )


@pytest.mark.parametrize("s3_store", [403, 503], indirect=True)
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
