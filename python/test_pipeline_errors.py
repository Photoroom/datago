"""Fatal source failures are observable; exhaustion and stop are normal results."""

import io
import json
import os
import tarfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from datago import DatagoClient
from PIL import Image


@contextmanager
def serve(handler, *, advertised_length=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = handler(self.path)
            self.send_response(status)
            length = len(body) if advertised_length is None else advertised_length
            self.send_header("Content-Length", str(length))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The client may cancel an in-flight request.

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def db_client(monkeypatch, url, **config):
    monkeypatch.setenv("DATAROOM_API_URL", url + "/")
    monkeypatch.setenv("DATAROOM_API_KEY", "test")
    return DatagoClient(
        json.dumps(
            {
                "source_type": "db",
                "source_config": {"sources": "mock", "page_size": 10},
                "samples_buffer_size": 2,
                "limit": 10,
                **config,
            }
        )
    )


@pytest.mark.parametrize("image_format", ["pil", "numpy"])
def test_metadata_only_sample_converts_absent_image_to_none(monkeypatch, image_format):
    body = json.dumps(
        {
            "results": [
                {"id": "metadata", "source": "mock", "attributes": {"caption": "text"}}
            ],
            "next": None,
        }
    ).encode()
    with serve(lambda _: (200, body)) as url:
        client = db_client(
            monkeypatch,
            url,
            image_format=image_format,
            source_config={"sources": "mock", "page_size": 10, "require_images": False},
        )
        try:
            sample = client.get_sample_auto_convert(timeout=5)
            assert sample["id"] == "metadata"
            assert sample["attributes"]["caption"] == "text"
            assert sample["image"] is None
            assert client.get_sample_auto_convert(timeout=5) is None
        finally:
            client.stop()


def test_db_continues_to_later_pages_after_many_bad_images(monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_RETRIES", "1")
    monkeypatch.setenv("DATAGO_MAX_TASKS", "4")
    image = io.BytesIO()
    Image.new("RGB", (2, 3)).save(image, format="PNG")

    def response(path):
        if path == "/bad.png":
            return 200, b"not an image"
        if path == "/good.png":
            return 200, image.getvalue()
        good = path == "/next"
        return 200, json.dumps(
            {
                "results": [
                    {
                        "id": f"{good}-{i}",
                        "source": "mock",
                        "attributes": {},
                        "image_direct_url": url + ("/good.png" if good else "/bad.png"),
                    }
                    for i in range(20)
                ],
                "next": None if good else url + "/next",
            }
        ).encode()

    with serve(response) as url:
        client = db_client(monkeypatch, url, samples_buffer_size=1)
        try:
            ids = []
            while (sample := client.get_sample(timeout=5)) is not None:
                ids.append(sample.id)
            assert len(ids) == len(set(ids)) == 10
            assert all(identifier.startswith("True-") for identifier in ids)
        finally:
            client.stop()


@pytest.mark.parametrize("read", ["get_sample", "get_sample_auto_convert"])
@pytest.mark.parametrize(
    "status,body", [(401, b"unauthorized"), (200, b"invalid JSON"), (200, b"{}")]
)
def test_metadata_errors_raise_runtime_error(monkeypatch, read, status, body):
    with serve(lambda _: (status, body)) as url:
        client = db_client(monkeypatch, url)
        try:
            with pytest.raises(RuntimeError, match="source failed"):
                getattr(client, read)(timeout=3)
            assert client.get_sample() is None
        finally:
            client.stop()


def test_failure_after_a_successful_page_is_not_exhaustion(monkeypatch):
    release = threading.Event()
    with serve(lambda path: response(path)) as url:

        def response(path):
            if path == "/next":
                assert release.wait(5)
                return 401, b"unauthorized"
            return 200, json.dumps(
                {
                    "results": [{"id": "one", "source": "mock", "attributes": {}}],
                    "next": url + "/next",
                }
            ).encode()

        client = db_client(monkeypatch, url)
        try:
            assert client.get_sample(timeout=3).id == "one"
            release.set()
            with pytest.raises(RuntimeError, match="source failed"):
                client.get_sample(timeout=3)
        finally:
            release.set()
            client.stop()


@pytest.mark.parametrize("read", ["get_sample", "get_sample_auto_convert"])
def test_read_timeout_allows_retry_without_truncating_the_pass(monkeypatch, read):
    started, release = threading.Event(), threading.Event()
    image = io.BytesIO()
    Image.new("RGB", (2, 2)).save(image, format="PNG")

    def response(path):
        if path == "/image.png":
            return 200, image.getvalue()
        started.set()
        assert release.wait(5)
        return 200, json.dumps(
            {
                "results": [
                    {
                        "id": "one",
                        "source": "mock",
                        "attributes": {},
                        "image_direct_url": url + "/image.png",
                    }
                ],
                "next": None,
            }
        ).encode()

    with serve(response) as url:
        client = db_client(monkeypatch, url)
        try:
            client.start()
            assert started.wait(3)
            for timeout in (0, 0.01):
                with pytest.raises(TimeoutError):
                    getattr(client, read)(timeout=timeout)
            release.set()
            sample = getattr(client, read)(timeout=3)
            assert (sample.id if read == "get_sample" else sample["id"]) == "one"
            assert client.get_sample() is None
        finally:
            release.set()
            client.stop()


def test_stop_after_a_read_timeout_wakes_other_readers(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def response(_):
        started.set()
        release.wait(5)
        return 200, b'{"results": [], "next": null}'

    with serve(response) as url:
        client = db_client(monkeypatch, url)
        try:
            client.start()
            assert started.wait(3)
            with pytest.raises(TimeoutError):
                client.get_sample(timeout=0)
            reader_result = []
            reader = threading.Thread(
                target=lambda: reader_result.append(client.get_sample())
            )
            reader.start()
            client.stop()
            reader.join(timeout=2)
            assert not reader.is_alive()
            assert reader_result == [None]
        finally:
            release.set()
            client.stop()


@pytest.mark.parametrize("source_type", ["file", "db", "webdataset"])
@pytest.mark.parametrize("method", ["start", "get_sample", "get_sample_auto_convert"])
def test_invalid_source_config_is_a_value_error_without_a_panic(
    source_type, method, capfd
):
    client = DatagoClient(
        json.dumps(
            {
                "source_type": source_type,
                "source_config": {},
                "limit": 1,
                "samples_buffer_size": 1,
            }
        )
    )
    try:
        with pytest.raises(ValueError, match="missing field"):
            getattr(client, method)()
        assert "panicked" not in capfd.readouterr().err
    finally:
        client.stop()


@pytest.mark.skipif(os.name != "posix", reason="requires Unix permission bits")
@pytest.mark.parametrize("unreadable_root", [False, True])
def test_unreadable_root_is_fatal_but_nested_directory_is_skipped(
    tmp_path, unreadable_root
):
    Image.new("RGB", (2, 2)).save(tmp_path / "good.png")
    blocked = tmp_path if unreadable_root else tmp_path / "blocked"
    if not unreadable_root:
        blocked.mkdir()
        Image.new("RGB", (2, 2)).save(blocked / "hidden.png")
    client = DatagoClient(
        json.dumps(
            {
                "source_type": "file",
                "source_config": {"root_path": str(tmp_path)},
                "limit": 10,
                "samples_buffer_size": 2,
            }
        )
    )
    permissions = blocked.stat().st_mode
    try:
        blocked.chmod(0)
        if os.access(blocked, os.R_OK | os.X_OK):
            pytest.skip("current user can bypass directory permissions")
        if unreadable_root:
            with pytest.raises(RuntimeError, match="source failed"):
                client.get_sample(timeout=3)
        else:
            sample = client.get_sample(timeout=3)
            assert sample.id == str(tmp_path / "good.png")
        assert client.get_sample(timeout=3) is None
    finally:
        blocked.chmod(permissions)
        client.stop()


def test_failed_shard_is_not_an_empty_dataset(monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_RETRIES", "1")
    with serve(lambda _: (404, b"not found")) as url:
        client = DatagoClient(
            json.dumps(
                {
                    "source_type": "webdataset",
                    "source_config": {
                        "url": url + "/shard-{0..0}.tar",
                        "concurrent_downloads": 1,
                    },
                    "limit": 10,
                    "samples_buffer_size": 2,
                }
            )
        )
        try:
            with pytest.raises(RuntimeError, match="source failed"):
                client.get_sample(timeout=3)
        finally:
            client.stop()


def test_successful_shard_limit_does_not_turn_feeder_shutdown_into_error(monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_RETRIES", "1")
    output = io.BytesIO()
    Image.new("RGB", (2, 2)).save(output, format="PNG")
    image = output.getvalue()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for index in range(100):
            info = tarfile.TarInfo(f"{index}.png")
            info.size = len(image)
            tar.addfile(info, io.BytesIO(image))
    with serve(lambda _: (200, archive.getvalue())) as url:
        client = DatagoClient(
            json.dumps(
                {
                    "source_type": "webdataset",
                    "source_config": {
                        "url": url + "/shard-{0..0}.tar",
                        "reference_image_type": "png",
                        "concurrent_downloads": 1,
                    },
                    "limit": 1,
                    "samples_buffer_size": 1,
                }
            )
        )
        try:
            # Legacy workers can overshoot limits; this PR preserves that policy.
            assert client.get_sample(timeout=3) is not None
            while client.get_sample(timeout=3) is not None:
                pass
        finally:
            client.stop()


def test_missing_tar_padding_only_discards_cache_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_RETRIES", "1")
    archive = io.BytesIO()
    image = io.BytesIO()
    Image.new("RGB", (2, 2)).save(image, format="PNG")
    with tarfile.open(fileobj=archive, mode="w") as tar:
        entry = tarfile.TarInfo("one.png")
        entry.size = len(image.getvalue())
        tar.addfile(entry, io.BytesIO(image.getvalue()))
    body = archive.getvalue()
    requests = 0

    def response(_):
        nonlocal requests
        requests += 1
        # The tar end marker precedes the missing HTTP bytes.
        return 200, body[:-512] if requests == 1 else body

    with serve(response, advertised_length=len(body)) as url:
        client = DatagoClient(
            json.dumps(
                {
                    "source_type": "webdataset",
                    "source_config": {
                        "url": url + "/shard-{0..0}.tar",
                        "reference_image_type": "png",
                        "cache_dir": str(tmp_path),
                        "cache_max_bytes": len(body),
                    },
                    "limit": 10,
                    "samples_buffer_size": 1,
                }
            )
        )
        for expected_requests in (1, 2, 2):
            client.start()
            assert client.get_sample(timeout=5).id == "one"
            assert client.get_sample(timeout=5) is None
            assert requests == expected_requests


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf")])
def test_invalid_read_timeout_is_a_value_error(tmp_path, timeout):
    client = DatagoClient(
        json.dumps(
            {
                "source_type": "file",
                "source_config": {"root_path": str(tmp_path)},
                "limit": 1,
                "samples_buffer_size": 1,
            }
        )
    )
    try:
        with pytest.raises(ValueError, match="timeout"):
            client.get_sample(timeout=timeout)
    finally:
        client.stop()


@pytest.mark.parametrize(
    "body,failed",
    [
        (b'{"kind":"storage#objects"}', False),
        (b'{"items":[]}', False),
        (b"{}", True),
        (b'{"items":{}}', True),
    ],
)
def test_shard_listing_distinguishes_empty_from_invalid(body, failed):
    with serve(lambda _: (200, body)) as url:
        client = DatagoClient(
            json.dumps(
                {
                    "source_type": "webdataset",
                    "source_config": {"url": url + "/listing"},
                    "limit": 1,
                    "samples_buffer_size": 1,
                }
            )
        )
        try:
            if failed:
                with pytest.raises(RuntimeError, match="source failed"):
                    client.get_sample(timeout=3)
            else:
                assert client.get_sample(timeout=3) is None
        finally:
            client.stop()


def test_db_seed_replays_shuffle_across_pages(monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_TASKS", "1")
    pages = [[str(i) for i in range(start, start + 12)] for start in (0, 12)]

    def respond(path):
        if path.startswith("/images/?"):
            ids, following = pages[0], url + "/second"
        elif path == "/second":
            ids, following = pages[1], None
        else:
            return 404, b"unexpected endpoint"
        rows = [{"id": i, "source": "mock", "attributes": {}} for i in ids]
        return 200, json.dumps({"results": rows, "next": following}).encode()

    def read(seed, random_sampling=True):
        client = db_client(
            monkeypatch,
            url,
            limit=24,
            source_config={
                "sources": "mock",
                "page_size": 12,
                "random_sampling": random_sampling,
                "seed": seed,
            },
        )
        try:
            return [
                sample.id for sample in iter(lambda: client.get_sample(timeout=5), None)
            ]
        finally:
            client.stop()

    with serve(respond) as url:
        first = read(0)
        assert first == read(0)
        assert first != read(42)
        assert read(42, random_sampling=False) == pages[0] + pages[1]
        assert set(first[:12]) == set(pages[0])
        assert set(first[12:]) == set(pages[1])


def test_webdataset_seed_replays_shard_launch_order(monkeypatch):
    monkeypatch.setenv("DATAGO_MAX_RETRIES", "1")
    requested = []
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w"):
        pass

    def respond(path):
        requested.append(path)
        return 200, archive.getvalue()

    def read(seed):
        requested.clear()
        client = DatagoClient(
            json.dumps(
                {
                    "source_type": "webdataset",
                    "source_config": {
                        "url": url + "/{00..11}.tar",
                        "random_sampling": True,
                        "seed": seed,
                        "concurrent_downloads": 1,
                    },
                    "samples_buffer_size": 2,
                    "limit": 1,
                }
            )
        )
        try:
            assert client.get_sample(timeout=10) is None
            return list(requested)
        finally:
            client.stop()

    with serve(respond) as url:
        first = read(0)
        assert first == read(0)
        assert first != read(42)
        assert sorted(first) == [f"/{i:02}.tar" for i in range(12)]
