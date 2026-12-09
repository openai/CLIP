import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from clip.clip import _download


@contextlib.contextmanager
def serve_bytes(payload, framing, expected_hash=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        requests = 0

        def do_GET(self):
            type(self).requests += 1
            self.send_response(200)
            if framing == "length":
                self.send_header("Content-Length", str(len(payload)))
            elif framing == "chunked":
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if framing == "chunked":
                for start in range(0, len(payload), 4096):
                    chunk = payload[start : start + 4096]
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    expected_hash = expected_hash or hashlib.sha256(payload).hexdigest()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/{expected_hash}/toy.bin", Handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("framing", ["length", "close", "chunked"])
@pytest.mark.parametrize(
    "payload", [b"", b"toy download fixture\n" * 700], ids=["empty", "multiple-reads"]
)
def test_download_response_framing(tmp_path, framing, payload):
    with serve_bytes(payload, framing) as (url, handler):
        target = Path(_download(url, str(tmp_path)))
        assert target.read_bytes() == payload
        assert handler.requests == 1

        # A verified download is reused even when its original response had no length.
        assert Path(_download(url, str(tmp_path))) == target
        assert handler.requests == 1


@pytest.mark.parametrize("framing", ["length", "close", "chunked"])
def test_download_still_checks_hash_without_content_length(tmp_path, framing):
    expected_hash = hashlib.sha256(b"expected content").hexdigest()
    with serve_bytes(b"corrupt content", framing, expected_hash) as (url, handler):
        with pytest.raises(RuntimeError, match="SHA256 checksum"):
            _download(url, str(tmp_path))
        assert handler.requests == 1


def test_download_replaces_corrupt_cache(tmp_path):
    payload = b"valid replacement"
    (tmp_path / "toy.bin").write_bytes(b"corrupt cached content")
    with serve_bytes(payload, "length") as (url, handler):
        with pytest.warns(UserWarning, match="re-downloading"):
            target = Path(_download(url, str(tmp_path)))
        assert target.read_bytes() == payload
        assert handler.requests == 1
