import gc
import hashlib
import warnings
from pathlib import Path

from clip.clip import _download


def _unclosed_file_warnings(recorded, path):
    return [
        str(w.message)
        for w in recorded
        if issubclass(w.category, ResourceWarning) and path.name in str(w.message)
    ]


def test_download_closes_cached_file(tmp_path):
    payload = b"toy cached model"
    cached = tmp_path / "toy.bin"
    cached.write_bytes(payload)
    url = f"https://example.invalid/{hashlib.sha256(payload).hexdigest()}/toy.bin"

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        # the checksum matches, so the cached file is returned without any network access
        assert _download(url, str(tmp_path)) == str(cached)
        gc.collect()

    assert _unclosed_file_warnings(recorded, cached) == []


def test_download_closes_downloaded_file(tmp_path):
    payload = b"toy downloaded model"
    source = tmp_path / "source" / hashlib.sha256(payload).hexdigest() / "toy.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(payload)
    root = tmp_path / "cache"

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        # a file:// URL exercises the download and verification path offline
        target = Path(_download(source.as_uri(), str(root)))
        gc.collect()

    assert target.read_bytes() == payload
    assert _unclosed_file_warnings(recorded, target) == []
