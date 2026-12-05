"""The start-up fetch of the plate model: used when present, downloaded and checked when not, never started without."""
import hashlib
import io
import os

import pytest

from velum.fetch_model import ensure

DATA = b"not a real model" * 1000
SHA = hashlib.sha256(DATA).hexdigest()


class Res(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def opener(url, timeout=0):
    return Res(DATA)


def test_a_file_already_there_is_used_and_checked(tmp_path):
    (tmp_path / "plates.onnx").write_bytes(DATA)
    assert "already on disk" in ensure(str(tmp_path), "", "")
    assert "already on disk" in ensure(str(tmp_path), "", SHA)
    with pytest.raises(SystemExit):
        ensure(str(tmp_path), "", "0" * 64)


def test_downloads_checks_and_writes(tmp_path):
    line = ensure(str(tmp_path), "https://example.invalid/plates.onnx?sig=secret", SHA, opener)
    assert "downloaded and checked" in line and "secret" not in line
    assert (tmp_path / "plates.onnx").read_bytes() == DATA
    assert not (tmp_path / "plates.onnx.part").exists()


def test_a_wrong_hash_is_not_used(tmp_path):
    with pytest.raises(SystemExit) as e:
        ensure(str(tmp_path), "https://example.invalid/p", "1" * 64, opener)
    assert "does not match" in str(e.value)
    assert os.listdir(tmp_path) == []


def test_refuses_no_model_plain_http_and_a_missing_hash(tmp_path):
    for url, sha in [("", ""), ("http://example.invalid/p", SHA), ("https://example.invalid/p", "")]:
        with pytest.raises(SystemExit):
            ensure(str(tmp_path), url, sha, opener)


def test_a_failed_download_never_prints_the_address(tmp_path):
    def broken(url, timeout=0):
        raise OSError("https://example.invalid/p?sig=secret refused")

    with pytest.raises(SystemExit) as e:
        ensure(str(tmp_path), "https://example.invalid/p?sig=secret", SHA, broken)
    assert "secret" not in str(e.value)
