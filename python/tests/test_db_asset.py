"""db.asset(): first-use downloads, checksums, updates, and refusing bad files."""
import hashlib
import urllib.request
from pathlib import Path

import pytest

from amateurastro import db


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A fake release on disk with one file, "m.txt", registered in db.ASSETS; a pip-install-like home."""
    rel = tmp_path / "releases" / "data-v9"
    rel.mkdir(parents=True)
    (rel / "m.txt").write_text("model")
    monkeypatch.setattr(db, "RELEASES", (tmp_path / "releases").as_uri() + "/")
    monkeypatch.setitem(db.ASSETS, "m.txt", ("data-v9", hashlib.sha256(b"model").hexdigest()))
    monkeypatch.setattr(db, "IN_CHECKOUT", False)
    monkeypatch.setattr(db, "_checked", set())
    monkeypatch.setattr("time.sleep", lambda s: None)
    return rel


def test_downloads_missing_file_once(release, tmp_path):
    target = tmp_path / "home" / "models" / "m.txt"
    assert db.asset(target).read_text() == "model"
    (release / "m.txt").unlink()
    assert db.asset(target).read_text() == "model"   # already there and verified: no second download


def test_outdated_copy_is_replaced(release, tmp_path):
    target = tmp_path / "home" / "m.txt"
    target.parent.mkdir()
    target.write_text("old model from an earlier release")
    assert db.asset(target).read_text() == "model"


def test_tampered_download_is_refused(release, tmp_path):
    (release / "m.txt").write_text("evil")
    target = tmp_path / "home" / "m.txt"
    with pytest.raises(RuntimeError, match="checksum"):
        db.asset(target)
    assert not target.exists() and not target.with_name("m.txt.part").exists()


def test_source_checkout_keeps_your_own_files(release, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "IN_CHECKOUT", True)
    target = tmp_path / "m.txt"
    target.write_text("my retrained model")
    assert db.asset(target).read_text() == "my retrained model"


def test_unknown_files_are_refused(tmp_path):
    with pytest.raises(KeyError):
        db.asset(tmp_path / "../../etc/passwd")


def test_retries_dropped_connection(release, tmp_path, monkeypatch):
    real, calls = urllib.request.urlretrieve, []
    def flaky(url, dest):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.ContentTooShortError("cut off", None)
        return real(url, dest)
    monkeypatch.setattr(urllib.request, "urlretrieve", flaky)
    assert db.asset(tmp_path / "m.txt").read_text() == "model"
    assert len(calls) == 2


def test_gives_up_after_four_tries(release, tmp_path, monkeypatch):
    def down(url, dest):
        raise urllib.error.URLError("no internet")
    monkeypatch.setattr(urllib.request, "urlretrieve", down)
    with pytest.raises(OSError):
        db.asset(tmp_path / "m.txt")


def test_every_listed_asset_has_a_real_checksum():
    for name, (release, digest) in db.ASSETS.items():
        assert release in ("data-v1", "app-v1"), name
        assert len(digest) == 64 and int(digest, 16) >= 0, name
        assert "/" not in name and "\\" not in name and ".." not in name, name


def test_shipped_data_matches_its_checksums():
    """In a checkout with the release files staged, they must match what the package expects."""
    staged = Path(__file__).resolve().parents[2] / "release" / "data-v1"
    if not staged.exists():
        pytest.skip("release files not staged here")
    for f in staged.iterdir():
        if f.name in db.ASSETS:
            assert db.sha256(f) == db.ASSETS[f.name][1], f.name
