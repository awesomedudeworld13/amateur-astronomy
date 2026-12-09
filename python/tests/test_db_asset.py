from pathlib import Path

def test_asset_downloads_missing_file_once(tmp_path, monkeypatch):
    from amateurastro import db
    release = tmp_path / "release"
    release.mkdir()
    (release / "m.txt").write_text("model")
    monkeypatch.setattr(db, "ASSETS_URL", release.as_uri() + "/")
    target = tmp_path / "home" / "models" / "m.txt"
    assert db.asset(target).read_text() == "model"   # downloaded
    (release / "m.txt").unlink()
    assert db.asset(target).read_text() == "model"   # already there: no second download


def test_asset_retries_dropped_connection(tmp_path, monkeypatch):
    import urllib.request
    from amateurastro import db
    calls = []
    def flaky(url, dest):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.ContentTooShortError("cut off", None)
        Path(dest).write_text("model")
    monkeypatch.setattr(urllib.request, "urlretrieve", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert db.asset(tmp_path / "m.txt").read_text() == "model"
    assert len(calls) == 2
