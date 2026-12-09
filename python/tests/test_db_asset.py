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
