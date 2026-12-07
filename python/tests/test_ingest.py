import numpy as np
import pandas as pd
import pytest

from astroml import db, ingest

PROXIMA = 5853498713190525696


def test_upsert_roundtrip(tmp_path):
    con = db.connect(tmp_path / "t.db")
    df = pd.DataFrame({"source_id": np.array([1, 2], dtype="int64"),
                       "teff": np.array([5772.0, np.nan], dtype="float32"),
                       "evolstage": pd.array([360, pd.NA], dtype="Int64")})
    assert db.upsert(con, "stars", df) == 2
    assert db.upsert(con, "stars", df) == 2  # replace, not duplicate
    rows = con.execute("SELECT source_id, teff, evolstage FROM stars ORDER BY source_id").fetchall()
    assert rows == [(1, 5772.0, 360), (2, None, None)]


@pytest.mark.live
def test_simbad_then_gaia(tmp_path):
    objs = ingest.simbad_lookup(["Proxima Cen"])
    assert objs.loc[0, "gaia_dr3_id"] == PROXIMA
    stars = ingest.gaia_by_id([PROXIMA])
    assert stars.loc[0, "distance_pc"] == pytest.approx(1.30, abs=0.01)
    assert db.upsert(db.connect(tmp_path / "t.db"), "stars", stars) == 1


@pytest.mark.live
def test_gaia_cone_finds_proxima():
    stars = ingest.gaia_cone(217.392, -62.676, 0.02)
    assert PROXIMA in stars["source_id"].tolist()


@pytest.mark.live
def test_exoplanets(tmp_path):
    df = ingest.exoplanets()
    assert len(df) > 5000
    assert df["gaia_dr3_id"].notna().sum() > 3000
    assert db.upsert(db.connect(tmp_path / "t.db"), "planets", df) == len(df)
