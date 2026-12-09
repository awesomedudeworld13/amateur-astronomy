import numpy as np
import pandas as pd
import pytest

from amateurastro import db, ingest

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

    # numpy scalars hidden in object columns must become numbers, not BLOBs
    odd = pd.DataFrame({"source_id": [3], "teff": pd.Series([np.float32(4000.0)], dtype=object),
                        "evolstage": pd.Series([np.int16(200)], dtype=object)})
    db.upsert(con, "stars", odd)
    assert con.execute("SELECT typeof(teff), typeof(evolstage) FROM stars WHERE source_id=3").fetchone() \
        == ("real", "integer")
    with pytest.raises(TypeError):
        db.upsert(con, "stars", pd.DataFrame({"source_id": [4], "teff": [object()]}))


@pytest.mark.live
def test_simbad_then_gaia(tmp_path):
    # Betelgeuse has no Gaia DR3 id (too bright): that None must not turn the ids into floats
    objs = ingest.simbad_lookup(["Betelgeuse", "Proxima Cen"]).set_index("name")
    assert pd.isna(objs.loc["Betelgeuse", "gaia_dr3_id"])
    assert objs.loc["Proxima Cen", "gaia_dr3_id"] == PROXIMA
    stars = ingest.gaia_by_id(objs["gaia_dr3_id"].dropna().tolist())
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
    assert df.set_index("pl_name").loc["Proxima Cen b", "gaia_dr3_id"] == PROXIMA
    con = db.connect(tmp_path / "t.db")
    assert db.upsert(con, "planets", df) == len(df)
    assert con.execute("SELECT COUNT(*) FROM planets WHERE typeof(pl_rade) = 'blob'").fetchone()[0] == 0


def test_hr_sample_widens_random_cut_until_enough_stars(monkeypatch):
    from amateurastro import ingest
    cuts = []

    def fake(where, limit):  # pretend 1 in 1000 sources qualifies
        cut = float(where.split("random_index < ")[1].split()[0])
        cuts.append(cut)
        return pd.DataFrame({"source_id": range(min(limit, int(cut / 1000)))})

    monkeypatch.setattr(ingest, "_gaia", fake)
    df = ingest.gaia_hr_sample(2000, n=20_000)
    assert len(df) >= 10_000 and cuts[0] == 2e6 and len(cuts) == 2
