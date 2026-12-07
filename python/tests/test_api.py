import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("astroml.stellar_engine", reason="build cpp/ first")
from astroml import api, db  # noqa: E402

SUNLIKE, NOMASS, BADPLX, ESTONLY = (4000000000000000001, 4000000000000000002, 4000000000000000003,
                                    4000000000000000004)  # Gaia-like ids


@pytest.fixture
def client(tmp_path):
    path = tmp_path / "t.db"
    con = db.connect(path)
    db.upsert(con, "stars", pd.DataFrame([
        dict(source_id=SUNLIKE, ra=10.0, dec=20.0, distance_pc=10.0, teff=5772.0, lum=1.0, mass=1.0, mh=0.0),
        dict(source_id=NOMASS, ra=200.0, dec=-30.0, distance_pc=50.0, teff=3200.0, lum=0.01, mass=None, mh=None),
        dict(source_id=BADPLX, ra=1.0, dec=1.0, distance_pc=-80.0),  # negative parallax
        dict(source_id=ESTONLY, ra=50.0, dec=5.0, distance_pc=3.0),  # red dwarf: only an ML mass, no Teff/age
    ]))
    db.upsert(con, "mass_estimates", pd.DataFrame([
        dict(source_id=ESTONLY, mass=0.2, mass_lo=0.18, mass_hi=0.22, method="ml_photometry")]))
    db.upsert(con, "planets", pd.DataFrame([dict(pl_name="Test b", hostname="T", gaia_dr3_id=SUNLIKE, pl_orbsmax=1.0)]))
    con.close()

    def get_con():
        c = db.connect(path)
        c.row_factory = sqlite3.Row
        yield c
        c.close()

    api.app.dependency_overrides[api.get_con] = get_con
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_stars_list(client):
    stars = client.get("/stars").json()
    assert [s["source_id"] for s in stars] == [str(ESTONLY), str(SUNLIKE), str(NOMASS)]  # strings, nearest first
    assert stars[1]["x"] ** 2 + stars[1]["y"] ** 2 + stars[1]["z"] ** 2 == pytest.approx(100.0)
    assert stars[0]["mass_est"] == 0.2 and stars[1]["mass_est"] is None
    assert len(client.get("/stars", params={"max_pc": 20}).json()) == 2
    bad = client.get(f"/stars/{BADPLX}").json()  # not in the list, but its page still works
    assert bad["distance_pc"] is None and bad["x"] is None


def test_star_detail_has_state_and_planets(client):
    s = client.get(f"/stars/{SUNLIKE}").json()
    assert s["planets"][0]["pl_name"] == "Test b"
    assert s["state"]["phase_name"] == "main sequence"
    assert s["state"]["teff"] == pytest.approx(5772, abs=150)


def test_star_without_mass_still_loads(client):
    s = client.get(f"/stars/{NOMASS}").json()
    assert s["state"] is None and "no mass" in s["state_note"]
    assert client.get(f"/stars/{NOMASS}/simulate").status_code == 422


def test_estimated_mass_gives_state(client):
    s = client.get(f"/stars/{ESTONLY}").json()
    assert s["mass"] is None and s["mass_est_lo"] == 0.18 and s["mass_method"] == "ml_photometry"
    assert s["state"]["phase_name"] == "main sequence" and "assumed 5 Gyr" in s["state_note"]
    assert len(client.get(f"/stars/{ESTONLY}/simulate").json()) == 101


def test_simulate_star_one_myr(client):
    sim = client.get(f"/stars/{SUNLIKE}/simulate").json()
    assert len(sim) == 101
    assert sim[-1]["age_yr"] - sim[0]["age_yr"] == pytest.approx(1e6)
    assert all(p["alive"] for p in sim)


def test_errors(client):
    assert client.get("/stars/123").status_code == 404
    assert client.get("/simulate", params={"mass": 1000, "age_yr": 1e6}).status_code == 422
    assert client.get("/stars", params={"limit": 0}).status_code == 422
    assert client.get("/health").json() == {"ok": True, "stars": 4,"planets": 1, "objects": 0}


@pytest.mark.live
def test_fetch_name_proxima(client):
    r = client.post("/fetch/name", params={"name": "Proxima Cen"}).json()
    assert r["source_id"] == "5853498713190525696"
    assert client.get(f"/stars/{r['source_id']}").status_code == 200
