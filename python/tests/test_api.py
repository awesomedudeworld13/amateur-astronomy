import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("amateurastro.stellar_engine", reason="build cpp/ first")
from amateurastro import api, db  # noqa: E402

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
    db.upsert(con, "star_params", pd.DataFrame([
        dict(source_id=ESTONLY, param="mass", value=0.2, lo=0.18, hi=0.22, method="ml_photometry"),
        dict(source_id=ESTONLY, param="mh", value=-0.1, lo=-0.2, hi=0.0, method="xp_mlp")]))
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
    assert s["params"]["mh"] == [{"value": -0.1, "lo": -0.2, "hi": 0.0, "method": "xp_mlp"}]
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


def test_star_count(client):
    response = client.get("/stars/count").json()
    assert "count" in response
    assert response["count"] == 4


def test_planet_count(client):
    response = client.get("/planets/count").json()
    assert "count" in response
    assert response["count"] == 1


def test_object_count(client):
    response = client.get("/objects/count").json()
    assert "count" in response
    assert response["count"] == 0


@pytest.mark.live
def test_fetch_name_proxima(client):
    r = client.post("/fetch/name", params={"name": "Proxima Cen"}).json()
    assert r["source_id"] == "5853498713190525696"
    assert client.get(f"/stars/{r['source_id']}").status_code == 200


def test_old_mass_estimates_table_is_migrated(tmp_path):
    import sqlite3 as sq
    path = tmp_path / "old.db"
    c = sq.connect(path)
    c.execute("CREATE TABLE mass_estimates (source_id INTEGER PRIMARY KEY, mass REAL, mass_lo REAL, mass_hi REAL, "
              "method TEXT, fetched_at TEXT)")
    c.execute("INSERT INTO mass_estimates VALUES (7, 0.3, 0.28, 0.32, 'ml_photometry', '2026-12-07')")
    c.commit(); c.close()
    con = db.connect(path)
    assert con.execute("SELECT param, value, lo, hi FROM star_params").fetchall() == [("mass", 0.3, 0.28, 0.32)]
    assert con.execute("SELECT 1 FROM sqlite_master WHERE name='mass_estimates'").fetchone() is None


def test_characterize_any_star(client):
    # The Sun seen from 10 pc, as if no catalog knew it: temperature + brightness + distance only.
    r = client.post("/characterize", params={"span_yr": 1e6}, json={"teff": 5772, "phot_g_mean_mag": 4.67,
                                                                     "distance_pc": 10}).json()
    assert r["params"]["lum"]["value"] == pytest.approx(1.0, abs=0.05)
    assert r["params"]["radius"]["value"] == pytest.approx(1.0, abs=0.05)
    assert r["params"]["mass"]["value"] == pytest.approx(1.0, abs=0.1) and r["params"]["mass"]["method"].startswith("fit_mass")
    assert r["state"]["phase_name"] == "main sequence" and len(r["simulation"]) == 101
    empty = client.post("/characterize", json={}).json()
    assert empty["state"] is None and empty["notes"]
    assert client.post("/characterize", json={"xp_coefficients": [1.0] * 10}).status_code == 422


def test_xp_teff_fills_in_for_missing_gaia_params(client, monkeypatch):
    # ESTONLY has no Gaia Teff/L; an XP temperature + G + distance gives a luminosity, so locate() is used.
    import amateurastro.api as a
    seen = {}
    real = a.pipeline.luminosity
    monkeypatch.setattr(a.pipeline, "luminosity", lambda *x: seen.setdefault("args", x) and real(*x))
    star = {"mass": None, "mass_est": 0.2, "mh": None, "teff": None, "lum": None, "age": None,
            "phot_g_mean_mag": 11.0, "distance_pc": 3.0, "params": {"teff": [{"value": 3500, "method": "xp_mlp"}]}}
    mass, feh, age, note = a._engine_inputs(star)
    assert seen["args"] == (11.0, 3.0, 3500) and note is None and mass == 0.2


def test_red_dwarf_whole_life_can_be_simulated(client):
    # "until end of life" for a 0.2 M_sun star is ~1e12 yr: must be accepted
    sim = client.get("/simulate", params={"mass": 0.2, "age_yr": 5e9, "span_yr": 1e12, "steps": 10})
    assert sim.status_code == 200 and len(sim.json()) == 11
