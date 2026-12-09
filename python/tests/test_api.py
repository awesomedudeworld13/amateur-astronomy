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
    yield TestClient(api.app, base_url="http://127.0.0.1")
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


@pytest.mark.live
def test_fetch_name_proxima(client):
    r = client.post("/fetch/name", params={"name": "Proxima Cen"}).json()
    assert r["source_id"] == "5853498713190525696"
    assert client.get(f"/stars/{r['source_id']}").status_code == 200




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


def test_impossible_inputs_get_422_not_500(client):
    r = client.post("/characterize", json={"teff": -5, "lum": 1})
    assert r.status_code == 422 and "teff" in r.json()["detail"]
    r = client.post("/characterize", content='{"teff": NaN, "lum": 1}', headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_red_dwarf_page_age_is_not_older_than_the_universe():
    # locate() puts a 0.2 M_sun star at ~140 Gyr: red dwarfs barely move on the HR diagram, so it can't date them
    star = {"mass": 0.2, "mass_est": None, "mh": 0.0, "teff": 3200.0, "lum": 0.006, "age": None,
            "phot_g_mean_mag": None, "distance_pc": 10.0, "params": {}}
    mass, feh, age, note = api._engine_inputs(star)
    assert age <= 13.8e9 and note


def test_api_takes_every_library_input(client):
    from amateurastro import pipeline
    assert set(pipeline.INPUTS) <= set(api.Observation.model_fields)
    r = client.post("/characterize", json={"sp_type": "G2V"}).json()
    assert r["params"]["teff"]["method"].startswith("spectral type")


def test_archive_outage_is_503_with_a_reason(client, monkeypatch):
    import requests

    def gaia_down(*a):
        raise requests.HTTPError("500 Server Error: Internal Server Error")
    def simbad_down(names):
        raise ConnectionError("all SIMBAD servers failed: timed out")
    monkeypatch.setattr(api.ingest, "gaia_nearby", gaia_down)
    monkeypatch.setattr(api.ingest, "simbad_lookup", simbad_down)
    r = client.post("/fetch/nearby", params={"max_pc": 10})
    assert r.status_code == 503 and "500 Server Error" in r.json()["detail"]
    r = client.post("/fetch/name", params={"name": "Vega"})
    assert r.status_code == 503 and "SIMBAD" in r.json()["detail"]


def test_only_this_computer_may_call(client):
    # DNS rebinding: an attacker's domain pointed at 127.0.0.1 arrives with their Host header
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 403
    # a web page on another site posting to us: browsers always send its Origin
    assert client.post("/fetch/nearby", params={"max_pc": 10},
                       headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/health", headers={"origin": "http://127.0.0.1:8000"}).status_code == 200  # /docs page
    assert client.get("/health", headers={"host": "localhost:8000"}).status_code == 200
