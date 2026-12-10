import math

import pytest

pytest.importorskip("amateurastro.stellar_engine", reason="build cpp/ first")
from amateurastro import risk  # noqa: E402


def test_spectral_types():
    assert risk.parse_sptype("M2Ib") == (62.0, True)
    assert risk.parse_sptype("M1Ib + B2.5V") == (61.0, True)  # composite: first star
    assert risk.parse_sptype("B2.5V") == (12.5, False)
    assert risk.parse_sptype("") is None
    assert risk.teff_from("G2V", None) == pytest.approx(5770, abs=50)
    assert risk.teff_from("M2Ib", None) == pytest.approx(3660, abs=50)  # red supergiants are cooler
    assert risk.teff_from(None, 0.65) == pytest.approx(5800, abs=200)  # B-V fallback
    assert risk.teff_from("C5II", 2.6) is None  # carbon star: too red for the B-V formula (gave 2.8e9 Lsun)
    assert risk.bc_v(5772) == pytest.approx(-0.08, abs=0.05)


def test_red_supergiant_is_a_progenitor_and_sun_is_not():
    rsg = risk.score(3660, 47_000)  # Betelgeuse-like
    assert rsg["mass"] > 10 and rsg["phase"] >= 2 and rsg["life_used"] > 0.85
    assert rsg["time_left_lo"] <= rsg["time_left_yr"] <= rsg["time_left_hi"] < 3e6
    assert risk.score(5772, 1.0) is None


def test_risk_endpoint(tmp_path, monkeypatch):
    import sqlite3

    import pandas as pd
    from fastapi.testclient import TestClient

    from amateurastro import api, db
    path = tmp_path / "r.db"
    con = db.connect(path)
    db.upsert(con, "stars", pd.DataFrame([dict(source_id=-27989, ra=88.8, dec=7.4, distance_pc=131.0,
                                               teff=3660.0, lum=47_000.0)]))
    db.upsert(con, "aliases", pd.DataFrame([dict(source_id=-27989, catalog="hip", ext_id="27989")]))
    def no_simbad(names):  # offline test: SIMBAD "down", so the list falls back to HIP numbers
        raise ConnectionError("offline")
    monkeypatch.setattr(risk.ingest, "simbad_lookup", no_simbad)
    risk.update(con)

    def get_con():
        c = db.connect(path)
        c.row_factory = sqlite3.Row
        yield c
        c.close()

    api.app.dependency_overrides[api.get_con] = get_con
    try:
        client = TestClient(api.app, base_url="http://127.0.0.1")
        r = client.get("/risk").json()
        s = client.get("/stars/-27989").json()  # a negative (non-Gaia) id works on the star page too
    finally:
        api.app.dependency_overrides.clear()
    assert r[0]["name"] == "HIP 27989" and r[0]["source_id"] == "-27989" and math.isfinite(r[0]["time_left_yr"])
    assert s["source_id"] == "-27989" and s["teff"] == 3660.0
