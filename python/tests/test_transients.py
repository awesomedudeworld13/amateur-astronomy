import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from amateurastro import transients as t


def _lc(rise=15, decline=0.05, g_minus_r=0.0, days=80):
    """A toy supernova: linear rise to peak mag 18, then linear decline; g and r every 2 days."""
    rows = []
    for d in np.arange(0, days, 2.0):
        m = 18 + (rise - d) * 0.1 if d < rise else 18 + (d - rise) * decline
        rows += [(d + 60000, 1, m + g_minus_r, 0.05), (d + 60000.5, 2, m, 0.05)]
    return pd.DataFrame(rows, columns=["mjd", "fid", "mag", "err"])


def test_groups():
    assert [t.group(x) for x in ("SN Ia-91T", "SN IIb", "SN Ic-BL", "SLSN-II", "TDE", "-")] == \
        ["Ia", "II", "Ibc", "SLSN", "other", None]


def test_features_and_cutoff():
    f = t.features(_lc())
    assert f["rise_time_g"] == pytest.approx(15, abs=1) and f["decline_rate_r"] == pytest.approx(0.05, abs=0.01)
    assert f["g_r_at_peak"] == pytest.approx(0.0, abs=0.01)
    early = t.features(_lc(), cut_days=10)
    assert early["span"] <= 10 and np.isnan(early.get("decline_rate_g", np.nan))  # still rising: no decline yet


def test_classify_and_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")  # transients is an optional extra: pip install amateurastro[transients]
    import lightgbm as lgb
    from fastapi.testclient import TestClient

    from amateurastro import api, db
    # tiny model: fast decliners are "Ia", slow ones "II"
    rows = [t.features(_lc(decline=d)) for d in [0.05] * 30 + [0.005] * 30]
    m = lgb.LGBMClassifier(n_estimators=20, min_child_samples=5, verbose=-1)
    m.fit(t._matrix(rows), [0] * 30 + [1] * 30)
    monkeypatch.setattr(t, "MODEL", tmp_path / "m.txt")
    m.booster_.save_model(str(t.MODEL))
    res = t.classify({"fast": _lc(decline=0.05), "slow": _lc(decline=0.005)})
    assert list(res["cls"]) == ["Ia", "II"] and abs(sum(json.loads(res["probs"][0]).values()) - 1) < 0.01

    path = tmp_path / "t.db"
    con = db.connect(path)
    con.execute(t.TABLE)
    from astropy.time import Time
    db.upsert(con, "transients", res.assign(last_mjd=Time.now().mjd - 1, n_det=80, peak_mag=18.0))

    def get_con():
        c = db.connect(path)
        c.row_factory = sqlite3.Row
        yield c
        c.close()

    api.app.dependency_overrides[api.get_con] = get_con
    try:
        r = TestClient(api.app, base_url="http://127.0.0.1").get("/transients").json()
    finally:
        api.app.dependency_overrides.clear()
    assert {x["oid"] for x in r} == {"fast", "slow"} and isinstance(r[0]["probs"], dict)
