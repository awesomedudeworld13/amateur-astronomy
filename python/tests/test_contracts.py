"""Contracts with the outside world (run nightly by live.yml). Each test pins exactly what our code
reads from one external service, so a renamed column or moved URL fails here, by name, instead of
somewhere deep in a user's star(). See DEPENDENCIES.md for what to do when one breaks."""
import pytest
import requests

from amateurastro import ingest, mist, risk, transients

pytestmark = pytest.mark.live
PROXIMA = 5853498713190525696
BARNARD = 4472832130942575872


def test_gaia_source_columns():
    df = ingest.gaia_by_id([PROXIMA])
    for col in ("source_id", "ra", "dec", "parallax", "distance_pc", "phot_g_mean_mag", "bp_rp",
                "teff", "logg", "mh", "radius", "lum", "mass", "age", "evolstage"):
        assert col in df.columns, col
    assert int(df["source_id"].iloc[0]) == PROXIMA  # 19 digits survive the trip


def test_gaia_extras_columns():
    # the query names every *_gspspec column, the flags string and the 2MASS chain: a rename is an error
    out = ingest.extras(BARNARD)
    assert isinstance(out, dict)


def test_gaia_xp_datalink(monkeypatch):
    from amateurastro import xp
    monkeypatch.setattr(xp.time, "sleep", lambda s: None)  # report an outage now, not after an hour of backoff
    df = xp.xp_continuous([PROXIMA])
    assert len(df) == 1


def test_simbad_fields():
    objs = ingest.simbad_lookup(["Proxima Cen"])
    for col in ("name", "main_id", "otype", "sp_type", "gaia_dr3_id"):
        assert col in objs.columns, col


def test_hipparcos_on_vizier():
    df = risk.hipparcos(row_limit=5, Vmag="<2")  # a few bright stars: tests the columns, not download speed
    assert len(df) == 5 and list(df.columns) == risk.HIP_COLS


def test_mist_tarballs_reachable():
    for tag in ("m1.00", "p0.00", "p0.50"):
        r = requests.head(mist.URL.format(tag=tag), timeout=60, allow_redirects=True)
        assert r.status_code == 200, (tag, r.status_code)


def test_ztf_bts_csv():
    df = transients.bts()
    assert len(df) > 5000 and {"ZTFID", "type", "redshift"} <= set(df.columns)


def test_alerce_detections():
    pytest.importorskip("alerce")
    from alerce.core import Alerce
    objs = Alerce().query_objects(classifier="stamp_classifier", class_name="SN", page_size=1, format="pandas")
    assert {"oid", "meanra", "meandec", "class", "probability"} <= set(objs.columns)
    lc = transients.detections(objs["oid"].iloc[0])
    assert list(lc.columns) == ["oid", "mjd", "fid", "mag", "err"]
