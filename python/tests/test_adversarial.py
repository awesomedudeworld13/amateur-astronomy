"""Hostile inputs: every public entry point must either refuse cleanly (TypeError/ValueError)
or return physically sane numbers. Never a crash from deep inside, never NaN or a negative mass."""
import math
import sqlite3

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import amateurastro as amast
from amateurastro import db, describe, ingest, mist, stellar_engine

nasty_floats = st.one_of(st.floats(allow_nan=True, allow_infinity=True),
                         st.sampled_from([0.0, -0.0, -1.0, 1e-300, 1e308, -1e308]))
nasty_things = st.one_of(nasty_floats, st.text(max_size=50), st.booleans(), st.none(),
                         st.lists(st.floats(), max_size=3), st.integers())


# ---- describe.py: pure functions, no network ----

@given(teff=nasty_floats, logg=st.one_of(st.none(), nasty_floats))
def test_spectral_type_never_crashes(teff, logg):
    r = describe.spectral_type(teff, logg)
    assert r is None or (isinstance(r, tuple) and all(isinstance(s, str) for s in r))


@given(sp=nasty_things)
def test_teff_from_type_never_crashes(sp):
    t = describe.teff_from_type(sp)
    assert t is None or (math.isfinite(t) and 2000 < t < 60000)


def test_teff_from_type_huge_string_is_fast():
    assert describe.teff_from_type("G2V" * 1_000_000) == pytest.approx(5772, abs=100)


@given(sp=nasty_things, otype=st.one_of(st.none(), st.text(max_size=20)), young=st.booleans())
def test_emission_never_crashes(sp, otype, young):
    assert isinstance(describe.emission(sp, otype, young), list)


@given(teff=st.floats(min_value=1000, max_value=60000))
def test_color_is_a_hex_code(teff):
    c = describe.color_hex(teff)
    assert len(c) == 7 and c[0] == "#" and int(c[1:], 16) >= 0


@pytest.mark.parametrize("obs", [
    {"phot_g_mean_mag": float("nan"), "ra": float("nan"), "dec": 0},
    {"ra": 1e9, "dec": 999},
    {"ra": "10", "dec": "20"},
    {"sp_type": 123},
    {"sp_type": "   "},
    {"phot_g_mean_mag": True},
])
def test_look_ignores_garbage_obs(obs):
    p = {k: {"value": v, "method": "test"} for k, v in dict(teff=5772, lum=1.0, mass=1.0, radius=1.0).items()}
    out = describe.look(p, obs)
    assert "constellation" not in out and "v_mag" not in out and "catalog_type" not in out


def test_look_survives_zero_radius():
    p = {k: {"value": v, "method": "test"} for k, v in dict(teff=5772, lum=1.0, mass=1.0, radius=0.0).items()}
    describe.look(p, {})  # g = GM/R^2 must not divide by zero


# ---- the C++ engine through pybind11: bad numbers are ValueErrors, never a crash ----

@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(mass=nasty_floats, feh=nasty_floats, age=nasty_floats)
def test_engine_state_refuses_or_is_finite(mass, feh, age):
    try:
        s = mist.engine().state(mass, feh, age)
    except ValueError:
        return
    assert all(math.isfinite(x) for x in (s.age, s.logL, s.logTeff, s.logR, s.lifetime))


@settings(max_examples=100, deadline=None)
@given(steps=st.integers(min_value=-2**31, max_value=2**31 - 1), span=nasty_floats)
def test_engine_evolve_refuses_silly_steps(steps, span):
    try:
        sim = mist.engine().evolve(1.0, 0.0, 4.57e9, span, steps)
    except (ValueError, TypeError):
        return
    assert 2 <= len(sim) <= 1_000_001


@settings(max_examples=200, deadline=None)
@given(logT=nasty_floats, logL=nasty_floats, s1=nasty_floats, s2=nasty_floats)
def test_engine_fit_mass_refuses_or_is_finite(logT, logL, s1, s2):
    try:
        f = mist.engine().fit_mass(0.0, logT, logL, s1, s2)
    except ValueError:
        return
    if f.ok:
        assert f.mass > 0 and math.isfinite(f.mass) and f.mass_lo <= f.mass <= f.mass_hi


def test_engine_bad_types_are_type_errors():
    with pytest.raises(TypeError):
        mist.engine().state("1.0; rm -rf /", 0.0, 1e9)
    with pytest.raises(TypeError):
        mist.engine().state(None, 0.0, 1e9)


def test_engine_missing_dir_is_an_error_not_a_crash(tmp_path):
    with pytest.raises((RuntimeError, ValueError, OSError)):
        stellar_engine.Engine(str(tmp_path / "nope"))


# ---- archive queries: user values reach ADQL only as numbers ----

@pytest.fixture
def captured(monkeypatch):
    seen = []
    monkeypatch.setattr(ingest, "_gaia", lambda where, limit: seen.append(where) or pd.DataFrame())
    return seen


@pytest.mark.parametrize("call", [
    lambda: ingest.gaia_by_id(["1) OR 1=1 --"]),
    lambda: ingest.gaia_by_id(["123; DROP TABLE x"]),
    lambda: ingest.gaia_cone("0, 0, 180)) = 1 OR (1", 0, 1),
    lambda: ingest.gaia_nearby("10 OR 1=1"),
    lambda: ingest.extras("1 OR 1=1"),
])
def test_injection_never_reaches_the_archive(call, captured, monkeypatch):
    monkeypatch.setattr(ingest, "gaia", lambda: pytest.fail("a query was sent"))
    with pytest.raises((ValueError, TypeError)):
        call()
    assert captured == []


def test_ids_are_sent_as_plain_integers(captured):
    ingest.gaia_by_id([4472832130942575872, "5853498713190525696"])
    assert captured == ["g.source_id IN (4472832130942575872,5853498713190525696)"]


# ---- the sqlite cache: values are bound, never pasted into SQL ----

def test_upsert_stores_hostile_text_verbatim():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE objects (name TEXT PRIMARY KEY, otype TEXT)")
    evil = "Vega'); DROP TABLE objects; --"
    db.upsert(con, "objects", pd.DataFrame({"name": [evil], "otype": ["*"]}))
    assert con.execute("SELECT name FROM objects").fetchone()[0] == evil


# ---- star(): the whole chain. Input validation lives in pipeline.characterize ----

def _sane(r):
    for k, v in r["params"].items():
        for f in ("value", "lo", "hi"):
            x = v.get(f)
            if isinstance(x, float):
                assert math.isfinite(x), f"{k}.{f} = {x}"
            if k in ("teff", "lum", "radius", "mass") and isinstance(x, (int, float)):
                assert x > 0, f"{k}.{f} = {x}"
    amast.summary(r)


HOSTILE = {
    "teff=0": dict(teff=0, lum=1),
    "teff=-5": dict(teff=-5, lum=1),
    "teff=1e308": dict(teff=1e308, lum=1),
    "lum=0": dict(teff=5772, lum=0),
    "mass=0": dict(mass=0),
    "mass=nan": dict(teff=5772, lum=1, mass=float("nan")),
    "logg=nan": dict(teff=5772, lum=1, logg=float("nan")),
    "plx=1e-300": dict(teff=5772, magnitude=5, parallax=1e-300),
    "mag=-1e308": dict(teff=5772, magnitude=-1e308, distance=10),
    "dist=-10": dict(teff=5772, magnitude=5, distance=-10),
    "teff=True": dict(teff=True, lum=1),
    "xp short": dict(xp_coefficients=[1.0] * 3),
}


@pytest.mark.parametrize("kw", HOSTILE.values(), ids=HOSTILE.keys())
def test_star_refuses_or_is_sane(kw):
    try:
        r = amast.star(**kw)
    except (TypeError, ValueError) as e:
        assert "math domain" not in str(e) and "broadcast" not in str(e), f"unhelpful message: {e}"
        return
    _sane(r)


@pytest.mark.parametrize("kw", [
    dict(teff=5772, lum=1e300), dict(teff=5772, lum=1, mass=1e6), dict(teff=5772, magnitude=5, parallax=0),
    dict(sp_type="G2V" * 100000), dict(sp_type=123), dict(sp_type="Ｇ２Ｖ"),
    dict(teff=5772, lum=1, ra=float("nan"), dec=0), dict(teff=5772, lum=1, ra=1e9, dec=999),
], ids=["lum=1e300", "mass=1e6", "plx=0", "sp long", "sp int", "sp fullwidth", "ra nan", "ra huge"])
def test_star_already_handles(kw):
    try:
        r = amast.star(**kw)
    except (TypeError, ValueError):
        return
    _sane(r)
