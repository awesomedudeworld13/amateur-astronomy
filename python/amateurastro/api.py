"""Local REST API for the JavaFX app.

    python -m amateurastro.api          # http://127.0.0.1:8000  (interactive docs at /docs)

Only listens on 127.0.0.1: nothing outside this PC can reach it.
"""
import math
import sqlite3
from urllib.parse import urlsplit

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from pydantic import BaseModel, Field

from amateurastro import db, ingest, mist, pipeline, risk, transients


STAR_COLS = ("source_id, ra, dec, parallax, distance_pc, pmra, pmdec, radial_velocity, "
             "phot_g_mean_mag, bp_rp, teff, logg, mh, radius, lum, mass, age, evolstage")
# Gaia columns + the ML mass estimate (amateurastro.masses) for stars Gaia has no mass for.
STAR_SELECT = ("SELECT " + ", ".join(f"s.{c.strip()}" for c in STAR_COLS.split(",")) +
               ", e.value AS mass_est, e.lo AS mass_est_lo, e.hi AS mass_est_hi, e.method AS mass_method "
               "FROM stars s LEFT JOIN star_params e "
               "ON e.source_id = s.source_id AND e.param = 'mass' AND e.method = 'ml_photometry'")

app = FastAPI(title="amateurastro")


LOCAL = {"127.0.0.1", "localhost", "::1"}


@app.middleware("http")
async def _local_only(request: Request, call_next):
    """Listening on 127.0.0.1 keeps other computers out, but not web pages open in your own browser:
    - a page on another site can POST here (browsers send those without asking); it always carries an Origin header.
    - "DNS rebinding" points an attacker's domain at 127.0.0.1 so the browser lets their page read the answers;
      those requests carry the attacker's domain as Host.
    The desktop app and Python send no Origin and Host 127.0.0.1; /docs sends Origin http://127.0.0.1:8000."""
    origin = request.headers.get("origin")
    if request.url.hostname not in LOCAL or (origin and urlsplit(origin).hostname not in LOCAL):
        return JSONResponse(status_code=403, content={"detail": "only programs on this computer may use this server"})
    return await call_next(request)


@app.exception_handler(OSError)
def _offline(request: Request, e: OSError):
    """Gaia, SIMBAD or a model download failed (every network error is an OSError). That's the outside world,
    not a bug here: 503 with the reason, so the app can show it instead of a bare "HTTP 500"."""
    return JSONResponse(status_code=503, content={
        "detail": f"An online archive or download isn't answering ({type(e).__name__}: {str(e)[:200]}). "
                  "Try again later."})


def get_con():
    con = db.connect()  # one connection per request: sqlite3 connections aren't shared across threads
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def _star_json(row) -> dict:
    s = dict(row)
    # Cartesian position in pc (equatorial frame, Sun at origin) for the 3D map.
    # Faint Gaia stars can have no or a negative parallax: then there's no usable distance.
    d, ra, dec = s["distance_pc"], math.radians(s["ra"]), math.radians(s["dec"])
    if d is None or d <= 0:
        s["distance_pc"] = s["x"] = s["y"] = s["z"] = None
    else:
        s["x"], s["y"], s["z"] = (d * math.cos(dec) * math.cos(ra), d * math.cos(dec) * math.sin(ra),
                                  d * math.sin(dec))
    s["source_id"] = str(s["source_id"])  # 19 digits: JSON numbers lose precision in JS/Java doubles
    return s


def _state_json(st, init_mass: float) -> dict:
    """init_mass: the star's mass at birth. It decides the names (supergiant, not AGB) and the ending."""
    return {"age_yr": st.age, "mass": st.mass, "logL": st.logL, "logTeff": st.logTeff,
            "logR": st.logR, "teff": 10 ** st.logTeff, "phase": st.phase,
            "phase_name": pipeline.stage(st.phase, init_mass, 10 ** st.logTeff, st.logL), "eep": st.eep,
            "next_phase": st.next_phase, "next_phase_name": pipeline.stage(st.next_phase, init_mass),
            "next_phase_in_yr": st.next_phase_in, "lifetime_yr": st.lifetime, "alive": st.alive,
            "massive": init_mass >= pipeline.MASSIVE, "fate": pipeline.fate(st, init_mass)}


def _run(fn, *args):
    """Engine calls and characterize() raise ValueError for impossible inputs or ones outside the MIST grid:
    that's the caller's mistake (422), not a server crash (500)."""
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _engine_inputs(star: dict) -> tuple[float, float, float, str | None]:
    """(initial mass, [Fe/H], age in yr, note) for a cached Gaia star, or 422 if we can't tell."""
    mass = star["mass"] if star["mass"] is not None else star.get("mass_est")
    if mass is None:
        raise HTTPException(422, "no mass for this star (not in Gaia, and outside the mass model's range: "
                                 "white dwarf or unusual star?)")
    xp_ = {k: e["value"] for k, v in star.get("params", {}).items() for e in v if e["method"] == "xp_mlp"}
    feh = star["mh"] if star["mh"] is not None else xp_.get("mh", 0.0)
    teff = star["teff"] or xp_.get("teff")
    lum = star["lum"]
    if not lum and teff and star["phot_g_mean_mag"] is not None:
        lum = pipeline.luminosity(star["phot_g_mean_mag"], star["distance_pc"], teff)
    if teff and lum:
        # Start from the star's observed spot on the HR diagram, so the simulated path begins at its dot.
        age = _run(pipeline.track_age, mist.engine(), mass, feh, teff, lum)
        if age is not None:
            return mass, feh, age, None
    if star["age"] is not None:
        return mass, feh, star["age"] * 1e9, None
    if mass < 0.9:
        # Stars this light stay on the main sequence longer than the universe's age, so the life
        # stage doesn't depend on the exact age; assume a typical one and say so.
        return mass, feh, pipeline.ASSUMED_AGE_YR, pipeline.ASSUMED_AGE_NOTE
    raise HTTPException(422, "no temperature/luminosity or age for this star")


def _get_star(con, source_id: int) -> dict:
    row = con.execute(f"{STAR_SELECT} WHERE s.source_id = ?", (source_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"star {source_id} not in the local cache")
    s = _star_json(row)
    s["params"] = {}  # every estimate we hold for this star: {param: [{value, lo, hi, method}, ...]}
    for r in con.execute("SELECT param, value, lo, hi, method FROM star_params WHERE source_id = ? "
                         "ORDER BY param, method", (source_id,)):
        s["params"].setdefault(r[0], []).append(dict(zip(("value", "lo", "hi", "method"), r[1:])))
    return s


@app.get("/health")
def health(con=Depends(get_con)):
    n = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("stars", "planets", "objects")}
    return {"ok": True, **n}


@app.get("/stars")
def stars(max_pc: float = Query(100, gt=0), limit: int = Query(5000, gt=0, le=100_000),
          with_params: bool = Query(False, description="only stars with Teff and luminosity (HR diagram)"),
          con=Depends(get_con)):
    where = "s.distance_pc > 0 AND s.distance_pc <= ?" + (
        " AND s.teff IS NOT NULL AND s.lum IS NOT NULL" if with_params else "")
    rows = con.execute(f"{STAR_SELECT} WHERE {where} ORDER BY s.distance_pc LIMIT ?",
                       (max_pc, limit)).fetchall()
    return [_star_json(r) for r in rows]


@app.get("/stars/{source_id}")
def star(source_id: int, con=Depends(get_con)):
    s = _get_star(con, source_id)
    s["planets"] = [dict(r) for r in con.execute(
        "SELECT pl_name, pl_orbsmax, pl_rade, pl_bmasse, pl_orbper, pl_eqt FROM planets "
        "WHERE gaia_dr3_id = ?", (source_id,))]
    names = con.execute("SELECT main_id, otype, sp_type FROM objects WHERE gaia_dr3_id = ?",
                        (source_id,)).fetchone()
    s["simbad"] = dict(names) if names else None
    try:
        mass, feh, age, note = _engine_inputs(s)
        s["state"] = _state_json(_run(mist.engine().state, mass, feh, age), mass)
        s["state_note"] = note
    except HTTPException as e:  # detail page still works, just without an evolutionary state
        s["state"], s["state_note"] = None, e.detail
    return s


@app.get("/stars/{source_id}/simulate")
def simulate_star(source_id: int, span_yr: float = Query(1e6, gt=0, le=1e14),
                  steps: int = Query(100, ge=1, le=5000), con=Depends(get_con)):
    mass, feh, age, _ = _engine_inputs(_get_star(con, source_id))
    return [_state_json(s, mass) for s in _run(mist.engine().evolve, mass, feh, age, span_yr, steps)]


@app.get("/simulate")
def simulate(mass: float = Query(..., gt=0), feh: float = 0.0, age_yr: float = Query(..., ge=0),
             span_yr: float = Query(1e6, gt=0, le=1e14), steps: int = Query(100, ge=1, le=5000)):
    """Any hypothetical star: initial mass (M_sun), [Fe/H], current age."""
    return [_state_json(s, mass) for s in _run(mist.engine().evolve, mass, feh, age_yr, span_yr, steps)]


@app.get("/risk")
def risk_list(limit: int = Query(50, gt=0, le=1000), con=Depends(get_con)):
    """Core-collapse supernova candidates, soonest first (run: python -m amateurastro.risk fetch, update)."""
    con.execute(risk.TABLE)
    rows = con.execute(
        "SELECT r.*, s.distance_pc, s.teff, s.lum, a.ext_id AS hip, o.main_id "
        "FROM risk r JOIN stars s ON s.source_id = r.source_id "
        "LEFT JOIN aliases a ON a.source_id = r.source_id AND a.catalog = 'hip' "
        "LEFT JOIN objects o ON o.gaia_dr3_id = r.source_id "
        "ORDER BY r.time_left_yr LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["source_id"] = str(d["source_id"])
        d["name"] = d.pop("main_id") or (f"HIP {d['hip']}" if d["hip"] else f"Gaia DR3 {d['source_id']}")
        d["phase_name"] = pipeline.stage(d["phase"], d["mass"], d["teff"],
                                         math.log10(d["lum"]) if d["lum"] else None)
        out.append(d)
    return out


@app.get("/transients")
def transients_list(days: float = Query(30, gt=0, le=3650), limit: int = Query(200, gt=0, le=5000),
                    con=Depends(get_con)):
    """Recently classified ZTF transients, newest first (run: python -m amateurastro.transients poll)."""
    import json
    from astropy.time import Time
    con.execute(transients.TABLE)
    rows = con.execute("SELECT * FROM transients WHERE last_mjd >= ? ORDER BY last_mjd DESC LIMIT ?",
                       (Time.now().mjd - days, limit)).fetchall()
    return [{**dict(r), "probs": json.loads(r["probs"]) if r["probs"] else None} for r in rows]


class Observation(BaseModel):
    """Whatever is known about a star; everything optional. xp_coefficients = Gaia XP spectrum (55 BP + 55 RP)."""
    xp_coefficients: list[float] | None = None
    teff: float | None = None
    logg: float | None = None
    mh: float | None = None
    lum: float | None = None
    mass: float | None = None
    phot_g_mean_mag: float | None = None
    bp_rp: float | None = None
    parallax: float | None = None
    distance_pc: float | None = None
    teff_err: float | None = None  # 1-sigma errors, for luminosity and radius error bars
    parallax_error: float | None = None
    phot_g_mean_mag_error: float | None = None
    a_g: float | None = None  # dust dimming in the G band (mag)
    young: bool | None = None  # known to be a newborn star (e.g. in a star-forming region)
    j_m: float | None = None   # 2MASS J; with ks_m and WISE w1mpro..w4mpro the infrared shows a disk
    ks_m: float | None = None
    w1mpro: float | None = None
    w2mpro: float | None = None
    w3mpro: float | None = None
    w4mpro: float | None = None
    sp_type: str | None = Field(None, max_length=20)  # e.g. "G2V": gives a temperature when none is known
    ra: float | None = Field(None, ge=0, lt=360)  # deg: for the constellation
    dec: float | None = Field(None, ge=-90, le=90)


@app.post("/characterize")
def characterize(obs: Observation, span_yr: float = Query(0, ge=0, le=1e14), steps: int = Query(100, ge=1, le=5000)):
    """Any star, even one no catalog has: estimate everything we can, and its future if span_yr > 0."""
    r = _run(pipeline.characterize, obs.model_dump())
    out = {"params": r["params"], "notes": r["notes"], "state": None, "simulation": None}
    if r["state"] is not None:
        st = r["state"]
        m0 = r["params"]["mass"]["value"]
        out["state"] = _state_json(st, m0)
        if span_yr > 0:
            sim = _run(mist.engine().evolve, m0, r["feh"], st.age, span_yr, steps)
            out["simulation"] = [_state_json(x, m0) for x in sim]
    return out


# ---- fetch new data from the archives (slow: tens of seconds) ----

@app.post("/fetch/nearby")
def fetch_nearby(max_pc: float = Query(..., gt=0, le=5000), con=Depends(get_con)):
    """Within 100 pc: every star. Farther: a random ~20k-star sample with temperature + luminosity,
    so the HR diagram fills out (giants, supergiants) without downloading millions of stars."""
    df = ingest.gaia_nearby(max_pc) if max_pc <= 100 else ingest.gaia_hr_sample(max_pc)
    return {"stored": db.upsert(con, "stars", df)}


@app.post("/fetch/cone")
def fetch_cone(ra: float = Query(..., ge=0, lt=360), dec: float = Query(..., ge=-90, le=90),
               radius_deg: float = Query(..., gt=0, le=2), con=Depends(get_con)):
    return {"stored": db.upsert(con, "stars", ingest.gaia_cone(ra, dec, radius_deg))}


@app.post("/fetch/name")
def fetch_name(name: str = Query(..., min_length=1, max_length=100), con=Depends(get_con)):
    """Resolve a name with SIMBAD ('Vega', 'Proxima Cen') and cache its Gaia star."""
    objs = ingest.simbad_lookup([name])
    if objs.empty:
        raise HTTPException(404, f"SIMBAD doesn't know '{name}'")
    db.upsert(con, "objects", objs)
    row = objs.iloc[0]
    obj = {k: row[k] for k in ("name", "main_id", "otype", "sp_type")}
    if pd.isna(row["gaia_dr3_id"]):
        return {"object": obj, "source_id": None, "note": "no Gaia DR3 counterpart (too bright for Gaia?)"}
    gid = int(row["gaia_dr3_id"])
    db.upsert(con, "stars", ingest.gaia_by_id([gid]))
    return {"object": obj, "source_id": str(gid)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
