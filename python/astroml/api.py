"""Local REST API for the JavaFX app.

    python -m astroml.api          # http://127.0.0.1:8000  (interactive docs at /docs)

Only listens on 127.0.0.1: nothing outside this PC can reach it.
"""
import math
import sqlite3

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query

from astroml import db, ingest, mist

PHASES = {-1: "pre-main sequence", 0: "main sequence", 2: "red giant branch",
          3: "core helium burning", 4: "early AGB", 5: "thermally pulsing AGB",
          6: "post-AGB", 9: "Wolf-Rayet", -99: "end of track"}

STAR_COLS = ("source_id, ra, dec, parallax, distance_pc, pmra, pmdec, radial_velocity, "
             "phot_g_mean_mag, bp_rp, teff, logg, mh, radius, lum, mass, age, evolstage")
# Gaia columns + the ML mass estimate (astroml.masses) for stars Gaia has no mass for.
STAR_SELECT = ("SELECT " + ", ".join(f"s.{c.strip()}" for c in STAR_COLS.split(",")) +
               ", e.mass AS mass_est, e.mass_lo AS mass_est_lo, e.mass_hi AS mass_est_hi, "
               "e.method AS mass_method FROM stars s LEFT JOIN mass_estimates e ON e.source_id = s.source_id")
ASSUMED_AGE_YR = 5e9  # typical Milky Way disk star, used only when a low-mass star's age is unknown

app = FastAPI(title="astro-ml-lab")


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


def _state_json(st) -> dict:
    return {"age_yr": st.age, "mass": st.mass, "logL": st.logL, "logTeff": st.logTeff,
            "logR": st.logR, "teff": 10 ** st.logTeff, "phase": st.phase,
            "phase_name": PHASES.get(st.phase, str(st.phase)), "eep": st.eep,
            "next_phase": st.next_phase, "next_phase_name": PHASES.get(st.next_phase, str(st.next_phase)),
            "next_phase_in_yr": st.next_phase_in, "lifetime_yr": st.lifetime, "alive": st.alive}


def _run(fn, *args):
    """Engine calls raise ValueError for inputs outside the MIST grid -> 422, not a 500."""
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(422, str(e))


def _engine_inputs(star: dict) -> tuple[float, float, float, str | None]:
    """(initial mass, [Fe/H], age in yr, note) for a cached Gaia star, or 422 if we can't tell."""
    mass = star["mass"] if star["mass"] is not None else star.get("mass_est")
    if mass is None:
        raise HTTPException(422, "no mass for this star (not in Gaia, and outside the mass model's range: "
                                 "white dwarf or unusual star?)")
    feh = star["mh"] if star["mh"] is not None else 0.0
    if star["teff"] and star["lum"]:
        # Start from the star's observed spot on the HR diagram, so the simulated path begins at its dot.
        st = _run(mist.engine().locate, mass, feh, math.log10(star["teff"]), math.log10(star["lum"]))
        return mass, feh, st.age, None
    if star["age"] is not None:
        return mass, feh, star["age"] * 1e9, None
    if mass < 0.9:
        # Stars this light stay on the main sequence longer than the universe's age, so the life
        # stage doesn't depend on the exact age; assume a typical one and say so.
        return mass, feh, ASSUMED_AGE_YR, "Age unknown; assumed 5 Gyr (doesn't change the life stage of a star this light)."
    raise HTTPException(422, "no temperature/luminosity or age for this star")


def _get_star(con, source_id: int) -> dict:
    row = con.execute(f"{STAR_SELECT} WHERE s.source_id = ?", (source_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"star {source_id} not in the local cache")
    return _star_json(row)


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
        s["state"] = _state_json(_run(mist.engine().state, mass, feh, age))
        s["state_note"] = note
    except HTTPException as e:  # detail page still works, just without an evolutionary state
        s["state"], s["state_note"] = None, e.detail
    return s


@app.get("/stars/{source_id}/simulate")
def simulate_star(source_id: int, span_yr: float = Query(1e6, gt=0, le=1e10),
                  steps: int = Query(100, ge=1, le=5000), con=Depends(get_con)):
    mass, feh, age, _ = _engine_inputs(_get_star(con, source_id))
    return [_state_json(s) for s in _run(mist.engine().evolve, mass, feh, age, span_yr, steps)]


@app.get("/simulate")
def simulate(mass: float = Query(..., gt=0), feh: float = 0.0, age_yr: float = Query(..., ge=0),
             span_yr: float = Query(1e6, gt=0, le=1e10), steps: int = Query(100, ge=1, le=5000)):
    """Any hypothetical star: initial mass (M_sun), [Fe/H], current age."""
    return [_state_json(s) for s in _run(mist.engine().evolve, mass, feh, age_yr, span_yr, steps)]


# ---- fetch new data from the archives (slow: tens of seconds) ----

@app.post("/fetch/nearby")
def fetch_nearby(max_pc: float = Query(..., gt=0, le=100), con=Depends(get_con)):
    return {"stored": db.upsert(con, "stars", ingest.gaia_nearby(max_pc))}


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
