"""Protostar classes from infrared light, and ages from the C++ engine.

    python -m astroml.protostars   # fetch Gaia young-star candidates within 500 pc, classify, store

A newborn star sits inside a disk and envelope of warm dust, which glows in the infrared. How the
glow changes from 2 to 22 microns (the "spectral index", alpha) shows how much dust is left:

    I     alpha >= 0.3    still buried in its infalling envelope (youngest seen here)
    flat  -0.3 to 0.3     in between
    II    -1.6 to -0.3    star with a planet-forming disk
    III   below -1.6      disk mostly gone: looks like a bare star

Limits (Greene et al. 1994): Class 0 objects, younger than Class I, are too buried to see at these
wavelengths. Dust in front of a star also reddens it, which can make it look younger than it is.

Ages: a young star is still shrinking, so it fades as it ages. Comparing its temperature and
brightness with the engine's pre-main-sequence tracks gives a mass and an age. Treat them as rough:
Gaia's temperatures for young stars are shaky, and an unseen companion makes a star look younger.
No age is given near the main sequence (a star there could be any age) or far from every track.

NOT YET VALIDATED (checked 2026-12-07): median ages are 6 Myr in Taurus and 5 Myr in the Orion
Nebula (usually quoted as 1-3) and 6 Myr in Upper Scorpius (5-10). They don't tell young regions
from older ones, so don't present them as real ages.
"""
import functools
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from astroml import db, mist

# column -> (wavelength in microns, flux of a magnitude-0 source in Jy): 2MASS Ks and the four WISE bands
BANDS = {"ks_m": (2.159, 666.7), "w1mpro": (3.353, 309.54), "w2mpro": (4.603, 171.79),
         "w3mpro": (11.561, 31.674), "w4mpro": (22.088, 8.363)}

TABLE = """CREATE TABLE IF NOT EXISTS protostars (
    source_id INTEGER PRIMARY KEY,          -- Gaia DR3
    ra REAL, dec REAL, distance_pc REAL,
    alpha REAL, yso_class TEXT, n_bands INTEGER,
    teff REAL, lum REAL,                    -- K, L_sun (Gaia GSP-Phot)
    mass REAL,                              -- M_sun
    age_myr REAL, age_lo_myr REAL, age_hi_myr REAL,  -- median and 16th-84th percentile
    fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
)"""


def spectral_index(mags: dict) -> tuple[float, int] | None:
    """(alpha, bands used) from {column: magnitude}; missing or NaN bands are skipped.
    None unless there are 3+ bands including one past 10 microns."""
    used = [(BANDS[k], m) for k, m in mags.items() if m is not None and np.isfinite(m)]
    if len(used) < 3 or max(wave for (wave, _), _ in used) < 10:
        return None
    x = [np.log10(wave) for (wave, _), _ in used]
    # log10(wavelength * F_wavelength), up to a constant that doesn't change the slope
    y = [np.log10(zero) - 0.4 * m - np.log10(wave) for (wave, zero), m in used]
    return float(np.polyfit(x, y, 1)[0]), len(used)


def classify(alpha: float) -> str:
    return "I" if alpha >= 0.3 else "flat" if alpha >= -0.3 else "II" if alpha >= -1.6 else "III"


ERR = 0.1  # how far a star may sit from a track, in (10*log10 Teff, log10 L): ~2% in Teff, 25% in L


def _xy(log_teff, log_lum):
    return np.column_stack([10 * np.asarray(log_teff), log_lum])  # x10 as in the C++ engine


@functools.cache
def _pms_grid():
    """Sample the engine's pre-main-sequence tracks (solar metals, 0.1-7 M_sun, from 0.5 Myr)."""
    eng = mist.engine()
    points, zams = [], []
    for mass in np.geomspace(0.1, 7, 100):
        start = eng.state(mass, 0.0, 5e5)
        if start.phase != -1:  # heavy stars are already on the main sequence this early
            continue
        end = 5e5 + start.next_phase_in  # age at which it reaches the main sequence
        # ages spaced evenly in log, so young ages are sampled finely
        for st in (eng.state(mass, 0.0, age) for age in np.geomspace(5e5, end, 150)):
            points.append((st.logTeff, st.logL, mass, st.age / 1e6))
        zams.append((st.logTeff, st.logL))
    points, zams = np.array(points), np.array(zams)
    return points, cKDTree(_xy(points[:, 0], points[:, 1])), cKDTree(_xy(zams[:, 0], zams[:, 1]))


def age_estimate(teff: float, lum: float) -> tuple[float, float, float, float] | None:
    """(mass, age, age_lo, age_hi), ages in Myr, from Teff in K and luminosity in L_sun."""
    if not (teff > 0 and lum > 0):  # also catches NaN
        return None
    points, tree, zams = _pms_grid()
    here = _xy([np.log10(teff)], [np.log10(lum)])[0]
    near = tree.query_ball_point(here, ERR)
    if not near or zams.query(here)[0] < ERR:
        return None
    mass = float(np.median(points[near, 2]))
    lo, mid, hi = (float(v) for v in np.percentile(points[near, 3], [16, 50, 84]))
    return mass, mid, lo, hi


def good_mags(row) -> dict:
    """Drop WISE bands that are non-detections or artefacts (and Ks unless 2MASS rates it A or B).
    ph_qual has one letter per band; cc_flags is '0' where the band is clean."""
    mags = {}
    if str(row["ks_qual"])[2:3] in ("A", "B"):  # 2MASS letters are J, H, Ks
        mags["ks_m"] = row["ks_m"]
    for i, band in enumerate(("w1mpro", "w2mpro", "w3mpro", "w4mpro")):
        if str(row["ph_qual"])[i:i + 1] in ("A", "B") and str(row["cc_flags"])[i:i + 1] == "0":
            mags[band] = row[band]
    return mags


def fetch(max_pc: float = 500) -> pd.DataFrame:
    """_fetch_slice() over distance slices: the whole sample at once makes the archive return HTTP 500."""
    far = 1000.0 / max_pc  # parallax in mas = 1000 / distance in pc
    edges = [far] + [e for e in (2.4, 2.8, 4, 7) if e > far] + [1e6]
    parts = []
    for lo, hi in zip(edges, edges[1:]):
        parts.append(_fetch_slice(lo, hi))
        print(f"parallax {lo:g}-{hi:g} mas: {len(parts[-1])} stars", flush=True)
    return pd.concat(parts, ignore_index=True)


def _fetch_slice(lo: float, hi: float) -> pd.DataFrame:
    """Stars Gaia's variability classifier calls young (YSO), with their 2MASS and WISE magnitudes."""
    # One query with all the joins also gets HTTP 500, so ask three times and merge here.
    base = f"""FROM gaiadr3.vari_classifier_result AS v
        JOIN gaiadr3.gaia_source AS g ON g.source_id = v.source_id"""
    where = f"""WHERE v.best_class_name = 'YSO' AND g.parallax > {lo} AND g.parallax <= {hi}
        AND g.parallax_over_error > 10"""
    wise = _query(f"""SELECT g.source_id, g.ra, g.dec, g.parallax,
            w.w1mpro, w.w2mpro, w.w3mpro, w.w4mpro, w.ph_qual, w.cc_flags {base}
        JOIN gaiadr3.allwise_best_neighbour AS a ON a.source_id = g.source_id
        JOIN gaiadr1.allwise_original_valid AS w ON w.allwise_oid = a.allwise_oid {where}""")
    tmass = _query(f"""SELECT g.source_id, t.ks_m, t.ph_qual AS ks_qual {base}
        JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS x ON x.source_id = g.source_id
        JOIN gaiadr3.tmass_psc_xsc_join AS j ON j.clean_tmass_psc_xsc_oid = x.clean_tmass_psc_xsc_oid
        JOIN gaiadr1.tmass_original_valid AS t ON t.designation = j.original_psc_source_id {where}""")
    params = _query(f"""SELECT g.source_id, p.teff_gspphot AS teff, p.radius_gspphot AS radius {base}
        JOIN gaiadr3.astrophysical_parameters AS p ON p.source_id = g.source_id {where}""")
    params["lum"] = params["radius"] ** 2 * (params["teff"] / 5772) ** 4  # Stefan-Boltzmann, in Sun units
    return wise.merge(tmass, on="source_id", how="left").merge(params, on="source_id", how="left")


def _query(q: str) -> pd.DataFrame:
    from astroquery.gaia import Gaia
    for attempt in range(8):  # the archive often answers HTTP 500
        try:
            return Gaia.launch_job_async(q).get_results().to_pandas()
        except Exception:
            if attempt == 7:
                raise
            print("Gaia archive error, retrying...", flush=True)
            time.sleep(20)


def classify_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, r in df.iterrows():
        result = spectral_index(good_mags(r))
        if not result:
            continue
        alpha, n = result
        teff, lum = float(r.get("teff", np.nan)), float(r.get("lum", np.nan))
        mass, age, lo, hi = age_estimate(teff, lum) or (None,) * 4
        rows.append((int(df.at[i, "source_id"]), float(r["ra"]), float(r["dec"]),  # .at keeps all 19 digits
                     1000.0 / float(r["parallax"]), alpha, classify(alpha), n, teff, lum, mass, age, lo, hi))
    return pd.DataFrame(rows, columns=["source_id", "ra", "dec", "distance_pc", "alpha", "yso_class",
                                       "n_bands", "teff", "lum", "mass", "age_myr", "age_lo_myr", "age_hi_myr"])


if __name__ == "__main__":
    found = fetch()
    result = classify_all(found)
    con = db.connect()
    con.execute("DROP TABLE IF EXISTS protostars")  # rebuilt from scratch on every run
    con.execute(TABLE)
    db.upsert(con, "protostars", result)
    print(f"{len(found)} young-star candidates, {len(result)} with enough infrared data to classify:")
    summary = result.groupby("yso_class").agg(stars=("source_id", "size"), with_age=("age_myr", "count"),
                                              median_age_myr=("age_myr", "median"))
    print(summary.reindex(["I", "flat", "II", "III"]).round(1).to_string())
