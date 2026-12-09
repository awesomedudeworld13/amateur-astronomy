"""Protostar classes from infrared light, and ages from the C++ engine.

    python -m amateurastro.protostars   # fetch Gaia young-star candidates within 500 pc, classify, store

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
an unseen companion makes a star look younger. No age is given near the main sequence (a star
there could be any age) or far from every track.

Temperature and brightness come from Gaia's BP-RP color and 2MASS J, NOT from Gaia's own GSP-Phot
fit: GSP-Phot reads dusty, accreting young M stars as hot stars behind dust (Teff ~1400 K too hot,
L 2.5x too bright, checked against Herczeg & Hillenbrand 2014 spectra), which made every region look
~6 Myr old. J is used for brightness because it is the band least affected by the disk.

Checked 2026-12-08 (median ages, Myr): rho Oph 1.8, Cha I 1.7, Taurus 2.5, Orion Nebula 2.7, Lupus 3.7,
Upper Sco 3.5, Upper Cen-Lupus 6.4, Lower Cen-Crux 6.6. The order is right (young clouds youngest).
Older groups come out ~2x too young (literature: Upper Sco 5-10, UCL/LCC ~15): a known effect of
non-magnetic tracks like MIST for low-mass stars (median 0.2 M_sun here; Feiden 2016). Use ages to
rank stars by youth; treat ages above ~3 Myr as lower limits.
"""
import functools
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from amateurastro import db, mist

# column -> (wavelength in microns, flux of a magnitude-0 source in Jy): 2MASS Ks and the four WISE bands
BANDS = {"ks_m": (2.159, 666.7), "w1mpro": (3.353, 309.54), "w2mpro": (4.603, 171.79),
         "w3mpro": (11.561, 31.674), "w4mpro": (22.088, 8.363)}

TABLE = """CREATE TABLE IF NOT EXISTS protostars (
    source_id INTEGER PRIMARY KEY,          -- Gaia DR3
    ra REAL, dec REAL, distance_pc REAL,
    alpha REAL, yso_class TEXT, n_bands INTEGER,
    teff REAL, lum REAL,                    -- K, L_sun (from BP-RP and J: see teff_lum)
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


# Temperature from BP-RP: Mamajek's dwarf table, K0V-M6V (pas.rochester.edu/~emamajek, 2022 version).
_T_COLOR = np.array([5270, 5170, 5100, 4830, 4600, 4440, 4300, 4100, 3990, 3930, 3850, 3770, 3660,
                     3620, 3560, 3470, 3430, 3270, 3210, 3110, 3060, 2930, 2810])
_BP_RP = np.array([0.983, 1.01, 1.10, 1.21, 1.34, 1.43, 1.53, 1.70, 1.73, 1.79, 1.84, 1.97, 2.09,
                   2.13, 2.23, 2.39, 2.50, 2.78, 2.94, 3.16, 3.35, 3.71, 4.16])
# Bolometric correction for J (magnitudes from J to all light) for 5-30 Myr stars, G0-M5:
# Pecaut & Mamajek 2013, Table 6. Listed hot to cool; np.interp needs it cool to hot, hence [::-1].
_T_BCJ = np.array([6050, 5870, 5500, 5210, 5030, 4920, 4760, 4550, 4330, 4140, 4020, 3970, 3940,
                   3880, 3770, 3630, 3490, 3360, 3160, 2880])[::-1]
_BCJ = np.array([0.98, 1.03, 1.16, 1.25, 1.30, 1.34, 1.40, 1.44, 1.52, 1.58, 1.61, 1.63, 1.63,
                 1.66, 1.69, 1.74, 1.80, 1.84, 1.91, 2.01])[::-1]


def teff_lum(bp_rp: float, j_mag: float, distance_pc: float) -> tuple[float, float] | None:
    """(Teff in K, L in L_sun) of a young K or M star from its Gaia BP-RP color and 2MASS J.

    No correction for dust: tried, and it made things worse. A disk makes the star look redder in
    the infrared, which reads as "lots of dust", and correcting for that dust makes the star far
    too hot. Without it, Teff is within ~270 K and L within ~0.16 dex of spectra (nearby clouds,
    where the dimming is small; deeply buried stars will come out too cool and too faint)."""
    if not (_BP_RP[0] <= bp_rp <= _BP_RP[-1]) or not (j_mag > 0 and distance_pc > 0):
        return None  # note: K0-M6 only; hotter young stars would need another color table
    teff = float(np.interp(bp_rp, _BP_RP, _T_COLOR))
    m_bol = j_mag - 5 * np.log10(distance_pc / 10) + np.interp(teff, _T_BCJ, _BCJ)
    return teff, float(10 ** (-0.4 * (m_bol - 4.74)))  # 4.74 = the Sun's bolometric magnitude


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
    """(mass, age, age_lo, age_hi), ages in Myr, from Teff in K and luminosity in L_sun.
    The mass range is in mass_range(); kept separate so this 4-tuple stays as it was."""
    near = _near(teff, lum)
    if near is None:
        return None
    mass = float(np.median(near[:, 2]))
    lo, mid, hi = (float(v) for v in np.percentile(near[:, 3], [16, 50, 84]))
    return mass, mid, lo, hi


def mass_range(teff: float, lum: float) -> tuple[float, float] | None:
    """16th-84th percentile mass (M_sun) of the young-star track points near this Teff and L."""
    near = _near(teff, lum)
    return None if near is None else tuple(float(v) for v in np.percentile(near[:, 2], [16, 84]))


def _near(teff, lum):
    """Track points (logTeff, logL, mass, age_myr) within ERR of this star; None off the tracks or on the main sequence."""
    if not (teff > 0 and lum > 0):  # also catches NaN
        return None
    points, tree, zams = _pms_grid()
    here = _xy([np.log10(teff)], [np.log10(lum)])[0]
    near = tree.query_ball_point(here, ERR)
    if not near or zams.query(here)[0] < ERR:
        return None
    return points[near]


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
    # far slices are thinner: there is more volume (and more stars) far away
    edges = [far] + [e for e in (2.2, 2.4, 2.6, 2.8, 3.2, 4, 5, 7) if e > far] + [1e6]
    cache = db.DB_PATH.parent / "cache"
    cache.mkdir(exist_ok=True)
    parts = []
    for lo, hi in zip(edges, edges[1:]):
        # Each finished slice is saved, so a re-run after an archive failure skips it.
        # note: delete data/cache/protostars_* to force a fresh download
        f = cache / f"protostars_{lo:g}_{hi:g}.pkl"
        if not f.exists():
            _fetch_slice(lo, hi).to_pickle(f)
        parts.append(pd.read_pickle(f))
        print(f"parallax {lo:g}-{hi:g} mas: {len(parts[-1])} stars", flush=True)
    return pd.concat(parts, ignore_index=True)


def _fetch_slice(lo: float, hi: float) -> pd.DataFrame:
    """Stars Gaia's variability classifier calls young (YSO), with their 2MASS and WISE magnitudes."""
    # One query with all the joins also gets HTTP 500, so ask three times and merge here.
    base = f"""FROM gaiadr3.vari_classifier_result AS v
        JOIN gaiadr3.gaia_source AS g ON g.source_id = v.source_id"""
    where = f"""WHERE v.best_class_name = 'YSO' AND g.parallax > {lo} AND g.parallax <= {hi}
        AND g.parallax_over_error > 10"""
    wise = _query(f"""SELECT g.source_id, g.ra, g.dec, g.parallax, g.bp_rp,
            w.w1mpro, w.w2mpro, w.w3mpro, w.w4mpro, w.ph_qual, w.cc_flags {base}
        JOIN gaiadr3.allwise_best_neighbour AS a ON a.source_id = g.source_id
        JOIN gaiadr1.allwise_original_valid AS w ON w.allwise_oid = a.allwise_oid {where}""")
    tmass = _query(f"""SELECT g.source_id, t.j_m, t.ks_m, t.ph_qual AS ks_qual {base}
        JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS x ON x.source_id = g.source_id
        JOIN gaiadr3.tmass_psc_xsc_join AS j ON j.clean_tmass_psc_xsc_oid = x.clean_tmass_psc_xsc_oid
        JOIN gaiadr1.tmass_original_valid AS t ON t.designation = j.original_psc_source_id {where}""")
    return wise.merge(tmass, on="source_id", how="left")


def _query(q: str) -> pd.DataFrame:
    from amateurastro.ingest import gaia
    Gaia = gaia()  # logged in when .env has an account: bigger quotas, longer job limits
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
        dist = 1000.0 / float(r["parallax"])
        j_ok = str(r.get("ks_qual"))[0:1] in ("A", "B")  # 2MASS quality letters are J, H, Ks
        tl = teff_lum(float(r.get("bp_rp", np.nan)), float(r.get("j_m", np.nan)), dist) if j_ok else None
        teff, lum = tl or (None, None)
        mass, age, lo, hi = (age_estimate(teff, lum) if tl else None) or (None,) * 4
        rows.append((int(df.at[i, "source_id"]), float(r["ra"]), float(r["dec"]),  # .at keeps all 19 digits
                     dist, alpha, classify(alpha), n, teff, lum, mass, age, lo, hi))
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
