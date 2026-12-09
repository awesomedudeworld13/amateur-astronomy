"""Pull star data from ESA Gaia, NASA Exoplanet Archive and SIMBAD into the local cache.

    python -m amateurastro.ingest nearby 20             # Gaia stars within 20 pc
    python -m amateurastro.ingest cone 83.82 -5.39 0.5  # Gaia stars in a 0.5 deg circle (Orion Nebula)
    python -m amateurastro.ingest exoplanets            # every confirmed planet
    python -m amateurastro.ingest simbad "Proxima Cen" "Vega"
"""
import argparse
import time

import astroquery
import pandas as pd

from amateurastro import db

# astroquery logs every query at INFO ("Query finished.", "Login to gaia TAP server"): keep users' output clean.
# Use its own logger: touching logging.getLogger("astroquery") before astroquery is imported makes a
# plain Logger under that name, and astroquery then crashes setting up its own.
astroquery.log.setLevel("WARNING")

GAIA_COLS = """g.source_id, g.ra, g.dec, g.parallax, 1000.0 / g.parallax AS distance_pc,
    g.pmra, g.pmdec, g.radial_velocity, g.phot_g_mean_mag, g.bp_rp,
    a.teff_gspphot AS teff, a.logg_gspphot AS logg, a.mh_gspphot AS mh,
    COALESCE(a.radius_flame, a.radius_gspphot) AS radius,
    a.lum_flame AS lum, a.mass_flame AS mass, a.age_flame AS age, a.evolstage_flame AS evolstage"""

PLANET_COLS = ("pl_name,hostname,gaia_dr3_id,pl_orbsmax,pl_rade,pl_bmasse,pl_orbper,pl_eqt,"
               "st_teff,st_rad,st_mass,st_lum,st_age,sy_dist")

# note: CDS main site was 404ing on 2026-12-07; try it first, fall back to the Harvard mirror.
SIMBAD_SERVERS = ["simbad.cds.unistra.fr", "simbad.harvard.edu"]


_gaia_ready = False


def env(key: str) -> str | None:
    """A setting from the environment or the repo's .env file (gitignored; never commit secrets)."""
    import os
    if os.environ.get(key):
        return os.environ[key]
    f = db.ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == key and v.strip():
                return v.strip()
    return None


def gaia():
    """The astroquery Gaia client, logged in once if GAIA_USER/GAIA_PASSWORD are set in .env.
    Anonymous access works too; a free archive account gets bigger quotas and longer job limits."""
    global _gaia_ready
    from astroquery.gaia import Gaia
    if not _gaia_ready:
        _gaia_ready = True
        user, password = env("GAIA_USER"), env("GAIA_PASSWORD")
        if user and password:
            for attempt in range(4):  # ESA's login server often drops the connection; it's not the password
                try:
                    Gaia.login(user=user, password=password)
                    break
                except Exception as e:  # still failing after retries: anonymous access works too
                    if attempt == 3:
                        print(f"Gaia login failed ({str(e)[:60]}); continuing anonymously", flush=True)
                    else:
                        time.sleep(10 * (attempt + 1))
    return Gaia


def _gaia(where: str, limit: int) -> pd.DataFrame:
    Gaia = gaia()
    q = (f"SELECT TOP {int(limit)} {GAIA_COLS} FROM gaiadr3.gaia_source AS g "
         f"LEFT JOIN gaiadr3.astrophysical_parameters AS a ON a.source_id = g.source_id "
         f"WHERE {where}")
    for attempt in range(3):  # the Gaia archive occasionally returns a garbled/aborted reply
        try:
            return Gaia.launch_job_async(q).get_results().to_pandas()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def gaia_nearby(max_pc: float, limit: int = 50_000) -> pd.DataFrame:
    """Stars closer than max_pc with a reliable parallax (>10 sigma)."""
    return _gaia(f"g.parallax > {1000.0 / float(max_pc)} AND g.parallax_over_error > 10", limit)


def gaia_hr_sample(max_pc: float, n: int = 20_000) -> pd.DataFrame:
    """A RANDOM sample of ~n stars out to max_pc that have Gaia temperature + luminosity: fills the
    whole HR diagram (giants are too rare to show up within 100 pc). Gaia's FLAME luminosity already
    corrects for interstellar dust, so distant stars land in the right place.
    "TOP n" alone would return one patch of sky (storage order), hence the random_index cut:
    random_index is a random permutation of 0..1.8e9 over all Gaia sources."""
    where = (f"g.parallax > {1000.0 / float(max_pc)} AND g.parallax_over_error > 5 "
             "AND a.lum_flame IS NOT NULL AND a.teff_gspphot IS NOT NULL")
    cut = 2e6  # first guess: ~1% of these Gaia sources qualify (depends on max_pc), then rescale
    for _ in range(4):
        df = _gaia(f"g.random_index < {int(cut)} AND {where}", n)
        if len(df) >= 0.5 * n or cut >= 1.8e9:
            return df
        cut = min(1.8e9, cut * min(50.0, 1.2 * n / max(len(df), 1)))
    return df


def gaia_cone(ra: float, dec: float, radius_deg: float, limit: int = 50_000) -> pd.DataFrame:
    return _gaia(f"CONTAINS(POINT('ICRS', g.ra, g.dec), "
                 f"CIRCLE('ICRS', {float(ra)}, {float(dec)}, {float(radius_deg)})) = 1", limit)


def gaia_by_id(source_ids) -> pd.DataFrame:
    ids = ",".join(str(int(i)) for i in source_ids)
    return _gaia(f"g.source_id IN ({ids})", len(source_ids)) if ids else pd.DataFrame()


def extras(source_id: int) -> dict:
    """For one star: Gaia's dust estimate a_g (mag of dimming in G) and 2MASS J/Ks magnitudes, where known."""
    sid = int(source_id)
    out = {}
    from amateurastro.describe import ELEMENTS
    cols = ", ".join(f"{k}_gspspec, {k}_gspspec_nlines" for k in ELEMENTS)
    ap = gaia().launch_job(f"SELECT ag_gspphot, flags_gspspec, {cols} FROM gaiadr3.astrophysical_parameters "
                           f"WHERE source_id = {sid}").get_results().to_pandas()
    if len(ap) and pd.notna(ap["ag_gspphot"].iloc[0]):
        out["a_g"] = float(ap["ag_gspphot"].iloc[0])
    # Gaia RVS element abundances, kept only when the first 13 quality flags are all 0 (the best fits)
    if len(ap) and str(ap["flags_gspspec"].iloc[0])[:13] == "0" * 13:
        ab = {}
        for k, (sym, _) in ELEMENTS.items():
            v, n = ap[f"{k}_gspspec"].iloc[0], ap[f"{k}_gspspec_nlines"].iloc[0]
            if pd.notna(v) and pd.notna(n) and n > 0:
                ab[sym] = {"value": float(v), "lines": int(n)}
        if ab:
            out["abundances"] = ab
    # Gaia's documented 2MASS chain (see masses.fetch); ph_qual is J,H,Ks quality letters, A/B = good
    tm = gaia().launch_job(f"""SELECT t.j_m, t.ks_m, t.ph_qual FROM gaiadr3.tmass_psc_xsc_best_neighbour AS x
        JOIN gaiadr3.tmass_psc_xsc_join AS j USING (clean_tmass_psc_xsc_oid)
        JOIN gaiadr1.tmass_original_valid AS t ON t.designation = j.original_psc_source_id
        WHERE x.source_id = {sid}""").get_results().to_pandas()
    if len(tm):
        q = str(tm["ph_qual"].iloc[0])
        for band, i in (("j_m", 0), ("ks_m", 2)):
            if len(q) > i and q[i] in "AB" and pd.notna(tm[band].iloc[0]):
                out[band] = float(tm[band].iloc[0])
    return out


def exoplanets() -> pd.DataFrame:
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
    t = NasaExoplanetArchive.query_criteria(table="pscomppars", select=PLANET_COLS)
    df = t.to_pandas()[PLANET_COLS.split(",")]  # plain floats, NaN where the archive has no value
    # "Gaia DR3 123..." -> 123...  (straight to Int64: a float64 detour corrupts 19-digit ids)
    ids = df["gaia_dr3_id"].astype(str).str.extract(r"(\d{6,})$")[0]
    df["gaia_dr3_id"] = pd.array([int(i) if isinstance(i, str) else None for i in ids], dtype="Int64")
    return df


def simbad_lookup(names) -> pd.DataFrame:
    """Resolve names via SIMBAD. Unknown names are skipped."""
    from astroquery.simbad import Simbad
    last_err = None
    for server in SIMBAD_SERVERS:
        try:
            s = Simbad()
            s.server = server
            s.add_votable_fields("otype", "sp_type", "ids")
            rows = []
            # note: one request per name; switch to query_objects if we resolve thousands.
            for name in names:
                r = s.query_object(name)
                if len(r) == 0:
                    continue
                gaia = [i for i in str(r["ids"][0]).split("|") if i.startswith("Gaia DR3 ")]
                rows.append({"name": name, "main_id": str(r["main_id"][0]),
                             "otype": str(r["otype"][0]), "sp_type": str(r["sp_type"][0]),
                             "gaia_dr3_id": int(gaia[0].split()[-1]) if gaia else None})
            # dtype=object first: a None among the ids would otherwise make them float64 and corrupt them
            return pd.DataFrame(rows, columns=["name", "main_id", "otype", "sp_type", "gaia_dr3_id"],
                                dtype=object).astype({"gaia_dr3_id": "Int64"})
        except Exception as e:  # server down -> try the next mirror
            last_err = e
    raise ConnectionError(f"all SIMBAD servers failed: {last_err}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="amateurastro.ingest")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("nearby").add_argument("max_pc", type=float)
    c = sub.add_parser("cone")
    for a in ("ra", "dec", "radius_deg"):
        c.add_argument(a, type=float)
    sub.add_parser("exoplanets")
    sub.add_parser("simbad").add_argument("names", nargs="+")
    args = p.parse_args(argv)

    con = db.connect()
    if args.cmd == "nearby":
        n = db.upsert(con, "stars", gaia_nearby(args.max_pc))
    elif args.cmd == "cone":
        n = db.upsert(con, "stars", gaia_cone(args.ra, args.dec, args.radius_deg))
    elif args.cmd == "exoplanets":
        n = db.upsert(con, "planets", exoplanets())
    else:
        objs = simbad_lookup(args.names)
        n = db.upsert(con, "objects", objs)
        n += db.upsert(con, "stars", gaia_by_id(objs["gaia_dr3_id"].dropna().tolist()))
    print(f"{args.cmd}: stored {n} rows in {db.DB_PATH}")


if __name__ == "__main__":
    main()
