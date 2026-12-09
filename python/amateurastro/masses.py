"""Mass estimates for stars Gaia has no mass for (most nearby red dwarfs, Proxima included).

    python -m amateurastro.masses fetch   # ~1 GB-free: Gaia stars within 100 pc + 2MASS Ks -> data/train/
    python -m amateurastro.masses train   # label, train, print accuracy -> models/mass_*.txt
    python -m amateurastro.masses apply   # estimate every cached star -> mass_estimates table

Labels ("true" masses to learn from), best source first:
  1. M dwarfs: Mann et al. 2019 infrared mass-luminosity relation (2MASS Ks; ~2-3% accurate).
     Gaia's temperatures for M dwarfs are poor, so evolution tracks don't label them well.
  2. Gaia's own FLAME mass, where it has one.
  3. Everything else with Gaia Teff + luminosity: the C++ engine's fit_mass() on MIST tracks.
The held-out errors train() prints are against these labels, so real accuracy is no better
than the labels' own: ~3% for M dwarfs, ~10% for the rest.
The model then learns photometry -> mass, so it works for stars with only Gaia colours
(no Ks, no Teff), e.g. Proxima, which Gaia's 2MASS cross-match misses (it moves too fast).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from amateurastro import db, mist

ROOT = db.ROOT
TRAIN = ROOT / "data" / "train" / "gaia_100pc.parquet"
MODELS = ROOT / "models"
QUANTILES = {"lo": 0.16, "mid": 0.5, "hi": 0.84}
FEATURES = ["abs_g", "bp_rp", "abs_ks", "g_ks"]

# Mann et al. 2019 (ApJ 871, 63), Table 6, 5th-order fit: log10(M) = sum a_i (M_Ks - 7.5)^i,
# valid for 4.5 < M_Ks < 11 (about 0.08-0.7 M_sun).
MANN = [-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4]


def mann_mass(abs_ks):
    x = np.asarray(abs_ks, dtype=float) - 7.5
    return 10 ** sum(a * x ** i for i, a in enumerate(MANN))


def fetch(max_pc: float = 100):
    """Download the training sample: well-measured Gaia stars within max_pc, with 2MASS where matched."""
    import time
    from amateurastro.ingest import gaia
    Gaia = gaia()
    def run(q):
        for attempt in range(3):
            try:
                return Gaia.launch_job_async(q).get_results().to_pandas()
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"  failed ({str(e)[:80].strip()}), retrying", flush=True)
                time.sleep(20)

    # The archive returns HTTP 500 for big queries, and for a LEFT JOIN through the 2MASS link table
    # at any size. So: 20 equal-volume distance shells (~20k stars each), and per shell one query for
    # Gaia + astrophysical parameters and one INNER-join query for 2MASS, merged here.
    n = 20
    dist = [max_pc * (k / n) ** (1 / 3) for k in range(n + 1)]  # pc, equal volumes
    parts = []
    for d_near, d_far in zip(dist, dist[1:]):
        w = (f"WHERE g.parallax > {1000 / d_far} AND g.parallax <= {1000 / d_near if d_near else 1e6} "
             "AND g.parallax_over_error > 10 AND g.bp_rp IS NOT NULL AND g.ruwe < 1.4")
        print(f"querying Gaia, {d_near:.1f}-{d_far:.1f} pc...", flush=True)
        gaia = run(f"""SELECT g.source_id, g.parallax, g.phot_g_mean_mag, g.bp_rp, g.ruwe,
                   a.teff_gspphot AS teff, a.mh_gspphot AS mh, a.lum_flame AS lum, a.mass_flame AS mass_flame
            FROM gaiadr3.gaia_source AS g
            LEFT JOIN gaiadr3.astrophysical_parameters AS a ON a.source_id = g.source_id {w}""")
        tmass = run(f"""SELECT g.source_id, t.ks_m, t.ph_qual FROM gaiadr3.gaia_source AS g
            JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS x USING (source_id)
            JOIN gaiadr3.tmass_psc_xsc_join AS j USING (clean_tmass_psc_xsc_oid)
            JOIN gaiadr1.tmass_original_valid AS t ON t.designation = j.original_psc_source_id {w}""")
        tmass = tmass.drop_duplicates("source_id")
        parts.append(gaia.merge(tmass, on="source_id", how="left"))
        print(f"  {len(gaia)} stars, {len(tmass)} with 2MASS", flush=True)
    df = pd.concat(parts, ignore_index=True)
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TRAIN)
    print(f"{len(df)} stars -> {TRAIN}")


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Absolute magnitudes and colours. Ks only counts if 2MASS quality is A or B."""
    dm = 5 * np.log10(df["parallax"] / 100.0)  # distance modulus correction from parallax (mas)
    good_ks = df["ks_m"].notna() & df["ph_qual"].astype(str).str[2].isin(["A", "B"]) if "ks_m" in df \
        else pd.Series(False, index=df.index)
    ks = df["ks_m"].where(good_ks) if "ks_m" in df else pd.Series(np.nan, index=df.index)
    return pd.DataFrame({"abs_g": df["phot_g_mean_mag"] + dm, "bp_rp": df["bp_rp"],
                         "abs_ks": ks + dm, "g_ks": df["phot_g_mean_mag"] - ks}, index=df.index)


def label(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Adds mass_label + label_source. Mann for red dwarfs with good Ks, else MIST track fit."""
    out = pd.DataFrame(index=df.index)
    mann_ok = X["abs_ks"].between(4.5, 11) & (X["bp_rp"] > 1.6)  # red + right brightness = M dwarf
    out["mass_mann"] = np.where(mann_ok, mann_mass(X["abs_ks"]), np.nan)

    eng = mist.engine()
    has_hr = df["teff"].notna() & df["lum"].notna() & (df["lum"] > 0)
    track = np.full(len(df), np.nan)
    idx = np.flatnonzero(has_hr.to_numpy())
    print(f"fitting MIST tracks for {len(idx)} stars...", flush=True)
    teff, lum = df["teff"].to_numpy(), df["lum"].to_numpy()
    mh = df["mh"].fillna(0.0).to_numpy()
    from amateurastro.pipeline import FIT_SIG_LOGL, FIT_SIG_LOGT  # calibrated on eclipsing binaries
    for n, i in enumerate(idx):
        f = eng.fit_mass(float(mh[i]), math.log10(teff[i]), math.log10(lum[i]), FIT_SIG_LOGT, FIT_SIG_LOGL)
        if f.ok:
            track[i] = f.mass
        if n % 20000 == 0 and n:
            print(f"  {n}/{len(idx)}", flush=True)
    out["mass_track"] = track
    # Gaia's FLAME mass beats our own track fit: ours runs ~10% low vs FLAME (GSP-Phot Teff + IMF prior).
    out["mass_label"] = out["mass_mann"].fillna(df["mass_flame"]).fillna(out["mass_track"])
    out["label_source"] = np.select([out["mass_mann"].notna(), df["mass_flame"].notna(), out["mass_track"].notna()],
                                    ["mann2019", "gaia_flame", "mist_track"], None)
    return out


def _train_models(X: pd.DataFrame, y: np.ndarray):
    import lightgbm as lgb
    models = {}
    for name, q in QUANTILES.items():
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=600, learning_rate=0.05,
                              num_leaves=63, min_child_samples=40, verbose=-1)
        m.fit(X, y)
        models[name] = m
    return models


def with_ks_hidden(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(abs_ks=np.nan, g_ks=np.nan)


def train():
    df = pd.read_parquet(TRAIN)
    X = features(df)
    lab = label(df, X)
    keep = lab["mass_label"].notna() & np.isfinite(X["abs_g"])
    X, lab, df = X[keep], lab[keep], df[keep]
    y = np.log10(lab["mass_label"].to_numpy())
    print(lab["label_source"].value_counts().to_string())

    # How well do the two label sources agree where both exist (~0.5-0.7 M_sun)?
    both = lab["mass_mann"].notna() & lab["mass_track"].notna()
    if both.any():
        r = lab.loc[both, "mass_track"] / lab.loc[both, "mass_mann"]
        print(f"track/Mann mass ratio where both exist (n={both.sum()}): median {r.median():.3f}")
    # ...and how do track labels compare with Gaia's own FLAME masses?
    flame = df["mass_flame"].notna() & lab["mass_track"].notna()
    if flame.any():
        r = lab.loc[flame, "mass_track"] / df.loc[flame, "mass_flame"]
        print(f"track/Gaia-FLAME mass ratio (n={flame.sum()}): median {r.median():.3f}, "
              f"middle 68% {r.quantile(0.16):.3f}-{r.quantile(0.84):.3f}")

    # Hold out 20% (by id, so it's reproducible) to measure accuracy honestly.
    test = (df["source_id"] % 5 == 0).to_numpy()
    # Teach the model the no-Ks case too: add a copy of the training rows with Ks hidden.
    Xtr = pd.concat([X[~test], with_ks_hidden(X[~test])])
    ytr = np.concatenate([y[~test], y[~test]])
    models = _train_models(Xtr, ytr)

    for desc, Xt in (("with Ks", X[test]), ("Gaia colours only", with_ks_hidden(X[test]))):
        p = {k: m.predict(Xt) for k, m in models.items()}
        frac = np.abs(10 ** (p["mid"] - y[test]) - 1)
        cover = np.mean((y[test] >= p["lo"]) & (y[test] <= p["hi"]))
        print(f"held-out ({desc}): median error {np.median(frac):.1%}, 90th pct {np.quantile(frac, 0.9):.1%}, "
              f"16-84% range contains truth {cover:.0%} (ideal 68%)")

    MODELS.mkdir(exist_ok=True)
    final = _train_models(pd.concat([X, with_ks_hidden(X)]), np.concatenate([y, y]))
    for k, m in final.items():
        m.booster_.save_model(str(MODELS / f"mass_{k}.txt"))
    # Where labeled stars live in (abs_g, bp_rp): used to refuse estimates far outside (white dwarfs...).
    np.save(MODELS / "mass_support.npy", X[["abs_g", "bp_rp"]].to_numpy(dtype=np.float32))
    print(f"saved models to {MODELS}")


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Mass + 16-84% range for Gaia rows (needs parallax, phot_g_mean_mag, bp_rp; ks_m optional).
    Rows far from every labeled training star (white dwarfs, odd objects) get NaN."""
    import lightgbm as lgb
    from scipy.spatial import cKDTree

    X = features(df)
    out = pd.DataFrame(index=df.index, columns=["mass", "mass_lo", "mass_hi"], dtype=float)
    ok = X["abs_g"].notna() & X["bp_rp"].notna() & np.isfinite(X["abs_g"])
    if ok.any():
        support = cKDTree(np.load(db.asset(MODELS / "mass_support.npy")))
        dist, _ = support.query(X.loc[ok, ["abs_g", "bp_rp"]].to_numpy(), k=1)
        ok.loc[ok] = dist < 0.15  # within 0.15 mag of real labeled stars on the colour-magnitude diagram
    if ok.any():
        for k, col in (("mid", "mass"), ("lo", "mass_lo"), ("hi", "mass_hi")):
            booster = lgb.Booster(model_file=str(db.asset(MODELS / f"mass_{k}.txt")))
            out.loc[ok, col] = 10 ** booster.predict(X.loc[ok, FEATURES])
    # quantile models can cross slightly; keep lo <= mass <= hi
    out["mass_lo"] = np.fmin(out["mass_lo"], out["mass"])
    out["mass_hi"] = np.fmax(out["mass_hi"], out["mass"])
    return out


def apply():
    con = db.connect()
    df = pd.read_sql("SELECT source_id, parallax, phot_g_mean_mag, bp_rp FROM stars "
                     "WHERE parallax > 0 AND bp_rp IS NOT NULL", con)
    est = predict(df)
    res = pd.concat([df[["source_id"]], est], axis=1).dropna(subset=["mass"])
    res = res.rename(columns={"mass": "value", "mass_lo": "lo", "mass_hi": "hi"}).assign(param="mass",
                                                                                          method="ml_photometry")
    with con:
        con.execute("DELETE FROM star_params WHERE param='mass' AND method='ml_photometry'")
    db.upsert(con, "star_params", res)
    print(f"estimated {len(res)} of {len(df)} cached stars ({len(df) - len(res)} outside the model's range)")


if __name__ == "__main__":
    {"fetch": fetch, "train": train, "apply": apply}[sys.argv[1]]()
