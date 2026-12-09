"""Live supernova classifier for ZTF alerts.

    python -m amateurastro.transients fetch   # ZTF Bright Transient Survey labels + light curves (ALeRCE)
    python -m amateurastro.transients train   # light-curve features -> LightGBM, macro-F1 report
    python -m amateurastro.transients poll    # classify the last few days of ALeRCE supernova candidates

A supernova's light curve (brightness over days, in ZTF's g and r filters) tells its type:
  Ia    thermonuclear white-dwarf explosions: fast rise (~18 d), quick decline, blue then red
  II    core collapse of a red supergiant: often a long plateau, redder
  Ibc   core collapse of a star stripped of hydrogen: Ia-like speed, redder, fainter
  SLSN  superluminous: rises and fades over months
  other tidal disruption events, novae, ...
Labels come from the Bright Transient Survey, which took a spectrum of every bright ZTF transient.
The model trains on light curves cut off at 5, 10, 20, 40 days and complete ones, because a live
alert only has its first few days of data.
"""
import json
import zlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from amateurastro import db

ROOT = db.ROOT
LC_DIR = ROOT / "data" / "train" / "bts_lc"
MODEL = ROOT / "models" / "transients_lgbm.txt"
BTS_URL = "https://sites.astro.caltech.edu/ztf/bts/explorer.php"
CLASSES = ["Ia", "II", "Ibc", "SLSN", "other"]
CUTS = [5, 10, 20, 40, None]  # days after first detection (None = whole light curve)
TABLE = """CREATE TABLE IF NOT EXISTS transients (
    oid TEXT PRIMARY KEY,                    -- ZTF object id, e.g. ZTF24abncuhj
    ra REAL, dec REAL, first_mjd REAL, last_mjd REAL, n_det INTEGER, peak_mag REAL,
    cls TEXT, prob REAL, probs TEXT,         -- our class, its probability, all classes (JSON)
    alerce_class TEXT, alerce_prob REAL,     -- ALeRCE's own classifier, for comparison
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
)"""


def group(bts_type: str) -> str | None:
    """BTS spectroscopic type -> our 5 classes (None = not classified yet)."""
    t = str(bts_type)
    if t in ("-", "nan", ""):
        return None
    if t.startswith("SLSN"):
        return "SLSN"
    if t.startswith("SN Ia"):
        return "Ia"
    if t.startswith(("SN Ib", "SN Ic")):
        return "Ibc"
    if t.startswith("SN II"):
        return "II"
    return "other"


def bts() -> pd.DataFrame:
    import io

    import requests
    r = requests.get(BTS_URL, params={"format": "csv"}, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["cls"] = df["type"].map(group)
    return df.dropna(subset=["cls"])


def detections(oid: str) -> pd.DataFrame:
    """Positive detections of one ZTF object: mjd, band (1 = g, 2 = r), magnitude, error."""
    from alerce.core import Alerce
    for attempt in range(3):
        try:
            d = Alerce().query_detections(oid, format="pandas")
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)
    if d is None or len(d) == 0:
        return pd.DataFrame(columns=["oid", "mjd", "fid", "mag", "err"])
    d = d[d["isdiffpos"].astype(str).isin(["1", "t", "True"])]  # brighter than the reference image
    return pd.DataFrame({"oid": oid, "mjd": d["mjd"], "fid": d["fid"], "mag": d["magpsf"], "err": d["sigmapsf"]})


def fetch(workers: int = 4):
    labels = bts()
    print(f"BTS: {len(labels)} classified transients\n{labels['cls'].value_counts().to_string()}", flush=True)
    LC_DIR.mkdir(parents=True, exist_ok=True)
    labels[["ZTFID", "type", "cls", "redshift"]].to_parquet(LC_DIR.parent / "bts_labels.parquet")
    todo = [o for o in labels["ZTFID"] if not (LC_DIR / f"{o}.parquet").exists()]  # resumable
    t0 = time.time()

    def one(oid):
        try:
            detections(oid).to_parquet(LC_DIR / f"{oid}.parquet")
        except Exception as e:
            return f"{oid}: {str(e)[:60]}"

    with ThreadPoolExecutor(workers) as ex:  # note: 4 polite threads; ALeRCE is a free service
        for k, err in enumerate(ex.map(one, todo)):
            if err:
                print("  failed", err, flush=True)
            if k % 500 == 0:
                print(f"  {k}/{len(todo)} light curves ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {len(list(LC_DIR.glob('*.parquet')))} light curves in {LC_DIR}")


# ---- features ------------------------------------------------------------------------------

def _slope(t, m):
    return float(np.polyfit(t, m, 1)[0]) if len(t) >= 2 and np.ptp(t) > 0 else np.nan


def _at(x: pd.DataFrame, t: float) -> float:
    """Magnitude at time t, interpolated between observations; NaN unless t lies between two."""
    ts = x["mjd"].to_numpy()
    if len(ts) < 2 or not (ts.min() <= t <= ts.max()):
        return np.nan
    return float(np.interp(t, ts, x["mag"].to_numpy()))


def features(lc: pd.DataFrame, cut_days: float | None = None) -> dict:
    """Numbers describing a light curve (only data up to cut_days after first detection)."""
    lc = lc.dropna(subset=["mjd", "mag"]).sort_values("mjd")
    if lc.empty:
        return {}
    t0 = lc["mjd"].iloc[0]
    if cut_days is not None:
        lc = lc[lc["mjd"] <= t0 + cut_days]
    f = {"n_det": len(lc), "span": lc["mjd"].iloc[-1] - t0}
    peaks = {}
    for fid, b in ((1, "g"), (2, "r")):
        x = lc[lc["fid"] == fid]
        f[f"n_{b}"] = len(x)
        if x.empty:
            continue
        i = x["mag"].idxmin()  # smaller magnitude = brighter
        tp, mp = x.at[i, "mjd"], x.at[i, "mag"]
        peaks[b] = (tp, mp)
        before, after = x[x["mjd"] <= tp], x[(x["mjd"] >= tp) & (x["mjd"] <= tp + 60)]
        f[f"peak_{b}"] = mp
        f[f"rise_time_{b}"] = tp - t0
        f[f"rise_rate_{b}"] = _slope(before["mjd"] - tp, before["mag"])   # mag/day (negative = brightening)
        f[f"decline_rate_{b}"] = _slope(after["mjd"] - tp, after["mag"])  # mag/day after peak
        f[f"amplitude_{b}"] = x["mag"].max() - mp
        f[f"last_minus_peak_{b}"] = x["mag"].iloc[-1] - mp
        # fading 15 and 30 days after peak (dm15 is the classic Ia yardstick; Ib/c fade faster, II plateau)
        for d in (15, 30):
            f[f"dm{d}_{b}"] = _at(x, tp + d) - mp
        # days spent within 0.75 mag of peak (light-curve width: SLSNe are wide, Ib/c narrow)
        near = x[x["mag"] <= mp + 0.75]["mjd"]
        f[f"width_{b}"] = near.max() - near.min()
    if "g" in peaks and "r" in peaks:
        f["g_r_15"] = _at(lc[lc["fid"] == 1], peaks["g"][0] + 15) - _at(lc[lc["fid"] == 2], peaks["g"][0] + 15)
        g, r = lc[lc["fid"] == 1], lc[lc["fid"] == 2]
        tg = peaks["g"][0]
        j = (r["mjd"] - tg).abs().idxmin()
        if abs(r.at[j, "mjd"] - tg) <= 3:  # colour only from near-simultaneous g and r
            f["g_r_at_peak"] = peaks["g"][1] - r.at[j, "mag"]
        jl = (g["mjd"] - r["mjd"].iloc[-1]).abs().idxmin()
        if abs(g.at[jl, "mjd"] - r["mjd"].iloc[-1]) <= 3:
            f["g_r_last"] = g.at[jl, "mag"] - r["mag"].iloc[-1]
    return f


FEATURES = ["n_det", "span", "n_g", "n_r", "g_r_at_peak", "g_r_last", "g_r_15"] + [
    f"{k}_{b}" for b in "gr" for k in ("peak", "rise_time", "rise_rate", "decline_rate", "amplitude",
                                      "last_minus_peak", "dm15", "dm30", "width")]


def _matrix(rows) -> pd.DataFrame:
    return pd.DataFrame(rows).reindex(columns=FEATURES).astype(float)


def train():
    import lightgbm as lgb
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    labels = pd.read_parquet(LC_DIR.parent / "bts_labels.parquet").set_index("ZTFID")
    rows, ys, oids, cuts = [], [], [], []
    for p in LC_DIR.glob("*.parquet"):
        lc = pd.read_parquet(p)
        if len(lc) < 3 or p.stem not in labels.index:
            continue
        for c in CUTS:
            f = features(lc, c)
            if f.get("n_det", 0) >= 2:
                rows.append(f)
                ys.append(CLASSES.index(labels.at[p.stem, "cls"]))
                oids.append(p.stem)
                cuts.append(c or 0)
    X, y = _matrix(rows), np.array(ys)
    oids, cuts = np.array(oids), np.array(cuts)
    test = np.array([zlib.crc32(o.encode()) % 5 == 0 for o in oids])  # held-out OBJECTS, reproducible
    print(f"{len(set(oids))} objects, {len(X)} training rows (with cut-off copies)", flush=True)

    def fit(Xt, yt):
        m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                               class_weight="balanced", verbose=-1)
        return m.fit(Xt, yt)

    m = fit(X[~test], y[~test])
    for desc, sel in (("complete light curves", test & (cuts == 0)), ("first 10 days only", test & (cuts == 10))):
        p = m.predict(X[sel])
        print(f"\nheld-out, {desc}: macro-F1 {f1_score(y[sel], p, average='macro'):.2f}  "
              f"(Ia, II, Ibc, SLSN, other weighted equally; 0.2 = guessing)")
        print(classification_report(y[sel], p, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
        print("confusion (rows = true, columns = predicted):", CLASSES)
        print(confusion_matrix(y[sel], p, labels=range(len(CLASSES))))
    MODEL.parent.mkdir(exist_ok=True)
    fit(X, y).booster_.save_model(str(MODEL))
    print(f"saved {MODEL}")


def classify(lcs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{oid: light curve} -> class, probability and all class probabilities per object."""
    import lightgbm as lgb
    booster = lgb.Booster(model_file=str(db.asset(MODEL)))
    oids = list(lcs)
    P = booster.predict(_matrix([features(lcs[o]) for o in oids]))
    if P.ndim == 1:  # a 2-class model returns only P(class 1)
        P = np.column_stack([1 - P, P])
    k = P.argmax(axis=1)
    return pd.DataFrame({"oid": oids, "cls": [CLASSES[i] for i in k], "prob": P.max(axis=1),
                         "probs": [json.dumps({c: round(float(p), 3) for c, p in zip(CLASSES, row)}) for row in P]})


def poll(days: float = 5, max_objects: int = 300, con=None):
    """Classify ALeRCE's supernova candidates first seen in the last `days` days -> transients table."""
    from astropy.time import Time

    from alerce.core import Alerce
    con = con or db.connect()
    con.execute(TABLE)
    now = Time.now().mjd
    objs = Alerce().query_objects(classifier="stamp_classifier", class_name="SN", firstmjd=[now - days, now],
                                  page_size=max_objects, format="pandas")
    if objs is None or len(objs) == 0:
        print("no new supernova candidates")
        return 0
    lcs = {o: detections(o) for o in objs["oid"]}
    lcs = {o: lc for o, lc in lcs.items() if len(lc) >= 2}
    if not lcs:
        print("candidates have < 2 detections so far")
        return 0
    res = classify(lcs)
    meta = objs.set_index("oid")
    res["ra"], res["dec"] = res["oid"].map(meta["meanra"]), res["oid"].map(meta["meandec"])
    res["first_mjd"] = res["oid"].map(lambda o: lcs[o]["mjd"].min())
    res["last_mjd"] = res["oid"].map(lambda o: lcs[o]["mjd"].max())
    res["n_det"] = res["oid"].map(lambda o: len(lcs[o]))
    res["peak_mag"] = res["oid"].map(lambda o: lcs[o]["mag"].min())
    res["alerce_class"] = res["oid"].map(meta["class"]) if "class" in meta else None
    res["alerce_prob"] = res["oid"].map(meta["probability"]) if "probability" in meta else None
    db.upsert(con, "transients", res)
    print(f"classified {len(res)} new transients")
    return len(res)


if __name__ == "__main__":
    {"fetch": fetch, "train": train, "poll": poll}[sys.argv[1]]()
