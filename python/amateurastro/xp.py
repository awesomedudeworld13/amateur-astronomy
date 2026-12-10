"""Stellar labels and chemical composition from Gaia XP spectra.

    python -m amateurastro.xp fetch_bulk 10   # APOGEE labels + XP spectra from ESA's bulk files (~18 GB, streamed)
    python -m amateurastro.xp train           # PyTorch network: spectrum -> Teff, logg, [M/H], [alpha/M], [X/Fe]
    python -m amateurastro.xp apply           # labels for every cached star with an XP spectrum -> star_params

Gaia XP spectra: every star brighter than G = 17.65 has a low-resolution spectrum from Gaia's blue
(BP) and red (RP) prisms, 336-1020 nm. Gaia stores each one as 55 + 55 coefficients of smooth basis
functions (like a Fourier series for a curve); the network reads those 110 numbers directly, as the
published XP models do (Andrae et al. 2023, Zhang et al. 2023).
APOGEE DR17: a high-resolution infrared spectrograph that measured Teff, logg and the abundances of
~20 elements for ~650k stars. It is the teacher: the network learns to read APOGEE's answers off
Gaia's much blurrier spectra, so it can then do it for the ~220 million stars APOGEE never observed.
"""
import contextlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from amateurastro import db

ROOT = db.ROOT
BULK_PARTS = ROOT / "data" / "train" / "xp_bulk"
TMP = ROOT / "data" / "tmp"
TRAIN = ROOT / "data" / "train" / "xp_apogee.parquet"
VIZIER_SERVER = "vizier.cfa.harvard.edu"  # CDS's own VizieR returns 404 (like SIMBAD did)
BATCH = 50  # Gaia DataLink refuses more than 50 source ids per request (since 2026-12-08)
N_COEF = 55  # per prism
BULK_URL = "https://cdn.gea.esac.esa.int/"
BULK_PREFIX = "Gaia/gdr3/Spectroscopy/xp_continuous_mean_spectrum/"

# APOGEE column -> our label name. Errors are "e_" + column, bad-value flags "f_" + column.
LABELS = {"Teff": "teff", "logg": "logg", "[M/H]": "mh", "[a/M]": "alpham", "[Fe/H]": "fe_h",
          "[C/Fe]": "c_fe", "[N/Fe]": "n_fe", "[Mg/Fe]": "mg_fe", "[Si/Fe]": "si_fe", "[Ca/Fe]": "ca_fe"}
STAR_BAD = 1 << 23  # ASPCAPFLAG bit: APOGEE's fit failed for this star


def apogee() -> pd.DataFrame:
    """Good APOGEE stars with a Gaia id, one row per star (best signal-to-noise visit kept)."""
    from astroquery.vizier import Vizier
    cols = ["GaiaEDR3", "Gmag", "BPmag", "RPmag", "plx", "SNR", "AFlag"]
    for c in LABELS:
        cols += [c, f"e_{c}"] + ([f"f_{c}"] if c.startswith("[") and c not in ("[M/H]", "[a/M]") else [])
    v = Vizier(row_limit=-1, columns=cols, column_filters={"SNR": ">70", "Gmag": "<17.5"})
    v.VIZIER_SERVER = VIZIER_SERVER
    df = v.query_constraints(catalog="III/286/catalog")[0].to_pandas()
    df = df[df["GaiaEDR3"].notna() & (df["GaiaEDR3"] > 0) & ((df["AFlag"].astype("int64") & STAR_BAD) == 0)]
    for c in LABELS:  # flagged abundances -> missing, so the network isn't taught bad values
        if f"f_{c}" in df:
            df.loc[df[f"f_{c}"] != 0, c] = np.nan
    # Teff + logg are enough: hot stars (> 7000 K) have no [M/H] from APOGEE, and the network skips missing labels
    df = df.dropna(subset=["Teff", "logg"])
    df = df.sort_values("SNR", ascending=False).drop_duplicates("GaiaEDR3")
    out = pd.DataFrame({"source_id": df["GaiaEDR3"].astype("int64"), "phot_g_mean_mag": df["Gmag"],
                        "bp_rp": df["BPmag"] - df["RPmag"], "parallax": df["plx"]})
    for c, name in LABELS.items():
        out[name] = df[c].to_numpy()
        out[f"{name}_err"] = df[f"e_{c}"].to_numpy()
    return out.reset_index(drop=True)


def _parse(v) -> np.ndarray:
    """XP arrays arrive as text like '[1.0e-17, 2.0e-17, ...]' in CSV files."""
    if isinstance(v, str):
        return np.array(v.strip("()[]\"").split(","), dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


def _coefficients(bp, rp) -> list:
    return np.concatenate([_parse(bp)[:N_COEF], _parse(rp)[:N_COEF]]).tolist()


def xp_continuous(ids) -> pd.DataFrame:
    """XP coefficients for up to 5000 source_ids from Gaia's DataLink service (for apply / new stars)."""
    from amateurastro import ingest
    Gaia = ingest.gaia()
    tries = 10  # DataLink can be down for hours: back off up to 10 min
    for attempt in range(tries):
        try:
            # astroquery unpacks into temp_<date>/ under the current folder and leaves it behind if the
            # download fails: run it inside a throwaway folder instead
            with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
                res = Gaia.load_data(ids=[int(i) for i in ids], retrieval_type="XP_CONTINUOUS",
                                     data_structure="DATAMODEL_GAIA", data_release="Gaia DR3", format="csv")
            break
        except Exception as e:
            if attempt == tries - 1:
                raise
            wait = min(600, 30 * 2 ** attempt)
            print(f"  failed ({str(e)[:80].strip()}), retrying in {wait}s", flush=True)
            time.sleep(wait)
            if "401" in str(e):  # the login session expired mid-run: log in again
                ingest._gaia_ready = False
                Gaia = ingest.gaia()
    rows = []
    for tables in res.values():
        for t in tables:
            t = t.to_table() if hasattr(t, "to_table") else t
            for r in t:
                rows.append((int(r["source_id"]), _coefficients(r["bp_coefficients"], r["rp_coefficients"])))
    return pd.DataFrame(rows, columns=["source_id", "xp"])


def bulk_files() -> pd.DataFrame:
    """ESA's bulk XP files: key, md5, and the HEALPix level-8 range each covers. Read from the folder's
    _MD5SUM.txt (one request) rather than the storage listing API, which pages and often returns 503."""
    import requests
    for attempt in range(5):
        r = requests.get(BULK_URL + BULK_PREFIX + "_MD5SUM.txt", timeout=60)
        if r.ok or attempt == 4:
            break
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    rows = [ln.split() for ln in r.text.splitlines() if ln.strip().endswith(".csv.gz")]
    f = pd.DataFrame({"md5": [a for a, _ in rows], "key": [BULK_PREFIX + b for _, b in rows]})
    rng = f["key"].str.extract(r"_(\d+)-(\d+)\.csv").astype(int)
    f["lo"], f["hi"] = rng[0], rng[1]
    return f.sort_values("lo").reset_index(drop=True)


def _download(url: str, dest: Path):
    import requests
    part = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as out:
                    for chunk in r.iter_content(8 << 20):
                        out.write(chunk)
            part.replace(dest)
            return
        except Exception as e:
            if attempt == 2:
                raise
            print(f"  download failed ({str(e)[:80]}), retrying", flush=True)
            time.sleep(30)


def fetch_bulk(n_files: int = 10, rare: bool = False):
    """The n bulk files richest in APOGEE stars: download one, keep only APOGEE stars, delete it.
    rare=True ranks files by the cool, hot and metal-poor stars training still lacks (see fetch_rare);
    every APOGEE star in a downloaded file is kept either way."""
    import hashlib
    t0 = time.time()
    labels = apogee()
    labels.to_parquet(TRAIN.parent / "apogee_labels.parquet")
    files = bulk_files()
    target = labels
    if rare in (True, "1", "true", "rare"):  # strings: from the command line
        have = set(pd.read_parquet(TRAIN, columns=["source_id"])["source_id"]) if TRAIN.exists() else set()
        target = labels[_is_rare(labels) & ~labels["source_id"].isin(have)]
    hp8 = (target["source_id"] // 2 ** 35 // 256).to_numpy()  # HEALPix level 8 from the Gaia id
    files["n_apogee"] = np.bincount(np.searchsorted(files["lo"].to_numpy(), hp8, side="right") - 1,
                                    minlength=len(files))
    pick = files.sort_values("n_apogee", ascending=False).head(int(n_files))
    print(f"{len(labels)} APOGEE stars ({len(target)} targeted); {len(pick)} files (~2 GB each), "
          f"{pick['n_apogee'].sum()} targeted stars in them", flush=True)
    want = set(labels["source_id"])
    BULK_PARTS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for k, row in enumerate(pick.itertuples()):
        name = row.key.rsplit("/", 1)[1]
        out = BULK_PARTS / name.replace(".csv.gz", ".parquet")
        if out.exists():  # resumable
            continue
        gz = TMP / name
        print(f"[{k + 1}/{len(pick)}] downloading {name}...", flush=True)
        _download(BULK_URL + row.key, gz)
        md5 = hashlib.md5()
        with open(gz, "rb") as fh:
            for block in iter(lambda: fh.read(8 << 20), b""):
                md5.update(block)
        if md5.hexdigest() != row.md5:  # a cut-off stream would otherwise end as a silently short file
            gz.unlink()
            raise OSError(f"{name}: checksum mismatch, download again")
        keep = []
        for chunk in pd.read_csv(gz, comment="#", usecols=["source_id", "bp_coefficients", "rp_coefficients"],
                                 chunksize=100_000):
            chunk = chunk[chunk["source_id"].isin(want)]
            keep += [(int(s), _coefficients(b, r)) for s, b, r in
                     zip(chunk["source_id"], chunk["bp_coefficients"], chunk["rp_coefficients"])]
        pd.DataFrame(keep, columns=["source_id", "xp"]).to_parquet(out)
        gz.unlink()  # ~2 GB each: only the APOGEE stars are kept
        n = _write_train(labels)
        print(f"  {len(keep)} APOGEE stars kept; {n} in the training file ({time.time() - t0:.0f}s)", flush=True)
    print(f"{_write_train(labels)} stars with labels + spectra -> {TRAIN}")


def fetch_rare(batch: int = BATCH):
    """Add the star types the bulk files miss: cool (< 3800 K: M dwarfs), hot (> 7000 K) and metal-poor
    ([M/H] < -1). They're spread thinly over the sky, so instead of whole bulk files (50 files = 67 GB for
    ~2500 cool stars) fetch exactly these stars' spectra from DataLink, `batch` per request."""
    batch = int(batch)
    t0 = time.time()
    labels = apogee()
    labels.to_parquet(TRAIN.parent / "apogee_labels.parquet")
    have = set(pd.read_parquet(TRAIN, columns=["source_id"])["source_id"]) if TRAIN.exists() else set()
    rare = labels[_is_rare(labels)]
    ids = sorted(set(rare["source_id"]) - have)
    print(f"{len(rare)} rare APOGEE stars, {len(ids)} not yet in training", flush=True)
    BULK_PARTS.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(ids), batch):
        out = BULK_PARTS / f"rare_b{batch}_{k // batch:05d}.parquet"  # batch size in the name: resume-safe
        if out.exists():  # resumable
            continue
        xp_continuous(ids[k:k + batch]).to_parquet(out)
        print(f"  batch {k // batch + 1}/{-(-len(ids) // batch)} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"{_write_train(labels)} stars with labels + spectra -> {TRAIN}")


def _is_rare(labels: pd.DataFrame) -> pd.Series:
    """The star types the top-APOGEE bulk files barely contain: cool, hot, metal-poor."""
    return (labels["teff"] < 3800) | (labels["teff"] > 7000) | (labels["mh"] < -1)


def _write_train(labels: pd.DataFrame) -> int:
    xp = pd.concat([pd.read_parquet(p) for p in sorted(BULK_PARTS.glob("*.parquet"))], ignore_index=True)
    df = labels.merge(xp.drop_duplicates("source_id"), on="source_id")
    df.to_parquet(TRAIN.with_suffix(".tmp"))
    TRAIN.with_suffix(".tmp").replace(TRAIN)  # never leave a half-written file for `train` to read
    return len(df)


# ---- the network -------------------------------------------------------------------------

MODEL = ROOT / "models" / "xp_mlp.pt"
NAMES = list(LABELS.values())


def spectrum_inputs(xp) -> np.ndarray:
    """Spectral SHAPE only: each spectrum scaled to unit length. The overall brightness depends on
    distance, which says nothing about the star itself (distance enters later, for luminosity)."""
    f = np.stack([np.asarray(x, dtype=np.float64) for x in xp])  # float64: squares can overflow float32
    return (f / np.linalg.norm(f, axis=1, keepdims=True)).astype(np.float32)


def _net(n_in: int, n_out: int):
    import torch.nn as nn
    # A plain multilayer perceptron. The last layer gives 2 numbers per label: the estimate and
    # log(variance), i.e. how unsure the network is about that particular star.
    return nn.Sequential(nn.Linear(n_in, 256), nn.GELU(), nn.Dropout(0.05),
                         nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.05),
                         nn.Linear(256, 128), nn.GELU(),
                         nn.Linear(128, 2 * n_out))


def _gaussian_nll(out, y, mask):
    """-log likelihood of the true label under the predicted Gaussian; missing labels are skipped.
    Minimising it rewards being right AND being honest about the uncertainty."""
    import torch
    n = y.shape[1]
    mu, logvar = out[:, :n], out[:, n:].clamp(-12, 6)
    nll = 0.5 * (logvar + (y - mu) ** 2 / torch.exp(logvar))
    return (nll * mask).sum() / mask.sum()


def train(epochs: int = 80):
    import torch
    from scipy.spatial import cKDTree
    torch.manual_seed(0)
    df = pd.read_parquet(TRAIN)
    X = spectrum_inputs(df["xp"])
    Y = df[NAMES].to_numpy(dtype=np.float32)
    print(f"{len(df)} stars; labels present: " +
          ", ".join(f"{n} {np.isfinite(Y[:, i]).mean():.0%}" for i, n in enumerate(NAMES)), flush=True)

    test = (df["source_id"] % 5 == 0).to_numpy()  # same held-out rule as masses.py
    rng = np.random.default_rng(0)
    val = ~test & (rng.random(len(df)) < 0.1)    # for early stopping only
    fit = ~test & ~val

    # Standardise inputs (per wavelength) and labels (per label) so every number is ~N(0, 1).
    x_mu, x_sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    with np.errstate(all="ignore"):  # a label with no values (or one value) must not make NaNs
        y_mu = np.nan_to_num(np.nanmean(Y[fit], 0))
        y_sd = np.nan_to_num(np.nanstd(Y[fit], 0), nan=1.0)
    y_sd[y_sd == 0] = 1.0
    Xs, Ys = (X - x_mu) / x_sd, (Y - y_mu) / y_sd
    M = np.isfinite(Ys).astype(np.float32)
    Ys = np.nan_to_num(Ys)
    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    net = _net(X.shape[1], len(NAMES))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    xf, yf, mf = t(Xs[fit]), t(Ys[fit]), t(M[fit])
    xv, yv, mv = t(Xs[val]), t(Ys[val]), t(M[val])
    best, best_state = np.inf, None
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(xf)).split(512):
            opt.zero_grad()
            loss = _gaussian_nll(net(xf[idx]), yf[idx], mf[idx])
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = _gaussian_nll(net(xv), yv, mv).item()
        if v < best:
            best, best_state = v, {k: w.clone() for k, w in net.state_dict().items()}
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d}  validation loss {v:.3f}", flush=True)
    net.load_state_dict(best_state)

    # Held-out report: typical error (robust scatter) and whether the +-1 sigma claims are honest.
    net.eval()
    with torch.no_grad():
        out = net(t(Xs[test])).numpy()
    n = len(NAMES)
    mu, sig = out[:, :n] * y_sd + y_mu, np.sqrt(np.exp(out[:, n:].clip(-12, 6))) * y_sd
    print("held-out:   label   typical error   within +-1 sigma (ideal 68%)")
    for i, name in enumerate(NAMES):
        ok = np.isfinite(Y[test, i])
        r = mu[ok, i] - Y[test][ok, i]
        scatter = 1.4826 * np.median(np.abs(r - np.median(r)))
        print(f"  {name:>8}   {scatter:10.3f}   {np.mean(np.abs(r) <= sig[ok, i]):.0%}")

    # Where training spectra live (10 principal components): used to refuse unfamiliar spectra.
    u, s, vt = np.linalg.svd(Xs[fit][::5], full_matrices=False)
    pcs = vt[:10]
    proj = Xs[fit] @ pcs.T
    nn_dist, _ = cKDTree(proj).query(proj[::20], k=2)
    MODEL.parent.mkdir(exist_ok=True)
    torch.save({"state": net.state_dict(), "x_mu": x_mu, "x_sd": x_sd, "y_mu": y_mu, "y_sd": y_sd,
                "names": NAMES, "pcs": pcs, "support": proj.astype(np.float32),
                "max_dist": float(np.quantile(nn_dist[:, 1], 0.99) * 3)}, MODEL)
    print(f"saved {MODEL}")


def predict(xp) -> pd.DataFrame:
    """Labels for a list of XP coefficient vectors (55 BP + 55 RP): columns <name>, <name>_lo, <name>_hi (+-1 sigma).
    Spectra unlike anything in training (white dwarfs, quasars...) get NaN, not a guess."""
    import torch
    from scipy.spatial import cKDTree
    # weights_only: a .pt file is a pickle, and a full pickle load can run any code hidden in the file. Only
    # tensors plus the numpy arrays we saved (normalization, support points) are allowed to be rebuilt.
    safe = [np.ndarray, np.dtype, np._core.multiarray._reconstruct] + [getattr(np.dtypes, n) for n in np.dtypes.__all__]
    with torch.serialization.safe_globals(safe):
        m = torch.load(db.asset(MODEL), weights_only=True)
    net = _net(len(m["x_mu"]), len(m["names"]))
    net.load_state_dict(m["state"])
    net.eval()
    Xs = (spectrum_inputs(xp) - m["x_mu"]) / m["x_sd"]
    with torch.no_grad():
        out = net(torch.from_numpy(Xs.astype(np.float32))).numpy()
    n = len(m["names"])
    mu = out[:, :n] * m["y_sd"] + m["y_mu"]
    sig = np.sqrt(np.exp(out[:, n:].clip(-12, 6))) * m["y_sd"]
    dist, _ = cKDTree(m["support"]).query(Xs @ m["pcs"].T, k=1)
    known = dist <= m["max_dist"]
    res = {}
    for i, name in enumerate(m["names"]):
        res[name] = np.where(known, mu[:, i], np.nan)
        res[f"{name}_lo"] = np.where(known, mu[:, i] - sig[:, i], np.nan)
        res[f"{name}_hi"] = np.where(known, mu[:, i] + sig[:, i], np.nan)
    return pd.DataFrame(res)


def apply():
    from amateurastro import db
    con = db.connect()
    ids = [r[0] for r in con.execute("SELECT source_id FROM stars WHERE source_id > 0 AND phot_g_mean_mag < 17.65")]
    rows = []
    for k in range(0, len(ids), BATCH):
        print(f"XP spectra for cached stars {k}-{k + BATCH} of {len(ids)}...", flush=True)
        xp = xp_continuous(ids[k:k + BATCH])
        lab = predict(xp["xp"])
        for name in NAMES:
            rows.append(pd.DataFrame({"source_id": xp["source_id"], "param": name, "value": lab[name],
                                      "lo": lab[f"{name}_lo"], "hi": lab[f"{name}_hi"], "method": "xp_mlp"}))
    res = pd.concat(rows).dropna(subset=["value"])
    with con:
        con.execute("DELETE FROM star_params WHERE method = 'xp_mlp'")
    db.upsert(con, "star_params", res)
    print(f"{res['source_id'].nunique()} of {len(ids)} cached stars got XP labels")


if __name__ == "__main__":
    cmd = {"fetch_bulk": fetch_bulk, "fetch_rare": fetch_rare, "train": train, "apply": apply}[sys.argv[1]]
    cmd(*sys.argv[2:])
