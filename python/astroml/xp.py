"""Stellar labels and chemical composition from Gaia XP spectra.

    python -m astroml.xp fetch   # APOGEE DR17 labels + Gaia XP spectra for ~60k stars -> data/train/
    python -m astroml.xp train   # PyTorch network: spectrum -> Teff, logg, [M/H], [alpha/M], [X/Fe]
    python -m astroml.xp apply   # labels for every cached star with an XP spectrum -> star_params

Gaia XP spectra: every star brighter than G = 17.65 has a low-resolution spectrum from Gaia's blue
(BP) and red (RP) prisms, 336-1020 nm. "Sampled" = flux at 343 wavelengths, 2 nm apart.
APOGEE DR17: a high-resolution infrared spectrograph that measured Teff, logg and the abundances of
~20 elements for ~650k stars. It is the teacher: the network learns to read APOGEE's answers off
Gaia's much blurrier spectra, so it can then do it for the ~220 million stars APOGEE never observed.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PARTS = ROOT / "data" / "train" / "xp_parts"
TRAIN = ROOT / "data" / "train" / "xp_apogee.parquet"
VIZIER_SERVER = "vizier.cfa.harvard.edu"  # CDS's own VizieR returns 404 (like SIMBAD did)
N_TRAIN = 60_000
BATCH = 500  # Gaia DataLink allows 5000 per request, but big ones get dropped when it is busy
WAVELENGTH_NM = np.arange(336, 1021, 2)  # XP sampled grid, 343 points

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
    df = df.dropna(subset=["Teff", "logg", "[M/H]"])
    df = df.sort_values("SNR", ascending=False).drop_duplicates("GaiaEDR3")
    out = pd.DataFrame({"source_id": df["GaiaEDR3"].astype("int64"), "phot_g_mean_mag": df["Gmag"],
                        "bp_rp": df["BPmag"] - df["RPmag"], "parallax": df["plx"]})
    for c, name in LABELS.items():
        out[name] = df[c].to_numpy()
        out[f"{name}_err"] = df[f"e_{c}"].to_numpy()
    return out.reset_index(drop=True)


def _parse(v) -> np.ndarray:
    """XP arrays arrive as text like '(1.0e-17, 2.0e-17, ...)' in the CSV."""
    if isinstance(v, str):
        return np.array(v.strip("()[]").split(","), dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


def xp_sampled(ids) -> pd.DataFrame:
    """Gaia XP sampled spectra (W/m^2/nm at WAVELENGTH_NM) for up to 5000 source_ids."""
    from astroquery.gaia import Gaia
    tries = 10  # Gaia's spectra service (DataLink) can be down for hours: back off up to 10 min
    for attempt in range(tries):
        try:
            res = Gaia.load_data(ids=[int(i) for i in ids], retrieval_type="XP_SAMPLED",
                                 data_structure="DATAMODEL_GAIA", data_release="Gaia DR3", format="csv")
            break
        except Exception as e:
            if attempt == tries - 1:
                raise
            wait = min(600, 30 * 2 ** attempt)
            print(f"  failed ({str(e)[:80].strip()}), retrying in {wait}s", flush=True)
            time.sleep(wait)
    rows = []
    for tables in res.values():
        for t in tables:
            t = t.to_table() if hasattr(t, "to_table") else t
            for r in t:
                rows.append((int(r["source_id"]), _parse(r["flux"])))
    return pd.DataFrame(rows, columns=["source_id", "flux"])


def fetch():
    t0 = time.time()
    print("APOGEE DR17 labels...", flush=True)
    labels = apogee()
    print(f"  {len(labels)} good stars with a Gaia id ({time.time() - t0:.0f}s)", flush=True)
    sample = labels.sample(min(N_TRAIN, len(labels)), random_state=1).reset_index(drop=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(sample), BATCH):
        part = PARTS / f"batch_{k // BATCH:03d}.parquet"
        if part.exists():  # resumable: the archive is flaky and this takes ~1-2 h
            continue
        print(f"XP spectra {k}-{k + BATCH} of {len(sample)}...", flush=True)
        xp = xp_sampled(sample["source_id"].iloc[k:k + BATCH])
        xp["flux"] = xp["flux"].map(lambda a: a.tolist())
        xp.to_parquet(part)
        n = _write_train(sample)  # after every batch, so `train` can start on what's there so far
        print(f"  {len(xp)} spectra, {n} in the training file ({time.time() - t0:.0f}s)", flush=True)
    print(f"{_write_train(sample)} stars with labels + spectra -> {TRAIN}")


def _write_train(sample: pd.DataFrame) -> int:
    xp = pd.concat([pd.read_parquet(p) for p in sorted(PARTS.glob("batch_*.parquet"))], ignore_index=True)
    df = sample.merge(xp, on="source_id")  # stars without an XP spectrum drop out here
    df.to_parquet(TRAIN.with_suffix(".tmp"))
    TRAIN.with_suffix(".tmp").replace(TRAIN)  # never leave a half-written file for `train` to read
    return len(df)


# ---- the network -------------------------------------------------------------------------

MODEL = ROOT / "models" / "xp_mlp.pt"
NAMES = list(LABELS.values())


def spectrum_inputs(flux) -> np.ndarray:
    """Spectral SHAPE only: each spectrum divided by its own mean. The overall brightness depends on
    distance, which says nothing about the star itself (distance enters later, for luminosity)."""
    f = np.stack([np.asarray(x, dtype=np.float32) for x in flux])
    return f / f.mean(axis=1, keepdims=True)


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
    X = spectrum_inputs(df["flux"])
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
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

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


def predict(flux) -> pd.DataFrame:
    """Labels for a list of XP sampled spectra: columns <name>, <name>_lo, <name>_hi (+-1 sigma).
    Spectra unlike anything in training (white dwarfs, quasars...) get NaN, not a guess."""
    import torch
    from scipy.spatial import cKDTree
    m = torch.load(MODEL, weights_only=False)
    net = _net(len(m["x_mu"]), len(m["names"]))
    net.load_state_dict(m["state"])
    net.eval()
    Xs = (spectrum_inputs(flux) - m["x_mu"]) / m["x_sd"]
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
    from astroml import db
    con = db.connect()
    ids = [r[0] for r in con.execute("SELECT source_id FROM stars WHERE source_id > 0 AND phot_g_mean_mag < 17.65")]
    rows = []
    for k in range(0, len(ids), BATCH):
        print(f"XP spectra for cached stars {k}-{k + BATCH} of {len(ids)}...", flush=True)
        xp = xp_sampled(ids[k:k + BATCH])
        lab = predict(xp["flux"])
        for name in NAMES:
            rows.append(pd.DataFrame({"source_id": xp["source_id"], "param": name, "value": lab[name],
                                      "lo": lab[f"{name}_lo"], "hi": lab[f"{name}_hi"], "method": "xp_mlp"}))
    res = pd.concat(rows).dropna(subset=["value"])
    with con:
        con.execute("DELETE FROM star_params WHERE method = 'xp_mlp'")
    db.upsert(con, "star_params", res)
    print(f"{res['source_id'].nunique()} of {len(ids)} cached stars got XP labels")


if __name__ == "__main__":
    {"fetch": fetch, "train": train, "apply": apply}[sys.argv[1]]()
