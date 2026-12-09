import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from amateurastro import xp  # noqa: E402


LAM_NM = np.arange(336, 1021, 6)  # any fixed-length vector works; the real input is 110 coefficients


def _blackbody(teff):
    lam = LAM_NM * 1e-9
    return 1 / (lam ** 5 * (np.exp(6.626e-34 * 2.998e8 / (lam * 1.381e-23 * teff)) - 1))


def test_network_learns_temperature_from_spectrum_shape(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 3000
    teff = rng.uniform(3500, 8000, n)
    df = pd.DataFrame({"source_id": np.arange(n) * 7 + 1, "xp": [(_blackbody(t) * rng.uniform(0.1, 10)).tolist()
                                                                   for t in teff]})
    for name in xp.NAMES:
        df[name] = np.nan if name != "teff" else teff
    df["logg"] = 4.4  # constant labels are fine; missing ones (NaN) must be skipped, not crash
    df["mh"] = rng.normal(0, 0.2, n)
    monkeypatch.setattr(xp, "TRAIN", tmp_path / "t.parquet")
    monkeypatch.setattr(xp, "MODEL", tmp_path / "m.pt")
    df.to_parquet(xp.TRAIN)
    xp.train(epochs=15)

    out = xp.predict([_blackbody(5772), _blackbody(4000) * 3])
    assert out["teff"][0] == pytest.approx(5772, abs=300)
    assert out["teff"][1] == pytest.approx(4000, abs=300)
    assert (out["teff_lo"] < out["teff"]).all() and (out["teff"] < out["teff_hi"]).all()
    weird = xp.predict([np.where(LAM_NM < 600, 5.0, 0.01)])  # a step function: no star looks like this
    assert np.isnan(weird["teff"][0])
