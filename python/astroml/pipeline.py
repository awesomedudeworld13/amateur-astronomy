"""Observations -> a complete star: temperature, composition, luminosity, radius, mass, age, future.

    characterize({"xp_coefficients": [...55 BP + 55 RP...], "phot_g_mean_mag": 9.1, "parallax": 25.0})

Give it whatever is known; it fills the rest, best source first, and says where each number came from:
  Teff, logg, [M/H], abundances   given  >  XP spectrum network (xp.py)
  luminosity L                    given  >  apparent G + distance + bolometric correction(Teff)
  radius R                        Stefan-Boltzmann: L = 4 pi R^2 sigma Teff^4
  mass, age, life stage           given mass  >  fit_mass on MIST tracks (Teff, L, [M/H])
                                  >  photometry network (masses.py)
  future                          the C++ engine, from that mass and age
"""
import math

import numpy as np
import pandas as pd

from astroml import mist

TEFF_SUN = 5772.0
MBOL_SUN = 4.74

# Gaia DR3 bolometric correction for the G band, BC_G = sum a_i (Teff - 5772)^i
# (Andrae et al. 2018, the same polynomial Gaia's FLAME uses; valid 3300-8000 K).
_BC_HOT = (6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15)   # 4000-8000 K
_BC_COOL = (1.749e+00, 1.977e-03, 3.737e-07, -8.966e-08, -4.183e-11)  # 3300-4000 K


def bc_g(teff: float) -> float | None:
    """Magnitudes to add to G to account for the light Gaia's band doesn't see. None outside 3300-8000 K."""
    if not 3300 <= teff <= 8000:
        return None
    a = _BC_COOL if teff < 4000 else _BC_HOT
    x = teff - TEFF_SUN
    return sum(c * x ** i for i, c in enumerate(a))


def luminosity(g_mag: float, distance_pc: float, teff: float) -> float | None:
    """L in L_sun from apparent G magnitude, distance and temperature (dust ignored: fine within ~100 pc)."""
    bc = bc_g(teff)
    if bc is None or not distance_pc or distance_pc <= 0:
        return None
    abs_g = g_mag - 5 * math.log10(distance_pc / 10)
    return 10 ** (-0.4 * (abs_g + bc - MBOL_SUN))


def radius(lum: float, teff: float) -> float:
    """R in R_sun: L = R^2 (Teff/Teff_sun)^4 in solar units."""
    return math.sqrt(lum) / (teff / TEFF_SUN) ** 2


def _p(value, lo=None, hi=None, method=None):
    return {"value": value, "lo": lo, "hi": hi, "method": method}


def characterize(obs: dict) -> dict:
    """obs keys (all optional): xp_coefficients, teff, logg, mh, lum, mass, phot_g_mean_mag, bp_rp, parallax, distance_pc."""
    p: dict[str, dict] = {}
    notes = []
    for k in ("teff", "logg", "mh", "lum", "mass"):
        if obs.get(k) is not None:
            p[k] = _p(obs[k], method="given")

    if obs.get("xp_coefficients") is not None:  # spectrum -> temperature, gravity, composition
        from astroml import xp
        lab = xp.predict([obs["xp_coefficients"]]).iloc[0]
        if np.isnan(lab["teff"]):
            notes.append("The spectrum is unlike any training star (white dwarf? quasar? bad data?): not used.")
        else:
            for name in xp.NAMES:
                if name not in p and not np.isnan(lab[name]):
                    p[name] = _p(float(lab[name]), float(lab[f"{name}_lo"]), float(lab[f"{name}_hi"]), "xp_mlp")
            if "mh" not in p and "fe_h" in p:
                p["mh"] = p["fe_h"]

    dist = obs.get("distance_pc") or (1000 / obs["parallax"] if obs.get("parallax", 0) and obs["parallax"] > 0 else None)
    if dist:
        p["distance_pc"] = _p(dist, method="given" if obs.get("distance_pc") else "parallax")
    if "lum" not in p and "teff" in p and dist and obs.get("phot_g_mean_mag") is not None:
        L = luminosity(obs["phot_g_mean_mag"], dist, p["teff"]["value"])
        if L:  # note: no error propagation into L yet (Teff error -> BC, parallax error -> distance)
            p["lum"] = _p(L, method="G + distance + BC_G")
        else:
            notes.append("No bolometric correction outside 3300-8000 K, so no luminosity.")
    if "lum" in p and "teff" in p:
        p["radius"] = _p(radius(p["lum"]["value"], p["teff"]["value"]), method="Stefan-Boltzmann")

    eng = mist.engine()
    feh = p["mh"]["value"] if "mh" in p else 0.0
    age = None
    if "mass" not in p and "teff" in p and "lum" in p:
        f = eng.fit_mass(feh, math.log10(p["teff"]["value"]), math.log10(p["lum"]["value"]))
        if f.ok:
            p["mass"] = _p(f.mass, f.mass_lo, f.mass_hi, "fit_mass (MIST tracks)")
            age = f.age
    if "mass" not in p and obs.get("phot_g_mean_mag") is not None and obs.get("bp_rp") is not None and obs.get("parallax"):
        from astroml import masses
        m = masses.predict(pd.DataFrame([{k: obs[k] for k in ("parallax", "phot_g_mean_mag", "bp_rp")}])).iloc[0]
        if not np.isnan(m["mass"]):
            p["mass"] = _p(float(m["mass"]), float(m["mass_lo"]), float(m["mass_hi"]), "ml_photometry")

    state = None
    if "mass" in p:
        mass = p["mass"]["value"]
        try:
            if age is None and "teff" in p and "lum" in p:
                age = eng.locate(mass, feh, math.log10(p["teff"]["value"]), math.log10(p["lum"]["value"])).age
            if age is None and mass < 0.9:
                age = 5e9
                notes.append("Age unknown; assumed 5 Gyr (doesn't change the life stage of a star this light).")
            if age is not None:
                state = eng.state(mass, feh, age)
        except ValueError as e:  # mass outside the MIST grid
            notes.append(str(e))
    else:
        notes.append("Not enough data for a mass: need a spectrum or temperature, plus brightness and distance.")
    return {"params": p, "state": state, "feh": feh, "notes": notes}
