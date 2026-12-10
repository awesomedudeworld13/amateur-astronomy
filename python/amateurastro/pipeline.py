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

from amateurastro import describe, mist

TEFF_SUN = 5772.0
MBOL_SUN = 4.74

# Gaia DR3 bolometric correction for the G band, BC_G = sum a_i (Teff - 5772)^i
# (Andrae et al. 2018, the same polynomial Gaia's FLAME uses; valid 3300-8000 K).
_BC_HOT = (6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15)   # 4000-8000 K
_BC_COOL = (1.749e+00, 1.977e-03, 3.737e-07, -8.966e-11, -4.183e-14)  # 3300-4000 K
# (a3, a4 as in Gaia's FLAME documentation; checked against Mamajek: within ~0.1 mag, joins at 3300 and 4000 K)

# Red dwarfs below 3300 K: Mamajek's dwarf table (M3.5V-M9.5V), BC_G = Mbol - M_G.
_T_COOL = (2350, 2380, 2420, 2570, 2630, 2680, 2740, 2810, 2930, 3060, 3110, 3210, 3270)
_BC_G_COOL = (-2.73, -2.66, -2.48, -2.25, -2.36, -2.01, -1.92, -2.07, -1.63, -1.41, -1.30, -1.11, -1.05)


# Hot stars (Gaia's polynomial stops at 8000 K): Mamajek's dwarf table, A5V-O3V, Teff vs BC_V.
# For these stars G - V is within +-0.02 mag, so BC_G = BC_V.
_T_HOT = (8100, 8600, 9300, 9700, 10400, 10700, 12300, 14000, 15700, 17000, 18500, 20600, 24500,
          26000, 29000, 31400, 33300, 35100, 37100, 39500, 41400, 44900)
_BC_V_HOT = (0.00, -0.04, -0.14, -0.21, -0.36, -0.42, -0.73, -1.05, -1.34, -1.54, -1.77, -2.03, -2.44,
             -2.58, -2.83, -2.99, -3.11, -3.24, -3.41, -3.57, -3.76, -4.01)


def bc_g(teff: float) -> float | None:
    """Magnitudes to add to G to account for the light Gaia's band doesn't see. None outside 2350-44900 K."""
    if 2350 <= teff < 3300:
        return float(np.interp(teff, _T_COOL, _BC_G_COOL))
    if 8000 < teff <= 44900:
        return float(np.interp(teff, _T_HOT, _BC_V_HOT))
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
    if lo is not None and hi is not None:  # bumpy tables can push the best value just outside its own range
        lo, hi = min(lo, value), max(hi, value)
    return {"value": value, "lo": lo, "hi": hi, "method": method}


# fit_mass settings, calibrated on DEBCat eclipsing binaries (dynamical masses; Southworth 2015) on 2026-12-08,
# fitted on half the binaries, checked on the other half. Teff is trusted less than L because the models' own
# Teff scale is off by a few % for cool stars. Test half: median error 5.1% (was 6.3%), bias for stars below
# 1 M_sun -5.7% (was -11%), and the lo-hi range holds the true mass 67% of the time (was 31%).
FIT_SIG_LOGT = 0.02   # dex, ~5% in Teff
FIT_SIG_LOGL = 0.03   # dex, ~7% in L
MASS_FLOOR = 0.03     # dex, ~7%: how far the tracks themselves can be off; added to the mass range
MANN_ERR = 0.03  # Mann et al. 2019: 2-3% mass scatter for M dwarfs


def _log_sigma(param) -> float:
    """1-sigma of log10(value) from a param's lo/hi (0 if it has none)."""
    if param.get("lo") and param.get("hi") and param["lo"] > 0:
        return math.log10(param["hi"] / param["lo"]) / 2
    return 0.0


N_DRAWS = 2000  # Monte Carlo: redo the calculation for 2000 versions of the star, each input nudged by its error


def _draws(value, sigma, rng):
    return value + sigma * rng.standard_normal(N_DRAWS)


def _pct(draws):
    """(16th, 84th) percentile of the draws that worked; (None, None) when the inputs had no errors."""
    d = np.asarray(draws, dtype=float)  # None (no bolometric correction) becomes NaN
    d = d[np.isfinite(d)]
    if len(d) == 0 or d.max() == d.min():
        return None, None
    return float(np.percentile(d, 16)), float(np.percentile(d, 84))


# Inputs that only make sense above zero, and error bars that can't be negative. (Parallax can be
# negative: for faint far stars the measurement scatters below zero. Magnitudes and [M/H] can too.)
_POSITIVE = ("teff", "lum", "mass", "distance_pc")
_NON_NEGATIVE = ("teff_err", "parallax_error", "phot_g_mean_mag_error")
# Beyond anything real (hottest stars ~250,000 K, brightest ~10 million L_sun, single stars can't be measured
# past nearby galaxies, the Sun itself is magnitude -27). Past these the math overflows instead of answering.
_MAX = {"teff": 1e6, "lum": 1e8, "distance_pc": 1e7}
_MAGNITUDES = ("phot_g_mean_mag", "j_m", "ks_m", "w1mpro", "w2mpro", "w3mpro", "w4mpro")
XP_LEN = 110  # a Gaia XP spectrum: 55 BP + 55 RP coefficients


def _check(obs: dict) -> None:
    """ValueError for numbers no star can have (NaN, infinity, a negative temperature...), before they reach
    math.log10 or the C++ engine and come out as a crash or a silent garbage answer."""
    for k in INPUTS:
        v = obs.get(k)
        if v is None or k in ("young", "sp_type"):
            continue
        if k == "xp_coefficients":
            if len(v) != XP_LEN or not all(math.isfinite(x) for x in v):
                raise ValueError(f"xp_coefficients must be a Gaia XP spectrum: {XP_LEN} finite numbers (55 BP + 55 RP)")
            continue
        if not math.isfinite(v):
            raise ValueError(f"{k} must be a finite number, got {v!r}")
        if (k in _POSITIVE and v <= 0) or (k in _NON_NEGATIVE and v < 0):
            raise ValueError(f"{k} must be {'positive' if k in _POSITIVE else 'zero or more'}, got {v!r}")
        if v > _MAX.get(k, math.inf) or (k in _MAGNITUDES and abs(v) > 50):
            raise ValueError(f"{k} = {v!r} is beyond any real star: a typo?")
    if 0 < (obs.get("parallax") or 0) < 1000 / _MAX["distance_pc"]:
        raise ValueError(f"parallax = {obs['parallax']!r} mas puts the star farther than any single star can be measured")


def track_age(eng, mass: float, feh: float, teff: float, lum: float) -> float | None:
    """Age (yr) from where the star sits on its track, or None when its spot can't date it: red dwarfs sit
    still on the HR diagram for trillions of years, so the fit would call them older than the universe."""
    age = eng.locate(mass, feh, math.log10(teff), math.log10(lum)).age
    return age if age <= AGE_UNIVERSE else None


ASSUMED_AGE_YR = 5e9  # a typical Milky Way disk star; used only for light stars whose age is unknown
ASSUMED_AGE_NOTE = "Age unknown; assumed 5 Gyr (doesn't change the life stage of a star this light)."


def characterize(obs: dict) -> dict:
    """obs keys (all optional): xp_coefficients, teff, logg, mh, lum, mass, phot_g_mean_mag, bp_rp, parallax, distance_pc,
    a_g (dust dimming in G, mag), and 1-sigma errors teff_err (K), parallax_error (mas), phot_g_mean_mag_error (mag) for the lum/radius error bars.
    Young stars: young=True, or infrared magnitudes ks_m, w1mpro..w4mpro (a disk shows as an excess); j_m (2MASS J)
    then gives Teff and L from BP-RP + J."""
    _check(obs)
    p: dict[str, dict] = {}
    notes = []
    sources = obs.get("sources") or {}  # which values came from a catalogue; the rest are yours ("given")
    for k in ("teff", "logg", "mh", "lum", "mass"):
        if obs.get(k) is not None:
            p[k] = _p(obs[k], method=sources.get(k, "given"))

    if obs.get("xp_coefficients") is not None:  # spectrum -> temperature, gravity, composition
        from amateurastro import xp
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

    # Is it a newborn star? Either the caller says so, or warm dust from a disk shows in the infrared.
    from amateurastro import protostars
    if "teff" not in p and obs.get("sp_type"):  # a spectral type (e.g. from your own spectroscope) -> temperature
        t = describe.teff_from_type(obs["sp_type"])
        if t:  # +-5%: about one subtype; giants run a little cooler than dwarfs of the same type
            p["teff"] = _p(t, t * 0.95, t * 1.05, "spectral type (Mamajek)")
    young = bool(obs.get("young"))
    slope = protostars.spectral_index({k: obs[k] for k in protostars.BANDS if obs.get(k) is not None})
    if slope:
        cls = protostars.classify(slope[0])
        p["ir_slope"] = _p(slope[0], method=f"Ks + WISE spectral index: Class {cls}")
        if cls != "III":
            young = True
            notes.append(f"Infrared excess (Class {cls}): a young star with a dusty disk, so pre-main-sequence tracks are used.")
    if young and "teff" not in p and obs.get("bp_rp") is not None and obs.get("j_m") is not None and dist:
        tl = protostars.teff_lum(obs["bp_rp"], obs["j_m"], dist)
        if tl:
            p["teff"] = _p(tl[0], tl[0] - 270, tl[0] + 270, "BP-RP (young K/M star)")  # +-270 K: scatter vs spectra
            if "lum" not in p:
                p["lum"] = _p(tl[1], tl[1] / 10 ** 0.16, tl[1] * 10 ** 0.16, "2MASS J + distance + BC_J")

    rng = np.random.default_rng(0)  # fixed seed: the same star always gets the same error bars
    teffs = lums = None
    if "teff" in p:
        t = p["teff"]
        s_t = obs.get("teff_err") or ((t["hi"] - t["lo"]) / 2 if t["lo"] is not None and t["hi"] is not None else 0.0)
        teffs = _draws(t["value"], s_t, rng)
    g = obs.get("phot_g_mean_mag")
    if g is not None and obs.get("a_g"):  # dust dims the star by a_g magnitudes; undo it
        g -= obs["a_g"]
        notes.append(f"Dust correction: {obs['a_g']:.2f} mag of dimming removed.")
    if "lum" not in p and "teff" in p and dist and g is not None:
        L = luminosity(g, dist, p["teff"]["value"])
        if L:
            s_plx = 0.0 if obs.get("distance_pc") else (obs.get("parallax_error") or 0.0)
            with np.errstate(divide="ignore"):  # a parallax draw of exactly 0 would mean infinite distance
                dists = 1000 / _draws(obs["parallax"], s_plx, rng) if s_plx else np.full(N_DRAWS, dist)
            gs = _draws(g, obs.get("phot_g_mean_mag_error") or 0.0, rng)
            # draws with a negative parallax (star "behind us") are thrown away as NaN
            lums = np.array([luminosity(gg, d, tt) if d > 0 else None for gg, d, tt in zip(gs, dists, teffs)], dtype=float)
            p["lum"] = _p(L, *_pct(lums), method="G + distance + BC_G")
        else:
            notes.append("No bolometric correction outside 2350-44900 K, so no luminosity.")
    if "lum" in p and "teff" in p:
        if lums is None:  # luminosity was given: only the temperature's error moves the radius
            lums = np.full(N_DRAWS, p["lum"]["value"])
        radii = [radius(lum, tt) if lum > 0 and tt > 0 else None for lum, tt in zip(lums, teffs)]
        p["radius"] = _p(radius(p["lum"]["value"], p["teff"]["value"]), *_pct(radii), method="Stefan-Boltzmann")

    eng = mist.engine()
    feh = p["mh"]["value"] if "mh" in p else 0.0
    age = None
    if young and "teff" in p and "lum" in p:
        # locate()/fit_mass prefer the main sequence (most stars are there); a known young star is not.
        pre = protostars.age_estimate(p["teff"]["value"], p["lum"]["value"])
        if pre:
            mass, age_myr, lo, hi = pre
            p.setdefault("mass", _p(mass, *protostars.mass_range(p["teff"]["value"], p["lum"]["value"]),
                                    "pre-main-sequence tracks"))
            p["age_myr"] = _p(age_myr, lo, hi, "pre-main-sequence tracks")
            age = age_myr * 1e6
            feh = 0.0  # note: the young-star grid is solar-metal only; nearby young stars are close to solar
        else:
            notes.append("Marked young, but it sits on the main sequence or far from the young-star tracks: "
                         "treated as an ordinary star.")
    # Red dwarfs: Mann et al. 2019 calibrated mass against infrared brightness (2MASS Ks) on real binary
    # orbits, good to ~2-3%. The MIST tracks run ~11% low below 0.6 M_sun, so this wins when Ks is known.
    ks = obs.get("ks_m")
    red = (obs.get("bp_rp") or 0) > 1.6 or ("teff" in p and p["teff"]["value"] < 4000)
    if "mass" not in p and not young and ks is not None and dist and red:
        from amateurastro import masses
        abs_ks = ks - 5 * math.log10(dist / 10)
        if 4.5 < abs_ks < 11:  # the relation's calibrated range (about 0.08-0.7 M_sun)
            m = float(masses.mann_mass(abs_ks))
            p["mass"] = _p(m, m * (1 - MANN_ERR), m * (1 + MANN_ERR), "Mann 2019 (M_Ks)")
    # ...and without Ks, the machine-learning mass (trained on Mann masses) beats those low-running tracks
    ml_ok = all(obs.get(k) is not None for k in ("phot_g_mean_mag", "bp_rp", "parallax"))
    if "mass" not in p and "teff" in p and "lum" in p and not (red and not young and ml_ok):
        s_t = math.hypot(FIT_SIG_LOGT, _log_sigma(p["teff"]))  # the star's own errors add to the model's
        s_l = math.hypot(FIT_SIG_LOGL, _log_sigma(p["lum"]))
        f = eng.fit_mass(feh, math.log10(p["teff"]["value"]), math.log10(p["lum"]["value"]), s_t, s_l)
        if f.ok:
            # widen each side by the tracks' own error, in quadrature (log space)
            lo = f.mass * 10 ** -math.hypot(math.log10(f.mass / f.mass_lo), MASS_FLOOR)
            hi = f.mass * 10 ** math.hypot(math.log10(f.mass_hi / f.mass), MASS_FLOOR)
            p["mass"] = _p(f.mass, lo, hi, "fit_mass (MIST tracks)")
            age = f.age
            if "mh" not in p and not young:
                notes.append("Metals [M/H] unknown, so assumed the same as the Sun's. Metal-poor stars are hotter "
                             "and brighter for their mass, so if you know it, give mh= (it can shift mass and age "
                             "a lot).")
            if "age_myr" not in p and age <= AGE_UNIVERSE:  # every track passing near the star votes on the age
                p["age_myr"] = _p(age / 1e6, f.age_lo / 1e6, min(f.age_hi, AGE_UNIVERSE) / 1e6,
                                  "fit_mass (MIST tracks)")
    if "mass" not in p and ml_ok and obs["parallax"]:
        from amateurastro import masses
        try:
            m = masses.predict(pd.DataFrame([{k: obs[k] for k in ("parallax", "phot_g_mean_mag", "bp_rp")}])).iloc[0]
        except OSError as e:  # model file missing and couldn't be downloaded
            notes.append(f"Mass model unavailable ({e}); skipped the photometric mass.")
        else:
            if not np.isnan(m["mass"]):
                p["mass"] = _p(float(m["mass"]), float(m["mass_lo"]), float(m["mass_hi"]), "ml_photometry")

    state = None
    if "mass" in p:
        mass = p["mass"]["value"]
        try:
            if age is None and "teff" in p and "lum" in p:
                age = track_age(eng, mass, feh, p["teff"]["value"], p["lum"]["value"])
            if age is not None and age > AGE_UNIVERSE:  # fit_mass's age has the same red-dwarf problem
                age = None
            if age is None and mass < 0.9:
                age = ASSUMED_AGE_YR
                notes.append(ASSUMED_AGE_NOTE)
            if age is not None:
                state = eng.state(mass, feh, age)
            else:
                notes.append("Age unknown, so no life stage: add temperature and luminosity (or brightness and "
                             "distance) to place it on its track.")
        except ValueError:  # mass outside the MIST grid
            lo_m, hi_m = eng.min_mass(), eng.max_mass()
            notes.append(f"No life stage: the evolution models cover {lo_m:g} to {hi_m:g} times the Sun's mass, "
                         f"and this star is {'lighter' if mass < lo_m else 'heavier'}.")
    elif "teff" in p and "lum" in p:  # enough data, but no normal star looks like this
        t, lum = p["teff"]["value"], p["lum"]["value"]
        if t < 2600:
            notes.append("Too cool for a hydrogen-burning star: probably a brown dwarf (below ~0.08 M_sun), "
                         "which the star tracks don't cover.")
        elif t > 5000 and lum < 0.01:
            notes.append("Hot but very faint: probably a white dwarf (a dead star's core), which the star tracks "
                         "don't cover.")
        else:
            notes.append("This temperature and luminosity fit no star track; check the inputs.")
    else:
        notes.append("Not enough data for a mass: need a spectrum or temperature, plus brightness and distance.")
    seen, g_from = obs, None
    if obs.get("phot_g_mean_mag") is None and all(k in p for k in ("teff", "lum", "distance_pc")):
        bc = bc_g(p["teff"]["value"])  # luminosity() backwards: how bright it looks from here
        if bc is not None:
            g = (MBOL_SUN - 2.5 * math.log10(p["lum"]["value"]) - bc
                 + 5 * math.log10(p["distance_pc"]["value"] / 10))
            seen, g_from = {**obs, "phot_g_mean_mag": g}, "luminosity + distance, ignoring dust"
    looks = describe.look(p, seen, young)
    if g_from and "v_mag" in looks:
        looks["v_mag_from"] = g_from
    return {"params": p, "state": state, "feh": feh, "notes": notes, "looks": looks}


PHASES = {-1: "pre-main sequence", 0: "main sequence", 2: "red giant branch",
          3: "core helium burning", 4: "early AGB", 5: "thermally pulsing AGB",
          6: "post-AGB", 9: "Wolf-Rayet", -99: "end of track"}

# Stars born above ~8 M_sun end in core collapse; lighter ones shed their envelopes and leave a white dwarf.
# note: 8-10 M_sun is a grey zone in reality (super-AGB stars, electron-capture supernovae); 8 matches risk.py.
MASSIVE = 8.0
# Hypergiants sit just under the Humphreys-Davidson limit (no cool star stays above ~630,000 L_sun, log L 5.8):
# the known yellow and red ones have log L ~5.4-5.9. note: the real definition is spectroscopic (class Ia-0),
# so luminosity is only a proxy; Deneb (5.3) stays a supergiant, rho Cas (5.7) becomes a hypergiant.
HYPER_LOGL = 5.5
# MIST phases 2-5 mean something else in a massive star: it never has an AGB. After core helium it burns
# carbon, then heavier elements, each faster, and the track ends at carbon exhaustion, years before collapse.
_MASSIVE_PHASES = {2: "hydrogen burning in a shell around the core", 3: "burning helium in its core",
                   4: "burning carbon and heavier elements (the last stage before core collapse)"}
_MASSIVE_PHASES[5] = _MASSIVE_PHASES[4]


def stage(phase: int, init_mass: float | None = None, teff: float | None = None,
          logL: float | None = None) -> str:
    """Life-stage name. Massive stars get supergiant/hypergiant names instead of MIST's low-mass ones."""
    if phase == -99:
        if init_mass is not None and init_mass >= MASSIVE:
            return "core collapse: a supernova (or straight to a black hole for some of the heaviest)"
        return "the end of its life: it sheds its outer layers and leaves a white dwarf"
    if init_mass is None or init_mass < MASSIVE or phase not in _MASSIVE_PHASES:
        return PHASES.get(phase, str(phase))
    giant = "hypergiant" if logL is not None and logL >= HYPER_LOGL else "supergiant"
    if teff is not None:  # the colour classes astronomers use for supergiants
        giant = ("red " if teff < 5000 else "yellow " if teff < 7500 else "blue ") + giant
    return f"{giant}, {_MASSIVE_PHASES[phase]}"


def fate(st, init_mass: float) -> str:
    """How and when the star's life ends, from its modelled lifetime."""
    left = max(st.lifetime - st.age, 0.0)
    if init_mass >= MASSIVE:
        return f"core collapse (a supernova) in about {_years(left)}"
    return f"becomes a white dwarf in about {_years(left)}"

# label and unit for each parameter, for summary()
_LABELS = {"teff": ("Temperature", "K"), "lum": ("Luminosity", "x the Sun"), "radius": ("Radius", "x the Sun"),
           "mass": ("Mass", "x the Sun"), "age_myr": ("Age", "million years"), "distance_pc": ("Distance", "parsecs"),
           "logg": ("Surface gravity (log g)", ""), "mh": ("Metals [M/H]", "(0 = same as the Sun)"),
           "ir_slope": ("Infrared slope", "")}


# plain words for summary(); anything not listed is shown as is
_METHODS = {"given": "your input", "parallax": "Gaia parallax", "Stefan-Boltzmann": "temperature + luminosity",
            "G + distance + BC_G": "brightness + distance", "ml_photometry": "machine-learning model (brightness + color)",
            "fit_mass (MIST tracks)": "stellar evolution models (MIST)", "xp_mlp": "Gaia spectrum model",
            "Mann 2019 (M_Ks)": "infrared brightness (Mann et al. 2019)",
            "spectral type (Mamajek)": "spectral type"}


def _num(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3g}"


def _years(y: float) -> str:
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if y >= size:
            return f"{y / size:.3g} {word} years"
    return f"{y:.0f} years"


def _age_line(v: dict, st) -> str:
    """Main-sequence stars barely change for billions of years, so their age is really a range: lead with it."""
    best, lo, hi = v["value"] * 1e6, v["lo"], v["hi"]
    from_ = f"  [from: {_METHODS.get(v['method'], v['method'])}]"
    if lo is None or hi is None:
        return f"Age: about {_years(best)}{from_}"
    a, b = _years(lo * 1e6), _years(hi * 1e6)
    if a.split(" ", 1)[1] == b.split(" ", 1)[1]:  # "516 million years", "688 million years" -> "516 and 688 million years"
        a = a.split(" ", 1)[0]
    if st is not None and st.phase == 0:
        return f"Age: somewhere between {a} and {b} (best guess {_years(best)}){from_}"
    return f"Age: about {_years(best)}, likely {a} to {b}{from_}"


def summary(result: dict) -> str:
    """star()/characterize() result -> readable text. Use: print(amast.summary(amast.star("Vega")))"""
    lines = []
    st = result.get("state")
    for k, v in result["params"].items():
        if k == "age_myr":
            lines.append(_age_line(v, st))
            continue
        label, unit = _LABELS.get(k, (k, ""))
        text = f"{label}: {_num(v['value'])} {unit}".rstrip()
        if v.get("lo") is not None and v.get("hi") is not None:
            text += f", likely {_num(v['lo'])} to {_num(v['hi'])}"
        lines.append(f"{text}  [from: {_METHODS.get(v['method'], v['method'])}]")
    if st is not None:
        m0 = result["params"].get("mass", {}).get("value", st.mass)  # initial mass: st.mass shrinks with age
        now = stage(st.phase, m0, 10 ** st.logTeff, st.logL)
        lines.append(f"Life stage: {now}" if "age_myr" in result["params"] else
                     f"Life stage: {now}, about {_years(st.age)} old")
        if st.next_phase_in and st.next_phase_in > 0:
            nxt = stage(st.next_phase, m0)
            if st.mass < 0.25 and st.next_phase == 2:  # fully mixed: it burns all its hydrogen, never swells up
                nxt = "the end of its hydrogen (it never becomes a red giant: it heats up, then fades to a white dwarf)"
            lines.append(f"Next: {nxt} in about {_years(st.next_phase_in)}")
        if st.alive and st.next_phase != -99:  # when -99 is next, the line above already says it
            lines.append(f"End: {fate(st, m0)}")
    lk = result.get("looks") or {}
    if "spectral_type" in lk:
        words = lk["type_words"] if lk["type_words"] not in ("", lk["spectral_type"]) else ""
        lines.append(f"Spectral type: {lk['spectral_type']}{f' ({words})' if words else ''}  [from: temperature"
                     f"{' + gravity' if words else ''}]")
    if "catalog_type" in lk:
        lines.append(f"Catalogued type: {lk['catalog_type']}  [from: SIMBAD, measured from its spectrum]"
                     if lk.get("catalog_type_from") == "SIMBAD" else f"Spectral type: {lk['catalog_type']}  [from: your input]")
    if "color" in lk:
        lines.append(f"Color: {lk['color']} ({lk['color_hex']})")
    if "see_with" in lk:
        src = f"  [from: {lk['v_mag_from']}]" if "v_mag_from" in lk else ""
        lines.append(f"Brightness: magnitude {lk['v_mag']:.1f}; to see it: {lk['see_with']}{src}")
    if "constellation" in lk:
        lines.append(f"Constellation: {lk['constellation']}")
    if "elements" in lk:
        found = ", ".join(f"{describe.ELEMENT_NAMES[k]} ({v['lines']})" for k, v in lk["elements"].items())
        lines.append(f"Elements found in its spectrum (lines used): {found}  [from: Gaia RVS spectrum]")
    lines += [f"Emission: {e}" for e in lk.get("emission", [])]
    if "lines" in lk:
        lines.append("Lines to look for:")
        lines += [f"  - {x}" for x in lk["lines"]]
    lines += [f"Note: {n}" for n in result.get("notes", [])]
    return "\n".join(lines)


# Within ~100 pc the Sun sits in a dust-poor bubble; Gaia's per-star dust estimate is noisier than the
# real dimming there, so it's only used for farther stars.
DUST_FREE_PC = 100
AGE_UNIVERSE = 13.8e9  # yr: no star is older

# Gaia columns that are measurements (not Gaia's own model outputs like FLAME mass), passed to characterize()
_GAIA_OBS = ("phot_g_mean_mag", "bp_rp", "parallax", "teff", "logg", "mh")


# every input star()/characterize() understands
INPUTS = ("teff", "logg", "mh", "lum", "mass", "phot_g_mean_mag", "bp_rp", "parallax", "distance_pc", "a_g",
          "teff_err", "parallax_error", "phot_g_mean_mag_error", "young", "j_m", "ks_m",
          "w1mpro", "w2mpro", "w3mpro", "w4mpro", "xp_coefficients", "sp_type", "ra", "dec")

# everyday names accepted too: star(temperature=5772, luminosity=1)
ALIASES = {"temperature": "teff", "luminosity": "lum", "distance": "distance_pc", "metallicity": "mh",
           "feh": "mh", "gravity": "logg", "magnitude": "phot_g_mean_mag", "color": "bp_rp", "colour": "bp_rp",
           "spectral_type": "sp_type"}


def star(name: str | None = None, **known) -> dict:
    """The library's front door: predict what you can about a star from whatever you know.

    star("Proxima Cen")                    # looks it up: SIMBAD name -> Gaia DR3 measurements
    star(teff=5772, lum=1.0)               # just numbers (any characterize() key, see its docstring)
    star("Tau Ceti", mh=-0.5)              # your numbers override the catalogue's
    """
    known = {ALIASES.get(k, k): v for k, v in known.items()}
    unknown = [k for k in known if k not in INPUTS]
    if unknown:  # a typo would otherwise be silently ignored
        import difflib
        hints = [f"{k!r} (did you mean {m[0]!r}?)" if (m := difflib.get_close_matches(k, INPUTS + tuple(ALIASES), 1)) else repr(k)
                 for k in unknown]
        raise TypeError(f"unknown input {', '.join(hints)}. Valid inputs: {', '.join(INPUTS)}")
    for k, v in known.items():  # "5772" typed as text -> 5772.0
        if k not in ("young", "xp_coefficients", "sp_type") and v is not None and not isinstance(v, (int, float)):
            try:
                known[k] = float(v)
            except (TypeError, ValueError):
                raise TypeError(f"{k} should be a number, got {v!r}") from None
    if not name and not known:
        raise TypeError('give a star name, e.g. star("Tau Ceti"), or numbers, e.g. star(teff=5772, lum=1.0)')
    obs = {}
    missed = None  # a note when part of the archive data couldn't be fetched
    if name:
        from amateurastro import ingest
        hit = ingest.simbad_lookup([name])
        if hit.empty:
            raise ValueError(f"SIMBAD doesn't know {name!r}")
        gid = hit["gaia_dr3_id"].iloc[0]
        if pd.isna(gid):
            raise ValueError(f"{name!r} has no Gaia DR3 counterpart (too bright for Gaia?); pass its numbers instead")
        try:
            row = ingest.gaia_by_id([int(gid)]).iloc[0]
        except Exception as e:  # ESA's archive is down or flaky (its error can be a whole web page)
            why = "down for maintenance" if "maintenance" in str(e).lower() else f"{type(e).__name__}: {str(e)[:100]}"
            raise RuntimeError(f"The Gaia archive isn't answering right now ({why}). Try again later, or give the "
                               "star's numbers instead.") from None
        obs = {k: float(row[k]) for k in _GAIA_OBS if pd.notna(row.get(k))}
        obs.update({k: float(row[k]) for k in ("ra", "dec") if pd.notna(row.get(k))})
        for k in ("sp_type", "otype"):  # SIMBAD's measured spectral type and object type
            if str(hit[k].iloc[0]).strip():
                obs[k] = str(hit[k].iloc[0]).strip()
        obs["sp_type_from"] = "SIMBAD"
        obs["source_id"] = str(int(gid))
        obs["sources"] = {k: "Gaia DR3" for k in _GAIA_OBS if k in obs}  # labels; your own numbers say "given"
        try:
            ex = ingest.extras(int(gid))  # dust + 2MASS infrared
        except Exception as e:  # archive hiccup: go on without them rather than fail, but say so
            ex = {}
            missed = (f"Couldn't fetch Gaia's dust and infrared data ({type(e).__name__}), so no dust correction or "
                      "infrared mass; try again later for a better answer.")
        if not (obs.get("parallax", 0) > 0 and 1000 / obs["parallax"] > DUST_FREE_PC):
            ex.pop("a_g", None)
        obs.update(ex)
    if "sp_type" in known:
        obs.pop("sp_type_from", None)  # the type is yours now, not SIMBAD's
    for k in known:  # a value you give replaces the catalogue's, and is labelled as yours
        obs.get("sources", {}).pop(k, None)
    obs.update(known)
    r = characterize(obs)
    if missed:
        r["notes"].append(missed)
    r["inputs"] = obs
    return r
