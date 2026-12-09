"""What a star looks like to an amateur: its spectral type, its color, the lines in its spectrum, how to
see it and where. All of it follows from numbers the pipeline already has (temperature, gravity,
brightness, position), plus what the catalogues measured for named stars."""
import math
import re

import numpy as np

# Mamajek's dwarf sequence (Pecaut & Mamajek 2013, updated 2022): temperature -> spectral type
_SPT = ((2350, "M9.5"), (2380, "M9"), (2420, "M8.5"), (2570, "M8"), (2630, "M7.5"), (2680, "M7"), (2740, "M6.5"),
        (2810, "M6"), (2930, "M5.5"), (3060, "M5"), (3110, "M4.5"), (3210, "M4"), (3270, "M3.5"), (3430, "M3"),
        (3470, "M2.5"), (3560, "M2"), (3620, "M1.5"), (3660, "M1"), (3770, "M0.5"), (3850, "M0"), (3930, "K9"),
        (3990, "K8"), (4100, "K7"), (4300, "K6"), (4440, "K5"), (4600, "K4"), (4830, "K3"), (5100, "K2"),
        (5170, "K1"), (5270, "K0"), (5380, "G9"), (5480, "G8"), (5550, "G7"), (5600, "G6"), (5660, "G5"),
        (5680, "G4"), (5720, "G3"), (5770, "G2"), (5860, "G1"), (5930, "G0"), (5990, "F9.5"), (6050, "F9"),
        (6180, "F8"), (6280, "F7"), (6350, "F6"), (6550, "F5"), (6670, "F4"), (6750, "F3"), (6820, "F2"),
        (7020, "F1"), (7220, "F0"), (7400, "A9"), (7590, "A8"), (7760, "A7"), (7910, "A6"), (8100, "A5"),
        (8250, "A4"), (8600, "A3"), (8800, "A2"), (9300, "A1"), (9700, "A0"), (10400, "B9.5"), (10700, "B9"),
        (12300, "B8"), (14000, "B7"), (14500, "B6"), (15700, "B5"), (16400, "B4"), (17000, "B3"),
        (18500, "B2.5"), (20600, "B2"), (24500, "B1.5"), (26000, "B1"), (29000, "B0.5"), (31400, "B0"),
        (31900, "O9.5"), (33300, "O9"), (34300, "O8.5"), (35100, "O8"), (36100, "O7.5"), (37100, "O7"),
        (38300, "O6.5"), (39500, "O6"), (40500, "O5.5"), (41400, "O5"), (42900, "O4"), (44900, "O3"))

# Luminosity class from surface gravity (log g): big puffed-up stars have weak gravity at the surface.
# ponytail: one set of cuts for all temperatures; hot giants (B III, log g ~3.5) come out as IV.
_CLASSES = ((3.9, "V", "main-sequence dwarf"), (3.5, "IV", "subgiant"), (2.0, "III", "giant"),
            (1.0, "II", "bright giant"), (-9, "I", "supergiant"))
WHITE_DWARF_LOGG = 6.5


def spectral_type(teff: float, logg: float | None = None) -> tuple[str, str] | None:
    """(type, plain words), e.g. ("G2V", "main-sequence dwarf"), from temperature and gravity.
    None outside 2350-44900 K. Without log g, no luminosity class."""
    if logg is not None and not math.isfinite(logg):  # NaN would match no class below
        logg = None
    if logg is not None and logg >= WHITE_DWARF_LOGG:
        return "white dwarf", "white dwarf"
    if not 2350 <= teff <= 44900:  # (False for NaN too)
        return None
    sp = min(_SPT, key=lambda r: abs(math.log(r[0] / teff)))[1]
    if logg is None:
        return sp, ""
    _, cls, words = next(c for c in _CLASSES if logg >= c[0])
    return sp + cls, words


def teff_from_type(sp_type: str) -> float | None:
    """Temperature for a spectral type you measured yourself, e.g. "K3" or "G2V" -> 4830 or 5770 K."""
    if not isinstance(sp_type, str):
        return None
    m = re.match(r"\s*([OBAFGKM])\s*(\d(?:\.\d)?)?", sp_type[:20].upper())
    if not m:
        return None
    want = m.group(1) + (m.group(2) or "5")
    if want.endswith(".0"):
        want = want[:-2]
    hits = [t for t, s in _SPT if s == want] or [t for t, s in _SPT if s == want.split(".")[0]]
    return float(hits[0]) if hits else None


# ---- color: a blackbody at the star's temperature, through the eye's color response ----------------------

def _lobe(x, mu, s1, s2):
    return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)


def color_hex(teff: float) -> str:
    """The star's color as a screen color, e.g. "#fff4ea" for the Sun: Planck's law at its temperature,
    weighted by the eye's CIE 1931 color response (Wyman, Sloan & Shirley 2013 fit), shown in sRGB."""
    nm = np.arange(380.0, 781.0, 5.0)
    lam = nm * 1e-9
    planck = 1 / (lam ** 5 * (np.exp(0.0143877 / (lam * teff)) - 1))  # shape only: constants cancel
    x = 1.056 * _lobe(nm, 599.8, 37.9, 31.0) + 0.362 * _lobe(nm, 442.0, 16.0, 26.7) - 0.065 * _lobe(nm, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(nm, 568.8, 46.9, 40.5) + 0.286 * _lobe(nm, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(nm, 437.0, 11.8, 36.0) + 0.681 * _lobe(nm, 459.0, 26.0, 13.8)
    X, Y, Z = (planck * x).sum(), (planck * y).sum(), (planck * z).sum()
    rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ [X, Y, Z]
    rgb = np.clip(rgb / rgb.max(), 0, 1)  # brightest channel = full; brightness itself isn't a color
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{round(c * 255):02x}" for c in srgb)


def color_name(teff: float) -> str:
    """The traditional color words astronomers use for each temperature."""
    for limit, name in ((30000, "blue"), (10000, "blue-white"), (7500, "white"), (6000, "yellowish white"),
                        (5200, "yellow"), (3700, "orange")):
        if teff >= limit:
            return name
    return "red"


# ---- spectral lines -----------------------------------------------------------------------------------

# Strongest absorption lines by spectral class, with wavelengths in nanometres for amateur spectroscopes.
LINES = {
    "O": ["ionized helium (He II) at 468.6 and 541.1 nm",
          "neutral helium (He I) at 447.1 and 587.6 nm",
          "hydrogen Balmer lines, weak (H-beta 486.1, H-alpha 656.3 nm)"],
    "B": ["neutral helium (He I) at 447.1, 587.6 and 667.8 nm, strongest around B2",
          "hydrogen Balmer lines, growing stronger (H-delta 410.2, H-gamma 434.0, H-beta 486.1, H-alpha 656.3 nm)",
          "ionized magnesium (Mg II) at 448.1 nm and ionized silicon (Si II) at 634.7 and 637.1 nm"],
    "A": ["hydrogen Balmer lines, the strongest of any type (H-delta 410.2, H-gamma 434.0, H-beta 486.1, "
          "H-alpha 656.3 nm)",
          "ionized calcium (Ca II) K line at 393.4 nm, weak",
          "ionized magnesium (Mg II) at 448.1 nm and ionized iron (Fe II)"],
    "F": ["hydrogen Balmer lines, weaker than in A stars (H-beta 486.1, H-alpha 656.3 nm)",
          "ionized calcium (Ca II) H and K at 396.8 and 393.4 nm, strong",
          "iron and other metals (Fe I, Fe II, chromium, titanium)",
          "the G band of the CH molecule at 430.8 nm, starting to show"],
    "G": ["ionized calcium (Ca II) H and K at 396.8 and 393.4 nm, very strong",
          "the G band of the CH molecule at 430.8 nm",
          "sodium D lines (Na I) at 589.0 and 589.6 nm",
          "the magnesium b triplet (Mg I) at 516.7-518.4 nm",
          "many neutral iron lines (Fe I), e.g. 527.0 nm",
          "hydrogen Balmer lines, weak (H-beta 486.1, H-alpha 656.3 nm)"],
    "K": ["neutral metals, strong: calcium (Ca I) at 422.7 nm and many iron lines (Fe I)",
          "sodium D (Na I) at 589.0 and 589.6 nm, and magnesium b (Mg I) at 516.7-518.4 nm",
          "ionized calcium (Ca II) H and K at 396.8 and 393.4 nm",
          "hydrogen, very weak",
          "titanium oxide (TiO) bands starting in late K (K5 and cooler): 476.1 and 495.4 nm"],
    "M": ["titanium oxide (TiO) molecular bands, deeper in cooler stars: edges at 476.1, 495.4, 516.7, 544.8, "
          "615.9 and 705.4 nm",
          "vanadium oxide (VO) bands in the coolest (M7 and later)",
          "neutral calcium (Ca I) at 422.7 nm, sodium D (Na I) at 589.0 and 589.6 nm, potassium (K I) at "
          "766.5 and 769.9 nm",
          "hydrogen, almost gone"],
}
EARTH_LINES = "Every spectrum taken from the ground also shows oxygen bands from Earth's air at 687 and 759 nm."

# SIMBAD object types that mean bright emission lines
_EMISSION_TYPES = {
    "Em*": "an emission-line star: bright lines, usually hydrogen (H-alpha at 656.3 nm)",
    "Be*": "a Be star: a fast-spinning hot star with a gas disk, so hydrogen shines in emission (H-alpha 656.3 nm)",
    "Ae*": "a Herbig Ae/Be star: a young hot star with a disk; hydrogen emission (H-alpha 656.3 nm)",
    "TT*": "a T Tauri star: a newborn star still pulling in gas; H-alpha (656.3 nm) and often Ca II H and K "
           "in emission",
    "Y*O": "a young star: H-alpha emission (656.3 nm) is likely",
    "WR*": "a Wolf-Rayet star: broad, bright emission lines of helium, carbon or nitrogen",
    "BY*": "a BY Draconis variable: a spotted, magnetically active star; H-alpha and Ca II H and K often in emission",
    "Fl*": "a flare star: H-alpha (656.3 nm) emission, much stronger during flares",
    "Er*": "an eruptive variable: emission lines during outbursts",
}


def emission(sp_type: str | None = None, otype: str | None = None, young: bool = False) -> list[str]:
    """Plain-language reasons to expect emission (bright) lines."""
    out = []
    if otype in _EMISSION_TYPES:
        out.append(f"Catalogued as {_EMISSION_TYPES[otype]}.")
    # an "e" right after the type and class ("M7.5e", "B2Ve", "M4.5Ve") marks emission lines
    if isinstance(sp_type, str) and re.match(r"^[OBAFGKM][\d.]*(?:I{1,3}|IV|V|VI)?[ab]?e", sp_type[:40]) and not out:
        out.append(f"Its catalogued type {sp_type} has an 'e': emission lines seen, usually hydrogen "
                   "(H-alpha at 656.3 nm).")
    if young and not out:
        out.append("A young star with a dusty disk: H-alpha (656.3 nm) emission is likely.")
    return out


# Gaia RVS (Recio-Blanco et al. 2023): element abundances measured from absorption lines
ELEMENTS = {"fem": ("Fe", "iron"), "mgfe": ("Mg", "magnesium"), "sife": ("Si", "silicon"),
            "cafe": ("Ca", "calcium"), "tife": ("Ti", "titanium"), "sfe": ("S", "sulfur"),
            "crfe": ("Cr", "chromium"), "nife": ("Ni", "nickel"), "zrfe": ("Zr", "zirconium"),
            "cefe": ("Ce", "cerium"), "ndfe": ("Nd", "neodymium"), "nfe": ("N", "nitrogen")}
ELEMENT_NAMES = dict(ELEMENTS.values())  # "Mg" -> "magnesium"


# ---- seeing it ----------------------------------------------------------------------------------------

def v_mag(g: float, bp_rp: float | None) -> float:
    """Johnson V (what star charts list) from Gaia G and BP-RP (Riello et al. 2021); V ~ G without a color."""
    if bp_rp is None or not -0.5 < bp_rp < 5:
        return g
    c = bp_rp
    return g + 0.02704 - 0.01424 * c + 0.2156 * c ** 2 - 0.01426 * c ** 3


def see_with(v: float) -> str:
    for limit, how in ((3, "naked eye, even from a city"), (6, "naked eye, under a dark sky"),
                       (9, "binoculars"), (12.5, "a small telescope (100-150 mm)"),
                       (15, "a large amateur telescope (250 mm or more) or a camera")):
        if v <= limit:
            return how
    return "a camera on a telescope (long exposures)"


def constellation(ra: float, dec: float) -> str:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    return str(SkyCoord(ra * u.deg, dec * u.deg).get_constellation())


# ---- all together -------------------------------------------------------------------------------------

def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def look(p: dict, obs: dict, young: bool = False) -> dict:
    """Everything above that the available numbers allow. p = characterize()'s params, obs = its inputs."""
    out = {}
    teff = p["teff"]["value"] if "teff" in p else None
    logg = p["logg"]["value"] if "logg" in p else None
    if logg is None and "mass" in p and "radius" in p and p["mass"]["value"] > 0 and p["radius"]["value"] > 0:
        # g = G M / R^2; the Sun's log g is 4.438
        logg = 4.438 + math.log10(p["mass"]["value"]) - 2 * math.log10(p["radius"]["value"])
    if teff is not None:
        st = spectral_type(teff, logg)
        if st and p["teff"]["method"] != "spectral type (Mamajek)":  # don't read your own type back to you
            out["spectral_type"], out["type_words"] = st
        out["color"] = color_name(teff)
        out["color_hex"] = color_hex(teff)
    if isinstance(obs.get("sp_type"), str) and obs["sp_type"].strip():
        out["catalog_type"] = obs["sp_type"].strip()[:40]
        if obs.get("sp_type_from"):
            out["catalog_type_from"] = obs["sp_type_from"]
    # lines: from the measured type when there is one, else the estimate
    letter = (out.get("catalog_type") or out.get("spectral_type") or " ")[0]
    if letter in LINES and out.get("spectral_type") != "white dwarf":
        out["lines"] = LINES[letter]
    em = emission(obs.get("sp_type"), obs.get("otype"), young)
    if em:
        out["emission"] = em
    if obs.get("abundances"):
        out["elements"] = obs["abundances"]
    if _finite(obs.get("phot_g_mean_mag")):
        out["v_mag"] = round(v_mag(obs["phot_g_mean_mag"], obs.get("bp_rp")), 2)
        out["see_with"] = see_with(out["v_mag"])
    if _finite(obs.get("ra")) and _finite(obs.get("dec")) and -90 <= obs["dec"] <= 90:
        out["constellation"] = constellation(obs["ra"], obs["dec"])
    return out
