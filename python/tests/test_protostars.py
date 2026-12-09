import math

import pandas as pd

from amateurastro import mist
from amateurastro.protostars import BANDS, age_estimate, classify, classify_all, spectral_index, teff_lum


def mags_for(alpha):
    """Magnitudes of a made-up source whose spectral index is exactly `alpha`."""
    return {k: -2.5 * math.log10(wave ** (alpha + 1) / zero) for k, (wave, zero) in BANDS.items()}


def test_index_recovers_slope_and_class():
    for alpha, name in ((1.0, "I"), (0.0, "flat"), (-1.0, "II"), (-2.7, "III")):
        got, n = spectral_index(mags_for(alpha))
        assert abs(got - alpha) < 1e-6 and n == 5 and classify(got) == name


def test_needs_a_long_wavelength():
    m = mags_for(-1.0)
    assert spectral_index({k: m[k] for k in ("ks_m", "w1mpro", "w2mpro")}) is None


def test_bad_bands_dropped_and_ids_stay_exact():
    row = {"source_id": 5853498713190525697, "ra": 217.4, "dec": -62.7, "parallax": 7.0,
           "ph_qual": "AAAU", "cc_flags": "0000", "ks_qual": "AAA", **mags_for(-1.0)}
    row["w4mpro"] = 0.0  # a non-detection ("U"): must not bend the fit
    out = classify_all(pd.DataFrame([row]))
    assert out.source_id[0] == 5853498713190525697 and out.n_bands[0] == 4 and out.yso_class[0] == "II"


def test_ages_match_the_engine():
    eng = mist.engine()
    for mass, age_myr in ((0.5, 2.0), (1.0, 10.0)):
        st = eng.state(mass, 0.0, age_myr * 1e6)
        got_mass, got_age, lo, hi = age_estimate(10 ** st.logTeff, 10 ** st.logL)
        assert abs(got_mass / mass - 1) < 0.15 and lo <= age_myr <= hi and 0.6 < got_age / age_myr < 1.6


def test_teff_lum_from_color_and_j():
    # BP Tau (Gaia DR3 BP-RP, 2MASS J, parallax distance). Herczeg & Hillenbrand 2014 spectra give
    # 3810 K and log L = -0.21 to -0.49
    teff, lum = teff_lum(1.636, 9.098, 127.4)
    assert 3800 < teff < 4300 and -0.6 < math.log10(lum) < 0.0
    assert teff_lum(0.5, 9.0, 100.0) is None  # too hot for the table
    assert teff_lum(2.0, float("nan"), 100.0) is None


def test_no_age_for_main_sequence_or_missing_data():
    assert age_estimate(5772, 1.0) is None  # the Sun
    assert age_estimate(float("nan"), 1.0) is None
