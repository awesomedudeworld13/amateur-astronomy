from amateurastro.pipeline import characterize

SUN = {"teff": 5772, "phot_g_mean_mag": 4.67, "distance_pc": 10}  # the Sun seen from 10 pc


def test_errors_give_error_bars():
    p = characterize({**SUN, "teff_err": 50})["params"]
    assert 0.8 < p["lum"]["value"] < 1.25
    assert p["lum"]["lo"] < p["lum"]["value"] < p["lum"]["hi"]
    assert p["radius"]["lo"] < p["radius"]["value"] < p["radius"]["hi"]


def test_no_errors_no_error_bars():
    p = characterize(SUN)["params"]
    assert p["lum"]["lo"] is None and p["lum"]["hi"] is None and p["radius"]["lo"] is None


def test_worse_parallax_wider_bars():
    star = {"teff": 5772, "phot_g_mean_mag": 9.67, "parallax": 10.0}  # same star at 100 pc
    def width(err):
        lum = characterize({**star, "parallax_error": err})["params"]["lum"]
        return lum["hi"] - lum["lo"]
    assert width(1.0) > width(0.1) > 0


BP_TAU = {"bp_rp": 1.636, "j_m": 9.098, "parallax": 1000 / 127.4}  # Gaia DR3 + 2MASS; spectra say 1.6-4 Myr


def test_young_star_gets_pre_main_sequence_age():
    r = characterize({**BP_TAU, "young": True})
    assert r["state"].phase == -1  # still contracting toward the main sequence
    assert 1 < r["params"]["age_myr"]["value"] < 5
    m = r["params"]["mass"]
    assert m["lo"] <= m["value"] <= m["hi"]


def test_disk_in_infrared_means_young():
    # magnitudes with spectral index -1 (a Class II disk), as in test_protostars.mags_for
    import math
    from amateurastro.protostars import BANDS
    disk = {k: -2.5 * math.log10(w ** 0 / z) for k, (w, z) in BANDS.items()}
    r = characterize({**BP_TAU, **disk})
    assert "Class II" in r["params"]["ir_slope"]["method"] and r["state"].phase == -1


# Eclipsing-binary stars with dynamical masses (DEBCat, Southworth 2015): name, true mass, log Teff, log L
DEBCAT = [("HS Aur", 0.900, 3.728, -0.13), ("V1094 Tau", 1.096, 3.767, 0.32), ("BW Aqr", 1.488, 3.799, 0.79),
          ("TZ Men", 2.487, 4.017, 1.63), ("V760 Sco", 4.98, 4.228, 2.82), ("V578 Mon", 14.541, 4.477, 4.33)]


def test_masses_match_eclipsing_binaries():
    """Real truth, not labels: masses from Teff + L within ~15%, and the 16-84% range mostly holds the truth."""
    hits = 0
    for name, true, log_t, log_l in DEBCAT:
        m = characterize({"teff": 10 ** log_t, "lum": 10 ** log_l})["params"]["mass"]
        assert abs(m["value"] / true - 1) < 0.15, name
        hits += m["lo"] <= true <= m["hi"]
    assert hits >= 3  # ~68% expected


def test_hot_star_gets_luminosity_and_mass():
    # Regulus-like B8 dwarf: 12300 K, G = 1.4, 24.3 pc -> L ~ 140-300 L_sun, mass ~ 3-4 M_sun
    p = characterize({"teff": 12300, "phot_g_mean_mag": 1.4, "distance_pc": 24.3})["params"]
    assert 100 < p["lum"]["value"] < 400 and 2.5 < p["mass"]["value"] < 5


def test_off_track_objects_are_named():
    assert "brown dwarf" in characterize({"teff": 2000, "lum": 1e-4})["notes"][0]
    assert "white dwarf" in characterize({"teff": 10000, "lum": 1e-3})["notes"][0]
    assert "Age unknown" in characterize({"mass": 2.0})["notes"][0]


def test_given_luminosity_radius_bars_from_teff_only():
    p = characterize({"teff": 5772, "lum": 1.0, "teff_err": 100})["params"]
    assert p["lum"]["lo"] is None  # a given value keeps no invented error
    assert p["radius"]["lo"] < 1.0 < p["radius"]["hi"]


def test_star_front_door_with_numbers():
    import amateurastro
    r = amateurastro.star(teff=5772, lum=1.0)
    assert r["inputs"] == {"teff": 5772, "lum": 1.0}
    assert 0.9 < r["params"]["mass"]["value"] < 1.1


def test_dust_correction_brightens_the_star():
    from amateurastro import pipeline
    base = {"teff": 5772, "phot_g_mean_mag": 10.0, "parallax": 2.0}
    plain = pipeline.characterize(base)["params"]["lum"]["value"]
    dusty = pipeline.characterize({**base, "a_g": 1.0})["params"]["lum"]["value"]
    assert abs(dusty / plain - 10 ** 0.4) < 1e-6  # 1 mag of dust = 2.5x the light


def test_red_dwarf_mass_from_mann_relation():
    # Barnard's star: Ks 4.524, parallax 546.98 mas; measured mass 0.162 M_sun
    m = characterize({"ks_m": 4.524, "parallax": 546.98, "bp_rp": 2.83, "phot_g_mean_mag": 8.19})["params"]["mass"]
    assert m["method"].startswith("Mann") and m["lo"] < 0.162 < m["hi"]


def test_summary_is_readable_text():
    import amateurastro as amast
    text = amast.summary(amast.star(teff=5772, lum=1.0))
    assert "Mass: 0.95" in text and "Life stage: main sequence" in text


def test_star_catches_beginner_mistakes():
    import pytest
    import amateurastro as amast
    with pytest.raises(TypeError, match="did you mean 'teff'"):
        amast.star(tef=5772)
    with pytest.raises(TypeError, match="should be a number"):
        amast.star(teff="abc")
    with pytest.raises(TypeError, match="give a star name"):
        amast.star()
    r = amast.star(temperature="5772", luminosity=1)   # everyday names, number typed as text
    assert r["params"]["teff"]["value"] == 5772.0


def test_no_star_is_older_than_the_universe():
    r = characterize({"teff": 3050, "lum": 0.0017})  # red dwarf: its HR position can't date it
    assert r["state"].age <= 13.8e9
    assert any("Age unknown" in n for n in r["notes"])


def test_red_dwarf_luminosity_from_brightness():
    from amateurastro.pipeline import luminosity
    assert abs(luminosity(8.195, 1.83, 3228) / 0.00346 - 1) < 0.15        # Barnard's star (Mann 2015), below 3300 K
    assert abs(luminosity(9.29, 10, 3560) / 10 ** -1.54 - 1) < 0.15      # an M2 dwarf (Mamajek), 3300-4000 K


def test_typo_of_everyday_name_gets_a_hint():
    import pytest
    from amateurastro import star
    with pytest.raises(TypeError, match="did you mean 'temperature'"):
        star(temprature=5000)


def test_looks_for_a_sunlike_star():
    from amateurastro import star
    lk = star(temperature=5772, luminosity=1.0)["looks"]
    assert lk["spectral_type"] == "G2V" and lk["color"] == "yellow"
    assert any("Ca II" in x for x in lk["lines"])


def test_your_spectral_type_gives_a_temperature():
    from amateurastro import star
    r = star(spectral_type="K3V", magnitude=6, distance=10)
    assert r["params"]["teff"]["value"] == 4830
    assert "spectral_type" not in r["looks"]          # not read back to you
    assert "catalog_type_from" not in r["looks"]      # and not called SIMBAD's


def test_describe_pieces():
    from amateurastro import describe as d
    assert d.color_hex(6500)[:3] == "#ff" and d.color_hex(30000).endswith("ff")   # white-ish, blue
    assert d.spectral_type(4300, 2.0)[0] == "K6III" and d.spectral_type(10000, 8)[0] == "white dwarf"
    assert d.emission("M4.5Ve") and not d.emission("K1.5IIIFe-0.5")               # "Fe" is iron, not emission
    assert d.see_with(5.5).startswith("naked eye") and d.see_with(8) == "binoculars"
    assert d.constellation(217.43, -62.68) == "Centaurus"                          # Proxima


def test_range_always_holds_the_value():
    from amateurastro.pipeline import _p
    assert _p(1.0, 1.1, 2.0)["lo"] == 1.0


def test_main_sequence_age_is_a_range():
    from amateurastro import star, summary
    r = star(teff=5344, lum=0.52, mh=-0.52)          # Tau Ceti: published ages 5.8-10 Gyr
    a = r["params"]["age_myr"]
    assert a["lo"] < 5800 and a["hi"] > 9000
    assert "somewhere between" in summary(r)
    assert not any("Metals" in n for n in r["notes"])  # metals were given


def test_impossible_inputs_are_refused():
    import pytest
    nan, inf = float("nan"), float("inf")
    for bad in ({"teff": -5, "lum": 1}, {"teff": 5772, "lum": 0}, {"teff": nan, "lum": 1},
                {**SUN, "distance_pc": inf}, {"mass": -1}, {"xp_coefficients": [nan] * 110}):
        with pytest.raises(ValueError):
            characterize(bad)
    characterize({**SUN, "parallax": -2.0, "mh": -1.5})  # negative parallax and metals are real data


def test_missing_archive_extras_are_mentioned(monkeypatch):
    import pandas as pd
    from amateurastro import ingest
    from amateurastro.pipeline import star
    monkeypatch.setattr(ingest, "simbad_lookup", lambda names: pd.DataFrame([dict(
        name="X", main_id="X", otype="*", sp_type="G2V", gaia_dr3_id=4000000000000000001)]))
    monkeypatch.setattr(ingest, "gaia_by_id", lambda ids: pd.DataFrame([dict(
        phot_g_mean_mag=9.67, bp_rp=0.82, parallax=10.0, teff=5772.0, logg=4.44, mh=0.0, ra=10.0, dec=10.0)]))
    def down(sid):
        raise ConnectionError("timed out")
    monkeypatch.setattr(ingest, "extras", down)
    r = star("X")
    assert "mass" in r["params"] and any("dust" in n and "infrared" in n for n in r["notes"])


def test_massive_stars_are_supergiants_not_agb():
    from amateurastro.pipeline import stage, summary
    assert stage(4, 5.0) == "early AGB"  # low and intermediate mass: MIST's names stand
    assert stage(3, 19.0, 3600, 5.1) == "red supergiant, burning helium in its core"
    assert stage(3, 40.0, 4800, 5.9).startswith("red hypergiant")  # past the Humphreys-Davidson limit
    assert stage(2, 15.0, 25000, 4.7).startswith("blue supergiant")
    assert "last stage before core collapse" in stage(4, 19.0)
    assert stage(-99, 19.0).startswith("core collapse") and "white dwarf" in stage(-99, 1.0)
    text = summary(characterize({"teff": 3600, "lum": 1.26e5, "distance_pc": 168}))  # Betelgeuse
    assert "Life stage: red supergiant" in text and "AGB" not in text
    assert "End: core collapse (a supernova) in about" in text
    assert "End: becomes a white dwarf" in summary(characterize({"teff": 5772, "lum": 1.0}))


def test_luminosity_and_distance_say_how_bright_it_looks():
    r = characterize({"teff": 6170, "distance_pc": 549.45, "lum": 45000})  # no magnitude given
    lk = r["looks"]
    assert "see_with" in lk and lk["v_mag_from"].startswith("luminosity + distance")
    back = characterize({"teff": 6170, "distance_pc": 549.45, "phot_g_mean_mag": lk["v_mag"]})
    assert abs(back["params"]["lum"]["value"] / 45000 - 1) < 0.05  # same star both ways (no colour: V = G)
