import pytest

from amateurastro import mist

stellar_engine = pytest.importorskip("amateurastro.stellar_engine", reason="build cpp/ first")


def test_sun_and_one_myr_sim():
    eng = mist.engine()
    assert eng.metallicities() == pytest.approx([-1.0, -0.5, -0.25, 0.0, 0.25, 0.5])
    sun = eng.state(1.0, 0.0, 4.57e9)
    assert sun.phase == 0 and abs(sun.logL) < 0.1
    sim = eng.evolve(1.0, 0.0, 4.57e9)  # defaults: +1 Myr, 100 steps
    assert len(sim) == 101 and sim[-1].age == pytest.approx(4.571e9)


def test_out_of_grid_is_value_error():
    with pytest.raises(ValueError):
        mist.engine().state(1000.0, 0.0, 1e6)


def test_shrink_eep_format():
    eep = ("# header\n#  star_age  star_mass  log_L  log_Teff  log_R  phase  extra\n"
           "  1.0E+003  1.0E+000  2.0E-001  3.6E+000  1.1E+000  -1.0E+000  9\n")
    assert mist.shrink_eep(eep) == ["1 1000 1 0.2 3.6 1.1 -1"]
