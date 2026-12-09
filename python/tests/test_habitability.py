from amateurastro.habitability import hz_au, zone


def test_solar_system():
    inner, outer = hz_au(5772, 1.0)
    assert 0.94 < inner < 0.96 and 1.66 < outer < 1.69  # Kopparapu's values for the Sun
    assert [zone(a, 5772, 1.0) for a in (0.72, 1.0, 5.2)] == ["too hot", "habitable", "too cold"]


def test_red_dwarf_and_out_of_range():
    assert zone(0.0485, 2900, 0.00155) == "habitable"  # Proxima Cen b
    assert hz_au(9600, 40) is None  # Vega: too hot for the formula
