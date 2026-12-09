"""Habitable zone: the range of orbit distances where a rocky planet could keep liquid water.

    python -m amateurastro.habitability   # list cached planets orbiting inside their star's zone

Limits from Kopparapu et al. 2014 (conservative zone, 1 Earth-mass planet):
- inner edge, "runaway greenhouse": any closer and the oceans boil away;
- outer edge, "maximum greenhouse": any farther and even a thick CO2 sky can't stop freezing.
A cooler star's redder light heats a planet more efficiently, so the limits depend on Teff too.
"""
from amateurastro import db

# (sunlight at the edge for a Sun-like star, then polynomial terms in Teff - 5780 K)
INNER = (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15)
OUTER = (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)


def hz_au(teff: float, lum: float) -> tuple[float, float] | None:
    """(inner, outer) distance in AU for a star of `teff` K and `lum` L_sun.
    None outside 2600-7200 K, where the formula isn't valid."""
    if not 2600 <= teff <= 7200 or lum <= 0:
        return None
    t = teff - 5780
    # Light fades with distance squared, so distance = sqrt(luminosity / sunlight needed).
    inner, outer = ((lum / sum(c * t ** i for i, c in enumerate(edge))) ** 0.5 for edge in (INNER, OUTER))
    return inner, outer


def zone(orbit_au: float, teff: float, lum: float) -> str | None:
    """'too hot', 'habitable' or 'too cold'; None if the formula doesn't cover this star."""
    edges = hz_au(teff, lum)
    if edges is None:
        return None
    return "too hot" if orbit_au < edges[0] else "too cold" if orbit_au > edges[1] else "habitable"


if __name__ == "__main__":
    rows = db.connect().execute(
        "SELECT pl_name, pl_orbsmax, st_teff, st_lum, pl_rade, sy_dist FROM planets "
        "WHERE pl_orbsmax IS NOT NULL AND st_teff IS NOT NULL AND st_lum IS NOT NULL ORDER BY sy_dist")
    for name, a, teff, log_lum, radius, dist in rows:
        if zone(a, teff, 10 ** log_lum) == "habitable":  # the archive stores log10(L/L_sun)
            size = f"{radius:.1f} Earth radii" if radius else "size unknown"
            far = f"{dist:.1f} pc" if dist else "distance unknown"
            print(f"{name:25} {a:6.3f} AU  {size:18} {far}")
