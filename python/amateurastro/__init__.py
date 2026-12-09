"""Predict what you can about a star from whatever you know about it.

    import amateurastro as amast
    amast.star("Proxima Cen")        # by name (needs internet)
    amast.star(teff=5772, lum=1.0)   # by numbers
"""
from amateurastro.pipeline import characterize, star, summary

__all__ = ["star", "characterize", "summary"]
