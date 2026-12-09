"""Predict what you can about a star from whatever you know about it.

    import amateurastro as amast
    amast.star("Proxima Cen")        # by name (needs internet)
    amast.star(teff=5772, lum=1.0)   # by numbers
    amast.app()                      # open the desktop app (needs Java 25+)
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("amateurastro")
except PackageNotFoundError:  # running from a source folder that was never installed
    __version__ = "0+unknown"

from amateurastro.app import app
from amateurastro.pipeline import characterize, star, summary

__all__ = ["star", "characterize", "summary", "app"]
