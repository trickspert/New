"""Turn coordinates into human-readable place names.

Offline (default): the bundled GeoNames city table from ``reverse_geocoder``.
It always works, needs no internet, and is also used to look up the country
code of thousands of candidate points at once.

Online (optional): OpenStreetMap Nominatim for a full address-style name.
Nominatim's usage policy allows max 1 request/second, which we respect.
"""

from __future__ import annotations

import threading
import time
from functools import lru_cache

import numpy as np

from .geo import haversine_km

_rg_lock = threading.Lock()
_rg_ready = False


def _rg_search(coords):
    global _rg_ready
    import reverse_geocoder as rg

    with _rg_lock:  # the first call builds a KD-tree; keep it single-threaded
        res = rg.search(coords, mode=1, verbose=False)
        _rg_ready = True
    return res


@lru_cache(maxsize=512)
def country_name(cc: str) -> str:
    try:
        import pycountry

        c = pycountry.countries.get(alpha_2=cc)
        if c is not None:
            return getattr(c, "common_name", None) or c.name
    except Exception:
        pass
    return cc or "Unknown"


def country_codes(lats, lons) -> list[str]:
    """ISO-3166 alpha-2 code of the nearest known place for each point."""
    coords = [(float(a), float(b)) for a, b in zip(np.asarray(lats), np.asarray(lons))]
    if not coords:
        return []
    return [r.get("cc", "") for r in _rg_search(coords)]


def offline_place(lat: float, lon: float) -> dict:
    r = _rg_search([(float(lat), float(lon))])[0]
    dist = float(haversine_km(lat, lon, float(r["lat"]), float(r["lon"])))
    parts = [r.get("name"), r.get("admin1"), country_name(r.get("cc", ""))]
    label = ", ".join(p for p in parts if p)
    if dist >= 15:
        label = f"~{dist:.0f} km from {label}"
    else:
        label = f"near {label}"
    return {"label": label, "country_code": r.get("cc", ""), "nearest_town_km": dist}


class _Nominatim:
    def __init__(self, user_agent: str):
        from geopy.geocoders import Nominatim

        self._geo = Nominatim(user_agent=user_agent, timeout=6)
        self._last = 0.0
        self._lock = threading.Lock()

    def reverse(self, lat: float, lon: float, zoom: int = 10):
        with self._lock:
            wait = 1.05 - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                loc = self._geo.reverse((lat, lon), zoom=zoom, language="en")
            finally:
                self._last = time.monotonic()
        return loc.address if loc else None


class PlaceNamer:
    """Names places offline, optionally upgraded with OpenStreetMap Nominatim."""

    def __init__(self, online: bool = False, user_agent: str = "geofinder-photo-locator/1.0"):
        self.online = online
        self._nom = None
        self._user_agent = user_agent

    def describe(self, lat: float, lon: float, zoom: int = 10) -> dict:
        place = offline_place(lat, lon)
        if self.online:
            try:
                if self._nom is None:
                    self._nom = _Nominatim(self._user_agent)
                address = self._nom.reverse(lat, lon, zoom=zoom)
                if address:
                    place["address"] = address
            except Exception as exc:  # network down, rate-limited, etc.
                place["address_error"] = str(exc)
        return place
