"""Read GPS coordinates and capture info embedded in a photo's EXIF data.

If a phone or camera wrote GPS tags, that is the exact location and beats any
model guess. Messaging apps and most social networks strip these tags, so the
model is the fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PIL import Image

try:  # iPhone HEIC/HEIF support (optional)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # pragma: no cover - optional dependency
    pass

GPS_IFD = 0x8825
EXIF_IFD = 0x8769
TAG_LAT_REF, TAG_LAT, TAG_LON_REF, TAG_LON = 1, 2, 3, 4
TAG_ALT_REF, TAG_ALT = 5, 6
TAG_MAKE, TAG_MODEL = 0x010F, 0x0110
TAG_DATETIME_ORIGINAL = 0x9003


@dataclass
class PhotoInfo:
    lat: Optional[float] = None
    lon: Optional[float] = None
    altitude_m: Optional[float] = None
    camera: Optional[str] = None
    taken_at: Optional[str] = None

    @property
    def has_gps(self) -> bool:
        return self.lat is not None and self.lon is not None


def _to_float(x) -> float:
    """EXIF rationals come as IFDRational, (num, den) tuples or plain numbers."""
    if isinstance(x, tuple) and len(x) == 2:
        num, den = x
        return float(num) / float(den) if float(den) != 0 else float("nan")
    return float(x)


def dms_to_decimal(dms, ref) -> Optional[float]:
    """((deg, min, sec), 'N'|'S'|'E'|'W') -> signed decimal degrees, or None if invalid."""
    try:
        parts = [_to_float(p) for p in dms]
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if len(parts) == 0 or any(p != p for p in parts):  # NaN check
        return None
    while len(parts) < 3:
        parts.append(0.0)
    deg, minutes, sec = parts[:3]
    value = deg + minutes / 60.0 + sec / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", "ignore")
    ref = (ref or "").strip().upper()[:1]
    if ref in ("S", "W"):
        value = -value
    return value


def valid_latlon(lat, lon) -> bool:
    if lat is None or lon is None:
        return False
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return False
    # (0, 0) is what many apps write when they have no fix.
    return not (abs(lat) < 1e-9 and abs(lon) < 1e-9)


def gps_from_ifd(gps: dict) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Pure parser for a GPS IFD dict (tag id -> value)."""
    if not gps or TAG_LAT not in gps or TAG_LON not in gps:
        return None, None, None
    lat = dms_to_decimal(gps[TAG_LAT], gps.get(TAG_LAT_REF, "N"))
    lon = dms_to_decimal(gps[TAG_LON], gps.get(TAG_LON_REF, "E"))
    if not valid_latlon(lat, lon):
        return None, None, None
    alt = None
    if TAG_ALT in gps:
        try:
            alt = _to_float(gps[TAG_ALT])
            ref = gps.get(TAG_ALT_REF, 0)
            if isinstance(ref, bytes):
                ref = ref[0] if ref else 0
            if ref == 1:
                alt = -alt
            if alt != alt:
                alt = None
        except (TypeError, ValueError, ZeroDivisionError):
            alt = None
    return lat, lon, alt


def read_photo_info(path) -> PhotoInfo:
    """Read GPS + camera + date from a file. Never raises on bad metadata."""
    info = PhotoInfo()
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return info
            make = str(exif.get(TAG_MAKE, "") or "").strip("\x00 ")
            model = str(exif.get(TAG_MODEL, "") or "").strip("\x00 ")
            info.camera = " ".join(p for p in (make, model) if p) or None
            try:
                sub = exif.get_ifd(EXIF_IFD)
                taken = sub.get(TAG_DATETIME_ORIGINAL)
                info.taken_at = str(taken).strip("\x00 ") if taken else None
            except Exception:
                pass
            try:
                gps = exif.get_ifd(GPS_IFD)
            except Exception:
                gps = {}
            info.lat, info.lon, info.altitude_m = gps_from_ifd(dict(gps))
    except Exception:
        return info
    return info
