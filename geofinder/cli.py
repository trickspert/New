"""Command line: geofinder photo.jpg [more photos or folders] [options]"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif"}


def expand(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if os.path.splitext(f)[1].lower() in IMAGE_EXT:
                        yield os.path.join(root, f)
        else:
            yield p


def confidence_hint(conf: float, with_country_prior: bool = True) -> str:
    """What a confidence value meant on the held-out benchmark (README, Accuracy).

    Measured on 700 OpenStreetView-5M test photos. The StreetCLIP fusion makes
    the raw number larger, so the two modes have their own bands.
    """
    if with_country_prior:
        if conf >= 0.8:
            return "high: on the benchmark ~4 in 10 such guesses were within 200 km, ~6 in 10 within 750 km"
        if conf >= 0.2:
            return "medium: on the benchmark ~half of such guesses were within 750 km"
        return "low: rough hint, most such guesses were over 1,000 km off"
    if conf >= 0.8:
        return "high: on the benchmark ~8 in 10 such guesses were within 200 km"
    if conf >= 0.4:
        return "medium: on the benchmark ~6 in 10 such guesses were within 750 km"
    if conf >= 0.2:
        return "fair: on the benchmark ~half of such guesses were within 750 km"
    return "low: rough hint, most such guesses were over 1,000 km off"


def print_result(path, res, n):
    print(f"\n=== {path}")
    if res.photo.camera or res.photo.taken_at:
        print(f"    camera: {res.photo.camera or '?'}   taken: {res.photo.taken_at or '?'}")
    if res.source == "exif":
        print(f"    EXACT (GPS in photo): {res.lat:.6f}, {res.lon:.6f}")
        print(f"    {res.place.get('address') or res.place.get('label')}")
        print(f"    {res.maps_url}")
        g = res.model_guess
        print(f"    (model's own guess from pixels: {g.place.get('label')}, {g.confidence:.0%})")
        return
    print(f"    BEST GUESS: {res.lat:.5f}, {res.lon:.5f}  (±{res.radius_km:.0f} km, confidence {res.confidence:.0%}"
          f" - {confidence_hint(res.confidence, bool(res.countries))})")
    print(f"    {res.place.get('address') or res.place.get('label')}")
    print(f"    {res.maps_url}")
    if res.countries:
        print("    country opinion (StreetCLIP): " + ", ".join(f"{name} {p:.0%}" for _, name, p in res.countries[:3]))
    print("    other possibilities:")
    for i, r in enumerate(res.regions[1:n], 2):
        print(f"      #{i} {r.confidence:5.1%}  {r.lat:9.4f}, {r.lon:9.4f}  ±{r.radius_km:.0f} km  {r.place.get('label')}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="geofinder", description="Find where a photo was taken.")
    ap.add_argument("images", nargs="+", help="image files or folders")
    ap.add_argument("--top", type=int, default=5, help="number of candidate regions to show")
    ap.add_argument("--no-streetclip", action="store_true",
                    help="skip the StreetCLIP country opinion (faster, less accurate; saves a 1.7 GB download)")
    ap.add_argument("--online", action="store_true", help="look up full addresses via OpenStreetMap Nominatim")
    ap.add_argument("--no-exif", action="store_true", help="ignore GPS stored in the photo (test the model)")
    ap.add_argument("--device", default=None, help="cpu, cuda, mps (default: auto)")
    ap.add_argument("--map", metavar="DIR", help="write an interactive HTML map per photo into DIR")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)

    warnings.filterwarnings("ignore")
    from .pipeline import GeoFinder

    gf = GeoFinder(device=args.device, use_country_prior=not args.no_streetclip, online_names=args.online)
    print("Loading models (first run downloads them, ~1.7 GB each)...", file=sys.stderr)
    _ = gf.locator
    if gf.use_country_prior:
        _ = gf.country_model

    out = []
    for path in expand(args.images):
        try:
            res = gf.locate(path, use_exif=not args.no_exif, n_regions=args.top)
        except Exception as exc:
            print(f"\n=== {path}\n    ERROR: {exc}", file=sys.stderr)
            continue
        if args.map:
            from .mapview import build_map

            os.makedirs(args.map, exist_ok=True)
            mp = os.path.join(args.map, os.path.splitext(os.path.basename(path))[0] + "_map.html")
            build_map(res).save(mp)
        if args.json:
            d = res.to_dict()
            d["file"] = path
            d["candidates"] = d["candidates"][:50]
            out.append(d)
        else:
            print_result(path, res, args.top)
            if args.map:
                print(f"    map: {mp}")
    if args.json:
        print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
