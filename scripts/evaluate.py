"""Measure GeoFinder's accuracy on photos whose true location is known.

Input, either:
  --csv FILE        CSV with columns path,lat,lon (your own test photos)
  --osv-dir DIR     an extracted OpenStreetView-5M webdataset shard (*.jpg + *.json)

It compares several estimators side by side so you can see what each
improvement is worth:
  stock          single centre crop, best gallery point (= geoclip's own predict())
  mv_top1        multi-view embedding, best gallery point
  mv_center      multi-view, probability-weighted centre of the best region
  mv_refined     multi-view, refined pin inside the best region   <- app default
  sc{w}_*        the same with the StreetCLIP country prior at weight w

Example:
  python scripts/evaluate.py --osv-dir data/osv_test --limit 300 --streetclip
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geofinder.geo import haversine_km  # noqa: E402
from geofinder.model import load_image  # noqa: E402
from geofinder.pipeline import GeoFinder  # noqa: E402
from geofinder.places import country_codes  # noqa: E402

THRESHOLDS_KM = (1, 25, 200, 750, 2500)


def load_samples(args):
    samples = []
    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                samples.append((row["path"], float(row["lat"]), float(row["lon"])))
    else:
        for js in sorted(glob.glob(os.path.join(args.osv_dir, "*.json"))):
            jpg = js[:-5] + ".jpg"
            if os.path.exists(jpg):
                with open(js, encoding="utf-8") as f:
                    meta = json.load(f)
                samples.append((jpg, float(meta["latitude"]), float(meta["longitude"])))
    random.Random(args.seed).shuffle(samples)
    return samples[: args.limit] if args.limit else samples


def estimates(gf, feat, cprobs=None, weight=None):
    lat, lon, probs, clusters = gf.candidates(feat, cprobs, weight)
    best = clusters[0]
    i = int(np.argmax(probs))
    return {
        "top1": (lat[i], lon[i]),
        "center": (best.lat, best.lon),
        "refined": gf.pin_for(feat, lat, lon, best),
    }, best.mass


def summarize(errors: dict, country_hits: dict, n: int):
    head = f"{'estimator':<20}" + "".join(f"{'<' + str(t) + 'km':>9}" for t in THRESHOLDS_KM)
    head += f"{'median km':>11}{'country':>9}"
    print(head)
    print("-" * len(head))
    for name, errs in errors.items():
        e = np.array(errs)
        row = f"{name:<20}" + "".join(f"{100 * np.mean(e <= t):8.1f}%" for t in THRESHOLDS_KM)
        row += f"{np.median(e):11.0f}{100 * np.mean(country_hits[name]):8.1f}%"
        print(row)
    print(f"(n = {n} photos)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv")
    src.add_argument("--osv-dir")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--streetclip", action="store_true", help="also evaluate the StreetCLIP country prior")
    ap.add_argument("--weights", default="0.5,1.0", help="country prior weights to try")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="eval_results.csv", help="per-photo results")
    args = ap.parse_args()

    samples = load_samples(args)
    if not samples:
        sys.exit("No samples found.")
    gf = GeoFinder(device=args.device)
    _ = gf.locator
    weights = [float(w) for w in args.weights.split(",")] if args.streetclip else []
    if weights:
        _ = gf.country_model

    errors: dict[str, list] = {}
    preds: dict[str, list] = {}
    masses = []
    rows = []
    t0 = time.time()
    for n, (path, glat, glon) in enumerate(samples, 1):
        img = load_image(path)
        views = gf.locator.embed_views(img, multi_view=True)
        single = views[0]
        multi = F.normalize(views.mean(dim=0), dim=0)

        est = {}
        e1, _ = estimates(gf, single)
        est["stock"] = e1["top1"]
        e2, mass = estimates(gf, multi)
        masses.append(mass)
        for k, v in e2.items():
            est["mv_" + k] = v
        if weights:
            cprobs = gf.country_model.predict(img, multi_view=True)
            for w in weights:
                e3, _ = estimates(gf, multi, cprobs, w)
                for k, v in e3.items():
                    est[f"sc{w:g}_{k}"] = v

        row = {"path": path, "lat": glat, "lon": glon, "best_region_mass": mass}
        for name, (plat, plon) in est.items():
            err = float(haversine_km(glat, glon, plat, plon))
            errors.setdefault(name, []).append(err)
            preds.setdefault(name, []).append((plat, plon))
            row[name + "_km"] = round(err, 1)
        rows.append(row)
        if n % 25 == 0 or n == len(samples):
            print(f"[{n}/{len(samples)}] {time.time() - t0:.0f}s", flush=True)

    # Country accuracy: does the guess land in the same country as the truth?
    true_cc = country_codes([s[1] for s in samples], [s[2] for s in samples])
    country_hits = {}
    for name, pts in preds.items():
        cc = country_codes([p[0] for p in pts], [p[1] for p in pts])
        country_hits[name] = [a == b for a, b in zip(cc, true_cc)]
    print()
    summarize(errors, country_hits, len(samples))

    # Is the confidence number meaningful? Accuracy by confidence bucket.
    m = np.array(masses)
    e = np.array(errors["mv_refined"])
    print("\nConfidence calibration (mv_refined):")
    for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
        sel = (m >= lo) & (m < hi)
        if sel.any():
            print(f"  confidence {lo:.0%}-{min(hi, 1):.0%}: n={sel.sum():4d}  "
                  f"<25km {100 * np.mean(e[sel] <= 25):5.1f}%  <200km {100 * np.mean(e[sel] <= 200):5.1f}%  "
                  f"median {np.median(e[sel]):.0f} km")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-photo results written to {args.out}")


if __name__ == "__main__":
    main()
