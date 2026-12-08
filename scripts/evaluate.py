"""Measure GeoFinder's accuracy on photos whose true location is known.

Input, either:
  --csv FILE        CSV with columns path,lat,lon (your own test photos)
  --osv-dir DIR     an extracted OpenStreetView-5M webdataset shard (*.jpg + *.json)

Estimators compared:
  stock       geoclip's own predict(): single centre crop, best gallery point
  app         what GeoFinder shows: top gallery point of the most likely region
  app_sc      the same with the StreetCLIP country prior (the app default)
With --ablation, also the variants that were tried and measured no better:
  multi-view embedding (mv_*), region centre (*_center), refined pin (*_refined)
  and other StreetCLIP weights (--weights).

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


def estimates(gf, feat, cprobs=None, weight=None, ablation=False):
    lat, lon, probs, clusters = gf.candidates(feat, cprobs, weight)
    best = clusters[0]
    i = int(np.argmax(probs))
    out = {"top1": (lat[i], lon[i]), "pin": gf.pin_for(feat, lat, lon, best)}
    if ablation:
        out["center"] = (best.lat, best.lon)
        out["refined"] = gf.locator.refine(
            feat, np.concatenate([lat[best.members[:64]], [best.lat]]),
            np.concatenate([lon[best.members[:64]], [best.lon]]),
            anchor=(best.lat, best.lon), max_km=max(2.0 * best.radius_km, 25.0))
    return out, best.mass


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
    ap.add_argument("--ablation", action="store_true", help="also score multi-view / centre / refined variants")
    ap.add_argument("--weights", default="1.0", help="country prior weights to try (first = app default)")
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
    masses = {}
    rows = []
    t0 = time.time()
    for n, (path, glat, glon) in enumerate(samples, 1):
        img = load_image(path)
        views = gf.locator.embed_views(img, multi_view=args.ablation)
        single = views[0]
        multi = F.normalize(views.mean(dim=0), dim=0)

        est = {}
        e1, mass = estimates(gf, single, ablation=args.ablation)
        est["stock"] = e1["top1"]
        est["app"] = e1["pin"]
        masses.setdefault("app", []).append(mass)
        if args.ablation:
            est["app_center"], est["app_refined"] = e1["center"], e1["refined"]
            e2, _ = estimates(gf, multi, ablation=True)
            for k, v in e2.items():
                est["mv_" + k] = v
        if weights:
            cprobs = gf.country_model.predict(img, multi_view=False)
            for j, w in enumerate(weights):
                e3, m3 = estimates(gf, single, cprobs, w, ablation=args.ablation)
                name = "app_sc" if j == 0 else f"app_sc{w:g}"
                est[name] = e3["pin"]
                if j == 0:
                    masses.setdefault("app_sc", []).append(m3)
                if args.ablation:
                    for k in ("top1", "center", "refined"):
                        est[f"{name}_{k}"] = e3[k]

        row = {"path": path, "lat": glat, "lon": glon, "app_confidence": round(mass, 4)}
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
    for name, ms in masses.items():
        m = np.array(ms)
        e = np.array(errors[name])
        print(f"\nConfidence calibration ({name}):")
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
            sel = (m >= lo) & (m < hi)
            if sel.any():
                print(f"  confidence {lo:.0%}-{min(hi, 1):.0%}: n={sel.sum():4d}  "
                      f"<25km {100 * np.mean(e[sel] <= 25):5.1f}%  <200km {100 * np.mean(e[sel] <= 200):5.1f}%  "
                      f"<750km {100 * np.mean(e[sel] <= 750):5.1f}%  median {np.median(e[sel]):.0f} km")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-photo results written to {args.out}")


if __name__ == "__main__":
    main()
