"""Build everything the Android app needs to run GeoFinder fully offline.

    python scripts/export_mobile.py                       # -> android/app/src/main/assets
    python scripts/export_mobile.py --verify-csv heldout.csv --verify-n 200
    python scripts/export_mobile.py --golden-images a.jpg b.jpg --golden-dir mobile-core/src/test/resources/golden

Outputs (assets/):
  models/geoclip_image_int8.onnx    CLIP ViT-L/14 vision + GeoCLIP MLP -> 512-d unit vector (input 1x3x224x224)
  models/streetclip_image_int8.onnx StreetCLIP ViT-L/14-336 vision    -> 768-d unit vector (input 1x3x336x336)
  data/gallery.bin                  100K GeoCLIP gallery: coords, int8 location embeddings, country index
  data/streetclip_text.bin          StreetCLIP country-prompt embeddings (allowed countries)
  data/countries.tsv                index, ISO code, name of those countries
  data/places.tsv                   GeoNames cities (>1000 people) for offline place names
  data/country_names.tsv            ISO code -> name for every code in places.tsv
  data/manifest.json                provenance: source models, versions, sizes, sha256

All binary files are little-endian. Layouts are documented next to the writer
functions below and mirrored by mobile-core/src/main/kotlin/.../Assets.kt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.join(os.path.dirname(__file__), "..")
DEFAULT_OUT = os.path.join(ROOT, "android", "app", "src", "main", "assets")
TOP_K = 2000
LINK_KM = 250.0


# --------------------------------------------------------------------------- towers
class GeoTower(nn.Module):
    """pixel_values (B,3,224,224) -> L2-normalised GeoCLIP image embedding (B,512)."""

    def __init__(self, geoclip):
        super().__init__()
        clip = geoclip.image_encoder.CLIP
        self.vision, self.proj, self.mlp = clip.vision_model, clip.visual_projection, geoclip.image_encoder.mlp

    def forward(self, pixel_values):
        return F.normalize(self.mlp(self.proj(self.vision(pixel_values=pixel_values).pooler_output)), dim=-1)


class StreetTower(nn.Module):
    """pixel_values (B,3,336,336) -> L2-normalised StreetCLIP image embedding (B,768)."""

    def __init__(self, clip):
        super().__init__()
        self.vision, self.proj = clip.vision_model, clip.visual_projection

    def forward(self, pixel_values):
        return F.normalize(self.proj(self.vision(pixel_values=pixel_values).pooler_output), dim=-1)


def export_onnx(module, size, path_fp32, path_int8):
    """Export to ONNX, then 8-bit weight-only quantization (MatMulNBits, blocks of 64, int8 compute).

    Measured on 30 photos against the PyTorch model (cosine of embeddings):
      dynamic int8 (quantize_dynamic, per-channel)   mean 0.9739, min 0.9530  <- CLIP activation outliers hurt
      weight-only 4-bit, block 32                     mean 0.9800, min 0.9520
      weight-only 8-bit, block 64, accuracy_level 4   mean 0.9995, min 0.9991  <- used
    """
    import logging

    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
    x = torch.randn(1, 3, size, size)
    torch.onnx.export(module.eval(), (x,), path_fp32, input_names=["pixel_values"], output_names=["embedding"],
                      opset_version=17, dynamo=False)
    q = MatMulNBitsQuantizer(onnx.load(path_fp32), bits=8, block_size=64, is_symmetric=True, accuracy_level=4,
                             op_types_to_quantize=("MatMul", "Gemm"))
    q.process()
    q.model.save_model_to_file(path_int8, use_external_data_format=False)
    os.remove(path_fp32)
    for extra in (path_fp32 + ".data",):
        if os.path.exists(extra):
            os.remove(extra)


# --------------------------------------------------------------------------- data files
def write_gallery(path, lat, lon, feats, logit_scale, country_idx):
    """GFGL v1: magic 'GFGL', i32 version, i32 N, i32 D, f32 logitScale,
    f32[N] lat, f32[N] lon, f32[N] rowScale, u8[N] countryIdx (255 = none), i8[N*D] q.
    Embedding row i ~= q[i] * rowScale[i] / 127."""
    feats = np.asarray(feats, dtype=np.float32)
    scale = np.abs(feats).max(axis=1)
    scale[scale == 0] = 1.0
    q = np.clip(np.round(feats / scale[:, None] * 127.0), -127, 127).astype(np.int8)
    n, d = feats.shape
    with open(path, "wb") as f:
        f.write(b"GFGL")
        f.write(struct.pack("<iiif", 1, n, d, float(logit_scale)))
        f.write(np.asarray(lat, "<f4").tobytes())
        f.write(np.asarray(lon, "<f4").tobytes())
        f.write(scale.astype("<f4").tobytes())
        f.write(np.asarray(country_idx, np.uint8).tobytes())
        f.write(q.tobytes())
    return q, scale


def read_gallery(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GFGL"
        _, n, d, ls = struct.unpack("<iiif", f.read(16))
        lat = np.frombuffer(f.read(4 * n), "<f4").astype(np.float64)
        lon = np.frombuffer(f.read(4 * n), "<f4").astype(np.float64)
        scale = np.frombuffer(f.read(4 * n), "<f4").astype(np.float32)
        cidx = np.frombuffer(f.read(n), np.uint8)
        q = np.frombuffer(f.read(n * d), np.int8).reshape(n, d)
    return lat, lon, scale, cidx, q, ls


def write_text(path, feats, scale):
    """GFST v1: magic 'GFST', i32 version, i32 C, i32 D, f32 logitScale, f32[C*D] (unit rows)."""
    feats = np.asarray(feats, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"GFST")
        f.write(struct.pack("<iiif", 1, feats.shape[0], feats.shape[1], float(scale)))
        f.write(feats.astype("<f4").tobytes())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- reference pipeline
def preprocess(processor, path):
    from geofinder.model import load_image

    return processor(images=load_image(path), return_tensors="pt")["pixel_values"]


class Reference:
    """The exact algorithm the phone runs, in numpy, from the exported files."""

    def __init__(self, out_dir):
        import onnxruntime as ort

        d = os.path.join(out_dir, "data")
        self.lat, self.lon, self.scale, self.cidx, q, self.logit_scale = read_gallery(os.path.join(d, "gallery.bin"))
        self.qf = q.astype(np.float32)
        with open(os.path.join(d, "streetclip_text.bin"), "rb") as f:
            assert f.read(4) == b"GFST"
            _, c, dim, self.sc_scale = struct.unpack("<iiif", f.read(16))
            self.text = np.frombuffer(f.read(4 * c * dim), "<f4").reshape(c, dim)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        m = os.path.join(out_dir, "models")
        self.geo = ort.InferenceSession(os.path.join(m, "geoclip_image_int8.onnx"), so)
        self.sc = ort.InferenceSession(os.path.join(m, "streetclip_image_int8.onnx"), so)

    def embed(self, px224, px336):
        g = self.geo.run(None, {"pixel_values": px224.numpy()})[0][0]
        s = self.sc.run(None, {"pixel_values": px336.numpy()})[0][0]
        return g, s

    def locate(self, g, s, use_sc=True, n_regions=5):
        from geofinder.geo import cluster_candidates, softmax

        logits = self.logit_scale * (self.qf @ g.astype(np.float32)) * (self.scale / 127.0)
        idx = np.argpartition(-logits, TOP_K - 1)[:TOP_K]
        idx = idx[np.argsort(-logits[idx], kind="stable")]
        probs = softmax(logits[idx].astype(np.float64))
        cprobs = None
        if use_sc:
            cprobs = softmax((self.sc_scale * (self.text @ s.astype(np.float32))).astype(np.float64))
            floor = cprobs.min()
            ci = self.cidx[idx]
            cp = np.where(ci == 255, floor, cprobs[np.minimum(ci, len(cprobs) - 1)])
            logp = np.log(np.maximum(probs, 1e-300)) + np.log(np.maximum(cp, 1e-12))
            probs = softmax(logp)
        lat, lon = self.lat[idx], self.lon[idx]
        clusters = cluster_candidates(lat, lon, probs, link_km=LINK_KM)
        regions = []
        for c in clusters[:n_regions]:
            t = int(c.members[0])
            regions.append({"lat": float(lat[t]), "lon": float(lon[t]), "confidence": float(c.mass),
                            "radius_km": float(c.radius_km)})
        return regions, cprobs


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-models", action="store_true", help="reuse existing ONNX files")
    ap.add_argument("--verify-csv", help="CSV path,lat,lon: compare phone pipeline with the desktop app")
    ap.add_argument("--verify-n", type=int, default=200)
    ap.add_argument("--golden-images", nargs="*", default=[])
    ap.add_argument("--golden-dir")
    args = ap.parse_args()

    import pycountry
    from transformers import AutoProcessor, CLIPModel, CLIPProcessor

    from geofinder.places import country_codes, country_name
    from geofinder.pipeline import GeoFinder

    mdir, ddir = os.path.join(args.out, "models"), os.path.join(args.out, "data")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(ddir, exist_ok=True)
    t0 = time.time()

    gf = GeoFinder()
    loc = gf.locator
    sc_model = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval()
    geo_proc = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14").image_processor
    sc_proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP").image_processor

    geo_onnx = os.path.join(mdir, "geoclip_image_int8.onnx")
    sc_onnx = os.path.join(mdir, "streetclip_image_int8.onnx")
    if not args.skip_models or not os.path.exists(geo_onnx):
        print("exporting GeoCLIP image tower ...", flush=True)
        export_onnx(GeoTower(loc.model), 224, os.path.join(mdir, "geo_fp32.onnx"), geo_onnx)
    if not args.skip_models or not os.path.exists(sc_onnx):
        print("exporting StreetCLIP image tower ...", flush=True)
        export_onnx(StreetTower(sc_model), 336, os.path.join(mdir, "sc_fp32.onnx"), sc_onnx)

    print("writing gallery, countries, places ...", flush=True)
    allowed = gf.gallery_countries()  # countries with >= 25 gallery points
    codes = [c.alpha_2 for c in pycountry.countries if c.alpha_2 in set(allowed)]
    index = {cc: i for i, cc in enumerate(codes)}
    gcc = country_codes(loc.gallery_lat, loc.gallery_lon)
    cidx = np.array([index.get(cc, 255) for cc in gcc], dtype=np.uint8)
    write_gallery(os.path.join(ddir, "gallery.bin"), loc.gallery_lat, loc.gallery_lon,
                  loc.gallery_feats.cpu().numpy(), loc.logit_scale, cidx)

    from geofinder.country import PROMPTS, _features

    sc_full_proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    with torch.no_grad():
        per = []
        for template in PROMPTS:
            tok = sc_full_proc(text=[template.format(country_name(cc)) for cc in codes], padding=True,
                               return_tensors="pt")
            per.append(F.normalize(_features(sc_model.get_text_features(**tok)), dim=1))
        text = F.normalize(torch.stack(per).mean(0), dim=1).numpy()
    write_text(os.path.join(ddir, "streetclip_text.bin"), text, float(sc_model.logit_scale.exp()))
    with open(os.path.join(ddir, "countries.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for i, cc in enumerate(codes):
            f.write(f"{i}\t{cc}\t{country_name(cc)}\n")

    import reverse_geocoder

    rg_csv = os.path.join(os.path.dirname(reverse_geocoder.__file__), "rg_cities1000.csv")
    seen_cc = set()
    with open(rg_csv, encoding="utf-8") as fin, open(os.path.join(ddir, "places.tsv"), "w", encoding="utf-8",
                                                     newline="\n") as fout:
        for row in csv.DictReader(fin):
            clean = lambda s: (s or "").replace("\t", " ").replace("\n", " ").strip()  # noqa: E731
            fout.write(f"{float(row['lat']):.5f}\t{float(row['lon']):.5f}\t{clean(row['name'])}\t"
                       f"{clean(row['admin1'])}\t{row['cc']}\n")
            seen_cc.add(row["cc"])
    with open(os.path.join(ddir, "country_names.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for cc in sorted(seen_cc | set(codes)):
            f.write(f"{cc}\t{country_name(cc)}\n")

    import geoclip
    import onnxruntime
    import transformers

    files = {}
    for sub in ("models", "data"):
        for name in sorted(os.listdir(os.path.join(args.out, sub))):
            p = os.path.join(args.out, sub, name)
            if name != "manifest.json":
                files[f"{sub}/{name}"] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    manifest = {
        "format_version": 1,
        "geoclip_version": geoclip.__version__ if hasattr(geoclip, "__version__") else "1.3.0",
        "clip_backbone": "openai/clip-vit-large-patch14",
        "streetclip": "geolocal/StreetCLIP",
        "torch": torch.__version__, "transformers": transformers.__version__, "onnxruntime": onnxruntime.__version__,
        "quantization": "8-bit weight-only MatMulNBits, block 64, symmetric, accuracy_level 4",
        "geoclip_input": {"size": 224, "mean": list(geo_proc.image_mean), "std": list(geo_proc.image_std)},
        "streetclip_input": {"size": 336, "mean": list(sc_proc.image_mean), "std": list(sc_proc.image_std)},
        "top_k": TOP_K, "link_km": LINK_KM, "countries": len(codes),
        "files": files,
    }
    with open(os.path.join(ddir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    for k, v in files.items():
        print(f"  {k:36s} {v['bytes'] / 1e6:8.1f} MB")
    print(f"export done in {time.time() - t0:.0f}s", flush=True)

    ref = Reference(args.out)

    if args.golden_images and args.golden_dir:
        os.makedirs(args.golden_dir, exist_ok=True)
        cases = []
        for i, path in enumerate(args.golden_images):
            p224, p336 = preprocess(geo_proc, path), preprocess(sc_proc, path)
            g, s = ref.embed(p224, p336)
            regions, cprobs = ref.locate(g, s)
            name = f"img{i}"
            import shutil

            shutil.copy(path, os.path.join(args.golden_dir, name + ".jpg"))
            from geofinder.model import load_image

            rgb = np.asarray(load_image(path), dtype=np.uint8)
            rgb.tofile(os.path.join(args.golden_dir, name + "_rgb.u8"))
            with open(os.path.join(args.golden_dir, name + "_rgb.json"), "w") as fh:
                json.dump({"width": int(rgb.shape[1]), "height": int(rgb.shape[0])}, fh)
            p224.numpy().astype("<f4").tofile(os.path.join(args.golden_dir, name + "_px224.f32"))
            p336.numpy().astype("<f4").tofile(os.path.join(args.golden_dir, name + "_px336.f32"))
            g.astype("<f4").tofile(os.path.join(args.golden_dir, name + "_geo.f32"))
            s.astype("<f4").tofile(os.path.join(args.golden_dir, name + "_sc.f32"))
            top_c = int(np.argmax(cprobs))
            cases.append({"name": name, "regions": regions, "top_country": codes[top_c],
                          "top_country_prob": float(cprobs[top_c]),
                          "regions_no_sc": ref.locate(g, s, use_sc=False)[0]})
        with open(os.path.join(args.golden_dir, "golden.json"), "w") as f:
            json.dump(cases, f, indent=2)
        print(f"golden data for {len(cases)} images -> {args.golden_dir}")

    if args.verify_csv:
        verify(args, gf, ref, geo_proc, sc_proc)


def verify(args, gf, ref, geo_proc, sc_proc):
    """Accuracy of the phone pipeline (int8 ONNX + int8 gallery) vs the desktop app (fp32 torch)."""
    from geofinder.geo import haversine_km
    from geofinder.model import load_image

    rows = list(csv.DictReader(open(args.verify_csv, encoding="utf-8")))[: args.verify_n]
    errs = {"desktop": [], "phone": []}
    cos_g, cos_s, same_region = [], [], 0
    t0 = time.time()
    for n, r in enumerate(rows, 1):
        glat, glon = float(r["lat"]), float(r["lon"])
        img = load_image(r["path"])
        d = gf.locate(img, use_exif=False)
        errs["desktop"].append(float(haversine_km(glat, glon, d.lat, d.lon)))
        p224, p336 = preprocess(geo_proc, r["path"]), preprocess(sc_proc, r["path"])
        g, s = ref.embed(p224, p336)
        regions, _ = ref.locate(g, s)
        errs["phone"].append(float(haversine_km(glat, glon, regions[0]["lat"], regions[0]["lon"])))
        same_region += haversine_km(d.lat, d.lon, regions[0]["lat"], regions[0]["lon"]) < 1
        with torch.no_grad():
            gt = gf.locator.embed(img, multi_view=False).cpu().numpy()
            st = gf.country_model.model.get_image_features(pixel_values=p336)
            from geofinder.country import _features

            st = F.normalize(_features(st), dim=-1)[0].numpy()
        cos_g.append(float(np.dot(gt, g)))
        cos_s.append(float(np.dot(st, s)))
        if n % 25 == 0:
            print(f"[verify {n}/{len(rows)}] {time.time() - t0:.0f}s", flush=True)
    print(f"\nembedding cosine fp32 vs int8: GeoCLIP min {min(cos_g):.4f} mean {np.mean(cos_g):.4f} | "
          f"StreetCLIP min {min(cos_s):.4f} mean {np.mean(cos_s):.4f}")
    print(f"same best pin (<1 km) as desktop: {same_region}/{len(rows)}")
    for k, e in errs.items():
        e = np.array(e)
        print(f"{k:8s} <25km {100*np.mean(e<=25):5.1f}%  <200km {100*np.mean(e<=200):5.1f}%  "
              f"<750km {100*np.mean(e<=750):5.1f}%  <2500km {100*np.mean(e<=2500):5.1f}%  median {np.median(e):.0f} km")


if __name__ == "__main__":
    main()
