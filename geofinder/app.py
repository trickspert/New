"""Web app: drop a photo, get a map of where it was taken.

Run:  python -m geofinder.app      (opens http://127.0.0.1:7860)
"""

from __future__ import annotations

import argparse
import html
import warnings

import gradio as gr

from .model import load_image
from .pipeline import GeoFinder

warnings.filterwarnings("ignore")

INTRO = """
# 🌍 GeoFinder: where was this photo taken?
Upload any photo: streets, buildings, beaches, **mountains, forests, even mostly sky**.

1. If the photo still has **GPS in its metadata** (straight from a phone or camera), you get the **exact** spot.
2. Otherwise the **GeoCLIP** AI model (NeurIPS 2023, trained on 4.7M geotagged photos) estimates it from the pixels
   and shows a heatmap, the most likely regions and how sure it is.

*These are estimates, not certainties. On a benchmark of random roadside photos it named the right country about
half the time and was within 200 km about 1 time in 6. Photos showing only trees, hills and sky are much harder:
there it got the country right only ~1 time in 8. The confidence label under the result says how far off guesses
like it usually were. Always check the other regions on the map, e.g. in Satellite view.*
"""

EMPTY_MAP = "<div style='height:560px;display:flex;align-items:center;justify-content:center;color:#888'>map appears here</div>"


def make_handler(gf: GeoFinder):
    def locate(file_path, use_exif, use_streetclip, online):
        if not file_path:
            raise gr.Error("Upload a photo first.")
        try:
            preview = load_image(file_path)
        except Exception as exc:
            raise gr.Error(f"Could not open that file as an image: {exc}")
        preview.thumbnail((1024, 1024))

        gf.namer.online = bool(online)
        try:
            res = gf.locate(file_path, use_exif=use_exif, use_country_prior=bool(use_streetclip))
        except Exception as exc:
            raise gr.Error(f"Locating failed: {exc}")

        from .mapview import map_html

        md = []
        if res.source == "exif":
            md.append("### ✅ Exact location (GPS stored in the photo)")
            md.append(f"**{html.escape(res.place.get('address') or res.place.get('label', ''))}**")
            md.append(f"`{res.lat:.6f}, {res.lon:.6f}` · [Google Maps]({res.maps_url})")
            info = [x for x in (res.photo.camera, res.photo.taken_at and f"taken {res.photo.taken_at}") if x]
            if info:
                md.append(" · ".join(info))
            g = res.model_guess
            md.append(f"<sub>For comparison, the AI's guess from the pixels alone: {g.place.get('label')} "
                      f"({g.confidence:.0%} confidence).</sub>")
        else:
            conf = res.confidence
            from .cli import confidence_hint

            verdict = confidence_hint(conf, bool(res.countries))
            md.append(f"### 📍 Best guess: {html.escape(res.place.get('label', ''))}")
            if res.place.get("address"):
                md.append(html.escape(res.place["address"]))
            md.append(f"`{res.lat:.5f}, {res.lon:.5f}` · ±{res.radius_km:.0f} km · "
                      f"**{conf:.0%}** model confidence ({verdict}) · [Google Maps]({res.maps_url})")
            if res.countries:
                md.append("Country opinion (StreetCLIP): " +
                          ", ".join(f"{html.escape(n)} {p:.0%}" for _, n, p in res.countries[:3]))
            if not res.photo.has_gps:
                md.append("<sub>No GPS metadata in this file (often stripped by WhatsApp, Instagram, screenshots...).</sub>")
        md.append(f"<sub>took {sum(res.timings.values()):.1f}s</sub>")

        rows = [[i + 1, f"{r.confidence:.1%}", r.place.get("address") or r.place.get("label", ""),
                 round(r.lat, 5), round(r.lon, 5), round(r.radius_km)]
                for i, r in enumerate(res.regions)]
        return preview, "\n\n".join(md), map_html(res), rows

    return locate


def build_ui(gf: GeoFinder) -> gr.Blocks:
    with gr.Blocks(title="GeoFinder") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=2):
                upload = gr.File(label="Photo (JPG, PNG, WebP, HEIC...)", file_types=["image", ".heic", ".heif"],
                                 type="filepath")
                preview = gr.Image(label="Preview", interactive=False, height=280)
                use_exif = gr.Checkbox(value=True, label="Use GPS from photo metadata when present")
                use_sc = gr.Checkbox(value=gf.use_country_prior,
                                     label="Country second opinion (StreetCLIP): more accurate, non-commercial licence")
                online = gr.Checkbox(value=False, label="Look up full address online (OpenStreetMap)")
                btn = gr.Button("📍 Find location", variant="primary")
            with gr.Column(scale=3):
                summary = gr.Markdown()
                the_map = gr.HTML(EMPTY_MAP)
        table = gr.Dataframe(headers=["#", "confidence", "place", "lat", "lon", "± km"],
                             label="Most likely regions", interactive=False)
        btn.click(make_handler(gf), [upload, use_exif, use_sc, online], [preview, summary, the_map, table])
        upload.upload(make_handler(gf), [upload, use_exif, use_sc, online], [preview, summary, the_map, table])
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description="GeoFinder web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    ap.add_argument("--device", default=None, help="cpu, cuda, mps (default: auto)")
    ap.add_argument("--no-streetclip", action="store_true",
                    help="untick the StreetCLIP country opinion by default (faster, less accurate)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    gf = GeoFinder(device=args.device, use_country_prior=not args.no_streetclip)
    print("Loading models (first run downloads ~1.7 GB each from Hugging Face)...")
    _ = gf.locator
    if gf.use_country_prior:
        _ = gf.country_model
    print(f"Model ready on {gf.locator.device}.")
    build_ui(gf).queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share, inbrowser=not args.no_browser
    )


if __name__ == "__main__":
    main()
