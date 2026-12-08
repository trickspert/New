"""Pre-download the model weights so the first photo isn't a long wait.

    python -m geofinder.download                 # GeoCLIP backbone + StreetCLIP (~3.4 GB)
    python -m geofinder.download --no-streetclip # GeoCLIP backbone only (~1.7 GB)

Files go to the Hugging Face cache (~/.cache/huggingface, or %USERPROFILE%\\.cache\\huggingface
on Windows). Set HF_HOME to put them elsewhere.
"""

from __future__ import annotations

import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download GeoFinder model weights")
    ap.add_argument("--no-streetclip", action="store_true", help="skip StreetCLIP")
    args = ap.parse_args(argv)

    from huggingface_hub import snapshot_download

    jobs = [("openai/clip-vit-large-patch14", ["*.json", "merges.txt", "model.safetensors"])]
    if not args.no_streetclip:
        jobs.append(("geolocal/StreetCLIP", ["*.json", "merges.txt", "pytorch_model.bin"]))
    for repo, patterns in jobs:
        print(f"Downloading {repo} ...")
        path = snapshot_download(repo, allow_patterns=patterns)
        print(f"  ok: {path}")
    print("All models ready.")


if __name__ == "__main__":
    main()
