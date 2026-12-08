"""GeoCLIP wrapper with multi-view inference and continuous pin refinement.

GeoCLIP (NeurIPS 2023, github.com/VicenteVivan/geo-clip) embeds an image and a
GPS coordinate into the same space; the best location is the coordinate whose
embedding is closest to the image's. The stock ``predict()`` only scores a fixed
gallery of 100K coordinates using a single centre crop. This wrapper:

* scores several views of the photo (edges of wide shots, the whole frame
  letterboxed) and averages their embeddings;
* caches the gallery's location embeddings so each photo costs one image pass;
* refines the final pin with a coarse-to-fine search over *any* coordinate,
  since the location encoder is continuous.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .geo import haversine_km, jitter_points

CLIP_MEAN_RGB = (122, 116, 104)


def pick_device(device: str | None = None) -> torch.device:
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_image(path_or_image) -> Image.Image:
    """Open a file (JPEG/PNG/WebP/HEIC...) or accept a PIL image; fix rotation; RGB."""
    from . import exif  # noqa: F401  (registers the HEIC opener)

    if isinstance(path_or_image, Image.Image):
        img = path_or_image
    else:
        with Image.open(path_or_image) as f:
            img = f.copy()
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def letterbox(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), CLIP_MEAN_RGB)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def make_views(img: Image.Image, multi_view: bool = True) -> list[Image.Image]:
    """Views fed to CLIP. CLIP's processor itself centre-crops each to a square.

    No horizontal flips: mirroring swaps driving side and text direction,
    which are real location cues.
    """
    views = [img]
    if not multi_view:
        return views
    w, h = img.size
    if w > 1.2 * h:  # landscape / panorama: also look at both edges
        views += [img.crop((0, 0, h, h)), img.crop((w - h, 0, w, h))]
    elif h > 1.2 * w:  # portrait: top (sky/mountains) and bottom (ground/road)
        views += [img.crop((0, 0, w, w)), img.crop((0, h - w, w, h))]
    views.append(letterbox(img))  # the whole frame, nothing cropped away
    return views


class GeoCLIPLocator:
    def __init__(self, device: str | None = None, clip_path: str | None = None, chunk: int = 16384):
        from geoclip import GeoCLIP

        self.device = pick_device(device)
        kwargs = {"clip_path": clip_path} if clip_path else {}
        self.model = GeoCLIP(**kwargs).to(self.device).eval()
        self.chunk = chunk
        self.logit_scale = float(self.model.logit_scale.detach().exp().cpu())
        gallery = self.model.gps_gallery.detach().cpu().numpy().astype(np.float64)
        self.gallery_lat = gallery[:, 0]
        self.gallery_lon = gallery[:, 1]
        self.gallery_feats = self.encode_locations(self.gallery_lat, self.gallery_lon)

    # ---- encoders -------------------------------------------------------
    @torch.no_grad()
    def encode_locations(self, lats, lons) -> torch.Tensor:
        pts = torch.tensor(np.stack([lats, lons], axis=1), dtype=torch.float32)
        out = []
        for i in range(0, len(pts), self.chunk):
            f = self.model.location_encoder(pts[i : i + self.chunk].to(self.device))
            out.append(F.normalize(f, dim=1))
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def embed_views(self, img: Image.Image, multi_view: bool = True) -> torch.Tensor:
        """One normalised embedding per view, shape (n_views, 512); row 0 is the plain photo."""
        views = make_views(img, multi_view)
        pixels = self.model.image_encoder.preprocess_image(views).to(self.device)
        return F.normalize(self.model.image_encoder(pixels), dim=1)

    def embed(self, img: Image.Image, multi_view: bool = True) -> torch.Tensor:
        return F.normalize(self.embed_views(img, multi_view).mean(dim=0), dim=0)

    # ---- scoring --------------------------------------------------------
    @torch.no_grad()
    def score_gallery(self, feat: torch.Tensor) -> np.ndarray:
        return (self.logit_scale * (self.gallery_feats @ feat)).double().cpu().numpy()

    @torch.no_grad()
    def score_points(self, feat: torch.Tensor, lats, lons) -> np.ndarray:
        loc = self.encode_locations(np.asarray(lats), np.asarray(lons))
        return (self.logit_scale * (loc @ feat)).double().cpu().numpy()

    def refine(
        self,
        feat: torch.Tensor,
        seed_lats,
        seed_lons,
        anchor: tuple[float, float],
        max_km: float,
        sigmas_km=(40.0, 15.0, 6.0, 2.5, 1.0),
        keep: int = 24,
        per_point: int = 12,
        seed: int = 0,
    ) -> tuple[float, float]:
        """Coarse-to-fine search for the highest-scoring coordinate near ``anchor``.

        Points are confined to ``max_km`` of the anchor so the search cannot run
        off to an unrelated part of the world.
        """
        rng = np.random.default_rng(seed)
        lats = np.asarray(seed_lats, dtype=np.float64)
        lons = np.asarray(seed_lons, dtype=np.float64)
        scores = self.score_points(feat, lats, lons)
        for sigma in sigmas_km:
            order = np.argsort(-scores)[:keep]
            lats, lons, scores = lats[order], lons[order], scores[order]
            nl, nn = jitter_points(lats, lons, sigma, per_point, rng)
            ok = haversine_km(anchor[0], anchor[1], nl, nn) <= max_km
            nl, nn = nl[ok], nn[ok]
            if len(nl):
                lats = np.concatenate([lats, nl])
                lons = np.concatenate([lons, nn])
                scores = np.concatenate([scores, self.score_points(feat, nl, nn)])
        i = int(np.argmax(scores))
        return float(lats[i]), float(lons[i])
