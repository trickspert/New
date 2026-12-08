"""End-to-end photo -> location pipeline."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .exif import PhotoInfo, read_photo_info
from .geo import Cluster, cluster_candidates, softmax
from .places import PlaceNamer, country_codes


@dataclass
class Region:
    lat: float
    lon: float
    confidence: float  # share of the model's belief that falls in this region
    radius_km: float  # ~68% of that belief lies within this radius
    place: dict = field(default_factory=dict)


@dataclass
class LocateResult:
    source: str  # "exif" (exact, from the file) or "model" (estimated)
    lat: float
    lon: float
    radius_km: float
    confidence: float
    place: dict
    regions: list[Region]
    candidates: list[tuple[float, float, float]]  # (lat, lon, prob) - heatmap points
    photo: PhotoInfo
    model_guess: Optional[Region] = None  # the model's answer even when EXIF exists
    countries: list[tuple[str, str, float]] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def maps_url(self) -> str:
        return f"https://www.google.com/maps?q={self.lat:.6f},{self.lon:.6f}"


def fuse_country_prior(probs: np.ndarray, cand_country_p: np.ndarray, weight: float) -> np.ndarray:
    """Bayes-style re-weighting: p(loc) * p(country(loc))^weight, renormalised."""
    probs = np.asarray(probs, dtype=np.float64)
    if weight <= 0:
        return probs / probs.sum()
    logp = np.log(np.maximum(probs, 1e-300)) + weight * np.log(np.maximum(cand_country_p, 1e-12))
    return softmax(logp)


class GeoFinder:
    """Loads models lazily; call :meth:`locate` per photo."""

    def __init__(
        self,
        device: str | None = None,
        use_country_prior: bool = True,
        country_weight: float = 1.0,
        online_names: bool = False,
        clip_path: str | None = None,
        streetclip_path: str | None = None,
        top_k: int = 2000,
        link_km: float = 250.0,
        multi_view: bool = False,
        refine: bool = False,
    ):
        self.device = device
        self.use_country_prior = use_country_prior
        self.country_weight = country_weight
        self.namer = PlaceNamer(online=online_names)
        self.clip_path = clip_path
        self.streetclip_path = streetclip_path
        self.top_k = top_k
        self.link_km = link_km
        self.multi_view = multi_view
        self.refine = refine
        self._locator = None
        self._country = None

    @property
    def locator(self):
        if self._locator is None:
            from .model import GeoCLIPLocator

            self._locator = GeoCLIPLocator(self.device, self.clip_path)
        return self._locator

    @property
    def country_model(self):
        if self._country is None:
            from .country import CountryPrior

            self._country = CountryPrior(self.device, self.streetclip_path, allowed_codes=self.gallery_countries())
        return self._country

    def gallery_countries(self, min_points: int = 25) -> list[str]:
        """Countries with at least ``min_points`` of GeoCLIP's 100K gallery coordinates."""
        from collections import Counter

        loc = self.locator
        counts = Counter(country_codes(loc.gallery_lat, loc.gallery_lon))
        return sorted(cc for cc, n in counts.items() if cc and n >= min_points)

    # ------------------------------------------------------------------
    def analyze(self, image, use_country_prior: Optional[bool] = None):
        """Model-only part: returns (feat, cand_lat, cand_lon, cand_prob, clusters, countries)."""
        from .model import load_image

        img = load_image(image)
        feat = self.locator.embed(img, self.multi_view)
        countries, cprobs = [], None
        use_cp = self.use_country_prior if use_country_prior is None else use_country_prior
        if use_cp:
            cprobs = self.country_model.predict(img, self.multi_view)
            countries = self.country_model.top(cprobs, 5)
        lat, lon, probs, clusters = self.candidates(feat, cprobs)
        return feat, lat, lon, probs, clusters, countries

    def candidates(self, feat, country_probs=None, country_weight: Optional[float] = None):
        """Gallery top-k for an image embedding, optionally re-weighted by country, then clustered."""
        loc = self.locator
        logits = loc.score_gallery(feat)
        k = min(self.top_k, len(logits))
        idx = np.argpartition(-logits, k - 1)[:k]
        idx = idx[np.argsort(-logits[idx])]
        lat, lon = loc.gallery_lat[idx], loc.gallery_lon[idx]
        probs = softmax(logits[idx])
        if country_probs is not None:
            w = self.country_weight if country_weight is None else country_weight
            cm = self.country_model
            probs = fuse_country_prior(probs, cm.lookup(country_probs, country_codes(lat, lon)), w)
        clusters = cluster_candidates(lat, lon, probs, link_km=self.link_km)
        return lat, lon, probs, clusters

    def pin_for(self, feat, lat, lon, cluster: Cluster) -> tuple[float, float]:
        """Pin for a region: its most likely gallery location (optionally refined).

        The gallery coordinates are places where real photos were taken, which
        measured better than the region's weighted centre or a refined pin.
        """
        top = int(cluster.members[0])  # members are in descending probability order
        if not self.refine:
            return float(lat[top]), float(lon[top])
        m = cluster.members[:64]
        return self.locator.refine(
            feat,
            np.concatenate([lat[m], [cluster.lat]]),
            np.concatenate([lon[m], [cluster.lon]]),
            anchor=(cluster.lat, cluster.lon),
            max_km=max(2.0 * cluster.radius_km, 25.0),
        )

    def locate(self, image, use_exif: bool = True, n_regions: int = 5, use_country_prior=None) -> LocateResult:
        t0 = time.perf_counter()
        photo = read_photo_info(image) if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__") else PhotoInfo()
        feat, lat, lon, probs, clusters, countries = self.analyze(image, use_country_prior)
        t1 = time.perf_counter()

        regions = []
        for i, c in enumerate(clusters[:n_regions]):
            plat, plon = self.pin_for(feat, lat, lon, c)
            regions.append(Region(plat, plon, c.mass, c.radius_km, self.namer.describe(plat, plon)))
        t2 = time.perf_counter()

        top = regions[0]
        cands = [(float(a), float(b), float(p)) for a, b, p in zip(lat[:300], lon[:300], probs[:300])]
        timings = {"model_s": round(t1 - t0, 2), "refine_and_names_s": round(t2 - t1, 2)}

        if use_exif and photo.has_gps:
            place = self.namer.describe(photo.lat, photo.lon, zoom=16)
            return LocateResult("exif", photo.lat, photo.lon, 0.01, 1.0, place, regions, cands, photo,
                                model_guess=top, countries=countries, timings=timings)
        return LocateResult("model", top.lat, top.lon, top.radius_km, top.confidence, top.place, regions,
                            cands, photo, model_guess=top, countries=countries, timings=timings)
