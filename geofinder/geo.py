"""Pure geometry helpers: distances, spherical means, clustering and sampling.

Everything here is numpy-only so it can be unit-tested without the model.
Coordinates are always (latitude, longitude) in decimal degrees, WGS84.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EARTH_RADIUS_KM = 6371.0088
KM_PER_DEG_LAT = 111.195


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_unit(lat, lon):
    """Lat/lon in degrees -> unit vectors, shape (..., 3)."""
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def from_unit(xyz):
    """Unit vectors (..., 3) -> (lat, lon) in degrees."""
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon


def weighted_center(lats, lons, weights=None):
    """Weighted mean position on the sphere (handles the date line correctly)."""
    v = to_unit(lats, lons)
    w = np.ones(len(v)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones(len(v))
    m = (v * w[:, None]).sum(axis=0)
    norm = np.linalg.norm(m)
    if norm < 1e-12:  # antipodal points cancel out; fall back to the heaviest point
        i = int(np.argmax(w))
        return float(lats[i]), float(lons[i])
    lat, lon = from_unit(m / norm)
    return float(lat), float(lon)


def weighted_quantile(values, weights, q):
    """Weighted quantile q in [0, 1] of 1-D values."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.quantile(v, q))
    idx = int(np.searchsorted(cw, q * cw[-1], side="left"))
    return float(v[min(idx, len(v) - 1)])


@dataclass
class Cluster:
    lat: float
    lon: float
    mass: float  # summed model probability of the members
    radius_km: float  # radius holding ~68% of the cluster's probability mass
    members: np.ndarray = field(repr=False)  # indices into the input arrays


def cluster_candidates(lats, lons, probs, link_km=250.0, min_radius_km=1.0):
    """Greedy probability-ordered clustering.

    Candidates are visited from most to least likely; each one joins the first
    existing cluster whose seed lies within ``link_km``, otherwise it starts a
    new cluster. Returns clusters sorted by total probability mass.
    """
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    if not (len(lats) == len(lons) == len(probs)):
        raise ValueError("lats, lons and probs must have the same length")
    order = np.argsort(-probs)
    seeds: list[int] = []
    groups: list[list[int]] = []
    for i in order:
        if seeds:
            d = haversine_km(lats[i], lons[i], lats[seeds], lons[seeds])
            j = int(np.argmin(d))
            if d[j] <= link_km:
                groups[j].append(int(i))
                continue
        seeds.append(int(i))
        groups.append([int(i)])

    clusters = []
    for g in groups:
        idx = np.array(g, dtype=np.int64)
        w = probs[idx]
        clat, clon = weighted_center(lats[idx], lons[idx], w)
        d = haversine_km(clat, clon, lats[idx], lons[idx])
        radius = max(weighted_quantile(d, w, 0.68), min_radius_km)
        clusters.append(Cluster(clat, clon, float(w.sum()), float(radius), idx))
    clusters.sort(key=lambda c: -c.mass)
    return clusters


def wrap_lon(lon):
    return (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0


def jitter_points(lats, lons, sigma_km, n_per_point, rng):
    """Gaussian samples around each point, sigma given in km (local tangent plane)."""
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    base_lat = np.repeat(lats, n_per_point)
    base_lon = np.repeat(lons, n_per_point)
    dlat = rng.normal(0.0, sigma_km / KM_PER_DEG_LAT, size=base_lat.shape)
    coslat = np.maximum(np.cos(np.radians(base_lat)), 0.05)
    dlon = rng.normal(0.0, 1.0, size=base_lon.shape) * sigma_km / (KM_PER_DEG_LAT * coslat)
    new_lat = np.clip(base_lat + dlat, -89.9, 89.9)
    new_lon = wrap_lon(base_lon + dlon)
    return new_lat, new_lon


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()
