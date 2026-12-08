import numpy as np
import pytest

from geofinder.geo import (
    cluster_candidates,
    haversine_km,
    jitter_points,
    softmax,
    weighted_center,
    weighted_quantile,
)


def test_haversine_known_distance():
    # Paris -> London is ~344 km
    assert haversine_km(48.8566, 2.3522, 51.5074, -0.1278) == pytest.approx(343.5, abs=2)
    assert haversine_km(10, 20, 10, 20) == pytest.approx(0.0, abs=1e-9)


def test_haversine_antipodes_is_half_circumference():
    assert haversine_km(0, 0, 0, 180) == pytest.approx(np.pi * 6371.0088, rel=1e-6)


def test_weighted_center_across_date_line():
    lat, lon = weighted_center(np.array([0.0, 0.0]), np.array([179.0, -179.0]))
    assert lat == pytest.approx(0.0, abs=1e-6)
    assert abs(abs(lon) - 180.0) < 1e-6  # not 0 (which a naive mean would give)


def test_weighted_center_respects_weights():
    lat, _ = weighted_center(np.array([0.0, 10.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert lat == pytest.approx(0.0, abs=1e-9)


def test_weighted_quantile():
    assert weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.5) == 2
    assert weighted_quantile([1, 100], [0.99, 0.01], 0.68) == 1


def test_cluster_groups_nearby_and_orders_by_mass():
    lats = np.array([48.85, 48.86, 48.80, -33.86, -33.87])
    lons = np.array([2.35, 2.30, 2.40, 151.2, 151.21])
    probs = np.array([0.3, 0.2, 0.1, 0.25, 0.15])
    cl = cluster_candidates(lats, lons, probs, link_km=100)
    assert len(cl) == 2
    assert cl[0].mass == pytest.approx(0.6)  # Paris group
    assert cl[0].lat == pytest.approx(48.84, abs=0.05)
    assert sorted(cl[1].members.tolist()) == [3, 4]
    assert cl[0].radius_km < 10


def test_cluster_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        cluster_candidates([1, 2], [1], [0.5, 0.5])


def test_jitter_stays_valid_and_near():
    rng = np.random.default_rng(0)
    lat, lon = jitter_points(np.array([89.95, 0.0]), np.array([179.99, 0.0]), 5.0, 200, rng)
    assert lat.shape == (400,)
    assert np.all((lat >= -89.9) & (lat <= 89.9))
    assert np.all((lon >= -180) & (lon < 180))
    d = haversine_km(0.0, 0.0, lat[200:], lon[200:])
    assert np.median(d) < 10


def test_softmax_is_stable():
    p = softmax(np.array([1000.0, 1000.0]))
    assert p == pytest.approx([0.5, 0.5])


def test_cluster_members_start_with_most_likely():
    lats = np.array([10.0, 10.1, 10.2])
    lons = np.array([10.0, 10.1, 10.2])
    probs = np.array([0.2, 0.5, 0.3])
    (c,) = cluster_candidates(lats, lons, probs, link_km=100)
    assert c.members[0] == 1  # pin_for relies on this ordering
