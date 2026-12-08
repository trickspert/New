import numpy as np
import pytest

from geofinder.model import letterbox, make_views
from geofinder.pipeline import fuse_country_prior
from PIL import Image


def test_fuse_weight_zero_is_identity():
    p = np.array([0.6, 0.3, 0.1])
    assert fuse_country_prior(p, np.array([0.01, 0.9, 0.09]), 0.0) == pytest.approx(p)


def test_fuse_moves_mass_toward_likely_country():
    p = np.array([0.5, 0.5])
    out = fuse_country_prior(p, np.array([0.9, 0.1]), 1.0)
    assert out.sum() == pytest.approx(1.0)
    assert out[0] == pytest.approx(0.9)


def test_views_for_wide_tall_square():
    assert len(make_views(Image.new("RGB", (900, 300)))) == 4
    assert len(make_views(Image.new("RGB", (300, 900)))) == 4
    assert len(make_views(Image.new("RGB", (500, 480)))) == 2
    assert len(make_views(Image.new("RGB", (900, 300)), multi_view=False)) == 1


def test_letterbox_keeps_whole_frame():
    lb = letterbox(Image.new("RGB", (400, 100), (255, 0, 0)))
    assert lb.size == (400, 400)
    assert lb.getpixel((200, 200)) == (255, 0, 0)
    assert lb.getpixel((200, 10)) != (255, 0, 0)
