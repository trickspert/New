from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from geofinder.exif import dms_to_decimal, gps_from_ifd, read_photo_info, valid_latlon


def test_dms_to_decimal_signs():
    assert dms_to_decimal((40, 26, 46.302), "N") == pytest_approx(40.446195)
    assert dms_to_decimal((79, 58, 56.0), "W") == pytest_approx(-79.982222)
    assert dms_to_decimal(((33, 1), (52, 1), (0, 1)), b"S") == pytest_approx(-33.866667)


def test_dms_invalid():
    assert dms_to_decimal((1, (0, 0), 0), "N") is None
    assert dms_to_decimal(None, "N") is None


def test_valid_latlon():
    assert valid_latlon(10, 20)
    assert not valid_latlon(0, 0)
    assert not valid_latlon(91, 0)
    assert not valid_latlon(None, 3)


def test_gps_from_ifd_with_altitude_below_sea():
    lat, lon, alt = gps_from_ifd({1: "S", 2: (22, 54, 30.0), 3: "W", 4: (43, 12, 0.0), 5: b"\x01", 6: 12.5})
    assert lat == pytest_approx(-22.908333)
    assert lon == pytest_approx(-43.2)
    assert alt == -12.5


def test_gps_from_ifd_missing():
    assert gps_from_ifd({}) == (None, None, None)
    assert gps_from_ifd({1: "N", 2: (0, 0, 0), 3: "E", 4: (0, 0, 0)}) == (None, None, None)


def test_read_photo_info_roundtrip(tmp_path):
    img = Image.new("RGB", (32, 32), (10, 120, 30))
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    exif[0x0110] = "Model X"
    exif[0x8825] = {
        1: "N", 2: (IFDRational(46, 1), IFDRational(33, 1), IFDRational(30, 1)),
        3: "E", 4: (IFDRational(7, 1), IFDRational(59, 1), IFDRational(15, 1)),
    }
    p = tmp_path / "gps.jpg"
    img.save(p, exif=exif)
    info = read_photo_info(p)
    assert info.has_gps
    assert info.lat == pytest_approx(46.558333)
    assert info.lon == pytest_approx(7.9875)
    assert info.camera == "TestCam Model X"


def test_read_photo_info_without_exif(tmp_path):
    p = tmp_path / "plain.png"
    Image.new("RGB", (8, 8)).save(p)
    assert not read_photo_info(p).has_gps
    assert not read_photo_info(tmp_path / "missing.jpg").has_gps


def pytest_approx(v):
    import pytest

    return pytest.approx(v, abs=1e-5)
