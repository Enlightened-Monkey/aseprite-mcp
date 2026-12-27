import math

import pytest

from aseprite_mcp.pixelart.camera import Camera


def test_iso_is_two_to_one():
    c = Camera.parse("iso")
    assert c.slopes == pytest.approx((0.5, 0.5)) and c.flat == pytest.approx(0.5)


@pytest.mark.parametrize("a,b", [(0.5, 0.5), (0.3, 0.8), (1.0, 0.25)])
def test_slopes_round_trip_and_match_projection(a, b):
    c = Camera.from_slopes(a, b)
    assert c.slopes == pytest.approx((a, b))
    x, y = c.project(10, 0)
    assert -y / x == pytest.approx(a)
    x, y = c.project(0, 10)
    assert y / x == pytest.approx(b)  # goes left and up


def test_ellipse_gives_the_elevation():
    assert Camera.from_ellipse(20, 10).elevation == pytest.approx(30)


def test_points_along_the_view_direction_coincide():
    c = Camera(37, 20)
    assert c.project(*c.toward_viewer()) == pytest.approx((0, 0), abs=1e-9)
    assert math.hypot(*c.toward_viewer()) == pytest.approx(1)


def test_parse_forms_and_refusals():
    assert Camera.parse("40, 10") == Camera(40, 10) == Camera.parse('{"elevation": 40, "yaw": 10}')
    for bad in ((0, 1), (2, 2)):
        with pytest.raises(ValueError):
            Camera.from_slopes(*bad)
    with pytest.raises(ValueError):
        Camera(95, 0)
