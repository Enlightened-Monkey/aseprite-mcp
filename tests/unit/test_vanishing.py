"""pixelart/vanishing.py: edges built from a vanishing point pass, turned ones are measured."""
import math

import numpy as np
import pytest

from aseprite_mcp.pixelart import vanishing as VA

VPS = VA.parse_points({"main": [200, 50], "up": {"at": [60, -500], "level": False}})


def towards(x, y, t, point=(200, 50)):
    return [x, y, x + (point[0] - x) * t, y + (point[1] - y) * t]


def test_edges_built_from_the_point_pass_whichever_end_comes_first():
    a = towards(10, 90, 0.4)
    res = VA.judge([(a, "main"), (a[2:] + a[:2], "main"), (towards(30, 10, 0.5), "main")], VPS, 1.5)
    assert res["pass"] and res["misses"] == [] and res["edges_checked"] == 3 and "not_judged" not in res


def test_a_turned_edge_is_reported_with_the_right_error():
    x, y, x2, y2 = towards(10, 90, 0.4)
    turn = math.radians(5)
    dx, dy = x2 - x, y2 - y
    turned = [x, y, x + dx * math.cos(turn) - dy * math.sin(turn), y + dx * math.sin(turn) + dy * math.cos(turn)]
    res = VA.judge([(turned, "main")], VPS, 1.5)
    miss = res["misses"][0]
    assert not res["pass"] and miss["miss_deg"] == pytest.approx(5, abs=0.05)
    assert miss["miss_px"] == pytest.approx(math.hypot(dx, dy) * math.sin(turn), abs=0.05)


def test_odd_edges_do_not_crash():
    rows = [([60, 40, 60, 90], "up"), ([60, 40, 60.0000001, 90], "up"), ([5, 5, 5, 5], "main"),
            ([200, 50, 200, 50], "main"), ([100, 50, 300, 50], "main"), ([200, 50, 150, 50], "main"),
            ([190, 40, 210, 60], "main")]
    res = VA.judge(rows, VPS, 1.5)
    assert [r["edge"] for r in res["not_judged"]] == [[5, 5, 5, 5], [200, 50, 200, 50]]
    assert res["edges_checked"] == 5 and res["misses"] == [] and res["pass"]
    assert VA.judge_edge([100, 50, 280, 50], VPS["main"], 1.5)["runs_past_the_point"]
    nothing = VA.judge([], VPS, 1.5)
    assert not nothing["pass"] and "nothing was judged" in nothing["verdict"]


def test_level_points_off_the_horizon_are_named():
    assert VA.horizon_warnings(VPS, 50) == []
    assert "'main' is 10 px off" in VA.horizon_warnings(VPS, 60)[0] and len(VA.horizon_warnings(VPS, 60)) == 1


def test_guides_run_to_far_points_and_only_fill_empty_pixels():
    img = np.zeros((60, 80, 4), np.uint8)
    img[40, :] = (9, 9, 9, 255)
    count = VA.draw_guides(img, 50, VPS, [[10, 55], [40, 20]])
    assert count == (img[..., 3] > 0).sum() - 80 and count > 80
    assert (img[50] == VA.HORIZON_COLOR).all(axis=-1).sum() > 70
    assert (img[40] == (9, 9, 9, 255)).all()
    for colour in VA.POINT_COLORS[:2]:                          # one colour per vanishing point
        assert (img == colour).all(axis=-1).sum() > 20
    assert tuple(img[55, 10]) == VA.POINT_COLORS[1]             # both lines cross at a through point: the later one shows
    again = img.copy()
    assert VA.draw_guides(again, 50, VPS, [[10, 55], [40, 20]]) == 0
    off = np.zeros((60, 80, 4), np.uint8)
    VA.draw_guides(off, -5, VA.parse_points({"far": [1e6, 1e6]}), [[1e6, 1e6], [-900, -900]])   # must not crash


@pytest.mark.parametrize("call, match", [
    (lambda: VA.parse_points({}), "named vanishing points"),
    (lambda: VA.parse_points({"a": [1]}), "list of 2"),
    (lambda: VA.parse_points({"a": {"x": 1}}), "level"),
    (lambda: VA.parse_edges([{"edge": [1, 2, 3, 4]}], VPS), '"to" must name'),
    (lambda: VA.parse_edges([{"edge": [1, 2, 3], "to": "main"}], VPS), "list of 4"),
    (lambda: VA.parse_edges([[1, 2, 3, 4]], VPS), "edge 1"),
    (lambda: VA.parse_edges([{"edge": [1, 2, 3, 4], "to": ["main"]}], VPS), '"to" must name'),
    (lambda: VA.parse_through([[1]]), "list of 2"),
    (lambda: VA.judge([], VPS, -1), "tolerance"),
])
def test_bad_input_is_named(call, match):
    with pytest.raises(ValueError, match=match):
        call()
