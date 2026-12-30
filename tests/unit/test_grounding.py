"""pixelart/grounding.py: a body on two legs, a ledge that ends at x = 60, its top at y = 50."""
import numpy as np
import pytest

from aseprite_mcp.pixelart import grounding as GR


def figure(x=10, y=50, legs=(4, 24)):
    """A 30x14 body with two 6 px wide legs; its soles are the row y - 1."""
    m = np.zeros((80, 100), bool)
    m[y - 24:y - 10, x:x + 30] = True
    for dx in legs:
        m[y - 10:y, x + dx:x + dx + 6] = True
    return m


def ledge(end=60, top=50):
    m = np.zeros((80, 100), bool)
    m[top:, :end] = True
    return m


def test_both_feet_on_flat_ground_stand():
    res = GR.judge(figure(), ledge())
    assert res["pass"] and res["verdict"] == "all 2 feet stand" and "shared_move" not in res
    assert [(f["at"], f["span"], f["width"], f["support"]) for f in res["feet"]] == [
        ([16, 49], [14, 19], 6, 1.0), ([36, 49], [34, 39], 6, 1.0)]


def test_a_foot_half_over_the_ledge_is_caught_and_the_move_fixes_it():
    res = GR.judge(figure(x=33), ledge())          # the right leg spans 57-62, the ledge ends at 59
    left, right = res["feet"]
    assert not res["pass"] and left["verdict"] == "stands" and "move" not in left
    assert right["verdict"] == "partly over the edge" and right["support"] == 0.5 and right["move"] == [-2, 0]
    assert res["shared_move"] == [-2, 0]           # 5 of 6 columns on the ledge is enough
    assert GR.judge(figure(x=31), ledge())["pass"]


def test_a_foot_in_the_air_and_one_inside_the_ground():
    high = GR.judge(figure(y=46), ledge())
    assert [f["verdict"] for f in high["feet"]] == ["in the air"] * 2 and high["shared_move"] == [0, 4]
    assert GR.judge(figure(y=50), ledge())["pass"]
    assert GR.judge(figure(y=53), ledge())["pass"]     # sunk feet are not judged: there is ground under them
    far = GR.judge(figure(y=26), ledge(), search=8)
    assert far["shared_move"] is None and far["feet"][0]["move"] is None


def test_ground_that_only_the_figure_hides_still_counts():
    m = figure()
    hidden = np.zeros_like(m)
    hidden[49, :] = m[49, :]                        # ground drawn only on the pixels the soles cover
    assert GR.judge(m, hidden)["pass"]


def test_a_rounded_sole_on_flat_ground_counts_whole():
    yy, xx = np.mgrid[0:80, 0:100] + 0.5
    res = GR.judge(np.hypot(xx - 30, yy - 30) < 20, ledge())
    assert len(res["feet"]) == 1 and res["pass"] and res["feet"][0]["support"] == 1.0


def test_one_leg_lifted_a_little_is_still_found():
    m = figure()
    m[46:50, 34:40] = False
    res = GR.judge(m, ledge())
    assert [f["verdict"] for f in res["feet"]] == ["stands", "in the air"] and res["feet"][1]["move"] == [0, 4]


def test_foot_boxes_replace_the_search():
    res = GR.judge(figure(), ledge(), boxes=[[34, 40, 6, 12]])
    assert len(res["feet"]) == 1 and res["feet"][0]["span"] == [34, 39] and res["pass"]
    with pytest.raises(ValueError, match="holds no pixel"):
        GR.judge(figure(), ledge(), boxes=[[0, 0, 5, 5]])


def test_a_very_wide_comb_of_feet_is_read():
    m = np.zeros((40, 6000), bool)
    m[0:20], m[20:30, ::4] = True, True
    ground = np.zeros_like(m)
    ground[30:] = True
    res = GR.judge(m, ground, search=2)
    assert res["pass"] and len(res["feet"]) == 1500 and res["feet"][1]["span"] == [4, 4]


def test_no_feet_or_no_ground_is_a_plain_no():
    empty = np.zeros((80, 100), bool)
    for res, word in ((GR.judge(empty, ledge()), "no feet"), (GR.judge(figure(), empty), "no ground")):
        assert not res["pass"] and res["verdict"].startswith(word) and res["feet"] == []
    with pytest.raises(ValueError, match="search"):
        GR.judge(figure(), ledge(), search=65)
