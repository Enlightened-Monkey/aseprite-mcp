import numpy as np
import pytest

from aseprite_mcp.pixelart import elements as E

RED, BLUE, GREEN = (200, 40, 40, 255), (40, 40, 200, 255), (40, 200, 40, 255)


def _img():
    img = np.zeros((16, 24, 4), np.uint8)
    img[2:10, 2:8] = RED      # 48 px body
    img[4:7, 8:12] = BLUE     # 12 px wing touching the body
    img[12:14, 16:20] = GREEN  # 8 px separate piece
    img[0, 23] = RED          # 1 px speck
    return img


def test_silhouettes_are_sorted_by_area_and_specks_are_dropped():
    labels, els = E.find(_img())
    assert [(e["name"], e["area"]) for e in els] == [("silhouette-1", 60), ("silhouette-2", 8)]
    assert els[0]["bbox"] == [2, 2, 10, 8] and els[1]["bbox"] == [16, 12, 4, 2]
    assert els[0]["colour"] == "#C82828"
    assert labels[0, 23] == -1 and (labels == 0).sum() == 60


def test_gap_joins_a_broken_outline():
    img = _img()
    img[12:14, 17] = 0     # splits the green piece in two, one column apart
    assert len(E.find(img, min_pixels=1)[1]) == 4
    assert len(E.find(img, gap=1, min_pixels=1)[1]) == 3


def test_regions_split_by_colour():
    labels, els = E.find(_img(), "regions")
    assert [e["area"] for e in els] == [48, 12, 8]
    assert {e["colour"] for e in els} == {"#C82828", "#2828C8", "#28C828"}


def test_boxes_keep_order_and_smaller_box_wins():
    labels, els = E.find(_img(), "boxes", [(0, 0, 12, 10), (8, 4, 4, 3)])
    assert [(e["name"], e["area"], e["bbox"]) for e in els] == [
        ("boxes-1", 48, [2, 2, 6, 8]), ("boxes-2", 12, [8, 4, 4, 3])]
    assert labels[5, 9] == 1


def test_points_pick_the_silhouette_and_dedupe():
    labels, els = E.find(_img(), "points", [(17, 12), (3, 3), (4, 3)])
    assert [e["area"] for e in els] == [8, 60]


@pytest.mark.parametrize("mode,items", [("boxes", [(20, 0, 3, 3)]), ("points", [(0, 15)]), ("boxes", None),
                                        ("blobs", None)])
def test_bad_input_raises(mode, items):
    with pytest.raises(ValueError):
        E.find(_img(), mode, items)


def test_select_by_name_and_point():
    img = _img()
    assert E.select(img, "silhouette-2").sum() == 8
    assert E.select(img, "17,12").sum() == 8
    for bad in ("silhouette-9", "wing", "1,2,3"):
        with pytest.raises(ValueError):
            E.select(img, bad)


def test_parse_box():
    assert E.parse_box("1,2,3,4") == (1, 2, 3, 4)
    for bad in ("1,2,3", "a,b,c,d", "1,2,0,4"):
        with pytest.raises(ValueError):
            E.parse_box(bad)
