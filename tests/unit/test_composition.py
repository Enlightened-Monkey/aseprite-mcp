"""pixelart/composition.py on synthetic scenes with known answers."""
import numpy as np
import pytest

from aseprite_mcp.pixelart import composition as CO


def canvas(w, h, colour=None):
    img = np.zeros((h, w, 4), np.uint8)
    if colour:
        img[:] = (*colour, 255)
    return img


def grey(v):
    return (v, v, v)


def layer(img, path="a", x=0, y=0, **kw):
    return {"path": path, "names": tuple(path.split("/")), "img": img, "x": x, "y": y, "shown": True, "opacity": 255,
            "cel_opacity": 255, "group_alpha": 1.0, "z": 0, "blend": 0, "normal_blend": True, **kw}


def block(w, h, colour):
    return canvas(w, h, colour)


def test_known_tone_span_shares_and_biggest_mass():
    img = canvas(100, 60, grey(255))
    img[:, :25] = (0, 0, 0, 255)
    stats, _, toned = CO.value_stats(img, 2)
    assert [t["L"] for t in stats["tones"]] == [0.0, 100.0] and stats["span"] == 100.0
    assert [t["share"] for t in stats["tones"]] == [0.25, 0.75]
    assert stats["tones"][0]["biggest_mass"] == {"box": [0, 0, 25, 60], "share": 0.25}
    assert stats["broken_up"] == 0 and toned[0, 0, 0] == 0 and toned[0, 50, 0] == 255


def test_a_transparent_background_is_left_out_not_counted_as_black():
    img = canvas(40, 40)
    img[10:30, 10:20] = (*grey(119), 255)
    img[10:30, 20:30] = (255, 255, 255, 255)
    stats, _, toned = CO.value_stats(img, 4)
    assert stats["visible_px"] == 400 and len(stats["tones"]) == 2
    assert stats["tones"][0]["L"] == pytest.approx(50, abs=0.2) and stats["span"] == pytest.approx(50, abs=0.2)
    assert toned[0, 0, 3] == 0
    with pytest.raises(ValueError, match="transparent"):
        CO.value_stats(canvas(4, 4), 3)


def test_small_islands_are_reported_as_broken_up_and_the_result_is_deterministic():
    img = canvas(100, 100, grey(40))
    img[50:, :] = (*grey(220), 255)
    for y in range(4, 40, 8):
        for x in range(4, 96, 8):
            img[y:y + 3, x:x + 3] = (*grey(220), 255)
    stats, _, _ = CO.value_stats(img, 2)
    assert stats["small_island_px"] == 10 and stats["broken_up"] == 0.03   # 60 squares, their corners blurred away
    assert CO.value_stats(img, 2)[0] == stats


def test_a_subject_on_an_exact_thirds_point():
    points = CO.guide_points(90, 60, "thirds")
    best = CO.nearest_guide([30.0, 20.0], points, 90, 60)
    assert (best["point"], best["dx"], best["dy"], best["distance_pct"]) == ([30.0, 20.0], 0.0, 0.0, 0.0)
    off = CO.nearest_guide([57.0, 44.0], points, 90, 60)
    assert (off["point"], off["dx"], off["dy"]) == ([60.0, 40.0], 3.0, -4.0)
    assert off["distance_pct"] == pytest.approx(100 * 5 / np.hypot(90, 60), abs=0.05)
    assert len(CO.guide_points(90, 60, "both")) == 8
    with pytest.raises(ValueError, match="guides"):
        CO.guide_points(90, 60, "fifths")


def test_a_subject_that_vanishes_on_one_side_only():
    img = canvas(120, 90, grey(40))
    img[20:70, 20:50] = (*grey(200), 255)        # behind the left side: the subject's own grey
    img[30:60, 50:80] = (*grey(200), 255)        # the subject
    mask = np.zeros((90, 120), bool)
    mask[30:60, 50:80] = True
    res = CO.contrast(img, mask, img, 2, 12)
    assert res["weakest_side"] == "left" and abs(res["left"]["diff"]) < 1
    assert min(res[s]["diff"] for s in ("right", "top", "bottom")) > 25
    assert res["all"]["diff"] > 25


def test_a_side_with_nothing_around_it_is_not_judged():
    img = canvas(40, 40, grey(40))
    mask = np.zeros((40, 40), bool)
    mask[10:30, 0:10] = True                     # against the left edge
    img[mask] = (*grey(200), 255)
    res = CO.contrast(img, mask, img, 2, 6)
    assert res["left"] is None and res["weakest_side"] in ("right", "top", "bottom")


def test_competitors_find_the_bright_spot_and_ignore_a_large_even_colour():
    img = canvas(360, 180, grey(60))
    img[:, :150] = (40, 60, 200, 255)            # a big saturated area: even, so not a competitor
    img[90:120, 60:90] = (*grey(230), 255)       # the subject
    img[30:40, 300:310] = (255, 255, 255, 255)   # a small light spot
    mask = np.zeros((180, 360), bool)
    mask[90:120, 60:90] = True
    found = CO.competitors(img, mask, np.zeros_like(mask))
    x, y, w, h = found[0]["box"]
    assert found[0]["n"] == 1 and x < 310 and x + w > 300 and y < 40 and y + h > 30, found      # on the spot
    assert all(not (b["box"][0] + b["box"][2] < 130) for b in found), found
    ignored = np.zeros_like(mask)
    ignored[0:70, 270:340] = True
    assert all(f["box"][0] + f["box"][2] <= 270 or f["box"][1] >= 70 for f in CO.competitors(img, mask, ignored))


def test_a_layer_cut_by_40_percent_and_backgrounds_left_out():
    layers = [layer(block(100, 50, grey(10)), "sky"), layer(block(10, 10, grey(200)), "g/rock", x=54, y=20),
              layer(block(5, 5, grey(200)), "far", x=80, y=20), layer(block(5, 5, grey(200)), "in", x=10, y=10),
              layer(block(5, 5, grey(200)), "off", x=80, y=20, shown=False)]
    cut, outside = CO.cut_layers(layers, (0, 0, 60, 50), 100, 50)
    assert cut == [{"layer": "g/rock", "visible_pct": 60.0, "past_edge_px": {"right": 4}}]
    assert outside == ["far"]


def test_art_outside_the_canvas_counts_as_cut():
    cut, _ = CO.cut_layers([layer(block(10, 10, grey(200)), "a", x=-4, y=0)], (0, 0, 60, 50), 60, 50)
    assert cut == [{"layer": "a", "visible_pct": 60.0, "past_edge_px": {"left": 4}, "off_canvas_px": 40}]


def _figure():
    img = canvas(20, 20)
    img[2:18, 2:18] = (200, 50, 50, 255)
    img[5:9, 5:15] = (50, 200, 50, 255)
    img[10:14, 5:15] = (50, 50, 200, 255)
    return img


def test_a_one_to_one_recolour_is_told_from_a_repaint():
    old = _figure()
    new = old.copy()
    new[(old == (50, 200, 50, 255)).all(-1)] = (250, 250, 0, 255)
    res = CO.compare_layer(layer(old), layer(new), 0, 0)
    assert res["status"] == "recoloured" and res["colours"] == [["#32C832", "#FAFA00", 40]] and res["changed_px"] == 40
    repaint = old.copy()
    repaint[5:9, 5:10] = (250, 250, 0, 255)          # one old colour becomes two
    assert CO.compare_layer(layer(old), layer(repaint), 0, 0)["status"] == "repainted"
    holed = old.copy()
    holed[3, 3] = 0                                  # another silhouette
    assert CO.compare_layer(layer(old), layer(holed), 0, 0)["status"] == "repainted"


def test_a_recolour_tolerates_one_percent_of_strays():
    old, new = canvas(20, 20, (200, 50, 50)), canvas(20, 20, (50, 50, 200))
    new[0, :4] = (0, 0, 0, 255)
    assert CO.compare_layer(layer(old), layer(new), 0, 0)["status"] == "recoloured"
    new[0, :5] = (0, 0, 0, 255)
    assert CO.compare_layer(layer(old), layer(new), 0, 0)["status"] == "repainted"


def test_art_with_a_colour_per_pixel_is_not_called_recoloured():
    rng = np.random.default_rng(1)
    old, new = canvas(20, 20, grey(0)), canvas(20, 20, grey(0))
    old[..., :3], new[..., :3] = rng.integers(0, 256, (2, 20, 20, 3))
    assert CO.compare_layer(layer(old), layer(new), 0, 0)["status"] == "repainted"


def test_a_pure_move_and_a_move_with_a_recolour():
    old = _figure()
    res = CO.compare_layer(layer(old, x=3, y=4), layer(old, x=8, y=2), 0, 0)
    assert res["status"] == "moved" and res["moved"] == [5, -2] and res["changed_px"] > 0
    new = old.copy()
    new[(old == (50, 50, 200, 255)).all(-1)] = (0, 0, 0, 255)
    res = CO.compare_layer(layer(old), layer(new, x=1), 0, 0)
    assert res["status"] == "recoloured" and res["moved"] == [1, 0]
    # the same pixels in a cel of another size are not a change
    padded = canvas(30, 30)
    padded[:20, :20] = old
    assert CO.compare_layer(layer(old), layer(padded), 0, 0) == {"layer": "a", "status": "unchanged"}


def test_added_removed_and_settings():
    art = _figure()
    assert CO.compare_layer(None, layer(art), 0, 0)["status"] == "added"
    assert CO.compare_layer(layer(art), None, 0, 0)["status"] == "removed"
    res = CO.compare_layer(layer(art), layer(art, opacity=128, shown=False), 0, 0)
    assert res["status"] == "unchanged" and res["settings_changed"] == {"opacity": [255, 128], "visible": [True, False]}


def test_an_enlarged_canvas_with_an_offset():
    before = canvas(40, 30, grey(80))
    before[10:20, 10:20] = (200, 0, 0, 255)
    after = canvas(80, 60, grey(80))
    after[25:35, 30:40] = (200, 0, 0, 255)
    res, changed = CO.compare_composites(before, after, 20, 15)
    assert res["changed_px"] == 0 and not changed.any() and res["new_canvas_px"] == 4800 - 1200
    assert res["lost_canvas_px"] == 0 and res["new_opaque_colours"]["count"] == 0
    assert CO.compare_composites(before, after, 0, 0)[0]["changed_px"] > 0
    assert CO.comparison_picture(before, after, changed, 20, 15).width > 80


def test_new_colours_soft_pixels_and_stray_pixels():
    before = canvas(20, 20, grey(80))
    after = before.copy()
    after[5, 5] = (10, 200, 10, 255)
    after[9, 9] = (80, 80, 80, 120)
    res, _ = CO.compare_composites(before, after, 0, 0)
    assert res["new_opaque_colours"] == {"count": 1, "most_used": ["#0AC80A"]}
    assert res["new_half_transparent_px"] == 1
    assert res["stray_pixels"] == {"before": 0, "after_same_area": 2, "change": 2, "after_whole_canvas": 2}


def test_a_crop_the_canvas_does_not_cover_is_hatched_not_resampled():
    img = canvas(20, 10, grey(90))
    panel = np.array(CO.crop_panel(img, (-5, 0, 30, 10), [], (0, 0), 2))
    assert panel.shape == (20, 60, 3) and tuple(panel[0, 20]) == (90, 90, 90) and panel[0, 0, 0] > panel[0, 0, 1]
