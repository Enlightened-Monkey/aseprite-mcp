"""Unit tests for pixel maps (no Aseprite needed)."""
import json

import numpy as np
import pytest

from aseprite_mcp.pixelart import pixelmap as PM

RED, BLUE, GOLD = (200, 40, 40, 255), (40, 40, 200, 255), (240, 200, 60, 255)


def _img(w=12, h=10):
    img = np.zeros((h, w, 4), np.uint8)
    img[2:6, 1:5] = RED
    img[2:6, 5:9] = BLUE
    img[3, 3] = GOLD
    img[8, 8] = (10, 20, 30, 128)  # semi-transparent
    return img


def _rows(text):
    return [ln.split("|", 1)[1] for ln in text.splitlines() if "|" in ln and ln.split("|")[0].strip().isdigit()]


def _palette(text):
    return json.loads(text.split("palette (pass back as palette= to keep characters stable): ")[1])


def test_read_grid_legend_and_rulers():
    text = PM.read_map(_img(), 0, 0, 12, 10)
    rows = _rows(text)
    assert len(rows) == 10 and all(len(r) == 12 for r in rows)
    assert rows[0] == "." * 12 and rows[1] == "." * 12
    pal = _palette(text)
    assert set(pal.values()) == {"#c82828", "#2828c8", "#f0c83c", "#0a141e80"}
    ch = {v: k for k, v in pal.items()}
    assert rows[3][3] == ch["#f0c83c"] and rows[8][8] == ch["#0a141e80"]
    assert "|0         1" in text.splitlines()[1] and "|012345678901" in text.splitlines()[2]
    assert "8 px" not in text and "  1 px" in text


def test_characters_stay_stable_with_palette():
    img = _img()
    first = _palette(PM.read_map(img, 0, 0, 12, 10))
    other = img.copy()
    other[0, 0] = (1, 2, 3, 255)  # a new, rarer colour must not move the others
    other[2:6, 1:5] = BLUE        # red disappears, the counts reorder
    text = PM.read_map(other, 0, 0, 12, 10, PM.parse_palette(first))
    second = _palette(text)
    for ch, hexv in first.items():
        if hexv in second.values():
            assert second[ch] == hexv
    assert second.get(next(c for c, v in first.items() if v == "#2828c8")) == "#2828c8"
    assert "#010203" in second.values()


def test_limits_are_reported():
    big = np.zeros((120, 120, 4), np.uint8)
    with pytest.raises(ValueError, match="96x96"):
        PM.read_map(big, 0, 0, 97, 10)
    rng = np.random.default_rng(1)
    noisy = np.concatenate([rng.integers(0, 256, (20, 20, 3)), np.full((20, 20, 1), 255)], -1).astype(np.uint8)
    with pytest.raises(ValueError, match="distinct colours; the limit is 90"):
        PM.read_map(noisy, 0, 0, 20, 20)
    # exactly 90 colours is fine
    img = np.zeros((9, 10, 4), np.uint8)
    img[..., 3] = 255
    img[..., 0] = np.arange(90).reshape(9, 10)
    assert len(_palette(PM.read_map(img, 0, 0, 10, 9))) == 90


def test_clipping_is_reported():
    text = PM.read_map(_img(), 8, 6, 10, 10)
    assert "clipped" in text and len(_rows(text)) == 4
    with pytest.raises(ValueError, match="outside"):
        PM.read_map(_img(), 50, 50, 4, 4)


def test_read_then_write_changes_nothing():
    img = _img()
    text = PM.read_map(img, 0, 0, 12, 10)
    out = PM.apply_map(img, 0, 0, _rows(text), _palette(text))
    assert not PM.changed_mask(img, out).any()
    # a window in the middle too
    text = PM.read_map(img, 2, 1, 7, 8)
    out = PM.apply_map(img, 2, 1, _rows(text), _palette(text))
    assert (out == img).all()


def test_write_keep_erase_and_count():
    img = _img()
    out = PM.apply_map(img, 1, 2, ["a b", " . ", "ab "], {"a": "#00ff00", "b": "#ff000080"})
    assert tuple(out[2, 1]) == (0, 255, 0, 255) and tuple(out[2, 3]) == (255, 0, 0, 128)
    assert tuple(out[2, 2]) == RED                  # space keeps
    assert out[3, 2, 3] == 0                        # '.' erases
    assert tuple(out[4, 2]) == (255, 0, 0, 128)
    assert img[2, 1].tolist() == list(RED)          # input untouched
    out = PM.apply_map(img, 1, 2, ["xy"], {"y": "#0000ff"}, keep="x")
    assert tuple(out[2, 1]) == RED and tuple(out[2, 2]) == (0, 0, 255, 255)


@pytest.mark.parametrize("rows,legend,keep,msg", [
    (["aa", "a"], {"a": "#fff"}, " ", "equal width"),
    (["az"], {"a": "#fff"}, " ", "not in the legend.*row 0 col 1 'z'"),
    (["a"], {"a": "red"}, " ", "invalid colour"),
    (["a"], {".": "#fff"}, " ", "reserved"),
    (["a"], {"a": "#fff"}, "ab", "exactly one"),
    (["a" * 5], {"a": "#fff"}, " ", "does not fit"),
    ([], {"a": "#fff"}, " ", "non-empty"),
])
def test_write_validation_rejects_before_changing_anything(rows, legend, keep, msg):
    img = _img()
    with pytest.raises(ValueError, match=msg):
        PM.apply_map(img, 10, 0, rows, legend, keep) if msg == "does not fit" else PM.apply_map(img, 0, 0, rows, legend, keep)
    assert (img == _img()).all()


def test_replace_colors_box_and_connected_area():
    img = _img()
    img[7, 1:3] = RED   # same colour elsewhere, not connected to the block
    out, counts = PM.replace_colors(img, (0, 0, 12, 10), {"#c82828": "#00ff00"})
    assert counts == {"#c82828": 17} and (out[7, 1:3, 1] == 255).all()
    out, counts = PM.replace_colors(img, (0, 0, 12, 10), {"#c82828": "#00ff00", "#2828c8": "#ff00ff"}, seed=(1, 2))
    assert counts == {"#c82828": 15, "#2828c8": 16} and tuple(out[7, 1]) == RED   # gold hole at (3,3) stays
    with pytest.raises(ValueError, match="not in the mapping"):
        PM.replace_colors(img, (0, 0, 12, 10), {"#c82828": "#00ff00"}, seed=(5, 2))
    out, counts = PM.replace_colors(img, (0, 0, 12, 10), {"transparent": "#111"})
    assert counts["#00000000"] == 12 * 10 - 32 - 2 - 1
    out, _ = PM.replace_colors(img, (0, 0, 12, 10), {"#0a141e80": "transparent"})
    assert out[8, 8, 3] == 0
    # a 6-digit key matches opaque pixels only, never the 50% one
    _, counts = PM.replace_colors(img, (0, 0, 12, 10), {"#0a141e": "#fff"})
    assert counts == {}


def test_paint_ops_and_validation():
    img = np.zeros((16, 16, 4), np.uint8)
    ops = [
        {"op": "polygon", "points": [[2, 2], [12, 2], [12, 12], [2, 12]], "color": "#ff0000", "outline": "#000000"},
        {"op": "line", "x0": 0, "y0": 15, "x1": 15, "y1": 15, "color": "#00ff00"},
        {"op": "polyline", "points": [[4, 4], [8, 6], [10, 4]], "color": "#0000ff"},
        {"op": "pixel", "x": 6, "y": 8, "color": "#ffffff"},
        {"op": "fill", "x": 5, "y": 10, "color": "#ffff00"},          # sees the earlier ops
        {"op": "pixels", "points": [[0, 0], [1, 0]], "color": "transparent"},
    ]
    out, touched = PM.paint(img, ops)
    assert tuple(out[2, 2]) == (0, 0, 0, 255) and tuple(out[7, 3]) == (255, 255, 0, 255)
    assert tuple(out[8, 6]) == (255, 255, 255, 255) and (out[15, :, 1] == 255).all()
    assert out[3:12, 3:12, 3].min() == 255                              # filled, no holes
    assert len(touched) == 6 and touched[3] == 1
    assert img.sum() == 0
    for bad, msg in [([{"op": "pixel", "x": 99, "y": 0, "color": "#fff"}], "op 0.*outside"),
                     ([{"op": "pixel", "x": 1, "y": 1}], "missing 'color'"),
                     ([{"op": "blob", "color": "#fff"}], "unknown op"),
                     ([{"op": "line", "x0": 1.5, "y0": 0, "x1": 3, "y1": 3, "color": "#fff"}], "whole number"),
                     ([{"op": "polygon", "points": [[0, 0], [1, 1]], "color": "#fff"}], "at least 3"),
                     ("not json", "not valid JSON"), ([], "non-empty")]:
        with pytest.raises(ValueError, match=msg):
            PM.paint(img, bad)


def test_curve_op_paints_a_connected_stroke():
    out, touched = PM.paint(np.zeros((40, 40, 4), np.uint8),
                            [{"op": "curve", "points": [[2, 38], [2, 14], [30, 14]], "color": "#2A1B2E"}])
    assert touched[0] > 30 and tuple(out[38, 2]) == (42, 27, 46, 255) and tuple(out[14, 30]) == (42, 27, 46, 255)


def test_polygon_includes_vertex_pixels_and_clips():
    out, _ = PM.paint(np.zeros((8, 8, 4), np.uint8),
                      [{"op": "polygon", "points": [[1, 1], [6, 1], [3, 6]], "color": "#fff"}])
    assert all(out[y, x, 3] == 255 for x, y in [(1, 1), (6, 1), (3, 6), (3, 3)])
    out, _ = PM.paint(np.zeros((8, 8, 4), np.uint8),
                      [{"op": "line", "x0": -5, "y0": 3, "x1": 20, "y1": 3, "color": "#fff"}])
    assert (out[3, :, 3] == 255).all()


def test_fill_on_transparent_and_noop():
    img = np.zeros((6, 6, 4), np.uint8)
    img[2, :] = RED
    out, t = PM.paint(img, [{"op": "fill", "x": 0, "y": 0, "color": "#0f0"}])
    assert t == [12] and out[0, 0, 1] == 255 and out[3, 0, 3] == 0 and out[2, 0, 0] == 200
    _, t = PM.paint(out, [{"op": "fill", "x": 0, "y": 0, "color": "#0f0"}])
    assert t == [0]


def test_render_view_sizes_pixels_and_labels_outside():
    img = _img(20, 20)
    one = PM.render_view([("a", img)], 0, 0, 12, 10, scale=8, grid=False)
    two = PM.render_view([("a", img), ("b", img)], 0, 0, 12, 10, scale=8, grid=False)
    assert two.width > one.width * 1.8 and two.height == one.height
    a = np.array(one)
    gut_l, top = 7 * len(str(10)) + 6, 16 + 14
    # a pixel centre shows its exact colour; empty pixels show the grey checker
    assert tuple(a[top + 3 * 8 + 4, gut_l + 12 + 1 * 8 + 4]) == RED[:3]
    assert tuple(a[top + 3 * 8 + 4, gut_l + 12 + 3 * 8 + 4]) == GOLD[:3]
    bg = a[top + 4, gut_l + 12 + 4]
    assert bg[0] == bg[1] == bg[2] and 150 <= bg[0] <= 190
    g = np.array(PM.render_view([("a", img)], 0, 0, 12, 10, scale=8, grid=True))
    assert tuple(g[top + 3 * 8 + 4, gut_l + 12 + 1 * 8 + 4]) == RED[:3]   # grid never changes a pixel centre
    assert not (g == a).all()                                              # but is drawn
    with pytest.raises(ValueError, match="limit"):
        PM.render_view([("a", img)], 0, 0, 90, 90, scale=32)


def test_legend_letters_follow_the_colour_not_the_region():
    img = _img()
    img[8, 1:5] = GOLD
    letters = lambda txt: {line.split()[1]: line.split()[0] for line in txt.splitlines() if line.startswith("  ") and "px" in line}
    whole = letters(PM.read_map(img, 0, 0, 12, 10))
    part = letters(PM.read_map(img, 5, 2, 4, 4))                     # only BLUE (and air): fewer colours, other counts
    gold_only = letters(PM.read_map(img, 1, 8, 4, 1))
    assert part["#2828c8"] == whole["#2828c8"] and gold_only["#f0c83c"] == whole["#f0c83c"]
    assert letters(PM.read_map(img, 0, 0, 12, 10)) == whole           # a second call agrees
