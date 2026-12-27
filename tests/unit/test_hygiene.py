"""Strict pixel check: every fault class on small synthetic sprites, and clean sprites that must stay clean."""
import numpy as np

from aseprite_mcp.pixelart import hygiene as H

DARK = (24, 8, 6, 255)
SKIN = (240, 165, 128, 255)
PINK = (198, 115, 108, 255)
BROWN = (77, 40, 26, 255)
GREY = (150, 138, 132, 255)
COCOA = (120, 66, 56, 255)
STONE = (200, 198, 190, 255)


def canvas(w=40, h=30):
    return np.zeros((h, w, 4), np.uint8)


def outlined_box(img, x, y, w, h, fill):
    """A filled rectangle with a 1-px dark outline: its outer size is w x h."""
    img[y:y + h, x:x + w] = DARK
    img[y + 1:y + h - 1, x + 1:x + w - 1] = fill


def finds(img, check, cls=None):
    return [f for f in H.inspect(img)["findings"] if f["check"] == check and (cls is None or f["class"] == cls)]


def test_clean_sprite_passes():
    img = canvas()
    outlined_box(img, 4, 4, 14, 10, SKIN)
    outlined_box(img, 22, 12, 12, 12, STONE)      # a second object, a gap away
    assert not [f for f in H.inspect(img)["findings"] if f["class"] == "fix"]
    assert H.report(img)["pass"]


def test_double_outline_where_two_objects_touch():
    img = canvas()
    outlined_box(img, 4, 4, 12, 10, SKIN)
    outlined_box(img, 16, 4, 12, 10, STONE)       # outlines side by side: a 2-px dark band
    hits = finds(img, "double_outline", "fix")
    assert hits and all(15 <= x <= 16 for f in hits for x, _ in f["pixels"])


def test_double_outline_on_silhouette():
    img = canvas()
    outlined_box(img, 6, 6, 20, 14, SKIN)
    img[5, 6:26] = DARK                           # a second outline row on top
    hits = finds(img, "double_outline", "fix")
    assert hits and {y for f in hits for _, y in f["pixels"]} == {5, 6}


def test_dark_fill_is_not_an_outline():
    img = canvas()
    outlined_box(img, 4, 4, 20, 16, SKIN)
    img[8:13, 8:14] = DARK                        # a dark opening, 6x5
    assert not finds(img, "double_outline")


def test_doubled_pixel_l_corner_and_knot():
    img = canvas()
    for i in range(10):                           # a 1-px diagonal line ...
        img[5 + i, 5 + i] = DARK
    img[9, 10] = DARK                             # ... with one doubled corner
    assert [5, 5] not in [p for f in finds(img, "doubled_pixel") for p in f["pixels"]]
    assert any([10, 9] in f["pixels"] or [9, 9] in f["pixels"] or [10, 10] in f["pixels"] for f in finds(img, "doubled_pixel"))
    img2 = canvas()
    img2[10, 4:20] = DARK
    img2[11:13, 12:14] = DARK                     # a 2x2 knot hanging on the line
    assert finds(img2, "doubled_pixel", "fix")


def _stair(rows, runs, tone=lambda i: DARK):
    img = canvas(sum(runs) + 8, len(runs) + 8)
    x, y = 3, 3
    for i, r in enumerate(runs):
        img[y, x:x + r] = tone(i)
        x += r
        y += 1
    return img


def test_jaggy_odd_step_in_a_regular_line():
    img = _stair(None, [2] * 6 + [1] + [2] * 6)
    assert finds(img, "jaggy", "fix")
    assert not finds(_stair(None, [2] * 13), "jaggy")


def test_stray_grey_pixel_in_warm_area_is_a_fix_but_smoothing_is_not():
    img = canvas(30, 20)
    img[:, :15] = SKIN
    img[:, 15:] = COCOA
    img[10, 15] = GREY                            # brightness lies between, hue and chroma do not
    hit = finds(img, "stray_pixel", "fix")
    assert [15, 10] in [p for f in hit for p in f["pixels"]]
    img = canvas(30, 20)
    img[:, :15] = SKIN
    img[:, 15:] = COCOA
    img[10, 14] = tuple(((np.array(SKIN) + np.array(COCOA)) // 2).tolist())   # the midpoint colour: a smooth step
    assert not finds(img, "stray_pixel")


def test_shine_in_a_dark_area_is_look_not_fix():
    img = canvas()
    outlined_box(img, 4, 4, 20, 16, BROWN)
    img[10, 10] = (255, 255, 255, 255)
    assert not finds(img, "stray_pixel", "fix")


def test_outline_gap():
    img = canvas()
    outlined_box(img, 4, 4, 20, 14, SKIN)
    img[4, 12] = SKIN
    hit = finds(img, "outline_gap", "fix")
    assert [12, 4] in [p for f in hit for p in f["pixels"]]


def test_report_region_cap_and_reference():
    img = canvas(60, 40)
    img[2:38, 5:25] = SKIN
    img[2:38, 25:45] = COCOA
    for i in range(8):                            # many stray greys on the border, each a different grey
        img[4 + 4 * i, 25] = (150 + 2 * i, 138, 132, 255)
    full = H.report(img)
    assert not full["pass"] and full["counts"]["stray_pixel"]["fix"] >= 1
    part = H.report(img, "0,0,60,12")  # holds the greys at y 4 and 8
    assert 0 < part["fix"] < full["fix"] and all(f["box"][1] < 12 for f in part["findings"])
    capped = H.report(img)
    assert len(capped["findings"]) <= H.MAX_FINDINGS
    clean = canvas()
    outlined_box(clean, 4, 4, 14, 10, SKIN)
    assert H.report(img, reference=clean)["reference"]["fix"] == 0
    try:
        H.report(img, "0,0,999,9")
    except ValueError as e:
        assert "outside" in str(e)
    else:
        raise AssertionError("bad region accepted")


# ---- audit round 1: one test per confirmed bug

def test_grey_pixel_fully_inside_flat_skin_is_a_fix():
    img = canvas(30, 20)
    img[:] = PINK
    img[10, 15] = GREY                            # all 8 neighbours one colour: no brightness range to lie "between"
    assert [15, 10] in [p for f in finds(img, "stray_pixel", "fix") for p in f["pixels"]]


def test_strays_two_px_apart_or_beside_a_big_area_of_their_colour_are_still_found():
    img = canvas(40, 20)
    img[:, :20] = SKIN
    img[:, 20:] = COCOA
    img[5, 20] = GREY
    img[7, 20] = GREY                             # 2 px from the first: no excuse for each other
    got = {tuple(p) for f in finds(img, "stray_pixel", "fix") for p in f["pixels"]}
    assert {(20, 5), (20, 7)} <= got
    img = canvas(40, 20)
    img[:, :25] = SKIN
    img[:, 25:] = COCOA
    img[3:12, 5:8] = GREY                         # a big grey area ...
    img[8, 22] = GREY                             # ... 14 px away does not excuse a grey pixel
    assert (22, 8) in {tuple(p) for f in finds(img, "stray_pixel") for p in f["pixels"]}


def _between_stones():
    img = canvas(40, 30)
    img[3:27, 3:17] = STONE
    img[3:27, 19:37] = SKIN
    img[3:27, 17:19] = DARK                       # a dark band between the two objects: two outlines side by side
    return img


def test_stepped_two_px_band_between_objects_is_a_double_outline():
    img = canvas(40, 20)
    for i in range(8):                            # a 2:1 band 2 px thick: STONE | DARK | SKIN, never a 3x3 square
        x = 6 + 2 * i
        img[4 + i, 3:x] = STONE
        img[4 + i, x:x + 4] = DARK
        img[4 + i, x + 4:37] = SKIN
    hits = finds(img, "double_outline", "fix")
    assert hits and sum(len(f["pixels"]) for f in hits) >= 12


def test_one_fat_spot_does_not_hide_a_double_outline():
    img = _between_stones()
    img[12:16, 16:20] = DARK                      # a 4x4 dark patch where the outlines meet
    hits = finds(img, "double_outline", "fix")
    assert sum(len(f["pixels"]) for f in hits) >= 30


def test_long_dark_slit_inside_one_material_is_not_a_certain_double_outline():
    img = canvas(50, 20)
    outlined_box(img, 4, 4, 40, 12, SKIN)
    img[9:11, 10:38] = DARK                       # a 2x28 mouth-like slit, skin on both sides
    assert not finds(img, "double_outline", "fix")
    assert not H.report(img)["counts"]["double_outline"]["fix"]


def test_dark_band_on_dark_wood_is_for_an_eye_not_a_fix():
    img = canvas(40, 30)
    wood = (70, 38, 30, 255)
    img[3:27, 3:37] = wood
    img[3:27, 17:19] = DARK
    assert not finds(img, "double_outline", "fix")


def test_repeated_odd_steps_in_a_straight_line_are_fixes():
    assert finds(_stair(None, [2] * 6 + [1] + [2] * 6 + [1] + [2] * 6), "jaggy", "fix")      # not a "slope": a slip every 7th run
    assert finds(_stair(None, [2] * 4 + [1] + [2] * 4 + [3] + [2] * 4 + [1] + [2] * 4), "jaggy", "fix")
    assert not finds(_stair(None, [2, 2, 1] * 6), "jaggy")                                 # a real 5:2 slope repeats every 3 runs


def test_silhouette_outline_switching_between_two_dark_tones_is_still_judged():
    tones = (DARK, (46, 22, 14, 255))
    runs = [2] * 8 + [1] + [2] * 8
    img = _stair(None, runs, lambda i: tones[i % 2])
    assert finds(img, "jaggy", "fix")


def test_reference_gets_per_check_rates_and_double_outline_counts_by_pixels():
    img = canvas(40, 30)
    outlined_box(img, 4, 4, 14, 10, SKIN)
    ref = canvas(40, 30)
    outlined_box(ref, 4, 4, 12, 10, SKIN)
    outlined_box(ref, 16, 4, 12, 10, STONE)       # a double outline: 2 x 10 px
    r = H.report(img, reference=ref)["reference"]
    assert r["counts"]["double_outline"]["fix"] == 1
    assert r["per_check_per_100_contour_px"]["double_outline"]["fix"] > r["fix_per_100_contour_px"]


def test_empty_image_is_not_clean():
    try:
        H.report(canvas())
    except ValueError as e:
        assert "nothing to inspect" in str(e)
    else:
        raise AssertionError("a transparent image passed")




def stair(img, x, y, lengths, colour=DARK, fill=SKIN):
    """A dark line going down to the right in steps of the given lengths, with everything under it filled."""
    for n in lengths:
        img[y, x:x + n] = colour
        img[y + 1:, x:x + n] = fill
        x, y = x + n, y + 1


def test_an_even_stretch_is_never_a_jaggy_but_a_slip_in_it_is():
    img = canvas(60, 40)
    stair(img, 3, 4, [2] * 8 + [1] + [2] * 8)
    slips = {p for f in finds(img, "jaggy") for p in map(tuple, f["pixels"])}
    assert slips == {(19, 12)}                    # the one short step, none of the sixteen even ones
    img = canvas(60, 40)
    stair(img, 3, 4, [2] * 16)
    assert not finds(img, "jaggy")


def test_steps_that_only_shrink_are_a_clean_curve():
    img = canvas(60, 40)
    stair(img, 3, 4, [5, 4, 3, 2, 2, 1, 1, 1, 1])
    assert not finds(img, "jaggy")


def test_junctions_are_where_three_lines_meet():
    m = np.zeros((9, 9), bool)
    m[4, :] = True
    assert not H._junctions(m).any()
    m[5:, 4] = True
    assert H._junctions(m)[4, 4]


def test_a_regular_slope_between_two_tips_is_not_a_slip():
    """3:5 slope (2-2-1-2-2-1) of a box edge at 25,35, and a long vertical side between two 2:1 edges."""
    img = canvas(60, 40)
    stair(img, 3, 4, [2, 2, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1])   # 3:5, the receding edge of a box at 25,35
    assert not finds(img, "jaggy")
    img = canvas(40, 40)
    for x in range(12):                      # parallelogram: vertical sides of 14, top and bottom edges rise 1 per 2 px
        y0 = 8 + (12 - x) // 2
        img[y0:y0 + 14, 10 + x] = STONE
    assert not finds(img, "jaggy")


def test_a_lone_slip_on_a_straight_edge_is_still_a_jaggy():
    img = canvas(60, 40)
    stair(img, 3, 4, [2, 2, 2, 2, 1, 2, 2, 2, 2, 2])
    assert finds(img, "jaggy")


def _shape(runs, dys=None, side=14, flip=False, steep=False):
    """A closed shape: the top profile takes the given step lengths (row moves by dys[i] after run i, default down), vertical
    sides `side` px tall; mirrored and transposed on request."""
    dys = dys or [1] * len(runs)
    ys = [0]
    for d in dys[:-1]:
        ys.append(ys[-1] + d)
    ys = [y - min(ys) for y in ys]
    top = max(ys)
    a = canvas(sum(runs) + 8, top + side + 8)
    x = 4
    for n, y in zip(runs, ys):
        a[2 + y:2 + top + side, x:x + n] = SKIN
        a[2 + y, x:x + n] = DARK
        x += n
    op = a[..., 3] > 0
    for row in range(a.shape[0]):
        xs = np.flatnonzero(op[row])
        if len(xs):
            a[row, xs[0]] = a[row, xs[-1]] = DARK
    a[2 + top + side][op[2 + top + side]] = DARK
    a = a[:, ::-1] if flip else a
    return np.swapaxes(a, 0, 1).copy() if steep else a.copy()


def _verdicts(runs, dys=None):
    out = set()
    for flip in (0, 1):
        for steep in (0, 1):
            f = finds(_shape(runs, dys, flip=flip, steep=steep), "jaggy")
            out.add("fix" if any(x["class"] == "fix" for x in f) else "look" if f else "-")
    return out


def _hill(half, tip):
    return list(half) + [tip] + list(half)[::-1], [-1] * len(half) + [1] * (len(half) + 1)


def test_every_slip_in_a_straight_edge_is_a_fix_in_all_orientations():
    for runs in ([2] * 5 + [3] + [2] * 5, [1] * 6 + [2] + [1] * 6, [2] * 5 + [1] + [2] * 5, [3] * 4 + [1] + [3] * 4,
                 [2] * 4 + [7] + [2] * 4, [5] * 3 + [8] + [5] * 3,                       # a long step on its neighbours' axis
                 [2] * 4 + [1] * 3 + [2] * 4, [5] * 4 + [3] * 3 + [5] * 4, [2] * 4 + [3] * 3 + [2] * 4,   # a dent or bump of three
                 [2, 2, 3, 2, 2, 2, 2, 2, 2, 3, 2, 2, 2, 2, 2], [2] * 3 + [1] + [2] * 5 + [1] + [2] * 3):
        assert _verdicts(runs) == {"fix"}, runs


def test_even_slopes_and_monotone_curves_are_clean_in_all_orientations():
    for runs in ([2] * 11, [1] * 13, [4] * 7, [2, 2, 1] * 4 + [2, 2], [2, 3] * 6, [2, 3] * 6 + [2], [3, 1] * 6, [3, 4] * 6, [1, 2] * 7,
                 [2, 2, 3] * 4, [1, 1, 1, 2] * 4, [5, 4, 3, 3, 2, 2, 1, 1, 1], [1, 1, 2, 2, 3, 4, 5, 7]):
        assert _verdicts(runs) == {"-"}, runs


def test_the_extreme_of_a_curve_is_not_a_fix():
    """Steps grow towards the top where the sideways step reverses; a tip a little longer than its neighbours is a vertex."""
    for half, tip in (([1, 1, 2, 2, 3], 7), ([1, 1, 1, 2, 2, 3, 4], 9), ([1, 1, 2, 2, 2], 4), ([2, 3, 4, 6], 10), ([2, 2, 2, 2], 3)):
        assert "fix" not in _verdicts(*_hill(half, tip)), (half, tip)


def test_a_wrong_step_in_an_alternating_line_is_a_fix():
    for runs in ([3, 4] * 3 + [7] + [4, 3] * 3 + [4], [2, 3] * 4 + [6] + [3, 2] * 4, [1, 2] * 7 + [3] + [2, 1] * 6):
        assert _verdicts(runs) == {"fix"}, runs


def test_dents_and_bumps_of_several_steps_are_fixes():
    for runs in ([3] * 6 + [1] * 3 + [3] * 6, [2] * 8 + [6] * 3 + [2] * 8, [2] * 4 + [7] + [2] * 4 + [7] + [2] * 4):
        assert _verdicts(runs) == {"fix"}, runs


def test_a_long_period_slope_is_clean_but_a_lone_longer_step_is_not():
    assert _verdicts(([2] * 5 + [3]) * 4) == {"-"}
    assert _verdicts([2] * 5 + [3] + [2] * 5) == {"fix"}
    assert _verdicts([2, 1] * 7) == {"-"}


def test_a_zig_zag_or_flat_spot_inside_a_curve_is_reported():
    # steps that grow overall but wobble: never silent
    assert _verdicts([5, 2, 2, 1, 3, 2, 3, 5]) == {"fix"}
    assert _verdicts([1, 1, 2, 2, 5, 3, 3, 4, 6, 7]) == {"fix"}
    assert _verdicts([1, 1, 2, 2, 3, 2, 2, 3, 4, 5, 5]) != {"-"}


def test_a_lone_much_lighter_or_darker_pixel_in_flat_fill_is_a_fix():
    for rgb in ((255, 230, 200), (120, 70, 55), (150, 150, 150)):
        img = canvas()
        outlined_box(img, 4, 4, 20, 16, SKIN)
        img[10, 10, :3] = rgb
        assert finds(img, "stray_pixel", "fix"), rgb


def test_an_outline_gap_of_two_or_three_pixels_is_a_fix():
    for n in (2, 3):
        img = canvas()
        outlined_box(img, 4, 4, 20, 14, SKIN)
        img[4, 10:10 + n] = SKIN
        hit = finds(img, "outline_gap", "fix")
        assert {tuple(p) for f in hit for p in f["pixels"]} == {(10 + i, 4) for i in range(n)}, n


def test_a_phase_slip_in_a_recurring_pattern_is_a_fix():
    """The slip swaps one of the line's two step lengths for the other, so both are already in the line."""
    for runs in ([1, 2] * 5 + [2] + [1, 2] * 5, [2, 3] * 5 + [3] + [2, 3] * 5, [2, 2, 1] * 4 + [2] + [2, 2, 1] * 4,
                 [2, 2, 1] * 4 + [2, 1] + [2, 2, 1] * 4):
        assert "fix" in _verdicts(runs), runs
        assert "-" not in _verdicts(runs), runs


def test_two_equal_slips_close_together_do_not_excuse_each_other():
    for runs in ([2] * 4 + [1, 2, 1] + [2] * 4, [2] * 6 + [1, 2, 1] + [2] * 6, [2] * 6 + [3, 2, 3] + [2] * 6):
        assert "-" not in _verdicts(runs), runs
    assert _verdicts([2] * 6 + [1, 2, 1] + [2] * 6) == {"fix"}


def test_a_short_dent_or_bump_between_two_stretches_is_a_fix():
    for runs in ([2, 2, 2, 1, 1, 1, 2, 2, 2], [3, 3, 3, 1, 1, 1, 3, 3, 3], [2] * 8 + [1, 1] + [2] * 8, [4] * 3 + [1] * 3 + [4] * 3,
                 [3, 3, 3, 1, 1, 3, 3, 3], [1] * 4 + [4] + [1] * 4):
        assert "fix" in _verdicts(runs), runs
        assert "-" not in _verdicts(runs), runs


def test_a_long_period_slope_with_two_recurrences_is_never_a_fix():
    """1x9,2,1x9,2 could be a slope of period 10 or a slip every 10th run: not certain, but not silent either."""
    assert "fix" not in _verdicts(([1] * 9 + [2]) * 3)


def test_a_long_outline_gap_is_a_look():
    img = canvas()
    outlined_box(img, 4, 4, 20, 14, SKIN)
    img[4, 10:14] = SKIN
    assert finds(img, "outline_gap", "look") and not finds(img, "outline_gap", "fix")
