"""pixelart/volumes.py on simple silhouettes with known answers."""
import time

import numpy as np
import pytest

from aseprite_mcp.pixelart import volumes as VO
from aseprite_mcp.pixelart.clusters import _label


def disc(size=64, radius=24):
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    return np.hypot(xx - size / 2, yy - size / 2) < radius


def ball(size=64, radius=24, **kw):
    return {"kind": "ellipsoid", "center": [size / 2, size / 2], "radii": [radius, radius], **kw}


def shade(mask, forms, light, tones=6, creases=(), occluder=None):
    return VO.shade(mask, VO.parse_forms(forms), light, tones, VO.parse_creases(list(creases)), occluder)


def centre_of(tone, value):
    ys, xs = np.nonzero(tone == value)
    return xs.mean() + 0.5, ys.mean() + 0.5


def test_a_ball_lit_from_the_right_is_light_on_the_right_and_dark_on_the_left():
    mask = disc()
    tone, info = shade(mask, [ball()], [1, 0, 0.7])
    assert ((tone >= 0) == mask).all() and tone.max() == 5 and info["uncovered_px"] == 0
    assert centre_of(tone, 5)[0] > 40 and centre_of(tone, 0)[0] < 24


@pytest.mark.parametrize("light", [[-1, -1, 1], [0.6, -0.55, 0.6], [1, 0, 0.7]])
def test_the_tones_are_uneven_steps_not_rings(light):
    share = VO.shares(shade(disc(), [ball()], light, tones=5)[0], 5)     # equal cuts gave about 1.5 to 2 between these
    assert max(share) == share[2] or max(share) == share[3]              # a middle tone is the widest ...
    assert max(share) > 3 * min(share) and share[0] + share[4] < 0.3     # ... and the ends are accents


def test_mirroring_the_light_mirrors_the_result_and_two_runs_are_identical():
    mask = disc()
    right = shade(mask, [ball()], [0.8, -0.4, 0.5])[0]
    left = shade(mask, [ball()], [-0.8, -0.4, 0.5])[0]
    assert (left == right[:, ::-1]).all() and (right != right[:, ::-1]).any()
    assert (shade(mask, [ball()], [0.8, -0.4, 0.5])[0] == right).all()


def capsule(a, b, radius, **kw):
    return {"kind": "capsule", "from": a, "to": b, "radii": [radius, radius], "separate": True, **kw}


def test_two_tones_do_not_turn_the_ends_of_a_limb_dark():
    yy, xx = np.mgrid[0:64, 0:64] + 0.5
    limb = np.hypot(xx - 32, yy - np.clip(yy, 36, 52)) < 7
    body = np.hypot(xx - 32, yy - 20) < 16
    forms = [{"kind": "ellipsoid", "center": [32, 20], "radii": [16, 16]}, capsule([32, 36], [32, 52], 7)]
    tone = shade(body | limb, forms, [0.3, -0.2, 1], tones=2)[0]
    ends = limb & ~body & ((yy < 36) | (yy > 52))
    assert (tone[ends] == 1).sum() > ends.sum() / 3


@pytest.mark.parametrize("length", [0, 4])     # no longer than the radius: a ball, which keeps its highlight
@pytest.mark.parametrize("tones", [2, 3, 5])
def test_a_capsule_as_short_as_a_ball_gets_the_lightest_tone(tones, length):
    tone = shade(disc(), [capsule([32, 32], [32, 32 + length], 24)], [1, -1, 1], tones=tones)[0]
    x, y = centre_of(tone, tones - 1)
    assert x > 32 and y < 36


@pytest.mark.parametrize("tones", range(2, 13))
def test_every_tone_count_on_a_figure_with_a_limb_and_a_crease(tones):
    def figure(flip):
        x = lambda v: 64 - v if flip else v
        forms = [{"kind": "ellipsoid", "center": [x(30), 24], "radii": [20, 16]},
                 capsule([x(36), 30], [x(42), 56], 6)]
        return shade(mask[:, ::-1] if flip else mask, forms, [-1 if flip else 1, -1, 1], tones=tones,
                     creases=[{"points": [[x(18.5), 28.5], [x(30.5), 28.5]]}])[0]

    yy, xx = np.mgrid[0:64, 0:64] + 0.5
    t = np.clip(((xx - 36) * 6 + (yy - 30) * 26) / (6 * 6 + 26 * 26), 0, 1)
    mask = (((xx - 30) / 20) ** 2 + ((yy - 24) / 16) ** 2 < 1) | (np.hypot(xx - 36 - 6 * t, yy - 30 - 26 * t) < 6)
    tone = figure(False)
    assert ((tone >= 0) == mask).all() and tone.max() < tones
    assert (figure(False) == tone).all() and (figure(True) == tone[:, ::-1]).all()
    lit, dark = tone >= (tones + 1) // 2, (tone >= 0) & (tone < tones // 2)
    assert np.nonzero(lit)[1].mean() > np.nonzero(dark)[1].mean()
    line, above, below = tone[28, 20:29], tone[26, 20:29], tone[30, 20:29]
    assert (line <= np.minimum(above, below)).all() and (line < np.maximum(above, below)).any()


def test_the_order_of_the_blended_forms_does_not_change_the_result():
    forms = [ball(radius=14, center=[22, 32]), ball(radius=18, center=[40, 32])]
    mask = disc()
    assert (shade(mask, forms, [-1, -1, 1])[0] == shade(mask, forms[::-1], [-1, -1, 1])[0]).all()


def test_no_pixel_stands_alone():
    yy, xx = np.mgrid[0:90, 0:120] + 0.5
    mask = (np.hypot(xx - 50, yy - 45) < 30) | (np.hypot(xx - 85, yy - 30) < 17) | ((abs(xx - 40) < 6) & (yy > 45))
    forms = [{"kind": "ellipsoid", "center": [50, 45], "radii": [30, 30]},
             {"kind": "ellipsoid", "center": [85, 30], "radii": [17, 17], "lift": 8},
             {"kind": "capsule", "from": [40, 60], "to": [40, 86], "radii": [7, 4], "separate": True}]
    for light in ([1, -0.5, 0.5], [-0.3, 0.8, 0.4]):
        tone, _ = shade(mask, forms, light)
        _, sizes = _label(tone, conn8=True)
        assert sizes.min() >= 3


def test_creases_and_part_borders_leave_no_pixel_alone():
    mask = disc(96, 40)
    forms = [ball(96, 40), {"kind": "capsule", "from": [48, 50], "to": [60, 90], "radii": [9, 5], "separate": True}]
    creases = [{"points": [[14, 40], [40, 62], [70, 30], [86, 50]]}, {"points": [[48, 14], [52, 80]], "width": 3}]
    for light in ([1, -0.5, 0.5], [-1, -1, 1], [0.2, 0.9, 0.3]):
        tone = shade(mask, forms, light, creases=creases)[0]
        assert _label(tone, conn8=True)[1].min() >= 2


def test_a_separate_part_keeps_a_crisp_border():
    mask = disc()
    forms = [ball(), {"kind": "capsule", "from": [32, 34], "to": [32, 52], "radii": [6, 6], "separate": True}]
    for light in ([0, 0, 1], [1, 0, 0.5], [-1, -1, 1]):
        tone, _ = shade(mask, forms, light)
        inside = VO._height(VO.parse_forms(forms)[1], *(np.mgrid[0:64, 0:64] + 0.5)[::-1])[1]
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            beside = ~inside & mask & np.roll(inside, (dy, dx), (0, 1))
            same = beside & (tone == np.roll(tone, (dy, dx), (0, 1)))
            assert beside.any() and not same.any()


def test_a_crease_is_darker_than_both_sides():
    mask = disc()
    plain = shade(mask, [ball()], [0, -0.3, 1])[0]
    tone = shade(mask, [ball()], [0, -0.3, 1], creases=[{"points": [[32, 20], [32, 44]], "strength": 1}])[0]
    for y in range(22, 43):
        assert tone[y, 32] < tone[y, 31] and tone[y, 32] < tone[y, 33] and tone[y, 32] < plain[y, 32]
    wide = shade(mask, [ball()], [0, -0.3, 1], creases=[{"points": [[32, 20], [32, 44]], "width": 4, "strength": 2}])[0]
    assert (wide[25:40, 31:33] < np.minimum(wide[25:40, 27], wide[25:40, 36])[:, None]).all()


def test_an_area_closed_in_by_a_crease_keeps_its_own_tone():
    mask = disc(256, 110)                                    # large enough that a 3x3 area counts as a crumb
    ring = {"points": [[98, 98], [102, 98], [102, 102], [98, 102], [98, 98]]}
    plain = shade(mask, [ball(256, 110)], [-1, -1, 1])[0]
    tone = shade(mask, [ball(256, 110)], [-1, -1, 1], creases=[ring])[0]
    assert (tone[99:102, 99:102] == plain[99:102, 99:102]).all() and (tone[98, 98:103] < plain[98, 98:103]).all()


def test_an_occluder_casts_a_short_shade_away_from_the_light():
    mask = disc()
    occluder = np.zeros_like(mask)
    occluder[20:44, 30:34] = True
    plain = shade(mask, [ball()], [1, 0, 1])[0]
    tone = shade(mask, [ball()], [1, 0, 1], occluder=occluder)[0]
    assert (tone[24:40, 27:30] < plain[24:40, 27:30]).any() and (tone <= plain).mean() > 0.99
    assert (tone[:, 45:] == plain[:, 45:]).all() and (tone[:, :18] == plain[:, :18]).all()


def test_pixels_no_form_covers_are_counted_and_still_toned():
    mask = disc()
    tone, info = shade(mask, [ball(radius=10)], [0, 0, 1])
    assert info["uncovered_px"] == int(mask.sum()) - int(disc(radius=10).sum()) and (tone[mask] >= 0).all()


def test_a_backlit_figure_is_called_bruised_and_a_flat_one_flat():
    mask = disc()
    dark = VO.shares(shade(mask, [ball()], [0.2, 0, -1])[0], 6)
    assert any("bruised" in w for w in VO.warnings_for(dark))
    flat = VO.shares(shade(mask, [ball(depth=1)], [0, 0, 1])[0], 6)
    assert any("flat" in w for w in VO.warnings_for(flat))
    assert VO.warnings_for(VO.shares(shade(mask, [ball()], [-1, -1, 1])[0], 6)) == []


@pytest.mark.parametrize("forms, match", [
    ([], "1-64"),
    ({}, "1-64"),
    ([{"kind": "cube"}], "kind"),
    ([{**ball(), "kind": ["ellipsoid"]}], "kind"),
    ([{**ball(), "kind": {"a": 1}}], "kind"),
    ([ball(center={"x": 1})], "pair"),
    ([ball(depth=10 ** 400)], "number"),
    ([{**ball(), "radius": 3}], "unknown key 'radius'"),
    ([{"kind": "ellipsoid", "center": [1, 2]}], 'needs "radii"'),
    ([ball(radii=[0, 4])], "radii"),
    ([ball(center=[1])], "pair"),
    ([ball(turn="x")], "number"),
    ([ball(lift=float("nan"))], "number"),
    ([ball(separate=1)], "true or false"),
    ([{"kind": "capsule", "from": [1, 1], "to": [2, 2], "radii": [0, 0]}], "at least 0.5"),
])
def test_bad_forms_are_named(forms, match):
    with pytest.raises(ValueError, match=match):
        VO.parse_forms(forms)


def test_far_crease_points_cost_nothing_and_huge_work_is_refused():
    zigzag = [[-100_000, -100_000], [100_000, 100_000]] * 100
    far = [{"points": zigzag, "width": w} for w in (1, 4) for _ in range(16)]     # 32 creases of 199 segments
    start = time.time()
    tone = shade(disc(), [ball()], [-1, -1, 1], creases=far)[0]
    assert time.time() - start < 10 and tone[32, 32] < shade(disc(), [ball()], [-1, -1, 1])[0][32, 32]
    big = np.ones((600, 900), bool)
    with pytest.raises(ValueError, match="too long or too many"):
        shade(big, [ball(600, 300)], [0, 0, 1], creases=[{"points": [[0, 0], [900, 600]] * 100, "width": 4}])
    start = time.time()
    with pytest.raises(ValueError, match="too large to shade"):
        shade(np.ones((4000, 4000), bool), [ball()] * 64, [0, 0, 1])
    with pytest.raises(ValueError, match="too large to shade"):
        shade(np.ones((2100, 2100), bool), [ball()], [0, 0, 1])
    assert time.time() - start < 5


def test_bad_creases_light_and_silhouette_are_named():
    for crease, match in (({"points": [[1, 1]]}, "points"), ({"points": [[1, 1], [2, 2]], "strength": 1.5}, "whole"),
                          ({"points": [[1, 1], [2, 2]], "colour": 1}, "unknown key")):
        with pytest.raises(ValueError, match=match):
            VO.parse_creases([crease])
    with pytest.raises(ValueError, match="light"):
        shade(disc(), [ball()], [0, 0, 0])
    with pytest.raises(ValueError, match="empty"):
        shade(np.zeros((8, 8), bool), [ball()], [0, 0, 1])
