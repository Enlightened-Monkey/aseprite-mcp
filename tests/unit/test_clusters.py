"""Cluster clean-up proposers: each fires on a drawn defect and stays quiet on the look-alike that is meant."""
import json
from dataclasses import asdict

import numpy as np

from aseprite_mcp.pixelart import clusters as C
from aseprite_mcp.pixelart import fixes as F

AIR = (0, 0, 0, 0)
INK = (20, 20, 40, 255)
SKIN = (220, 150, 110, 255)
SKIN2 = (214, 144, 104, 255)     # one ramp step away from SKIN
SKIN3 = (190, 120, 95, 255)      # a visibly darker step
BLUE = (70, 118, 154, 255)       # background tint
GOLD = (238, 184, 70, 255)
GOLD_D = (200, 140, 40, 255)
GOLD_L = (250, 212, 100, 255)
MINT = (170, 240, 200, 255)


def canvas(w=40, h=40):
    return np.zeros((h, w, 4), np.uint8)


def block(img, x0, y0, x1, y1, colour):
    img[y0:y1, x0:x1] = colour


def outlined(img, x0, y0, x1, y1, fill=SKIN):
    block(img, x0, y0, x1, y1, INK)
    block(img, x0 + 1, y0 + 1, x1 - 1, y1 - 1, fill)


def run(proposer, img, mask=None):
    return F.collect(F.SpriteContext(img, mask), [proposer])


def touched(fixes):
    return {(x, y) for f in fixes for x, y, _ in f.pixels}


# ------------------------------------------------------------------------- halo

def test_halo_removes_tint_outside_the_outline_only():
    img = canvas()
    outlined(img, 10, 10, 30, 30)
    fringe = {(x, 9) for x in range(10, 30)} | {(9, y) for y in range(10, 30)}
    for x, y in fringe:
        img[y, x] = BLUE
    got = run(C.propose_halo, img)
    assert touched(got) == fringe
    assert all(f.confidence >= 0.8 for f in got) and all(p[2] == AIR for f in got for p in f.pixels)


def test_halo_takes_boxed_in_gap_of_the_same_tint():
    img = canvas()
    outlined(img, 4, 10, 16, 18)
    outlined(img, 19, 10, 31, 18)
    block(img, 16, 10, 19, 18, BLUE)      # the gap between two objects is full of the tint
    block(img, 16, 9, 19, 10, INK)        # closed top and bottom by the outline
    block(img, 16, 18, 19, 19, INK)
    for x in list(range(4, 16)) + list(range(19, 31)):
        img[9, x] = BLUE                  # the same colour as fringe above them
    gap = {(x, y) for x in range(16, 19) for y in range(10, 18)}
    got = run(C.propose_halo, img)
    assert gap <= touched(got)
    # the gap is not air: it becomes the outline colour instead of a hole
    assert all(p[2] == INK for f in got for p in f.pixels if (p[0], p[1]) in gap)


def test_halo_turns_partial_alpha_into_binary():
    img = canvas()
    outlined(img, 10, 10, 30, 30)
    img[20, 5] = (70, 118, 154, 60)
    img[21, 10] = (*INK[:3], 200)
    fixes = {(x, y): c for f in run(C.propose_halo, img) for x, y, c in f.pixels}
    assert fixes[(5, 20)] == AIR and fixes[(10, 21)] == INK


def test_halo_leaves_a_lineless_edge_and_a_clean_outline_alone():
    img = canvas()
    block(img, 10, 10, 30, 30, SKIN)       # no outline: the light edge is the object itself
    assert run(C.propose_halo, img) == []
    img = canvas()
    outlined(img, 10, 10, 30, 30)
    assert run(C.propose_halo, img) == []


def test_halo_keeps_thin_limbs_of_a_lineless_dark_body():
    img = canvas(32, 32)
    body, sleeve = (40, 40, 70, 255), (200, 60, 60, 255)
    block(img, 12, 10, 20, 22, body)
    block(img, 10, 10, 12, 20, sleeve)    # 2 px wide arms against an outline-less dark torso
    block(img, 20, 10, 22, 20, sleeve)
    got = run(C.propose_halo, img)
    assert all(f.confidence < 0.8 for f in got)


def test_halo_keeps_a_light_part_with_a_dark_edge_on_one_side_only():
    img = canvas(32, 32)
    block(img, 10, 5, 12, 21, (200, 210, 225, 255))    # a blade, 2 px wide
    block(img, 12, 5, 13, 21, (40, 40, 70, 255))       # its shadow edge, air behind it
    assert all(f.confidence < 0.8 for f in run(C.propose_halo, img))
    block(img, 13, 5, 20, 21, SKIN)                    # the same edge as an outline with a body behind it
    wide = run(C.propose_halo, img)
    assert wide and all(0.5 <= f.confidence < 0.75 for f in wide)   # a 2-px light strip: offered, never automatic
    block(img, 10, 5, 11, 21, AIR)                     # a 1-px line along one straight side only: offered, may be a blade
    one = run(C.propose_halo, img)
    assert one and all(0.5 <= f.confidence < 0.75 for f in one)


def test_halo_rim_guard_is_per_sprite_and_ignores_the_canvas_border():
    rim, dark = (230, 230, 240, 255), (30, 30, 50, 255)

    def disc(img, cx, cy, r):
        yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        img[d2 <= r * r] = rim
        img[d2 <= (r - 1) ** 2] = dark

    sheet = canvas(80, 40)               # a rimmed dark disc beside a normally outlined sprite
    disc(sheet, 14, 20, 10)
    outlined(sheet, 40, 8, 72, 32)
    cut = canvas(40, 20)                 # the same disc cut by the bottom canvas border
    disc(cut, 20, 19, 12)
    for img in (sheet, cut):
        assert all(f.confidence < 0.8 for f in run(C.propose_halo, img))


# ---------------------------------------------------------------------- islands

def _body():
    img = canvas(60, 40)
    outlined(img, 5, 5, 35, 35)
    return img


def test_islands_removes_loose_pixels():
    img = _body()
    img[20, 50] = SKIN
    img[8, 45:47] = SKIN
    got = run(C.propose_islands, img)
    assert touched(got) == {(50, 20), (45, 8), (46, 8)} and all(f.confidence >= 0.8 for f in got)


def test_islands_report_objects_and_particles_with_low_confidence():
    img = _body()
    outlined(img, 40, 5, 44, 9, GOLD)               # 16 px loose object
    for i in range(6):
        img[30 + (i % 2) * 3, 40 + 2 * i] = (255, 255, 255, 255)   # six identical white specks: snow
    got = run(C.propose_islands, img)
    assert got and all(f.confidence < 0.5 for f in got)


def test_islands_ignore_a_single_object_and_big_detached_shapes():
    img = _body()
    assert run(C.propose_islands, img) == []
    outlined(img, 40, 5, 58, 25)                    # 18x20 loose object is a whole object, not an island
    assert run(C.propose_islands, img) == []


# ----------------------------------------------------------------------- specks

def _calm():
    img = canvas(30, 30)
    block(img, 2, 2, 28, 28, SKIN)
    return img


def test_speck_in_a_calm_region_is_filled():
    img = _calm()
    img[14, 14] = (228, 160, 120, 255)
    img[20:22, 8] = (170, 105, 75, 255)
    got = run(C.propose_specks, img)
    assert touched(got) == {(14, 14), (8, 20), (8, 21)}
    assert all(p[2] == SKIN for f in got for p in f.pixels)
    assert {tuple(f.pixels[0][:2]) for f in got if f.confidence >= 0.8} >= {(8, 20)}


def test_a_pair_of_eyes_and_repeated_texture_are_not_specks():
    img = _calm()
    img[12, 9] = img[12, 20] = INK                    # pupils at the same height
    got = run(C.propose_specks, img)
    assert got and all(f.confidence < 0.5 for f in got)
    img = _calm()
    for i in range(6):
        img[6 + 3 * i, 5 + 3 * i] = SKIN2             # one colour repeated all over: texture
    assert all(f.confidence < 0.5 for f in run(C.propose_specks, img))


def test_a_mark_whose_colour_recurs_nearby_is_not_a_stray_speck():
    img = _calm()
    img[14:17, 14] = (170, 105, 75, 255)              # a 3 px crease
    img[13:15, 17] = (170, 105, 75, 255)              # the same colour again, 3 px away
    assert all(f.confidence < 0.5 for f in run(C.propose_specks, img))
    img[13:15, 17] = SKIN                             # without the repeat it is a stray again
    assert any(f.confidence >= 0.8 for f in run(C.propose_specks, img))


def test_speck_in_a_small_region_or_on_an_edge_is_kept():
    small = canvas(30, 30)
    block(small, 10, 10, 14, 14, SKIN)                # 16 px: too small to call calm
    small[12, 12] = SKIN2
    assert run(C.propose_specks, small) == []
    edge = canvas(30, 30)
    block(edge, 0, 0, 20, 20, SKIN)                   # the speck touches the canvas border
    edge[0, 5] = SKIN2
    assert run(C.propose_specks, edge) == []


# ----------------------------------------------------------------------- ragged

def _two_regions():
    img = canvas(40, 30)
    block(img, 5, 5, 20, 25, SKIN)
    block(img, 20, 5, 35, 25, SKIN3)
    return img


def test_one_pixel_spur_is_removed():
    img = _two_regions()
    img[14, 19] = SKIN3                      # a pixel of the right region pokes into the left one
    got = run(C.propose_ragged, img)
    assert touched(got) == {(19, 14)} and got[0].pixels[0][2] == SKIN and got[0].confidence >= 0.7


def test_notch_and_pinhole_are_filled():
    img = _two_regions()
    img[14, 20] = SKIN                       # a notch in the right region
    img[8, 28] = SKIN                        # a pinhole inside it
    got = run(C.propose_ragged, img)
    assert touched(got) == {(20, 14), (28, 8)}
    assert all(p[2] == SKIN3 for f in got for p in f.pixels)


def test_ragged_keeps_straight_edges_tips_and_dither():
    img = _two_regions()
    assert run(C.propose_ragged, img) == []
    tip = canvas(40, 30)                     # a pointed shape: the 1-px tip is a tip, not a spur
    block(tip, 5, 15, 35, 28, SKIN)
    for i in range(7):
        block(tip, 20 - i, 14 - i, 21 + i, 15 - i, SKIN)
    assert run(C.propose_ragged, tip) == []
    dither = _two_regions()
    for y in range(8, 14):
        for x in range(8, 14):
            dither[y, x] = SKIN if (x + y) % 2 else SKIN3
    assert run(C.propose_ragged, dither) == []


def test_ragged_ignores_regions_below_twelve_pixels_and_far_colours():
    img = canvas(40, 30)
    block(img, 5, 5, 8, 9, SKIN)             # 12 px: ok, but the neighbour below is tiny
    block(img, 8, 5, 11, 7, SKIN3)
    img[6, 7] = SKIN3
    assert run(C.propose_ragged, img) == []
    far = _two_regions()
    block(far, 20, 5, 35, 25, (40, 80, 200, 255))
    far[14, 19] = (40, 80, 200, 255)
    assert run(C.propose_ragged, far) == []


def test_crowded_hits_are_texture_and_get_low_confidence():
    img = _two_regions()
    for x, y in [(8, 8), (9, 10), (11, 9), (10, 12)]:
        img[y, x] = SKIN3
    got = run(C.propose_ragged, img)
    assert len(got) == 4 and all(f.confidence < 0.6 for f in got)


# --------------------------------------------------------------- noise texture

def _mottled(seed=3, n=14):
    img = canvas(30, 30)
    block(img, 2, 2, 28, 28, SKIN)
    rng = np.random.default_rng(seed)
    spots = set()
    while len(spots) < n:
        x, y = (int(v) for v in rng.integers(6, 24, 2))
        if all(abs(x - a) > 2 or abs(y - b) > 2 for a, b in spots):
            spots.add((x, y))
    for x, y in spots:
        img[y, x] = SKIN2
    return img, spots


def test_noise_is_merged_into_the_majority_tone_as_one_fix():
    img, spots = _mottled()
    got = run(C.propose_noise_texture, img)
    assert len(got) == 1 and touched(got) == spots
    assert all(p[2] == SKIN for p in got[0].pixels) and 0.4 <= got[0].confidence < 0.8


def test_grain_dither_and_clean_art_are_not_noise():
    grain = canvas(30, 30)
    block(grain, 2, 2, 28, 28, SKIN)
    for y in range(4, 26, 3):
        grain[y, 6:20] = SKIN2                       # horizontal streaks, like wood
    assert run(C.propose_noise_texture, grain) == []
    checker = canvas(30, 30)
    for y in range(2, 28):
        for x in range(2, 28):
            checker[y, x] = SKIN if (x + y) % 2 else SKIN2
    assert run(C.propose_noise_texture, checker) == []
    clean = canvas(30, 30)
    block(clean, 2, 2, 28, 28, SKIN)
    assert run(C.propose_noise_texture, clean) == []


# ------------------------------------------------------------- foreign colours

def _gold_pile():
    img = canvas(40, 40)
    block(img, 2, 2, 38, 38, GOLD)
    block(img, 2, 25, 38, 38, GOLD_D)
    block(img, 2, 2, 38, 8, GOLD_L)
    return img


def test_foreign_patch_takes_the_closest_step_of_the_surrounding_ramp():
    img = _gold_pile()
    block(img, 18, 16, 21, 19, MINT)
    got = run(C.propose_foreign_colours, img)
    assert len(got) == 1 and touched(got) == {(x, y) for x in range(18, 21) for y in range(16, 19)}
    assert {p[2] for p in got[0].pixels} == {GOLD} and got[0].confidence == 0.5


def test_gems_neutral_glints_and_same_hue_patches_stay():
    img = _gold_pile()
    outlined(img, 10, 14, 18, 22, MINT)              # outlined object: a gem
    assert run(C.propose_foreign_colours, img) == []
    img = _gold_pile()
    block(img, 18, 16, 21, 19, (235, 235, 235, 255))  # white glint, no hue
    assert run(C.propose_foreign_colours, img) == []
    img = _gold_pile()
    block(img, 18, 16, 21, 19, (255, 200, 90, 255))   # same hue family
    assert run(C.propose_foreign_colours, img) == []
    img = _gold_pile()
    block(img, 2, 2, 20, 38, (60, 90, 200, 255))      # mixed surroundings: gold on one side, blue on the other
    block(img, 19, 16, 22, 19, MINT)
    assert run(C.propose_foreign_colours, img) == []


# ----------------------------------------------------------------------- shared

def test_proposers_are_exported_json_safe_and_survive_empty_and_masked_images():
    assert set(C.PROPOSERS) == {"halo", "islands", "specks", "ragged", "noise_texture", "foreign_colours"}
    for name, propose in C.PROPOSERS.items():
        assert run(propose, canvas()) == [], name
    img = _gold_pile()
    block(img, 18, 16, 21, 19, MINT)
    img[30, 30] = (0, 0, 0, 0)
    ctx = F.SpriteContext(img)
    fixes = F.collect(ctx, C.PROPOSERS.values())
    assert fixes
    json.dumps([asdict(f) for f in fixes])
    mask = np.zeros(img.shape[:2], bool)
    mask[:, :20] = True                              # the patch straddles the mask: only free air and the element are editable
    for f in F.collect(F.SpriteContext(img, mask), C.PROPOSERS.values()):
        assert all(mask[y, x] or img[y, x, 3] == 0 for x, y, _ in f.pixels)


def test_rivets_in_a_few_near_shades_are_not_specks():
    img = _calm()
    for (x, y), c in zip([(6, 8), (21, 12), (9, 22), (18, 25)], [SKIN2, (216, 146, 106, 255), (212, 142, 102, 255), SKIN2]):
        img[y, x] = c                                 # four rivets, never at the same height or colour
    assert all(f.confidence < 0.5 for f in run(C.propose_specks, img))


def test_a_white_pixel_on_pale_metal_is_a_glint():
    img = canvas(30, 30)
    block(img, 2, 2, 28, 28, (192, 203, 220, 255))
    img[14, 14] = (255, 254, 254, 255)
    assert all(f.confidence < 0.5 for f in run(C.propose_specks, img))


def test_islands_offer_a_dull_stray_speck_far_from_the_art_but_not_a_star_or_a_near_bit():
    img = _body()
    img[30:32, 52:54] = (200, 212, 225, 255)          # 4 px, 12+ px from the body
    far = run(C.propose_islands, img)
    assert [f.confidence for f in far] == [0.55]
    near = _body()
    near[30:32, 38:40] = (200, 212, 225, 255)         # 2 px from the body: an object or a splash
    assert all(f.confidence < 0.5 for f in run(C.propose_islands, near))
    star = _body()
    for d in range(-2, 3):
        star[20, 50 + d] = star[20 + d, 50] = (250, 250, 250, 255)   # 9 px plus: a glint
    star[20, 50] = (250, 250, 250, 255)
    star[20, 53] = star[17, 50] = (250, 250, 250, 255)               # longer arms: no longer 5 or 9 px
    assert all(f.confidence < 0.5 for f in run(C.propose_islands, star))


def test_specks_far_apart_are_not_a_pattern_and_many_specks_are_fast():
    img = canvas(200, 200)
    block(img, 0, 0, 200, 200, SKIN)
    for x, y in ((20, 20), (90, 30), (150, 120), (40, 160)):    # four similar strays, 50+ px apart
        img[y, x] = (170, 105, 85, 255)
    assert sorted(f.confidence for f in run(C.propose_specks, img)) == [0.85] * 4
    import time
    img = canvas(300, 300)
    block(img, 0, 0, 300, 300, SKIN)
    ys, xs = np.mgrid[2:298:8, 2:298:8]               # about 1300 specks: the repeat test must not be quadratic in scalar calls
    img[ys.ravel(), xs.ravel()] = SKIN3
    t = time.perf_counter()
    got = run(C.propose_specks, img)
    assert len(got) > 1000 and time.perf_counter() - t < 10


def test_halo_leaves_a_straight_crop_edge_alone_but_offers_a_fringe_along_an_outlined_side():
    img = canvas()
    block(img, 6, 8, 34, 28, GOLD)
    block(img, 6, 28, 34, 29, INK)        # a dark band in the art ...
    block(img, 6, 29, 34, 30, GOLD)       # ... and a 28-px straight row below it: an outlined side, so a fringe
    got = [f for f in run(C.propose_halo, img) if any(y == 29 for _, y, _ in f.pixels)]
    assert got and all(0.5 <= f.confidence < 0.75 for f in got)     # one straight side only: offered, not applied
    cut = canvas()
    block(cut, 6, 8, 34, 30, GOLD)        # the same straight side with no dark outline anywhere: a crop cut
    assert all(f.confidence < 0.75 for f in run(C.propose_halo, cut))


def test_a_light_line_along_one_straight_outlined_side_is_only_proposed():
    from aseprite_mcp.pixelart import fixes as F
    dark, body, light = (24, 16, 32, 255), (200, 150, 100, 255), (240, 230, 210, 255)
    a = np.zeros((40, 40, 4), np.uint8)
    a[5:30, 6:35] = dark
    a[6:29, 7:34] = body
    a[6:29, 5] = light                                       # a blade-like line on the left only
    fixes = [f for f in F.collect(F.SpriteContext(a), [C.propose_halo])]
    assert fixes and all(f.confidence < 0.75 for f in fixes) and "blade" in fixes[0].reason
    a[6:31, 5] = a[30, 5:35] = light                                      # the fringe turns the corner: it follows the outline round
    fixes = F.collect(F.SpriteContext(a), [C.propose_halo])
    assert any(f.confidence >= 0.8 for f in fixes)
