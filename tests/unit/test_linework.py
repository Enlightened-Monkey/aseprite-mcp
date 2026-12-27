"""Line repair proposers, tested on procedural sprites with injected damage.

Each damage test runs several seeds and checks the fix rate (damaged pixels
restored to the original colour) and the harm (pixels changed outside the
damage). Clean shapes and deliberate heavy outlines must get no proposals.
"""
import time

import numpy as np
import pytest

from aseprite_mcp.pixelart import fixes as F
from aseprite_mcp.pixelart import linework as LW

GOLD, GOLD_SH, BROWN = (232, 182, 62, 255), (200, 140, 44, 255), (70, 40, 22, 255)
WHITE, WHITE_SH, NAVY = (236, 242, 250, 255), (190, 205, 232, 255), (24, 30, 62, 255)
SEEDS = range(8)


def _ellipse(shape, cx, cy, rx, ry):
    y, x = np.mgrid[:shape[0], :shape[1]]
    return ((x - cx) / (rx + .5)) ** 2 + ((y - cy) / (ry + .5)) ** 2 <= 1   # +.5: flat extremes, no 1-px spikes


def _octagon(shape, cx, cy, rx, ry):
    """Straight edges only (flat, vertical, 45 degrees): runs are all equal, so a clean line has no jaggies."""
    y, x = np.mgrid[:shape[0], :shape[1]]
    dx, dy = abs(x - cx), abs(y - cy)
    return (dx <= rx) & (dy <= ry) & (dx + dy <= rx + ry - min(rx, ry) // 2)


def _edge4(m):
    p = np.pad(m, 1)
    return m & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def _sprite(feather=False, line_w=1, make=_octagon):
    """A gold body and a white wing, each with its own 1-px outline colour."""
    shape = (64, 90)
    body = make(shape, 30, 34, 24, 17)
    wing = make(shape, 64, 20, 13, 10)
    if feather:
        wing[22:24, 75:86] = True                    # a 2-px wide feather tip
    solid = body | wing
    img = np.zeros(shape + (4,), np.uint8)
    img[body] = GOLD
    img[body & (np.mgrid[:64, :90][0] > 38)] = GOLD_SH
    img[wing] = WHITE
    img[wing & (np.mgrid[:64, :90][0] > 22)] = WHITE_SH
    edge = _edge4(solid)
    for _ in range(line_w - 1):                       # heavier outline: peel layers
        edge = edge | _edge4(solid & ~edge)
    img[edge & body & ~wing] = BROWN
    img[edge & wing] = NAVY
    return img, solid, edge


def _damage_outline(img, solid, seed, n=4):
    rng = np.random.default_rng(seed)
    edge = np.argwhere(_edge4(solid))
    out, hit = img.copy(), set()
    for cy, cx in edge[rng.choice(len(edge), n, replace=False)]:
        r = rng.integers(3, 10)
        for y, x in edge:
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r and not (x, y) in hit:
                for dx, dy in LW._N4:                # take the colour of the body behind the line
                    if solid[y + dy, x + dx] and not _edge4(solid)[y + dy, x + dx]:
                        out[y, x] = img[y + dy, x + dx]
                        hit.add((x, y))
                        break
    return out, hit


def _run(img, proposer, min_conf=0.5):
    ctx = F.SpriteContext(img)
    fixes = [f for f in F.collect(ctx, [proposer]) if f.confidence >= min_conf]
    out, _, _ = F.apply(img, fixes)
    return out, fixes


def _changed(a, b):
    return {(int(x), int(y)) for y, x in zip(*np.nonzero((a != b).any(-1)))}


# -------------------------------------------------------------- clean input

@pytest.mark.parametrize("name", sorted(LW.PROPOSERS))
def test_clean_shapes_get_no_proposals(name):
    img, _, _ = _sprite()
    assert F.collect(F.SpriteContext(img), [LW.PROPOSERS[name]]) == [], name


def test_proposers_registry():
    assert set(LW.PROPOSERS) == {"outline", "jaggies", "thinning", "corners", "banding", "doubles"}


def test_every_fix_is_named_after_its_registry_key():
    """apply_fixes accepts a step by the name on its fixes; cleanup picks proposers by registry key."""
    img, solid, _ = _sprite()
    bad, _ = _damage_outline(img, solid, 0)
    for name, propose in LW.PROPOSERS.items():
        assert {f.step for f in F.collect(F.SpriteContext(bad), [propose])} <= {name}


# ------------------------------------------------------------ outline close

@pytest.mark.parametrize("make", [_octagon, _ellipse])
def test_outline_gaps_are_closed_with_the_local_material_colour(make):
    rates, harms = [], []
    for seed in SEEDS:
        img, solid, _ = _sprite(make=make)
        bad, hit = _damage_outline(img, solid, seed)
        out, fixes = _run(bad, LW.propose_outline_close)
        assert fixes
        rates.append(np.mean([tuple(out[y, x]) == tuple(img[y, x]) for x, y in hit]))
        harms.append(len(_changed(out, bad) - hit))
    print("outline fix rate", np.round(rates, 2), "harm", harms)
    assert np.mean(rates) >= 0.9 and min(rates) >= 0.8
    assert max(harms) == 0


def test_long_stretch_without_any_outline_is_closed():
    img, solid, edge = _sprite()
    bad = img.copy()
    ys, xs = np.nonzero(edge)
    stretch = (xs < 30) & (ys > 34)                   # the whole lower left of the body
    for y, x in zip(ys[stretch], xs[stretch]):
        bad[y, x] = GOLD_SH
    out, fixes = _run(bad, LW.propose_outline_close)
    assert len(fixes) == 1                            # one Fix per connected gap
    assert all(tuple(out[y, x]) == BROWN for y, x in zip(ys[stretch], xs[stretch]))


def test_thin_feature_gets_its_line_in_the_air_not_by_eating_the_feature():
    img, solid, _ = _sprite(feather=True)
    bad = img.copy()
    bad[21:25, 75:90][_edge4(solid)[21:25, 75:90]] = WHITE_SH   # strip the feather's outline
    out, fixes = _run(bad, LW.propose_outline_close)
    assert fixes
    assert (out[22:24, 75:86] == bad[22:24, 75:86]).all()        # the 2-px feather keeps its pixels
    assert (out[21, 79:85] == NAVY).all() and (out[24, 79:85] == NAVY).all()


def test_lineless_element_and_other_elements_are_left_alone():
    img, solid, _ = _sprite()
    smoke = np.zeros_like(img)
    smoke[_ellipse(img.shape[:2], 10, 8, 6, 4)] = (240, 240, 240, 255)
    both = np.where(smoke[..., 3:] > 0, smoke, img)
    assert not [f for f in F.collect(F.SpriteContext(both), [LW.propose_outline_close])
                if any(y < 14 and x < 18 for x, y, _ in f.pixels)]
    mask = solid.copy()                                # an element mask: contact edges are not silhouette
    other = np.zeros_like(img)
    other[28:40, 54:60] = (10, 200, 10, 255)
    ctx = F.SpriteContext(np.where(other[..., 3:] > 0, other, img), mask & ~(other[..., 3] > 0))
    for f in F.collect(ctx, [LW.propose_outline_close]):
        assert all(ctx.editable[y, x] for x, y, _ in f.pixels)


def test_outline_close_ignores_a_sprite_without_an_outline():
    img, solid, edge = _sprite()
    img[edge] = GOLD
    assert F.collect(F.SpriteContext(img), [LW.propose_outline_close]) == []


# ------------------------------------------------------------------ jaggies

def _arc_sprite():
    """Body with a smooth inner arc (one 1-px dark line) and the usual outline."""
    img, solid, _ = _sprite()
    arc = _edge4(_octagon(img.shape[:2], 30, 40, 16, 12)) & (np.mgrid[:64, :90][0] < 40) & solid
    img[arc] = BROWN
    return img, arc


def _inject_jaggy(img, arc, seed):
    """Swap an arc pixel with the fill pixel above or below it: a bump in the line."""
    rng = np.random.default_rng(seed)
    pts = [(x, y) for y, x in zip(*np.nonzero(arc)) if 20 <= x <= 40 and y < 36]
    x, y = pts[rng.integers(len(pts))]
    for dy in rng.permutation([-1, 1]):
        if not arc[y + dy, x] and img[y + dy, x][3] and tuple(img[y + dy, x]) != tuple(BROWN):
            bad = img.copy()
            bad[y + dy, x], bad[y, x] = img[y, x], img[y + dy, x]
            return bad, {(x, y), (x, y + dy)}
    return None, None


def test_jaggies_are_fixed_by_a_few_moves_with_nothing_else_touched():
    done, harm, n = [], [], 0
    for seed in range(12):
        img, arc = _arc_sprite()
        bad, hit = _inject_jaggy(img, arc, seed)
        if bad is None:
            continue
        n += 1
        out, fixes = _run(bad, LW.propose_jaggies)
        done.append(len(_changed(out, bad)) > 0 and len(_changed(out, img)) < len(_changed(bad, img)))
        harm.append(len(_changed(out, bad) - {(x + a, y + b) for x, y in hit for a in range(-3, 4) for b in range(-3, 4)}))
        assert all(len(f.pixels) <= 2 * LW.MAX_MOVES for f in fixes)
        assert _holes(out) <= _holes(bad)
    print("jaggy fix rate", np.mean(done), "harm", harm)
    assert n >= 6 and np.mean(done) >= 0.7 and max(harm) == 0


def _holes(img):
    """Air pixels with 3+ opaque 4-neighbours: notches and holes in the shape."""
    o = img[..., 3] > 0
    p = np.pad(o, 1)
    n = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    return int((~o & (n >= 3)).sum())


def _disc(w, h, cx, cy, r):
    yy, xx = np.mgrid[:h, :w]
    d = np.hypot(xx - cx, yy - cy)
    img = np.zeros((h, w, 4), np.uint8)
    img[d <= r] = (200, 120, 60, 255)
    img[(d <= r) & (d > r - 1.2)] = (30, 20, 40, 255)
    return img


def test_jaggies_far_apart_shapes_do_not_influence_each_other():
    """Cached move scores must be dropped near a move; shapes 40 px apart give the same moves alone or together."""
    a, b = _disc(100, 50, 20, 25, 15), _disc(100, 50, 75, 25, 18)
    moved = lambda img: {(x, y, tuple(c)) for f in F.collect(F.SpriteContext(img), [LW.propose_jaggies]) for x, y, c in f.pixels}
    assert moved(a) and moved(b)
    assert moved(np.where(a[..., 3:] > 0, a, b)) == moved(a) | moved(b)


def test_jaggies_on_a_pile_of_outlined_discs_scores_few_moves_and_still_cleans_up(monkeypatch):
    """Cost guard: only the first improvable defect is searched per move (the full search took 2x the _verify calls)."""
    rng = np.random.default_rng(3)
    img = np.zeros((120, 120, 4), np.uint8)
    for _ in range(12):
        d = _disc(120, 120, int(rng.integers(15, 105)), int(rng.integers(15, 105)), int(rng.integers(8, 16)))
        img = np.where(d[..., 3:] > 0, d, img)
    calls = []
    verify = LW._verify
    monkeypatch.setattr(LW, "_verify", lambda *a: calls.append(1) or verify(*a))
    out, fixes = _run(img, LW.propose_jaggies)
    score = lambda im: sum(LW._defects(m)[1] for _, m, _c in F.SpriteContext(im).line_masks)
    assert fixes and len(calls) <= 1300
    assert score(out) <= 0.25 * score(img)


def test_jaggy_moves_never_open_a_hole():
    img, arc = _arc_sprite()
    for seed in range(12):
        bad, _ = _inject_jaggy(img, arc, seed)
        if bad is None:
            continue
        out, _ = _run(bad, LW.propose_jaggies)
        assert _holes(out) <= _holes(bad)


# ---------------------------------------------------------------- thinning

def _thick_stretch(img, solid, edge, sel):
    """Thicken the outline to 2 px over the pixels in `sel` (inner layer takes the outline colour)."""
    inner = _edge4(solid & ~edge)
    ys, xs = np.nonzero(inner & sel)
    bad = img.copy()
    for y, x in zip(ys, xs):
        near = [(x + dx, y + dy) for dx, dy in LW._N4 if edge[y + dy, x + dx]]
        bad[y, x] = img[near[0][1], near[0][0]]
    return bad, set(zip(xs.tolist(), ys.tolist()))


def test_two_px_part_of_a_one_px_contour_is_thinned_back():
    img, solid, edge = _sprite()
    rates, harms = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x0 = int(rng.integers(14, 40))
        bad, hit = _thick_stretch(img, solid, edge, (np.mgrid[:64, :90][1] >= x0) & (np.mgrid[:64, :90][1] < x0 + 8)
                                  & (np.mgrid[:64, :90][0] < 34))
        out, fixes = _run(bad, LW.propose_thinning)
        rates.append(np.mean([tuple(out[y, x]) == tuple(img[y, x]) for x, y in hit]))
        harms.append(len(_changed(out, bad) - hit))
    print("thinning rate", np.round(rates, 2), "harm", harms)
    assert np.mean(rates) >= 0.9 and max(harms) == 0


def test_short_doubled_parts_of_a_mixed_contour_are_offered_below_the_thorough_bar():
    img, solid, edge = _sprite()
    bad, hit = _thick_stretch(img, solid, edge, (np.mgrid[:64, :90][1] >= 20) & (np.mgrid[:64, :90][1] < 22)
                              & (np.mgrid[:64, :90][0] < 34))     # a 2-px stretch: below the strict bar, so a proposal only
    got = F.collect(F.SpriteContext(bad), [LW.propose_thinning])
    assert got and all(0.6 <= f.confidence < 0.75 for f in got)
    out, _, _ = F.apply(bad, got)                       # applying the proposal repairs it, as strictly as before
    assert _changed(out, bad) and _changed(out, img) <= _changed(bad, img)


def test_an_aa_strip_hugging_a_line_is_removed_but_a_corner_aa_stays():
    img, solid, edge = _sprite()
    bad = img.copy()
    inner = _edge4(solid & ~edge)
    ys, xs = np.nonzero(inner & (np.mgrid[:64, :90][1] >= 20) & (np.mgrid[:64, :90][1] < 34) & (np.mgrid[:64, :90][0] < 34))
    for y, x in zip(ys, xs):
        bad[y, x] = (130, 110, 50, 255)                 # in-between tone right inside the line, step for step
    out, fixes = _run(bad, LW.propose_banding)
    assert fixes and all(f.step == "banding" and 0.5 <= f.confidence < 0.75 for f in fixes)   # a proposal, never automatic
    assert _changed(out, bad) <= _changed(bad, img)     # only strip pixels move, and
    assert len(_changed(out, bad)) >= 0.6 * len(_changed(bad, img))   # most of the strip is gone


def test_a_contour_drawn_2_px_wide_is_untouched():
    img, _, _ = _sprite(line_w=2)
    for f in (LW.propose_thinning, LW.propose_corners, LW.propose_outline_close):
        assert F.collect(F.SpriteContext(img), [f]) == []


def test_thinning_keeps_the_outer_pixel_on_a_45_degree_edge():
    img = np.zeros((40, 40, 4), np.uint8)
    solid = np.fromfunction(lambda y, x: (x + y >= 20) & (x + y <= 56) & (x < 30) & (y < 30), (40, 40), dtype=int)
    img[solid] = GOLD
    edge = _edge4(solid)
    img[edge] = BROWN
    bad = img.copy()
    diag = np.fromfunction(lambda y, x: (x + y == 21) & (x > 4) & (x < 14), (40, 40), dtype=int) & solid
    bad[diag] = BROWN                                 # second layer along a 45 degree stretch
    out, fixes = _run(bad, LW.propose_thinning)
    assert _changed(out, bad) <= _changed(bad, img)   # only pixels of the added layer move
    assert (out[edge] == img[edge]).all()             # the outer line is never touched


# ----------------------------------------------------------------- corners

def _corner_spots(img, arc):
    """Fill pixels that would make an L with the arc: one horizontal and one vertical arc neighbour, nothing else near."""
    out = []
    for y, x in zip(*np.nonzero((img[..., 3] > 0) & ~arc)):
        if y > 40:
            continue
        h, v = [(x + d, y) for d in (-1, 1) if arc[y, x + d]], [(x, y + d) for d in (-1, 1) if arc[y + d, x]]
        if len(h) == 1 and len(v) == 1 and not arc[v[0][1] + (v[0][1] - y), x] and not arc[y, h[0][0] + (h[0][0] - x)]:
            diag = arc[v[0][1], h[0][0]]
            if not diag and arc[y - 1:y + 2, x - 1:x + 2].sum() == 2:
                out.append((x, y))
    return out


def test_l_corner_doubles_are_removed_without_touching_anything_else():
    img, arc = _arc_sprite()
    spots = _corner_spots(img, arc)
    fixed = 0
    for x, y in spots:
        bad = img.copy()
        bad[y, x] = BROWN
        out, _ = _run(bad, LW.propose_corners)
        fixed += tuple(out[y, x]) == tuple(img[y, x])
        assert _changed(out, bad) <= {(x, y)}
    print("corner fix rate", fixed, "of", len(spots))
    assert len(spots) >= 5 and fixed / len(spots) >= 0.8


def test_a_corner_double_on_the_silhouette_is_kept():
    img, solid, edge = _sprite()
    air_side = _edge4(~solid & _near4(solid))             # the air layer just outside the outline
    ys, xs = np.nonzero(air_side)
    bad = img.copy()
    n = 0
    for y, x in zip(ys, xs):
        if edge[y + 1, x] and edge[y, x + 1] and not edge[y + 1, x + 1] and not solid[y, x]:
            bad[y, x] = BROWN                              # an extra pixel in the corner outside the line
            n += 1
    assert n
    for f in F.collect(F.SpriteContext(bad), [LW.propose_corners]):
        assert all(solid[y, x] for x, y, _ in f.pixels)


def _near4(m):
    p = np.pad(m, 1)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


# ----------------------------------------------------------------- doubles

def test_sketchy_double_stroke_is_merged_keeping_one_line():
    img, solid, _ = _sprite()
    base = img.copy()
    base[30, 14:46] = BROWN                           # one clean 1-px stroke
    bad = base.copy()
    bad[32, 20:30] = BROWN                            # a second stroke 1 px below it
    out, fixes = _run(bad, LW.propose_doubles, 0.5)
    assert fixes and (out[30, 14:46] == BROWN).all()
    assert (out[32, 21:29] != BROWN).any(axis=1).all()


def test_short_or_clean_strokes_are_not_doubles():
    img, solid, _ = _sprite()
    img[30, 14:46] = BROWN
    assert F.collect(F.SpriteContext(img), [LW.propose_doubles]) == []
    img[32, 20:23] = BROWN                            # only 3 px
    assert F.collect(F.SpriteContext(img), [LW.propose_doubles]) == []


def test_every_proposer_stays_inside_the_element_and_never_edits_the_image():
    img, solid, _ = _sprite()
    other = np.zeros_like(img)
    other[28:40, 40:50] = (10, 200, 10, 255)           # a second element on top of the body
    full = np.where(other[..., 3:] > 0, other, img)
    mask = solid & ~(other[..., 3] > 0)
    bad, _ = _damage_outline(full, mask, 1)
    ctx = F.SpriteContext(bad, mask)
    before = ctx.full.copy()
    for name, propose in LW.PROPOSERS.items():
        for f in F.collect(ctx, [propose]):
            assert all(ctx.editable[y, x] and not ctx.contact[y, x] for x, y, _ in f.pixels), name
    assert (ctx.full == before).all()


def test_a_straight_crop_cut_is_reported_not_ruled_with_a_line():
    img, solid, edge = _sprite()
    bad = img.copy()
    ys, xs = np.nonzero(edge)
    bottom = ys == ys.max()                           # the flat bottom of the octagon: a long straight run
    assert bottom.sum() >= LW.CROP_RUN
    for y, x in zip(ys[bottom], xs[bottom]):
        bad[y, x] = GOLD_SH                           # cut off, no line
    out, fixes = _run(bad, LW.propose_outline_close, min_conf=0.75)
    assert not any(y == ys.max() for f in fixes for _, y, _ in f.pixels)
    flagged = [f for f in F.collect(F.SpriteContext(bad), [LW.propose_outline_close]) if "crop" in f.reason]
    assert flagged and all(f.confidence <= 0.5 for f in flagged)
    assert {y for f in flagged for _, y, _ in f.pixels} == {ys.max()}


def _glint(img, cx, cy):
    """A white 4-point star with 1-px arms."""
    for d in range(-3, 4):
        img[cy, cx + d] = img[cy + d, cx] = (250, 250, 250, 255)


def test_a_bright_glint_touching_an_outlined_shape_keeps_its_white_arms():
    img, solid, _ = _sprite()
    _glint(img, 30, 11)                               # arm tips touch the body's top edge
    top = LW._sparkles(F.SpriteContext(img))
    assert top[11, 27:34].all() and top[8:15, 30].all() and not top[20, 30]
    out, _ = _run(img, LW.propose_outline_close)
    assert (out[8:15, 30] == img[8:15, 30]).all() and (out[11, 27:34] == img[11, 27:34]).all()


def test_a_big_hole_in_a_pale_gem_is_damage_but_one_in_a_gold_ring_is_a_real_hole():
    for colour, real in (((200, 225, 240, 255), False), (GOLD, True)):
        img = np.zeros((40, 40, 4), np.uint8)
        img[5:35, 5:35] = colour
        img[15:25, 15:25] = 0                         # 100 px, enclosed
        air = LW._air(F.SpriteContext(img))
        assert bool(air[20, 20]) is real


def test_a_crop_cut_with_a_missing_pixel_or_two_is_still_one_cut():
    img, solid, edge = _sprite()
    bad = img.copy()
    ys, xs = np.nonzero(edge)
    bottom = ys == ys.max()
    bad[ys[bottom], xs[bottom]] = GOLD_SH
    bad[ys.max(), 29:31] = 0                          # two pixels missing: both halves are shorter than CROP_RUN
    crop = LW.crop_edges(F.SpriteContext(bad))
    assert crop[ys.max(), 14:29].all() and crop[ys.max(), 31:47].all()
    _, fixes = _run(bad, LW.propose_outline_close, min_conf=0.75)
    assert not any(y == ys.max() for f in fixes for _, y, _ in f.pixels)


def test_a_stray_bit_outside_the_outline_is_never_ringed():
    img, solid, edge = _sprite()
    img[9, 64] = WHITE_SH                             # one light pixel on top of the wing's outline
    fixes = F.collect(F.SpriteContext(img), [LW.propose_outline_close])
    near = [f for f in fixes if any(abs(x - 64) <= 3 and abs(y - 9) <= 3 for x, y, _ in f.pixels)]
    assert near and all(f.confidence < 0.75 for f in near)
    assert [p for f in near for p in f.pixels] == [(64, 9, F.AIR)]


# ---------------------------------------------------- redesign: isometric lines, gaps, time limit

INK = (30, 20, 40, 255)
FILL = (200, 160, 90, 255)


def _tile(run, walls=0, n=10):
    """An isometric tile: a diamond of 1-px INK lines (`run` px per row), optionally with vertical walls, filled."""
    h, w = 2 * n + walls + 4, 2 * run * n + 6
    cx, img, pts = w // 2, np.zeros((2 * n + walls + 4, 2 * run * n + 6, 4), np.uint8), set()
    for y in range(n):
        for i in range(run):
            pts |= {(cx + run * y + i, 2 + y), (cx - 1 - run * y - i, 2 + y)}
    pts |= {(x, 2 * n + 1 + walls - (y - 2) + 2 - 2) for x, y in list(pts)}
    if walls:
        lo, hi = min(x for x, _ in pts), max(x for x, _ in pts)
        pts |= {(lo, y) for y in range(2 + n, 2 + n + walls + 1)} | {(hi, y) for y in range(2 + n, 2 + n + walls + 1)}
    for x, y in pts:
        img[y, x] = INK
    for y in range(h):
        xs = np.nonzero(img[y, :, 3])[0]
        if len(xs) > 1:
            inner = img[y, xs.min() + 1:xs.max()]
            img[y, xs.min() + 1:xs.max()] = np.where(inner[..., 3:] > 0, inner, np.array(FILL))
    return img


@pytest.mark.parametrize("run,walls", [(2, 0), (3, 0), (2, 8), (3, 8)])
def test_straight_isometric_lines_get_no_jaggy_and_no_corner_proposal(run, walls):
    ctx = F.SpriteContext(_tile(run, walls))
    assert F.collect(ctx, [LW.propose_jaggies, LW.propose_corners]) == []


def test_alternating_run_lengths_are_a_straight_line_not_a_jaggy():
    m = np.zeros((40, 80), bool)
    x = 2
    for k in range(10):
        r = (3, 1)[k % 2]
        m[2 + k, x:x + r] = True
        x += r
    assert not [c for c in L_chains(m) if LW.L.jaggy_runs(LW.L.chain_runs(c))]


def L_chains(m):
    return LW.L._thin_chains(m)


def _gap_sprite(inner, outer_layers=1):
    """A 16x14 blob with an outline `outer_layers` px thick and a light gap pixel in the outer line."""
    img = np.zeros((20, 22, 4), np.uint8)
    img[3:17, 3:19] = INK
    img[3 + outer_layers:17 - outer_layers, 3 + outer_layers:19 - outer_layers] = inner
    return img


def test_a_light_pixel_in_the_line_of_a_dark_body_is_a_gap_to_close_not_a_stray_bit():
    img = _gap_sprite(INK)                              # dark-filled shape
    img[3, 10] = (200, 200, 200, 255)                   # light pixel in the top line: ink on both sides and behind it
    got = F.collect(F.SpriteContext(img), [LW.propose_outline_close])
    assert got and all(all(p[2][3] == 255 for p in f.pixels) for f in got)       # closing, never erasing
    assert not any("stray" in f.reason for f in got)
    two = _gap_sprite(FILL, outer_layers=2)             # 2-px outline whose outer layer has a light gap
    two[3, 10] = (200, 200, 200, 255)
    got = F.collect(F.SpriteContext(two), [LW.propose_outline_close])
    assert got and not any("stray" in f.reason for f in got)
    bit = _gap_sprite(FILL)
    bit[2, 10] = (200, 200, 200, 255)                   # a bit sticking out of the silhouette is a stray bit
    assert any("stray" in f.reason for f in F.collect(F.SpriteContext(bit), [LW.propose_outline_close]))


def test_the_outline_step_never_touches_pixels_inside_the_sprite():
    img = _gap_sprite(FILL)
    img[8, 8:10] = (240, 240, 240, 255)                 # eyes
    img[11, 9:13] = (60, 20, 20, 255)                   # a mouth
    img[3, 10] = (200, 200, 200, 255)                   # a real gap on the silhouette
    inside = np.zeros(img.shape[:2], bool)
    inside[5:15, 5:17] = True
    for f in F.collect(F.SpriteContext(img), [LW.propose_outline_close]):
        assert not any(inside[y, x] for x, y, _ in f.pixels)


def test_jaggies_stop_at_the_time_limit_and_say_so(monkeypatch):
    rng = np.random.default_rng(3)
    img = np.zeros((120, 120, 4), np.uint8)
    for _ in range(12):
        d = _disc(120, 120, int(rng.integers(15, 105)), int(rng.integers(15, 105)), int(rng.integers(8, 16)))
        img = np.where(d[..., 3:] > 0, d, img)
    ctx = F.SpriteContext(img)
    full = F.collect(ctx, [LW.propose_jaggies])
    assert full and ctx.notes == []                                               # within the real limit: complete, no note
    move = LW._move
    waits = [0.3] * 10

    def move_after_waiting(*args):                        # other programs holding the CPU: time passes, no work is done
        if waits:
            time.sleep(waits.pop())
        return move(*args)

    monkeypatch.setattr(LW, "_move", move_after_waiting)
    busy = F.SpriteContext(img)                           # 3 s of waiting: more than the old 2 s clock allowed
    assert [f.pixels for f in F.collect(busy, [LW.propose_jaggies])] == [f.pixels for f in full] and busy.notes == []
    monkeypatch.setattr(LW, "JAGGY_WORK", 0)
    late = F.SpriteContext(img)
    F.collect(late, [LW.propose_jaggies])
    assert len(late.notes) == 1 and "propose_jaggies stopped" in late.notes[0] and "incomplete" in late.notes[0]


def test_banding_proposal_repairs_it_when_applied_and_keeps_the_corner_aa():
    img, solid, edge = _sprite(make=_ellipse)       # an ellipse has concave step corners where AA is right
    bad = img.copy()
    inner = _edge4(solid & ~edge)
    ys, xs = np.nonzero(inner & (np.mgrid[:64, :90][1] >= 20) & (np.mgrid[:64, :90][1] < 34) & (np.mgrid[:64, :90][0] < 34))
    for y, x in zip(ys, xs):
        bad[y, x] = (130, 110, 50, 255)
    out, fixes = _run(bad, LW.propose_banding)
    keep = {tuple(p) for b in LW.L.find_aa_bands(bad) for p in b["keep"]}
    assert keep and all(tuple(out[y, x]) == (130, 110, 50, 255) for x, y in keep)     # corner AA keeps its colour
    assert LW.L.check_banding(out) == []                                              # and no band is left


def _dark_figure(blade=(235, 240, 250, 255)):
    """A dark-filled, dark-outlined disc with a 1-px light blade (25 px, a 2:1 diagonal) attached at its edge."""
    y, x = np.mgrid[:60, :70]
    r2 = (x - 25) ** 2 + (y - 35) ** 2
    img = np.zeros((60, 70, 4), np.uint8)
    img[r2 <= 14 ** 2] = INK
    img[r2 <= 12 ** 2] = (50, 40, 70, 255)
    for i in range(25):
        img[22 - i // 2, 30 + i] = blade
    return img


def test_a_light_blade_on_a_dark_figure_is_ringed_only_as_a_proposal():
    img = _dark_figure()
    fixes = F.collect(F.SpriteContext(img), [LW.propose_outline_close])
    air = [f for f in fixes if any(img[y, x, 3] == 0 for x, y, _ in f.pixels)]
    assert air and all(f.confidence < 0.75 and "blade" in f.reason for f in air)   # offered, never applied by default
    from aseprite_mcp.pixelart import cleanup as CL
    out, _ = CL.cleanup(img, steps=("outline",))
    assert (out == img).all()                                                       # the blade keeps its bare 1-px shape
    out, _ = CL.cleanup(img, steps=("outline",), keep_details=False)
    assert (out == img).all()


def test_a_light_pixel_at_the_tip_of_a_dark_outline_is_recoloured_without_growing_the_silhouette():
    from test_style import _disc
    img = np.zeros((50, 50, 4), np.uint8)
    img[5:45, 5:45] = _disc(size=40, r=18, outline=INK, shades=((60, 50, 90),) * 3)
    img[25, 7] = (230, 225, 200, 255)                   # the left tip of the outline is light
    out, fixes = _run(img, LW.propose_outline_close, min_conf=0.75)
    assert fixes and tuple(out[25, 7]) == INK
    assert ((out[..., 3] > 0) == (img[..., 3] > 0)).all()
