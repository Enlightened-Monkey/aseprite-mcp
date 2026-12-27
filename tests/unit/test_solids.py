"""Round solids in a camera: clean shapes, hidden parts, faces, marks, refused kinds (synthetic shapes only)."""
import math

import numpy as np
import pytest

from aseprite_mcp.pixelart import solids as S
from aseprite_mcp.pixelart.camera import Camera
from aseprite_mcp.pixelart.lint import check_l_corners

SHAPE = (100, 110)


def draw(specs, cam="iso", outline=False, shape=SHAPE, origin=None, light="top-left"):
    cam = Camera.parse(cam)
    sol = S.parse_solids(specs, cam)
    org = origin or S.auto_origin(sol, shape)
    return cam, sol, org, S.render(cam, sol, shape, org, light, outline)


def composite(res):
    out = np.zeros_like(res["images"][0])
    for im in res["images"]:
        m = im[..., 3] > 0
        out[m] = im[m]
    return out


@pytest.mark.parametrize("cam", ["iso", "25,35", "40,55"])
@pytest.mark.parametrize("spec", [
    {"kind": "cylinder", "radius": 10, "height": 16}, {"kind": "frustum", "radius": 8, "radius_top": 14, "height": 14},
    {"kind": "cup", "radius": 12, "radius_top": 16, "height": 14, "wall": 2}, {"kind": "sphere", "radius": 12},
    {"kind": "disc", "radius": 9, "thickness": 3}])
def test_outlined_block_out_has_no_doubled_corners_or_stray_pixels(cam, spec):
    _, _, _, res = draw([spec], cam, outline=True)
    img = composite(res)
    assert check_l_corners(img) == []
    # every outline pixel touches the shape and the outline is one pixel thick: no 2x2 block of outline colour
    line = res["outline"]
    assert not (line[:-1, :-1] & line[1:, :-1] & line[:-1, 1:] & line[1:, 1:]).any()
    assert not (res["owner"] >= 0)[0].any() and not (res["owner"] >= 0)[:, 0].any()


def test_hidden_by_depth_between_solids():
    back = {"kind": "cylinder", "name": "back", "radius": 9, "height": 30, "pos": [10, 10, 0]}
    front = {"kind": "cylinder", "name": "front", "radius": 9, "height": 10}
    _, sol, _, res = draw([back, front], "iso", outline=True)
    own = res["owner"]
    assert (own == 0).sum() > 0 and (own == 1).sum() > 0
    # the front cylinder is lower than the back one: where both cover a pixel the front one wins
    ys, xs = np.nonzero(own == 1)
    assert res["depth"][ys, xs].min() > -1e20
    # each layer holds only what is visible: the pictures never overlap
    a, b = (im[..., 3] > 0 for im in res["images"])
    assert not (a & b).any()
    # layers composited in either order look the same
    assert (composite(res) == composite({"images": res["images"][::-1]})).all()


def test_snapped_sizes_are_idempotent():
    cam, sol, org, res = draw([{"kind": "cup", "radius": 10.3, "radius_top": 13.4, "height": 17.2, "wall": 1.5}], "25,35")
    again = S.parse_solids([sol[0].to_json()], cam)
    assert again[0].dims == pytest.approx(sol[0].dims, rel=1e-3)
    res2 = S.render(cam, again, SHAPE, org)
    assert (res2["owner"] == res["owner"]).all()


def test_marks_on_round_faces_have_no_doubled_corners():
    cam, sol, org, res = draw([{"kind": "cylinder", "radius": 14, "height": 22}], "iso")
    marks = {"side": [{"type": "rect", "box": [4, 3, 30, 12], "color": "#E0C060"},
                      {"type": "ellipse", "center": [20, 6], "radius": [7, 4], "color": "#E0C060"},
                      {"type": "line", "from": [2, 2], "to": [30, 10], "color": "#E0C060"}],
             "top": [{"type": "rect", "box": [-8, -6, 8, 6], "color": "#E0C060"}, {"type": "ellipse", "center": [0, 0], "radius": [8, 8], "color": "#E0C060"},
                     {"type": "line", "from": [-11, -7], "to": [11, 6], "color": "#E0C060"}]}
    for face, ms in marks.items():
        for mark in ms:   # one mark at a time: two marks that cross may legitimately touch at a corner
            layer, info = S.marks_on_face(cam, sol[0].to_json(), face, [mark], SHAPE, org)
            assert info["pixels"] > 10
            assert check_l_corners(layer) == [], (face, mark["type"])


def test_marks_on_a_cylinder_side_and_top():
    cam, sol, org, res = draw([{"kind": "cylinder", "radius": 10, "height": 16}], "iso")
    spec = sol[0].to_json()
    layer, info = S.marks_on_face(cam, spec, "side", [{"type": "planks", "n": 4, "dir": "u", "color": "#202020"}], SHAPE, org)
    assert info["pixels"] > 30
    layer, info = S.marks_on_face(cam, spec, "top", [{"type": "ellipse", "center": [0, 0], "radius": [6, 6], "color": "#202020"}], SHAPE, org)
    assert info["pixels"] > 20
    with pytest.raises(ValueError, match="no face"):
        S.marks_on_face(cam, spec, "nope", [{"type": "point", "at": [1, 1]}], SHAPE, org)


def test_a_straight_line_on_a_top_keeps_the_camera_slope():
    cam, sol, org, _ = draw([{"kind": "disc", "radius": 20, "thickness": 4}], "iso", shape=(100, 110))
    layer, _ = S.marks_on_face(cam, sol[0].to_json(), "top", [{"type": "line", "from": [-16, 0], "to": [16, 0], "color": "#FF0000"}], (100, 110), org)
    ys, xs = np.nonzero(layer[..., 3])
    rows = [ys[xs == x].tolist() for x in sorted(set(xs))]
    assert all(len(r) == 1 for r in rows) and len(rows) >= 20
    steps = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    assert set(steps) <= {0, -1} and sum(steps) == pytest.approx(-len(rows) / 2, abs=1)   # one px up per two px across, in even steps


def test_occluder_hides_part_of_a_face():
    cam = Camera.parse("iso")
    spec = {"kind": "cylinder", "name": "wall", "radius": 16, "height": 20}
    sol = S.parse_solids([spec], cam)
    org = S.auto_origin(sol, SHAPE)
    mark = [{"type": "rect", "box": [0, 0, 60, 20], "fill": True, "color": "#FF0000"}]
    full, _ = S.marks_on_face(cam, sol[0].to_json(), "side", mark, SHAPE, org)
    cut, _ = S.marks_on_face(cam, sol[0].to_json(), "side", mark, SHAPE, org, [{"kind": "cylinder", "name": "in_front", "radius": 5, "height": 10, "pos": [10, -12, 0]}])
    assert 0 < (cut[..., 3] > 0).sum() < (full[..., 3] > 0).sum()


def test_bad_input_is_a_value_error():
    cam = Camera.parse("iso")
    for bad in ([{"kind": "cube"}], [{"kind": "cup", "radius": 5}], [{"kind": "cylinder", "radius": 5, "height": 5, "name": "a"}, {"kind": "disc", "radius": 5, "thickness": 5, "name": "a"}],
                [], [{"kind": "cylinder"}], [{"radius": 5, "height": 5}]):
        with pytest.raises(ValueError):
            S.parse_solids(bad, cam)
    with pytest.raises(ValueError, match="canvas"):
        S.auto_origin(S.parse_solids([{"kind": "cylinder", "radius": 100, "height": 10}], cam), (50, 50))
    with pytest.raises(ValueError, match="light"):
        draw([{"kind": "cylinder", "radius": 5, "height": 10}], light="moon")


@pytest.mark.parametrize("kind", ["box", "chest", "mound", "pyramid", ""])
def test_a_removed_kind_is_refused_with_the_available_ones(kind):
    with pytest.raises(ValueError) as e:
        S.parse_solids([{"kind": kind, "size": [10, 10, 10]}], Camera.parse("iso"))
    assert f"kind '{kind}' is not available" in str(e.value)
    assert "cylinder, frustum, cup, disc, sphere" in str(e.value) and "draw_iso_box" in str(e.value)


@pytest.mark.parametrize("axis", ["x", "y", "X"])
@pytest.mark.parametrize("kind", S.KINDS)
def test_a_solid_lying_on_its_side_is_refused(kind, axis):
    with pytest.raises(ValueError, match="on its side"):
        S.parse_solids([{"kind": kind, "radius": 5, "height": 8, "thickness": 2, "radius_top": 4, "axis": axis}], Camera.parse("iso"))
    S.parse_solids([{"kind": kind, "radius": 5, "height": 8, "thickness": 2, "radius_top": 4, "wall": 1, "axis": "z"}], Camera.parse("iso"))


# ---- audit round 1: one test per real bug

def _two_by_two(line):
    return (line[:-1, :-1] & line[1:, :-1] & line[:-1, 1:] & line[1:, 1:]).any()


@pytest.mark.parametrize("cam", ["iso", "25,35", "40,55"])
def test_overlapping_solids_never_get_a_two_pixel_outline(cam):
    """A nearer solid's line may eat a 1-px strip of the farther one; the farther one's own line must not sit beside it."""
    for dx in np.arange(0, 13, 3.0):
        for dy in np.arange(0, 13, 3.0):
            two = [{"kind": "cylinder", "name": "a", "radius": 10, "height": 20}, {"kind": "cylinder", "name": "b", "radius": 10, "height": 20, "pos": [dx, dy, 0]}]
            _, _, _, res = draw(two, cam, outline=True, shape=(120, 120))
            assert not _two_by_two(res["outline"]), (cam, dx, dy)


def test_segments_end_on_the_pixel_that_holds_their_end_point():
    assert S._segment_pixels((64.14, 50.33), (64.14, 42.54)) == [(64, y) for y in range(42, 51)]
    flat = S._segment_pixels((52.83, 55.99), (64.14, 50.33))
    assert flat[0] == (52, 55) and flat[-1] == (64, 50) and len(flat) == 13
    assert S._segment_pixels((10.5, 10.5), (10.5, 10.5)) == [(10, 10)]


def test_an_interior_rect_stays_inside_the_pixels_of_its_corners():
    cam, sol, org, res = draw([{"kind": "disc", "radius": 20, "thickness": 4}], "iso")
    spec = sol[0].to_json()
    layer, _ = S.marks_on_face(cam, spec, "top", [{"type": "rect", "box": [-8, -5, 10, 7], "color": "#FF0000"}], SHAPE, org)
    s = S.parse_solids([spec], cam)[0]
    s.place(org)
    x, y = s.to_screen(s.point("top", np.array([-8, 10, 10, -8]), np.array([-5, -5, 7, 7])), org)
    ys, xs = np.nonzero(layer[..., 3])
    assert (xs.min(), xs.max()) == (np.floor(x.min()), np.floor(x.max() - 1e-9))
    assert (ys.min(), ys.max()) == (np.floor(y.min()), np.floor(y.max() - 1e-9))


def test_a_big_ring_is_closed_and_connected():
    cam, sol, org, _ = draw([{"kind": "disc", "radius": 20, "thickness": 4}], "iso", shape=(100, 110))
    layer, _ = S.marks_on_face(cam, sol[0].to_json(), "top", [{"type": "ellipse", "center": [0, 0], "radius": [16, 16], "color": "#FF0000"}], (100, 110), org)
    ring = layer[..., 3] > 0
    p = np.pad(ring, 1)
    n = sum(np.roll(np.roll(p, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)[1:-1, 1:-1]
    assert (n[ring] >= 2).all()                   # no loose end: every pixel has two neighbours on the ring
    air, todo = np.zeros_like(ring), [(0, 0)]     # flood the outside (4-connected): the ring must keep the centre away from it
    while todo:
        y, x = todo.pop()
        if 0 <= y < ring.shape[0] and 0 <= x < ring.shape[1] and not ring[y, x] and not air[y, x]:
            air[y, x] = True
            todo += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
    inner = np.ones_like(ring) & ~ring & ~air
    assert inner.sum() > 100


def test_marks_keep_the_outline_of_a_solid_in_front():
    wall = {"kind": "cylinder", "name": "wall", "radius": 18, "height": 30}
    barrel = {"kind": "cylinder", "name": "barrel", "radius": 8, "height": 16, "pos": [-12, -12, 0]}
    cam, sol, org, res = draw([wall, barrel], "iso", outline=True, shape=(120, 120))
    mark = [{"type": "planks", "n": 4, "dir": "u", "fills": ["#CC8844", "#BB7733"]}]
    spec = sol[0].to_json()
    plain, _ = S.marks_on_face(cam, spec, "side", mark, (120, 120), org, [barrel])
    kept, _ = S.marks_on_face(cam, spec, "side", mark, (120, 120), org, [barrel], outline=True)
    line = res["outline"]
    assert ((plain[..., 3] > 0) & line).any()          # without the flag the fills cover the barrel's outline
    assert not ((kept[..., 3] > 0) & line).any()
    assert (kept[..., 3] > 0).sum() > 100


@pytest.mark.parametrize("bad", [
    [{"kind": "cylinder", "radius": 5, "height": None}], [{"kind": "cup", "radius": "big", "height": 4}], [{"kind": "disc", "radius": 5, "thickness": 2, "pos": 3}],
    ["cup"], [{"kind": "cup", "radius": 9, "height": 9, "wall": "x"}], [{"kind": "cylinder", "radius": None, "height": 4}],
    [{"kind": "sphere", "radius": 5, "colors": 3}]])
def test_wrong_shaped_solids_are_value_errors(bad):
    with pytest.raises(ValueError):
        S.parse_solids(bad, Camera.parse("iso"))


@pytest.mark.parametrize("bad", [
    {"type": "line", "box": [0, 0, 5, 5]}, "line", {"type": "planks", "n": 0, "fills": ["#FFFFFF"]}, {"type": "rect"},
    {"type": "ellipse", "center": [1, 1]}, {"type": "point", "at": 5}, {"type": "line", "from": [0, 0], "to": "x"}, {"type": "planks", "n": "many"}])
def test_wrong_shaped_marks_are_value_errors_naming_the_mark(bad):
    cam, sol, org, _ = draw([{"kind": "cylinder", "radius": 16, "height": 30}], "iso")
    with pytest.raises(ValueError, match="mark 1"):
        S.marks_on_face(cam, sol[0].to_json(), "side", [{"type": "point", "at": [3, 3]}, bad], SHAPE, org)


def test_a_returned_solid_renders_the_same_as_the_one_it_came_from():
    cam, sol, org, res = draw([{"kind": "cylinder", "name": "a", "radius": 10.3, "height": 20}, {"kind": "cup", "name": "c", "radius": 12, "radius_top": 13, "height": 22, "wall": 2, "pos": [21, 0, 5]}], "25,35", shape=(120, 120))
    again = S.parse_solids([s.to_json() for s in sol], cam)
    res2 = S.render(cam, again, (120, 120), org)
    assert (res2["owner"] == res["owner"]).all() and (res2["face"] == res["face"]).all()


def test_the_nearer_solid_wins_wherever_the_solids_sit():
    """Depth is compared in world units, so offsets (a high or far position) must not tip the order."""
    cam = Camera.parse("iso")
    rng = np.random.default_rng(1)
    for _ in range(40):
        specs = [{"kind": "cylinder", "name": n, "radius": float(rng.integers(5, 12)), "height": float(rng.integers(8, 25)), "pos": [float(v) for v in rng.integers(0, 30, 3)]} for n in "ab"]
        sol = S.parse_solids(specs, cam)
        if any(x.rests_on for x in sol):   # a solid resting on another wins its shared border on purpose (see _touch_stacks)
            continue
        org = S.auto_origin(sol, (150, 150))
        for s in sol:
            s.place(org)
        owner = S.trace(cam, sol, (150, 150), org)[0]
        alone = []
        for s in sol:
            alone.append(S.trace(cam, [s], (150, 150), org)[2])
        clear = np.abs(alone[0] - alone[1]) > 1e-5
        assert (owner[clear] == np.where(alone[0] > alone[1], 0, 1)[clear]).all(), specs


def test_a_curved_face_does_not_show_marks_from_its_far_side():
    cam, sol, org, _ = draw([{"kind": "cylinder", "radius": 12, "height": 20}], "iso")
    spec = sol[0].to_json()
    half, full = math.pi * 12, 2 * math.pi * 12
    line = lambda u1: [{"type": "line", "from": [0, 8], "to": [u1, 8], "color": "#FF0000"}]
    near = S.marks_on_face(cam, spec, "side", line(half), SHAPE, org)[0]
    around = S.marks_on_face(cam, spec, "side", line(full), SHAPE, org)[0]   # the second half of the walk is behind the cylinder
    n, a = near[..., 3] > 0, around[..., 3] > 0
    assert n.sum() > 20 and (a ^ n).sum() <= 4   # only a few pixels at the silhouette may differ


@pytest.mark.parametrize("cam", ["iso", "35,45", "35,40", "30,35", "25,35", "20,30", "12,70", "50,20"])
def test_the_drawn_camera_has_even_slopes_close_to_the_asked_one(cam):
    c = Camera.parse(cam)
    n = S.nice_camera(c)
    assert S.nice_camera(n).slopes == pytest.approx(n.slopes)              # idempotent
    for asked, drawn in zip(c.slopes, n.slopes):
        assert abs(drawn / asked - 1) < 0.15
        k = 1 / drawn if drawn < 1 else drawn                              # px across per px of rise: a whole or half number, or 4/3, 3/2, 5/3
        assert any(abs(k - v) < 1e-9 for v in S._NICE)
    if cam == "iso":
        assert n == c


@pytest.mark.parametrize("cam", ["iso", "35,45", "35,40", "30,35", "25,35", "20,30"])
@pytest.mark.parametrize("outline", [False, True])
@pytest.mark.parametrize("spec", [{"kind": "disc", "radius": 6, "thickness": 2}, {"kind": "disc", "radius": 20, "thickness": 4},
                                  {"kind": "cylinder", "radius": 12, "height": 20}, {"kind": "cylinder", "radius": 9.5, "height": 17},
                                  {"kind": "sphere", "radius": 5}, {"kind": "sphere", "radius": 11}, {"kind": "sphere", "radius": 19}])
def test_round_block_outs_have_no_fix_findings_in_any_camera(cam, outline, spec):
    from aseprite_mcp.pixelart import hygiene
    _, _, _, res = draw([spec], cam, outline, shape=(120, 140))
    rep = hygiene.report(res["images"][0])
    assert rep["fix"] == 0, rep["counts"]


def _round_specs(r):
    return [{"kind": "cylinder", "radius": r, "height": r + 4}, {"kind": "frustum", "radius": r, "radius_top": max(2, r * 0.6), "height": r + 2},
            {"kind": "cup", "radius": r, "radius_top": r + 2, "height": r + 4, "wall": 1.5 if r < 9 else 2},
            {"kind": "disc", "radius": r, "thickness": 2 if r < 9 else 3}, {"kind": "sphere", "radius": r}]


@pytest.mark.parametrize("cam", ["iso", "35,45"])
@pytest.mark.parametrize("r", range(4, 15))
def test_every_kept_kind_has_no_definite_fault_in_the_strict_check(cam, r):
    from aseprite_mcp.pixelart import hygiene
    for spec in _round_specs(r):
        _, _, _, res = draw([spec], cam, shape=(120, 140))
        fixes = [f for f in hygiene.report(res["images"][0])["findings"] if f["class"] == "fix"]
        assert not fixes, (spec, cam, fixes)


# measured: a frustum that widens upward (radius 0.6 r at the base, r at the top, height r + 2) has one jaggy `fix` on its straight wall
# (a run of 3 in a 2-run line) at these sizes; every other size of it, and every other kind, is clean. The test pins the table both ways.
WIDENING_FRUSTUM_FAULTS = {("iso", 10), ("iso", 12), ("iso", 13), ("35,45", 10)}


@pytest.mark.parametrize("cam", ["iso", "35,45"])
@pytest.mark.parametrize("r", range(4, 15))
def test_a_frustum_widening_upward_has_the_measured_faults_and_no_others(cam, r):
    from aseprite_mcp.pixelart import hygiene
    _, _, _, res = draw([{"kind": "frustum", "radius": max(2, r * 0.6), "radius_top": r, "height": r + 2}], cam, shape=(120, 140))
    fixes = [f for f in hygiene.report(res["images"][0])["findings"] if f["class"] == "fix"]
    assert len(fixes) == (1 if (cam, r) in WIDENING_FRUSTUM_FAULTS else 0), fixes


CUPS = [{"kind": "cup", "radius": r, "radius_top": rt, "height": h, "wall": w}
        for r, rt, h, w in ((4, 7.5, 12, 1.5), (5, 8.5, 12, 1), (6, 9, 12, 1.5), (9, 12, 16, 2), (12, 15, 22, 2))]
FRUSTA = [{"kind": "frustum", "radius": r, "radius_top": rt, "height": h} for r, rt, h in ((6, 3, 10), (8, 3, 9), (12, 16, 24), (18, 6, 15), (9, 14, 12))]


@pytest.mark.parametrize("cam", ["iso", "35,45", "35,40", "30,35", "25,35", "20,30"])
@pytest.mark.parametrize("spec", CUPS + FRUSTA)
def test_cups_and_frusta_are_mirror_symmetric_in_every_camera(cam, spec):
    _, _, _, res = draw([spec], cam, shape=(120, 140))
    ys, xs = np.nonzero(res["images"][0][..., 3] > 0)
    m = (res["images"][0][..., 3] > 0)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    assert (m == m[:, ::-1]).all()


@pytest.mark.parametrize("cam", ["iso", "35,45", "35,40", "25,35", "20,30"])
@pytest.mark.parametrize("spec", CUPS)
def test_cups_have_no_fix_findings(cam, spec):
    from aseprite_mcp.pixelart import hygiene
    for outline in (False, True):
        _, _, _, res = draw([spec], cam, outline, shape=(120, 140))
        assert hygiene.report(res["images"][0])["fix"] == 0


@pytest.mark.parametrize("cam", ["35,45", "35,40", "25,35", "20,30"])
@pytest.mark.parametrize("radius", [3, 4, 5.5, 9, 12.5])
def test_a_circle_is_round_of_width_times_the_asked_cameras_height_per_width_high(cam, radius):
    # the drawn camera has evened slopes (35,45 draws at 36.9 degrees); the circles still follow the camera that was asked for
    _, _, _, res = draw([{"kind": "disc", "radius": radius, "thickness": 1}], cam, shape=(100, 100))
    top = res["face"] == res["faces"].index((0, "top"))
    ys, xs = np.nonzero(top)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert abs(h - w * Camera.parse(cam).flat) <= 0.5 + 1e-9


# ------------------------------------------------------------------ fix round: elevation 0 and 90, free-mode roots, mixed scenes, stacks, rims

ALL_KINDS = [{"kind": "sphere", "radius": 5}, {"kind": "disc", "radius": 6, "thickness": 2}, {"kind": "cylinder", "radius": 6, "height": 12},
             {"kind": "frustum", "radius": 8, "radius_top": 4, "height": 10}, {"kind": "cup", "radius": 6, "radius_top": 9, "height": 12, "wall": 1.5}]


@pytest.mark.parametrize("cam", ["0,45", "90,45", "0,0", "90,0", "0,90"])
@pytest.mark.parametrize("spec", ALL_KINDS, ids=lambda s: s["kind"])
def test_every_kind_renders_from_the_side_and_from_above(cam, spec):
    # elevation 0 divided by zero in the round-solid wall construction
    _, _, _, res = draw([spec], cam, True, shape=(100, 110))
    assert (res["owner"] >= 0).sum() > 10


def test_a_ball_in_a_cup_shows_through_the_rim():
    # the cup's inner face took the near wall above the rim instead of the far wall: the ball vanished
    cup = {"kind": "cup", "radius": 10, "radius_top": 12, "height": 14, "wall": 1.5}
    ball = {"kind": "sphere", "radius": 5, "pos": [0, 0, 10]}
    _, _, _, res = draw([cup, ball], "iso", shape=(100, 110), origin=(55, 70))
    assert (res["owner"] == 1).sum() > 20
    ys, xs = np.nonzero(res["owner"] == 1)
    assert res["depth"][ys, xs].min() > -30   # in front of the far wall, not behind everything


def test_a_flat_cone_uses_the_cone_nappe_in_front_not_the_mirror_one():
    spec = {"kind": "frustum", "radius": 20, "radius_top": 8, "height": 8}
    cam, sol, org, res = draw([spec], "35,45", shape=(90, 90))
    r, u, d = S.basis(sol[0].cam)
    bound = max(float(p @ d) for p in sol[0].hull_points())
    assert res["depth"][res["owner"] >= 0].max() <= bound + 1e-6


@pytest.mark.parametrize("cam", ["iso", "35,45", "35,40", "30,35", "25,35", "20,30"])
@pytest.mark.parametrize("n,r", [(3, 6), (5, 4)])
def test_stacked_coins_touch_and_each_shows_a_side_band(cam, n, r):
    from aseprite_mcp.pixelart import hygiene
    spec = [{"kind": "disc", "radius": r, "thickness": 2, "pos": [0, 0, 2 * k]} for k in range(n)]
    _, _, _, res = draw(spec, cam, True, shape=(100, 100))
    ys, xs = np.nonzero(res["owner"] >= 0)
    cx = (xs.min() + xs.max()) // 2
    col = res["owner"][:, cx]
    assert all((col == k).sum() >= 1 for k in range(n)), col[col >= 0]   # no coin is eaten whole by the lines
    ln = res["outline"]
    two = ln[:-1, :-1] & ln[1:, :-1] & ln[:-1, 1:] & ln[1:, 1:]
    assert not two.any(), "a 2x2 block of outline"
    assert hygiene.report(res["images"][0])["counts"].get("double_outline", {}).get("fix", 0) == 0


@pytest.mark.parametrize("cam", ["35,45", "35,40", "25,35", "20,30"])
@pytest.mark.parametrize("R,Rt,h,w", [(6, 9, 12, 1.5), (10, 13, 15, 2), (14, 18, 20, 2), (22, 26, 28, 3)])
def test_a_cup_rim_is_as_wide_as_its_wall_and_even_front_and_back(cam, R, Rt, h, w):
    _, _, _, res = draw([{"kind": "cup", "radius": R, "radius_top": Rt, "height": h, "wall": w}], cam, shape=(150, 170))
    top = np.isin(res["face"], [i for i, (_, n) in enumerate(res["faces"]) if n == "top"])
    ys, xs = np.nonzero(top)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    side = lambda v: [len(list(g)) for k, g in __import__("itertools").groupby(v) if k]
    col, row = side(top[:, cx]), side(top[cy])
    assert col[0] == col[-1] >= 1 and row[0] == row[-1]
    assert row[0] == int(w + 0.5)   # the wall rounded to whole px (was wall + 1: the inner line added to the ring)


CAMS6 = ["iso", "35,45", "35,40", "30,35", "25,35", "20,30", "33,45"]


@pytest.mark.parametrize("cam", CAMS6)
@pytest.mark.parametrize("outline", [False, True])
@pytest.mark.parametrize("n,r,t", [(3, 6, 2), (4, 5, 2), (3, 7, 3)])
def test_no_coin_shows_its_top_through_the_coin_resting_on_it(cam, outline, n, r, t):
    # a pixel just outside the true circle took the top plane continued past its edge, nearer than the coin above's side: bright flecks
    spec = [{"kind": "disc", "radius": r, "thickness": t, "pos": [0, 0, t * k]} for k in range(n)]
    _, _, _, res = draw(spec, cam, outline, shape=(120, 120))
    for k in range(n - 1):
        top = res["faces"].index((k, "top"))
        assert not ((res["owner"] == k) & (res["face"] == top)).any(), (k, cam)


@pytest.mark.parametrize("cam", CAMS6)
@pytest.mark.parametrize("rd", [21.5, 26.5])
def test_a_lid_on_a_cup_hides_the_cups_inner_wall(cam, rd):
    # the inner face took the root above the rim (nearest the viewer) and showed through the disc as a dark arc
    spec = [{"kind": "cup", "radius": 16, "radius_top": 21, "height": 11, "wall": 3}, {"kind": "disc", "radius": rd, "thickness": 2, "pos": [0, 0, 11]}]
    _, _, _, res = draw(spec, cam, False, shape=(160, 180))
    own = res["owner"]
    for x in range(own.shape[1]):
        col = own[:, x]
        for y in np.nonzero(col == 0)[0]:
            assert not ((col[:y] == 1).any() and (col[y + 1:] == 1).any()), (cam, x, y)


def test_a_gap_an_inset_and_a_jitter_in_a_stack_keep_their_place():
    c = Camera.parse("iso")
    jar = {"kind": "cylinder", "radius": 8, "height": 18}
    lid = S.parse_solids([jar, {"kind": "disc", "radius": 8, "thickness": 3, "pos": [0, 0, 23]}], c)   # a lid floating 5 above the jar
    assert lid[1].pos[2] == 23
    band = S.parse_solids([{"kind": "cylinder", "radius": 8, "height": 30}, {"kind": "disc", "radius": 8, "thickness": 2, "pos": [0, 0, 22]}], c)
    assert band[1].pos[2] == 22
    near = S.parse_solids([jar, {"kind": "disc", "radius": 8, "thickness": 3, "pos": [0, 0, 18.4]}], c)   # within 1 px: onto the drawn top
    assert near[1].pos[2] == pytest.approx(near[0].pos[2] + near[0].dims[2])
    jit = S.parse_solids([{"kind": "disc", "radius": 6, "thickness": 2, "pos": [(k % 2) * 1.5, 0, 2 * k]} for k in range(3)], c)
    assert [s.pos[0] for s in jit] == [0, 1.5, 0] and jit[1].rests_on == [0] and jit[2].rests_on == [1]


@pytest.mark.parametrize("cam", CAMS6)
@pytest.mark.parametrize("back", [{"kind": "cylinder", "radius": 12, "height": 40, "pos": [0, 22, 0]}, {"kind": "sphere", "radius": 18, "pos": [0, 22, 18]}])
@pytest.mark.parametrize("outline", [False, True])
def test_a_solid_behind_a_frustum_has_no_pinhole(cam, back, outline):
    front = {"kind": "frustum", "radius": 12, "radius_top": 18, "height": 17, "pos": [0, 0, 20]}
    _, _, _, res = draw([back, front], cam, outline, shape=(170, 180))
    solid = np.pad(res["owner"] >= 0, 1)
    enclosed = ~solid[1:-1, 1:-1] & solid[:-2, 1:-1] & solid[2:, 1:-1] & solid[1:-1, :-2] & solid[1:-1, 2:]
    assert not enclosed.any(), np.argwhere(enclosed)


@pytest.mark.parametrize("cam", ["iso", "25,35", "20,30", "35,45"])
@pytest.mark.parametrize("spec", [{"kind": "disc", "radius": 13, "thickness": 3}, {"kind": "cylinder", "radius": 11, "height": 19}])
def test_a_rect_over_a_whole_round_side_marks_every_visible_pixel_of_it(cam, spec):
    # the face's lowest row (its pixel centres lie just past v = 0) was left unmarked: 18 of 78 pixels of a disc side
    c = Camera.parse(cam)
    sol = S.parse_solids([dict(spec)], c)
    org = S.auto_origin(sol, (150, 170))
    res = S.render(c, sol, (150, 170), org, "top-left", False)
    u0, u1, v0, v1 = sol[0].extent("side")
    out, _ = S.marks_on_face(c, dict(spec), "side", [{"type": "rect", "box": [u0, v0, u1, v1], "fill": True, "color": "#FF0000"}], (150, 170), org, ())
    vis = (res["owner"] == 0) & (res["face"] == res["faces"].index((0, "side")))
    assert ((out[..., 3] > 0) == vis).all(), int((vis & (out[..., 3] == 0)).sum())


def test_a_cup_needs_a_wall():
    for spec in ({"kind": "cup", "radius": 8, "radius_top": 9, "height": 12}, {"kind": "cup", "radius": 8, "height": 12, "wall": 0}):
        with pytest.raises(ValueError, match="needs wall > 0"):
            S.parse_solids([spec], Camera.parse("iso"))


def test_colors_takes_only_the_faces_of_the_solid():
    cam = Camera.parse("iso")
    S.parse_solids([{"kind": "cup", "radius": 8, "height": 12, "wall": 1, "colors": {"side": "#336699", "inner": "#222222", "floor": "#444444"}}], cam)
    with pytest.raises(ValueError, match=r"no face 'front'.*side, top, bottom, inner, floor"):
        S.parse_solids([{"kind": "cup", "radius": 8, "height": 12, "wall": 1, "colors": {"front": "#336699"}}], cam)
    with pytest.raises(ValueError, match="no face 'side'.*surface"):
        S.parse_solids([{"kind": "sphere", "radius": 6, "colors": {"side": "#336699"}}], cam)


def test_a_yaw_changes_nothing_on_a_round_solid():
    # round solids are symmetric about their axis: the key is not a parameter any more, so it can neither turn snapping off nor change a pixel
    coins = [{"kind": "disc", "name": f"c{k}", "radius": 7, "thickness": 2, "pos": [0, 0, 2 * k]} for k in range(3)]
    a = draw(coins, "35,45", shape=(100, 100))
    b = draw([dict(c, yaw=30) for c in coins], "35,45", shape=(100, 100))
    assert (a[3]["owner"] == b[3]["owner"]).all() and (a[3]["face"] == b[3]["face"]).all()
    assert [s.pos[2] for s in b[1]] == [s.pos[2] for s in a[1]] and b[1][1].rests_on == [0] and b[1][2].rests_on == [1]


@pytest.mark.parametrize("cam", ["iso", "35,45", "25,35"])
@pytest.mark.parametrize("outline", [False, True])
def test_a_stack_drawn_again_from_the_returned_json_is_the_same_picture(cam, outline):
    # the JSON block_out returns has snap false: the stack's "upper coin wins its border" rule must survive the round trip
    coins = [{"kind": "disc", "name": f"c{k}", "radius": 7, "thickness": 2, "pos": [(k % 2) * 1.5, 0, 2 * k]} for k in range(3)]
    c, sol, org, res = draw(coins, cam, outline, shape=(100, 100))
    again = S.parse_solids([s.to_json() for s in sol], c)
    assert [s.rests_on for s in again] == [s.rests_on for s in sol] == [[], [0], [1]]
    res2 = S.render(c, again, (100, 100), org, "top-left", outline)
    assert (res2["owner"] == res["owner"]).all() and (res2["face"] == res["face"]).all()
    assert all((a == b).all() for a, b in zip(res2["images"], res["images"]))


@pytest.mark.parametrize("thickness", [0.5, 1, 1.5, 2])
def test_every_coin_of_a_thin_stack_stays_visible(thickness):
    """A coin rests on the nearest one below it, not on the one below that (their asked heights are within 1 px of each other)."""
    _, sol, _, res = draw([{"kind": "disc", "name": f"c{i}", "radius": 6, "thickness": thickness, "pos": [0, 0, i * thickness]} for i in range(6)])
    z = [s.pos[2] for s in sol]
    assert all(b - a > 0.5 for a, b in zip(z, z[1:])), z
    assert all((im[..., 3] > 0).any() for im in res["images"])
