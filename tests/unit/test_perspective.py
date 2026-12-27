import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from aseprite_mcp.pixelart import perspective as P
from aseprite_mcp.pixelart.camera import Camera

CAMERAS = [(30, 45), (20, 30), (40, 60), (25, 35), (45, 45), (35, 55)]


def box(cam, w=60, d=44, h=40, pad=6):
    """A plain box in a camera: three flat tones, no outline."""
    pts = lambda *c: [cam.project(*q) for q in c]
    top = pts((0, 0, h), (w, 0, h), (w, d, h), (0, d, h))
    fx = pts((0, 0, 0), (0, d, 0), (0, d, h), (0, 0, h))
    fy = pts((0, 0, 0), (w, 0, 0), (w, 0, h), (0, 0, h))
    allp = np.array(top + fx + fy)
    mn, mx = allp.min(0), allp.max(0)
    im = Image.new("RGBA", (int(mx[0] - mn[0]) + 2 * pad + 1, int(mx[1] - mn[1]) + 2 * pad + 1), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    for poly, tone in ((fx, (100, 70, 40)), (fy, (150, 110, 60)), (top, (200, 160, 90))):
        dr.polygon([(x - mn[0] + pad, y - mn[1] + pad) for x, y in poly], fill=tone + (255,))
    return np.array(im)


@pytest.mark.parametrize("elevation,yaw", CAMERAS)
def test_box_camera_is_recovered_within_two_degrees(elevation, yaw):
    res = P.recognize(box(Camera(elevation, yaw)))
    cam = res["camera"]
    assert cam and abs(cam["elevation"] - elevation) <= 2 and abs(cam["yaw"] - yaw) <= 2
    assert res["parallel"] and res["confidence"] >= 0.5
    assert Camera.parse(cam["string"]).yaw == pytest.approx(cam["yaw"], abs=0.1)


def test_converging_edges_report_a_vanishing_point_and_no_camera():
    im = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    vx, vy = -80, 35
    for i, (y0, y1) in enumerate(zip((50, 65, 80, 95), (65, 80, 95, 110))):
        d.polygon([(0, vy + (y0 - vy) * 80 / 199), (119, y0), (119, y1), (0, vy + (y1 - vy) * 80 / 199)],
                  fill=((200, 160, 90, 255), (100, 70, 40, 255))[i % 2])
    res = P.recognize(np.array(im))
    conv = res["families"]["left"].get("converging")
    assert conv and not res["parallel"] and res["camera"] is None
    assert conv["vanishing_point"][0] == pytest.approx(vx, abs=25) and conv["vanishing_point"][1] == pytest.approx(vy, abs=12)


def test_no_evidence_is_said_not_guessed():
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (60, 60, 4)).astype(np.uint8)
    noise[..., 3] = 255
    yy, xx = np.mgrid[:50, :50]
    disc = np.zeros((50, 50, 4), np.uint8)
    disc[(xx - 25) ** 2 + (yy - 25) ** 2 < 18 ** 2] = (200, 100, 50, 255)
    for img in (noise, disc, np.zeros((30, 30, 4), np.uint8)):
        res = P.recognize(img)
        assert res["camera"] is None and "not enough evidence" in res["verdict"]


def coin(width, elevation):
    h = width * math.sin(math.radians(elevation))
    im = Image.new("RGBA", (width + 10, int(h) + 14), (0, 0, 0, 0))
    cx, cy = (width + 10) / 2 - .5, (int(h) + 14) / 2 - .5
    ImageDraw.Draw(im).ellipse([cx - width / 2, cy - h / 2, cx + width / 2, cy + h / 2], fill=(230, 190, 60, 255), outline=(60, 30, 20, 255))
    return np.array(im)


@pytest.mark.parametrize("width,elevation", [(24, 30), (32, 40), (16, 35), (40, 30)])
def test_a_flat_coin_gives_the_elevation(width, elevation):
    res = P.recognize(coin(width, elevation))
    assert len(res["ellipses"]) == 1 and res["ellipses"][0]["elevation"] == pytest.approx(elevation, abs=3)
    assert res["elevation_from_round_things"] == pytest.approx(elevation, abs=3)
    assert res["camera"] is None  # one round thing alone is not a camera


def test_one_family_plus_a_coin_gives_a_camera_and_one_family_alone_does_not():
    im = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
    ImageDraw.Draw(im).polygon([(5, 50), (65, 20), (65, 35), (5, 65)], fill=(150, 110, 60, 255))  # right-receding at 0.5 and verticals
    alone = P.recognize(np.array(im))
    assert alone["camera"] is None and "not enough evidence" in alone["verdict"]
    both = np.array(im)
    c = coin(24, 30)
    both[10:10 + c.shape[0], 80:80 + c.shape[1]] = np.where(c[..., 3:] > 0, c, both[10:10 + c.shape[0], 80:80 + c.shape[1]])
    res = P.recognize(both)
    assert res["camera"] and res["camera"]["elevation"] == pytest.approx(30, abs=3) and res["camera"]["yaw"] == pytest.approx(45, abs=4)


def arch(width, height, ry):
    im = Image.new("RGBA", (width + 10, height + 10), (0, 0, 0, 0))
    ImageDraw.Draw(im).pieslice([5, 5, width + 5, 5 + 2 * ry], 180, 360, fill=(200, 100, 50, 255), outline=(60, 30, 20, 255))
    return np.array(im)


def test_an_arch_is_not_a_straight_edge():
    assert [e for e in P.find_edges(arch(90, 70, 65)) if e["kind"] in ("left", "right")] == []


@pytest.mark.parametrize("width,height,ry", [(120, 60, 55), (80, 50, 50), (60, 40, 40), (140, 80, 75)])
def test_arch_pieces_do_not_pose_as_edges_of_a_camera(width, height, ry):
    """Where a piece of an arch is the only one left it may still look straight, but never in the slope range of a camera's edges."""
    assert [e for e in P.find_edges(arch(width, height, ry)) if e["kind"] in ("left", "right") and abs(e["angle"]) < 55] == []


def test_check_passes_on_a_box_of_its_camera_and_lists_a_wrong_slope():
    cam = Camera(30, 45)
    img = box(cam)
    assert P.check(img, "30,45")["pass"] and P.check(img, cam)["misses"] == []
    h, w = img.shape[:2]
    bad = img.copy()
    pil = Image.fromarray(bad)
    # a plank line on the right-receding front face drawn at 0.3 instead of 0.5
    x0, y0 = int(w * 0.45), int(h * 0.62)
    ImageDraw.Draw(pil).line([(x0, y0), (x0 + 30, y0 - 9)], fill=(20, 10, 10, 255))
    res = P.check(np.array(pil), cam)
    assert not res["pass"]
    miss = res["misses"][0]
    assert miss["family"] == "right" and miss["slope"] == pytest.approx(0.3, abs=0.05) and miss["expected_slope"] == pytest.approx(0.5, abs=0.01)
    assert miss["drift_px"] > 3 and miss["length"] > 25 and miss["rotated"] == "flatter"
    assert P.check(np.array(pil), cam, tolerance=20)["pass"]


def test_check_does_not_judge_verticals_or_unrelated_diagonals():
    img = np.zeros((60, 60, 4), np.uint8)
    img[5:55, 20:40] = (200, 100, 50, 255)               # verticals and horizontals only
    assert P.check(img, "iso")["edges_checked"] == 0
    steep = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    ImageDraw.Draw(steep).polygon([(5, 55), (15, 55), (45, 5), (35, 5)], fill=(200, 100, 50, 255))  # about 59 degrees
    assert P.check(np.array(steep), "iso")["misses"] == []


def test_region_and_shift():
    assert P.parse_region("", (50, 80, 4)) == (0, 0, 80, 50)
    assert P.parse_region("10,5,200,200", (50, 80, 4)) == (10, 5, 80, 50)
    for bad in ("1,2,3", "a,b,c,d", "100,100,5,5"):
        with pytest.raises(ValueError):
            P.parse_region(bad, (50, 80, 4))
    res = P.recognize(box(Camera(30, 45)))
    res.pop("_edges")
    e0 = res["families"]["right"]["evidence"][0]["from"][:]
    P.shift_result(res, 10, 20)
    assert res["families"]["right"]["evidence"][0]["from"] == [e0[0] + 10, e0[1] + 20]


def test_guides_have_equal_runs_and_touch_nothing_else():
    img = np.zeros((60, 100, 4), np.uint8)
    img[5, 30] = (1, 2, 3, 255)                           # an existing pixel is never overwritten
    n = P.draw_guides(img, "iso", points=[(10, 40)])["pixels"]
    assert n > 150 and tuple(img[5, 30]) == (1, 2, 3, 255)
    right = np.all(img == P.GUIDE_COLORS["right"], axis=-1)
    ys, xs = np.nonzero(right)
    keep = xs > 12                                        # the crossing with the other guides at the point itself is overpainted
    ys, xs = ys[keep], xs[keep]
    order = np.argsort(xs)
    ys, xs = ys[order], xs[order]
    assert np.all(np.abs(ys - (40 - 0.5 * (xs - 10))) <= 0.5)
    runs = np.diff(np.flatnonzero(np.diff(ys) != 0))
    assert set(runs.tolist()) == {2}                      # exact 2:1 steps
    assert np.all(np.all(img == P.GUIDE_COLORS["vertical"], axis=-1)[:, 10] | (img[:, 10, 3] == 0) | (np.arange(60) == 40))


def test_box_cage_and_ellipse_guides():
    img = np.zeros((120, 120, 4), np.uint8)
    cam = Camera(30, 45)
    P.draw_guides(img, cam, box={"x": 60, "y": 100, "width": 40, "depth": 20, "height": 30}, ellipses=[[60, 20, 40]])
    cage = np.all(img == P.GUIDE_COLORS["box"], axis=-1)
    corner = cam.project(40, 20, 30)
    assert cage[round(100 + corner[1]), round(60 + corner[0])]            # far top corner
    assert cage[100, 60] and cage.sum() > 100
    ell = np.all(img == P.GUIDE_COLORS["ellipse"], axis=-1)
    ys, xs = np.nonzero(ell)
    assert xs.max() - xs.min() + 1 == 41 and ys.max() - ys.min() + 1 == 21   # height = width * sin(30 deg)
    with pytest.raises(ValueError):
        P.draw_guides(img, "10,200")


# ---- audit round 1: each of these failed before the fix

def test_a_check_that_judged_nothing_does_not_pass():
    assert P.check(np.zeros((30, 30, 4), np.uint8), "iso")["pass"] is False
    img = box(Camera(12, 45))                                  # slopes 0.2: 14.9 degrees from iso
    assert P.check(img, "iso", window=10)["pass"] is False and "nothing was judged" in P.check(img, "iso", window=10)["verdict"]
    assert P.check(img, "0,45")["pass"] is False               # a level camera has no receding families
    res = P.check(img, "iso")                                  # the default window reaches these edges: they are misses, not silently fine
    assert not res["pass"] and len(res["misses"]) >= 3 and all(m["rotated"] == "flatter" for m in res["misses"])
    far = P.check(box(Camera(12, 45)), "45,45")                # 35 degrees off: listed apart, not judged, not passed
    assert far["pass"] is False and far["outside_window"]["count"] >= 3 and far["edges_checked"] == 0 and far["_outside"]


def test_slopes_no_camera_can_make_are_not_a_camera():
    gem = Image.new("RGBA", (70, 100), (0, 0, 0, 0))
    ImageDraw.Draw(gem).polygon([(30, 4), (60, 49), (30, 94), (0, 49)], fill=(90, 160, 220, 255))   # slopes 1.5 on both sides
    res = P.recognize(np.array(gem))
    assert res["camera"] is None and res["confidence"] == 0.0 and "more than 1" in res["verdict"]


def test_two_point_perspective_with_the_horizon_inside_is_not_a_parallel_camera():
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon([(5, 30), (50, 10), (50, 90), (5, 70)], fill=(100, 70, 40, 255))      # left face: top rises right, bottom falls right
    d.polygon([(50, 10), (95, 30), (95, 70), (50, 90)], fill=(160, 120, 70, 255))
    res = P.recognize(np.array(im))
    assert not res["parallel"] and res["camera"] is None and len(res["converging_faces"]["vanishing_points"]) >= 2
    assert P.recognize(box(Camera(30, 45)))["parallel"]


@pytest.mark.parametrize("width,height,ry", [(100, 30, 30), (120, 60, 55), (60, 40, 40)])
@pytest.mark.parametrize("camera", ["iso", "35,70", "30,75", "20,30", "45,45"])
def test_an_arch_is_never_a_miss_whatever_the_camera(width, height, ry, camera):
    assert P.check(arch(width, height, ry), camera)["misses"] == []


def test_a_highlight_blob_alone_does_not_set_the_elevation():
    im = np.zeros((40, 60, 4), np.uint8)
    im[10:30, 10:50] = (150, 110, 60, 255)
    yy, xx = np.mgrid[:40, :60]
    im[((xx - 30) / 5.0) ** 2 + ((yy - 20) / 4.0) ** 2 <= 1] = (240, 230, 200, 255)   # a pale oval patch: a highlight, no outline
    res = P.recognize(im)
    assert res["elevation_from_round_things"] is None and all(not e["used"] for e in res["ellipses"])
    c = P.recognize(coin(24, 30))
    assert c["ellipses"][0]["used"] and c["ellipses"][0]["source"] in ("silhouette", "dark outline")


def _strips(gap, tones):
    """Two bands whose top edges lie on one line of slope -0.5, side by side after `gap` px, in the given tones."""
    im = Image.new("RGBA", (130, 70), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, tone in enumerate(tones):
        x0 = 5 + i * (50 + gap)
        d.polygon([(x0, 50 - 0.5 * (x0 - 5)), (x0 + 49, 50 - 0.5 * (x0 + 49 - 5)), (x0 + 49, 65), (x0, 65)], fill=tone + (255,))
    return np.array(im)


@pytest.mark.parametrize("gap", [0, 3])
def test_a_run_ends_where_the_tone_beside_it_changes(gap):
    edges = [e for e in P.find_edges(_strips(gap, [(200, 120, 60), (60, 120, 200)])) if e["kind"] == "right"]
    assert edges and max(e["length"] for e in edges) < 60          # two pieces of about 55, never one bridged line of 100+


def test_a_line_of_one_tone_is_not_cut_by_shading_noise():
    tones = [(200, 120, 60), (204, 122, 60)]                          # a barely different shade: the same edge
    assert max(e["length"] for e in P.find_edges(_strips(0, tones)) if e["kind"] == "right") > 100
