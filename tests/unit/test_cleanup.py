import numpy as np
from PIL import Image

from aseprite_mcp.pixelart import cleanup as CL
from aseprite_mcp.pixelart import lint as L
from helpers import img
from test_style import DARK, _disc


def _messy(base: np.ndarray, factor: float, seed=0) -> np.ndarray:
    """Upscale by a non-integer factor with bilinear blur, then add noise."""
    h, w = base.shape[:2]
    im = Image.fromarray(base, "RGBA").resize((round(w * factor), round(h * factor)), Image.BILINEAR)
    a = np.array(im).astype(np.int16)
    rng = np.random.default_rng(seed)
    a[..., :3] += rng.integers(-6, 7, a[..., :3].shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def test_estimate_grid_recovers_non_integer_scale():
    base = _disc(size=32, r=13, outline=DARK)
    grid = CL.estimate_grid(_messy(base, 3.3))
    assert abs(grid["scale_x"] - 3.3) < 0.1 and abs(grid["scale_y"] - 3.3) < 0.1


def test_native_art_keeps_its_grid():
    base = _disc(size=32, r=13, outline=DARK)
    assert CL.estimate_grid(base)["scale_x"] == 1.0


def test_cleanup_restores_messy_upscale():
    base = _disc(size=32, r=13, outline=DARK)
    out, log = CL.cleanup(_messy(base, 3.3))
    assert out.shape[:2] == base.shape[:2], log
    n_cols = len(np.unique(L._keys(out)))
    assert n_cols <= 8, log
    # Compare silhouettes and colour layout with the original.
    same_alpha = ((out[..., 3] > 0) == (base[..., 3] > 0)).mean()
    assert same_alpha > 0.95
    both = (out[..., 3] > 0) & (base[..., 3] > 0)
    close = np.abs(out[both, :3].astype(int) - base[both, :3].astype(int)).max(axis=1) < 40
    assert close.mean() > 0.85


def test_reduce_colors_merges_near_duplicates_first():
    a = np.zeros((4, 4, 4), np.uint8)
    a[:2] = (200, 80, 80, 255)
    a[2, :] = (201, 81, 80, 255)
    a[3, :] = (40, 40, 200, 255)
    out, merges = CL.reduce_colors(a)
    assert len(merges) == 1 and merges[0]["to"] == "#C85050"
    out, merges = CL.reduce_colors(a, target=1)
    assert len(np.unique(L._keys(out))) == 1


def test_binarize_alpha():
    a = np.zeros((2, 2, 4), np.uint8)
    a[0, 0] = (10, 10, 10, 200)
    a[0, 1] = (10, 10, 10, 60)
    out, n = CL.binarize_alpha(a)
    assert n == 2 and out[0, 0, 3] == 255 and out[0, 1, 3] == 0


def test_pixel_fixes():
    messy = img("""
..........
.#........
..........
..##......
...##.....
....##....
.....##...
""")
    out, log = CL.cleanup(messy, steps=("islands",))
    assert out[1, 1, 3] == 0                       # floating pixel removed
    assert {s["step"] for s in log["steps"]} == {"islands"}


def test_dithered_areas_are_left_alone():
    a = np.zeros((16, 16, 4), np.uint8)
    for y in range(16):
        for x in range(16):
            a[y, x] = (200, 80, 80, 255) if (x + y) % 2 else (190, 76, 76, 255)
    out, log = CL.cleanup(a, steps=("specks", "ragged", "corners", "jaggies", "thinning"), keep_details=False)
    assert CL.changed_pixels(a, out) == []


def test_default_leaves_inner_line_art_alone_thorough_runs_every_step():
    a = _disc(size=32, r=14, outline=DARK)
    a[19, 12:21] = DARK                            # a mouth line with a doubled corner
    a[20, 20] = DARK
    assert CL.changed_pixels(a, CL.cleanup(a)[0]) == []
    _, log = CL.cleanup(a, keep_details=False)
    assert {s["step"] for s in log["steps"]} == set(CL.THOROUGH_STEPS)
    assert not {"ragged", "banding"} & set(CL.THOROUGH_STEPS)   # proposal-only: apply_fixes offers them


def test_regular_pattern_is_not_mistaken_for_upscale():
    # A long 45-degree strip has a strong period but is native pixel art.
    a = np.zeros((60, 60, 4), np.uint8)
    for i in range(60):
        for t in range(6):
            x, y = i, 59 - i - t
            if 0 <= y < 60:
                a[y, x] = (220, 225, 235, 255) if t in (1, 2, 3, 4) else (10, 5, 15, 255)
    assert CL.estimate_grid(a)["scale_x"] == 1.0


# ----------------------------------------------------------- JSON log

def _noisy_sprite(seed=3):
    """A lined, shaded disc with scattered noise pixels and colour jitter."""
    a = _disc(size=48, r=20, outline=DARK)
    rng = np.random.default_rng(seed)
    inside = a[..., 3] > 0
    a[..., :3] = np.clip(a[..., :3].astype(int) + inside[..., None] * rng.integers(-3, 4, a[..., :3].shape), 0, 255)
    for _ in range(30):
        y, x = rng.integers(8, 40, 2)
        a[y, x] = (*rng.integers(0, 255, 3), 255)
    a[2, 2] = (10, 200, 10, 255)  # floating pixel
    return a


def test_cleanup_log_is_plain_json_in_both_modes():
    import json
    for sprite in (_noisy_sprite(), _noisy_sprite(7), _messy(_disc(size=32, r=13, outline=DARK), 3.3)):
        for keep_details in (True, False):
            _, log = CL.cleanup(sprite, keep_details=keep_details)
            assert json.loads(json.dumps(log))["steps"]


def test_plain_converts_numpy_values():
    out = CL._plain({"a": np.int64(3), "b": [(np.int32(1), np.float64(2.5))], "c": "x"})
    assert out == {"a": 3, "b": [[1, 2.5]], "c": "x"} and type(out["a"]) is int


# ---------------------------------------------------------- palette

def _noise_colours(n, seed=1):
    rng = np.random.default_rng(seed)
    a = np.zeros((120, 120, 4), np.uint8)
    a[10:110, 10:110] = (120, 80, 60, 255)
    a[..., :3] = np.clip(a[..., :3].astype(int) + rng.integers(-60, 61, a[..., :3].shape), 0, 255) * (a[..., 3:] > 0)
    return a


def test_reduce_colors_is_fast_with_thousands_of_colours():
    import time
    a = _noise_colours(4000)
    assert len(np.unique(L._keys(a))) > 4000
    for target in (None, 16):
        t = time.time()
        out, _ = CL.reduce_colors(a, target)
        assert time.time() - t < 2.0
    assert len(np.unique(L._keys(out)[L._keys(out) != -1])) == 16
    out, log = CL.cleanup(a, max_colors=-1)  # used to hang
    assert out.shape == a.shape


def test_reduce_colors_merges_only_rare_touching_noise():
    base = np.zeros((20, 20, 4), np.uint8)
    base[:, :10] = (200, 80, 80, 255)
    base[:, 10:] = (30, 120, 200, 255)
    near = base.copy()
    near[5, 3] = (201, 82, 80, 255)      # a rare speck of a near-identical colour, touching
    out, merges = CL.reduce_colors(near, min_delta=2.5)
    assert len(merges) == 1 and tuple(out[5, 3]) == (200, 80, 80, 255)
    # the same shade as a big region is a ramp step, not noise
    ramp = base.copy()
    ramp[:, 4:8] = (203, 84, 82, 255)
    out, merges = CL.reduce_colors(ramp, min_delta=2.5)
    assert merges == [] and (out == ramp).all()
    # near-identical but far away from each other: not intermixed
    apart = base.copy()
    apart[5, 3] = (201, 83, 81, 255)
    apart[15, 17] = (203, 85, 80, 255)
    out, merges = CL.reduce_colors(apart, min_delta=2.5)
    assert tuple(out[15, 17]) == (203, 85, 80, 255)


def test_reduce_colors_never_merges_two_big_dark_areas():
    a = np.zeros((20, 20, 4), np.uint8)
    a[:, :10] = (20, 10, 25, 255)        # outline-black area
    a[:, 10:] = (24, 14, 28, 255)        # shadow area, delta < 2
    a[0, 0] = (200, 200, 200, 255)
    out, merges = CL.reduce_colors(a, min_delta=3.0)
    assert merges == []
    assert (out == a).all()


def test_clean_art_keeps_its_palette_without_max_colors():
    a = np.zeros((40, 40, 4), np.uint8)
    cols = np.random.default_rng(4).integers(0, 256, (64, 3))  # 64 clearly different colours
    for i, c in enumerate(cols):
        a[(i // 8) * 5:(i // 8) * 5 + 5, (i % 8) * 5:(i % 8) * 5 + 5] = (*c, 255)
    k = L._keys(a)
    n = len(np.unique(k[k != -1]))
    out, log = CL.cleanup(a, steps=("palette",))
    k2 = L._keys(out)
    assert len(np.unique(k2[k2 != -1])) == n and (out == a).all()
    out, log = CL.cleanup(a, steps=("palette",), max_colors=8)  # a budget only when asked for
    k2 = L._keys(out)
    assert len(np.unique(k2[k2 != -1])) == 8


# ------------------------------------------------------------- grid

def _native_sprite():
    a = _disc(size=48, r=20, outline=DARK)
    a[14:20, 20:30] = (250, 240, 220, 255)
    a[30:34, 12:36] = (60, 40, 90, 255)
    return a


def _nearest(base, fx, fy=None):
    im = Image.fromarray(base, "RGBA")
    return np.array(im.resize((round(im.width * fx), round(im.height * (fy or fx))), Image.NEAREST))


def test_crisp_non_integer_upscale_is_recovered_exactly():
    base = _native_sprite()
    for f in (3.24, 3.89, 4.93):
        grid = CL.estimate_grid(_nearest(base, f))
        assert abs(grid["scale_x"] - f) < 0.03 and abs(grid["scale_y"] - f) < 0.03, (f, grid)
        out, log = CL.cleanup(_nearest(base, f), steps=("grid",))
        assert out.shape == base.shape and (out == np.where(base[..., 3:] > 0, base, 0)).all(), f


def test_cropped_integer_upscale_is_not_read_as_half():
    base = _native_sprite()
    crisp = _nearest(base, 4)[:-1, :-1]
    assert CL.estimate_grid(crisp)["scale_x"] == 4.0
    # blurred, then cropped: the octave error (reads 2) must not happen either
    blurred = np.array(Image.fromarray(base, "RGBA").resize((192, 192), Image.BILINEAR))[:-1, :-1]
    grid = CL.estimate_grid(blurred)
    assert abs(grid["scale_x"] - 4.0) < 0.1, grid
    # noise breaks the exact duplicates, so the spectral path decides: it read 2 here
    for factor, seed in ((4, 1), (4, 2), (5, 2), (6, 1)):
        noisy = _nearest(base, factor)[:-1, :-1].astype(int)
        noisy[..., :3] += np.random.default_rng(seed).integers(-4, 5, noisy[..., :3].shape)
        grid = CL.estimate_grid(np.clip(noisy, 0, 255).astype(np.uint8))
        assert abs(grid["scale_x"] - factor) < 0.1, (factor, seed, grid)
    # a genuine x2 upscale is not promoted to x4
    assert abs(CL.estimate_grid(_nearest(base, 2)[:-1, :-1])["scale_x"] - 2.0) < 0.1


def test_native_art_is_never_resampled():
    yy, xx = np.mgrid[0:64, 0:64]
    checker = np.zeros((64, 64, 4), np.uint8)
    checker[...] = (60, 40, 90, 255)
    checker[(xx + yy) % 2 == 0] = (200, 80, 80, 255)
    iso = np.zeros((64, 96, 4), np.uint8)  # 2:1 diamond tiles
    for y in range(64):
        for x in range(96):
            iso[y, x] = [(200, 80, 80, 255), (80, 160, 80, 255)][((x // 2 + y) // 2 + (x // 2 - y) // 2) % 2]
    stripes = np.zeros((64, 64, 4), np.uint8)
    stripes[...] = (200, 80, 80, 255)
    stripes[(yy // 3) % 2 == 0] = (60, 40, 90, 255)
    for native in (_native_sprite(), checker, iso, stripes, _noisy_sprite()):
        assert CL.estimate_grid(native)["scale_x"] == 1.0
        out, _ = CL.cleanup(native, steps=("grid",))
        assert out.shape == native.shape


def _resample_reference(img, grid):
    """Per-cell loop the vectorised resample_grid must agree with."""
    src = CL._prequantize(img)
    h, w = img.shape[:2]
    sx, sy = grid["scale_x"], grid["scale_y"]

    def cells(n, period, offset):
        out, b = [], offset - period * np.ceil(offset / period)
        while b < n:
            if min(b + period, n) - max(b, 0) >= period / 2:
                out.append((b, b + period))
            b += period
        return out

    cols, rows = cells(w, sx, grid["offset_x"]), cells(h, sy, grid["offset_y"])
    out = np.zeros((len(rows), len(cols), 4), np.uint8)
    for j, (y0, y1) in enumerate(rows):
        cy0 = int(np.clip(np.floor(y0 + 0.25 * sy), 0, h - 1))
        cy1 = int(np.clip(np.ceil(y1 - 0.25 * sy), cy0 + 1, h))
        for i, (x0, x1) in enumerate(cols):
            cx0 = int(np.clip(np.floor(x0 + 0.25 * sx), 0, w - 1))
            cx1 = int(np.clip(np.ceil(x1 - 0.25 * sx), cx0 + 1, w))
            block = src[cy0:cy1, cx0:cx1].reshape(-1, 4)
            if (block[:, 3] == 0).sum() * 2 >= len(block):
                continue
            vals, counts = np.unique(block[block[:, 3] > 0], axis=0, return_counts=True)
            out[j, i] = vals[int(np.argmax(counts))]
    return out


def test_resample_grid_matches_the_per_cell_reference():
    for img_, grid in ((_messy(_native_sprite(), 3.3, seed=2), {"scale_x": 3.3, "scale_y": 3.3, "offset_x": 0.8, "offset_y": 1.5}),
                       (_messy(_native_sprite(), 4.0, seed=5), {"scale_x": 4.0, "scale_y": 4.0, "offset_x": 2.0, "offset_y": 0.0}),
                       (_nearest(_native_sprite(), 2.5), {"scale_x": 2.5, "scale_y": 2.5, "offset_x": 0.4, "offset_y": 2.2})):
        assert (CL.resample_grid(img_, grid) == _resample_reference(img_, grid)).all()


# --------------------------------------------------------- background

def test_background_is_a_flood_fill_from_the_border():
    a = np.zeros((20, 20, 4), np.uint8)
    a[...] = (255, 0, 255, 255)
    a[2:18, 2:18] = (200, 80, 80, 255)
    a[8, 8] = (255, 0, 255, 255)            # a pupil of the backdrop colour
    out, note = CL.remove_border_background(a)
    assert "made transparent" in note and out[0, 0, 3] == 0
    assert tuple(out[8, 8]) == (255, 0, 255, 255)
    assert out[..., 3].sum() == 255 * 16 * 16


def test_background_covering_most_of_the_image_is_kept():
    a = np.zeros((20, 20, 4), np.uint8)
    a[...] = (10, 120, 30, 255)
    a[8:12, 8:12] = (200, 80, 80, 255)
    out, note = CL.remove_border_background(a)
    assert (out == a).all() and "kept" in note and "%" in note
    out, note = CL.remove_border_background(np.zeros((4, 4, 4), np.uint8))
    assert note is None  # already transparent


def test_sprite_with_margins_on_a_plain_backdrop_loses_the_backdrop():
    a = np.zeros((32, 32, 4), np.uint8)
    a[...] = (255, 255, 255, 255)
    a[6:26, 6:26] = (200, 80, 80, 255)      # 61% backdrop, art clear of the border
    out, note = CL.remove_border_background(a)
    assert "made transparent" in note and out[0, 0, 3] == 0 and out[16, 16, 3] == 255
    a[15, 0:3] = (30, 90, 30, 255)          # art reaching the border: a scene, kept
    out, note = CL.remove_border_background(a)
    assert (out == a).all() and "kept" in note


def test_force_clears_a_backdrop_the_share_rules_would_keep():
    white, art = (255, 255, 255, 255), (200, 80, 80, 255)
    a = np.zeros((32, 32, 4), np.uint8)
    a[...] = white
    a[6:32, 10:22] = art                    # a character standing on the bottom row: 70% backdrop at the border
    b = np.zeros((64, 64, 4), np.uint8)
    b[...] = white
    b[22:41, 22:41] = art                   # a small sprite on a big canvas: 91% backdrop
    for img in (a, b):
        assert "kept" in CL.remove_border_background(img)[1]
        out, note = CL.remove_border_background(img, force=True)
        assert "made transparent" in note and out[0, 0, 3] == 0 and out[..., 3].sum() == 255 * (img == art).all(-1).sum()
    flat = np.zeros((8, 8, 4), np.uint8)
    flat[...] = white
    assert (CL.remove_border_background(flat, force=True)[0] == flat).all()   # only backdrop: nothing to keep, nothing cleared


def test_outline_gaps_are_closed_by_the_sure_default_pass_too():
    from benchmarks import defects as D
    from benchmarks import rough as R
    rates = []
    for seed in range(4):
        clean = D.BASES["orb"]()
        bad, hit = R.missing_outline(clean, np.random.default_rng(seed))
        out, _ = CL.cleanup(bad, steps=("outline",))
        rates.append(np.mean([tuple(out[y, x]) == tuple(clean[y, x]) for y, x in zip(*np.nonzero(hit))]))
    assert np.mean(rates) >= 0.8


def test_default_mode_never_removes_a_light_blade_horn_or_wing_tip():
    a = _disc(size=40, r=12, outline=DARK)
    light = (225, 230, 240, 255)
    a[1:8, 19:21] = light                           # a 2-px wide light blade rising from the body, dark edge on one side
    a[1:8, 18] = DARK
    a[19:21, 35] = light                            # a free-standing 2-px tip right beside the art
    out, _ = CL.cleanup(a)
    assert (out[1:8, 19:21] == light).all() and (out[19:21, 35] == light).all()


def test_thorough_mode_leaves_banding_ragged_and_wide_halo_to_proposals():
    assert not {"banding", "ragged"} & set(CL.THOROUGH_STEPS)
    assert {"islands", "halo", "outline"} <= set(CL.DEFAULT_STEPS) and set(CL.DEFAULT_STEPS) <= set(CL.THOROUGH_STEPS)


def _plate(w=120, h=60, spacing=11, rivet=(60, 60, 70, 255)):
    """A grey plate with a 1-px outline and rows of single-pixel rivets: native art, flat but for the rivets."""
    a = np.zeros((h, w, 4), np.uint8)
    a[2:h - 2, 2:w - 2] = DARK
    a[3:h - 3, 3:w - 3] = (150, 150, 160, 255)
    for x in range(8, w - 8, spacing):
        a[8, x] = a[h - 10, x] = rivet
    return a


def test_native_art_with_sparse_one_pixel_features_is_not_taken_for_an_upscale():
    from test_linework import _sprite
    feather, _, _ = _sprite(feather=True)
    feather[5, 20] = (255, 255, 255, 255)               # a lone bright pixel
    for spacing in (11, 15):                            # rivet rows whose spacing is a multiple of a plausible cell
        plate = _plate(spacing=spacing)
        assert CL.estimate_grid(plate)["scale_x"] == 1.0
        out, log = CL.cleanup(plate)                     # default clean-up: nothing to repair
        assert out.shape == plate.shape and (out == plate).all(), log
        out, _ = CL.cleanup(plate, keep_details=False)
        assert out.shape == plate.shape
    out, _ = CL.cleanup(feather, steps=("grid",))
    assert out.shape == feather.shape


def test_an_unproven_grid_is_reported_not_applied_unless_asked_for(monkeypatch):
    plate = _plate()                                        # crisp native art
    guess = {"scale_x": 5.4, "scale_y": 5.4, "offset_x": 0.0, "offset_y": 0.0, "confidence": 1.4, "round_trip_match": 0.92}
    monkeypatch.setattr(CL, "estimate_grid", lambda img: guess)
    out, log = CL.cleanup(plate)
    grid = next(s for s in log["steps"] if s["step"] == "grid")
    assert (out == plate).all() and grid["applied"] is False and "suspected" in grid["message"] and "steps=" in grid["message"]
    out, _ = CL.cleanup(plate, steps=("grid",))             # an explicit list asks for it
    assert out.shape != plate.shape
    guess["round_trip_match"] = 0.98                        # a near-exact round trip is applied by default, unless 1-px features show
    assert CL.cleanup(plate)[0].shape == plate.shape
    assert CL.cleanup(_plate(rivet=(150, 150, 160, 255)))[0].shape != plate.shape


def test_a_thin_frame_is_not_taken_for_a_background_unless_forced():
    framed = _plate(w=60, h=30)
    framed[:] = DARK
    framed[1:-1, 1:-1] = (150, 150, 160, 255)                        # frame 1 px deep, all four corners share it
    out, note = CL.remove_border_background(framed)
    assert (out == framed).all() and "frame" in note
    out, _ = CL.remove_border_background(framed, force=True)
    assert out[0, 0, 3] == 0
    backdrop = np.zeros((30, 40, 4), np.uint8)
    backdrop[:] = DARK
    backdrop[8:22, 8:32] = (150, 150, 160, 255)                    # a real backdrop is 2+ px deep
    assert CL.remove_border_background(backdrop)[0][0, 0, 3] == 0


def test_small_high_contrast_details_keep_their_colour_when_the_palette_is_cut():
    a = np.zeros((24, 30, 4), np.uint8)
    a[2:22, 2:28] = DARK
    a[3:21, 3:27] = (240, 200, 120, 255)
    a[8:10, 8:10] = (255, 255, 255, 255)
    a[9, 9] = (10, 10, 10, 255)                       # eye: three white pixels and one near-black pupil
    a[14:20, 20:26] = (230, 235, 245, 255)            # a pale patch, within merge distance of the white but apart from it
    for target in (2, 3):  # 2 cannot hold the details: more colours are kept
        out, merges = CL.reduce_colors(a, target=target, min_delta=8.0, rare_share=1.0, touching=False)
        assert tuple(out[8, 8]) == (255, 255, 255, 255) and tuple(out[9, 9]) == (10, 10, 10, 255)
    out, log = CL.cleanup(a, max_colors=2)
    assert tuple(out[8, 8]) == (255, 255, 255, 255) and tuple(out[9, 9]) == (10, 10, 10, 255)
    palette = next(s for s in log["steps"] if s["step"] == "palette")
    assert palette["colors_after"] > palette["target"] and "details" in palette["message"]
