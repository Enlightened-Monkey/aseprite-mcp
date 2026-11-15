"""Training-pair degrader: exact change masks, determinism, label invariants (synthetic images only)."""
import numpy as np
import pytest

from training import degrade as D


def _edge(mask):
    pad = np.pad(mask, 1)
    inner = mask & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return mask & ~inner


def _disc(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def _sprite(outline):
    """Transparent sprite: two-tone disc with a 1-px outline in the given colour and an inner bar."""
    img = np.zeros((44, 44, 4), np.uint8)
    d = _disc(44, 44, 21.5, 21.5, 16)
    xx = np.mgrid[0:44, 0:44][1]
    img[d & (xx < 22)] = (250, 220, 190, 255)
    img[d & (xx >= 22)] = (225, 170, 140, 255)
    img[_edge(d)] = (*outline, 255)
    img[14:30, 21] = (*outline, 255)
    return img


def _scene():
    """Opaque scene: banded sky, dark hill and a hut with outlines."""
    img = np.zeros((48, 64, 4), np.uint8)
    img[..., 3] = 255
    for y in range(48):
        img[y, :, :3] = (110 + y, 170 + y // 2, 230)
    hill = _disc(48, 64, 20, 70, 38)
    img[hill, :3] = (70, 140, 80)
    img[_edge(hill) & (np.mgrid[0:48, 0:64][0] < 47), :3] = (30, 60, 40)
    hut = np.zeros((48, 64), bool)
    hut[22:36, 38:56] = True
    img[hut, :3] = (200, 150, 100)
    img[_edge(hut), :3] = (60, 35, 25)
    return img


IMAGES = {"dark_outline": _sprite((30, 20, 40)), "coloured_outline": _sprite((214, 96, 60)), "scene": _scene()}
NO_NEW_COLOUR = [1, 2, 3, 4, 5, 10, 11]


def _run(i, img, seed):
    line = D.detect_line(img)
    budget = 0.03 * (img[..., 3] > 0).sum()
    return D.INJECTORS[i][1](img, np.random.default_rng(seed), D.Ctx(img, line, budget))


def _colours(img):
    return {tuple(p) for p in img[img[..., 3] > 0].reshape(-1, 4)}


def test_coloured_outline_is_detected_as_line():
    img = IMAGES["coloured_outline"]
    outline = (img[..., :3] == (214, 96, 60)).all(-1)
    assert (D.detect_line(img) & outline).sum() >= 0.8 * outline.sum()


@pytest.mark.parametrize("name", IMAGES)
@pytest.mark.parametrize("i", list(D.INJECTORS))
def test_injector_changed_mask_is_exact_and_deterministic(i, name):
    img = IMAGES[name]
    before = img.copy()
    damaged = 0
    for seed in range(4):
        out, m = _run(i, img, seed)
        assert out.shape == img.shape and out.dtype == np.uint8 and m.dtype == bool
        assert (m == (out != img).any(-1)).all()
        out2, m2 = _run(i, img, seed)
        assert (out == out2).all() and (m == m2).all()
        damaged += int(m.sum())
        if i in NO_NEW_COLOUR:
            assert _colours(out) <= _colours(img)
    assert (img == before).all()  # input untouched
    assert damaged > 0


def test_mixed_blacks_shades_stay_close_to_the_original():
    img = IMAGES["dark_outline"]
    out, m = _run(12, img, 0)
    assert m.any()
    assert np.abs(out[m, :3].astype(int) - (30, 20, 40)).max() <= 10


@pytest.mark.parametrize("name", IMAGES)
def test_degrade_label_invariants(name):
    clean = IMAGES[name]
    shares = []
    for seed in range(8):
        r = D.degrade(clean, np.random.default_rng(seed))
        assert (r["clean"] == clean).all()
        assert r["dirty"].shape == clean.shape and r["line"].shape == clean.shape[:2]
        assert (r["changed"] == (r["clean"] != r["dirty"]).any(-1)).all()
        assert ((r["defect"] > 0) == r["changed"]).all()
        assert r["defect"].max() <= len(D.INJECTORS)
        shares.append(r["changed"].sum() / (clean[..., 3] > 0).sum())
    assert 0.002 < np.median(shares) < 0.08


def test_degrade_is_deterministic():
    a = D.degrade(IMAGES["scene"], np.random.default_rng(5))
    b = D.degrade(IMAGES["scene"], np.random.default_rng(5))
    assert all((a[k] == b[k]).all() for k in a)


def test_pixel_changed_then_restored_ends_unchanged(monkeypatch):
    def toggle(img, rng, ctx):
        out = img.copy()
        out[3, 3] = (255, 0, 0, 255) if tuple(img[3, 3]) != (255, 0, 0, 255) else IMAGES["scene"][3, 3]
        return out, (out != img).any(-1)

    monkeypatch.setattr(D, "INJECTORS", {1: ("a", toggle), 2: ("b", toggle)})
    r = D.degrade(IMAGES["scene"], np.random.default_rng(0), passes=2, max_chain=1, tries=1)
    assert not r["changed"].any() and not r["defect"].any() and (r["dirty"] == r["clean"]).all()


def test_fallback_line_detection_ignores_the_image_frame():
    from aseprite_mcp.pixelart.structure import analyze

    img = np.zeros((40, 40, 4), np.uint8)
    img[..., 3] = 255
    img[..., 0] = 80 + 2 * np.arange(40)[:, None]  # smooth gradient: no edges
    img[..., 1], img[..., 2] = 90, 120
    img[14:26, 14:26, :3] = (230, 200, 180)  # one flat block, away from the border
    line = D.detect_line(img)
    assert analyze(img)["lines"].sum() < 0.02 * 1600 < 1600  # no line art, so the fallback runs
    assert line.sum() > analyze(img)["lines"].sum()
    border = np.ones((40, 40), bool)
    border[1:-1, 1:-1] = False
    assert not (line & border).any()


def test_detect_line_on_crop_edge_of_flat_art():
    img = np.zeros((24, 24, 4), np.uint8)
    img[..., 3] = 255
    img[..., :3] = (60, 60, 60)  # dark flat image: the frame must not become an outline
    assert not D.detect_line(img).any()
