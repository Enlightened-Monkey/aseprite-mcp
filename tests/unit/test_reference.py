"""Reference matching: metrics, materials, compare and match_ramps on procedural sprites."""
import json

import numpy as np
import pytest

from aseprite_mcp.pixelart import reference as RF
from aseprite_mcp.pixelart.color import oklab

OUTLINE = (30, 18, 24, 255)


def _ramp(dark, light, steps=6):
    """Shadow to highlight in even steps, like a hand-made ramp."""
    t = np.linspace(0, 1, steps)[:, None]
    return [tuple(int(v) for v in c) + (255,) for c in np.array(dark) * (1 - t) + np.array(light) * t]


def build(gold, skin, outline="closed", cut=False, specks=0, soft=0, seed=0) -> np.ndarray:
    """A skin disc and a gold disc, each shaded in bands of its ramp (shadow at the bottom).

    outline: closed (whole silhouette), half (top half only) or none.
    cut: the gold disc is sliced flat, like art cut off by a rectangle.
    """
    h, w = 40, 44
    yy, xx = np.mgrid[:h, :w]
    skin_m = (xx - 12) ** 2 + (yy - 15) ** 2 <= 100
    gold_m = (xx - 30) ** 2 + (yy - 22) ** 2 <= 100
    if cut:
        gold_m &= yy <= 26
    img = np.zeros((h, w, 4), np.uint8)
    for m, ramp, y0, y1 in ((skin_m, skin, 5, 25), (gold_m, gold, 12, 32)):
        band = np.clip(((yy - y0) / (y1 - y0) * len(ramp)).astype(int), 0, len(ramp) - 1)
        for k, rgba in enumerate(ramp):
            img[m & (band == len(ramp) - 1 - k)] = rgba
    opaque = img[..., 3] > 0
    p = np.pad(opaque, 1)
    edge = opaque & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    if outline == "half":
        edge &= yy < 18
    if outline != "none":
        img[edge] = OUTLINE
    rng = np.random.RandomState(seed)
    for _ in range(specks):
        x, y = rng.randint(2, w - 2), rng.randint(2, h - 2)
        if img[y, x, 3] and not edge[y, x]:
            img[y, x, :3] = rng.randint(0, 255, 3)
    ey, ex = np.nonzero(edge)
    for k in np.linspace(0, len(ey) - 1, soft).astype(int):
        img[ey[k], ex[k], 3] = 120
    return img


FIN_GOLD, FIN_SKIN = _ramp((150, 80, 30), (250, 225, 90)), _ramp((190, 110, 100), (250, 190, 150))
ROUGH_GOLD, ROUGH_SKIN = _ramp((150, 120, 60), (210, 185, 90), 4), _ramp((190, 120, 120), (230, 160, 140), 4)


@pytest.fixture(scope="module")
def finished():
    return build(FIN_GOLD, FIN_SKIN)


@pytest.fixture(scope="module")
def rough():
    return build(ROUGH_GOLD, ROUGH_SKIN, outline="half", cut=True, specks=25, soft=4, seed=3)


# ----------------------------------------------------------- helpers

def test_label_splits_equal_regions_and_respects_connectivity():
    a = np.array([[0, 0, 1],
                  [1, 0, 1],
                  [1, 1, -1]])
    lab = RF._label(a)
    assert lab[0, 0] == lab[1, 1] and lab[0, 2] == lab[1, 2] and lab[1, 0] == lab[2, 0] == lab[2, 1]
    assert len({lab[0, 0], lab[0, 2], lab[1, 0]}) == 3 and lab[2, 2] == -1
    diag = np.array([[0, 1], [1, 0]])
    assert len(set(RF._label(diag).ravel())) == 4
    assert len(set(RF._label(diag, conn8=True).ravel())) == 2


def test_assign_keeps_order_and_never_merges_when_targets_suffice():
    p, q = np.array([0.0, 0.1, 0.2, 1.0]), np.array([0.0, 0.5, 0.6, 0.9, 1.0])
    pick = RF._assign(np.abs(p[:, None] - q[None]))
    assert list(pick) == sorted(set(pick)) and len(set(pick)) == 4
    few = RF._assign(np.abs(p[:, None] - np.array([0.0, 1.0])[None]))
    assert list(few) == sorted(few) and few[0] == 0 and few[-1] == 1


# ----------------------------------------------------------- finish_metrics

def test_metrics_tell_finished_from_rough(finished, rough):
    f, r = RF.finish_metrics(finished), RF.finish_metrics(rough)
    assert f["edge"]["dark_share"] >= 0.95 and f["edge"]["outline_colours"][0]["color"] == "#1E1218"
    assert r["edge"]["dark_share"] < 0.7
    assert f["straight_edges"]["cut_px"] == 0 and r["straight_edges"]["cut_px"] >= 10
    assert f["soft_pixels"] == 0 and r["soft_pixels"] > 0
    assert r["single_pixel_share"] > f["single_pixel_share"]
    assert f["tone"]["p5"] < f["tone"]["p50"] < f["tone"]["p95"]
    assert f["colours"] == 13 and r["colours"] > f["colours"] - 3
    json.dumps(f)  # plain numbers only


def test_metrics_of_an_empty_image_do_not_crash():
    m = RF.finish_metrics(np.zeros((6, 6, 4), np.uint8))
    assert m["opaque_px"] == 0 and m["edge"]["dark_share"] == 0.0


# ----------------------------------------------------------- materials

def test_materials_separate_gold_and_skin_and_order_ramps(finished):
    mats = RF.materials(finished)
    by = {m["name"]: m for m in mats}
    assert {"outline", "gold", "skin"} <= set(by)
    for name in ("gold", "skin"):
        ls = [t["L"] for t in by[name]["ramp"]]
        assert ls == sorted(ls) and len(ls) == 6
    assert sum(m["share"] for m in mats) == pytest.approx(1.0, abs=0.01)
    assert len({m["id"] for m in mats}) == len(mats)


# ----------------------------------------------------------- compare

def test_compare_with_itself_is_100(finished, rough):
    for im in (finished, rough):
        c = RF.compare(im, im)
        assert c["score"] == 100 and set(c["sub_scores"].values()) == {100} and c["differences"] == []


def test_compare_ranks_finished_above_rough_and_gives_actionable_advice(finished, rough):
    good, bad = RF.compare(finished, finished), RF.compare(rough, finished)
    assert good["score"] > bad["score"] + 20
    assert set(bad["sub_scores"]) == {"outline", "palette", "silhouette", "cleanliness", "tone", "detail"}
    diffs = bad["differences"]
    imp = [d["importance"] for d in diffs]
    assert imp == sorted(imp, reverse=True)
    assert diffs[0]["id"] in ("outline_open", "cropped_edge")
    ids = {d["id"] for d in diffs}
    assert {"outline_open", "cropped_edge", "specks"} <= ids
    h, w = rough.shape[:2]
    for d in diffs:
        assert d["advice"] and d["what"]
        for x, y, bw, bh in d["boxes"]:
            assert 0 <= x and 0 <= y and x + bw <= w and y + bh <= h and bw > 0 and bh > 0
    json.dumps(bad)


# ----------------------------------------------------------- match_ramps

def test_match_ramps_lands_on_reference_tones_and_keeps_structure(finished, rough):
    out, rep = RF.match_ramps(rough, finished)
    assert (out[..., 3] == rough[..., 3]).all()                      # alpha and shapes untouched
    ref_colours = {tuple(c) for c in finished[finished[..., 3] > 0][:, :3]}
    gold = next(e for e in rep["materials"] if e["material"] == "gold")
    assert gold["status"] == "recoloured" and gold["tones_in"] == gold["tones_out"] == 3  # the cut removes the 4th band; specks are no tones
    moved = {tuple(p) for p in out[(out != rough).any(-1)][:, :3]}
    assert moved <= ref_colours
    # outline pixels stay dark and where they were
    dark = oklab(rough[..., :3])[..., 0] < 0.25
    assert (oklab(out[..., :3])[..., 0][dark & (rough[..., 3] > 0)] < 0.3).all()
    assert RF.compare(out, finished)["sub_scores"]["palette"] > RF.compare(rough, finished)["sub_scores"]["palette"]


def test_match_ramps_keeps_tones_distinct_and_in_order(finished, rough):
    out, rep = RF.match_ramps(rough, finished)
    A, B = RF._A(rough), RF._A(out)
    pairs = {}
    for yx in zip(*np.nonzero(A.opaque)):
        pairs.setdefault(int(A.idx[yx]), set()).add(int(B.idx[yx]))
    assert all(len(v) == 1 for v in pairs.values())                  # one colour maps to one colour
    for m in RF._materials(A):
        if m["name"] == "outline":
            continue
        src = sorted((c for c in m["colours"] if A.counts[c] >= 3), key=lambda c: A.lab[c, 0])  # specks follow a tone
        new = [next(iter(pairs[c])) for c in src if c in pairs]
        assert len(set(new)) == len(new)                             # none merged
        assert [B.lab[c, 0] for c in new] == sorted(B.lab[c, 0] for c in new)


def test_mapping_excludes_and_region_limits(finished, rough):
    out, rep = RF.match_ramps(rough, finished, {"gold": None})
    gold_mask = RF._A(rough).idx >= 0
    assert next(e for e in rep["materials"] if e["material"] == "gold")["status"] == "excluded"
    assert (out[30:, 24:] == rough[30:, 24:]).all()                  # gold disc untouched
    box, _ = RF.match_ramps(rough, finished, None, (0, 0, 22, 40))
    assert (box[:, 22:] == rough[:, 22:]).all() and (box[:, :22] != rough[:, :22]).any()
    mask = np.zeros(rough.shape[:2], bool)
    mask[:, :22] = True
    viamask, _ = RF.match_ramps(rough, finished, None, mask)
    assert (viamask == box).all() and gold_mask.any()


def test_mapping_can_pair_and_rejects_unknown_ids(finished, rough):
    _, rep = RF.match_ramps(rough, finished, {"gold": "skin"})
    assert next(e for e in rep["materials"] if e["material"] == "gold")["ref"] == "skin"
    with pytest.raises(ValueError, match="no material 'nope'"):
        RF.match_ramps(rough, finished, {"nope": "gold"})
    with pytest.raises(ValueError, match="reference"):
        RF.match_ramps(rough, finished, {"gold": "nope"})
    with pytest.raises(ValueError, match="positive"):
        RF.match_ramps(rough, finished, None, (0, 0, 0, 5))


def test_match_ramps_leaves_line_art_alone_unless_mapped(finished):
    img = finished.copy()
    dark = (img[..., 3] > 0) & (oklab(img[..., :3])[..., 0] < 0.3)
    ref = finished.copy()
    ref[dark & (np.arange(ref.shape[1])[None, :] % 2 == 0)] = (28, 32, 48, 255)  # a two-tone outline
    ref[dark & (np.arange(ref.shape[1])[None, :] % 2 == 1)] = (20, 24, 40, 255)
    out, rep = RF.match_ramps(img, ref)
    assert (out[dark] == img[dark]).all()
    assert next(e for e in rep["materials"] if e["material"] == "outline")["status"] == "kept"


def test_too_many_colours_is_a_clear_error_not_a_memory_blowup():
    rng = np.random.default_rng(0)
    noisy = np.dstack([rng.integers(0, 256, (80, 80, 3)), np.full((80, 80), 255)]).astype(np.uint8)
    with pytest.raises(ValueError, match="colours"):
        RF.materials(noisy)
    assert RF.finish_metrics(noisy)["colours"] > RF.MAX_COLOURS  # metrics need no adjacency


def test_unmatched_material_and_pure_white_are_kept(finished):
    img = finished.copy()
    img[3:6, 3:6] = (40, 90, 200, 255)       # a blue patch: the reference has nothing blue
    img[20:22, 5:7] = (255, 255, 255, 255)   # eye-like white, brighter than any skin tone
    out, rep = RF.match_ramps(img, finished)
    assert (out[3:6, 3:6] == img[3:6, 3:6]).all()
    assert (out[20:22, 5:7] == img[20:22, 5:7]).all()


# ---------------------------------------------------- explicit ramps, hue guard, regions

def test_explicit_ramps_recolour_a_material_and_report_dry_run_counts(finished, rough):
    out, rep = RF.match_ramps(rough, None, ramps={"gold": ["#ffee99", "#cc9933", "#664411"]})
    gold = next(e for e in rep["materials"] if e["material"] == "gold")
    assert gold["ref"] == "explicit ramp" and gold["pixels_changed"] > 0
    assert rep["pixels_changed"] == int((out != rough).any(-1).sum()) == sum(e.get("pixels_changed", 0) for e in rep["materials"])
    used = {tuple(c[:3]) for c in out[RF._A(rough).idx >= 0] if c[3]}
    assert {(255, 238, 153), (204, 153, 51), (102, 68, 17)} & used
    box, rb = RF.match_ramps(rough, None, ramps={"gold": ["#ffee99", "#664411"]}, region=(0, 0, 22, 40))
    assert (box[:, 22:] == rough[:, 22:]).all() and rb["pixels_changed"] <= rep["pixels_changed"]    # a real region limit
    with pytest.raises(ValueError, match="neither a material"):
        RF.match_ramps(rough, None, ramps={"nope": ["#ffffff"]})


def test_explicit_ramp_by_source_colours_and_outline_on_request(finished):
    img = finished.copy()
    dark = tuple(img[0:1, 0:1].reshape(-1))                      # unused; the outline colour is OUTLINE
    out, rep = RF.match_ramps(img, None, ramps={"#1e1218": ["#2a2a6a"]})
    assert (out[(img == OUTLINE).all(-1)][:, :3] == (42, 42, 106)).all() and dark is not None
    assert rep["materials"][-1]["status"] == "recoloured"


def test_no_automatic_pairing_jumps_more_than_forty_degrees_of_hue(finished):
    grey_ramp = _ramp((60, 60, 66), (230, 230, 236))
    silver = build(grey_ramp, grey_ramp)
    _, rep = RF.match_ramps(silver, finished)                    # grey material, only gold and skin in the reference
    assert all(e["ref"] is None for e in rep["materials"] if e["material"] in ("metal", "white", "wing"))
    assert any("degrees" in e["why"] for e in rep["materials"])
    _, asked = RF.match_ramps(silver, finished, {"metal": "gold"})
    assert next(e for e in asked["materials"] if e["material"] == "metal")["ref"] == "gold"     # a pairing the caller asks for is exempt


def test_compare_region_limits_the_material_report_too(finished, rough):
    whole = RF.compare(rough, finished)
    part = RF.compare(rough, finished, region=(0, 0, 22, 40))     # the skin disc only
    names = lambda r: {m["material"] for m in r["materials"]["pairing"]}
    assert part["region"] == {"x": 0, "y": 0, "w": 22, "h": 40} and names(part) <= names(whole) | {"gold_2"}
    count = lambda r: sum(e["pixels"] for e in r["materials"]["palette_error"])
    assert count(whole) == int((rough[..., 3] > 0).sum()) and count(part) == int((rough[:, :22, 3] > 0).sum())   # exactly the region's pixels
    shifted = RF.compare(rough, finished, region=(22, 0, 22, 40))
    assert all(b[0] >= 22 for d in shifted["differences"] for b in d["boxes"])        # boxes in sprite coordinates


def _with_details(finished):
    """The finished sprite with single red, green and pale-yellow pixels on its gold disc (they join its material)."""
    img = finished.copy()
    img[20, 28], img[26, 33], img[16, 26] = (178, 60, 50, 255), (63, 218, 83, 255), (250, 255, 100, 255)
    return img


def test_a_sprite_matched_onto_itself_changes_nothing_even_with_odd_coloured_details(finished):
    img = _with_details(finished)
    out, rep = RF.match_ramps(img, img)
    assert rep["pixels_changed"] == 0 and (out == img).all()
    assert all(not e.get("palette") for e in rep["materials"])                 # nothing to list: no identity pairs


def test_a_tone_that_would_turn_by_more_than_forty_degrees_stays(finished):
    img = _with_details(finished)
    ref = build(_ramp((120, 80, 20), (250, 230, 120)), FIN_SKIN)              # another gold, no green or red in it
    out, rep = RF.match_ramps(img, ref)
    assert tuple(out[26, 33]) == (63, 218, 83, 255) and tuple(out[20, 28]) == (178, 60, 50, 255)  # green and red stay
    assert rep["pixels_changed"] > 0                                          # the gold itself is recoloured
