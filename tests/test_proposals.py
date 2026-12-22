"""list_elements / propose_fixes / apply_fixes with stub proposers and an in-memory sprite.

No Aseprite is needed: the pixel bridge (read/write/add layer) is replaced by a
dict of layers, and the real fix steps by tiny stubs.
"""
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image as PILImage

from aseprite_mcp.ai import detector
from aseprite_mcp.core import pixels
from aseprite_mcp.pixelart import fixes as F
from aseprite_mcp.tools import proposals as P
from conftest import BASE, run

RED, BLUE = (200, 40, 40, 255), (40, 40, 200, 255)
AIR = (0, 0, 0, 0)


def _sprite():
    img = np.zeros((16, 16, 4), np.uint8)
    img[2:8, 2:8] = RED        # body
    img[10:13, 10:13] = RED    # second piece
    img[14, 1] = RED           # 1 px speck
    return img


def _recolour(ctx):
    return [F.make_fix("recolour", "corner", 0.9, [(2, 2, BLUE)]),
            F.make_fix("recolour", "far piece", 0.8, [(10, 10, BLUE), (11, 10, BLUE)]),
            F.make_fix("recolour", "same colour", 0.99, [(3, 3, RED)])]      # a no-op: dropped


def _erase(ctx):
    return [F.make_fix("erase", "speck", 0.6, [(1, 14, AIR)]),
            F.make_fix("erase", "overlaps corner", 0.7, [(2, 2, AIR), (3, 2, AIR)]),
            F.make_fix("erase", "weak", 0.3, [(7, 7, AIR)])]


@pytest.fixture
def bridge(monkeypatch):
    store = {"art": _sprite(), "other": _sprite()}
    calls = []
    monkeypatch.setattr(F, "registry", lambda: {"recolour": _recolour, "erase": _erase})
    monkeypatch.setattr(pixels, "read_image", lambda f, frame=1, layer="": store[layer or "art"].copy())
    monkeypatch.setattr(pixels, "frame_count", lambda f: 1)

    def write_image(f, layer, frame, arr, create=False, exclusive=False, above="", expect=None, finish=False, hide=True):
        if create and exclusive and layer in store:
            raise ValueError(f"Layer '{layer}' already exists; give a new name")
        calls.append(layer)
        store[layer] = arr.copy()
        hidden = [n for n in store if n != layer] if finish and not above else [above] if finish else []
        return {"hidden": hidden, "path": "#9"}

    monkeypatch.setattr(pixels, "write_image", write_image)
    return store, calls


def _json(result):
    assert isinstance(result, list), result
    return json.loads(result[0])


def _propose(**kw):
    return run(P.propose_fixes("x.aseprite", layer_name="art", **kw))


def test_registry_holds_the_linework_and_cluster_steps():
    assert {"outline", "jaggies", "specks", "halo"} <= set(F.registry())


def test_propose_lists_numbered_fixes_and_never_writes(bridge):
    store, calls = bridge
    before = {k: v.copy() for k, v in store.items()}
    res = _propose(min_confidence=0.5)
    rep = _json(res)
    assert [(p["n"], p["id"], p["confidence"], p["pixels"]) for p in rep["proposals"]] == [
        (1, "recolour-1", 0.9, 1), (2, "recolour-2", 0.8, 2), (3, "erase-2", 0.7, 2), (4, "erase-1", 0.6, 1)]
    assert rep["proposals"][1]["bbox"] == [10, 10, 2, 1] and rep["per_step"] == {"recolour": 2, "erase": 2}
    assert rep["total"] == 4 and len(rep["source_hash"]) == 16
    sheet = PILImage.open(__import__("io").BytesIO(res[1].data))
    assert sheet.width > 100 and sheet.height > 50
    assert calls == [] and all((store[k] == before[k]).all() for k in store)


def test_filters_limit_region_steps_and_element(bridge):
    assert [p["id"] for p in _json(_propose(limit=2))["proposals"]] == ["recolour-1", "recolour-2"]
    assert _json(_propose(limit=2))["total"] == 4
    assert [p["id"] for p in _json(_propose(min_confidence=0))["proposals"]][-1] == "erase-3"
    assert [p["id"] for p in _json(_propose(region="8,8,8,8"))["proposals"]] == ["recolour-2"]
    assert {p["step"] for p in _json(_propose(steps="erase"))["proposals"]} == {"erase"}
    # the element mask hides the other piece: fixes outside the element are dropped
    ids = [p["id"] for p in _json(_propose(element="silhouette-1"))["proposals"]]
    assert "recolour-2" not in ids and "recolour-1" in ids
    assert run(P.propose_fixes("x.aseprite", layer_name="art", steps="nope")).startswith("Failed")
    assert run(P.propose_fixes("x.aseprite", layer_name="art", region="1,2")).startswith("Failed")


def test_apply_writes_a_new_layer_and_reports_overlaps(bridge):
    store, calls = bridge
    h = _json(_propose())["source_hash"]
    res = run(P.apply_fixes("x.aseprite", h, "all", layer_name="art", min_confidence=0.5))
    rep = _json(res)
    assert rep["applied"] == ["recolour-1", "recolour-2", "erase-1"]
    assert rep["skipped_overlapping"] == ["erase-2"]
    assert rep["pixels_changed"] == 4 and rep["output"]["layer"] == "art fixed"
    assert calls == ["art fixed"]
    out = store["art fixed"]
    assert tuple(out[2, 2]) == BLUE and tuple(out[10, 11]) == BLUE and tuple(out[14, 1]) == AIR
    assert (store["art"] == _sprite()).all()                      # the source layer is untouched


def test_apply_never_replaces_an_earlier_result(bridge):
    store, calls = bridge
    h = _json(_propose())["source_hash"]
    _json(run(P.apply_fixes("x.aseprite", h, "recolour-1", layer_name="art")))
    first = store["art fixed"].copy()
    store["art fixed"][5, 5] = BLUE                                   # a hand edit on the result
    res = run(P.apply_fixes("x.aseprite", h, "recolour-2", layer_name="art"))
    assert res.startswith("Failed") and "already exists" in res
    assert tuple(store["art fixed"][5, 5]) == BLUE and calls == ["art fixed"] and (first[2, 2] == store["art fixed"][2, 2]).all()


def test_apply_carries_other_frames_and_hides_the_source_in_one_write(bridge, monkeypatch):
    store, calls = bridge
    monkeypatch.setattr(pixels, "frame_count", lambda f: 3)
    h = _json(_propose())["source_hash"]
    rep = _json(run(P.apply_fixes("x.aseprite", h, "recolour-1", layer_name="art")))
    assert rep["output"]["hidden_layers"] == ["art"]
    assert calls == ["art fixed"]       # one write call does the cel, the other frames and the hide


def test_in_place_apply_passes_what_it_read_so_a_foreign_save_is_not_buried(bridge, monkeypatch):
    store, calls = bridge
    seen = []
    real = pixels.write_image
    monkeypatch.setattr(pixels, "write_image", lambda *a, **k: seen.append(k.get("expect")) or real(*a, **k))
    h = _json(_propose())["source_hash"]
    _json(run(P.apply_fixes("x.aseprite", h, "recolour-1", layer_name="art", in_place=True)))
    assert len(seen) == 1 and (seen[0] == store["art"]).sum() < seen[0].size   # the pre-fix pixels, not the result


def test_all_and_steps_take_only_confident_fixes_but_a_named_id_always_applies(bridge):
    h = _json(_propose())["source_hash"]
    rep = _json(run(P.apply_fixes("x.aseprite", h, "all", layer_name="art")))        # default 0.8
    assert rep["applied"] == ["recolour-1", "recolour-2"] and rep["skipped_overlapping"] == []
    assert run(P.apply_fixes("x.aseprite", h, "erase", layer_name="art")).startswith("Failed")   # nothing >= 0.8
    bridge[0].pop("art fixed")
    rep = _json(run(P.apply_fixes("x.aseprite", h, "erase-1,recolour-1", layer_name="art")))
    assert rep["applied"] == ["recolour-1", "erase-1"]                               # 0.6 named by id


def test_apply_by_step_id_and_reject_and_in_place(bridge):
    store, calls = bridge
    h = _json(_propose())["source_hash"]
    rep = _json(run(P.apply_fixes("x.aseprite", h, "recolour,erase-1", layer_name="art", reject="recolour-2")))
    assert rep["applied"] == ["recolour-1", "erase-1"]
    run(P.apply_fixes("x.aseprite", h, "recolour-1", layer_name="art", in_place=True))
    assert calls[-1] == "art" and tuple(store["art"][2, 2]) == BLUE


def test_apply_refuses_stale_hash_or_changed_settings(bridge):
    store, calls = bridge
    h = _json(_propose())["source_hash"]
    store["art"][5, 5] = BLUE                                       # someone edited the layer
    assert "changed since propose_fixes" in run(P.apply_fixes("x.aseprite", h, "all", layer_name="art"))
    h = _json(_propose(steps="erase"))["source_hash"]
    assert "changed since" in run(P.apply_fixes("x.aseprite", h, "all", layer_name="art"))   # other steps
    assert calls == []


def test_apply_rejects_bad_input(bridge):
    h = _json(_propose())["source_hash"]
    for kw in ({"accept": ""}, {"accept": "nope-9"}, {"accept": "all", "reject": "nope-9"},
               {"accept": "all", "in_place": True, "layer_name": ""}, {"accept": "erase-3"}):
        res = run(P.apply_fixes("x.aseprite", h, **{"layer_name": "art", **kw}))
        assert str(res).startswith(("Invalid", "Failed")), (kw, res)
    assert run(P.apply_fixes("x.png", h, "all")).startswith("Invalid")


def test_list_elements_on_png_returns_json_and_contours():
    path = f"{BASE}/elements.png"
    PILImage.fromarray(_sprite(), "RGBA").save(path)
    res = run(P.list_elements(path))
    rep = _json(res)
    assert [(e["name"], e["area"], e["bbox"]) for e in rep["elements"]] == [
        ("silhouette-1", 36, [2, 2, 6, 6]), ("silhouette-2", 9, [10, 10, 3, 3])]
    assert rep["ignored_pixels"] == 1
    im = PILImage.open(__import__("io").BytesIO(res[1].data))
    assert im.size[0] >= 16 * 8
    boxes = _json(run(P.list_elements(path, mode="boxes", items="0,0,8,8;9,9,8,8")))
    assert [e["area"] for e in boxes["elements"]] == [36, 9]
    assert run(P.list_elements(path, mode="boxes", items="0,0,8")).startswith("Failed")


def test_detector_reranks_only_when_configured(bridge, monkeypatch):
    def half(img, fixes, detector=None, weight=0.5):
        return sorted([replace(f, confidence=f.confidence / 2, reason=f.reason + " [model 0.10]") for f in fixes],
                      key=lambda f: -f.confidence)

    monkeypatch.setattr(detector, "as_scores", half)
    monkeypatch.delenv(detector.ENV, raising=False)
    plain = _json(_propose(min_confidence=0))
    monkeypatch.setenv(detector.ENV, "model.pt")
    ranked = _json(_propose(min_confidence=0))
    assert plain["source_hash"] != ranked["source_hash"]                      # ids from the old ranking are void
    assert ranked["proposals"][0]["confidence"] == plain["proposals"][0]["confidence"] / 2
    assert ranked["proposals"][0]["reason"].endswith("[model 0.10]")
    assert [p["id"] for p in ranked["proposals"]] == [p["id"] for p in plain["proposals"]]


def test_unavailable_detector_is_a_clear_failure(bridge, monkeypatch):
    monkeypatch.setenv(detector.ENV, "/nonexistent/model.pt")
    res = _propose()
    assert res.startswith("Failed") and "model" in res.lower()


def test_hash_covers_region_and_bulk_picks_stay_within_what_was_shown(bridge):
    store, calls = bridge
    h = _json(_propose(region="8,8,8,8"))["source_hash"]
    assert "changed since" in run(P.apply_fixes("x.aseprite", h, "all", layer_name="art"))   # region not repeated
    assert calls == []
    h = _json(_propose(limit=1))["source_hash"]
    rep = _json(run(P.apply_fixes("x.aseprite", h, "all", layer_name="art", limit=1)))
    assert rep["applied"] == ["recolour-1"] and rep["not_applied_beyond_limit"] == 1            # recolour-2 was not shown
    store.pop("art fixed")
    rep = _json(run(P.apply_fixes("x.aseprite", h, "all,recolour-2", layer_name="art", limit=1)))
    assert rep["applied"] == ["recolour-1", "recolour-2"] and rep["not_applied_beyond_limit"] == 0   # a named id always applies
