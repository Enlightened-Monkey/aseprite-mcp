"""compare_to_reference and match_to_reference end to end on procedural sprites.

The fixture file holds a rough sprite (layer "rough") and a finished one
(layer "ref") of the same size, drawn by build() in unit/test_reference.py.
"""
import json
import os

import numpy as np
import pytest
from PIL import Image as PILImage

from conftest import BASE, run
from test_reference import FIN_GOLD, FIN_SKIN, ROUGH_GOLD, ROUGH_SKIN, build

from aseprite_mcp.core import pixels
from aseprite_mcp.tools import reference_tools as RT

ROUGH = build(ROUGH_GOLD, ROUGH_SKIN, outline="half", cut=True, specks=25, soft=4, seed=3)
FINISHED = build(FIN_GOLD, FIN_SKIN)


def _json(result):
    assert isinstance(result, list), result
    return json.loads(result[0])


@pytest.fixture(scope="module")
def doc(base_dir):
    path = f"{BASE}/reftools.aseprite"
    pixels.create_sprite(path, ROUGH, "rough")
    pixels.add_layer(path, "ref")
    pixels.write_image(path, "ref", 1, FINISHED)
    return path


@pytest.fixture
def fresh(doc, request):
    """A private copy of the document, so tests that write do not disturb each other."""
    path = f"{BASE}/reftools_{request.node.name}.aseprite"
    with open(doc, "rb") as s, open(path, "wb") as d:
        d.write(s.read())
    return path


def _match(path, **kw):
    kw.setdefault("layer_name", "rough")
    kw.setdefault("reference_layer", "ref")
    return run(RT.match_to_reference(path, **kw))


def test_compare_ranks_differences_and_writes_nothing(fresh):
    res = run(RT.compare_to_reference(fresh, reference_layer="ref", layer_name="rough", preview_path=f"{BASE}/cmp.png"))
    rep = _json(res)
    assert 0 <= rep["score"] < 90 and set(rep["sub_scores"]) >= {"outline", "palette", "silhouette", "cleanliness"}
    assert rep["differences"] and [d["n"] for d in rep["differences"]] == list(range(1, len(rep["differences"]) + 1))
    assert all(d["boxes"] and d["advice"] for d in rep["differences"])
    assert rep["materials"] and PILImage.open(f"{BASE}/cmp.png").width > 2 * ROUGH.shape[1]
    assert set(pixels.list_layers(fresh)) == {"rough", "ref"}


def test_compare_scores_the_finished_sprite_above_the_rough_one(fresh):
    png = f"{BASE}/finished_same.png"
    PILImage.fromarray(FINISHED, "RGBA").save(png)
    rough = _json(run(RT.compare_to_reference(fresh, reference_file=png, layer_name="rough")))["score"]
    same = _json(run(RT.compare_to_reference(fresh, reference_file=png, layer_name="ref")))["score"]
    assert same > 95 > rough


def test_compare_region_reports_sprite_coordinates(fresh):
    rep = _json(run(RT.compare_to_reference(fresh, reference_layer="ref", layer_name="rough", region="20,0,24,40")))
    assert rep["region"] == [20, 0, 24, 40]
    for d in rep["differences"]:
        for x, y, w, h in d["boxes"]:
            assert x >= 20 and y >= 0


def test_compare_against_an_image_reference(fresh, base_dir):
    png = f"{BASE}/finished.png"
    PILImage.fromarray(FINISHED, "RGBA").save(png)
    rep = _json(run(RT.compare_to_reference(fresh, reference_file=png, layer_name="rough", max_differences=2)))
    assert len(rep["differences"]) <= 2


def test_match_adds_a_new_layer_and_keeps_the_original(fresh):
    before = pixels.read_image(fresh, 1, "rough")
    rep = _json(_match(fresh))
    out = rep["output"]
    assert (out["file"], out["layer"]) == (fresh, "rough matched") and rep["pixels_changed"] > 0
    assert out["path"] == "#2" and "shifted up by one" in out["note"]   # B3: the report names the new layer's index path
    assert (pixels.read_image(fresh, 1, "rough") == before).all()
    out = pixels.read_image(fresh, 1, "rough matched")
    assert (out[..., 3] == before[..., 3]).all()                       # alpha and positions stay
    assert int((out != before).any(-1).sum()) == rep["pixels_changed"]
    # the new tones are the reference's tones
    ref_tones = {tuple(p) for p in FINISHED.reshape(-1, 4)}
    new_tones = {tuple(p) for p in out.reshape(-1, 4)[(out != before).any(-1).ravel()]}
    assert new_tones and new_tones <= ref_tones


def test_match_dry_run_writes_nothing(fresh):
    layers, size = pixels.list_layers(fresh), os.path.getsize(fresh)
    res = _match(fresh, dry_run=True)
    rep = _json(res)
    assert rep["pixels_changed"] > 0 and "output" not in rep and len(res) == 2
    assert pixels.list_layers(fresh) == layers and os.path.getsize(fresh) == size


def test_match_region_changes_only_pixels_inside(fresh):
    full = _json(_match(fresh, dry_run=True))["pixels_changed"]
    rep = _json(_match(fresh, region="0,0,22,40", output_layer="left"))
    before, out = pixels.read_image(fresh, 1, "rough"), pixels.read_image(fresh, 1, "left")
    diff = (out != before).any(-1)
    assert diff[:, :22].any() and not diff[:, 22:].any()
    assert 0 < rep["pixels_changed"] < full


def test_match_mapping_can_exclude_every_material(fresh):
    mats = [m["material"] for m in _json(_match(fresh, dry_run=True))["materials"]]
    plan = ", ".join(f"{m}:none" for m in mats)
    for mapping in (plan, json.dumps({m: "none" for m in mats})):
        rep = _json(_match(fresh, mapping=mapping, dry_run=True))
        assert rep["pixels_changed"] == 0 and all(m["status"] == "excluded" for m in rep["materials"])
    rep = _json(_match(fresh, mapping=plan))
    assert "nothing to change" in rep["output"] and "rough matched" not in pixels.list_layers(fresh)


def test_match_in_place_overwrites_the_named_layer(fresh):
    before = pixels.read_image(fresh, 1, "rough")
    rep = _json(_match(fresh, in_place=True))
    assert rep["output"]["layer"] == "rough"
    assert (pixels.read_image(fresh, 1, "rough") != before).any()


def test_match_image_input_writes_a_new_png(base_dir):
    src, ref = f"{BASE}/rough_in.png", f"{BASE}/ref_in.png"
    PILImage.fromarray(ROUGH, "RGBA").save(src)
    PILImage.fromarray(FINISHED, "RGBA").save(ref)
    rep = _json(run(RT.match_to_reference(src, reference_file=ref)))
    assert rep["output"] == {"file": f"{BASE}/rough_in_matched.png"}
    assert np.array(PILImage.open(rep["output"]["file"]).convert("RGBA")).shape == ROUGH.shape
    assert (np.array(PILImage.open(src).convert("RGBA")) == ROUGH).all()
    custom = _json(run(RT.match_to_reference(src, reference_file=ref, output=f"{BASE}/custom")))
    assert custom["output"]["file"] == f"{BASE}/custom.png" and os.path.exists(f"{BASE}/custom.png")


def test_match_image_input_keeps_files_and_background(base_dir):
    src, ref = f"{BASE}/keep_in.png", f"{BASE}/keep_ref.png"
    ys, xs = np.nonzero(ROUGH[..., 3])
    tight = ROUGH[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # background must stay under 60% to be detected
    opaque = tight.copy()
    opaque[opaque[..., 3] == 0] = (90, 120, 90, 255)                     # a flat opaque background, as AI art has
    opaque[..., 3] = 255                                                  # the backdrop detector wants a fully opaque image
    PILImage.fromarray(opaque, "RGBA").save(src)
    PILImage.fromarray(FINISHED, "RGBA").save(ref)
    before = open(src, "rb").read()
    assert "in_place works on .aseprite" in run(RT.match_to_reference(src, reference_file=ref, in_place=True))
    assert open(src, "rb").read() == before
    rep = _json(run(RT.match_to_reference(src, reference_file=ref)))
    out = np.array(PILImage.open(rep["output"]["file"]).convert("RGBA"))
    bg = tight[..., 3] == 0
    assert (out[..., 3] == opaque[..., 3]).all() and (out[bg] == opaque[bg]).all()   # alpha and background kept
    assert (out != opaque).any()                                                       # colours moved
    again = run(RT.match_to_reference(src, reference_file=ref))
    assert again.startswith("Failed") and "already exists" in again


def test_match_never_writes_over_an_existing_layer(fresh):
    ref_before = pixels.read_image(fresh, 1, "ref")
    for kw in ({"output_layer": "ref"}, {"layer_name": "#1", "output_layer": "ref"}, {"output_layer": "#2"}):
        res = _match(fresh, **kw)
        assert isinstance(res, str) and res.startswith("Failed") and ("already exists" in res or "index path" in res), res
    assert (pixels.read_image(fresh, 1, "ref") == ref_before).all()
    assert set(pixels.list_layers(fresh)) == {"rough", "ref"}


@pytest.mark.parametrize("kw, text", [
    ({}, "give reference_file"),
    ({"reference_layer": "rough"}, "same layer"),
    ({"reference_layer": "nope"}, "nope"),
    ({"reference_layer": "ref", "region": "1,2"}, "region must be"),
    ({"reference_layer": "ref", "region": "100,100,5,5"}, "empty or outside"),
    ({"reference_layer": "ref", "reference_region": "x"}, "region must be"),
])
def test_compare_bad_input_is_an_error_message(doc, kw, text):
    res = run(RT.compare_to_reference(doc, layer_name="rough", **kw))
    assert isinstance(res, str) and res.startswith("Failed to compare") and text in res


@pytest.mark.parametrize("kw, text", [
    ({"mapping": "gold"}, "source:reference"),
    ({"mapping": "{bad"}, "not valid JSON"),
    ({"mapping": "[1]"}, "source:reference"),
    ({"mapping": "ghost:none"}, ""),
    ({"region": "a,b,c,d"}, "region must be"),
])
def test_match_bad_input_is_an_error_message(doc, kw, text):
    res = _match(doc, dry_run=True, **kw)
    if isinstance(res, list):                      # an unknown id in a mapping is tolerated: no crash, a report
        assert kw["mapping"] == "ghost:none"
    else:
        assert res.startswith("Failed to match") and text in res


def test_match_refuses_to_overwrite_by_accident(base_dir):
    path, png = f"{BASE}/single.aseprite", f"{BASE}/single_ref.png"
    pixels.create_sprite(path, ROUGH, "rough")
    PILImage.fromarray(FINISHED, "RGBA").save(png)
    assert "in_place needs layer_name" in run(RT.match_to_reference(path, reference_file=png, in_place=True))
    assert "must differ" in run(RT.match_to_reference(path, reference_file=png, layer_name="rough", output_layer="rough"))
    assert pixels.list_layers(path) == ["rough"]


def test_empty_sprite_and_missing_file_fail_cleanly(doc, base_dir):
    pixels.add_layer(doc, "blank")
    assert "no opaque pixels" in run(RT.compare_to_reference(doc, layer_name="blank", reference_layer="ref"))
    assert "no opaque pixels" in _match(doc, layer_name="blank")
    assert run(RT.compare_to_reference(f"{BASE}/missing.aseprite", reference_layer="ref")).startswith("Failed")


def test_short_materials_counts_the_long_tone_lists():
    from aseprite_mcp.tools.reference_tools import _short_materials
    tones = [[f"#{i:06x}", f"#{i + 1:06x}"] for i in range(2000)]
    mat = {"pixels_changed": 5, "palette": [{"from": "#000001", "to": "#000002"}], "merged_tones": tones, "kept_tones": ["#ffffff"]}
    out = _short_materials([mat])[0]
    assert out["merged_tones_count"] == 2000 and out["kept_tones_count"] == 1 and "merged_tones" not in out
    assert len(json.dumps(out)) < 1000
