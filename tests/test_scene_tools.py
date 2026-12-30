"""shade_volumes, check_grounding and vanishing_guides end to end through real Aseprite files.

The scene (64x48): a ledge (top at y = 40, ending at x = 40); group "hero" holds "body" (a 24x16 block on two 6 px
legs, standing on the ledge) with an empty "blank" layer; "post" is a thin bar in front; group "kept" is locked.
"""
import hashlib
import json
import os
import shutil

import numpy as np
import pytest
from conftest import BASE, run
from mcp.server.fastmcp.exceptions import ToolError

from aseprite_mcp import mcp
from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.tools import perspective_tools as P
from aseprite_mcp.tools import scene_tools as S

DIR = f"{BASE}/scene_craft"
RAMP = "#301830,#602838,#a04848,#d87858,#f8b080"
FORMS = json.dumps([{"kind": "ellipsoid", "center": [22, 24], "radii": [13, 10]},
                    {"kind": "capsule", "from": [15, 30], "to": [15, 40], "radii": [3, 3], "separate": True},
                    {"kind": "capsule", "from": [29, 30], "to": [29, 40], "radii": [3, 3], "separate": True}])

LUA = """
local spr = Sprite(64, 48)
local function paint(layer, boxes)
    local img = Image(64, 48, ColorMode.RGB)
    for _, b in ipairs(boxes) do
        for y = b[2], b[2] + b[4] - 1 do
            for x = b[1], b[1] + b[3] - 1 do img:putPixel(x, y, app.pixelColor.rgba(b[5], b[6], b[7], b[8] or 255)) end
        end
    end
    spr:newCel(layer, 1, img, Point(0, 0))
end
local function add(name, parent)
    local l = spr:newLayer()
    l.name = name
    if parent then l.parent = parent end
    return l
end
spr.layers[1].name = "ledge"
paint(spr.layers[1], { {0, 40, 40, 8, 90, 70, 60} })
local hero = spr:newGroup()
hero.name = "hero"
paint(add("body", hero), { {10, 16, 24, 16, 200, 120, 100}, {12, 32, 6, 8, 200, 120, 100}, {26, 32, 6, 8, 200, 120, 100},
                           {9, 20, 1, 4, 200, 120, 100, 128} })
add("blank", hero)
paint(add("post"), { {20, 8, 3, 20, 40, 40, 60} })
local kept = spr:newGroup()
kept.name = "kept"
paint(add("seal", kept), { {50, 2, 8, 8, 1, 2, 3} })
kept.isEditable = false
spr:saveAs("%s")
print("OK")
"""


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def reply(result):
    assert isinstance(result, list), result
    assert result[1].data[:4] == b"\x89PNG"
    return json.loads(result[0])


@pytest.fixture(scope="module")
def scene(base_dir):
    os.makedirs(DIR, exist_ok=True)
    path = f"{DIR}/scene.aseprite"
    ok, out = AsepriteCommand.execute_lua_script_checked(LUA % path)
    assert ok, out
    return path


@pytest.fixture
def sprite(scene, tmp_path):
    path = f"{DIR}/{tmp_path.name}.aseprite"
    shutil.copy(scene, path)
    return path


def hexes(img):
    return {"#%02x%02x%02x" % tuple(c) for c in img[img[..., 3] > 0][:, :3]}


def test_shading_goes_on_a_new_layer_with_the_silhouettes_alpha(sprite):
    source = pixels.read_image(sprite, layer="hero/body")
    out = f"{DIR}/shade.png"
    res = reply(run(S.shade_volumes(sprite, "body", FORMS, RAMP, "1,-0.5,0.8", occluders='["post"]',
                                    creases='[{"points": [[14, 26], [30, 26]]}]', output_path=out)))
    shaded = pixels.read_image(sprite, layer=res["path"])
    assert res["layer"] == "shaded" and res["picture"] == out and os.path.exists(out)
    assert np.array_equal(shaded[..., 3], source[..., 3]) and hexes(shaded) <= set(RAMP.split(","))
    assert np.array_equal(pixels.read_image(sprite, layer="hero/body"), source)
    assert res["pixels"] == int((source[..., 3] > 0).sum()) and res["uncovered_px"] > 0
    assert sum(t["share"] for t in res["tones"]) == pytest.approx(1, abs=0.01) and len(res["tones"]) == 5
    assert "hero/shaded" in [p for p, _, _ in pixels.layer_flags(sprite)]
    before = digest(sprite)
    assert "already exists" in run(S.shade_volumes(sprite, "body", FORMS, RAMP)) and digest(sprite) == before
    again = reply(run(S.shade_volumes(sprite, "hero/body", FORMS, RAMP, [1, -0.5, 0.8], occluders="post",
                                      creases='[{"points": [[14, 26], [30, 26]]}]', output_layer="again")))
    assert np.array_equal(pixels.read_image(sprite, layer=again["path"]), shaded)


def test_fewer_tones_take_a_spread_of_the_ramp(sprite):
    res = reply(run(S.shade_volumes(sprite, "body", FORMS, RAMP, tones=3)))
    assert [t["color"] for t in res["tones"]] == ["#301830", "#a04848", "#f8b080"]


@pytest.mark.parametrize("args, match", [
    (dict(forms="[{"), "not valid JSON"),
    (dict(forms='[{"kind": "ellipsoid", "center": [1, 1], "radii": [2, 2], "size": 3}]'), "unknown key"),
    (dict(ramp="#ffffff"), "3-12"),
    (dict(ramp="#000000,#111111,nope"), "3-12"),
    (dict(tones=9), "tones must be"),
    (dict(light="up"), "light"),
    (dict(layer_name="blank"), "empty"),
    (dict(layer_name="hero"), "group"),
    (dict(layer_name="nobody"), "not found"),
    (dict(occluders="body"), "itself"),
    (dict(creases='[{"points": [[1, 1]]}]'), "points"),
    (dict(layer_name="seal"), "locked group"),
    (dict(output_layer="kept/x", layer_name="seal"), "locked group"),
])
def test_bad_input_is_named_and_the_file_is_left_alone(sprite, args, match):
    before = digest(sprite)
    result = run(S.shade_volumes(sprite, **{"layer_name": "body", "forms": FORMS, "ramp": RAMP, **args}))
    assert isinstance(result, str) and result.startswith("Failed") and match in result, result
    assert digest(sprite) == before


def test_an_unwritable_picture_path_stops_before_anything_is_written(sprite):
    before, bad = digest(sprite), f"{sprite}/x.png"      # a "folder" that is a file
    for result in (run(S.shade_volumes(sprite, "body", FORMS, RAMP, output_path=bad)),
                   run(P.vanishing_guides(sprite, 20, '{"a": [60, 20]}', output_path=bad))):
        assert result.startswith("Failed to save the picture"), result
    with pytest.raises(ToolError, match="Unknown argument"):
        run(mcp.call_tool("shade_volumes", {"filename": sprite, "layer_name": "body", "forms": FORMS, "colours": RAMP}))
    assert digest(sprite) == before


def test_a_figure_on_the_ledge_stands(sprite):
    before = digest(sprite)
    res = reply(run(S.check_grounding(sprite, "hero", "ledge", output_path=f"{DIR}/ground.png")))
    assert res["pass"] and [f["span"] for f in res["feet"]] == [[12, 17], [26, 31]] and os.path.exists(res["picture"])
    boxed = reply(run(S.check_grounding(sprite, '["body"]', '["ledge", "hero"]', feet="[[26, 30, 6, 12]]")))
    assert boxed["pass"] and len(boxed["feet"]) == 1          # the figure inside a ground group is not its own ground
    assert digest(sprite) == before


def test_a_foot_over_the_edge_is_caught_and_the_move_makes_it_pass(sprite):
    def shift(dx, dy):
        img = pixels.read_image(sprite, layer="hero/body")
        pixels.write_image(sprite, "hero/body", 1, np.roll(img, (dy, dx), axis=(0, 1)))

    shift(11, 0)                                                # the right leg is now 37-42, the ledge ends at 39
    res = reply(run(S.check_grounding(sprite, "body", "ledge")))
    assert not res["pass"] and res["feet"][1]["verdict"] == "partly over the edge" and res["shared_move"]
    shift(*res["shared_move"])
    assert reply(run(S.check_grounding(sprite, "body", "ledge")))["pass"]


def test_grounding_without_feet_or_ground_is_a_plain_no(sprite):
    none = reply(run(S.check_grounding(sprite, "blank", "ledge")))
    air = reply(run(S.check_grounding(sprite, "body", "blank")))
    assert not none["pass"] and "no feet" in none["verdict"] and not air["pass"] and "no ground" in air["verdict"]
    assert run(S.check_grounding(sprite, "body", "nowhere")).startswith("Failed to check grounding")
    for feet in ("[[1, 2]]", "[[true, 2, 3, 4]]", "[[1000000000000000000000000000000, 0, 4, 4]]", '{"a": 1}'):
        assert run(S.check_grounding(sprite, "body", "ledge", feet=feet)).startswith("Failed to check grounding: feet"), feet
    assert run(S.check_grounding(sprite, "body", "ledge", search=99)).startswith("Failed")
    assert run(S.check_grounding(f"{DIR}/nope.aseprite", "body", "ledge")).startswith("Failed")


@pytest.mark.parametrize("horizon, drawn", [(47.3, True), (-0.4, True), (47.5, False), (-0.6, False)])
def test_the_horizon_warning_agrees_with_what_is_drawn(sprite, horizon, drawn):
    res = reply(run(P.vanishing_guides(sprite, horizon, '{"a": {"at": [200, 20], "level": false}}')))
    assert (res["pixels"] > 0) == drawn and any("was not drawn" in w for w in res["warnings"]) != drawn


def test_vanishing_guides_go_on_their_own_layer_and_measure_edges(sprite):
    art = pixels.read_image(sprite)
    edges = json.dumps([{"edge": [0, 46, 30, 33], "to": "main"}, {"edge": [0, 40, 40, 40], "to": "main"}])
    res = reply(run(P.vanishing_guides(sprite, 20, '{"main": [60, 20]}', through="[[0, 46], [0, 12]]", edges=edges,
                                       output_path=f"{DIR}/vanishing.png")))
    assert res["layer"] == "guides" and res["pixels"] > 100 and res["edges_checked"] == 2 and res["warnings"] == []
    assert not res["pass"] and [m["edge"] for m in res["misses"]] == [[0, 40, 40, 40]] and os.path.exists(res["picture"])
    guides = pixels.read_image(sprite, layer="guides")
    assert int((guides[..., 3] > 0).sum()) == res["pixels"]
    pixels.write_image(sprite, "guides", 1, np.zeros_like(guides), expect=guides)
    assert np.array_equal(pixels.read_image(sprite), art)       # nothing else was touched
    more = reply(run(P.vanishing_guides(sprite, 30, '{"main": [600, 20]}')))
    assert "off the horizon" in more["warnings"][0] and not more["pass"] and "nothing was judged" in more["verdict"]


@pytest.mark.parametrize("args, match", [
    (dict(layer_name="post"), "holds art"),
    (dict(layer_name="hero"), "group"),
    (dict(layer_name="kept/seal"), "locked"),
    (dict(points="{}"), "vanishing points"),
    (dict(points="[1, 2"), "not valid JSON"),
    (dict(edges='[{"edge": [1, 2, 3, 4], "to": "other"}]'), "must name"),
    (dict(frame_index=9), "Frame"),
])
def test_vanishing_guides_refuse_and_leave_the_file_alone(sprite, args, match):
    before = digest(sprite)
    result = run(P.vanishing_guides(sprite, **{"horizon": 20, "points": '{"a": [60, 20], "b": [-9, 20]}', **args}))
    assert isinstance(result, str) and result.startswith("Failed") and match in result, result
    assert digest(sprite) == before
