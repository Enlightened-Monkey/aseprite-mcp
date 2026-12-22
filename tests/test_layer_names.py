"""One layer-name rule for every tool that resolves, creates or writes a layer.

An index path or group path means exactly that layer; a bare name means the
TOP-LEVEL layer of that name. Reading accepts a single nested match when there
is no top-level one and refuses everything else with index paths; creating
tools reuse a top-level layer only and never touch a nested namesake. Result
layers sit above their source in its group and never overwrite anything.
"""
import json
import os

import numpy as np
import pytest

from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.tools import canvas, drawing, export, layers, organize, pixel_map, pixelart, structure_tools
from conftest import BASE, ok, run
from test_style import DARK, _disc

SENTINEL = (9, 8, 7, 255)


def _lua(path, script):
    success, out = AsepriteCommand.execute_lua_script(script, path)
    assert success, out
    return out


def _px(x=2, y=2, color=SENTINEL, size=24):
    arr = np.zeros((size, size, 4), np.uint8)
    arr[y, x] = color
    return arr


def _doc(name, art=None):
    """bottom 'art' (top level); group G holds 'twin' and 'art2'; 'hat' on top."""
    path = f"{BASE}/ln_{name}.aseprite"
    pixels.create_sprite(path, _disc(size=24, r=9, outline=DARK) if art is None else art, "art")
    _lua(path, """local spr = app.activeSprite
        local g = spr:newGroup(); g.name = "G"
        local a = spr:newLayer(); a.name = "twin"; a.parent = g
        local h = spr:newLayer(); h.name = "hat"
        spr:saveAs(spr.filename)""")
    return path


def test_extract_lineart_never_writes_over_a_namesake_in_another_group(base_dir):
    path = _doc("lineart")
    pixels.write_image(path, "G/twin", 1, _px())
    ok(run(structure_tools.extract_lineart(path, "art", target_layer="twin")))
    assert pixels.list_layers(path) == ["art", "G/twin", "hat", "twin"]            # a new top-level 'twin'
    assert (pixels.read_image(path, layer="twin")[..., 3] > 0).sum() > 30
    nested = pixels.read_image(path, layer="G/twin")
    assert (nested[..., 3] > 0).sum() == 1 and tuple(nested[2, 2]) == SENTINEL       # untouched


def test_write_image_create_with_a_bare_name_ignores_nested_namesakes(base_dir):
    path = _doc("bare")
    pixels.write_image(path, "G/twin", 1, _px())
    pixels.write_image(path, "twin", 1, _px(5, 5, (1, 1, 1, 255)), create=True)
    assert pixels.list_layers(path) == ["art", "G/twin", "hat", "twin"]
    assert tuple(pixels.read_image(path, layer="G/twin")[2, 2]) == SENTINEL
    assert tuple(pixels.read_image(path, layer="twin")[5, 5]) == (1, 1, 1, 255)
    with pytest.raises(ValueError, match="already exists"):                         # exclusive: top-level namesake
        pixels.write_image(path, "twin", 1, _px(), create=True, exclusive=True)
    pixels.write_image(path, "art2", 1, _px(), create=True, exclusive=True, above="G/twin")
    with pytest.raises(ValueError, match="already exists"):                         # exclusive: sibling in the group
        pixels.write_image(path, "art2", 1, _px(), create=True, exclusive=True, above="G/twin")


def test_creating_tools_use_the_same_rule(base_dir):
    path = _doc("tools")
    img = f"{BASE}/ln_tools.png"
    from PIL import Image
    Image.fromarray(_px(1, 1, (255, 0, 0, 255), 4), "RGBA").save(img)
    ok(run(canvas.set_layer(path, "twin", create_if_missing=True)))
    ok(run(export.import_image_as_layer(path, img, "twin")))
    assert pixels.list_layers(path).count("twin") == 1 and "G/twin" in pixels.list_layers(path)
    assert pixels.read_image(path, layer="G/twin")[..., 3].sum() == 0               # nested namesake never written
    assert pixels.read_image(path, layer="twin")[1, 1, 3] == 255
    ok(run(export.import_image_as_layer(path, img, "G/twin")))                      # a path is exactly that layer
    assert pixels.read_image(path, layer="G/twin")[1, 1, 3] == 255
    assert "not found" in run(canvas.set_layer(path, "nowhere"))


def test_ambiguous_names_are_refused_with_index_paths(base_dir):
    path = _doc("ambiguous")
    _lua(path, """local spr = app.activeSprite
        local g2 = spr:newGroup(); g2.name = "G2"
        local a = spr:newLayer(); a.name = "twin"; a.parent = g2
        spr:saveAs(spr.filename)""")
    with pytest.raises(ValueError, match=r"ambiguous.*#2/1.*#4/1"):               # two nested, none top-level
        pixels.read_image(path, layer="twin")
    assert "ambiguous" in run(drawing.draw_rectangle_at(path, "twin", 1, 0, 0, 2, 2, "#ffffff", True))
    pixels.write_image(path, "#2/1", 1, _px(), create=True)                          # an index path is exact
    pixels.write_image(path, "twin", 1, _px(3, 3), create=True)                      # creating: new top-level
    assert tuple(pixels.read_image(path, layer="twin")[3, 3]) == SENTINEL            # the top-level one wins now
    _lua(path, """local spr = app.activeSprite
        local t = spr:newLayer(); t.name = "twin"
        spr:saveAs(spr.filename)""")
    with pytest.raises(ValueError, match="ambiguous.*#5.*#6"):                       # two top-level
        pixels.write_image(path, "twin", 1, _px(), create=True)
    with pytest.raises(ValueError, match="ambiguous"):
        pixels.read_image(path, layer="twin")


def test_a_single_nested_match_is_accepted_for_reading_and_editing(base_dir):
    path = _doc("single")
    pixels.write_image(path, "twin", 1, _px())
    assert tuple(pixels.read_image(path, layer="G/twin")[2, 2]) == SENTINEL
    assert list(pixels.list_layers(path)) == ["art", "G/twin", "hat"]


def test_result_layers_keep_z_index_and_group_position(base_dir):
    path = _doc("zindex")
    ok(run(__import__("aseprite_mcp.tools.animation", fromlist=["x"]).add_frames(path, 1)))
    for f in (1, 2):
        pixels.write_image(path, "G/twin", f, _px())
    _lua(path, """local spr = app.activeSprite
        local l = spr.layers[2].layers[1]
        l:cel(1).zIndex = 3; l:cel(2).zIndex = -2
        spr:saveAs(spr.filename)""")
    res = pixels.write_result_layer(path, "twin fixed", 1, _px(4, 4), "G/twin")
    assert res["path"] == "#2/2"
    out = _lua(path, """local l = app.activeSprite.layers[2].layers[2]
        print("Z:" .. l.name .. ":" .. l:cel(1).zIndex .. ":" .. l:cel(2).zIndex)""")
    assert "Z:twin fixed:3:-2" in out


def test_pixel_map_new_layer_sits_above_its_source_in_the_group(base_dir):
    path = _doc("pmap")
    pixels.write_image(path, "G/twin", 1, _px())
    res = run(pixel_map.write_pixel_map(path, "G/twin", 1, 0, 0, ["a"], {"a": "#ffffff"}, new_layer="edited"))
    info = json.loads(res[0])
    assert info["path"] == "#2/2" and "shifted" in info["note"]
    assert pixels.list_layers(path) == ["art", "G/twin", "G/edited", "hat"]
    assert pixels.read_image(path, layer="G/twin")[0, 0, 3] == 0                    # the source stays untouched
    again = run(pixel_map.write_pixel_map(path, "G/twin", 1, 0, 0, ["a"], {"a": "#000000"}, new_layer="edited"))
    assert isinstance(again, str) and "already exists" in again                     # never overwrites a result
    assert tuple(pixels.read_image(path, layer="G/edited")[0, 0]) == (255, 255, 255, 255)


def test_match_to_reference_result_sits_above_its_source_in_the_group(base_dir):
    from test_reference_tools import FINISHED, ROUGH
    from aseprite_mcp.tools import reference_tools as RT
    path = f"{BASE}/ln_match.aseprite"
    pixels.create_sprite(path, FINISHED, "ref")
    _lua(path, """local spr = app.activeSprite
        local g = spr:newGroup(); g.name = "G"
        local a = spr:newLayer(); a.name = "rough"; a.parent = g
        local h = spr:newLayer(); h.name = "hat"
        spr:saveAs(spr.filename)""")
    pixels.write_image(path, "G/rough", 1, ROUGH)
    res = run(RT.match_to_reference(path, layer_name="G/rough", reference_layer="ref", output_layer="matched"))
    rep = json.loads(res[0])
    assert rep["output"]["path"] == "#2/2" and "shifted" in rep["output"]["note"]
    assert pixels.list_layers(path) == ["ref", "G/rough", "G/matched", "hat"]


def test_cleanup_sprite_refuses_to_overwrite_its_output_file(base_dir):
    src = f"{BASE}/ln_clean_src.png"
    out = f"{BASE}/ln_clean_out.aseprite"
    from PIL import Image
    Image.fromarray(_disc(size=24, r=9, outline=DARK), "RGBA").save(src)
    if os.path.exists(out):
        os.remove(out)
    first = run(pixelart.cleanup_sprite(src, output=out))
    assert isinstance(first, list) and os.path.exists(out)
    stamp = os.stat(out).st_mtime_ns
    again = run(pixelart.cleanup_sprite(src, output=out))
    assert isinstance(again, str) and "already exists" in again and os.stat(out).st_mtime_ns == stamp
    assert isinstance(run(pixelart.cleanup_sprite(src, output=out, overwrite=True)), list)


def test_organize_group_op_child_survives_deletion_of_its_old_group(base_dir):
    path = _doc("organize")
    pixels.write_image(path, "G/twin", 1, _px())
    ok(run(canvas.add_group(path, "K")))
    plan = [{"op": "group", "name": "H", "layers": ["G/twin"], "parent": "K"}, {"op": "delete", "layer": "G"},
            {"op": "rename", "layer": "G/twin", "name": "kept"}]   # the child is still there to be named
    res = json.loads(run(organize.organize_layers(path, json.dumps(plan), dry_run=False, accept_visual_change=True)))
    assert res["saved"], res
    assert pixels.list_layers(path) == ["art", "hat", "K/H/kept"]
    assert tuple(pixels.read_image(path, layer="K/H/kept")[2, 2]) == SENTINEL
    # a group made where its member already is stays inside the old group: deleting that group still needs force
    path = _doc("organize2")
    pixels.write_image(path, "G/twin", 1, _px())
    plan = [{"op": "group", "name": "H", "layers": ["G/twin"]}, {"op": "delete", "layer": "G"}]
    assert "force" in run(organize.organize_layers(path, json.dumps(plan), dry_run=False))


def test_organize_reports_saved_only_when_the_file_exists(base_dir):
    path = _doc("saved")
    out = f"{BASE}/ln_saved_copy.aseprite"
    if os.path.exists(out):
        os.remove(out)
    res = json.loads(run(organize.organize_layers(path, json.dumps([{"op": "show", "layer": "hat"}]),
                                                  dry_run=False, output=out)))
    assert res["saved"] == out and os.path.exists(out)


def test_duplicate_layer_stays_in_its_group(base_dir):
    path = _doc("dup")
    ok(run(layers.duplicate_layer(path, "G/twin", "copy")))
    assert pixels.list_layers(path) == ["art", "G/twin", "G/copy", "hat"]
