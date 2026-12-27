"""A locked layer keeps its pixels whatever tool or script runs, and the file stays byte for byte.

The sprite (32x32), bottom to top: "art" (locked), "free", group "G" (locked) holding "inner", "top".
"""
import hashlib
import shutil

import numpy as np
import pytest
from conftest import BASE, run
from mcp.server.fastmcp.exceptions import ToolError

import aseprite_mcp.tools  # noqa: F401
from aseprite_mcp import mcp
from aseprite_mcp.core import lockguard, pixels
from aseprite_mcp.core.commands import AsepriteCommand

LUA = """
local function fill(w, h, r, g, b)
    local img = Image(w, h, ColorMode.RGB)
    img:clear(app.pixelColor.rgba(r, g, b, 255))
    return img
end
local spr = Sprite(32, 32)
local art = spr.layers[1]
art.name = "art"
spr:newCel(art, 1, fill(10, 10, 200, 40, 40), Point(4, 4))
local function add(name, img, x, y, parent)
    local l = spr:newLayer()
    l.name = name
    if parent then l.parent = parent end
    spr:newCel(l, 1, img, Point(x, y))
    return l
end
add("free", fill(8, 8, 40, 200, 40), 16, 16)
local g = spr:newGroup()
g.name = "G"
add("inner", fill(6, 6, 40, 40, 200), 22, 2, g)
add("top", fill(4, 4, 90, 90, 90), 2, 24)
art.isEditable = false
g.isEditable = false
spr:saveAs("%s")
print("OK")
"""
PIXEL = [{"x": 5, "y": 5, "color": "#00ff00"}]


def read(path):
    with open(path, "rb") as f:
        return f.read()


def call(tool, **args):
    return "\n".join(getattr(c, "text", "") for c in run(mcp.call_tool(tool, args)))


def lua(path, code):
    ok, out = AsepriteCommand.execute_lua_script_checked(
        "local spr = app.activeSprite\n" + code + "\nspr:saveAs(spr.filename)\nprint('OK')", path)
    assert ok, out


@pytest.fixture(scope="module")
def made(base_dir):
    path = f"{BASE}/locks.aseprite"
    ok, out = AsepriteCommand.execute_lua_script_checked(LUA % path)
    assert ok, out
    return path


@pytest.fixture
def sprite(made, tmp_path):
    path = f"{BASE}/{tmp_path.name}.aseprite"
    shutil.copy(made, path)
    return path


def locked_art(path):
    """{path: content} of the locked layers, as the guard sees them."""
    return {l["path"]: l["cels"] for l in lockguard.layers_of(read(path))[0] if l["locked"]}


def test_the_reader_sees_flags_groups_and_pixels(made):
    layers, frames = lockguard.layers_of(read(made))
    assert frames == 1 and lockguard.has_locked(made)
    assert [(l["path"], l["locked"]) for l in layers] == [("art", True), ("free", False), ("G/inner", True), ("top", False)]
    x, y, opacity, w, h, data, _ = layers[0]["cels"][1]
    assert (x, y, opacity, w, h) == (4, 4, 255, 10, 10) and data == hashlib.sha1(bytes((200, 40, 40, 255)) * 100).digest()


REFUSED = {
    "per-layer drawing": ("draw_pixels_at", dict(layer_name="art", frame_index=1, pixels=PIXEL)),
    "active-cel drawing": ("draw_pixels", dict(pixels=PIXEL)),
    "active-cel rectangle": ("draw_rectangle", dict(x=0, y=0, width=8, height=8, color="#00ff00", fill=True)),
    "index path with a zero": ("draw_pixels_at", dict(layer_name="#01", frame_index=1, pixels=PIXEL)),
    "layer in a locked group": ("draw_pixels_at", dict(layer_name="G/inner", frame_index=1, pixels=PIXEL)),
    "bare name in a locked group": ("draw_pixels_at", dict(layer_name="inner", frame_index=1, pixels=PIXEL)),
    "native command": ("invert_colors", dict(layer_name="art")),
    "native command, active layer": ("invert_colors", dict()),
    "batched shapes (pixel bridge)": ("paint_many", dict(layer="art", frame=1, ops_json=[{"op": "pixel", "x": 5, "y": 5, "color": "#00ff00"}])),
    "outline": ("outline_cel", dict(layer_name="art", frame_index=1, color="#000000")),
    "replace colour": ("replace_color", dict(layer_name="art", frame_index=1, from_color="#c82828", to_color="#00ff00")),
    "erase": ("erase_region", dict(layer_name="art", frame_index=1, x=4, y=4, width=4, height=4)),
    "organise: delete": ("organize_layers", dict(plan_json=[{"op": "delete", "layer": "art", "force": True}], accept_visual_change=True, dry_run=False)),
    "split": ("split_layer", dict(layer="art", boxes=[[4, 4, 4, 4]])),
    "delete a layer": ("delete_layer", dict(layer_name="art")),
    "delete a locked group": ("delete_layer", dict(layer_name="G")),
    "merge onto a locked layer": ("merge_layer_down", dict(layer_name="free")),
    "flatten": ("flatten_sprite", dict()),
    "scale the canvas": ("resize_canvas", dict(width=64, height=64)),
    "several scripts, a later one refused": ("squash_stretch", dict(layer_name="art", frame_index=1, amount=0.3, target_frame=3)),
    "path animation": ("animate_layer_path", dict(layer_name="art", start_frame=1, end_frame=4, dx=8, dy=0)),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_every_write_path_leaves_a_locked_layer_and_the_file_alone(sprite, case):
    tool, args = REFUSED[case]
    before = read(sprite)
    with pytest.raises(ToolError, match="locked"):
        call(tool, filename=sprite, **args)
    assert read(sprite) == before


@pytest.mark.parametrize("script", [
    "spr.layers[1]:cel(1).image:clear()",
    "spr:deleteLayer(spr.layers[1])",
    "spr.layers[1].isEditable = true spr.layers[1]:cel(1).image:clear()",
    "spr.layers[1]:cel(1).position = Point(0, 0)",
    "spr.layers[1].opacity = 100",
    "spr:newCel(spr.layers[1], 1, Image(2, 2, ColorMode.RGB), Point(0, 0))",
])
def test_run_lua_script_cannot_either(sprite, script):
    before = read(sprite)
    with pytest.raises(ToolError, match="layer 'art' is locked"):
        call("run_lua_script", filename=sprite,
             script=f"local spr = app.activeSprite {script} spr:saveAs(spr.filename) print('done')")
    assert read(sprite) == before
    with pytest.raises(ToolError, match="locked"):     # the path named only in the script
        call("run_lua_script", script=f'local spr = app.open("{sprite}") {script} spr:saveAs(spr.filename)')
    assert read(sprite) == before


def test_the_pixel_bridge_and_a_direct_call_are_guarded_too(sprite):
    before = read(sprite)
    with pytest.raises(ValueError, match="locked"):
        pixels.write_image(sprite, "art", 1, np.zeros((32, 32, 4), np.uint8))
    assert read(sprite) == before


def test_nothing_may_replace_a_file_with_locked_art(sprite, made):
    other = f"{BASE}/lock_other.aseprite"
    call("create_canvas", width=8, height=8, filename=other)
    before = read(sprite)
    for tool, args in (("copy_sprite", dict(filename=other, output_filename=sprite, overwrite=True)),
                       ("create_canvas", dict(width=4, height=4, filename=sprite)),
                       ("export_sprite", dict(filename=other, output_filename=sprite, format="aseprite"))):
        with pytest.raises(ToolError, match="locked"):
            call(tool, **args)
        assert read(sprite) == before, tool


def test_the_free_layers_work_as_before(sprite):
    art = locked_art(sprite)
    call("draw_pixels_at", filename=sprite, layer_name="free", frame_index=1, pixels=PIXEL)
    call("invert_colors", filename=sprite, layer_name="free")
    call("paint_many", filename=sprite, layer="top", frame=1, ops_json=[{"op": "pixel", "x": 3, "y": 25, "color": "#ff00ff"}])
    call("delete_layer", filename=sprite, layer_name="free")
    assert locked_art(sprite) == art and [l["path"] for l in lockguard.layers_of(read(sprite))[0]] == ["art", "G/inner", "top"]


def test_an_unlocked_file_is_not_touched_by_the_guard(sprite):
    call("set_layer", filename=sprite, layer_name="art", locked=False)
    call("set_layer", filename=sprite, layer_name="G", locked=False)
    assert not lockguard.has_locked(sprite)
    call("draw_pixels_at", filename=sprite, layer_name="art", frame_index=1, pixels=PIXEL)
    call("flatten_sprite", filename=sprite)
    assert len(lockguard.layers_of(read(sprite))[0]) == 1


def test_set_layer_locks_and_unlocks(sprite):
    assert "locked in" in call("set_layer", filename=sprite, layer_name="free", locked=True)
    with pytest.raises(ToolError, match="'free' is locked"):
        call("draw_pixels_at", filename=sprite, layer_name="free", frame_index=1, pixels=PIXEL)
    assert "unlocked in" in call("set_layer", filename=sprite, layer_name="free", locked=False)
    call("draw_pixels_at", filename=sprite, layer_name="free", frame_index=1, pixels=PIXEL)


def test_renaming_reordering_regrouping_and_copying_stay_allowed(sprite):
    art = list(locked_art(sprite).values())
    call("rename_layer", filename=sprite, layer_name="art", new_name="hero")
    call("duplicate_layer", filename=sprite, layer_name="hero", new_name="hero copy")
    call("reorder_layer", filename=sprite, layer_name="hero", position=3)
    call("organize_layers", filename=sprite, plan_json=[{"op": "rename", "layer": "hero", "name": "hero 2"}])
    assert all(c in locked_art(sprite).values() for c in art)


def test_duplicate_names_are_told_apart_by_content(sprite):
    call("rename_layer", filename=sprite, layer_name="free", new_name="art")
    call("draw_pixels_at", filename=sprite, layer_name="#2", frame_index=1, pixels=PIXEL)
    before = read(sprite)
    with pytest.raises(ToolError, match="locked"):
        call("draw_pixels_at", filename=sprite, layer_name="#1", frame_index=1, pixels=PIXEL)
    assert read(sprite) == before
    # an unlocked twin of the locked art does not stand in for it
    call("delete_layer", filename=sprite, layer_name="#2")
    call("duplicate_layer", filename=sprite, layer_name="#1", new_name="twin")
    with pytest.raises(ToolError, match="locked"):
        call("delete_layer", filename=sprite, layer_name="#1")


def test_frame_and_canvas_jobs_stay_allowed_and_keep_the_locked_pixels(sprite):
    def art():
        return lockguard.layers_of(read(sprite))[0][0]["cels"]

    first = art()[1]
    call("add_frame", filename=sprite)
    call("add_frames", filename=sprite, count=2)
    call("duplicate_frame_range", filename=sprite, start_frame=1, end_frame=2)
    call("copy_frame", filename=sprite, source_frame=1, target_frame=2)
    call("delete_frame", filename=sprite, frame_index=3)
    assert set(art().values()) == {first} and len(art()) == 5
    call("crop_canvas", filename=sprite, x=2, y=1, width=30, height=31)
    assert set(art().values()) == {(first[0] - 2, first[1] - 1, *first[2:])}
    call("set_color_mode", filename=sprite, mode="indexed")
    assert art()[1][:5] == (2, 3, 255, 10, 10)


def test_a_palette_change_cannot_repaint_an_indexed_locked_layer(sprite):
    call("set_color_mode", filename=sprite, mode="indexed")
    before = read(sprite)
    with pytest.raises(ToolError, match="locked"):
        call("set_palette", filename=sprite, colors=["#000000", "#111111", "#222222"])
    assert read(sprite) == before


def test_a_palette_replace_over_the_whole_sprite_is_refused(sprite):
    call("set_palette", filename=sprite, colors=["#000000", "#ffffff"])      # changes no pixel of an RGB sprite
    before = read(sprite)
    with pytest.raises(ToolError, match="locked"):
        call("quantize_to_palette", filename=sprite)
    assert read(sprite) == before
    call("quantize_to_palette", filename=sprite, layer_name="free")          # one free layer is fine


def test_a_locked_tilemap_layer_keeps_its_tiles(base_dir):
    path = f"{BASE}/lock_tiles.aseprite"
    call("create_canvas", width=16, height=16, filename=path)
    call("create_tilemap_layer", filename=path, layer_name="tiles", tile_width=8, tile_height=8)
    call("draw_on_tile", filename=path, layer_name="tiles", tile_index=1, pixels=[{"x": 1, "y": 1, "color": "#00ff00"}])
    call("set_tiles", filename=path, layer_name="tiles", frame_index=1, tiles=[{"col": 0, "row": 0, "tile_index": 1}])
    call("set_layer", filename=path, layer_name="tiles", locked=True)
    before = read(path)
    for tool, args in (("draw_on_tile", dict(tile_index=1, pixels=[{"x": 2, "y": 2, "color": "#ff0000"}])),
                       ("set_tiles", dict(frame_index=1, tiles=[{"col": 1, "row": 1, "tile_index": 1}]))):
        with pytest.raises(ToolError, match="locked"):
            call(tool, filename=path, layer_name="tiles", **args)
        assert read(path) == before, tool
