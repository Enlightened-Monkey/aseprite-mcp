"""Integration tests for the pixel-map tools (real Aseprite).

The fixture sprite has a full-canvas layer, a layer whose cel is smaller than
the canvas and offset from it, and a layer inside a group with an offset cel.
"""
import io
import json

import numpy as np
import pytest
from PIL import Image as PILImage

from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.pixelart import pixelmap as PM
from aseprite_mcp.tools import pixel_map as T
from conftest import BASE, run

W, H = 32, 24
RED, BLUE = (200, 40, 40, 255), (40, 40, 200, 255)

SETUP = """
local spr = app.activeSprite
local function cel(layer, w, h, x, y, fill)
    local img = Image(w, h, spr.colorMode)
    for py = 0, h - 1 do for px = 0, w - 1 do img:putPixel(px, py, fill) end end
    img:putPixel(0, 0, app.pixelColor.rgba(255, 255, 255, 255))
    spr:newCel(layer, spr.frames[1], img, Point(x, y))
end
local body = spr.layers[1]; body.name = "body"
cel(body, 8, 6, 2, 3, app.pixelColor.rgba(200, 40, 40, 255))
local small = spr:newLayer(); small.name = "small"
cel(small, 6, 5, 10, 7, app.pixelColor.rgba(40, 40, 200, 255))      -- smaller than the canvas, offset
local grp = spr:newGroup(); grp.name = "grp"
local kid = spr:newLayer(); kid.name = "kid"; kid.parent = grp
cel(kid, 5, 4, 20, 15, app.pixelColor.rgba(40, 200, 40, 255))
spr:saveAs(spr.filename)
"""


@pytest.fixture()
def sprite():
    path = f"{BASE}/pixel_map_{id(object())}.aseprite"
    pixels.create_sprite(path, np.zeros((H, W, 4), np.uint8), "body")
    ok, out = AsepriteCommand.execute_lua_script(SETUP, path)
    assert ok, out
    return path


def _rows(text):
    return [ln.split("|", 1)[1] for ln in text.splitlines() if "|" in ln and ln.split("|")[0].strip().isdigit()]


def _palette(text):
    return json.loads(text.split("keep characters stable): ")[1])


def _image(part):
    return PILImage.open(io.BytesIO(part.data))


def read(path, layer, x=0, y=0, w=W, h=H, palette=""):
    return run(T.read_pixel_map(path, layer, 1, x, y, w, h, palette))


@pytest.mark.parametrize("layer", ["body", "small", "grp/kid", "kid", ""])
def test_round_trip_changes_nothing(sprite, layer):
    before = pixels.read_image(sprite, 1, layer)
    text = read(sprite, layer)
    assert not text.startswith("Failed"), text
    res = run(T.write_pixel_map(sprite, layer or "body", 1, 0, 0, _rows(text), _palette(text)))
    if layer:
        assert json.loads(res)["changed"] == 0 and json.loads(res)["written"] is False
        assert (pixels.read_image(sprite, 1, layer) == before).all()


def test_offset_cel_reads_in_sprite_coordinates(sprite):
    text = read(sprite, "small", 8, 5, 10, 8)
    pal = {v: k for k, v in _palette(text).items()}
    rows = _rows(text)
    assert rows[2][2] == pal["#ffffff"]          # cel pixel (0,0) sits at sprite (10,7)
    assert rows[2][3] == pal["#2828c8"] and rows[0][0] == "."
    assert "x=8..17 y=5..12" in text


def test_write_into_group_layer_and_small_cel(sprite):
    res = run(T.write_pixel_map(sprite, "grp/kid", 1, 19, 14, ["ab", "b."], {"a": "#ff0000", "b": "#00ff0080"}))
    info, image = res
    assert json.loads(info)["changed"] == 4
    img = pixels.read_image(sprite, 1, "kid")
    assert tuple(img[14, 19]) == (255, 0, 0, 255) and tuple(img[15, 19]) == (0, 255, 0, 128)
    assert img[15, 20, 3] == 0 and tuple(img[16, 21]) == (40, 200, 40, 255)   # untouched part of the cel
    shot = _image(image)
    assert shot.width > 100 and shot.height > 50


def test_new_layer_keeps_original(sprite):
    orig = pixels.read_image(sprite, 1, "body")
    res = run(T.write_pixel_map(sprite, "body", 1, 2, 3, ["a"], {"a": "#123456"}, new_layer="edit"))
    assert json.loads(res[0])["layer"] == "edit"
    assert (pixels.read_image(sprite, 1, "body") == orig).all()
    edit = pixels.read_image(sprite, 1, "edit")
    assert tuple(edit[3, 2]) == (0x12, 0x34, 0x56, 255) and tuple(edit[5, 5]) == RED


def test_failed_write_changes_nothing(sprite):
    before = pixels.read_image(sprite, 1, "body")
    for rows, legend, msg in [(["ab", "a"], {"a": "#fff", "b": "#000"}, "equal width"),
                              (["az"], {"a": "#fff"}, "legend"),
                              (["aaaa"], {"a": "#fff"}, "does not fit")]:
        res = run(T.write_pixel_map(sprite, "body", 1, 30, 22, rows, legend)
                  if msg == "does not fit" else T.write_pixel_map(sprite, "body", 1, 0, 0, rows, legend))
        assert res.startswith("Failed") and msg in res
    assert run(T.write_pixel_map(sprite, "nope", 1, 0, 0, ["a"], {"a": "#fff"})).startswith("Failed")
    assert run(T.write_pixel_map(sprite, "", 1, 0, 0, ["a"], {"a": "#fff"})).startswith("Failed")
    assert (pixels.read_image(sprite, 1, "body") == before).all()


def test_read_errors_and_composite(sprite):
    assert "96x96" in run(T.read_pixel_map(sprite, "body", 1, 0, 0, 97, 4))
    assert run(T.read_pixel_map(sprite, "nope", 1, 0, 0, 4, 4)).startswith("Failed")
    assert run(T.read_pixel_map(sprite, "body", 9, 0, 0, 4, 4)).startswith("Failed")
    comp = read(sprite, "")
    assert 'layer "composite"' in comp and len(_palette(comp)) == 4   # red, blue, green, white
    assert len(_rows(comp)) == H


def test_replace_colors_region_and_connected(sprite):
    res = run(T.replace_colors_in_region(sprite, "body", 1, "0,0,32,24", json.dumps({"#c82828": "#00ff00"}), "4,5"))
    info, _ = res
    assert json.loads(info)["replaced"] == {"#c82828": 47}
    img = pixels.read_image(sprite, 1, "body")
    assert tuple(img[5, 5]) == (0, 255, 0, 255) and tuple(img[3, 2]) == (255, 255, 255, 255)
    res = run(T.replace_colors_in_region(sprite, "body", 1, "0,0,4,24", json.dumps({"#00ff00": "transparent"})))
    assert json.loads(res[0])["changed"] == 2 * 6 - 1     # columns 2..3 x rows 3..8, minus the white corner
    assert run(T.replace_colors_in_region(sprite, "body", 1, "0,0,4,4", "{}")).startswith("Failed")
    assert run(T.replace_colors_in_region(sprite, "body", 1, "0,0,4,4", '{"#fff": "#000"}', "9,9")).startswith("Failed")


def test_paint_many_writes_once_and_validates(sprite):
    ops = [{"op": "polygon", "points": [[12, 12], [18, 12], [15, 18]], "color": "#ffcc00", "outline": "#000000"},
           {"op": "line", "x0": 0, "y0": 23, "x1": 31, "y1": 23, "color": "#ffffff"},
           {"op": "fill", "x": 15, "y": 14, "color": "#ff00ff"}]
    info, image = run(T.paint_many(sprite, "small", 1, json.dumps(ops)))
    head = json.loads(info)
    assert head["ops"] == 3 and head["changed"] > 20
    img = pixels.read_image(sprite, 1, "small")
    assert tuple(img[12, 12]) == (0, 0, 0, 255) and tuple(img[14, 15]) == (255, 0, 255, 255)
    assert (img[23, :, 3] == 255).all()
    before = pixels.read_image(sprite, 1, "small")
    bad = run(T.paint_many(sprite, "small", 1, json.dumps(ops + [{"op": "pixel", "x": 99, "y": 0, "color": "#fff"}])))
    assert bad.startswith("Failed") and "op 3" in bad
    assert (pixels.read_image(sprite, 1, "small") == before).all()


def test_view_region_compare_layer_and_png(sprite, tmp_path):
    info, image = run(T.view_region(sprite, "body", 1, 0, 0, 16, 12, 0, "small"))
    assert json.loads(info)["scale"] == 32
    one = _image(run(T.view_region(sprite, "body", 1, 0, 0, 16, 12, 10))[1])
    two = _image(image)
    assert two.width > one.width and one.mode == "RGB"
    ref = tmp_path / "ref.png"
    PILImage.fromarray(np.full((H, W, 4), (9, 9, 9, 255), np.uint8)).save(ref)
    with_png = _image(run(T.view_region(sprite, "body", 1, 0, 0, 16, 12, 10, str(ref), False))[1])
    assert with_png.width > one.width
    assert run(T.view_region(sprite, "body", 1, 0, 0, 16, 12, 99)).startswith("Failed")
    assert run(T.view_region(sprite, "body", 1, 200, 200, 4, 4)).startswith("Failed")
    assert run(T.view_region(sprite, "body", 1, 0, 0, 4, 4, 0, "nope")).startswith("Failed")


def test_stable_characters_across_calls(sprite):
    first = read(sprite, "body", 0, 0, 16, 12)
    run(T.write_pixel_map(sprite, "body", 1, 0, 0, ["a"], {"a": "#abcdef"}))
    second = read(sprite, "body", 0, 0, 16, 12, json.dumps(_palette(first)))
    a, b = _palette(first), _palette(second)
    assert all(b[k] == v for k, v in a.items() if v in b.values())
    assert PM.parse_palette(json.dumps(b))


def _scratch(name, lua):
    path = f"{BASE}/pixel_map_{name}.aseprite"
    pixels.create_sprite(path, np.zeros((8, 8, 4), np.uint8), "body")
    ok, out = AsepriteCommand.execute_lua_script(lua, path)
    assert ok, out
    return path


PIXEL = '[{"op":"pixel","x":1,"y":1,"color":"#ffffff"}]'


def test_duplicate_layer_name_is_refused_not_guessed():
    path = _scratch("dupe", 'local spr = app.activeSprite; spr:newLayer().name = "body"; spr:saveAs(spr.filename)')
    before = open(path, "rb").read()
    res = run(T.paint_many(path, "body", 1, PIXEL))
    assert res.startswith("Failed") and "ambiguous" in res and "#1 'body'" in res and "#2 'body'" in res
    assert run(T.read_pixel_map(path, "body", 1, 0, 0, 4, 4)).startswith("Failed")
    assert open(path, "rb").read() == before
    assert json.loads(run(T.paint_many(path, "#2", 1, PIXEL))[0])["changed"] == 1   # an index path picks one


def test_failed_write_to_new_layer_leaves_the_file_alone():
    path = _scratch("indexed", 'local spr = app.activeSprite; app.command.ChangePixelFormat{ format = "indexed" }; spr:saveAs(spr.filename)')
    before = open(path, "rb").read()
    res = run(T.paint_many(path, "body", 1, PIXEL, new_layer="edit"))
    assert res.startswith("Failed") and "RGB" in res
    assert open(path, "rb").read() == before                    # no empty "edit" layer left behind


def test_painting_one_frame_leaves_linked_cels_alone():
    path = _scratch("linked", """
        local spr = app.activeSprite
        local l = spr.layers[1]
        spr:newCel(l, spr.frames[1], Image(8, 8, spr.colorMode), Point(0, 0))
        spr:newFrame(1)
        app.range.layers = {l}
        app.range.frames = {spr.frames[1], spr.frames[2]}
        app.command.LinkCels()
        l:cel(1).opacity = 128
        spr:saveAs(spr.filename)""")
    assert json.loads(run(T.paint_many(path, "body", 1, PIXEL))[0])["changed"] == 1
    assert pixels.read_image(path, 1, "body")[1, 1, 3] == 255
    assert pixels.read_image(path, 2, "body")[1, 1, 3] == 0     # frame 2 keeps its own picture
    ok, out = AsepriteCommand.execute_lua_script('print("OP", app.activeSprite.layers[1]:cel(1).opacity)', path)
    assert "OP\t128" in out                                     # the cel keeps its opacity


def test_in_place_paint_refuses_when_another_save_landed_after_the_read(sprite, monkeypatch):
    real = pixels.read_image

    def read_then_other_server_saves(*a, **k):
        img = real(*a, **k)
        monkeypatch.setattr(pixels, "read_image", real)
        theirs = img.copy()
        theirs[5, 4] = BLUE
        pixels.write_image(sprite, "body", 1, theirs)
        return img

    monkeypatch.setattr(pixels, "read_image", read_then_other_server_saves)
    out = run(T.paint_many(sprite, "body", 1, json.dumps([{"op": "pixel", "x": 3, "y": 4, "color": "#00ff00"}])))
    assert str(out).startswith("Failed") and "changed since it was read" in out
    now = pixels.read_image(sprite, 1, "body")
    assert tuple(now[5, 4]) == BLUE and tuple(now[4, 3]) != (0, 255, 0, 255)


def test_missing_file_is_named_when_the_layer_is_omitted(base_dir):
    for call in (lambda f: T.read_pixel_map(f), lambda f: T.view_region(f), lambda f: T.write_pixel_map(f, rows=["."])):
        out = run(call("no_such_sprite.aseprite"))
        assert "File no_such_sprite.aseprite not found (tried " in out and "No active sprite" not in out
