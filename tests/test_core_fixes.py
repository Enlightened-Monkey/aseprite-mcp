"""Core fixes: failed saves, tilemap layers, art outside the canvas, folder clean-up on signals."""
import os
import signal
import stat
import subprocess
import sys
import time

import numpy as np
import pytest
from conftest import BASE, run

import aseprite_mcp.tools  # noqa: F401
from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand, failed_save
from aseprite_mcp.tools import animation, canvas, drawing, layers, organize, pixel_map, quality, script, tilemap, transform

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sprite(name):
    path = f"{BASE}/{name}.aseprite"
    run(canvas.create_canvas(8, 8, path))
    run(canvas.add_layer(path, "top"))
    return path


def test_failed_save_text_is_recognised():
    assert failed_save('Error saving "/a/b.aseprite" file, it\'s read-onlyafter') == \
        "cannot write /a/b.aseprite: read-only file or folder"
    assert failed_save("Error saving file:\nCannot save file /a/b.png in the given location") == \
        "cannot write /a/b.png: read-only file or folder"
    assert failed_save("OK") is None


@pytest.fixture
def read_only(base_dir):
    path = _sprite("readonly")
    os.chmod(path, stat.S_IRUSR)
    yield path
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a user who is bound by file permissions")
def test_read_only_file_is_reported_by_every_save_path(read_only):
    for result in (
        run(canvas.add_layer(read_only, "zzz")),                                    # a Lua script saving
        run(pixel_map.paint_many(read_only, "top", 1, '[{"op":"pixel","x":1,"y":1,"color":"#fff"}]')),  # write_image
        run(organize.organize_layers(read_only, '[{"op":"rename","layer":"top","name":"q"}]', dry_run=False)),
        run(script.run_lua_script("app.activeSprite:newLayer() app.activeSprite:saveAs(app.activeSprite.filename)", read_only)),
    ):
        assert result.startswith(("Failed", "Script failed")) and "cannot write" in result and "read-only" in result, result
    ok, out = AsepriteCommand.execute_lua_script_checked(
        "app.activeSprite:saveAs(app.activeSprite.filename) print('OK')", read_only)
    assert not ok and out == f"cannot write {read_only}: read-only file or folder"


def _tilemap_sprite(name):
    path = _sprite(name)
    assert "Failed" not in run(tilemap.create_tilemap_layer(path, "tiles", 4, 4))
    return path


def test_pixel_tools_refuse_tilemap_layers(base_dir):
    path = _tilemap_sprite("tilemap_refusal")
    before = os.path.getsize(path), open(path, "rb").read()
    for result in (
        run(pixel_map.paint_many(path, "tiles", 1, '[{"op":"pixel","x":1,"y":1,"color":"#fff"}]')),
        run(pixel_map.read_pixel_map(path, "tiles", 1)),
        run(drawing.draw_pixels_at(path, "tiles", 1, [{"x": 1, "y": 1, "color": "#ffffff"}])),
        run(drawing.draw_rectangle_at(path, "tiles", 1, 0, 0, 3, 3, "#ffffff", True)),
    ):
        assert str(result).startswith("Failed") and "'tiles' is a tilemap layer" in str(result), result
    assert open(path, "rb").read() == before[1]


def test_more_tools_refuse_tilemap_layers(base_dir):
    path = _tilemap_sprite("tilemap_refusal2")
    run(canvas.add_frame(path))
    before = open(path, "rb").read()
    for result in (
        run(transform.flip_layer(path, "tiles", 1)),
        run(transform.rotate_layer(path, "tiles", 1, 90)),
        run(layers.duplicate_layer(path, "tiles", "tcopy")),
        run(animation.create_cel(path, "tiles", 2)),
        run(animation.tween_cel_scale_eased(path, "tiles", 1, 2, 1.0, 2.0)),
        run(quality.ensure_layers_present(path, ["tiles"])),
    ):
        assert str(result).startswith("Failed") and "tilemap layer" in str(result), result
    assert open(path, "rb").read() == before


def test_write_image_keeps_cel_pixels_outside_the_canvas(base_dir):
    path = _sprite("outside_canvas")
    lua = """
    local spr = app.activeSprite
    local img = Image(12, 12, ColorMode.RGB)
    for y = 0, 11 do for x = 0, 11 do img:putPixel(x, y, app.pixelColor.rgba(200, 0, 0, 255)) end end
    spr:newCel(spr.layers[2], 1, img, Point(-2, -3))
    spr:saveAs(spr.filename)"""
    assert "Script failed" not in run(script.run_lua_script(lua, path))
    new = np.zeros((8, 8, 4), np.uint8)
    new[0, 0] = (0, 0, 255, 255)
    pixels.write_image(path, "top", 1, new)
    probe = """
    local cel = app.activeSprite.layers[2]:cel(1)
    print(cel.position.x, cel.position.y, cel.image.width, cel.image.height)
    local p = cel.image:getPixel(0, 0)
    print(app.pixelColor.rgbaR(p), app.pixelColor.rgbaB(p))     -- art that sat outside the canvas
    local q = cel.image:getPixel(2, 3)
    print(app.pixelColor.rgbaR(q), app.pixelColor.rgbaB(q))     -- the new pixel at canvas (0, 0)
    local r = cel.image:getPixel(5, 5)
    print(app.pixelColor.rgbaA(r))                              -- canvas area is the new image: empty"""
    out = run(script.run_lua_script(probe, path)).split()
    assert out == ["-2", "-3", "12", "12", "200", "0", "0", "255", "0"], out


def test_pixel_tools_say_when_they_cut_art_outside_the_canvas(base_dir):
    from aseprite_mcp import mcp
    path = _sprite("outside_canvas_note")
    lua = """
    local spr = app.activeSprite
    local img = Image(12, 12, ColorMode.RGB)
    for y = 0, 11 do for x = 0, 11 do img:putPixel(x, y, app.pixelColor.rgba(200, 0, 0, 255)) end end
    spr:newCel(spr.layers[2], 1, img, Point(-2, -3))
    spr:saveAs(spr.filename)"""
    run(script.run_lua_script(lua, path))
    # 12x12 at (-2,-3) over an 8x8 canvas: 144 - (the 8x8 inside) = 80 opaque pixels outside
    out = run(mcp.call_tool("draw_pixels_at", dict(filename=path, layer_name="top", frame_index=1,
                                                   pixels=[{"x": 1, "y": 1, "color": "#00ff00"}])))[0].text
    assert out.startswith("Pixels drawn") and "Note: 80 opaque pixel(s) of 'top' lay outside the canvas and were cut off" in out, out
    again = run(mcp.call_tool("draw_pixels_at", dict(filename=path, layer_name="top", frame_index=1,
                                                     pixels=[{"x": 2, "y": 2, "color": "#00ff00"}])))[0].text
    assert "Note" not in again      # the cel is canvas-sized now: nothing more to cut


def test_user_folder_is_removed_on_sigterm_and_sigint():
    # a background job of a script inherits an ignored SIGINT: start from the usual handler
    code = ("import signal; signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from aseprite_mcp.core.commands import aseprite_env; import time\n"
            "print(aseprite_env()['ASEPRITE_USER_FOLDER'], flush=True)\ntime.sleep(30)")
    for sig, rc in ((signal.SIGTERM, -signal.SIGTERM), (signal.SIGINT, -signal.SIGINT)):
        p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT},
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        folder = p.stdout.readline().strip()
        assert os.path.isdir(folder)
        p.send_signal(sig)
        assert p.wait(timeout=10) == rc
        assert not os.path.exists(folder), sig
