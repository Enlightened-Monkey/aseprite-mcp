"""Integration tests for the perspective tools (real Aseprite for the guide tool)."""
import json
import os

import numpy as np
import pytest
from PIL import Image

from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.pixelart.camera import Camera
from aseprite_mcp.tools import perspective_tools as T
from conftest import BASE, run
from unit.test_perspective import box


@pytest.fixture(scope="module")
def chest_png():
    path = f"{BASE}/persp_box.png"
    Image.fromarray(box(Camera(30, 45))).save(path)
    return path


def test_recognize_returns_json_and_a_picture(chest_png):
    out = f"{BASE}/persp_overlay.png"
    text, picture = run(T.recognize_perspective(chest_png, output_path=out))
    res = json.loads(text)
    assert abs(res["camera"]["elevation"] - 30) <= 2 and abs(res["camera"]["yaw"] - 45) <= 2
    assert res["parallel"] and res["confidence_label"] in ("high", "medium") and res["families"]["right"]["evidence"]
    assert picture.data[:4] == b"\x89PNG" and os.path.exists(out) and res["picture"] == out


def test_recognize_region_keeps_full_image_coordinates(chest_png):
    full = json.loads(run(T.recognize_perspective(chest_png))[0])
    part = json.loads(run(T.recognize_perspective(chest_png, region="40,0,200,200"))[0])
    xs = [e["from"][0] for f in part["families"].values() for e in f.get("evidence", [])]
    assert xs and min(xs) >= 39 and len(full["families"]["right"]["evidence"]) >= len(part["families"]["right"]["evidence"])
    assert run(T.recognize_perspective(chest_png, region="900,900,5,5")).startswith("Failed to recognise")


def test_check_lists_the_misses_of_a_wrong_camera(chest_png):
    ok = json.loads(run(T.check_perspective(chest_png, "30,45"))[0])
    assert ok["pass"] and ok["misses"] == [] and ok["edges_checked"] >= 2
    wrong = json.loads(run(T.check_perspective(chest_png, "30,35"))[0])   # same sprite, a camera that turns the box 10 degrees
    assert not wrong["pass"] and wrong["misses"] and {"from", "to", "slope", "expected_slope", "drift_px"} <= set(wrong["misses"][0])
    assert run(T.check_perspective(chest_png, "not a camera")).startswith("Failed to check")
    assert run(T.check_perspective(f"{BASE}/nope.png")).startswith("Failed")


def test_guides_go_on_their_own_layer_and_leave_art_alone():
    path = f"{BASE}/persp_guides.aseprite"
    art = np.zeros((64, 64, 4), np.uint8)
    art[20:40, 20:40] = (200, 100, 50, 255)
    pixels.create_sprite(path, art, "art")
    res = json.loads(run(T.draw_perspective_guides(
        path, "iso", points="[[10, 50]]", box='{"x": 30, "y": 60, "width": 20, "depth": 10, "height": 12}', ellipses="[[32, 12, 16]]")))
    assert res["layer"] == "guides" and res["pixels"] > 150 and res["camera"]["string"] == "30,45"
    assert (pixels.read_image(path, layer="art") == art).all()
    guides = pixels.read_image(path, layer="guides")
    assert (guides[..., 3] > 0).sum() == res["pixels"]
    again = json.loads(run(T.draw_perspective_guides(path, "iso", points=[[10, 50]])))   # a list is accepted as well
    assert again["pixels"] == 0   # the same guides are not drawn twice
    for bad in (dict(points=""), dict(box='{"x": 1}'), dict(points="[[1,2]", camera="x")):
        assert run(T.draw_perspective_guides(path, **bad)).startswith("Failed to draw guides")


def test_guides_are_refused_on_a_layer_with_art_and_do_not_contaminate_a_read():
    path = f"{BASE}/persp_guides2.aseprite"
    art = np.zeros((90, 100, 4), np.uint8)
    art[:84, :86] = box(Camera(30, 45))
    pixels.create_sprite(path, art, "body")
    r = run(T.draw_perspective_guides(path, "iso", points="[[10, 50]]", layer_name="body"))
    assert r.startswith("Failed to draw guides") and "already holds art" in r
    assert (pixels.read_image(path, layer="body") == art).all()
    clean = json.loads(run(T.recognize_perspective(path))[0])
    json.loads(run(T.draw_perspective_guides(path, "iso", points="[[10, 50]]", box='{"x": 50, "y": 80, "width": 20, "depth": 10, "height": 10}')))
    seen = json.loads(run(T.recognize_perspective(path))[0])        # the guide layer is visible now
    assert "warning" in seen and "warning" not in clean
    assert abs(seen["camera"]["elevation"] - clean["camera"]["elevation"]) < 1 and abs(seen["camera"]["yaw"] - clean["camera"]["yaw"]) < 1   # blanked guide pixels leave small holes, nothing more
    assert "warning" in json.loads(run(T.check_perspective(path, "iso"))[0])
    assert "warning" not in json.loads(run(T.recognize_perspective(path, layer_name="body"))[0])


def test_guides_are_left_out_of_a_read_only_when_a_visible_guide_layer_exists():
    art = np.zeros((90, 100, 4), np.uint8)
    art[:84, :86] = box(Camera(30, 45))
    gold = (255, 220, 60, 255)   # exactly a guide colour, but this is art
    art[30:36, 30:36] = gold
    plain = f"{BASE}/persp_gold.aseprite"
    pixels.create_sprite(plain, art, "body")
    seen = json.loads(run(T.check_perspective(plain, "iso"))[0])
    assert "warning" not in seen                                 # no guide layer: nothing blanked, the gold stays art
    assert (pixels.read_image(plain)[30:36, 30:36] == gold).all()
    ase = f"{BASE}/persp_guides.ase"                             # .ase is read like .aseprite
    pixels.create_sprite(ase, art, "body")
    json.loads(run(T.draw_perspective_guides(ase, "iso", points="[[10, 50]]")))
    assert "warning" in json.loads(run(T.recognize_perspective(ase))[0])
    pixels.hide_layers_except(ase, "body")
    assert "warning" not in json.loads(run(T.recognize_perspective(ase))[0])   # hidden guides are not read at all


def test_region_results_stay_in_full_image_pixels_also_for_outside_window_edges(chest_png):
    full = json.loads(run(T.check_perspective(chest_png, "30,20"))[0])
    part = json.loads(run(T.check_perspective(chest_png, "30,20", region="40,10,200,200"))[0])
    ends = [tuple(e["to"]) for e in full["outside_window"]["edges"]]
    assert (78.9, 21.3) in ends and (78.9, 21.3) in [tuple(e["to"]) for e in part["outside_window"]["edges"]]


def test_region_and_camera_text_may_arrive_as_a_list_through_the_server(chest_png):
    from aseprite_mcp import mcp
    text = run(mcp.call_tool("check_perspective", {"filename": chest_png, "region": [40, 10, 200, 200]}))[0].text
    assert "edges_checked" in text


def test_guides_check_everything_before_they_touch_the_file():
    path = f"{BASE}/persp_guides_first.aseprite"
    pixels.create_sprite(path, np.zeros((64, 64, 4), np.uint8), "art")
    for bad in (dict(points="[[10, 50]]", frame_index=9), dict(points="[[1]]"), dict(box='{"x": 1, "y": 2, "width": 3, "depth": 4, "height": "tall"}')):
        assert run(T.draw_perspective_guides(path, "iso", **bad)).startswith("Failed to draw guides"), bad
        assert pixels.list_layers(path) == ["art"]   # no empty guide layer was left behind
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'app.command.ChangePixelFormat{format="gray"} app.activeSprite:saveAs(app.activeSprite.filename)', path)
    assert ok, out
    assert run(T.draw_perspective_guides(path, "iso", points="[[10, 50]]")).startswith("Failed to draw guides")
    assert pixels.list_layers(path) == ["art"]


def test_guides_are_refused_on_a_locked_layer():
    path = f"{BASE}/persp_guides_locked.aseprite"
    pixels.create_sprite(path, np.zeros((64, 64, 4), np.uint8), "guides")
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'app.activeSprite.layers[1].isEditable = false app.activeSprite:saveAs(app.activeSprite.filename)', path)
    assert ok, out
    msg = run(T.draw_perspective_guides(path, "iso", points="[[10, 50]]"))
    assert msg.startswith("Failed to draw guides") and "is locked" in msg
    assert (pixels.read_image(path, layer="guides")[..., 3] == 0).all()


def test_guides_are_never_painted_on_a_flat_image(tmp_path):
    png = str(tmp_path / "flat.png")
    Image.fromarray(np.full((40, 40, 4), 200, np.uint8), "RGBA").save(png)
    before = open(png, "rb").read()
    result = run(T.draw_perspective_guides(png, points="[[10,20]]"))
    assert result.startswith("Invalid file") and ".aseprite files only" in result, result
    assert open(png, "rb").read() == before
