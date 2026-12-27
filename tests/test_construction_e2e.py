"""The construction workflow through the MCP layer: a box drawn along perspective guides passes the strict checks in its camera
and fails them when the art is spoilt; a block_out jar with bands passes the pixel check (synthetic colours only)."""
import json

import numpy as np
import pytest

from aseprite_mcp import mcp
from aseprite_mcp.core import pixels
from conftest import BASE, run

BAND = "#2A1B22"


def call(tool, **args):
    return [getattr(c, "text", "") for c in run(mcp.call_tool(tool, args))][0]


def _box():
    path = f"{BASE}/construction_box.aseprite"
    pixels.create_sprite(path, np.zeros((90, 100, 4), np.uint8), "bg")
    call("draw_iso_box", filename=path, layer_name="box", x=50, y=60, right=14, left=12, height=18, color="#8A5A32")
    call("outline_sprite", filename=path, layer_name="box", style="black", output_layer="outline")
    return path


def test_a_box_drawn_along_the_guides_passes_both_checks_in_its_camera():
    path = _box()
    seen = json.loads(call("inspect_pixels", filename=path))
    assert seen["pass"] is True and all(c["fix"] == 0 for c in seen["counts"].values()), seen["counts"]
    persp = json.loads(call("check_perspective", filename=path, camera="iso"))
    assert persp["pass"] is True and persp["edges_checked"] >= 6 and persp["misses"] == [], persp
    assert json.loads(call("check_perspective", filename=path, camera="30,35"))["pass"] is False   # the other camera is a real test


def test_the_checks_fail_when_the_art_is_spoilt():
    path = _box()
    # a line with the wrong rise (0.3 px per px against the camera's 0.5), the fault the checks exist for
    call("draw_line_at", filename=path, layer_name="outline", frame_index=1, x1=30, y1=50, x2=70, y2=38, color=BAND)
    persp = json.loads(call("check_perspective", filename=path, camera="iso"))
    assert persp["pass"] is False and persp["misses"], persp
    # a grey pixel on the left face whose colour no line between its neighbours explains
    path = _box()
    call("draw_pixels_at", filename=path, layer_name="outline", frame_index=1, pixels=[{"x": 40, "y": 50, "color": "#AEB6A6"}])
    seen = json.loads(call("inspect_pixels", filename=path))
    assert seen["pass"] is False and seen["counts"]["stray_pixel"]["fix"] >= 1, seen["counts"]


def test_the_camera_that_recognize_perspective_returns_can_be_passed_back_as_it_is():
    path = _box()
    cam = json.loads(call("recognize_perspective", filename=path))["camera"]
    assert isinstance(cam, dict)
    assert json.loads(call("check_perspective", filename=path, camera=cam))["pass"] is True
    jar = {"kind": "cup", "name": "jar", "radius": 12, "radius_top": 14, "height": 20, "wall": 2, "color": "#8A5A32"}
    assert json.loads(call("block_out", filename=path, camera=cam, solids=[jar]))["camera"]["slope_right"] == pytest.approx(0.5, abs=0.01)


def test_a_blocked_out_jar_with_a_band_passes_the_pixel_check():
    path = f"{BASE}/construction_jar.aseprite"
    pixels.create_sprite(path, np.zeros((70, 70, 4), np.uint8), "bg")
    jar = {"kind": "cup", "name": "jar", "radius": 12, "radius_top": 14, "height": 20, "wall": 2, "color": "#8A5A32"}
    blk = json.loads(call("block_out", filename=path, camera="iso", solids=[jar]))
    res = json.loads(call("draw_on_face", filename=path, camera="iso", solid=blk["solids"][0], face="side", layer_name="band",
                          origin=",".join(map(str, blk["origin"])), marks=[{"type": "line", "from": [0, 8], "to": [60, 8], "color": BAND}]))
    assert res["pixels"] > 20
    seen = json.loads(call("inspect_pixels", filename=path))
    assert seen["pass"] is True, seen["counts"]
