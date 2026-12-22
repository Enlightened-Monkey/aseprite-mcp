"""Frame, cel, and tag tools added to animation.py."""
import json

import pytest
from conftest import ok, run

from aseprite_mcp.tools import animation, canvas, script


def test_add_frames(sprite):
    ok(run(animation.add_frames(sprite, 3, 100)))
    info = json.loads(run(animation.get_sprite_info(sprite)))
    assert info["frames"] == 4


def test_set_cel_opacity(sprite):
    ok(run(animation.set_cel_opacity(sprite, "body", 1, 200)))


def test_set_and_delete_tag(sprite):
    ok(run(animation.set_tag(sprite, "walk", 1, 3, "forward")))
    ok(run(animation.delete_tag(sprite, "walk")))
    info = json.loads(run(animation.get_sprite_info(sprite)))
    assert info["tags"] == []


def test_delete_tag_missing(sprite):
    result = run(animation.delete_tag(sprite, "nope"))
    assert "Tag not found" in result


def test_delete_frame(sprite):
    ok(run(animation.delete_frame(sprite, 4)))
    info = json.loads(run(animation.get_sprite_info(sprite)))
    assert info["frames"] == 3


def test_copy_frame_refuses_a_missing_target(sprite):
    before = json.loads(run(animation.get_sprite_info(sprite)))["frames"]
    for target in (before + 1, 0, -1):
        result = run(animation.copy_frame(sprite, 1, target))
        assert result.startswith("Failed") and f"Frame {target} out of range (sprite has {before} frame" in result
    result = run(animation.copy_frame(sprite, 1, 1))
    assert result.startswith("Failed") and "same" in result
    assert json.loads(run(animation.get_sprite_info(sprite)))["frames"] == before


FRAMES_LUA = """
local s = app.activeSprite
local g = s:newGroup() g.name = "hero"
local body = s:newLayer() body.name = "body" body.parent = g
local top = s.layers[1]
s:newEmptyFrame() s:newEmptyFrame()
local function dot(layer, frame, x)
    local i = Image(16, 16) i:drawPixel(x, 1, Color(255, 0, 0)) s:newCel(layer, frame, i, Point(0, 0))
end
dot(top, 1, 1) dot(body, 1, 2) dot(body, 2, 3) dot(body, 3, 4) dot(top, 3, 5)
s:saveAs(s.filename)
"""
DOTS_LUA = """
local s, o = app.activeSprite, {}
for f = 1, #s.frames do
    local i, p = Image(s.width, s.height), {}
    i:drawSprite(s, f)
    for x = 0, 15 do if app.pixelColor.rgbaA(i:getPixel(x, 1)) > 0 then p[#p + 1] = x end end
    o[#o + 1] = table.concat(p, "+")
end
print(table.concat(o, " "))
"""


@pytest.mark.parametrize("call, args, want", [
    ("copy_frame", (1, 1), "1+2 3 4+5"),                    # refused: used to empty the frame
    ("copy_frame", (1, 2), "1+2 1+2 4+5"),
    ("copy_frame", (1, 3, False), "1+2 3 4+5"),             # existing cels stay
    ("copy_frame", (1,), "1+2 3 4+5 1+2"),                  # appended: nothing left of the last frame
    ("propagate_frame_to_range", (1, 1, 3), "1+2 1+2 1+2"),
    ("duplicate_frame_range", (1, 2, 1), "1+2 3 4+5 1+2 3"),
])
def test_frame_copies_include_layers_inside_groups(base_dir, call, args, want):
    path = f"{base_dir}/frames_{call}_{len(args)}_{args[-1]}.aseprite"
    ok(run(canvas.create_canvas(16, 16, path)))
    ok(run(script.run_lua_script(FRAMES_LUA, path)))
    result = run(getattr(animation, call)(path, *args))
    assert result.startswith("Failed") == (args == (1, 1)), result
    assert run(script.run_lua_script(DOTS_LUA, path)).strip() == want
