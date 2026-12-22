"""Layer management tools (layers.py)."""
from conftest import ok, run

from aseprite_mcp.tools import canvas, drawing, layers


def test_rename_layer(sprite):
    ok(run(canvas.add_layer(sprite, "detail")))
    ok(run(drawing.draw_ellipse_at(sprite, "detail", 1, 16, 16, 6, 4, "#306230", True)))
    ok(run(layers.rename_layer(sprite, "detail", "shade")))


def test_duplicate_layer(sprite):
    result = ok(run(layers.duplicate_layer(sprite, "shade")))
    assert "shade copy" in result


def test_set_layer_blend_mode(sprite):
    ok(run(layers.set_layer_blend_mode(sprite, "shade copy", "multiply")))


def test_set_layer_blend_mode_rejects_unknown(sprite):
    result = run(layers.set_layer_blend_mode(sprite, "shade copy", "nonsense"))
    assert result.startswith("Unknown blend mode")


def test_reorder_layer(sprite):
    ok(run(layers.reorder_layer(sprite, "shade copy", 1)))


def test_merge_layer_down(sprite):
    ok(run(layers.merge_layer_down(sprite, "body")))


def test_delete_layer(sprite):
    ok(run(layers.delete_layer(sprite, "shade")))


def test_flatten_sprite(sprite):
    ok(run(layers.flatten_sprite(sprite)))


def test_art_in_a_hidden_group_stays_hidden_when_read_or_flattened(base_dir):
    import json
    from aseprite_mcp.tools import canvas, pixel_read, script
    path = f"{base_dir}/hidden_group.aseprite"
    ok(run(canvas.create_canvas(16, 16, path)))
    ok(run(script.run_lua_script("""
local s = app.activeSprite
local outer, inner = s:newGroup(), s:newGroup()
inner.parent = outer
local art, shown = s:newLayer(), s:newLayer()
art.parent = inner
local function fill(layer, x, w, c) local i = Image(w, 16) i:clear(c) s:newCel(layer, 1, i, Point(x, 0)) end
fill(art, 0, 8, Color(255, 0, 0)) fill(shown, 8, 8, Color(0, 0, 255))
outer.isVisible = false
s:saveAs(s.filename)""", path)))
    alpha = lambda: [p["a"] for p in json.loads(run(pixel_read.get_composite_rect(path, 7, 3, 2, 1)))]
    assert "a=0" in run(pixel_read.get_composite_pixel(path, 3, 3))
    assert alpha() == [0, 255]
    ok(run(layers.flatten_sprite(path)))
    assert alpha() == [0, 255]
