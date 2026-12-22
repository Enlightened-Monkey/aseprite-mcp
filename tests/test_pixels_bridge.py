"""Integration tests for the numpy <-> Aseprite pixel bridge."""
import numpy as np
import pytest

from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.tools import animation, canvas
from conftest import ok, run


def test_read_composite_and_layer(sprite):
    comp = pixels.read_image(sprite)
    assert comp.shape == (32, 32, 4)
    # conftest paints a 16x16 #D04648 square at (8,8) on "body"
    assert tuple(comp[8, 8]) == (0xD0, 0x46, 0x48, 255)
    assert comp[0, 0, 3] == 0
    body = pixels.read_image(sprite, layer="body")
    assert (body == comp).all()


def test_write_round_trip(sprite):
    ok(run(canvas.add_layer(sprite, "fx")))
    arr = np.zeros((32, 32, 4), np.uint8)
    arr[3, 5] = (1, 2, 3, 255)
    arr[31, 31] = (200, 100, 50, 128)
    pixels.write_image(sprite, "fx", 1, arr)
    back = pixels.read_image(sprite, layer="fx")
    assert (back == arr).all()


def test_hidden_layer_excluded_from_composite(sprite):
    ok(run(animation.set_layer_visibility(sprite, "fx", False)))
    comp = pixels.read_image(sprite)
    assert comp[3, 5, 3] == 0


def test_errors(sprite):
    with pytest.raises(ValueError, match="Layer not found"):
        pixels.read_image(sprite, layer="nope")
    with pytest.raises(ValueError, match="out of range"):
        pixels.read_image(sprite, frame=9)
    with pytest.raises(ValueError, match="shape"):
        pixels.write_image(sprite, "body", 1, np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="does not match"):
        pixels.write_image(sprite, "body", 1, np.zeros((8, 8, 4), np.uint8))


def test_exclusive_add_layer_and_index_path_names(sprite):
    pixels.add_layer(sprite, "fresh", exclusive=True)
    with pytest.raises(ValueError, match="already exists"):
        pixels.add_layer(sprite, "fresh", exclusive=True)
    with pytest.raises(ValueError, match="already exists"):
        pixels.add_layer(sprite, "body", exclusive=True)
    pixels.add_layer(sprite, "fresh")                                  # the default stays a no-op
    with pytest.raises(ValueError, match="index path"):
        pixels.add_layer(sprite, "#1")
    assert pixels.list_layers(sprite).count("fresh") == 1 and "#1" not in pixels.list_layers(sprite)


def test_hide_layer_hides_only_that_layer(sprite):
    pixels.add_layer(sprite, "shown")
    assert pixels.hide_layer(sprite, "shown") == ["shown"]
    assert pixels.hide_layer(sprite, "shown") == []                    # already hidden
    assert pixels.read_image(sprite)[8, 8, 3] == 255                   # "body" still in the composite
    with pytest.raises(ValueError, match="not found"):
        pixels.hide_layer(sprite, "nope")


def test_one_run_create_checks_first_and_refuses_duplicates(sprite):
    arr = np.zeros((32, 32, 4), np.uint8)
    arr[1, 1] = (9, 9, 9, 255)
    pixels.write_image(sprite, "made", 1, arr, create=True, exclusive=True)
    assert (pixels.read_image(sprite, layer="made") == arr).all()
    with pytest.raises(ValueError, match="already exists"):
        pixels.write_image(sprite, "made", 1, arr, create=True, exclusive=True)
    with pytest.raises(ValueError, match="Layer not found"):
        pixels.write_image(sprite, "nope", 1, arr)             # without create a missing layer is an error
    assert "nope" not in pixels.list_layers(sprite)
    with pytest.raises(ValueError, match="index path"):
        pixels.write_image(sprite, "#99", 1, arr, create=True)   # a path means exactly that layer, never a new name
    with pytest.raises(ValueError, match="already exists"):
        pixels.write_image(sprite, "#2", 1, arr, create=True, exclusive=True)


def _lua(path, script):
    success, out = AsepriteCommand.execute_lua_script(script, path)
    assert success, out
    return out


def _arr(color=(9, 9, 9, 255)):
    arr = np.zeros((16, 16, 4), np.uint8)
    arr[2, 2] = color
    return arr


def test_write_keeps_cel_z_index_user_data_and_opacity(base_dir):
    path = f"{base_dir}/cel_attrs.aseprite"
    pixels.create_sprite(path, np.zeros((16, 16, 4), np.uint8), "arm")
    _lua(path, """local spr = app.activeSprite
        local c = spr.layers[1]:cel(1)
        c.zIndex = 2; c.opacity = 100; c.data = "front"; c.color = Color{r = 1, g = 2, b = 3}
        c.properties.mark = 7
        spr:saveAs(spr.filename)""")
    pixels.write_image(path, "arm", 1, _arr())
    out = _lua(path, """local c = app.activeSprite.layers[1]:cel(1)
        print("CEL:" .. c.zIndex .. ":" .. c.opacity .. ":" .. c.data .. ":" .. c.color.green .. ":" .. c.properties.mark)""")
    assert "CEL:2:100:front:2:7" in out
    assert pixels.read_image(path, layer="arm")[2, 2, 3] == 255


def _grouped(base_dir, name):
    """GRP{inside, dupe}, top-level 'dupe' and 'hat'; 'inside' has opacity 128."""
    path = f"{base_dir}/{name}.aseprite"
    pixels.create_sprite(path, np.zeros((16, 16, 4), np.uint8), "bottom")
    _lua(path, """local spr = app.activeSprite
        local g = spr:newGroup(); g.name = "GRP"
        local a = spr:newLayer(); a.name = "inside"; a.parent = g; a.opacity = 128; a.blendMode = BlendMode.MULTIPLY
        local b = spr:newLayer(); b.name = "dupe"; b.parent = g
        local d = spr:newLayer(); d.name = "dupe"
        local h = spr:newLayer(); h.name = "hat"
        spr:saveAs(spr.filename)""")
    return path


def test_create_reuses_a_top_level_layer_or_exact_path_only(base_dir):
    path = _grouped(base_dir, "create_reuse")
    pixels.write_image(path, "GRP/inside", 1, _arr((7, 7, 7, 255)), create=True)   # group path: exactly that layer
    pixels.write_image(path, "dupe", 1, _arr((5, 5, 5, 255)), create=True)         # bare name: the top-level one
    assert pixels.list_layers(path) == ["bottom", "GRP/inside", "GRP/dupe", "dupe", "hat"]
    assert tuple(pixels.read_image(path, layer="GRP/inside")[2, 2]) == (7, 7, 7, 255)
    assert tuple(pixels.read_image(path, layer="dupe")[2, 2]) == (5, 5, 5, 255)
    assert pixels.read_image(path, layer="GRP/dupe")[2, 2, 3] == 0                 # the nested namesake is untouched
    pixels.write_image(path, "inside", 1, _arr((6, 6, 6, 255)), create=True)      # nested namesake only: a NEW top-level layer
    assert pixels.list_layers(path) == ["bottom", "GRP/inside", "GRP/dupe", "dupe", "hat", "inside"]
    assert tuple(pixels.read_image(path, layer="GRP/inside")[2, 2]) == (7, 7, 7, 255)
    pixels.ensure_layer(path, "GRP/inside")
    pixels.ensure_layer(path, "#1")
    pixels.ensure_layer(path, "hat")
    assert len(pixels.list_layers(path)) == 6                                      # nothing added for any of them
    with pytest.raises(ValueError, match="index path"):
        pixels.ensure_layer(path, "#99")
    pixels.ensure_layer(path, "brand new")
    assert "brand new" in pixels.list_layers(path)


def test_result_layer_goes_above_its_source_with_opacity_and_every_frame(base_dir):
    path = _grouped(base_dir, "result_layer")
    ok(run(animation.add_frames(path, 1)))
    pixels.write_image(path, "inside", 2, _arr((3, 3, 3, 255)))
    pixels.write_image(path, "inside", 1, _arr((4, 4, 4, 255)))
    _lua(path, 'local spr = app.activeSprite; spr.layers[2].layers[1]:cel(2).opacity = 90; spr:saveAs(spr.filename)')
    res = pixels.write_result_layer(path, "inside fixed", 1, _arr((8, 8, 8, 255)), "inside")
    assert res == {"hidden": ["inside"], "path": "#2/2"}
    out = _lua(path, """local spr = app.activeSprite
        local l = spr.layers[2].layers[2]
        print("NEW:" .. l.name .. ":" .. l.opacity .. ":" .. tostring(l.blendMode == BlendMode.MULTIPLY))
        print("HAT:" .. tostring(spr.layers[#spr.layers].isVisible) .. ":" .. spr.layers[#spr.layers].name)
        print("F2:" .. l:cel(2).opacity)""")
    assert "NEW:inside fixed:128:true" in out and "HAT:true:hat" in out and "F2:90" in out
    assert tuple(pixels.read_image(path, 1, "inside fixed")[2, 2]) == (8, 8, 8, 255)
    assert tuple(pixels.read_image(path, 2, "inside fixed")[2, 2]) == (3, 3, 3, 255)   # frame 2 carried over
    with pytest.raises(ValueError, match="already exists"):
        pixels.write_result_layer(path, "inside fixed", 1, _arr(), "inside")


def test_write_refuses_when_the_cel_changed_since_it_was_read(base_dir):
    path = f"{base_dir}/expect.aseprite"
    pixels.create_sprite(path, np.zeros((16, 16, 4), np.uint8), "arm")
    seen = pixels.read_image(path, 1, "arm")
    pixels.write_image(path, "arm", 1, _arr((1, 1, 1, 255)))            # another server saves in between
    with pytest.raises(ValueError, match="changed since it was read"):
        pixels.write_image(path, "arm", 1, _arr((2, 2, 2, 255)), expect=seen)
    assert tuple(pixels.read_image(path, 1, "arm")[2, 2]) == (1, 1, 1, 255)   # their edit survives
    pixels.write_image(path, "arm", 1, _arr((3, 3, 3, 255)), expect=pixels.read_image(path, 1, "arm"))
    assert tuple(pixels.read_image(path, 1, "arm")[2, 2]) == (3, 3, 3, 255)


def test_result_layer_is_one_aseprite_run_for_any_frame_count(base_dir, monkeypatch):
    path = _grouped(base_dir, "result_one_run")
    ok(run(animation.add_frames(path, 3)))
    pixels.write_image(path, "inside", 3, _arr((5, 5, 5, 255)))
    runs = []
    real = AsepriteCommand.execute_lua_script_checked
    monkeypatch.setattr(AsepriteCommand, "execute_lua_script_checked",
                        staticmethod(lambda *a, **k: runs.append(1) or real(*a, **k)))
    assert pixels.write_result_layer(path, "inside fixed", 1, _arr((8, 8, 8, 255)), "inside")["hidden"] == ["inside"]
    assert len(runs) == 1
    monkeypatch.undo()
    assert tuple(pixels.read_image(path, 3, "inside fixed")[2, 2]) == (5, 5, 5, 255)
    runs.clear()
    # no source: the composite is carried over and every other top-level layer is hidden
    hidden = pixels.write_result_layer(path, "all fixed", 2, _arr((7, 7, 7, 255)))["hidden"]
    assert set(hidden) >= {"bottom", "hat"} and "all fixed" not in hidden
