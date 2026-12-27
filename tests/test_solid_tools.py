"""block_out and draw_on_face end to end (real Aseprite, synthetic round solids)."""
import json
import os

import numpy as np
import pytest

from aseprite_mcp.core import pixels
from aseprite_mcp.core.commands import AsepriteCommand
from PIL import Image as PILImage

from aseprite_mcp.tools import canvas, perspective_tools as PT, solid_tools as T
from conftest import BASE, run

JAR = {"kind": "cylinder", "name": "jar", "radius": 22, "height": 30, "color": "#8A5A32"}
STAVES = [{"type": "planks", "n": 3, "dir": "v", "color": "#2A1B22"}]


def _json(result):
    assert isinstance(result, list), result
    return json.loads(result[0])


def _canvas(name, w=100, h=90):
    path = f"{BASE}/{name}.aseprite"
    pixels.create_sprite(path, np.zeros((h, w, 4), np.uint8), "bg")
    return path


def test_block_out_layers_faces_and_picture():
    path = _canvas("block")
    out = f"{BASE}/block_pic.png"
    res = _json(run(T.block_out(path, "iso", [JAR, {"kind": "cup", "name": "mug", "radius": 7, "radius_top": 8, "height": 14, "wall": 1.5,
                                                   "pos": [60, 0, 0], "color": "#6E9A5A"}], outline=True, output_path=out)))
    assert res["layers"] == ["solid_jar", "solid_mug"] and res["camera"]["slope_right"] == 0.5
    for f in ("jar.side", "jar.top", "mug.side", "mug.top"):
        assert res["faces"][f]["visible_px"] > 10 and len(res["faces"][f]["corners"]) == 4
    assert res["faces"]["mug.inner"]["visible_px"] > 10   # a face without its own (u, v) rectangle still gets its pixel box
    assert res["faces"]["jar.side"]["size"][1] > 5
    assert os.path.exists(out)
    jar = pixels.read_image(path, 1, "solid_jar")
    mug = pixels.read_image(path, 1, "solid_mug")
    assert (jar[..., 3] > 0).sum() > 800 and (mug[..., 3] > 0).sum() > 100
    assert not ((jar[..., 3] > 0) & (mug[..., 3] > 0)).any()
    # drawing something else again replaces the layer (on request) instead of piling up
    again = _json(run(T.block_out(path, "iso", [JAR], layer_prefix="solid_", replace=True)))
    assert again["layers"] == ["solid_jar"]


def test_block_out_errors_name_the_problem():
    path = _canvas("block_err", 40, 40)
    assert "Failed to block out" in run(T.block_out(path, "iso", "not json"))
    assert "kind 'cube'" in run(T.block_out(path, "iso", [{"kind": "cube"}]))
    assert "camera" in run(T.block_out(path, "sideways", [JAR]))
    assert "canvas is 40x40" in run(T.block_out(path, "iso", [JAR]))
    assert "light must be" in run(T.block_out(path, "iso", [{"kind": "disc", "radius": 4, "thickness": 1}], light="moon"))


def test_removed_kinds_and_lying_solids_are_refused_with_the_available_kinds():
    path = _canvas("block_removed")
    for spec in ({"kind": "box", "size": [8, 8, 8]}, {"kind": "chest", "size": [20, 12, 14]}, {"kind": "mound", "size": [20, 20, 8]}, {"size": [8, 8, 8]}):
        msg = run(T.block_out(path, "iso", [spec]))
        assert msg.startswith("Failed to block out") and "cylinder, frustum, cup, disc, sphere" in msg and "draw_iso_box" in msg, msg
    msg = run(T.block_out(path, "iso", [{"kind": "cylinder", "radius": 5, "height": 10, "axis": "x"}]))
    assert "lying on its side" in msg or "on its side" in msg, msg
    assert pixels.list_layers(path) == ["bg"]   # nothing was written


def test_draw_on_face_follows_the_face_and_accumulates():
    path = _canvas("face")
    blk = _json(run(T.block_out(path, "iso", [JAR], outline=True)))
    org = ",".join(map(str, blk["origin"]))
    sol = blk["solids"][0]
    side = _json(run(T.draw_on_face(path, "iso", sol, "side", STAVES, "staves", org)))
    assert side["pixels"] > 20 and side["visible_pixels"] == blk["faces"]["jar.side"]["visible_px"]
    layer = pixels.read_image(path, 1, "staves")
    body = pixels.read_image(path, 1, "solid_jar")
    assert (layer[..., 3] > 0).sum() == side["pixels"]
    assert ((layer[..., 3] > 0) <= (body[..., 3] > 0)).all()
    top = _json(run(T.draw_on_face(path, "iso", sol, "top", [{"type": "ellipse", "center": [0, 0], "radius": [12, 12], "color": "#FFFFFF"}], "staves", org)))
    assert (pixels.read_image(path, 1, "staves")[..., 3] > 0).sum() == side["pixels"] + top["pixels"]
    guess = _json(run(T.draw_on_face(path, "iso", sol, "top", [{"type": "point", "at": [3, 3]}], "dots")))
    assert "origin_guessed" in guess or guess["pixels"] == 1


def test_draw_on_face_errors():
    path = _canvas("face_err")
    blk = _json(run(T.block_out(path, "iso", [JAR])))
    sol, org = blk["solids"][0], ",".join(map(str, blk["origin"]))
    bad = run(T.draw_on_face(path, "iso", sol, "bottom", [{"type": "point", "at": [5, 5]}], "m", org))
    assert "no mark landed" in bad
    assert "no face" in run(T.draw_on_face(path, "iso", sol, "roof", [{"type": "point", "at": [5, 5]}], "m", org))
    assert "mark type" in run(T.draw_on_face(path, "iso", sol, "side", [{"type": "star"}], "m", org))
    assert "valid JSON" in run(T.draw_on_face(path, "iso", sol, "side", "[", "m", org))


def test_tools_answer_wrong_shaped_json_with_a_failed_reply():
    path = _canvas("shape_err")
    blk = _json(run(T.block_out(path, "iso", [JAR])))
    sol, org = blk["solids"][0], ",".join(map(str, blk["origin"]))
    assert "mark 0" in run(T.draw_on_face(path, "iso", sol, "side", [{"type": "line", "box": [0, 0, 5, 5]}], "m", org))
    assert "mark 0" in run(T.draw_on_face(path, "iso", sol, "side", ["line"], "m", org))
    assert "Failed to draw on face" in run(T.draw_on_face(path, "iso", sol, "side", [{"type": "point", "at": [3, 3]}], "m", org, occluders='{"kind": "cup"}'))
    assert "Failed to block out" in run(T.block_out(path, "iso", [{"kind": "cylinder", "radius": 5, "height": None}]))


def _holes(path, layer, n=3):
    """Carve n pixels out of a layer the way paint_many would; returns the layer afterwards."""
    img = pixels.read_image(path, 1, layer)
    ys, xs = np.nonzero(img[..., 3] > 0)
    img[ys[:n], xs[:n]] = 0
    pixels.write_image(path, layer, 1, img)
    return img


def test_block_out_never_replaces_other_art_unless_asked():
    path = _canvas("block_keep")
    run(T.block_out(path, "iso", [JAR]))
    carved = _holes(path, "solid_jar")
    msg = run(T.block_out(path, "iso", [JAR]))   # a re-run would redraw the carving away
    assert "already holds other pixels" in msg and "replace=true" in msg
    assert np.array_equal(pixels.read_image(path, 1, "solid_jar"), carved)
    # an art layer of the sprite that happens to carry the solid's name
    pixels.create_sprite(f"{BASE}/block_keep2.aseprite", np.full((90, 100, 4), 200, np.uint8), "body")
    assert "already holds other pixels" in run(T.block_out(f"{BASE}/block_keep2.aseprite", "iso", [{**JAR, "name": "body"}], layer_prefix=""))
    assert (pixels.read_image(f"{BASE}/block_keep2.aseprite", 1, "body") == 200).all()
    run(T.block_out(path, "iso", [JAR], replace=True))
    assert (pixels.read_image(path, 1, "solid_jar")[..., 3] > 0).sum() > (carved[..., 3] > 0).sum()


def test_block_out_guards_an_index_path_like_a_layer_name():
    # layer_prefix "#" with a solid named "2" means layer #2: it must not be replaced silently
    path = f"{BASE}/block_index.aseprite"
    pixels.create_sprite(path, np.full((90, 100, 4), 200, np.uint8), "body")
    msg = run(T.block_out(path, "iso", [{**JAR, "name": "1"}], layer_prefix="#"))
    assert "already holds other pixels" in msg
    assert (pixels.read_image(path, 1, "body") == 200).all()


def test_block_out_checks_every_layer_before_the_first_write():
    from aseprite_mcp.tools.canvas import add_group
    path = _canvas("block_group")
    run(add_group(path, "solid_b"))
    msg = run(T.block_out(path, "iso", [JAR, {"kind": "disc", "name": "b", "radius": 5, "thickness": 2, "pos": [60, 0, 0]}]))
    assert "is a group" in msg
    assert "solid_jar" not in pixels.list_layers(path)   # nothing was written before the refusal


def test_draw_on_face_adds_to_a_layer_given_by_index_path():
    path = _canvas("face_index")
    blk = _json(run(T.block_out(path, "iso", [JAR])))
    sol, org = blk["solids"][0], ",".join(map(str, blk["origin"]))
    run(T.draw_on_face(path, "iso", sol, "side", [{"type": "line", "from": [2, 2], "to": [40, 2], "color": "#FFFFFF"}], "planks", org))
    first = pixels.read_image(path, 1, "planks")
    idx = f"#{pixels.list_layers(path).index('planks') + 1}"
    run(T.draw_on_face(path, "iso", sol, "side", [{"type": "line", "from": [2, 9], "to": [40, 9], "color": "#FF0000"}], idx, org))
    both = pixels.read_image(path, 1, "planks")
    m = first[..., 3] > 0
    assert np.array_equal(both[m], first[m]) and (both[..., 3] > 0).sum() > m.sum()


def test_face_boxes_are_x_y_w_h_and_origin_takes_a_list_through_the_server():
    from aseprite_mcp import mcp

    def call(tool, args):
        return run(mcp.call_tool(tool, args))[0].text
    path = _canvas("face_box")
    res = json.loads(call("block_out", {"filename": path, "solids": [JAR]}))
    side = res["faces"]["jar.side"]
    x, y, w, h = side["box"]
    assert side["box_xywh"] == {"x": x, "y": y, "w": w, "h": h}
    mask = pixels.read_image(path, 1, "solid_jar")[..., 3] > 0
    assert x + w <= 100 and y + h <= 90 and mask[y:y + h, x:x + w].sum() >= side["visible_px"]
    face = json.loads(call("draw_on_face", {"filename": path, "solid": res["solids"][0], "face": "side", "origin": res["origin"],
                                                         "marks": [{"type": "point", "at": [5, 5], "color": "#FFFFFF"}]}))
    assert face["pixels"] == 1 and face["origin"] == res["origin"]


def test_a_locked_layer_is_never_written(tmp_path):
    from aseprite_mcp.core.commands import AsepriteCommand
    path = f"{BASE}/block_locked.aseprite"
    pixels.create_sprite(path, np.full((90, 100, 4), 200, np.uint8), "solid_jar")
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'app.activeSprite.layers[1].isEditable = false app.activeSprite:saveAs(app.activeSprite.filename)', path)
    assert ok, out
    for spelling in ("solid_jar", "#1", "#01"):                    # every spelling is the same locked layer
        assert pixels.resolve_target(path, spelling)["locked"], spelling
    assert "is locked" in run(T.block_out(path, "iso", [JAR], replace=True))
    assert "is locked" in run(T.draw_on_face(path, "iso", JAR, "side",
                                             [{"type": "planks", "n": 3, "dir": "u", "color": "#2A1B22"}], "solid_jar"))
    assert "is locked" in run(T.block_out(path, "iso", [{**JAR, "name": "1"}], layer_prefix="#", replace=True))   # an index path names it too
    assert "is locked" in run(T.draw_on_face(path, "iso", JAR, "side",
                                             [{"type": "planks", "n": 3, "dir": "u", "color": "#2A1B22"}], "#1"))
    assert (pixels.read_image(path, 1, "solid_jar") == 200).all()


def test_a_hidden_target_layer_is_named_in_a_warning():
    from aseprite_mcp.core.commands import AsepriteCommand
    path = f"{BASE}/block_hidden.aseprite"
    pixels.create_sprite(path, np.full((90, 100, 4), 200, np.uint8), "solid_jar")
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'app.activeSprite.layers[1].isVisible = false app.activeSprite:saveAs(app.activeSprite.filename)', path)
    assert ok, out
    res = run(T.block_out(path, "iso", [JAR], replace=True))
    assert "solid_jar" in json.loads(res[0])["warning"]
    res = run(T.draw_on_face(path, "iso", JAR, "side", [{"type": "planks", "n": 3, "dir": "u", "color": "#2A1B22"}], "solid_jar", replace=True))   # over the jar's own pixels
    assert "hidden" in json.loads(res[0])["warning"]


def test_draw_on_face_defaults_to_the_side():
    path = _canvas("face_default")
    blk = _json(run(T.block_out(path, "iso", [JAR])))
    res = _json(run(T.draw_on_face(path, "iso", blk["solids"][0], marks=STAVES, layer_name="staves", origin=",".join(map(str, blk["origin"])))))
    assert res["face"] == "side" and res["pixels"] > 20


def test_faces_that_cannot_carry_marks_are_refused_and_a_floor_can():
    path = _canvas("face_kinds")
    cup = {"kind": "cup", "name": "cup", "radius": 20, "radius_top": 22, "height": 8, "wall": 2}
    blk = _json(run(T.block_out(path, "iso", [cup])))
    sol, org = blk["solids"][0], ",".join(map(str, blk["origin"]))
    point = [{"type": "point", "at": [0, 0], "color": "#FFFFFF"}]
    assert "no face" in run(T.draw_on_face(path, "iso", sol, "inner", point, "m", org))
    assert "no mark landed" in run(T.draw_on_face(path, "iso", sol, "bottom", point, "m", org))
    assert _json(run(T.draw_on_face(path, "iso", sol, "floor", point, "m", org)))["pixels"] == 1


def test_colors_with_a_wrong_face_name_and_a_cup_without_a_wall_are_refused():
    path = _canvas("colors_err")
    msg = run(T.block_out(path, "iso", [{**JAR, "colors": {"front": "#FF0000"}}]))
    assert msg.startswith("Failed to block out") and "no face 'front'" in msg and "side, top, bottom" in msg
    assert "needs wall > 0" in run(T.block_out(path, "iso", [{"kind": "cup", "radius": 9, "height": 12}]))
    assert pixels.list_layers(path) == ["bg"]


def test_an_output_path_that_is_refused_is_refused_before_any_layer_is_written():
    path = _canvas("out_first")
    assert run(T.block_out(path, "iso", [JAR], output_path="../../x/pic.png")).startswith("Invalid")
    assert pixels.list_layers(path) == ["bg"]
    blk = _json(run(T.block_out(path, "iso", [JAR])))
    sol, org = blk["solids"][0], ",".join(map(str, blk["origin"]))
    assert run(T.draw_on_face(path, "iso", sol, "side", STAVES, "staves", org, output_path="../../x/pic.png")).startswith("Invalid")
    assert "staves" not in pixels.list_layers(path)


def test_the_input_file_refusal_reaches_a_client_as_an_error():
    import pytest
    from mcp.server.fastmcp.exceptions import ToolError
    from PIL import Image
    from aseprite_mcp import mcp
    png = f"{BASE}/out_input.png"
    Image.new("RGBA", (30, 30), (200, 100, 50, 255)).save(png)
    with pytest.raises(ToolError, match="Failed: output_path .* is an input file"):
        run(mcp.call_tool("inspect_pixels", {"filename": png, "output_path": png}))


GROUP = ('local s = app.activeSprite local g = s:newGroup() g.name = "Hero" s.layers[1].parent = g '
         's:saveAs(s.filename)')


@pytest.mark.parametrize("spelling", ["/body", "Hero/body/", "Hero//body", "/Hero/body"])
def test_an_odd_spelling_of_a_layer_name_never_overwrites_its_art(spelling):
    """The layer lookup drops empty path parts, so "/body" is the layer "body": it must count as existing art, not as a new layer."""
    path = f"{BASE}/solid_odd_name.aseprite"
    art = np.zeros((64, 64, 4), np.uint8)
    art[20:40, 20:40] = (200, 40, 40, 255)
    pixels.create_sprite(path, art, "body")
    if "Hero" in spelling:
        ok, out = AsepriteCommand.execute_lua_script_checked(GROUP, path)
        assert ok, out
    before = pixels.list_layers(path)
    prefix = spelling[:-len("body")] if spelling.endswith("body") else None
    disc = {"kind": "disc", "name": "body", "radius": 8, "thickness": 3, "color": "#8A5A32"}
    replies = [run(PT.draw_perspective_guides(path, "iso", points="[[10, 50]]", layer_name=spelling)),
               run(T.draw_on_face(path, "iso", disc, face="top", marks=[{"type": "rect", "box": [-3, -3, 3, 3], "fill": True, "color": "#FFFFFF"}], layer_name=spelling))]
    if prefix is not None:
        replies.append(run(T.block_out(path, "iso", [disc], layer_prefix=prefix)))
    for r in replies:
        assert isinstance(r, str) and r.startswith("Failed"), r
    assert pixels.list_layers(path) == before
    assert np.array_equal(pixels.read_image(path)[20:40, 20:40], art[20:40, 20:40])
    assert int((pixels.read_image(path)[..., 3] > 0).sum()) == 400


def test_flat_images_are_never_painted_on(tmp_path):
    png = str(tmp_path / "picture.png")
    PILImage.fromarray(np.full((90, 100, 4), 200, np.uint8), "RGBA").save(png)
    before = open(png, "rb").read()
    for result in (run(T.block_out(png, "iso", [JAR])),
                   run(T.draw_on_face(png, "iso", JAR, "side", [{"type": "planks", "n": 3, "dir": "u", "color": "#2A1B22"}]))):
        assert result.startswith("Invalid file") and ".aseprite files only" in result, result
    assert open(png, "rb").read() == before


def test_draw_on_face_covers_existing_art_only_with_replace():
    path = f"{BASE}/face_over.aseprite"
    pixels.create_sprite(path, np.full((90, 100, 4), 200, np.uint8), "art")
    before = open(path, "rb").read()
    rect = [{"type": "rect", "box": [4, 4, 12, 10], "color": "#00FF00", "fill": True}]
    msg = run(T.draw_on_face(path, "iso", JAR, "side", rect, "art"))
    assert msg.startswith("Failed") and "replace=true" in msg and open(path, "rb").read() == before
    covered = int(msg.split("would cover ")[1].split()[0])
    out = json.loads(run(T.draw_on_face(path, "iso", JAR, "side", rect, "art", replace=True))[0])
    assert out["pixels"] == covered == int((pixels.read_image(path, 1, "art") != 200).any(-1).sum())
    run_again = run(T.draw_on_face(path, "iso", JAR, "side", rect, "art"))       # the same marks cover nothing new
    assert not isinstance(run_again, str), run_again


def test_a_name_with_a_slash_in_a_group_is_one_layer_for_every_check():
    from aseprite_mcp.core.commands import AsepriteCommand
    path = f"{BASE}/block_slash.aseprite"
    pixels.create_sprite(path, np.zeros((90, 100, 4), np.uint8), "barrel/jar")
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'local s = app.activeSprite local l = s.layers[1] local g = s:newGroup() g.name = "Props" l.parent = g '
        's:saveAs(s.filename)', path)
    assert ok, out
    for _ in range(2):     # the identical re-run found "changed since it was read"
        out = run(T.block_out(path, "iso", [JAR], layer_prefix="barrel/"))
        assert not isinstance(out, str), out
    assert pixels.layer_flags(path) == [("Props", True, True), ("Props/barrel/jar", False, True)]
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'app.activeSprite.layers[1].isEditable = false app.activeSprite:saveAs(app.activeSprite.filename)', path)
    before = open(path, "rb").read()
    assert "is locked" in run(T.block_out(path, "iso", [JAR], layer_prefix="barrel/", replace=True))
    assert open(path, "rb").read() == before


def test_a_group_prefix_creates_the_layer_inside_the_group():
    path = f"{BASE}/block_group.aseprite"
    pixels.create_sprite(path, np.zeros((90, 100, 4), np.uint8), "bg")
    assert "created" in run(canvas.add_group(path, "G")).lower()
    assert not isinstance(run(T.block_out(path, "iso", [JAR], layer_prefix="G/")), str)
    ok, out = AsepriteCommand.execute_lua_script_checked(
        'for _, l in ipairs(app.activeSprite.layers) do print(l.name .. (l.isGroup and #l.layers or "")) end', path)
    assert ok and out.split() == ["bg", "G1"], out                  # inside G, not a top-level layer called "G/jar"
    run(canvas.set_layer(path, "G", locked=True))
    before = open(path, "rb").read()
    for prefix in ("G/", "G/new_"):                                  # an existing and a new layer of the locked group
        assert "is locked" in run(T.block_out(path, "iso", [JAR], layer_prefix=prefix, replace=True))
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("bad", ["/proc/nope/p.png", "{dir}", "{file}/p.png"])
def test_an_unwritable_output_path_is_refused_before_the_sprite_changes(tmp_path, bad):
    path = f"{BASE}/unwritable.aseprite"
    pixels.create_sprite(path, np.zeros((90, 100, 4), np.uint8), "bg")
    (tmp_path / "plain").write_text("x")
    (tmp_path / "folder.png").mkdir()
    bad = bad.format(dir=tmp_path / "folder.png", file=tmp_path / "plain")
    before = open(path, "rb").read()
    for result in (run(T.block_out(path, "iso", [JAR], output_path=bad)),
                   run(T.draw_on_face(path, "iso", JAR, "side", [{"type": "point", "at": [5, 5], "color": "#FFFFFF"}],
                                      output_path=bad))):
        assert isinstance(result, str) and result.startswith("Failed") and "cannot write" in result, result
    assert open(path, "rb").read() == before


def test_a_group_prefix_means_the_top_level_group_not_a_nested_namesake(base_dir):
    path = f"{BASE}/solid_two_groups.aseprite"
    make = """
        local s = Sprite(64, 64)
        s.layers[1].name = "bg"
        %s
        s:saveAs("%s")
        print("OK")"""
    nested = 'local x = s:newGroup() x.name = "X" local g = s:newGroup() g.name = "G" g.parent = x '
    ok, out = AsepriteCommand.execute_lua_script_checked(make % (nested + 'local top = s:newGroup() top.name = "G"', path))
    assert ok, out
    run(T.block_out(path, "iso", [JAR], layer_prefix="G/"))
    ok, out = AsepriteCommand.execute_lua_script_checked(
        "for _, l in ipairs(app.sprite.layers) do print(l.name .. (l.isGroup and #l.layers or '-')) end", path)
    assert ok and out.split() == ["bg-", "X1", "G1"], out
    ok, out = AsepriteCommand.execute_lua_script_checked(make % (nested + 'local y = s:newGroup() y.name = "Y" local h = s:newGroup() h.name = "G" h.parent = y', path))
    assert ok, out
    before = open(path, "rb").read()
    assert "ambiguous" in run(T.block_out(path, "iso", [JAR], layer_prefix="G/"))
    assert open(path, "rb").read() == before
