"""Layer clean-up tools: index paths, layer_report, organize_layers, split_layer.

The fixture is a procedurally drawn, deliberately messy 2-frame document:
duplicate names, empty layers, an exact duplicate at another position, one
layer holding two far-apart sprites, nested groups, a hidden layer, opacity,
a blend mode, a smaller cel with an offset, and a tag.
"""
import json
import os
import shutil

import pytest

from conftest import BASE, ok, run

from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.tools import canvas, drawing, layers, organize
from aseprite_mcp.core import pixels

_BUILD = """
local spr = Sprite(32, 32, ColorMode.RGB)
spr:newFrame()
local function lay(name, parent)
    local l = spr:newLayer(); l.name = name
    if parent then l.parent = parent end
    return l
end
local function box(l, frame, x, y, w, h, r, g, b)
    local img = Image(w, h, ColorMode.RGB); img:clear(Color(r, g, b))
    spr:newCel(l, frame, img, Point(x, y))
end
local bg = spr.layers[1]; bg.name = "bg"
for f = 1, 2 do bg:cel(f).image:clear(Color(30, 30, 60)) end
local m1 = lay("mascot");   for f = 1, 2 do box(m1, f, 2 + f, 2, 6, 6, 200, 40, 40) end
local m2 = lay("mascot");   for f = 1, 2 do box(m2, f, 5, 5, 6, 6, 40, 40, 200) end
local e1 = lay("Layer 99"); box(e1, 1, 0, 0, 2, 2, 0, 0, 0); e1:cel(1).image:clear(Color(0, 0, 0, 0))
local e2 = lay("Layer 99")
local d3 = lay("Layer 99"); for f = 1, 2 do box(d3, f, 20 + f, 2, 6, 6, 200, 40, 40) end
local two = lay("two")
for f = 1, 2 do
    local img = Image(32, 32, ColorMode.RGB)
    for y = 20, 23 do for x = 2, 5 do img:putPixel(x, y, Color(40, 200, 40)) end end
    for y = 24, 27 do for x = 25 + f, 28 + f do img:putPixel(x, y, Color(40, 200, 40)) end end
    spr:newCel(two, f, img, Point(0, 0))
end
local grp = spr:newGroup(); grp.name = "GRP"
local inner = lay("inner", grp); for f = 1, 2 do box(inner, f, 12, 12, 4, 4, 230, 220, 40) end
local sub = spr:newGroup(); sub.name = "SUB"; sub.parent = grp
local deep = lay("deep", sub); for f = 1, 2 do box(deep, f, 14, 14, 4, 4, 220, 40, 220) end
local ghost = lay("ghost"); ghost.isVisible = false; box(ghost, 1, 8, 8, 3, 3, 255, 255, 255)
local tint = lay("tint"); tint.opacity = 128; tint.blendMode = BlendMode.MULTIPLY
for f = 1, 2 do box(tint, f, 0, 0, 10, 10, 40, 200, 200) end
spr:newTag(1, 2).name = "walk"
spr:saveAs("__PATH__")
"""

# Bottom to top: #1 bg, #2 mascot, #3 mascot, #4 Layer 99 (empty), #5 Layer 99 (no cels),
# #6 Layer 99 (copy of #2 elsewhere), #7 two, #8 GRP { #8/1 inner, #8/2 SUB { #8/2/1 deep } },
# #9 ghost (hidden), #10 tint


@pytest.fixture(scope="module")
def messy(base_dir):
    path = f"{BASE}/organize_src.aseprite"
    ok_, out = AsepriteCommand.execute_lua_script(_BUILD.replace("__PATH__", path))
    assert ok_, out
    return path


@pytest.fixture
def work(messy, request):
    """A private copy of the messy document for tests that write."""
    path = f"{BASE}/organize_{request.node.name}.aseprite"
    shutil.copy(messy, path)
    return path


def call(coro):
    out = run(coro)
    return json.loads(out) if out.lstrip().startswith("{") else out


def composites(path):
    return [pixels.read_image(path, f) for f in range(1, pixels.frame_count(path) + 1)]


def same(a, b):
    return all((x == y).all() for x, y in zip(a, b)) and len(a) == len(b)


def plan(*steps):
    return json.dumps(list(steps))


# --- addressing -------------------------------------------------------------

def test_index_path_reaches_layers_in_every_tool(work):
    """#N is unique where the name 'mascot' is not; '#8/2/1' goes through nested groups."""
    ok(run(layers.rename_layer(work, "#3", "blue")))
    ok(run(drawing.draw_rectangle_at(work, "#8/2/1", 1, 0, 30, 2, 2, "#ffffff", True)))
    rep = call(organize.layer_report(work))
    byname = {l["path"]: l["name"] for l in rep["layers"]}
    assert byname["#3"] == "blue" and byname["#2"] == "mascot"
    assert pixels.read_image(work, 1, "#8/2/1")[31, 1, 3] == 255


def test_plain_names_still_work(work):
    ok(run(layers.rename_layer(work, "inner", "inside")))
    ok(run(layers.rename_layer(work, "GRP/SUB/deep", "deeper")))
    names = [l["name"] for l in call(organize.layer_report(work))["layers"]]
    assert "inside" in names and "deeper" in names


# --- layer_report -----------------------------------------------------------

def test_layer_report(messy):
    rep = call(organize.layer_report(messy))
    by = {l["path"]: l for l in rep["layers"]}
    assert rep["frames"] == 2 and rep["size"] == [32, 32]
    assert [l["path"] for l in rep["layers"]] == [
        "#1", "#2", "#3", "#4", "#5", "#6", "#7", "#8", "#8/1", "#8/2", "#8/2/1", "#9", "#10"]
    assert by["#2"]["name_ambiguous"] and by["#4"]["name_ambiguous"] and not by["#7"]["name_ambiguous"]
    assert by["#4"]["empty"] and by["#5"]["empty"] and not by["#2"]["empty"]
    assert by["#2"]["bbox"] == [3, 2, 7, 6]                      # frame 1 at x=3, frame 2 at x=4
    assert by["#2"]["opaque_pixels"] == 72 and by["#2"]["colors"] == 1
    assert by["#2"]["duplicates"] == ["#6"] and by["#6"]["duplicates"] == ["#2"]   # same pixels, shifted
    assert by["#3"]["duplicates"] == [] and by["#6"]["bbox"] == [21, 2, 7, 6]
    assert by["#9"]["visible"] is False and by["#9"]["effectively_visible"] is False
    assert by["#10"]["opacity"] == 128 and by["#10"]["blend_mode"] == "multiply"
    assert by["#8"]["group"] and by["#8"]["children"] == 2 and by["#8"]["bbox"] == [12, 12, 6, 6]
    assert by["#8/2/1"]["parent"] == "#8/2"
    assert by["#7"]["islands"] == [{"bbox": [26, 24, 5, 4], "pixels": 20}, {"bbox": [2, 20, 4, 4], "pixels": 16}]
    assert by["#2"].get("islands") is None
    assert rep["summary"]["empty_layers"] == ["#4", "#5"]
    assert rep["summary"]["multi_island_layers"] == ["#7"]
    assert rep["summary"]["ambiguous_names"] == ["Layer 99", "mascot"]


def test_one_changed_pixel_is_not_a_duplicate(work):
    ok(run(drawing.draw_rectangle_at(work, "#6", 1, 22, 3, 1, 1, "#000000", True)))
    by = {l["path"]: l for l in call(organize.layer_report(work))["layers"]}
    assert by["#2"]["duplicates"] == [] and by["#6"]["duplicates"] == []


# --- organize_layers --------------------------------------------------------

def test_dry_run_writes_nothing_and_reports(work):
    before = open(work, "rb").read()
    rep = call(organize.organize_layers(work, plan(
        {"op": "group", "name": "mascots", "layers": ["#2", "#3"]},
        {"op": "rename", "layer": "#2", "name": "red"})))
    assert open(work, "rb").read() == before
    assert rep["dry_run"] and rep["saved"] is False
    assert rep["composite"]["identical"] and rep["not_preserved"] == []
    assert rep["applied"][0].startswith("group 'mascots'")


def test_apply_group_rename_delete_keeps_picture(work):
    pics = composites(work)
    rep = call(organize.organize_layers(work, plan(
        {"op": "group", "name": "mascots", "layers": ["#2", "#3"]},
        {"op": "rename", "layer": "#2", "name": "red"},
        {"op": "rename", "layer": "#3", "name": "blue"},
        {"op": "delete", "layers": ["#4", "#5"]},
        {"op": "move", "layer": "#6", "into": "mascots"}), dry_run=False))
    assert rep["saved"] == work, rep
    assert rep["composite"]["identical"], rep
    assert same(pics, composites(work))
    after = {l["path"]: l for l in call(organize.layer_report(work))["layers"]}
    assert after["#2"]["name"] == "mascots" and after["#2"]["group"]
    assert [after[p]["name"] for p in ("#2/1", "#2/2", "#2/3")] == ["red", "blue", "Layer 99"]
    assert after["#2/1"]["bbox"] == [3, 2, 7, 6]
    assert "Layer 99" not in [l["name"] for l in after.values() if l["path"].count("/") == 0]
    assert [after[p]["name"] for p in ("#1", "#2", "#3", "#4", "#5", "#6")] == [
        "bg", "mascots", "two", "GRP", "ghost", "tint"]


def test_blend_opacity_frames_tags_survive(work):
    rep = call(organize.organize_layers(work, plan(
        {"op": "group", "name": "fx", "layers": ["tint"]}), dry_run=False))
    assert rep["not_preserved"] == [] and rep["composite"]["identical"]
    by = {l["name"]: l for l in call(organize.layer_report(work))["layers"]}
    assert by["tint"]["opacity"] == 128 and by["tint"]["blend_mode"] == "multiply"
    ok_, out = AsepriteCommand.execute_lua_script(
        'local s = app.activeSprite\nprint("TAG:" .. #s.frames .. ":" .. #s.tags .. ":" .. s.tags[1].name)', work)
    assert "TAG:2:1:walk" in out


def test_ambiguous_name_refused_with_candidates(work):
    before = open(work, "rb").read()
    out = run(organize.organize_layers(work, plan({"op": "hide", "layer": "mascot"}), dry_run=False))
    assert out.startswith("Failed") and "ambiguous" in out
    assert "#2 'mascot'" in out and "#3 'mascot'" in out
    assert open(work, "rb").read() == before


def test_unknown_layer_refused_before_any_change(work):
    before = open(work, "rb").read()
    out = run(organize.organize_layers(work, plan(
        {"op": "rename", "layer": "#2", "name": "x"}, {"op": "hide", "layer": "nope"}), dry_run=False))
    assert out.startswith("Failed") and "entry 2" in out and "not found" in out
    assert open(work, "rb").read() == before


def test_delete_needs_force_for_pixels(work):
    out = run(organize.organize_layers(work, plan({"op": "delete", "layer": "#2"}), dry_run=False))
    assert out.startswith("Failed") and "force" in out
    out = run(organize.organize_layers(work, plan({"op": "delete", "layer": "#8"}), dry_run=False))
    assert out.startswith("Failed") and "force" in out          # a group with pixels in it
    rep = call(organize.organize_layers(work, plan({"op": "delete", "layer": "#9", "force": True}),
                                        dry_run=False, accept_visual_change=True))
    assert rep["saved"] == work and "forced" in rep["applied"][0]
    names = [l["name"] for l in call(organize.layer_report(work))["layers"]]
    assert "ghost" not in names


def test_plan_validation(work):
    for bad, word in [("not json", "Invalid"), ("[]", "Invalid"),
                      (plan({"op": "explode", "layer": "#1"}), "op"),
                      (plan({"op": "delete", "layer": "#4", "forced": True}), "unknown keys"),
                      (plan({"op": "move", "layer": "#4"}), "exactly one"),
                      (plan({"op": "rename", "layers": ["#4", "#5"], "name": "x"}), "exactly one layer")]:
        out = run(organize.organize_layers(work, bad))
        assert out.startswith("Invalid") and word in out, out


def test_visible_change_is_reported_and_blocked(work):
    """Hiding a visible layer changes the picture: reported, not saved unless accepted."""
    before = open(work, "rb").read()
    rep = call(organize.organize_layers(work, plan({"op": "hide", "layer": "#3"}), dry_run=False))
    assert not rep["composite"]["identical"] and rep["saved"] is False and "refused" in rep
    assert rep["composite"]["differences"][0]["frame"] == 1
    assert open(work, "rb").read() == before
    rep = call(organize.organize_layers(work, plan({"op": "hide", "layer": "#3"}),
                                        dry_run=False, accept_visual_change=True))
    assert rep["saved"] == work


def test_stacking_order_change_is_reported(work):
    """Moving the blue mascot below the red one swaps two overlapping visible layers."""
    rep = call(organize.organize_layers(work, plan({"op": "move", "layer": "#3", "above": "#1"})))
    assert rep["order_changes_total"] == 1, rep
    assert rep["order_changes"][0] == {"was_below": "#2 'mascot'", "now_below": "#3 'mascot'"}
    assert not rep["composite"]["identical"]


def test_move_between_nested_groups_and_root(work):
    rep = call(organize.organize_layers(work, plan(
        {"op": "move", "layers": ["#8/1", "#8/2/1"], "into": ""},
        {"op": "group", "name": "outer"},
        {"op": "group", "name": "inner2", "parent": "outer"},
        {"op": "move", "layer": "#8/2", "into": "inner2"}), dry_run=False, accept_visual_change=True))
    assert rep["saved"] == work, rep
    paths = {l["name"]: l["path"] for l in call(organize.layer_report(work))["layers"]}
    assert paths["SUB"].startswith(paths["inner2"] + "/") and paths["inner2"].startswith(paths["outer"] + "/")
    assert "/" not in paths["inner"] and "/" not in paths["deep"]


def test_cannot_move_group_into_itself(work):
    out = run(organize.organize_layers(work, plan({"op": "move", "layer": "#8", "into": "#8/2"})))
    assert out.startswith("Failed") and "into itself" in out


def test_output_to_new_file_leaves_source(work):
    new = f"{BASE}/organize_out_new.aseprite"
    before = open(work, "rb").read()
    rep = call(organize.organize_layers(work, plan({"op": "rename", "layer": "#2", "name": "renamed"}),
                                        dry_run=False, output=new))
    assert rep["saved"] == new and os.path.exists(new)
    assert open(work, "rb").read() == before
    assert any(l["name"] == "renamed" for l in call(organize.layer_report(new))["layers"])
    out = run(organize.organize_layers(work, plan({"op": "rename", "layer": "#2", "name": "again"}),
                                       dry_run=False, output=new))
    assert out.startswith("Invalid output")


# --- split_layer ------------------------------------------------------------

def test_split_auto_islands(work):
    pics = composites(work)
    rep = call(organize.split_layer(work, "#7"))
    assert rep["saved"] == work and rep["composite"]["identical"] and rep["not_preserved"] == []
    assert len(rep["created"]) == 1 and rep["created"][0]["pixels"] == 16   # the 20-px part stays
    assert same(pics, composites(work))
    by = {l["path"]: l for l in call(organize.layer_report(work))["layers"]}
    assert by["#7"]["name"] == "two" and by["#8"]["name"] == "two (part 1)"
    assert not by["#7"].get("islands") and not by["#8"].get("islands")
    # each part keeps its exact sprite position, in every frame
    assert by["#7"]["bbox"] == [26, 24, 5, 4] and by["#8"]["bbox"] == [2, 20, 4, 4]
    assert by["#7"]["opaque_pixels"] + by["#8"]["opaque_pixels"] == 64


def test_split_boxes_and_single_part(work):
    pics = composites(work)
    rep = call(organize.split_layer(work, "#7", boxes="[[0, 18, 10, 12]]"))
    assert rep["saved"] == work and rep["created"][0]["bbox"] == [2, 20, 4, 4]
    assert same(pics, composites(work))
    assert call(organize.split_layer(work, "#2"))["split"] is False
    assert run(organize.split_layer(work, "#2", boxes="[[40, 40, 3, 3]]")).startswith("Failed")
    assert run(organize.split_layer(work, "#2", boxes="[[0,0,5,5],[3,3,5,5]]")).startswith("Invalid")


def test_split_refuses_ambiguous_name_and_group(work):
    out = run(organize.split_layer(work, "mascot"))
    assert out.startswith("Failed") and "#2 'mascot'" in out and "#3 'mascot'" in out
    assert run(organize.split_layer(work, "#8")).startswith("Failed")


def test_split_to_output_and_opacity_in_group(work):
    # put the two-island layer into a group with an opaque-looking blend first, then split into a new file
    call(organize.organize_layers(work, plan({"op": "move", "layer": "#7", "into": "GRP"}), dry_run=False))
    new = f"{BASE}/organize_split_out.aseprite"
    before = open(work, "rb").read()
    rep = call(organize.split_layer(work, "two", output=new))
    assert rep["saved"] == new and open(work, "rb").read() == before
    by = {l["name"]: l for l in call(organize.layer_report(new))["layers"]}
    assert by["two (part 1)"]["parent"] == by["two"]["parent"] is not None


def test_move_above_places_layer_directly_above(work):
    """stackIndex is a final index: moving up past a layer and moving down must both land right."""
    ok_ = lambda p: {l["path"]: l for l in call(organize.layer_report(work))["layers"]}[p]["bbox"][0]
    call(organize.organize_layers(work, plan({"op": "move", "layer": "#2", "above": "#6"}),
                                  dry_run=False, accept_visual_change=True))
    assert ok_("#6") == 3 and ok_("#5") == 21          # red mascot (x=3) now above the shifted copy (x=21)
    call(organize.organize_layers(work, plan({"op": "move", "layers": ["#6", "#5"], "above": "#2"}),
                                  dry_run=False, accept_visual_change=True))
    assert [ok_("#3"), ok_("#4")] == [3, 21]           # red, then the copy, both directly above blue (#2)


def test_group_name_clash_is_ambiguous(work):
    out = run(organize.organize_layers(work, plan(
        {"op": "group", "name": "mascot", "layers": ["#4"]}, {"op": "hide", "layer": "mascot"})))
    assert out.startswith("Failed") and "ambiguous" in out and "entry 2" in out


def test_delete_rechecks_pixels_after_earlier_entries_moved_art_in(work):
    """An empty group passes the check on the untouched file; it holds art once the move ran."""
    ok(run(canvas.add_group(work, "Old")))
    before = open(work, "rb").read()
    out = run(organize.organize_layers(work, plan(
        {"op": "move", "layer": "ghost", "into": "Old"}, {"op": "delete", "layer": "Old"}), dry_run=False))
    assert out.startswith("Failed") and "force" in out and "entry 2" in out
    assert open(work, "rb").read() == before
    rep = call(organize.organize_layers(work, plan(
        {"op": "move", "layer": "ghost", "into": "Old"}, {"op": "delete", "layer": "Old", "force": True}),
        dry_run=False, accept_visual_change=True))
    assert "forced" in rep["applied"][-1]


def test_delete_of_a_group_made_by_the_same_plan_is_checked_too(work):
    steps = [{"op": "group", "name": "Tmp", "layers": []}, {"op": "move", "layer": "ghost", "into": "Tmp"}]
    out = run(organize.organize_layers(work, plan(*steps, {"op": "delete", "layer": "Tmp"}), dry_run=False))
    assert out.startswith("Failed") and "force" in out and "entry 3" in out
    rep = call(organize.organize_layers(work, plan({"op": "group", "name": "Tmp", "layers": []},
                                                   {"op": "delete", "layer": "Tmp"}), dry_run=False))
    assert "deleted 'Tmp'" in rep["applied"][-1]


def test_ungrouping_then_deleting_the_emptied_group_needs_no_force(work):
    """Phase 1 used to judge the untouched file and ask for force on a correct plan."""
    moves = [{"op": "move", "layer": "#8/1", "into": ""}, {"op": "move", "layer": "#8/2", "into": ""}]
    rep = call(organize.organize_layers(work, plan(*moves, {"op": "delete", "layer": "#8"},
                                                   {"op": "rename", "layer": "#8/1", "name": "moved"})))
    assert "deleted 'GRP'" in rep["applied"][-2] and "forced" not in rep["applied"][-2]
    assert "renamed 'inner' to 'moved'" in rep["applied"][-1]       # a child moved out was not deleted with its group


def test_forgotten_child_is_not_deleted_by_adding_force_to_the_plan(work):
    before = open(work, "rb").read()
    out = run(organize.organize_layers(work, plan(
        {"op": "move", "layer": "#8/1", "into": ""}, {"op": "delete", "layer": "#8"}), dry_run=False))
    assert out.startswith("Failed") and "force" in out and "entry 2" in out and "GRP" in out
    assert open(work, "rb").read() == before
