"""value_study, check_composition, preview_crops and compare_versions end to end through real Aseprite files.

The scene (120x90): "sky" fills the canvas; group "back" holds "rock"; "subject" is a 20x20 square centred on the
thirds point (40, 30); two layers are both named "cloud"; "note" is hidden; "tree" is locked and hangs off the right.
"""
import hashlib
import json
import os
import shutil

import pytest
from conftest import BASE, run
from PIL import Image

from aseprite_mcp.core.commands import AsepriteCommand
from aseprite_mcp.core import lockguard
from aseprite_mcp.tools import canvas
from aseprite_mcp.tools import composition_tools as C

DIR = f"{BASE}/composition"
SCENE = f"{DIR}/scene.aseprite"

LUA = """
local function fill(w, h, r, g, b)
    local img = Image(w, h, ColorMode.RGB)
    img:clear(app.pixelColor.rgba(r, g, b, 255))
    return img
end
local spr = Sprite(120, 90)
local first = spr.layers[1]
first.name = "sky"
spr:newCel(first, 1, fill(120, 90, 30, 30, 60), Point(0, 0))
local function add(name, img, x, y, parent)
    local l = spr:newLayer()
    l.name = name
    if parent then l.parent = parent end
    spr:newCel(l, 1, img, Point(x, y))
    return l
end
local back = spr:newGroup()
back.name = "back"
add("rock", fill(30, 10, 90, 70, 50), 10, 60, back)
add("subject", fill(20, 20, 230, 220, 200), 30, 20)
add("cloud", fill(10, 6, 200, 200, 220), 70, 10)
add("cloud", fill(8, 4, 150, 150, 180), 90, 40)
add("note", fill(5, 5, 255, 0, 0), 2, 2).isVisible = false
add("tree", fill(10, 30, 20, 90, 30), 114, 50).isEditable = false
spr:saveAs("%s")
print("OK")
"""


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def reply(result):
    assert isinstance(result, list), result
    return json.loads(result[0])


@pytest.fixture(scope="module")
def scene(base_dir):
    os.makedirs(DIR, exist_ok=True)
    ok, out = AsepriteCommand.execute_lua_script_checked(LUA % SCENE)
    assert ok, out
    return SCENE


@pytest.fixture(autouse=True)
def input_untouched(scene):
    """Every test in this file: the judged file is byte for byte what it was."""
    before = digest(scene)
    yield
    assert digest(scene) == before


def edited(scene, name, lua):
    path = f"{DIR}/{name}.aseprite"
    shutil.copy(scene, path)
    ok, out = AsepriteCommand.execute_lua_script_checked(
        "local spr = app.activeSprite\n" + lua + "\nspr:saveAs(spr.filename)\nprint('OK')", path)
    assert ok, out
    return path


def test_value_study_of_a_group_with_an_image_reference(scene):
    ref = f"{DIR}/ref.png"
    img = Image.new("RGBA", (1600, 40), (255, 255, 255, 255))
    img.paste((0, 0, 0, 255), (0, 0, 400, 40))
    img.save(ref)
    before = digest(ref)
    res = reply(run(C.value_study(scene, tones=3, references=json.dumps([ref]), output_path=f"{DIR}/values")))
    picture, other = res["images"]
    assert picture["size"] == [120, 90] and len(picture["tones"]) == 3 and picture["role"] == "picture"
    assert other["span"] == 100.0 and other["reduced_from"] == [1600, 40] and [t["share"] for t in other["tones"]] == [0.25, 0.75]
    assert res["picture"].endswith("values.png") and os.path.exists(res["picture"]) and digest(ref) == before
    rock = reply(run(C.value_study(scene, layer_name="back")))["images"][0]
    assert rock["visible_px"] == 300 and len(rock["tones"]) == 1 and "only 1" in rock["note"]
    part = reply(run(C.value_study(scene, region="20,10,60,40", tones=2)))
    assert part["region"] == [20, 10, 60, 40] and part["images"][0]["visible_px"] == 2400
    assert all(20 <= t["biggest_mass"]["box"][0] < 80 for t in part["images"][0]["tones"])


def test_check_composition_places_the_subject_and_names_cut_layers(scene):
    res = reply(run(C.check_composition(scene, subject="subject", guides="thirds",
                                        overlays='[{"name": "title", "x": 25, "y": 0, "w": 25, "h": 30}]',
                                        output_path=f"{DIR}/check.png")))
    s = res["subject"]
    assert s["centroid"] == [40.0, 30.0] and s["box_centre"] == [40.0, 30.0] and s["box"] == [30, 20, 20, 20]
    assert s["nearest_guide"]["from_centroid"]["distance_pct"] == 0 and s["hidden_in_view"] == 0
    assert res["lightness"]["visible"]["all"]["diff"] > 50
    over = res["overlays"][0]
    assert over["subject_px"] == 200 and over["subject_share"] == 0.5
    assert {"layer": "subject", "share": 0.5} in over["layers"] and "note" not in [l["layer"] for l in over["layers"]]
    assert res["layers_cut_by_view"] == [{"layer": "tree", "visible_pct": 60.0, "past_edge_px": {"right": 4},
                                          "off_canvas_px": 120}]
    assert os.path.exists(res["picture"])


def test_check_composition_sees_what_hides_the_subject_and_takes_groups_and_index_paths(scene):
    covered = edited(scene, "covered", """
        local l = spr:newLayer()
        l.name = "branch"
        local img = Image(5, 20, ColorMode.RGB)
        img:clear(app.pixelColor.rgba(120, 130, 90, 255))
        spr:newCel(l, 1, img, Point(30, 20))""")
    res = reply(run(C.check_composition(covered, subject="subject")))
    assert res["subject"]["hidden_in_view"] == 0.25 and res["subject"]["centroid"] == [42.5, 30.0]
    assert res["lightness"]["visible"]["left"]["diff"] != res["lightness"]["drawn"]["left"]["diff"]
    both = reply(run(C.check_composition(scene, subject='["back/rock", "#4"]', view="0,0,100,80")))
    assert both["subject"]["box"] == [10, 60, 70, 10] or both["subject"]["box"] == [10, 10, 70, 60]
    hidden = reply(run(C.check_composition(scene, subject="note")))
    assert any("hidden" in n for n in hidden["notes"]) and hidden["subject"]["share_of_view"] == 0


def test_check_composition_on_a_flat_image_with_a_subject_box(scene):
    png = f"{DIR}/flat.png"
    img = Image.new("RGBA", (90, 60), (20, 20, 20, 255))
    img.paste((230, 230, 230, 255), (25, 15, 35, 25))
    img.save(png)
    res = reply(run(C.check_composition(png, subject_box="25,15,10,10", output_path=f"{DIR}/flat_check.png")))
    assert res["subject"]["nearest_guide"]["from_box_centre"]["dx"] == 0 and "layers_cut_by_view" not in res
    assert run(C.check_composition(png, subject="sky")).startswith("Failed") and "flat image" in run(
        C.check_composition(png, subject="sky"))


@pytest.mark.parametrize("args, message", [
    (dict(subject="nope"), "not found"), (dict(subject="cloud"), "ambiguous"), (dict(), "either subject"),
    (dict(subject="sky", subject_box="0,0,4,4"), "either subject"), (dict(subject="[1,"), "not valid JSON"),
    (dict(subject="sky", view="0,0,500,90"), "reaches outside"), (dict(subject="sky", view="200,0,10,10"), "outside"),
    (dict(subject="sky", view="0,0,0,10"), "bad size"), (dict(subject="sky", overlays='[{"x": 1}]'), "overlays must be"),
    (dict(subject="sky", guides="fifths"), "guides"), (dict(subject="sky", frame_index=9), "Frame"),
])
def test_check_composition_refusals(scene, args, message):
    text = run(C.check_composition(scene, **args))
    assert isinstance(text, str) and text.startswith("Failed") and message in text, text


def test_value_study_refusals_and_an_empty_layer(scene):
    assert "tones must be" in run(C.value_study(scene, tones=7))
    assert "not found" in run(C.value_study(scene, references='["/nowhere.png"]'))
    assert "at most 12" in run(C.value_study(scene, references=json.dumps(["a.png"] * 13)))
    assert "outside" in run(C.value_study(scene, region="500,0,5,5"))
    empty = edited(scene, "empty", 'local l = spr:newLayer() l.name = "blank"')
    assert "is empty" in run(C.value_study(empty, layer_name="blank"))


def test_a_picture_never_replaces_an_input(scene):
    png = f"{DIR}/input.png"
    Image.new("RGBA", (30, 30), (9, 9, 9, 255)).save(png)
    before = digest(png)
    for result in (run(C.value_study(png, output_path=png)),
                   run(C.check_composition(png, subject_box="1,1,5,5", output_path=png)),
                   run(C.preview_crops(scene, overlays=json.dumps([{"image": png, "x": 0, "y": 0}]), output_path=png)),
                   run(C.compare_versions(scene, png, output_path=png))):
        assert result.startswith("Failed") and "input file" in result, result
    assert digest(png) == before


def test_preview_crops_reports_coverage_and_cuts(scene):
    title = f"{DIR}/title.png"
    Image.new("RGBA", (40, 8), (255, 255, 255, 255)).save(title)
    res = reply(run(C.preview_crops(scene, view="80x60", sizes='["140x60", "40x40"]',
                                    overlays=json.dumps([{"image": title, "x": 20, "y": 2}]),
                                    scale=2.5, output_path=f"{DIR}/crops.png")))
    view, wide, small = res["crops"]
    assert view["box"] == [20, 15, 80, 60] and view["covered"] and view["overlays_cut"] == []
    assert not wide["covered"] and wide["missing"] == {"left": 10, "top": 0, "right": 10, "bottom": 0}
    assert wide["transparent_px"] == 0
    assert {"layer": "back/rock", "visible_pct": 66.7, "past_edge_px": {"left": 10}} in view["layers_cut"]
    assert small["overlays_cut"] and small["overlays_cut"][0]["visible_pct"] < 100 and "cloud" in small["layers_outside"]
    assert res["scale"] == 2 and "not a whole number" in res["warnings"][0]
    assert Image.open(res["picture"]).width >= 2 * 140
    assert "WxH" in run(C.preview_crops(scene, sizes='["wide"]'))
    assert "not found" in run(C.preview_crops(scene, overlays='[{"image": "/no.png", "x": 0, "y": 0}]'))


def test_compare_versions_passes_a_move_only_when_allowed(scene):
    moved = edited(scene, "moved", """
        for _, l in ipairs(spr.layers) do
            if l.name == "subject" then local c = l:cel(1) c.position = Point(c.position.x + 4, c.position.y) end
        end""")
    res = reply(run(C.compare_versions(scene, moved, locked='["subject"]', output_path=f"{DIR}/diff.png")))
    assert res["pass"] is False and res["locked"][0]["why"] == ["subject: moved"]
    assert res["layers"][0]["moved"] == [4, 0] and "sky" in res["unchanged"] and os.path.exists(res["picture"])
    res = reply(run(C.compare_versions(scene, moved, locked='[{"layer": "subject", "move": true}]')))
    assert res["pass"] is True
    res = reply(run(C.compare_versions(scene, moved)))
    assert res["pass"] is None and any("nothing was locked" in n for n in res["notes"])


def test_compare_versions_locked_group_hidden_layer_locked_layer_and_duplicates(scene):
    changed = edited(scene, "changed", """
        for _, l in ipairs(spr.layers) do
            if l.name == "back" then
                local n = spr:newLayer() n.name = "moss" n.parent = l
                local img = Image(3, 3, ColorMode.RGB) img:clear(app.pixelColor.rgba(0, 200, 0, 255))
                spr:newCel(n, 1, img, Point(12, 61))
            end
            if l.name == "note" then l.isVisible = true end
        end
        local top = spr.layers[5]
        local img = top:cel(1).image:clone()
        img:clear(app.pixelColor.rgba(1, 2, 3, 255))
        top:cel(1).image = img""")
    res = reply(run(C.compare_versions(scene, changed, locked='["back", "note", "tree", "#4"]')))
    ok = {c["layer"]: c["ok"] for c in res["locked"]}
    assert res["pass"] is False and ok == {"back": False, "note": False, "tree": True, "#4": True}, res["locked"]
    statuses = {r["layer"]: r["status"] for r in res["layers"]}
    assert statuses["back/moss"] == "added" and statuses["cloud"] == "recoloured" and len(res["layers"]) == 3
    assert "ambiguous" in run(C.compare_versions(scene, changed, locked='["cloud"]'))
    assert "not found" in run(C.compare_versions(scene, changed, locked='["gone"]'))


def test_compare_versions_on_an_enlarged_canvas_and_on_flat_images(scene):
    # the locked layer is unlocked in its own run first: a script may not move locked pixels
    free = edited(scene, "free", "")
    run(canvas.set_layer(free, "tree", locked=False))
    big = edited(free, "big", """
        spr:crop(-10, -5, 140, 100)""")
    res = reply(run(C.compare_versions(scene, big, locked='["subject", "tree"]', offset="10,5")))
    assert res["pass"] is True and res["composite"]["changed_px"] == 0 and res["composite"]["new_canvas_px"] == 14000 - 10800
    assert reply(run(C.compare_versions(scene, big, locked='["subject"]')))["pass"] is False
    a, b = f"{DIR}/a.png", f"{DIR}/b.png"
    Image.new("RGBA", (20, 20), (9, 9, 9, 255)).save(a)
    Image.new("RGBA", (20, 20), (200, 9, 9, 255)).save(b)
    before = digest(a), digest(b)
    res = reply(run(C.compare_versions(a, b)))
    assert res["layers"][0]["status"] == "recoloured" and res["composite"]["changed_px"] == 400
    assert (digest(a), digest(b)) == before
    assert "flat image" in run(C.compare_versions(a, b, locked='["x"]'))
    assert "offset must be" in run(C.compare_versions(a, b, offset="1"))


def test_an_indexed_sprite_and_a_tilemap_layer_are_read_as_their_colours(base_dir):
    from aseprite_mcp.core import pixels
    path = f"{DIR}/indexed.aseprite"
    ok, out = AsepriteCommand.execute_lua_script_checked(f"""
        local spr = Sprite(8, 8, ColorMode.INDEXED)
        local pal = Palette(3)
        pal:setColor(0, Color(0, 0, 0, 0)) pal:setColor(1, Color(255, 0, 0)) pal:setColor(2, Color(0, 0, 255))
        spr:setPalette(pal)
        local img = Image(4, 4, ColorMode.INDEXED)
        img:clear(2)
        spr:newCel(spr.layers[1], 1, img, Point(6, 0))
        app.command.NewLayer{{ tilemap = true }}
        local tiles = app.activeLayer
        tiles.name = "tiles"
        spr:saveAs("{path}")
        print("OK")""")
    assert ok, out
    scene = pixels.read_scene(path)
    art = scene["layers"][0]
    assert (art["x"], art["y"]) == (6, 0) and art["img"].shape == (4, 4, 4) and tuple(art["img"][0, 0]) == (0, 0, 255, 255)
    assert [l["path"] for l in scene["layers"]][1] == "tiles"


def set_group(path, name, blend=0, opacity=255, visible=True):
    """What only Aseprite's window can do to a group (scripts cannot): write it into the file."""
    data = bytearray(open(path, "rb").read())
    data[14] |= 2                                                     # header: group opacity and blend mode count
    for kind, pos, _ in lockguard._chunks(data, 128):
        length = int.from_bytes(data[pos + 16:pos + 18], "little") if kind == 0x2004 else 0
        if kind == 0x2004 and data[pos + 18:pos + 18 + length].decode() == name:
            data[pos] = data[pos] & ~1 | int(visible)
            data[pos + 10], data[pos + 12] = blend, opacity
    with open(path, "wb") as f:
        f.write(data)


@pytest.mark.parametrize("change", [dict(blend=1), dict(opacity=90), dict(visible=False)])
def test_compare_versions_sees_a_locked_group_repainted_by_its_own_settings(scene, change):
    changed = edited(scene, "group_settings", "")
    set_group(changed, "back", **change)
    check = reply(run(C.compare_versions(scene, changed, locked='["back"]')))
    assert check["pass"] is False and "group opacity" in str(check["locked"]), check["locked"]
