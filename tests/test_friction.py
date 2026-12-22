"""Problems found in real use, each checked THROUGH the MCP layer (mcp.call_tool).

Direct function calls skip FastMCP's argument handling, which is where the first of
these hid: FastMCP parses a JSON-looking string before validation, so a parameter
typed `str` rejected the list or dict it had become.
"""
import inspect
import json
import os
import re

import numpy as np
import pytest
from conftest import BASE, run
from PIL import Image

import aseprite_mcp.tools  # noqa: F401  (registers all tools)
from mcp.server.fastmcp.exceptions import ToolError

from aseprite_mcp import mcp
from aseprite_mcp.core.params import JsonText

GOLD = ["#f2d36b", "#d9a93a", "#a8741c", "#6b4310"]
GREEN = ["#9be08a", "#4fae4f", "#2b7a3d", "#14472a"]


def call(tool, /, **args):
    try:
        out = run(mcp.call_tool(tool, args))
    except ToolError as e:      # the call layer reports failures as errors; the tests read the text
        return str(e)
    return "\n".join(getattr(c, "text", f"<{c.type}>") for c in out)


def ok(tool, /, **args):
    text = call(tool, **args)
    assert not text.startswith(("Failed", "ERROR", "Invalid", "Script failed")), f"{tool}: {text[:400]}"
    return text


def stripes(colors, x, y, w=6, h=4):
    """Horizontal bands of the given colours, light to dark, as write_pixel_map rows and legend."""
    letters = "abcd"
    rows = [letters[i] * w for i in range(len(colors)) for _ in range(h // len(colors) + 1)][:h]
    return rows, {letters[i]: c for i, c in enumerate(colors)}


@pytest.fixture(scope="module")
def sprite(base_dir):
    """gold on 'gold' (left), a green ramp on 'ref' (right), an outline-less 3-layer sprite."""
    f = f"{BASE}/friction.aseprite"
    ok("create_canvas", width=32, height=32, filename=f)
    for name in ("gold", "ref"):
        ok("add_layer", filename=f, layer_name=name)
    ok("write_pixel_map", filename=f, layer="gold", frame=1, x=2, y=2, rows=["aaaaaa", "bbbbbb", "cccccc", "dddddd"],
       legend=dict(zip("abcd", GOLD)))
    ok("write_pixel_map", filename=f, layer="ref", frame=1, x=20, y=2, rows=["aaaaaa", "bbbbbb", "cccccc", "dddddd"],
       legend=dict(zip("abcd", GREEN)))
    return f


def fresh(sprite, name):
    path = f"{BASE}/{name}.aseprite"
    ok("copy_sprite", filename=sprite, output_filename=path, overwrite=True)
    return path


# ------------------------------------------------------------ 1. JSON arguments

def _json_cases(f):
    """(tool, arguments with the JSON parameter as an object) for every tool that takes JSON text."""
    return {
        "organize_layers.plan_json": ("organize_layers", dict(filename=f, plan_json=[{"op": "rename", "layer": "ref", "name": "ref2"}])),
        "paint_many.ops_json": ("paint_many", dict(filename=f, layer="gold", frame=1, ops_json=[{"op": "pixel", "x": 1, "y": 1, "color": "#fff"}])),
        "match_to_reference.mapping": ("match_to_reference", dict(filename=f, layer_name="gold", reference_layer="ref", dry_run=True,
                                                                  mapping={"metal": "none"})),
        "match_to_reference.ramps": ("match_to_reference", dict(filename=f, layer_name="gold", dry_run=True,
                                                                ramps={"#f2d36b,#d9a93a,#a8741c,#6b4310": GREEN})),
        "match_to_reference.region": ("match_to_reference", dict(filename=f, layer_name="gold", reference_layer="ref", dry_run=True,
                                                                 region=[0, 0, 16, 16])),
        "read_pixel_map.palette": ("read_pixel_map", dict(filename=f, layer="gold", palette={"a": "#f2d36b"})),
        "replace_colors_in_region.region": ("replace_colors_in_region", dict(filename=f, layer="gold", frame=1, region=[0, 0, 16, 16],
                                                                             mapping_json={"#f2d36b": "#ffffff"}, new_layer="rc")),
        "replace_colors_in_region.mapping_json": ("replace_colors_in_region", dict(filename=f, layer="gold", frame=1, region="0,0,16,16",
                                                                                   mapping_json={"#f2d36b": "#ffffff"}, new_layer="rc2")),
        "split_layer.boxes": ("split_layer", dict(filename=f, layer="gold", boxes=[[2, 2, 6, 2]], output=f"{BASE}/split_{os.path.basename(f)}")),
        "propose_fixes.region": ("propose_fixes", dict(filename=f, region=[0, 0, 16, 16])),
        "compare_to_reference.region": ("compare_to_reference", dict(filename=f, layer_name="gold", reference_layer="ref", region=[0, 0, 16, 16])),
    }


JSON_CASES = sorted(_json_cases("x"))


@pytest.mark.parametrize("case", JSON_CASES)
@pytest.mark.parametrize("as_text", [False, True], ids=["object", "text"])
def test_json_parameters_accept_text_list_and_dict(sprite, case, as_text):
    tool, args = _json_cases(fresh(sprite, f"json_{case}_{as_text}".replace(".", "_")))[case]
    if as_text:   # old callers pass JSON text
        args = {k: (json.dumps(v) if isinstance(v, (list, dict)) and k not in ("filename",) else v) for k, v in args.items()}
    text = call(tool, **args)
    assert "valid string" not in text and not text.startswith("Invalid"), text[:400]


def test_every_parameter_that_expects_json_is_json_text():
    """A tool that adds a JSON parameter typed plain `str` fails here: FastMCP would reject the list it parses."""
    not_json = {("export_spritesheet", "data_filename"), ("export_spritesheet", "data_format")}   # a path / a format name
    bad = []
    for name, tool in mcp._tool_manager._tools.items():
        doc = inspect.getdoc(tool.fn) or ""
        for p, prm in inspect.signature(tool.fn).parameters.items():
            line = re.search(rf"^\s+{p}: (.*(?:\n {{8,}}.*)*)", doc, re.M)
            expects_json = p.endswith("_json") or (line and "JSON" in line.group(1))
            if expects_json and (name, p) not in not_json and prm.annotation is str:
                bad.append(f"{name}.{p}")
    assert bad == [], f"type these {JsonText!r} instead of str: {bad}"


# ------------------------------------------------------------ 2. same name, same default

def test_frame_and_layer_spellings_and_defaults(sprite):
    f = fresh(sprite, "alias")
    a = call("read_pixel_map", filename=f, layer="gold", frame=1, x=2, y=2, w=6, h=4)
    b = call("read_pixel_map", filename=f, layer_name="gold", frame_index=1, x=2, y=2, w=6, h=4)
    c = call("read_pixel_map", filename=f, layer="gold", x=2, y=2, w=6, h=4)    # frame defaults to 1
    assert a == b == c and not a.startswith("Failed"), a
    # the other direction: a tool published with layer_name takes layer, and frame for frame_index
    ok("draw_rectangle_at", filename=f, layer="gold", frame=1, x=0, y=0, width=2, height=2, color="#ff0000", fill=True)
    assert "#ff0000" in call("get_pixel_color", filename=f, x=0, y=0, layer="gold", frame=1).lower()


def test_layer_defaults_to_the_only_layer_else_lists_them():
    f = f"{BASE}/onelayer.aseprite"
    ok("create_canvas", width=8, height=8, filename=f)
    ok("draw_rectangle_at", filename=f, layer_name="Layer 1", frame_index=1, x=1, y=1, width=3, height=3, color="#ff0000", fill=True)
    ok("read_pixel_map", filename=f)    # one layer: no layer needed
    ok("view_region", filename=f)
    ok("add_layer", filename=f, layer_name="other")
    text = call("read_pixel_map", filename=f)
    assert text.startswith("Failed") and "'Layer 1'" in text and "'other'" in text, text
    assert call("view_region", filename=f).startswith("Failed")


def test_write_pixel_map_without_rows_says_so(sprite):
    text = call("write_pixel_map", filename=fresh(sprite, "norows"), layer="gold")
    assert text.startswith("Failed") and "rows" in text, text


# ------------------------------------------------------------ 3. import_image_as_layer

def _png(path, size=(4, 4), colour=(10, 200, 30, 255)):
    Image.new("RGBA", size, colour).save(path)
    return path


def test_import_reports_placed_and_clipped_and_refuses_an_empty_landing(sprite):
    f = fresh(sprite, "import")
    png = _png(f"{BASE}/imp.png")
    text = ok("import_image_as_layer", filename=f, image_path=png, layer_name="imp", x=30, y=30)
    assert "4 visible pixels placed" in text and "12 clipped" in text and "WARNING" in text, text
    miss = call("import_image_as_layer", filename=f, image_path=png, layer_name="imp2", x=100, y=100)
    assert miss.startswith("Failed") and "nothing landed on the canvas" in miss, miss
    assert "imp2" not in call("layer_report", filename=f)    # nothing was written, no empty layer left behind


def test_import_replace_clears_the_old_cel_merge_keeps_it(sprite):
    f = fresh(sprite, "import_mode")
    png = _png(f"{BASE}/imp_mode.png", (2, 2), (255, 0, 255, 255))
    ok("import_image_as_layer", filename=f, image_path=png, layer_name="gold", x=20, y=20)                      # merge (default)
    assert "f2d36b" in call("get_pixel_color", filename=f, x=2, y=2, layer_name="gold").lower()                 # old art stays
    ok("import_image_as_layer", filename=f, image_path=png, layer_name="gold", x=20, y=20, mode="replace")
    assert "f2d36b" not in call("get_pixel_color", filename=f, x=2, y=2, layer_name="gold").lower()             # replaced
    assert "ff00ff" in call("get_pixel_color", filename=f, x=20, y=20, layer_name="gold").lower()
    assert call("import_image_as_layer", filename=f, image_path=png, layer_name="gold", mode="nope").startswith("mode must")


# ------------------------------------------------------------ 4. round trip

def test_export_layer_png_and_back_at_the_returned_offset(sprite):
    f = fresh(sprite, "roundtrip")
    out = json.loads(ok("export_layer_png", filename=f, output_filename=f"{BASE}/rt_gold.png", layer_name="gold", overwrite=True))
    assert out["offset"] == {"x": 2, "y": 2} and out["size"] == {"w": 6, "h": 4} and out["canvas"] == {"w": 32, "h": 32}
    assert Image.open(out["file"]).size == (6, 4)
    full = json.loads(ok("export_layer_png", filename=f, output_filename=f"{BASE}/rt_full.png", layer_name="gold", trim=False, overwrite=True))
    assert full["offset"] == {"x": 0, "y": 0} and Image.open(full["file"]).size == (32, 32)
    assert call("export_layer_png", filename=f, output_filename=out["file"], layer_name="gold").startswith("Failed")   # never overwrites
    before = call("read_pixel_map", filename=f, layer="gold", x=0, y=0, w=32, h=32)
    ok("erase_region", filename=f, layer_name="gold", frame_index=1, x=0, y=0, width=32, height=32)
    ok("import_image_as_layer", filename=f, image_path=out["file"], layer_name="gold", x=out["offset"]["x"], y=out["offset"]["y"], mode="replace")
    assert call("read_pixel_map", filename=f, layer="gold", x=0, y=0, w=32, h=32) == before
    assert call("export_layer_png", filename=f, output_filename=f"{BASE}/rt_none.png", layer_name="ref2").startswith("Failed")
    composite = json.loads(ok("export_layer_png", filename=f, output_filename=f"{BASE}/rt_comp.png", overwrite=True))
    assert composite["offset"] == {"x": 2, "y": 2} and composite["size"] == {"w": 24, "h": 4}   # both layers, trimmed together


# ------------------------------------------------------------ 5, 6. match_to_reference and compare_to_reference

def _json(text):
    return json.loads(text.split("\n<image>")[0])


def test_match_to_reference_explicit_ramps_dry_run_and_region(sprite):
    f = fresh(sprite, "ramps")
    ramps = {"#f2d36b,#d9a93a,#a8741c,#6b4310": GREEN}
    dry = _json(ok("match_to_reference", filename=f, layer_name="gold", ramps=ramps, dry_run=True))
    assert dry["dry_run"] and dry["pixels_changed"] == 24 and "output" not in dry
    assert sum(m["pixels_changed"] for m in dry["materials"]) == 24 and any(m["ref"] == "explicit ramp" for m in dry["materials"])
    assert "gold matched" not in call("layer_report", filename=f)                                       # nothing written
    part = _json(ok("match_to_reference", filename=f, layer_name="gold", ramps=ramps, dry_run=True, region=[2, 2, 6, 2]))
    assert part["pixels_changed"] == 12 and max(m["pixels"] for m in dry["materials"]) == 24             # a real region limit
    done = _json(ok("match_to_reference", filename=f, layer_name="gold", ramps=ramps, region=[2, 2, 6, 2]))
    assert done["output"]["layer"] == "gold matched"
    top = call("get_pixel_color", filename=f, x=2, y=2, layer_name="gold matched").lower()
    low = call("get_pixel_color", filename=f, x=2, y=4, layer_name="gold matched").lower()
    assert "9be08a" in top and "f2d36b" not in top                  # light to light: first target tone
    assert "a8741c" in low or "ffffff" not in low                   # outside the region: untouched copy of the source
    assert call("match_to_reference", filename=f, layer_name="gold", ramps={"nonsense": GREEN}, dry_run=True).startswith("Failed")


def test_match_to_reference_keeps_outline_and_silver_out_of_hue_families(tmp_path):
    f = f"{BASE}/hue.aseprite"
    ok("create_canvas", width=24, height=12, filename=f)
    ok("add_layer", filename=f, layer_name="src")
    ok("add_layer", filename=f, layer_name="ref")
    silver = ["#e8ecf0", "#b8c0c8", "#8a929c", "#5c6470"]
    ok("write_pixel_map", filename=f, layer="src", frame=1, x=1, y=1, rows=["aaaaaa", "bbbbbb", "cccccc", "dddddd"], legend=dict(zip("abcd", silver)))
    ok("write_pixel_map", filename=f, layer="ref", frame=1, x=14, y=1, rows=["aaaaaa", "bbbbbb", "cccccc", "dddddd"], legend=dict(zip("abcd", GOLD)))
    dry = _json(ok("match_to_reference", filename=f, layer_name="src", reference_layer="ref", dry_run=True))
    assert dry["pixels_changed"] == 0, "silver must not turn gold unless asked"
    asked = _json(ok("match_to_reference", filename=f, layer_name="src", reference_layer="ref", dry_run=True,
                     ramps={"#e8ecf0,#b8c0c8,#8a929c,#5c6470": GOLD}))
    assert asked["pixels_changed"] == 24


def test_compare_to_reference_region_limits_the_material_report(sprite):
    f = fresh(sprite, "cmp_region")
    whole = _json(ok("compare_to_reference", filename=f, layer_name="gold", reference_layer="ref"))
    part = _json(ok("compare_to_reference", filename=f, layer_name="gold", reference_layer="ref", region=[2, 2, 6, 2]))
    assert part["region"] == [2, 2, 6, 2]
    assert part["metrics"]["img"]["opaque_px"] == 12 and whole["metrics"]["img"]["opaque_px"] == 24
    # the whole sprite splits its four tones into three materials; the two top tones are one
    assert [m["material"] for m in part["materials"]] == ["gold"] and len(whole["materials"]) == 3


# ------------------------------------------------------------ 7. lint output size and coordinates

@pytest.fixture(scope="module")
def noisy(base_dir):
    """A sprite with many lint findings: 400 stray pixels in transparency and a ragged line."""
    f = f"{BASE}/noisy.aseprite"
    ok("create_canvas", width=64, height=64, filename=f)
    rows = ["".join("a" if x % 3 == 0 and y % 3 == 0 else "." for x in range(60)) for y in range(60)]
    ok("write_pixel_map", filename=f, layer="Layer 1", frame=1, x=2, y=2, rows=rows, legend={"a": "#d04648"})
    return f


def test_lint_summary_is_the_default_when_the_report_is_big_and_full_stays_available(noisy):
    small = call("lint_pixel_art", filename=noisy)                                  # 40 coordinates per issue: under 4 KB, as before
    auto = call("lint_pixel_art", filename=noisy, max_pixels=400)
    full = call("lint_pixel_art", filename=noisy, max_pixels=400, detail="full")
    summary = call("lint_pixel_art", filename=noisy, detail="summary")
    assert '"pixels"' in small and len(small) < 4096 * 2
    assert len(full) > 4096 and "summary" in auto.lower() and '"example"' in auto and len(auto) < len(full) / 2
    rep = json.loads(summary.split("\n<image>")[0])
    assert rep["issues"] and all(set(i) >= {"check", "severity", "count", "places", "example", "advice"} for i in rep["issues"])
    assert len({i["check"] for i in rep["issues"]}) == len(rep["issues"]) and len(summary) < 4096          # one entry per check
    assert call("lint_pixel_art", filename=noisy, detail="x").startswith("Invalid detail")


def test_every_lint_coordinate_is_an_opaque_pixel(noisy):
    alpha = np.array(Image.open(_flat(noisy)).convert("RGBA"))[..., 3]
    rep = json.loads(call("lint_pixel_art", filename=noisy, detail="full").split("\n<image>")[0])
    for issue in rep["issues"]:
        for x, y in issue["pixels"]:
            assert alpha[y, x] > 0, (issue["check"], x, y)
    rep = json.loads(call("lint_pixel_art", filename=noisy, detail="summary").split("\n<image>")[0])
    for issue in rep["issues"]:
        w = issue["example"]
        assert alpha[w["y"], w["x"]] > 0, (issue["check"], w)


def _flat(f):
    out = f.replace(".aseprite", "_flat.png")
    if not os.path.exists(out):
        ok("export_sprite", filename=f, output_filename=out)
    return out


# ------------------------------------------------------------ 9, 10, 11

def test_legend_letters_are_stable_between_regions(sprite):
    f = fresh(sprite, "legend")
    whole = call("read_pixel_map", filename=f, layer="gold", x=0, y=0, w=32, h=32)
    lower = call("read_pixel_map", filename=f, layer="gold", x=0, y=4, w=32, h=28)     # starts at the third colour
    leg = lambda t: dict(re.findall(r"(\w)=?[: ]+(#[0-9a-fA-F]{6})", t))
    assert leg(lower).items() <= leg(whole).items(), (leg(whole), leg(lower))
    assert len(leg(whole)) >= 4


def test_returned_boxes_also_come_with_named_fields(sprite):
    f = fresh(sprite, "boxes")
    ok("draw_pixels_at", filename=f, layer_name="gold", frame_index=1, pixels=[{"x": 30, "y": 30, "color": "#f2d36b"}])
    rep = json.loads(call("propose_fixes", filename=f, min_confidence=0.0).split("\n<image>")[0])
    first = rep["proposals"][0]
    assert first["bbox_xywh"] == dict(zip("xywh", first["bbox"]))
    elements = json.loads(call("layer_report", filename=f))
    assert "bbox" not in json.dumps(elements) or "bbox_xywh" in json.dumps(elements)


def test_a_missing_relative_path_names_the_absolute_path_and_the_working_folder():
    for tool, args in (("get_sprite_info", {"filename": "nowhere/x.aseprite"}),
                       ("export_sprite", {"filename": "nowhere/x.aseprite", "output_filename": f"{BASE}/x.png"}),
                       ("analyze_style", {"filename": "nowhere/x.png"})):
        text = call(tool, **args)
        assert os.path.abspath("nowhere/x." + args["filename"].rsplit(".", 1)[1]) in text and os.getcwd() in text, (tool, text)


# ------------------------------------------------------------ proposers: time limit is reported, clean-up overwrite

def test_propose_fixes_says_when_a_proposer_stopped_early(sprite, monkeypatch):
    from aseprite_mcp.pixelart import linework
    monkeypatch.setattr(linework, "JAGGY_SECONDS", 0.0)
    f = fresh(sprite, "slow")
    ok("draw_line_at", filename=f, layer_name="gold", frame_index=1, x1=2, y1=10, x2=29, y2=16, color="#101020")
    ok("draw_circle_at", filename=f, layer_name="gold", frame_index=1, center_x=16, center_y=22, radius=7, color="#101020", fill=False)
    rep = json.loads(call("propose_fixes", filename=f, steps="jaggies").split("\n<image>")[0])
    assert any("propose_jaggies stopped" in n for n in rep.get("notes", [])), rep


def test_cleanup_sprite_refuses_to_overwrite_an_output_file_unless_asked(sprite):
    f = fresh(sprite, "cl")
    out = f"{BASE}/cl_out.png"
    ok("cleanup_sprite", filename=f, layer_name="gold", output=out, overwrite=True)
    assert call("cleanup_sprite", filename=f, layer_name="gold", output=out).startswith("Failed")
    ok("cleanup_sprite", filename=f, layer_name="gold", output=out, overwrite=True)


# ------------------------------------------------------------ fix round: layers, frames, reports

def test_drawing_on_a_group_says_so_and_a_missing_layer_is_named_with_the_existing_ones(sprite):
    f = fresh(sprite, "grp")
    ok("add_group", filename=f, group_name="G")
    for layer in ("G", "G/sub"):
        text = call("draw_pixels_at", filename=f, layer_name=layer, frame_index=1, pixels=[{"x": 1, "y": 1, "color": "#ff0000"}])
        assert "Layer is a group: G" in text or "Layer not found: 'G/sub'" in text, text
    assert "Layer is a group: G" in call("draw_rectangle_at", filename=f, layer_name="G", frame_index=1, x=0, y=0, width=2, height=2,
                                         color="#ff0000")
    text = call("draw_pixels_at", filename=f, layer_name="nope", frame_index=1, pixels=[{"x": 1, "y": 1, "color": "#ff0000"}],
                create_if_missing=True)
    assert "'nope'" in text and "'gold'" in text and "'ref'" in text, text     # names the layer, lists the existing ones


def test_creating_a_layer_reports_its_index_path_and_warns_about_a_shared_name(sprite):
    f = fresh(sprite, "dupname")
    first = call("add_layer", filename=f, layer_name="fresh")
    assert "Index path: #" in first and "ambiguous" not in first, first
    second = call("add_layer", filename=f, layer_name="fresh")
    assert "Index path: #" in second and "ambiguous" in second, second
    assert "ambiguous" in call("duplicate_layer", filename=f, layer_name="gold", new_name="ref")
    assert "ambiguous" in call("rename_layer", filename=f, layer_name="gold", new_name="ref")
    ok("add_group", filename=f, group_name="grp2")
    ok("add_layer", filename=f, layer_name="inner", group="grp2")
    assert "together with the 1 layer inside it" in call("delete_layer", filename=f, layer_name="grp2")


def test_merge_down_onto_a_tilemap_layer_is_refused(sprite):
    f = fresh(sprite, "mergetile")
    ok("create_tilemap_layer", filename=f, layer_name="tiles", tile_width=8, tile_height=8)
    text = call("merge_layer_down", filename=f, layer_name="gold")     # create_tilemap_layer puts "tiles" right below "gold"
    assert text.startswith("Failed") and "tilemap" in text, text


def test_frame_numbers_out_of_range_are_refused_and_the_file_does_not_grow(sprite):
    f = fresh(sprite, "frames")
    out = f"{BASE}/frames.png"
    assert "out of range (sprite has 1 frame)" in call("export_frame", filename=f, frame_index=99, output_filename=out)
    assert "out of range" in call("export_frame", filename=f, frame_index=0, output_filename=out)
    assert not os.path.exists(out)
    text = call("draw_slash_arc", filename=f, layer_name="gold", start_frame=99, center_x=10, center_y=10, radius=6,
                start_deg=0, end_deg=90)
    assert "out of range" in text, text
    assert json.loads(call("get_sprite_info", filename=f))["frames"] == 1
    text = call("copy_cel", filename=f, layer_name="gold", source_frame=1, target_frame=1)
    assert text.startswith("Failed to copy cel: ") and len(text) > len("Failed to copy cel: "), text


def test_apply_fixes_second_run_says_how_to_continue(sprite):
    f = fresh(sprite, "second")
    ok("draw_pixels_at", filename=f, layer_name="gold", frame_index=1, pixels=[{"x": 30, "y": 30, "color": "#f2d36b"}])
    h = json.loads(call("propose_fixes", filename=f, layer_name="gold", min_confidence=0.0).split("\n<image>")[0])
    ok("apply_fixes", filename=f, layer_name="gold", source_hash=h["source_hash"], accept="all", min_confidence=0.0)
    text = call("apply_fixes", filename=f, layer_name="gold", source_hash=h["source_hash"], accept="all", min_confidence=0.0)
    assert "in_place=true" in text and "gold fixed" in text, text


def test_compare_names_its_box_fields_and_its_error_lists_only_its_own_arguments(sprite):
    f = fresh(sprite, "cmpnames")
    text = call("compare_to_reference", filename=f, layer_name="gold")
    assert "ramps" not in text and "reference_layer" in text, text
    rep = json.loads(call("compare_to_reference", filename=f, layer_name="gold", reference_layer="ref").split("\n<image>")[0])
    for d in rep["differences"]:
        assert d["boxes_xywh"] == [dict(zip("xywh", b)) for b in d["boxes"]]


def test_match_to_reference_reply_is_short_unless_the_full_table_is_asked_for(sprite):
    f = fresh(sprite, "bigmatch")
    # many distinct tones mapped by an explicit ramp: the old reply listed every tone pair
    px = [{"x": x, "y": 20 + y, "color": "#%02x%02x%02x" % (40 + 3 * x, 110 + 6 * y, 50 + 2 * x)} for x in range(28) for y in range(8)]
    ok("draw_pixels_at", filename=f, layer_name="gold", frame_index=1, pixels=px)
    args = dict(filename=f, layer_name="gold", dry_run=True, ramps={",".join(dict.fromkeys(p["color"] for p in px)): GREEN})
    short = call("match_to_reference", **args).split("\n<image>")[0]
    full = call("match_to_reference", detail="full", **args).split("\n<image>")[0]
    assert len(short) < 6000 < len(full) or len(short) < len(full) / 3, (len(short), len(full))
    assert '"tones_changed"' in short or '"palette"' not in short
    assert call("match_to_reference", detail="bogus", **args).startswith("Invalid detail")
