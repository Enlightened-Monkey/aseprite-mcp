"""Every registered tool, called once through the MCP layer with minimal valid arguments.

Direct function calls skip FastMCP's argument parsing and validation, which is where
a whole class of bugs hid (JSON text arguments, aliases). So this goes through
`mcp.call_tool`, the way a client does. ARGS has one entry per tool; a tool that
is registered without an entry fails test_every_tool_has_an_entry, an entry for a
tool that is gone fails too. "{F}" is the file (a fresh copy of the sample sprite for
every call), "{D}" a scratch folder. The sample sprite is built
by test_sample_sprite_is_built from tools, so it exercises them as well.
"""
import ast
import importlib
import json
import os
import pkgutil
import shutil
import socket
import symtable

import pytest
from conftest import BASE, run

import aseprite_mcp
import aseprite_mcp.tools  # noqa: F401  (registers all tools)
from mcp.server.fastmcp.exceptions import ToolError

from aseprite_mcp import mcp

ERRORS = ("Failed", "ERROR", "Error", "Invalid", "Script failed", "Unknown", "Could not")


def call(tool, /, **args):
    """Tool result as text (images and other content are counted but not printed)."""
    try:
        out = run(mcp.call_tool(tool, args))
    except ToolError as e:      # the call layer reports failures as errors; the tests read the text
        return str(e)
    return "\n".join(getattr(c, "text", f"<{c.type}>") for c in out)


def ok(tool, /, **args):
    text = call(tool, **args)
    assert not text.startswith(ERRORS), f"{tool}: {text[:400]}"
    return text


def _bitmap_font(directory):
    """A two-glyph bitmap font (A, B; 4x6 cells) in the font.json layout core/fonts.py reads."""
    from PIL import Image
    os.makedirs(directory, exist_ok=True)
    sheet = Image.new("RGBA", (8, 6), (0, 0, 0, 0))
    for x in range(8):
        for y in range(5):
            if (x + y) % 3:
                sheet.putpixel((x, y), (255, 255, 255, 255))
    sheet.save(f"{directory}/sheet.png")
    with open(f"{directory}/font.json", "w") as fh:
        json.dump({"name": "t", "letter_gap": 1, "space_width": 2,
                   "sheets": [{"file": "sheet.png", "cell_w": 4, "cell_h": 6, "ascent": 5, "chars": ["AB"]}]}, fh)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
BODY = [[0, 0, "#d04648"], [1, 0, "#d04648"], [0, 1, "#d04648"]]
BOX = {"x": 2, "y": 2, "w": 12, "h": 12}
BLOCK = {"kind": "cylinder", "name": "b", "radius": 6, "height": 8, "color": "#8A5A32"}

ARGS = {
    # canvas, layers, frames
    "create_canvas": {"width": 8, "height": 8, "filename": "{D}/new.aseprite"},
    "add_layer": {"filename": "{F}", "layer_name": "extra"},
    "add_group": {"filename": "{F}", "group_name": "grp"},
    "add_frame": {"filename": "{F}"},
    "add_frames": {"filename": "{F}", "count": 1},
    "set_frame": {"filename": "{F}", "frame_index": 2},
    "set_frame_duration": {"filename": "{F}", "frame_index": 1, "duration_ms": 90},
    "set_frame_duration_all": {"filename": "{F}", "duration_ms": 90},
    "set_frame_timing": {"filename": "{F}", "preset": "walk"},
    "set_layer": {"filename": "{F}", "layer_name": "body"},
    "set_layer_visibility": {"filename": "{F}", "layer_name": "body", "visible": False},
    "set_layer_opacity": {"filename": "{F}", "layer_name": "body", "opacity": 128},
    "set_layer_blend_mode": {"filename": "{F}", "layer_name": "body", "mode": "multiply"},
    "delete_layer": {"filename": "{F}", "layer_name": "arm"},
    "rename_layer": {"filename": "{F}", "layer_name": "arm", "new_name": "arm2"},
    "duplicate_layer": {"filename": "{F}", "layer_name": "arm"},
    "reorder_layer": {"filename": "{F}", "layer_name": "arm", "position": 1},
    "merge_layer_down": {"filename": "{F}", "layer_name": "arm"},
    "flatten_sprite": {"filename": "{F}"},
    "delete_frame": {"filename": "{F}", "frame_index": 2},
    "duplicate_frame_range": {"filename": "{F}", "start_frame": 1, "end_frame": 1},
    "copy_frame": {"filename": "{F}", "source_frame": 1},
    "propagate_frame_to_range": {"filename": "{F}", "source_frame": 1, "start_frame": 2, "end_frame": 2, "overwrite": True},
    "resize_canvas": {"filename": "{F}", "width": 40, "height": 40},
    "crop_canvas": {"filename": "{F}", "x": 0, "y": 0, "width": 24, "height": 24},
    "get_sprite_info": {"filename": "{F}"},
    "layer_report": {"filename": "{F}"},
    "ensure_layers_present": {"filename": "{F}", "layer_names": ["body"]},
    "validate_scene": {"filename": "{F}", "required_layers": ["body"]},
    "copy_layers_between_sprites": {"source_filename": "{F}", "target_filename": "{D}/new.aseprite", "layer_names": ["body"]},
    # drawing
    "draw_pixels": {"filename": "{F}", "pixels": [{"x": 1, "y": 1, "color": "#00ff00"}]},
    "draw_line": {"filename": "{F}", "x1": 0, "y1": 0, "x2": 9, "y2": 4},
    "draw_rectangle": {"filename": "{F}", "x": 0, "y": 0, "width": 4, "height": 4},
    "fill_area": {"filename": "{F}", "x": 0, "y": 0},
    "draw_circle": {"filename": "{F}", "center_x": 10, "center_y": 10, "radius": 3},
    "draw_pixels_at": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "pixels": [{"x": 1, "y": 1, "color": "#00ff00"}]},
    "draw_line_at": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x1": 0, "y1": 0, "x2": 9, "y2": 4},
    "draw_rectangle_at": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 0, "y": 0, "width": 4, "height": 4},
    "draw_circle_at": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "center_x": 10, "center_y": 10, "radius": 3},
    "fill_area_at": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 6, "y": 6},
    "draw_polygon": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "points": [{"x": 0, "y": 0}, {"x": 8, "y": 0}, {"x": 4, "y": 8}]},
    "draw_path": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "points": [{"x": 0, "y": 0}, {"x": 8, "y": 3}, {"x": 4, "y": 8}]},
    "apply_gradient_rect": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 0, "y": 0, "width": 8, "height": 8,
                            "color_start": "#ff0000", "color_end": "#0000ff"},
    "draw_ellipse_at": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "center_x": 10, "center_y": 10, "radius_x": 4, "radius_y": 2},
    "draw_clean_line": {"filename": "{F}", "layer_name": "body", "x1": 0, "y1": 0, "x2": 9, "y2": 4, "color": "#000000"},
    "draw_smooth_curve": {"filename": "{F}", "layer_name": "body", "points": [[0, 0], [8, 2], [4, 8]], "color": "#202030"},
    "draw_text": {"filename": "{F}", "text": "AB", "x": 1, "y": 1, "font": "{D}/font"},
    "measure_text": {"text": "AB", "font": "{D}/font"},
    "list_text_fonts": {},
    "dither_fill": {"filename": "{F}", "layer_name": "body", "x": 0, "y": 0, "width": 8, "height": 8, "colors": ["#ff0000", "#0000ff"]},
    "apply_dither_gradient": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 0, "y": 0, "width": 8, "height": 8,
                              "color_start": "#ff0000", "color_end": "#0000ff"},
    "apply_dither_pattern": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 0, "y": 0, "width": 8, "height": 8,
                             "color_a": "#ff0000", "color_b": "#0000ff"},
    "antialias_lines": {"filename": "{F}", "layer_name": "body", "line_color": "#202030"},
    "outline_sprite": {"filename": "{F}", "layer_name": "body"},
    "outline_cel": {"filename": "{F}", "layer_name": "body", "frame_index": 1},
    "outline_native": {"filename": "{F}", "layer_name": "body"},
    "extract_lineart": {"filename": "{F}", "layer_name": "body"},
    "recolor_lineart": {"filename": "{F}", "layer_name": "body", "color": "#101020"},
    # cels and regions
    "set_cel_position": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 1, "y": 1},
    "create_cel": {"filename": "{F}", "layer_name": "empty", "frame_index": 1},
    "clear_cel": {"filename": "{F}", "layer_name": "body", "frame_index": 1},
    "copy_cel": {"filename": "{F}", "layer_name": "body", "source_frame": 1, "target_frame": 2, "replace": True},
    "set_cel_opacity": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "opacity": 128},
    "propagate_cels": {"filename": "{F}", "layer_names": ["body"], "source_frame": 1, "start_frame": 2, "end_frame": 2, "replace": True},
    "move_region": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 4, "y": 4, "width": 4, "height": 4, "dest_x": 20, "dest_y": 20},
    "copy_region": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 4, "y": 4, "width": 4, "height": 4, "dest_x": 20, "dest_y": 20},
    "erase_region": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "x": 4, "y": 4, "width": 4, "height": 4},
    "erase_color": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "color": "#d04648"},
    "replace_color": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "from_color": "#d04648", "to_color": "#00ff00"},
    "adjust_hsl": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "hue_shift": 20},
    "flip_layer": {"filename": "{F}", "layer_name": "body", "frame_index": 1},
    "rotate_layer": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "angle": 90},
    # animation
    "tween_cel_positions": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2, "start_x": 0, "start_y": 0, "end_x": 4, "end_y": 4},
    "offset_cel_positions": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2, "dx": 1, "dy": 1},
    "tween_cel_positions_eased": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2, "start_x": 0, "start_y": 0, "end_x": 4, "end_y": 4},
    "oscillate_cel_positions": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2},
    "tween_cel_opacity_eased": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2, "start_opacity": 255, "end_opacity": 100},
    "tween_cel_scale_eased": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2, "start_scale": 1.0, "end_scale": 1.5},
    "set_tag": {"filename": "{F}", "name": "run", "from_frame": 1, "to_frame": 2},
    "delete_tag": {"filename": "{F}", "name": "walk"},
    "set_onion_skin": {"filename": "{F}", "enabled": True},
    "render_onion_skin": {"filename": "{F}", "frame_index": 2, "output_filename": "{D}/onion.png"},
    "compare_frames": {"filename": "{F}", "frame_a": 1, "frame_b": 2},
    "analyze_animation": {"filename": "{F}"},
    "audit_animation": {"filename": "{F}"},
    "animation_sanitize": {"filename": "{F}"},
    "animation_workflow_guide": {},
    "animate_layer_path": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2, "dx": 2, "dy": 1},
    "squash_stretch": {"filename": "{F}", "layer_name": "body", "frame_index": 1, "amount": 0.2},
    "subpixel_move": {"filename": "{F}", "layer_name": "body", "source_frame": 1, "target_frame": 2, "dx": 0.5, "dy": 0},
    "apply_overlap": {"filename": "{F}", "leader_layer": "body", "follower_layers": ["arm"]},
    "build_loop": {"filename": "{F}", "keys": "1,2"},
    "generate_smear": {"filename": "{F}", "layer_name": "body", "frame_a": 1, "frame_b": 2, "target_frame": 2},
    "draw_slash_arc": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "center_x": 16, "center_y": 16, "radius": 8,
                       "start_deg": 0, "end_deg": 90},
    # colour and palette
    "get_palette": {"filename": "{F}"},
    "set_palette": {"filename": "{F}", "colors": ["#000000", "#ffffff", "#d04648"]},
    "remap_colors_in_cel_range": {"filename": "{F}", "layer_name": "body", "start_frame": 1, "end_frame": 2,
                                  "mappings": [{"from": "#d04648", "to": "#00ff00"}]},
    "list_palette_presets": {},
    "apply_palette_preset": {"filename": "{F}", "preset": "pico8"},
    "generate_color_ramp": {"base_color": "#d04648"},
    "quantize_to_palette": {"filename": "{F}"},
    "set_color_mode": {"filename": "{F}", "mode": "rgb"},
    "extract_palette": {"filename": "{F}"},
    "reduce_colors": {"filename": "{F}", "max_colors": 4},
    "gradient_map": {"filename": "{F}", "layer_name": "body", "colors": ["#101020", "#ffffff"]},
    "shade_color": {"color": "#d04648"},
    "suggest_outline_color": {"filename": "{F}"},
    "analyze_palette": {"filename": "{F}"},
    "get_color_stats": {"filename": "{F}"},
    # reading
    "get_pixel_color": {"filename": "{F}", "x": 5, "y": 5},
    "get_pixels_rect": {"filename": "{F}", "x": 0, "y": 0, "width": 8, "height": 8},
    "get_composite_pixel": {"filename": "{F}", "x": 5, "y": 5},
    "get_composite_rect": {"filename": "{F}", "x": 0, "y": 0, "width": 8, "height": 8},
    "read_pixel_map": {"filename": "{F}", "layer": "body", "x": 0, "y": 0, "w": 24, "h": 24},
    "write_pixel_map": {"filename": "{F}", "layer": "body", "rows": ["ab", "ba"], "legend": {"a": "#00ff00", "b": "#0000ff"}},
    "view_region": {"filename": "{F}", "layer": "body"},
    "replace_colors_in_region": {"filename": "{F}", "layer": "body", "frame": 1, "region": "0,0,32,32",
                                 "mapping_json": {"#d04648": "#00ff00"}},
    "paint_many": {"filename": "{F}", "layer": "body", "frame": 1, "ops_json": [{"op": "pixel", "x": 1, "y": 1, "color": "#fff"}]},
    # slices, tiles
    "create_slice": {"filename": "{F}", "name": "s2", "x": 0, "y": 0, "width": 4, "height": 4},
    "set_slice_center": {"filename": "{F}", "name": "box", "x": 1, "y": 1, "width": 2, "height": 2},
    "set_slice_pivot": {"filename": "{F}", "name": "box", "x": 1, "y": 1},
    "list_slices": {"filename": "{F}"},
    "delete_slice": {"filename": "{F}", "name": "box"},
    "create_tilemap_layer": {"filename": "{F}", "layer_name": "tiles2", "tile_width": 8, "tile_height": 8},
    "draw_on_tile": {"filename": "{F}", "layer_name": "tiles", "tile_index": 1, "pixels": [{"x": 1, "y": 1, "color": "#00ff00"}]},
    "set_tiles": {"filename": "{F}", "layer_name": "tiles", "frame_index": 1, "tiles": [{"col": 0, "row": 0, "tile_index": 1}]},
    "get_tile_at": {"filename": "{F}", "layer_name": "tiles", "frame_index": 1, "col": 0, "row": 0},
    "get_tilemap_info": {"filename": "{F}", "layer_name": "tiles"},
    # export and import
    "export_sprite": {"filename": "{F}", "output_filename": "{D}/out.png"},
    "copy_sprite": {"filename": "{F}", "output_filename": "{D}/copy.aseprite"},
    "export_frame": {"filename": "{F}", "frame_index": 1, "output_filename": "{D}/frame.png"},
    "export_spritesheet": {"filename": "{F}", "output_filename": "{D}/sheet.png"},
    "export_layers": {"filename": "{F}", "output_directory": "{D}/layers"},
    "export_tag": {"filename": "{F}", "tag_name": "walk", "output_filename": "{D}/tag.gif"},
    "export_layer_png": {"filename": "{F}", "output_filename": "{D}/layer.png", "layer_name": "body"},
    "import_image_as_layer": {"filename": "{F}", "image_path": "{D}/in.png", "layer_name": "imported"},
    # lint, style, clean-up, projection
    "lint_pixel_art": {"filename": "{F}"},
    "readability_preview": {"filename": "{F}"},
    "pixel_art_guide": {},
    "analyze_style": {"filename": "{F}"},
    "analyze_structure": {"filename": "{F}"},
    "cleanup_sprite": {"filename": "{F}", "layer_name": "body"},
    "draw_iso_floor": {"filename": "{F}", "layer_name": "body", "cols": 2, "rows": 2},
    "draw_iso_box": {"filename": "{F}", "layer_name": "body", "x": 16, "y": 16, "right": 6, "left": 6, "height": 6},
    "draw_projection_line": {"filename": "{F}", "layer_name": "body", "x": 2, "y": 2, "length": 10, "direction": "se", "color": "#000000"},
    "skew_to_projection": {"filename": "{F}", "source_layer": "body", "face": "top", "target_layer": "skewed", "x": 4, "y": 4,
                           "source_x": 4, "source_y": 4, "source_width": 8, "source_height": 8},
    "draw_oblique_box": {"filename": "{F}", "layer_name": "body", "x": 4, "y": 4, "width": 8, "height": 8, "depth": 4},
    "draw_topdown_block": {"filename": "{F}", "layer_name": "body", "x": 4, "y": 4, "width": 8, "top_height": 4, "front_height": 4},
    "draw_projection_grid": {"filename": "{F}", "projection": "iso"},
    "check_projection_lines": {"filename": "{F}"},
    # layer organisation, proposals, reference
    "organize_layers": {"filename": "{F}", "plan_json": [{"op": "rename", "layer": "arm", "name": "arm2"}]},
    "split_layer": {"filename": "{F}", "layer": "body", "boxes": [[4, 4, 8, 8]]},
    "list_elements": {"filename": "{F}"},
    "propose_fixes": {"filename": "{F}"},
    "apply_fixes": {"filename": "{F}", "source_hash": "{HASH}", "accept": "all"},
    "compare_to_reference": {"filename": "{F}", "layer_name": "arm", "reference_layer": "body"},
    "match_to_reference": {"filename": "{F}", "layer_name": "arm", "reference_layer": "body", "dry_run": True},
    # strict check, perspective, solids
    "inspect_pixels": {"filename": "{F}", "layer_name": "body"},
    "recognize_perspective": {"filename": "{F}", "layer_name": "body"},
    "check_perspective": {"filename": "{F}", "camera": "iso", "layer_name": "body"},
    "draw_perspective_guides": {"filename": "{F}", "camera": "iso", "points": [[10, 10]]},
    "block_out": {"filename": "{F}", "camera": "iso", "solids": [BLOCK]},
    "draw_on_face": {"filename": "{F}", "camera": "iso", "solid": BLOCK, "face": "side", "origin": "16,26",
                     "marks": [{"type": "planks", "n": 2, "dir": "u", "color": "#2A1B22"}]},
    # whole picture
    "value_study": {"filename": "{F}", "references": ["{D}/in.png"]},
    "check_composition": {"filename": "{F}", "subject": ["body"], "overlays": [{"name": "title", "x": 0, "y": 0, "w": 8, "h": 8}]},
    "preview_crops": {"filename": "{F}", "view": "16x16", "sizes": ["24x16"], "overlays": [{"image": "{D}/in.png", "x": 1, "y": 1}]},
    "compare_versions": {"before": "{F}", "after": "{F}", "locked": ["body"]},
    # a figure in a scene
    "shade_volumes": {"filename": "{F}", "layer_name": "body", "ramp": ["#201020", "#804040", "#f0c0a0"],
                      "forms": [{"kind": "ellipsoid", "center": [16, 16], "radii": [8, 8]}]},
    "check_grounding": {"filename": "{F}", "figure": ["body"], "ground": "body"},
    "vanishing_guides": {"filename": "{F}", "horizon": 8, "points": {"a": [40, 8]}, "through": [[4, 30]],
                         "edges": [{"edge": [0, 0, 20, 4]}]},
    # native effects
    "adjust_hsl_native": {"filename": "{F}", "layer_name": "body", "hue": 20},
    "adjust_brightness_contrast": {"filename": "{F}", "layer_name": "body", "brightness": 10},
    "invert_colors": {"filename": "{F}", "layer_name": "body"},
    "apply_convolution": {"filename": "{F}", "layer_name": "body", "matrix": "blur-3x3"},
    "list_convolution_matrices": {},
    # script, servers
    "run_lua_script": {"script": 'print("hello")'},
    "start_preview_server": {"directory": "{D}", "port": PORT},
    "stop_preview_server": {"port": PORT},
}


def _fill(value, env):
    if isinstance(value, str):
        return _sub(value, env)
    if isinstance(value, list):
        return [_fill(v, env) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, env) for k, v in value.items()}
    return value


def _sub(text, env):
    for k, v in env.items():
        text = text.replace("{" + k + "}", str(v))
    return text


@pytest.fixture(scope="module")
def env(base_dir):
    """The sample sprite and a folder for outputs."""
    d = f"{BASE}/every"
    os.makedirs(d, exist_ok=True)
    f = f"{d}/sample.aseprite"
    ok("create_canvas", width=32, height=32, filename=f)
    ok("add_layer", filename=f, layer_name="body")
    ok("add_layer", filename=f, layer_name="arm")
    ok("draw_rectangle_at", filename=f, layer_name="body", frame_index=1, x=4, y=4, width=16, height=16, color="#D04648", fill=True)
    ok("draw_rectangle_at", filename=f, layer_name="arm", frame_index=1, x=22, y=8, width=6, height=10, color="#4670D0", fill=True)
    ok("add_frame", filename=f)
    ok("draw_rectangle_at", filename=f, layer_name="body", frame_index=2, x=6, y=4, width=16, height=16, color="#D04648", fill=True)
    ok("set_tag", filename=f, name="walk", from_frame=1, to_frame=2)
    ok("create_slice", filename=f, name="box", x=2, y=2, width=8, height=8)
    ok("create_tilemap_layer", filename=f, layer_name="tiles", tile_width=8, tile_height=8)
    ok("draw_on_tile", filename=f, layer_name="tiles", tile_index=1, pixels=[{"x": 1, "y": 1, "color": "#00ff00"}])
    ok("add_layer", filename=f, layer_name="empty")
    ok("draw_pixels_at", filename=f, layer_name="arm", frame_index=1, pixels=[{"x": 30, "y": 30, "color": "#4670D0"}])  # a stray bit to fix
    _bitmap_font(f"{d}/font")
    from PIL import Image
    Image.new("RGBA", (6, 6), (200, 40, 40, 255)).save(f"{d}/in.png")
    ok("create_canvas", width=8, height=8, filename=f"{d}/new.aseprite")
    return {"F": f, "D": d}


def test_every_tool_has_an_entry():
    registered = {t.name for t in run(mcp.list_tools())}
    assert registered - set(ARGS) == set(), "tools without a row in ARGS (add minimal valid arguments)"
    assert set(ARGS) - registered == set(), "rows in ARGS for tools that do not exist"


@pytest.mark.parametrize("tool", sorted(ARGS))
def test_tool_runs_through_the_mcp_layer(tool, env):
    d = env["D"]
    f = f"{d}/{tool}.aseprite"    # a fresh copy per tool: nothing depends on what an earlier tool did
    shutil.copy(env["F"], f)
    env = {**env, "F": f}
    args = dict(ARGS[tool])
    if tool == "apply_fixes":
        proposed = call("propose_fixes", filename=f)
        args["source_hash"] = proposed.split('"source_hash": "')[1].split('"')[0]
        args["accept"] = "all"
        args["min_confidence"] = 0.0
    if tool == "stop_preview_server":
        ok("start_preview_server", directory=d, port=PORT)
    try:
        text = call(tool, **_fill(args, env))
    finally:
        if tool == "start_preview_server":
            call("stop_preview_server", port=PORT)
    assert not text.startswith(ERRORS), f"{tool}: {text[:400]}"


# Tools that make the file they are given (or have no file): a missing path is not an error for them.
_MAKES_FILE = {"create_canvas", "copy_layers_between_sprites"}


@pytest.mark.parametrize("tool", sorted(t for t, a in ARGS.items() if "filename" in a and t not in _MAKES_FILE))
@pytest.mark.parametrize("kind", ["absolute", "relative"])
def test_a_missing_file_gives_the_same_clear_message_in_every_tool(tool, kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)    # a tool that creates its file would otherwise litter the clone
    path = str(tmp_path / "nowhere" / "x.aseprite") if kind == "absolute" else "nowhere/x.aseprite"
    args = _fill(dict(ARGS[tool]), {"F": path, "D": str(tmp_path)})
    text = call(tool, **args)
    assert "not found" in text and os.path.abspath(path) in text, (tool, text[:300])
    assert kind == "absolute" or os.getcwd() in text, (tool, text[:300])
    assert not os.path.exists(path), tool


def test_copy_layers_between_sprites_names_a_missing_source(tmp_path):
    text = call("copy_layers_between_sprites", source_filename=str(tmp_path / "no.aseprite"),
                target_filename=str(tmp_path / "t.aseprite"), layer_names=["a"])
    assert "not found" in text and "Error executing" not in text, text


# ---------------------------------------------------------------- dead imports and names


def _modules():
    return [importlib.import_module(m.name) for m in pkgutil.walk_packages(aseprite_mcp.__path__, "aseprite_mcp.")
            if not m.name.startswith("aseprite_mcp.ai.")]


def test_every_module_imports():
    assert len(_modules()) > 50


def _imports_exist(mod):
    """Every `from x import name` in the file, also inside functions (a lazy import fails only when it runs)."""
    bad = []
    tree = ast.parse(open(mod.__file__, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target = importlib.util.resolve_name("." * node.level + (node.module or ""), mod.__package__ or mod.__name__) \
                if node.level else node.module
            try:
                m = importlib.import_module(target)
            except ImportError:
                bad.append(f"{mod.__name__}:{node.lineno}: cannot import module {target}")
                continue
            for a in node.names:
                if a.name != "*" and not hasattr(m, a.name):
                    try:
                        importlib.import_module(f"{target}.{a.name}")
                    except ImportError:
                        bad.append(f"{mod.__name__}:{node.lineno}: {target} has no {a.name}")
    return bad


def _unbound_globals(mod):
    """Names a function reads as globals that the module does not define (a pyflakes-style check with symtable)."""
    import builtins
    table = symtable.symtable(open(mod.__file__, encoding="utf-8").read(), mod.__file__, "exec")
    bad, stack = [], [table]
    while stack:
        t = stack.pop()
        stack.extend(t.get_children())
        if t.get_type() != "function" and t is not table:
            continue
        for s in t.get_symbols():
            if t is not table and s.is_global() and s.is_referenced() and not s.is_assigned() \
                    and not hasattr(mod, s.get_name()) and not hasattr(builtins, s.get_name()):
                bad.append(f"{mod.__name__}: {t.get_name()}() uses undefined name {s.get_name()}")
    return bad


def test_no_dead_imports_or_undefined_names():
    problems = []
    for mod in _modules():
        problems += _imports_exist(mod) + _unbound_globals(mod)
    assert problems == []
