"""The server's call layer (aseprite_mcp/__init__.py): one lock per sprite file across processes,
failures sent as errors, unknown argument names refused. Direct Python calls skip all of it."""
import asyncio
import inspect
import json
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from PIL import Image
from conftest import BASE, run
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

import aseprite_mcp.tools  # noqa: F401
from aseprite_mcp import mcp
from aseprite_mcp.core import filelock, pixels
from aseprite_mcp.tools import canvas, pixel_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WORKER = textwrap.dedent("""
    import asyncio, json, sys
    import aseprite_mcp.tools
    from aseprite_mcp import mcp
    path, who = sys.argv[1], int(sys.argv[2])
    for i in range(10):
        ops = json.dumps([{"op": "pixel", "x": who * 10 + i, "y": 0, "color": "#112233"}])
        out = asyncio.run(mcp.call_tool("paint_many", dict(filename=path, layer="top", frame=1, ops_json=ops)))
        assert '"written": true' in out[0].text, out[0].text
""")


def _sprite(name):
    path = f"{BASE}/{name}.aseprite"
    run(canvas.create_canvas(32, 4, path))
    run(canvas.add_layer(path, "top"))
    return path


def test_two_processes_writing_one_file_lose_nothing():
    path = _sprite("lock_two_procs")
    env = {**os.environ, "PYTHONPATH": ROOT, "PYTHONDONTWRITEBYTECODE": "1"}
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, path, str(who)], cwd=ROOT, env=env,
                              stderr=subprocess.PIPE, text=True) for who in (0, 1)]
    for p in procs:
        assert p.wait(timeout=240) == 0, p.stderr.read()
    alpha = pixels.read_image(path, 1, "top")[0, :, 3]
    assert list(np.nonzero(alpha)[0]) == list(range(20))


def test_a_lock_held_elsewhere_ends_in_a_clear_error(monkeypatch):
    path = _sprite("lock_timeout")
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent("""
        import asyncio, sys
        from aseprite_mcp.core.filelock import sprite_locks
        async def main():
            async with sprite_locks([sys.argv[1]]):
                print("held", flush=True)
                await asyncio.sleep(5)
        asyncio.run(main())"""), path], cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        monkeypatch.setattr(filelock, "WAIT_SECONDS", 0.3)
        start = time.time()
        with pytest.raises(ToolError, match="in use by another aseprite-mcp process"):
            run(mcp.call_tool("add_layer", dict(filename=path, layer_name="x")))
        assert time.time() - start < 3
    finally:
        holder.kill()
        holder.wait()


def test_a_lock_the_call_already_holds_is_not_taken_again(base_dir):
    async def nested():
        async with filelock.sprite_locks([f"{BASE}/nested.aseprite"], wait=0.2):
            async with filelock.sprite_locks([f"{BASE}/nested.aseprite"], wait=0.2):
                return "ok"
    assert run(nested()) == "ok"


def test_unknown_argument_names_are_refused_with_the_valid_ones():
    with pytest.raises(ToolError) as e:
        run(mcp.call_tool("export_layers", dict(filename="a.aseprite", output_dir="x")))
    text = str(e.value)
    assert "'output_dir'" in text and "did you mean 'output_directory'" in text and "valid arguments: filename, output_directory" in text


def test_aliases_still_work(base_dir):
    path = _sprite("alias")
    out = run(mcp.call_tool("add_layer", dict(filename=path, layer_name="a")))
    assert "added" in out[0].text


def test_failures_reach_the_client_as_errors_and_direct_calls_still_return_text(base_dir):
    path = _sprite("failure")
    ops = '[{"op":"pixel","x":1,"y":1,"color":"#fff"}]'
    direct = run(pixel_map.paint_many(path, "nope", 1, ops))
    assert direct.startswith("Failed") and "not found" in direct

    async def over_stdio():
        env = {k: v for k, v in os.environ.items() if k != "ASEPRITE_USER_FOLDER"}
        params = StdioServerParameters(command=sys.executable, args=["-m", "aseprite_mcp"], cwd=ROOT, env=env)
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            bad = await s.call_tool("paint_many", dict(filename=path, layer="nope", frame=1, ops_json=ops))
            unknown = await s.call_tool("paint_many", dict(filename=path, layer="top", frame=1, ops_json=ops, colour="red"))
            return bad, unknown
    bad, unknown = run(over_stdio())
    assert bad.isError and bad.content[0].text == direct
    assert unknown.isError and "Unknown argument 'colour'" in unknown.content[0].text


@pytest.mark.parametrize("tool, args", [
    ("get_sprite_info", dict(filename="/nonexistent/nope.aseprite")),
    ("export_frame", dict(frame_index=99, output_filename="@/o.png")),
    ("apply_palette_preset", dict(preset="nope")),
    ("set_layer_blend_mode", dict(layer_name="top", mode="nope")),
    ("draw_text", dict(layer_name="top", frame_index=1, text="a", x=0, y=0, color="#fff", font="nofont")),
    ("import_image_as_layer", dict(image_path="@/o.png", layer_name="top", mode="bogus")),
    ("copy_frame", dict(source_frame=1, target_frame=99)),
    ("inspect_pixels", dict(region="1,2,3")),
    ("value_study", dict(tones=9)),
    ("check_composition", dict(subject="top", view="1,2")),
    ("preview_crops", dict(sizes='["big"]')),
    ("compare_versions", dict(before="/nonexistent/a.aseprite", after="/nonexistent/b.aseprite")),
    ("check_perspective", dict(camera="sideways")),
    ("recognize_perspective", dict(region="1,2,3")),
    ("draw_perspective_guides", dict(points="[1,2")),
    ("block_out", dict(camera="sideways", solids='[{"kind": "disc", "radius": 4, "thickness": 1}]')),
    ("draw_on_face", dict(solid='{"kind": "disc", "radius": 4, "thickness": 1}', face="nowhere", marks='[{"type": "point", "at": [1, 1]}]')),
])
def test_refusals_in_any_wording_reach_the_client_as_errors(base_dir, tool, args):
    path = _sprite("refusal-" + tool)
    Image.new("RGBA", (2, 2)).save(os.path.join(os.path.dirname(path), "o.png"))
    args = {k: v.replace("@", os.path.dirname(path)) if isinstance(v, str) else v for k, v in args.items()}
    props = {t.name: t.inputSchema["properties"] for t in run(mcp.list_tools())}[tool]
    args.update({k: path for k in ("filename",) if k in props and "filename" not in args})
    with pytest.raises(ToolError) as e:
        run(mcp.call_tool(tool, args))
    assert "validation error" not in str(e.value) and "Unknown argument" not in str(e.value), e.value   # the tool refused


def test_a_list_works_where_a_tool_takes_comma_separated_text(tmp_path):
    """propose_fixes hands ids out as a list, so apply_fixes and its neighbours take one back."""
    from aseprite_mcp.core.params import ListText
    path = str(tmp_path / "ids.aseprite")
    text = lambda tool, **a: "".join(getattr(c, "text", "") for c in asyncio.run(mcp.call_tool(tool, a)))
    text("create_canvas", width=40, height=40, filename=path)
    text("draw_rectangle_at", filename=path, layer_name="Layer 1", frame_index=1, x=8, y=8, width=20, height=20, color="#604080", fill=True)
    text("draw_rectangle_at", filename=path, layer_name="Layer 1", frame_index=1, x=8, y=8, width=20, height=20, color="#181020", fill=False)
    text("draw_pixels_at", filename=path, layer_name="Layer 1", frame_index=1, pixels=[{"x": 15, "y": 8, "color": "#f0e0d0"}])
    found = json.loads(text("propose_fixes", filename=path, layer="Layer 1", steps=["outline", "islands"]))
    ids = [p["id"] for p in found["proposals"]]
    assert ids
    text("apply_fixes", filename=path, layer="Layer 1", steps=["outline", "islands"], source_hash=found["source_hash"], accept=ids, in_place=True)
    assert "#181020" in text("get_pixel_color", filename=path, x=15, y=8, layer_name="Layer 1").lower()
    text("lint_pixel_art", filename=path, checks=["jaggies", "outline_gaps"], line_colors=["#181020"])
    convert = ListText.__metadata__[0].func
    assert convert(["a-1", "b-2"]) == "a-1,b-2" and convert([[1, 2], [3, 4]]) == "1,2;3,4" and convert("a,b") == "a,b"
    assert convert([5, 6]) == "5,6" and convert(["a-1,a-2", "b-1"]) == "a-1,a-2,b-1" and convert([]) == ""


def test_text_parameters_documented_as_lists_all_accept_lists():
    import re
    for tool in asyncio.run(mcp.list_tools()):
        fn = mcp._tool_manager.get_tool(tool.name).fn
        for name, hint in inspect.get_annotations(fn, eval_str=True).items():
            doc = re.search(rf"^\s+{name}(?: \([^)]*\))?: .*", tool.description or "", re.M)
            if doc and re.search(r"comma-separated|proposal ids", doc.group(0), re.I):
                assert hasattr(hint, "__metadata__"), f"{tool.name}.{name} refuses a list"


@pytest.mark.parametrize("text, failed", [
    ("Width and height must be > 0", True), ("Colors must use #RRGGBB values", True), ("Slice name cannot be empty", True),
    ("Unsupported easing (linear)", True), ("Polygon requires at least 3 points", True), ("Output file /a b/c.png already exists", True),
    ("Directory /x not found", True), ("Frame 9 out of range (sprite has 1 frame)", True),
    ("Layer 'must be red' visibility set to True in a.aseprite", False), ("Frame 1 copied to frame 2 in a.aseprite", False),
    ("Layer '404 not found' added to /x/a.aseprite", False), ("Frame 1 exported to /art/page not found.png at 1x", False),
    ("Font 'x' not found. Call list_text_fonts to see what is available", True), ("Layer not found: 'x'. The sprite has 'a'", True),
    ("File x.aseprite not found (tried /y/x.aseprite; the server runs in /y)", True), ("File /y/x.aseprite not found", True),
    ("Tag 'needs at least' deleted from a.aseprite", False), ("OK: nothing to draw (text has no visible glyphs)", False), ('{"score": 1}', False),
])
def test_refusals_are_told_from_results(text, failed):
    from aseprite_mcp import _FAILURE
    assert bool(_FAILURE.match(text)) == failed


def test_what_a_lua_script_prints_is_its_result(tmp_path):
    call = lambda s: asyncio.run(mcp.call_tool("run_lua_script", {"script": s}))[0].text
    assert call("print(\"Layer 'shade' not found, creating it\")").startswith("Layer 'shade' not found")
    assert call('print("Invalid pixels: 0")').startswith("Invalid pixels: 0")
    with pytest.raises(ToolError, match="Script failed"):
        call("error('boom')")
    for path in ("nowhere.aseprite", str(tmp_path / "nowhere.aseprite")):
        with pytest.raises(ToolError, match="not found"):
            asyncio.run(mcp.call_tool("run_lua_script", {"script": "print(1)", "filename": path}))
