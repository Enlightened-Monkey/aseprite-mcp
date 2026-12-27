"""The real server: `python -m aseprite_mcp` over stdio, driven by the mcp client library.

Covers what in-process tool tests cannot: start-up, tool registration, and
several server processes running Aseprite at the same time (each must get its
own Aseprite user folder: see aseprite_env in core/commands.py).
"""
import asyncio
import json
import os
import pathlib
import sys

from conftest import BASE, run
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from aseprite_mcp import mcp as local_server

ROOT = pathlib.Path(__file__).resolve().parent.parent
USER_FOLDER_SCRIPT = 'print("CFG=" .. app.fs.userConfigPath)'


def _params():
    env = {k: v for k, v in os.environ.items() if k != "ASEPRITE_USER_FOLDER"}  # let each server pick its own
    return StdioServerParameters(command=sys.executable, args=["-m", "aseprite_mcp"], cwd=str(ROOT), env=env)


async def _call(session, name, **args):
    res = await session.call_tool(name, args)
    assert not res.isError, (name, res.content)
    return "\n".join(c.text for c in res.content if c.type == "text")


async def _tool_names():
    async with stdio_client(_params()) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        return {t.name for t in (await s.list_tools()).tools}


def test_every_tool_module_is_registered_in_the_running_server():
    import aseprite_mcp.tools  # noqa: F401  (the server imports them all)
    served = run(_tool_names())
    local = {t.name: local_server._tool_manager.get_tool(t.name).fn.__module__ for t in run(local_server.list_tools())}
    assert served == set(local)
    modules = {p.stem for p in (ROOT / "aseprite_mcp" / "tools").glob("*.py") if not p.stem.startswith("_")}  # _lua.py holds shared Lua text, no tools
    assert modules == {m.rsplit(".", 1)[1] for m in local.values()}, "a tool module registers no tool"
    assert {"layer_report", "read_pixel_map", "compare_to_reference", "match_to_reference", "propose_fixes",
            "inspect_pixels", "recognize_perspective", "check_perspective", "draw_perspective_guides",
            "block_out", "draw_on_face",
            "value_study", "check_composition", "preview_crops", "compare_versions"} <= served


async def _session_work(tag):
    """One server: make a file, paint it a few times, report on it, read it back. Returns its Aseprite config folder."""
    path = f"{BASE}/server_{tag}.aseprite"
    async with stdio_client(_params()) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        await _call(s, "create_canvas", width=16, height=16, filename=path)
        await _call(s, "add_layer", filename=path, layer_name="body")
        for i in range(3):
            await _call(s, "draw_rectangle_at", filename=path, layer_name="body", frame_index=1,
                        x=i, y=i, width=4, height=4, color="#D04648", fill=True)
        report = json.loads(await _call(s, "layer_report", filename=path))
        grid = await _call(s, "read_pixel_map", filename=path, layer="body", frame=1, x=0, y=0, w=8, h=8)
        cfg = await _call(s, "run_lua_script", script=USER_FOLDER_SCRIPT)
    return path, report, grid, cfg.split("CFG=", 1)[1].strip()


def test_server_answers_layer_report_and_read_pixel_map():
    path, report, grid, _ = run(_session_work("one"))
    body = next(r for r in report["layers"] if r["name"] == "body")
    assert body["bbox"] == [0, 0, 6, 6] and body["opaque_pixels"] > 0 and body["colors"] == 1
    assert "#d04648" in grid.lower() and os.path.exists(path)


def test_two_servers_at_once_both_write_files_with_separate_user_folders():
    async def both():
        return await asyncio.gather(_session_work("a"), _session_work("b"))
    (pa, _, _, cfg_a), (pb, _, _, cfg_b) = run(both())
    assert os.path.exists(pa) and os.path.exists(pb)
    assert cfg_a != cfg_b and "aseprite-mcp-" in cfg_a and "aseprite-mcp-" in cfg_b
    assert not cfg_a.startswith(os.path.expanduser("~/.config"))
