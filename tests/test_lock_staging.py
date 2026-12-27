"""A file with a locked layer is replaced only by a copy that was checked, and only if nobody saved it meanwhile."""
import errno
import glob
import os
import shutil
import signal
import subprocess
import sys
import time
import tracemalloc

import pytest
from conftest import BASE, run
from mcp.server.fastmcp.exceptions import ToolError
from test_locked_layers import LUA, PIXEL, call, locked_art, read

import aseprite_mcp
import aseprite_mcp.tools  # noqa: F401
from aseprite_mcp.core import commands, lockguard
from aseprite_mcp.core.commands import AsepriteCommand

DRAW_FREE = "local s = app.activeSprite s.layers[2]:cel(1).image:clear() s:saveAs(s.filename)"


@pytest.fixture
def sprite(base_dir, tmp_path):
    """The sprite of test_locked_layers, alone in its own folder."""
    folder = f"{BASE}/stage_{tmp_path.name}"
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/a.aseprite"
    ok, out = AsepriteCommand.execute_lua_script_checked(LUA % path)
    assert ok, out
    return path


def leftovers(path):
    return [n for n in os.listdir(os.path.dirname(path)) if "mcp-stage" in n]


def artist_file(sprite):
    """What the artist has open: the same sprite with the locked art repainted."""
    other = sprite.replace("a.aseprite", "artist.aseprite")
    ok, out = AsepriteCommand.execute_lua_script_checked(LUA.replace("200, 40, 40", "10, 220, 60") % other)
    assert ok, out
    return other


def artist_save(sprite, other):
    shutil.copy(other, sprite)
    return read(sprite)


def test_a_save_by_another_program_survives_a_call_that_wrote_nothing(sprite):
    other = artist_file(sprite)
    with lockguard.around_call("recognize_perspective", {"filename": sprite}) as made:
        AsepriteCommand.execute_lua_script_checked("print('OK')", sprite)
        saved = artist_save(sprite, other)
    assert not made.violation and read(sprite) == saved and not leftovers(sprite)


def test_a_save_by_another_program_stops_a_writing_call(sprite):
    other = artist_file(sprite)
    with lockguard.around_call("draw_pixels_at", {"filename": sprite}) as made:
        AsepriteCommand.execute_lua_script_checked("print('OK')", sprite)
        saved = artist_save(sprite, other)
        ok, out = AsepriteCommand.execute_lua_script_checked(DRAW_FREE, sprite)
        assert ok, out
    assert "saved by another program" in made.violation and read(sprite) == saved and not leftovers(sprite)


def test_an_unchecked_file_is_never_written(sprite, monkeypatch):
    def no_memory(*a, **k):
        raise MemoryError
    before = read(sprite)
    monkeypatch.setattr(lockguard, "layers_of", no_memory)
    with pytest.raises(ToolError, match="cannot be checked"):
        call("draw_pixels_at", filename=sprite, layer_name="free", frame_index=1, pixels=PIXEL)
    assert read(sprite) == before and not leftovers(sprite)
    assert "counts" in call("inspect_pixels", filename=sprite)          # reading still works


def test_a_file_that_cannot_be_parsed_counts_as_locked(sprite):
    with open(sprite, "r+b") as f:
        f.seek(132)
        f.write(b"\0\0")                                           # the first frame's magic number
    assert lockguard.has_locked(sprite)


def test_locked_art_moved_to_a_new_free_layer_is_refused(sprite):
    before = read(sprite)
    with pytest.raises(ToolError, match="layer 'art' is locked"):
        call("run_lua_script", filename=sprite, script=
             "local s = app.activeSprite local a = s.layers[1] local n = s:newLayer() "
             "s:newCel(n, 1, a:cel(1).image:clone(), a:cel(1).position) a:cel(1).image:clear() s:saveAs(s.filename)")
    with pytest.raises(ToolError, match="locked"):                 # a script may not just open the lock either
        call("run_lua_script", filename=sprite, script="local s = app.activeSprite s.layers[1].isEditable = true s:saveAs(s.filename)")
    assert read(sprite) == before and not leftovers(sprite)


SERVER = """
import sys
import aseprite_mcp.tools
from aseprite_mcp.core.commands import AsepriteCommand
AsepriteCommand.execute_lua_script_checked(sys.argv[2] + " local t = os.clock() while os.clock() - t < 40 do end", sys.argv[1])
"""


def test_a_server_stopped_in_the_middle_of_a_run_leaves_the_file(sprite):
    before = read(sprite)
    root = os.path.dirname(os.path.dirname(os.path.abspath(aseprite_mcp.__file__)))
    server = subprocess.Popen([sys.executable, "-c", SERVER, sprite, DRAW_FREE], start_new_session=True,
                              env={**os.environ, "PYTHONPATH": root})
    try:
        deadline = time.time() + 30
        saved = False
        while not saved and time.time() < deadline and server.poll() is None:
            copies = glob.glob(f"{os.path.dirname(sprite)}/.a.mcp-stage-*")
            saved = any(read(c) not in (b"", before) for c in copies) or read(sprite) != before
            time.sleep(0.05)
        assert saved, "the script never saved"
        time.sleep(0.3)
    finally:
        os.killpg(server.pid, signal.SIGTERM)                      # the group this test started
        server.wait(timeout=30)
    assert read(sprite) == before


def test_a_killed_aseprite_changes_nothing(sprite, monkeypatch):
    real = subprocess.run

    def killed(cmd, **kwargs):
        real(cmd, **kwargs)
        raise subprocess.CalledProcessError(-9, cmd, "", "")
    before = read(sprite)
    monkeypatch.setattr(commands.subprocess, "run", killed)
    ok, why = AsepriteCommand.execute_lua_script_checked(DRAW_FREE, sprite)
    assert not ok and "signal 9" in why and read(sprite) == before and not leftovers(sprite)


def test_checking_does_not_hold_the_pixels_of_every_cel(base_dir):
    path = f"{BASE}/stage_big.aseprite"
    ok, out = AsepriteCommand.execute_lua_script_checked(f"""
        local s = Sprite(512, 512)
        local img = s.cels[1].image
        for i = 2, 24 do
            s:newEmptyFrame()
            local c = img:clone()
            c:clear(app.pixelColor.rgba(i, 9, 9, 255))
            s:newCel(s.layers[1], i, c, Point(0, 0))
        end
        s.layers[1].isEditable = false
        s:saveAs("{path}")
        print("OK")""")
    assert ok, out
    data = read(path)
    tracemalloc.start()
    try:
        layers = lockguard.layers_of(data)[0]
    finally:
        held, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert len(layers[0]["cels"]) == 23 and held < 1e6 and peak < 10e6, (held, peak)


@pytest.mark.parametrize("why", ["read-only folder", "full disk"])
def test_no_room_for_the_copy_refuses_the_write_and_leaves_nothing(sprite, monkeypatch, why):
    folder, before = os.path.dirname(sprite), read(sprite)
    if why == "read-only folder":
        os.chmod(folder, 0o555)
    else:
        real = lockguard._Stage._copy

        def full(stage, where):
            if where == folder:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(stage, where)
        monkeypatch.setattr(lockguard._Stage, "_copy", full)
    try:
        with pytest.raises(ToolError, match="cannot write .*nothing was written"):
            call("draw_pixels_at", filename=sprite, layer_name="free", frame_index=1, pixels=PIXEL)
        assert "counts" in call("inspect_pixels", filename=sprite)
    finally:
        os.chmod(folder, 0o755)
    assert read(sprite) == before and not leftovers(sprite)


def test_an_existing_locked_cel_is_not_overwritten_by_a_copy_of_a_frame(sprite):
    build = sprite.replace("a.aseprite", "b.aseprite")
    ok, out = AsepriteCommand.execute_lua_script_checked(LUA.replace('spr:saveAs("%s")', """
        for _ = 2, 3 do spr:newEmptyFrame() end
        art.isEditable = true
        local b = art:cel(1).image:clone()
        b:drawPixel(1, 1, app.pixelColor.rgba(1, 2, 200, 255))
        spr:newCel(art, 2, b, art:cel(1).position)
        spr:newCel(art, 3, art:cel(1).image:clone(), art:cel(1).position)
        art.isEditable = false
        spr:saveAs("%s")""") % build)
    assert ok, out
    before = read(build)
    for tool, args in (("copy_frame", dict(source_frame=2, target_frame=3)),
                       ("propagate_frame_to_range", dict(source_frame=2, start_frame=1, end_frame=3))):
        with pytest.raises(ToolError, match="locked"):
            call(tool, filename=build, **args)
        assert read(build) == before, tool
    art = locked_art(build)["art"]
    call("add_frame", filename=build)
    call("duplicate_frame_range", filename=build, start_frame=2, end_frame=3)
    call("copy_frame", filename=build, source_frame=2)
    call("delete_frame", filename=build, frame_index=3)
    assert set(locked_art(build)["art"].values()) <= set(art.values()) and not leftovers(build)


def test_scripts_that_name_the_file_reach_the_copy_and_exports_keep_its_name(sprite):
    out = call("run_lua_script", script=f'local s = app.open("{sprite}") s.layers[2]:cel(1).image:clear() s:saveAs(s.filename) print(s.filename)')
    assert sprite in out and "mcp-stage" not in out and not leftovers(sprite)
    folder = os.path.dirname(sprite)
    call("add_frame", filename=sprite)
    call("export_spritesheet", filename=sprite, output_filename=f"{folder}/sheet.png", data_filename=f"{folder}/sheet.json")
    data = read(f"{folder}/sheet.json")
    assert b"mcp-stage" not in data and b'"a ' in data and not leftovers(sprite)
    shutil.rmtree(folder)


@pytest.mark.parametrize("box", [(4, 2, 20, 20), (-3, -2, 40, 40), (0, 0, 32, 32)])
def test_crop_canvas_may_cut_a_locked_background(base_dir, box):
    path = f"{BASE}/stage_bg_{box[0]}_{box[2]}.aseprite"
    ok, out = AsepriteCommand.execute_lua_script_checked(f"""
        local s = Sprite(32, 32)
        local img = s.cels[1].image
        for p in img:pixels() do p(app.pixelColor.rgba(p.x * 7, p.y * 7, 90, 255)) end
        app.activeLayer = s.layers[1]
        app.command.BackgroundFromLayer()
        s.layers[1].isEditable = false
        s:saveAs("{path}")
        print("OK")""")
    assert ok, out
    assert lockguard.layers_of(read(path))[0][0]["background"]
    x, y, w, h = box
    call("crop_canvas", filename=path, x=x, y=y, width=w, height=h)
    assert lockguard.layers_of(read(path))[0][0]["locked"]


def test_a_copy_that_was_never_checked_is_not_kept(sprite, tmp_path):
    before, other = read(sprite), artist_file(sprite)
    script = tmp_path / "s.lua"
    script.write_text("print(1)")
    with lockguard.around_call("t", {}) as guard, lockguard.around_run(["--batch", sprite, "--script", str(script)]) as started:
        shutil.copy(other, started.args[1])       # the run changed the locked art, then ended in an exception: no done()
    assert "locked" in guard.violation and read(sprite) == before and not leftovers(sprite)


def test_a_long_non_latin_name_can_be_staged(sprite):
    path = sprite.replace("a.aseprite", "\u3042" * 80 + ".aseprite")
    os.rename(sprite, path)
    call("draw_pixels_at", filename=path, layer_name="free", frame_index=1, pixels=PIXEL)
    assert not leftovers(path)
