import contextlib
import os
from ..core import lockguard
from ..core.commands import AsepriteCommand, lua_escape, reject_traversal, missing
from .. import mcp
from ._lua import FIND_LAYER, layer_note

@mcp.tool()
async def create_canvas(width: int, height: int, filename: str = "canvas.aseprite") -> str:
    """Create a new Aseprite canvas with specified dimensions.

    Args:
        width: Width of the canvas in pixels
        height: Height of the canvas in pixels
        filename: Name of the output file (default: canvas.aseprite)
    """
    if width <= 0 or height <= 0:
        return "Width and height must be > 0"
    err = reject_traversal(filename)
    if err:
        return err

    safe_path = lua_escape(filename.replace("\\", "/"))
    script = f"""
    local spr = Sprite({width}, {height})
    spr:saveAs("{safe_path}")
    print("OK")
    """

    success, output = AsepriteCommand.execute_lua_script_checked(script)
    if success and not os.path.exists(filename):
        success, output = False, "Aseprite exited 0 but wrote no file"

    if success:
        return f"Canvas created successfully: {filename}"
    else:
        return f"Failed to create canvas: {output}"

@mcp.tool()
async def add_layer(filename: str, layer_name: str, group: str = "") -> str:
    """Add a new layer to the Aseprite file.

    Args:
        filename: Name of the Aseprite file to modify
        layer_name: Name of the new layer
        group: Optional group to place the new layer inside, by name or
            "group/subgroup" path (default: top level)
    """
    if not os.path.exists(filename):
        return missing(filename)

    safe_layer_name = lua_escape(layer_name)
    safe_group = lua_escape(group)
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end

    local parent, why = nil
    if "{safe_group}" ~= "" then
        parent, why = find_layer(spr, "{safe_group}")
        if not parent then print("ERROR:" .. (why or "Group not found")) return end
        if not parent.isGroup then print("ERROR:Target is not a group") return end
    end

    local lyr
    app.transaction(function()
        lyr = spr:newLayer()
        lyr.name = "{safe_layer_name}"
        if parent then lyr.parent = parent end
    end)
    note_layer(lyr)

    spr:saveAs(spr.filename)
    print("OK")
    """

    success, output = AsepriteCommand.execute_lua_script_checked(script, filename)

    if success:
        location = f" inside group '{group}'" if group else ""
        return f"Layer '{layer_name}' added{location} to {filename}." + layer_note(output)
    else:
        return f"Failed to add layer: {output}"

@mcp.tool()
async def add_group(filename: str, group_name: str, parent_group: str = "") -> str:
    """Add a new, empty group layer.

    Combine with add_layer(group=...) / duplicate_layer(group=...) to build a
    grouped layer structure.

    Args:
        filename: Name of the Aseprite file to modify
        group_name: Name of the new group
        parent_group: Optional existing group to nest the new group inside, by
            name or "group/subgroup" path (default: top level)
    """
    if not os.path.exists(filename):
        return missing(filename)

    safe_group = lua_escape(group_name)
    safe_parent = lua_escape(parent_group)
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end

    local parent, why = nil
    if "{safe_parent}" ~= "" then
        parent, why = find_layer(spr, "{safe_parent}")
        if not parent then print("ERROR:" .. (why or "Parent group not found")) return end
        if not parent.isGroup then print("ERROR:Target is not a group") return end
    end

    local grp
    app.transaction(function()
        grp = spr:newGroup()
        grp.name = "{safe_group}"
        if parent then grp.parent = parent end
    end)
    note_layer(grp)

    spr:saveAs(spr.filename)
    print("OK")
    """

    success, output = AsepriteCommand.execute_lua_script_checked(script, filename)

    if success:
        location = f" inside '{parent_group}'" if parent_group else ""
        return f"Group '{group_name}' created{location} in {filename}." + layer_note(output)
    return f"Failed to create group: {output}"

@mcp.tool()
async def add_frame(filename: str) -> str:
    """Add a new frame to the Aseprite file.

    Args:
        filename: Name of the Aseprite file to modify
    """
    if not os.path.exists(filename):
        return missing(filename)
    
    script = """
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end

    app.transaction(function()
        spr:newFrame()
    end)

    spr:saveAs(spr.filename)
    print("OK")
    """

    success, output = AsepriteCommand.execute_lua_script_checked(script, filename)

    if success:
        return f"New frame added successfully to {filename}"
    else:
        return f"Failed to add frame: {output}"

@mcp.tool()
async def set_frame(filename: str, frame_index: int) -> str:
    """Set the active frame by index (1-based).

    Args:
        filename: Name of the Aseprite file to modify
        frame_index: Frame index starting at 1
    """
    if not os.path.exists(filename):
        return missing(filename)

    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end

    local idx = {frame_index}
    if idx < 1 or idx > #spr.frames then
        print("ERROR:Frame index out of range") return
    end

    app.transaction(function()
        app.activeFrame = spr.frames[idx]
    end)

    spr:saveAs(spr.filename)
    print("OK")
    """

    success, output = AsepriteCommand.execute_lua_script_checked(script, filename)

    if success:
        return f"Active frame set to {frame_index} in {filename}"
    else:
        return f"Failed to set frame: {output}"

@mcp.tool()
async def set_frame_duration(filename: str, frame_index: int, duration_ms: int) -> str:
    """Set the duration of a frame in milliseconds.

    Args:
        filename: Name of the Aseprite file to modify
        frame_index: Frame index starting at 1
        duration_ms: Duration in milliseconds
    """
    if not os.path.exists(filename):
        return missing(filename)
    if duration_ms <= 0:
        return "Duration must be > 0"

    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end

    local idx = {frame_index}
    if idx < 1 or idx > #spr.frames then
        print("ERROR:Frame index out of range") return
    end

    app.transaction(function()
        spr.frames[idx].duration = {duration_ms} / 1000.0
    end)

    spr:saveAs(spr.filename)
    print("OK")
    """

    success, output = AsepriteCommand.execute_lua_script_checked(script, filename)

    if success:
        return f"Frame {frame_index} duration set to {duration_ms}ms in {filename}"
    else:
        return f"Failed to set frame duration: {output}"

@mcp.tool()
async def set_layer(filename: str, layer_name: str, create_if_missing: bool = False,
                    locked: bool | None = None) -> str:
    """Check that a layer exists, create it (create_if_missing), or lock / unlock it (locked).

    A locked layer, and every layer in a locked group, keeps its pixels: no tool or script of this server
    can change, move or delete them until it is unlocked. Lock the art that must survive before editing around it.

    The active layer is not stored in the file, so later calls do not remember it: draw_pixels, draw_line,
    draw_rectangle, draw_circle and fill_area always use the bottom layer. To draw on a chosen layer use
    draw_pixels_at, draw_line_at, draw_rectangle_at, draw_circle_at, fill_area_at or paint_many.

    Args:
        filename: Name of the Aseprite file to modify
        layer_name: Layer name to activate
        create_if_missing: Create layer if it does not exist
        locked: true locks the layer or group, false unlocks it (default: leave it as it is)
    """
    if not os.path.exists(filename):
        return missing(filename)

    create_flag = "true" if create_if_missing else "false"
    lock_lua = {None: "nil", True: "true", False: "false"}[locked]
    safe_layer_name = lua_escape(layer_name)

    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end

    {FIND_LAYER}
    local target, why
    if {create_flag} then target, why = layer_for(spr, "{safe_layer_name}")
    else target, why = find_layer(spr, "{safe_layer_name}") end
    if not target then print("ERROR:" .. (why or layer_gone(spr, "{safe_layer_name}"))) return end
    app.activeLayer = target
    if {lock_lua} ~= nil then target.isEditable = not {lock_lua} end

    spr:saveAs(spr.filename)
    print("OK")
    """

    with lockguard.unlocking() if locked is False else contextlib.nullcontext():
        success, output = AsepriteCommand.execute_lua_script_checked(script, filename)

    if success:
        if locked is not None:
            return f"Layer '{layer_name}' {'locked' if locked else 'unlocked'} in {filename}"
        return f"Active layer set to '{layer_name}' in {filename}"
    else:
        return f"Failed to set layer: {output}"
