"""Bridge between Aseprite documents and numpy pixel arrays.

Pixel-level algorithms (linting, anti-aliasing, ramps, dithering...) are
written in Python against plain RGBA arrays so they can be unit-tested
without Aseprite. Aseprite is only used for I/O: these helpers render a
frame or a layer to a temporary PNG and read it back, or write an array
into a cel.

Arrays are uint8 with shape (height, width, 4), RGBA, sprite-global
coordinates (cel offsets are already applied).
"""
import os
import re
import shutil
import tempfile

import numpy as np
from PIL import Image

from .commands import AsepriteCommand, lua_escape, missing
from .lua import FIND_LAYER, IS_LOCKED


def _lua_path(path: str) -> str:
    return lua_escape(os.path.abspath(path).replace("\\", "/"))


def _tmp_png() -> str:
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    return path


def read_image(filename: str, frame: int = 1, layer: str = "") -> np.ndarray:
    """Read a frame as an RGBA array.

    With layer empty, returns the composite of all visible layers (what
    the viewer sees). With a layer name (group paths allowed), returns
    only that layer's cel, canvas-sized; an empty cel yields a fully
    transparent array.

    Raises:
        ValueError: on a missing file, bad frame index or unknown layer.
    """
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    out = _tmp_png()
    safe_layer = lua_escape(layer)
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local idx = {int(frame)}
    if idx < 1 or idx > #spr.frames then print("ERROR:Frame index out of range") return end
    local img = Image(spr.width, spr.height, ColorMode.RGB)
    if "{safe_layer}" == "" then
        img:drawSprite(spr, idx)
    else
        local layer, why = resolve_layer(spr, "{safe_layer}")
        if not layer then print("ERROR:" .. (why:gsub("^layer", "Layer"))) return end
        if layer.isGroup then print("ERROR:Layer is a group: {safe_layer}") return end
        if layer.isTilemap then print("ERROR:Layer '{safe_layer}' is a tilemap layer; pixel tools cannot read it") return end
        local cel = layer:cel(idx)
        if cel then
            -- Convert via a temporary sprite so indexed/gray cels render as RGB.
            local tmp = Sprite(spr.width, spr.height, spr.colorMode)
            tmp:setPalette(spr.palettes[1])
            tmp.cels[1].image = cel.image
            tmp.cels[1].position = cel.position
            img:drawSprite(tmp, 1)
            tmp:close()
        end
    end
    img:saveAs("{_lua_path(out)}")
    print("OK")
    """
    try:
        ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
        if not ok:
            raise ValueError(output.strip() or "Aseprite failed to render image")
        with Image.open(out) as im:
            return np.array(im.convert("RGBA"), dtype=np.uint8)
    finally:
        if os.path.exists(out):
            os.remove(out)


def read_scene(filename: str, frame: int = 1, refs: tuple[str, ...] = ()) -> dict:
    """The whole layered picture of one frame, in ONE Aseprite run. Nothing is saved.

    Returns {"w", "h", "frames", "composite": canvas RGBA, "layers", "groups", "refs"}.
    layers: pixel layers bottom to top, each {"path": "group/name", "names": tuple, "ipath": "#2/1",
    "visible": own eye, "shown": it and all its groups visible, "opacity", "cel_opacity", "group_alpha",
    "blend", "normal_blend", "z", "x", "y", "img": the whole cel (art outside the canvas kept) or None}.
    A tilemap layer is rendered, so its img is clipped to the canvas.
    refs: layer names / paths (core/lua.py rule); refs[ref] = {"ipath", "group", "img": that layer or group
    rendered alone at canvas size, hidden or not}.

    Raises:
        ValueError: on a missing file, bad frame index or unknown layer.
    """
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    folder = tempfile.mkdtemp(prefix="ase-scene-")
    wanted = ", ".join(f'"{lua_escape(r)}"' for r in refs)
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local idx = {int(frame)}
    if idx < 1 or idx > #spr.frames then print("ERROR:Frame index out of range") return end
    local dir = "{_lua_path(folder)}"
    local found = {{}}
    for i, ref in ipairs({{ {wanted} }}) do
        local layer, why = resolve_layer(spr, ref)
        if not layer then print("ERROR:" .. (why:gsub("^layer", "Layer"))) return end
        found[i] = layer
    end
    local function canvas()
        local img = Image(spr.width, spr.height, ColorMode.RGB)
        img:drawSprite(spr, idx)
        return img
    end
    print("SIZE\t" .. spr.width .. "\t" .. spr.height .. "\t" .. #spr.frames)
    canvas():saveAs(dir .. "/composite.png")
    -- render one layer or group alone: hide its siblings at every level, then put the eyes back
    local function solo(target, file)
        local saved, node = {{}}, target
        while node ~= spr do
            for _, l in ipairs(node.parent.layers) do
                saved[#saved + 1] = {{ l, l.isVisible }}
                l.isVisible = l == node
            end
            node = node.parent
        end
        canvas():saveAs(file)
        for i = #saved, 1, -1 do saved[i][1].isVisible = saved[i][2] end
    end
    local n = 0
    local function walk(layers, prefix)
        for i, l in ipairs(layers) do
            local ipath = prefix .. i
            local name = l.name:gsub("[\\t\\r\\n]", " ")
            local blend = l.blendMode or BlendMode.NORMAL
            local row = {{ "L", ipath, l.isGroup and 1 or 0, l.isVisible and 1 or 0, l.opacity or 255,
                          blend == BlendMode.NORMAL and 1 or 0, math.floor(blend), 0, 0, 0, 0, "", name }}
            local cel = not l.isGroup and l:cel(idx)
            if l.isTilemap then   -- rendered, at full opacity so it is not applied twice
                n = n + 1
                row[12] = n .. ".png"
                row[8] = 255
                local opacity = l.opacity
                l.opacity = 255
                if cel then row[8], row[9], cel.opacity = cel.opacity, cel.zIndex, 255 end
                solo(l, dir .. "/" .. row[12])
                l.opacity = opacity
            elseif cel then
                n = n + 1
                row[12] = n .. ".png"
                row[8], row[9], row[10], row[11] = cel.opacity, cel.zIndex, cel.position.x, cel.position.y
                local img = cel.image
                if spr.colorMode ~= ColorMode.RGB then   -- convert through a temporary sprite of the cel's size
                    local tmp = Sprite(img.width, img.height, spr.colorMode)
                    tmp:setPalette(spr.palettes[1])
                    tmp.transparentColor = spr.transparentColor
                    tmp.cels[1].image = img
                    img = Image(tmp.width, tmp.height, ColorMode.RGB)
                    img:drawSprite(tmp, 1)
                    tmp:close()
                    app.activeSprite = spr
                end
                img:saveAs(dir .. "/" .. row[12])
            end
            print(table.concat(row, "\t"))
            if l.isGroup then walk(l.layers, ipath .. "/") end
        end
    end
    walk(spr.layers, "")
    for i, layer in ipairs(found) do
        solo(layer, dir .. "/ref" .. i .. ".png")
        print("R\t" .. i .. "\t" .. path_of(layer):sub(2) .. "\t" .. (layer.isGroup and 1 or 0))
    end
    print("OK")
    """

    def load(name):
        with Image.open(os.path.join(folder, name)) as im:
            return np.array(im.convert("RGBA"), dtype=np.uint8)

    try:
        ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
        if not ok:
            raise ValueError(output.strip() or "Aseprite failed to read the sprite")
        rows = [line.split("\t") for line in output.splitlines()]
        w, h, frames = next((int(r[1]), int(r[2]), int(r[3])) for r in rows if r[0] == "SIZE")
        scene = {"w": w, "h": h, "frames": frames, "composite": load("composite.png"), "layers": [], "groups": [], "refs": {}}
        seen = {}   # index path -> (names, shown, alpha of the groups above and itself)
        for r in rows:
            if r[0] == "R":
                scene["refs"][refs[int(r[1]) - 1]] = {"ipath": "#" + r[2], "group": r[3] == "1",
                                                      "img": load(f"ref{r[1]}.png")}
            if r[0] != "L":
                continue
            ipath, group, visible, opacity, normal, blend, cel_opacity, z, x, y, png, name = r[1:13]
            names, shown, alpha = seen.get(ipath.rpartition("/")[0], ((), True, 1.0))
            entry = {"names": names + (name,), "path": "/".join(names + (name,)), "ipath": "#" + ipath,
                     "visible": visible == "1", "shown": shown and visible == "1", "opacity": int(opacity),
                     "blend": int(blend), "normal_blend": normal == "1", "group_alpha": alpha}
            if group == "1":
                seen[ipath] = (entry["names"], entry["shown"], alpha * entry["opacity"] / 255)
                scene["groups"].append(entry)
            else:
                entry.update(cel_opacity=int(cel_opacity), z=int(z), x=int(x), y=int(y), img=load(png) if png else None)
                scene["layers"].append(entry)
        return scene
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _check_new_name(layer: str) -> None:
    if re.fullmatch(r"#[\d/]+", layer):
        raise ValueError(f"layer name '{layer}' looks like an index path; pick another name")


def write_image(filename: str, layer: str, frame: int, pixels: np.ndarray,
                create: bool = False, exclusive: bool = False, above: str = "",
                expect: np.ndarray | None = None, finish: bool = False,
                hide: bool = True) -> dict:
    """Replace a layer's cel at a frame with a canvas-sized RGBA array.

    One run, one save: every check happens before the file changes. The cel is
    replaced by a fresh one (a linked cel is not touched in its other frames;
    the old cel's opacity, z-index, colour, data and properties are kept; art of
    the old cel outside the canvas is kept too) and created when missing. The sprite must be in RGB mode. Layer names follow
    the rule in core/lua.py: an index or group path means exactly that layer, a
    bare name the top-level layer of that name (a single nested one when there
    is none; several matches are refused with their index paths).

    create: add the layer first, but only when the name matches no layer the
    creating rule reuses (a top-level one, or the exact path): a nested
    namesake is never touched, a new top-level layer is made.
    exclusive: with create, an existing top-level namesake (or sibling, with
    `above`) is an error, so a tool that promises a NEW layer never writes over one.
    above: with create, the new layer goes directly above this layer, in its
    group, with its opacity and blend mode; a new cel takes the opacity and
    z-index of that layer's cel.
    expect: what read_image returned for this layer and frame; when the cel
    differs now (another process saved in between) nothing is written. Only
    for in-place writes: a new layer leaves the read layer untouched.
    finish: for a result layer, also fill every other frame with what `above`
    (or, without it, the composite) shows now; with `hide` (default) also hide
    that source (or, without it, every other top-level layer).

    Returns {"hidden": [names hidden], "path": index path of the written layer}.
    A new layer shifts the index paths above it by one.

    Raises:
        ValueError: on a missing file/layer, bad frame, wrong array shape,
        a non-RGB sprite or a cel that changed since `expect` was read.
    """
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    if not os.access(filename, os.W_OK):
        raise ValueError(f"cannot write {filename}: read-only file or folder")
    arr = np.asarray(pixels, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("pixels must have shape (height, width, 4)")
    if expect is not None and np.shape(expect) != arr.shape:
        raise ValueError("expect must have the same shape as pixels")
    src, was = _tmp_png(), _tmp_png()
    Image.fromarray(arr, "RGBA").save(src)
    if expect is not None:
        Image.fromarray(np.asarray(expect, dtype=np.uint8), "RGBA").save(was)
    safe_layer = lua_escape(layer)
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    if spr.colorMode ~= ColorMode.RGB then print("ERROR:Sprite must be in RGB color mode") return end
    local idx = {int(frame)}
    if idx < 1 or idx > #spr.frames then print("ERROR:Frame index out of range") return end
    local src = Image{{ fromFile = "{_lua_path(src)}" }}
    if src.width ~= spr.width or src.height ~= spr.height then
        print("ERROR:Image size " .. src.width .. "x" .. src.height ..
              " does not match sprite " .. spr.width .. "x" .. spr.height)
        return
    end
    local above, layer, why
    if "{lua_escape(above)}" ~= "" then
        above, why = resolve_layer(spr, "{lua_escape(above)}")
        if not above then print("ERROR:" .. (why:gsub("^layer", "Layer"))) return end
    end
    if {"true" if create else "false"} then
        layer, why = own_layer(spr, "{safe_layer}")
        if why then print("ERROR:" .. why) return end
        if layer and {"true" if exclusive else "false"} then
            print("ERROR:Layer '{safe_layer}' already exists; give a new name") return
        end
        if not layer then
            layer, why = new_layer_above(spr, "{safe_layer}", above, {"true" if exclusive else "false"})
            if not layer then print("ERROR:" .. why) return end
        end
    else
        layer, why = resolve_layer(spr, "{safe_layer}")
        if not layer then print("ERROR:" .. (why:gsub("^layer", "Layer"))) return end
    end
    if layer.isGroup then print("ERROR:Layer is a group: {safe_layer}") return end
    if layer.isTilemap then print("ERROR:Layer '{safe_layer}' is a tilemap layer; pixel tools cannot write it") return end
    if {"true" if expect is not None else "false"} then
        local was = Image{{ fromFile = "{_lua_path(was)}" }}
        local cur = Image(spr.width, spr.height, ColorMode.RGB)
        local c = layer:cel(idx)
        if c then cur:drawImage(c.image, c.position) end
        for it in cur:pixels() do   -- transparent pixels match whatever their colour bytes say
            local a, b = it(), was:getPixel(it.x, it.y)
            if a ~= b and (app.pixelColor.rgbaA(a) > 0 or app.pixelColor.rgbaA(b) > 0) then
                print("ERROR:Layer '{safe_layer}' changed since it was read; read it again and retry") return
            end
        end
    end
    app.transaction(function()
        local old = layer:cel(idx)
        local keep = {{opacity = 255, z = 0}}
        local ref = old or (above and above:cel(idx))
        if ref then keep.opacity, keep.z = ref.opacity, ref.zIndex end
        if old then
            keep.color, keep.data, keep.props = old.color, old.data, {{}}
            for k, v in pairs(old.properties) do keep.props[k] = v end   -- old is deleted by newCel
        end
        -- old art outside the canvas stays: the new cel spans the canvas and the old cel
        local ox, oy = 0, 0
        local img = src
        if old then
            local p, im = old.position, old.image
            ox, oy = math.min(0, p.x), math.min(0, p.y)
            local w, h = math.max(spr.width, p.x + im.width) - ox, math.max(spr.height, p.y + im.height) - oy
            if w ~= spr.width or h ~= spr.height then
                img = Image(w, h, ColorMode.RGB)
                img:drawImage(im, Point(p.x - ox, p.y - oy), 255, BlendMode.SRC)
                img:drawImage(src, Point(-ox, -oy), 255, BlendMode.SRC)
            end
        end
        local cel = spr:newCel(layer, spr.frames[idx], img, Point(ox, oy))
        cel.opacity, cel.zIndex = keep.opacity, keep.z
        if old then
            cel.color, cel.data = keep.color, keep.data
            for k, v in pairs(keep.props) do cel.properties[k] = v end
        end
        if {"true" if finish else "false"} then
            for f = 1, #spr.frames do
                if f ~= idx then
                    local img = Image(spr.width, spr.height, ColorMode.RGB)
                    local c = above and above:cel(f)
                    if not above then img:drawSprite(spr, f)
                    elseif c then img:drawImage(c.image, c.position) end
                    local nc = spr:newCel(layer, spr.frames[f], img, Point(0, 0))
                    nc.opacity, nc.zIndex = c and c.opacity or 255, c and c.zIndex or 0
                end
            end
            if {"true" if hide else "false"} then
                if above then
                    if above.isVisible then above.isVisible = false print("HIDDEN:" .. above.name) end
                else
                    for _, l in ipairs(spr.layers) do
                        if l ~= layer and l.isVisible then l.isVisible = false print("HIDDEN:" .. l.name) end
                    end
                end
            end
        end
    end)
    spr:saveAs(spr.filename)
    print("PATH:" .. path_of(layer))
    print("OK")
    """
    try:
        ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
        if not ok:
            raise ValueError(output.strip() or "Aseprite failed to write image")
    finally:
        for p in (src, was):
            if os.path.exists(p):
                os.remove(p)
    lines = output.splitlines()
    return {"hidden": [x[len("HIDDEN:"):] for x in lines if x.startswith("HIDDEN:")],
            "path": next((x[len("PATH:"):] for x in lines if x.startswith("PATH:")), "")}


def write_result_layer(filename: str, target: str, frame: int, pixels: np.ndarray,
                       source: str = "", hide: bool = True) -> dict:
    """Put a tool's result on a NEW layer; returns {"hidden": [...], "path": ...}.

    The layer sits directly above `source` (same group, opacity, blend mode and
    cel z-index); without a source it goes on top. The other frames get a copy
    of what the source (or the composite) shows now, so no frame goes blank.
    With `hide` (default) the source, or without one every other top-level
    layer, is hidden. An existing layer of that name is an error: a result never
    overwrites. One Aseprite run and one save do all of it, so an interruption
    leaves the file as it was.
    """
    return write_image(filename, target, frame, pixels, create=True, exclusive=True, above=source,
                       finish=True, hide=hide)


def result_note(path: str) -> str:
    """Report line for a new layer: where it is and what shifted."""
    return f"new layer at index path {path}; index paths above it have shifted up by one"


def read_frames(filename: str, layer: str = "") -> list[np.ndarray]:
    """Read every frame (composite or one layer) as RGBA arrays."""
    return [read_image(filename, i, layer) for i in range(1, frame_count(filename) + 1)]


def frame_count(filename: str) -> int:
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    ok, output = AsepriteCommand.execute_lua_script_checked(
        'local spr = app.activeSprite\n'
        'if not spr then print("ERROR:No active sprite") return end\n'
        'print("FRAMES:" .. #spr.frames)', filename)
    if ok:
        for line in output.splitlines():
            if line.startswith("FRAMES:"):
                return int(line[len("FRAMES:"):])
    raise ValueError(output.strip() or "Could not read frame count")


def save_png(pixels: np.ndarray, path: str, scale: int = 1) -> str:
    """Save an RGBA array as a PNG, optionally nearest-neighbour upscaled."""
    im = Image.fromarray(np.asarray(pixels, dtype=np.uint8), "RGBA")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    im.save(path)
    return path


def create_sprite(path: str, pixels: np.ndarray, layer: str = "Layer 1") -> None:
    """Create a new RGB .aseprite file holding one layer with these pixels."""
    arr = np.asarray(pixels, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("pixels must have shape (height, width, 4)")
    src = _tmp_png()
    Image.fromarray(arr, "RGBA").save(src)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    script = f"""
    local spr = Sprite{{ fromFile = "{_lua_path(src)}" }}
    if not spr then print("ERROR:Could not load image") return end
    if spr.colorMode ~= ColorMode.RGB then app.command.ChangePixelFormat{{ format = "rgb" }} end
    spr.layers[1].name = "{lua_escape(layer)}"
    spr:saveAs("{_lua_path(path)}")
    print("OK")
    """
    try:
        ok, output = AsepriteCommand.execute_lua_script_checked(script)
        if not ok or not os.path.exists(path):
            raise ValueError(output.strip() or "Aseprite failed to create the sprite")
    finally:
        if os.path.exists(src):
            os.remove(src)


def _ensure(filename: str, layer: str, exclusive: bool) -> None:
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local l, why = own_layer(spr, "{lua_escape(layer)}")
    if why then print("ERROR:" .. why) return end
    if l then
        if {"true" if exclusive else "false"} then
            print("ERROR:Layer '{lua_escape(layer)}' already exists; give a new name") return
        end
        print("OK") return
    end
    l, why = layer_for(spr, "{lua_escape(layer)}")
    if not l then print("ERROR:" .. why) return end
    spr:saveAs(spr.filename)
    print("OK")
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not add layer")


def add_layer(filename: str, layer: str, exclusive: bool = False) -> None:
    """Add an empty top-level layer.

    Does nothing when a top-level layer of that name exists (a nested namesake
    does not count and is never touched), unless `exclusive`: then that
    top-level namesake is an error, so a tool that promises a NEW layer never
    writes over one. A name like "#2" is refused: tools read it as an index path.
    """
    _check_new_name(layer)
    _ensure(filename, layer, exclusive)


def ensure_layer(filename: str, layer: str) -> None:
    """Make sure `layer` is there for a write: an index or group path must exist;
    a bare name reuses the top-level layer of that name or adds one (a nested
    namesake is not reused). A new name that looks like an index path is refused.
    """
    _ensure(filename, layer, False)


def hide_layers_except(filename: str, keep: str) -> list[str]:
    """Hide every top-level layer except `keep`; returns the names hidden."""
    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    for _, l in ipairs(spr.layers) do
        if l.name ~= "{lua_escape(keep)}" and l.isVisible then
            l.isVisible = false
            print("HIDDEN:" .. l.name)
        end
    end
    spr:saveAs(spr.filename)
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not hide layers")
    return [line[len("HIDDEN:"):] for line in output.splitlines() if line.startswith("HIDDEN:")]


def hide_layer(filename: str, layer: str) -> list[str]:
    """Hide one layer (name or path) in every frame; returns the names hidden."""
    script = f"""
    {FIND_LAYER}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local l, why = find_layer(spr, "{lua_escape(layer)}")
    if not l then print("ERROR:" .. (why or "Layer not found: {lua_escape(layer)}")) return end
    if l.isVisible then
        l.isVisible = false
        print("HIDDEN:" .. l.name)
    end
    spr:saveAs(spr.filename)
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not hide layer")
    return [line[len("HIDDEN:"):] for line in output.splitlines() if line.startswith("HIDDEN:")]


def list_layers(filename: str) -> list[str]:
    """Paths ("group/child") of every layer that holds pixels (no groups, no tilemap layers), bottom to top."""
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    script = """
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local function walk(layers, prefix)
        for _, l in ipairs(layers) do
            local path = prefix .. l.name
            if l.isGroup then walk(l.layers, path .. "/") elseif not l.isTilemap then print("LAYER:" .. path) end
        end
    end
    walk(spr.layers, "")
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not list layers")
    return [line[len("LAYER:"):] for line in output.splitlines() if line.startswith("LAYER:")]


def layer_flags(filename: str) -> list[tuple[str, bool, bool]]:
    """(path, is_group, shown) of every layer, bottom to top; shown means the layer and all its groups are visible."""
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    script = """
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local function walk(layers, prefix, shown)
        for _, l in ipairs(layers) do
            local path, vis = prefix .. l.name, shown and l.isVisible
            print("LAYER:" .. (l.isGroup and "1" or "0") .. (vis and "1" or "0") .. path)
            if l.isGroup then walk(l.layers, path .. "/", vis) end
        end
    end
    walk(spr.layers, "", true)
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not list layers")
    return [(r[2:], r[0] == "1", r[1] == "1") for r in
            (line[len("LAYER:"):] for line in output.splitlines() if line.startswith("LAYER:"))]


def check_layer_name(layer: str) -> None:
    """Refuse "/art", "group/" and "group//art": the layer lookup drops empty parts, so such a name means an existing layer that comparing names would miss."""
    if "/" in layer and not all(layer.split("/")):
        raise ValueError(f"layer name '{layer}' has an empty part between slashes; write it as 'group/layer'")


def resolve_target(filename: str, layer: str) -> dict:
    """What a write to `layer` (write_image with create) would hit, decided by the same rule in one place.

    Returns {"path": index path of the existing layer, or None when it would be created,
    "group", "shown", "locked"}; for a layer still to be created, shown and locked are those of the group
    it would be created in. Use "path" for every later read, write and check of this layer.
    """
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    check_layer_name(layer)
    script = f"""
    {FIND_LAYER}
    {IS_LOCKED}
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local l, why = own_layer(spr, "{lua_escape(layer)}")
    if why then print("ERROR:" .. why) return end
    local at = l
    if not at then
        local group, _, unclear = group_for(spr, "{lua_escape(layer)}")
        if unclear then print("ERROR:" .. unclear) return end
        at = group
    end
    local shown, up = true, at
    while up and up ~= spr do
        shown = shown and up.isVisible
        up = up.parent
    end
    print("TARGET:" .. (l and path_of(l) or "-") .. " " .. ((l and l.isGroup) and 1 or 0) .. " " ..
          (shown and 1 or 0) .. " " .. ((at and is_locked(at)) and 1 or 0))
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not look up the layer")
    path, group, shown, locked = next(line[len("TARGET:"):] for line in output.splitlines()
                                      if line.startswith("TARGET:")).split(" ")
    return {"path": None if path == "-" else path, "group": group == "1", "shown": shown == "1", "locked": locked == "1"}


def parse_frames(filename: str, frames: str) -> list[int]:
    """"all", "3", "2-5" or "1,3,4" -> list of 1-based frame indices."""
    total = frame_count(filename)
    spec = (frames or "all").strip().lower()
    if spec == "all":
        return list(range(1, total + 1))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(v) for v in part.split("-", 1))
            out += list(range(a, b + 1))
        elif part:
            out.append(int(part))
    bad = [f for f in out if not 1 <= f <= total]
    if bad:
        raise ValueError(f"Frame(s) out of range 1-{total}: {bad}")
    return out


def get_durations(filename: str) -> list[int]:
    """Per-frame durations in ms."""
    ok, output = AsepriteCommand.execute_lua_script_checked(
        'local spr = app.activeSprite\n'
        'if not spr then print("ERROR:No active sprite") return end\n'
        'for i, f in ipairs(spr.frames) do print("DUR:" .. math.floor(f.duration * 1000 + 0.5)) end',
        filename)
    if not ok:
        raise ValueError(output.strip() or "Could not read durations")
    return [int(line[4:]) for line in output.splitlines() if line.startswith("DUR:")]


def set_durations(filename: str, durations: dict[int, int]) -> None:
    """Set durations (ms) for 1-based frame indices."""
    body = "\n".join(f"spr.frames[{int(i)}].duration = {int(ms) / 1000}" for i, ms in durations.items())
    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    {body}
    spr:saveAs(spr.filename)
    print("OK")
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not set durations")


def ensure_frames(filename: str, count: int) -> None:
    """Append empty frames until the sprite has at least `count` frames."""
    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    while #spr.frames < {int(count)} do
        local f = spr:newEmptyFrame(#spr.frames + 1)
        f.duration = spr.frames[#spr.frames - 1].duration
    end
    spr:saveAs(spr.filename)
    print("OK")
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not add frames")


def resequence_frames(filename: str, keys: list[int], sequence: list[int], tag: str = "") -> None:
    """Replace the key frames with copies arranged in `sequence`.

    keys: 1-based frame indices used as drawings. sequence: positions into
    keys (0-based), e.g. [0, 1, 0, 2] for A-B-A-C. Copies every layer's cel
    (image and position) and the duration; the new frames take the place of
    the keys, and an optional tag covers them.
    """
    seq = ", ".join(str(keys[i]) for i in sequence)
    k = ", ".join(str(i) for i in keys)
    script = f"""
    local spr = app.activeSprite
    if not spr then print("ERROR:No active sprite") return end
    local keys = {{{k}}}
    local seq = {{{seq}}}
    for _, i in ipairs(keys) do
        if i < 1 or i > #spr.frames then print("ERROR:Frame " .. i .. " out of range") return end
    end
    local layers = {{}}
    local function walk(ls)
        for _, l in ipairs(ls) do
            if l.isGroup then walk(l.layers) else layers[#layers + 1] = l end
        end
    end
    walk(spr.layers)
    local last = math.max(table.unpack(keys))
    app.transaction(function()
        -- Build the new run after the last key, then delete the keys
        -- (a sprite can never lose its last frame this way).
        for n, src in ipairs(seq) do
            local f = spr:newEmptyFrame(last + n)
            f.duration = spr.frames[src].duration
            for _, l in ipairs(layers) do
                local c = l:cel(src)
                if c then
                    local cel = spr:newCel(l, f, c.image:clone(), c.position)
                    cel.opacity = c.opacity
                end
            end
        end
        table.sort(keys, function(a, b) return a > b end)
        for _, i in ipairs(keys) do spr:deleteFrame(spr.frames[i]) end
        local start = last + 1 - #keys
        if "{lua_escape(tag)}" ~= "" then
            spr:newTag(start, start + #seq - 1).name = "{lua_escape(tag)}"
        end
    end)
    spr:saveAs(spr.filename)
    print("OK")
    """
    ok, output = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(output.strip() or "Could not rebuild frames")
