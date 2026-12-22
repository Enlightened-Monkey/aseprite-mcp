"""Tidy a messy document: report on layers, apply a layer plan, split islands.

Layers are addressed by index path ("#12" or "#12/3": 1 = bottom layer, as in
the file) wherever a name is accepted; a plain name that matches several layers
is refused with the list of candidates. Every tool here compares the visible
composite of all frames before and after, checks that blend modes, opacity,
cels, frames and tags survived, and does not write the file when something
changed that the caller did not ask for.
"""
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np
from PIL import Image

from ..core.commands import AsepriteCommand, lua_escape, reject_traversal, missing
from ..core.lua import FIND_LAYER
from ..core.params import JsonText
from .. import mcp
from .layers import _BLEND_MODES

# --- Lua shared by every tool in this module --------------------------------

_BLENDS = "".join(f'{{{v}, "{k}"}},' for k, v in _BLEND_MODES.items())

_LUA_BASE = FIND_LAYER + """
local spr = app.activeSprite
if not spr then print("ERROR:No active sprite") return end
local BLENDS = {""" + _BLENDS + """}
local function blend_name(b)
    for _, e in ipairs(BLENDS) do if e[1] == b then return e[2] end end
    return tostring(b)
end
local function leaves(list, out)
    out = out or {}
    for _, l in ipairs(list) do
        if l.isGroup then leaves(l.layers, out) else out[#out + 1] = l end
    end
    return out
end
local function eff_visible(l)
    while true do
        if not l.isVisible then return false end
        if l.parent == spr then return true end
        l = l.parent
    end
end
local function is_inside(x, l)   -- x is l or lies below l
    while x ~= spr do
        if x == l then return true end
        x = x.parent
    end
    return false
end

local function doc_snapshot()
    local s = {frames = {}, tags = {}, comp = {}}
    for i, f in ipairs(spr.frames) do
        s.frames[i] = tostring(f.duration)
        local im = Image(spr.width, spr.height, ColorMode.RGB)
        im:drawSprite(spr, i)
        s.comp[i] = im
    end
    for _, t in ipairs(spr.tags) do
        s.tags[#s.tags + 1] = t.name .. ":" .. t.fromFrame.frameNumber .. "-" ..
            t.toFrame.frameNumber .. ":" .. tostring(t.aniDir)
    end
    s.frames = table.concat(s.frames, ",")
    s.tags = table.concat(s.tags, ";")
    return s
end

local function leaf_snapshot()
    local out = {}
    for rank, l in ipairs(leaves(spr.layers)) do
        local e = {layer = l, id = l.id, name = l.name, path = path_of(l), rank = rank,
            vis = eff_visible(l), own_vis = l.isVisible, opacity = l.opacity,
            blend = l.blendMode, cels = {}}
        for _, cel in ipairs(l.cels) do
            local img = cel.image
            e.cels[#e.cels + 1] = {frame = cel.frameNumber, x = cel.position.x,
                y = cel.position.y, opacity = cel.opacity, image = img:clone()}
            if not img:isEmpty() then
                local r = img:shrinkBounds()
                local x0, y0 = cel.position.x + r.x, cel.position.y + r.y
                local x1, y1 = x0 + r.width, y0 + r.height
                local b = e.bbox
                e.bbox = b and {math.min(b[1], x0), math.min(b[2], y0), math.max(b[3], x1), math.max(b[4], y1)}
                    or {x0, y0, x1, y1}
            end
        end
        out[#out + 1] = e
    end
    return out
end

-- before/after: snapshots taken by the caller. skip_pixels / vis_touched: sets of
-- layer ids whose cels / own visibility the caller changed on purpose.
local function compare(doc0, leaves0, skip_pixels, vis_touched)
    local doc1, res = doc_snapshot(), {composite = {}, order_changes = {}, changed = {}}
    local function bad(path, what) res.changed[#res.changed + 1] = {layer = path, what = what} end
    if doc0.frames ~= doc1.frames then bad("", "frames (count or duration)") end
    if doc0.tags ~= doc1.tags then bad("", "tags") end
    for i, a in ipairs(doc0.comp) do
        local b = doc1.comp[i]
        if b and not a:isEqual(b) then
            local n, x0, y0, x1, y1 = 0, a.width, a.height, -1, -1
            for y = 0, a.height - 1 do
                for x = 0, a.width - 1 do
                    if a:getPixel(x, y) ~= b:getPixel(x, y) then
                        n = n + 1
                        x0, y0, x1, y1 = math.min(x0, x), math.min(y0, y), math.max(x1, x), math.max(y1, y)
                    end
                end
            end
            res.composite[#res.composite + 1] = {frame = i, pixels = n, bbox = {x0, y0, x1 - x0 + 1, y1 - y0 + 1}}
        end
    end
    local rank1 = {}
    for r, l in ipairs(leaves(spr.layers)) do rank1[l.id] = r end
    for _, e in ipairs(leaves0) do
        local l = e.layer
        if rank1[e.id] then
            if l.opacity ~= e.opacity then bad(e.path, "opacity") end
            if l.blendMode ~= e.blend then bad(e.path, "blend mode") end
            if not vis_touched[e.id] and l.isVisible ~= e.own_vis then bad(e.path, "visibility") end
            if not skip_pixels[e.id] then
                if #l.cels ~= #e.cels then bad(e.path, "cel count") end
                for _, c in ipairs(e.cels) do
                    local cel = l:cel(c.frame)
                    if not cel then bad(e.path, "cel missing in frame " .. c.frame)
                    elseif cel.position.x ~= c.x or cel.position.y ~= c.y then bad(e.path, "cel position, frame " .. c.frame)
                    elseif cel.opacity ~= c.opacity then bad(e.path, "cel opacity, frame " .. c.frame)
                    elseif not cel.image:isEqual(c.image) then bad(e.path, "pixels, frame " .. c.frame) end
                end
            end
        end
    end
    -- Two overlapping visible layers must keep their relative stacking.
    local flips = 0
    for i = 1, #leaves0 do
        local a = leaves0[i]
        for j = i + 1, #leaves0 do
            local b = leaves0[j]
            if a.vis and b.vis and a.bbox and b.bbox and rank1[a.id] and rank1[b.id]
               and rank1[a.id] > rank1[b.id]
               and a.bbox[1] < b.bbox[3] and b.bbox[1] < a.bbox[3]
               and a.bbox[2] < b.bbox[4] and b.bbox[2] < a.bbox[4] then
                flips = flips + 1
                if flips <= 50 then
                    res.order_changes[#res.order_changes + 1] = {
                        was_below = a.path .. " '" .. a.name .. "'", now_below = b.path .. " '" .. b.name .. "'"}
                end
            end
        end
    end
    res.order_changes_total = flips
    return res
end

-- Print the report; save unless dry run or something unexpected changed.
local function finish(rep, res, dry, accept, out)
    rep.composite = {identical = #res.composite == 0, differences = res.composite}
    rep.order_changes, rep.order_changes_total = res.order_changes, res.order_changes_total
    rep.not_preserved = res.changed
    rep.saved = false
    if dry then
        rep.note = "dry run: nothing written"
    elseif #res.changed > 0 then
        rep.refused = "blend mode, opacity, cels, frames or tags changed unexpectedly; nothing written"
    elseif #res.composite > 0 and not accept then
        rep.refused = "the visible picture would change (see composite.differences); nothing written. " ..
            "Pass accept_visual_change=true if that is intended"
    else
        local target = out ~= "" and out or spr.filename
        spr:saveAs(target)
        if app.fs.isFile(target) then   -- "saved" only when the file is really there
            rep.saved = target
        else
            rep.refused = "Aseprite wrote no file at " .. target
        end
    end
    print("REPORT:" .. json.encode(rep))
end
"""

_OPS = {"group", "move", "rename", "show", "hide", "delete"}
_KEYS = {"op", "layer", "layers", "name", "parent", "into", "above", "force"}


def _lua_path(path: str) -> str:
    return lua_escape(os.path.abspath(path).replace("\\", "/"))


def _list(v) -> list:
    """json.encode writes an empty Lua table as []; a non-empty list stays a list."""
    return v if isinstance(v, list) else []


def _run(script: str, filename: str) -> tuple[dict | None, str]:
    """Run a script that prints REPORT:<json>; returns (report, error message)."""
    ok, out = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        return None, out.strip()
    for line in out.splitlines():
        if line.startswith("REPORT:"):
            return json.loads(line[7:]), ""
    return None, "Aseprite returned no report: " + out.strip()[-300:]


def _check_output(filename: str, output: str) -> str | None:
    if output:
        if reject_traversal(output):
            return reject_traversal(output)
        if os.path.exists(output):
            return f"Output file {output} already exists"
    return None


def _parse_plan(text: str) -> list[dict] | str:
    """Validate a plan and normalise every entry; returns an error string on failure."""
    try:
        plan = json.loads(text)
    except ValueError as e:
        return f"Invalid plan_json: {e}"
    if isinstance(plan, dict):
        plan = plan.get("steps")
    if not isinstance(plan, list) or not plan:
        return 'Invalid plan: expected a non-empty JSON list of entries (or {"steps": [...]})'
    steps = []
    for i, e in enumerate(plan, 1):
        if not isinstance(e, dict) or e.get("op") not in _OPS:
            return f"Invalid plan: entry {i} needs an \"op\" of {sorted(_OPS)}"
        op = e["op"]
        extra = set(e) - _KEYS
        if extra:
            return f"Invalid plan: entry {i} has unknown keys {sorted(extra)}"
        refs = e.get("layers", [e["layer"]] if "layer" in e else [])
        if not isinstance(refs, list) or not all(isinstance(r, str) and r for r in refs):
            return f"Invalid plan: entry {i}: layer(s) must be non-empty strings"
        if "layer" in e and "layers" in e:
            return f"Invalid plan: entry {i}: use either \"layer\" or \"layers\""
        if op != "group" and not refs:
            return f"Invalid plan: entry {i} ({op}) needs \"layer\" or \"layers\""
        s = {"op": op, "layers": refs}
        if op in ("group", "rename"):
            if not isinstance(e.get("name"), str) or not e["name"]:
                return f"Invalid plan: entry {i} ({op}) needs a non-empty \"name\""
            s["name"] = e["name"]
        if op == "rename" and len(refs) != 1:
            return f"Invalid plan: entry {i}: rename takes exactly one layer"
        if op == "group" and "parent" in e:
            if not isinstance(e["parent"], str) or not e["parent"]:
                return f"Invalid plan: entry {i}: \"parent\" must be a group name or path"
            s["parent"] = e["parent"]
        if op == "move":
            if ("into" in e) == ("above" in e) or not all(isinstance(e.get(k, ""), str) for k in ("into", "above")):
                return (f"Invalid plan: entry {i} (move) needs exactly one of \"into\" (group, or \"\" for "
                        "the top level) or \"above\" (layer)")
            s.update({k: e[k] for k in ("into", "above") if k in e})
            if s.get("above") == "":
                return f"Invalid plan: entry {i}: \"above\" must name a layer"
        if op == "delete":
            s["force"] = e.get("force", False)
            if not isinstance(s["force"], bool):
                return f"Invalid plan: entry {i}: \"force\" must be true or false"
        steps.append(s)
    return steps


_ORGANIZE_LUA = """
local plan = json.decode("__PLAN__")
local dry, accept, out = __DRY__, __ACCEPT__, "__OUTPUT__"
local doc0, leaves0 = doc_snapshot(), leaf_snapshot()
local n_layers0 = #leaves0

-- Phase 1: resolve every reference on the untouched document and refuse the
-- whole plan if one is unknown or ambiguous. Index paths and names always mean
-- the file as it is now, not as it will be after earlier entries ran.
local function key(l)   -- stack position from the top level down
    local k = {}
    while true do
        table.insert(k, 1, l.stackIndex)
        if l.parent == spr then return k end
        l = l.parent
    end
end
local function higher(a, b)
    local ka, kb = key(a), key(b)
    for i = 1, math.min(#ka, #kb) do
        if ka[i] ~= kb[i] then return ka[i] > kb[i] end
    end
    return false
end

local made, deleted, moved, steps = {}, {}, {}, {}
local function layer_empty(l)
    if l.isGroup then
        for _, c in ipairs(l.layers) do if not layer_empty(c) then return false end end
        return true
    end
    for _, cel in ipairs(l.cels) do if not cel.image:isEmpty() then return false end end
    return true
end
local function mark_deleted(l)
    deleted[l.id] = true
    if l.isGroup then
        for _, c in ipairs(l.layers) do   -- a child an earlier entry moved elsewhere survives its group
            if not moved[c.id] then mark_deleted(c) end
        end
    end
end
local function resolve(ref, i)
    local n = made[ref] or 0
    if n == 0 then
        local l, msg = resolve_layer(spr, ref)
        if not l then return nil, "entry " .. i .. ": " .. msg end
        if deleted[l.id] then return nil, "entry " .. i .. ": layer '" .. ref .. "' was deleted by an earlier entry" end
        return l
    end
    local others = #find_layers(spr, ref)
    if n == 1 and others == 0 then return {plan = ref} end
    return nil, "entry " .. i .. ": name '" .. ref .. "' is ambiguous (" .. n .. " group(s) created by this plan, " ..
        others .. " existing layer(s)); give the new group a unique name or use index paths"
end
for i, e in ipairs(plan) do
    local st = {op = e.op, name = e.name, force = e.force, layers = {}}
    for _, ref in ipairs(e.layers) do
        local l, msg = resolve(ref, i)
        if not l then print("ERROR:" .. msg) return end
        st.layers[#st.layers + 1] = l
    end
    for _, k in ipairs({"parent", "into", "above"}) do
        if e[k] and e[k] ~= "" then
            local l, msg = resolve(e[k], i)
            if not l then print("ERROR:" .. msg) return end
            st[k] = l
        end
    end
    st.to_root = (e.into == "")
    if e.op == "group" then made[e.name] = (made[e.name] or 0) + 1 end
    if e.op == "move" or e.op == "group" then   -- whatever leaves its old parent survives that parent's deletion
        local dest = st.to_root and spr or st.into   -- a plan-made group is a table: always a new parent
        if e.op == "group" then   -- the new group goes into `parent`, else where its topmost member is
            local top
            for _, l in ipairs(st.layers) do
                if type(l) ~= "table" and (not top or higher(l, top)) then top = l end
            end
            dest = st.parent or (top and top.parent) or spr
        end
        if st.above then dest = type(st.above) == "table" and st.above or st.above.parent end
        for _, l in ipairs(st.layers) do
            if type(l) ~= "table" and (type(dest) == "table" or l.parent ~= dest) then moved[l.id] = true end
        end
    end
    if e.op == "delete" then   -- whether it still holds pixels is checked in phase 2, after the earlier entries ran
        for _, l in ipairs(st.layers) do if type(l) ~= "table" then mark_deleted(l) end end
    end
    steps[i] = st
end

-- Phase 2: apply in memory, in one transaction. Nothing is written yet.
local groups, vis_touched, applied = {}, {}, {}
local function real(x)
    if type(x) == "table" then return groups[x.plan] end
    return x
end
local function apply(i, st)
    local layers = {}
    for k, x in ipairs(st.layers) do layers[k] = real(x) end
    if st.op == "group" then
        local g = spr:newGroup()
        g.name = st.name
        if st.parent then
            local p = real(st.parent)
            if not p.isGroup then error("entry " .. i .. ": parent '" .. p.name .. "' is not a group", 0) end
            g.parent = p
        elseif #layers > 0 then   -- the new group takes the place of its topmost member
            local top = layers[1]
            for _, m in ipairs(layers) do if higher(m, top) then top = m end end
            g.parent = top.parent
            g.stackIndex = top.stackIndex + 1
        end
        for _, m in ipairs(layers) do
            if is_inside(g, m) then error("entry " .. i .. ": cannot put '" .. m.name .. "' inside itself", 0) end
            m.parent = g
        end
        groups[st.name] = g
        applied[#applied + 1] = "group '" .. st.name .. "' created with " .. #layers .. " layer(s)"
    elseif st.op == "move" then
        local prev
        for _, l in ipairs(layers) do
            if st.above then
                local x = prev or real(st.above)
                if is_inside(x, l) then error("entry " .. i .. ": cannot move '" .. l.name .. "' above itself", 0) end
                if l.parent ~= x.parent then l.parent = x.parent end
                -- stackIndex is the final index, so a layer coming from below shifts X down by one
                l.stackIndex = (l.stackIndex < x.stackIndex) and x.stackIndex or x.stackIndex + 1
                prev = l
            else
                local dest = st.to_root and spr or real(st.into)
                if dest ~= spr and not dest.isGroup then error("entry " .. i .. ": '" .. dest.name .. "' is not a group", 0) end
                if dest ~= spr and is_inside(dest, l) then error("entry " .. i .. ": cannot move '" .. l.name .. "' into itself", 0) end
                if l.parent ~= dest then l.parent = dest end
                l.stackIndex = #dest.layers
            end
            applied[#applied + 1] = "moved '" .. l.name .. "' to " .. path_of(l)
        end
    elseif st.op == "rename" then
        applied[#applied + 1] = "renamed '" .. layers[1].name .. "' to '" .. st.name .. "'"
        layers[1].name = st.name
    elseif st.op == "show" or st.op == "hide" then
        for _, l in ipairs(layers) do
            l.isVisible = (st.op == "show")
            vis_touched[l.id] = true
            applied[#applied + 1] = st.op .. " '" .. l.name .. "'"
        end
    else
        for _, l in ipairs(layers) do
            -- judged here, not on the untouched file: earlier entries may have moved art in or out
            if not st.force and not layer_empty(l) then
                error("entry " .. i .. ": layer " .. path_of(l) .. " '" .. l.name ..
                    "' has pixels; deleting it needs \\"force\\": true on that entry", 0)
            end
            applied[#applied + 1] = "deleted '" .. l.name .. "'" .. (layer_empty(l) and "" or " (forced, had pixels)")
            spr:deleteLayer(l)
        end
    end
end
local ok, err = pcall(function()
    app.transaction(function()
        for i, st in ipairs(steps) do apply(i, st) end
    end)
end)
if not ok then print("ERROR:" .. tostring(err)) return end
if #spr.layers == 0 then print("ERROR:the plan would delete every layer") return end

local res = compare(doc0, leaves0, {}, vis_touched)
local rep = {applied = applied, leaf_layers_before = n_layers0, leaf_layers_after = #leaves(spr.layers)}
finish(rep, res, dry, accept, out)
"""


@mcp.tool()
async def organize_layers(
    filename: str, plan_json: JsonText, dry_run: bool = True, output: str = "",
    accept_visual_change: bool = False,
) -> str:
    """Tidy the layer structure with one plan, applied as a single transaction.

    plan_json is a JSON list of entries applied in order (or {"steps": [...]}).
    Layers are given by name or by index path "#12" / "#12/3" (1 = bottom layer,
    as in the file). Names and paths always mean the file as it is now, before
    the plan runs, so renaming a layer does not change how a later entry finds
    it. A group the plan creates can be named by later entries. The plan is
    refused, before anything changes, when a layer is unknown or its name is
    ambiguous (the error lists every candidate with its index path).

    Entries ("layer": one ref, or "layers": a list):
      {"op": "group", "name": "Characters", "layers": ["#4", "#7"]}  the group takes the place of its
          topmost member; the members go inside in the listed order (first = bottom).
          Optional "parent": a group to create it in (then it goes on top).
      {"op": "move", "layers": ["#9", "#3"], "into": "Characters"}  on top of the group, in listed
          order; "into": "" moves to the top level.
      {"op": "move", "layer": "#9", "above": "#2"}  directly above another layer, in its group.
      {"op": "rename", "layer": "#5", "name": "hat"}
      {"op": "show", "layers": [...]} / {"op": "hide", "layers": [...]}
      {"op": "delete", "layer": "#8"}  only an EMPTY layer (a group is empty when all its
          layers are); with pixels it needs "force": true on that entry.

    The result is JSON: what was applied, whether the visible picture of every
    frame is identical to before (with the differing pixels if not), pairs of
    overlapping visible layers whose stacking order flipped, and anything that
    changed which should not (blend mode, opacity, cel position or pixels,
    frames, tags). Nothing is written when the picture would change unless
    accept_visual_change is true (needed e.g. when the plan hides a visible
    layer on purpose), or when something unexpected changed.

    Args:
        filename: Aseprite file to organise
        plan_json: the plan, as described above
        dry_run: true (default) = run the plan in memory and report, write nothing
        output: write the result to this new file and leave `filename` untouched
        accept_visual_change: allow saving when the composite differs
    """
    if not os.path.exists(filename):
        return missing(filename)
    if err := _check_output(filename, output):
        return f"Invalid output: {err}"
    steps = _parse_plan(plan_json)
    if isinstance(steps, str):
        return steps
    script = _LUA_BASE + (
        _ORGANIZE_LUA
        .replace("__PLAN__", lua_escape(json.dumps(steps)))
        .replace("__DRY__", "true" if dry_run else "false")
        .replace("__ACCEPT__", "true" if accept_visual_change else "false")
        .replace("__OUTPUT__", _lua_path(output) if output else "")
    )
    rep, err = _run(script, filename)
    if rep is None:
        return f"Failed to organize layers: {err}"
    for k in ("applied", "order_changes", "not_preserved"):
        rep[k] = _list(rep.get(k))
    rep["composite"]["differences"] = _list(rep["composite"].get("differences"))
    rep["dry_run"] = dry_run
    return json.dumps(rep, indent=1)


# --- reading layers into numpy ----------------------------------------------

_DUMP_LUA = """
local dir, want = "__DIR__", "__REF__"
local n = 0
local function row(l)
    local r = {path = path_of(l), name = l.name, group = l.isGroup, visible = l.isVisible,
        effective_visible = eff_visible(l)}
    if l.parent ~= spr then r.parent = path_of(l.parent) end
    if l.isGroup then
        r.children = #l.layers
    else
        r.opacity, r.blend, r.tilemap, r.background = l.opacity, blend_name(l.blendMode), l.isTilemap, l.isBackground
        r.cels = {}
        for _, cel in ipairs(l.cels) do
            local img = cel.image
            local c = {frame = cel.frameNumber, x = cel.position.x, y = cel.position.y,
                w = img.width, h = img.height, opacity = cel.opacity, empty = img:isEmpty()}
            if not l.isTilemap then
                n = n + 1
                c.file = dir .. "/" .. n .. ".bin"
                local f = io.open(c.file, "wb")
                f:write(img.bytes)
                f:close()
            end
            r.cels[#r.cels + 1] = c
        end
    end
    print("LAYER:" .. json.encode(r))
end
local function walk(list)
    for _, l in ipairs(list) do
        row(l)
        if l.isGroup then walk(l.layers) end
    end
end
local mode = spr.colorMode == ColorMode.RGB and "rgb" or spr.colorMode == ColorMode.GRAY and "gray" or "indexed"
local pal = {}
if mode == "indexed" then
    local p = spr.palettes[1]
    for i = 0, #p - 1 do local c = p:getColor(i); pal[#pal + 1] = {c.red, c.green, c.blue, c.alpha} end
end
print("SPRITE:" .. json.encode({w = spr.width, h = spr.height, frames = #spr.frames, mode = mode,
    transparent = spr.transparentColor, palette = pal}))
if want == "" then
    walk(spr.layers)
else
    local l, msg = resolve_layer(spr, want)
    if not l then print("ERROR:" .. msg) return end
    if l.isGroup then print("ERROR:'" .. want .. "' is a group; give a layer") return end
    if l.isTilemap then print("ERROR:'" .. want .. "' is a tilemap layer") return end
    row(l)
end
print("REPORT:{}")
"""


def _dump(filename: str, ref: str, tmp: str) -> tuple[dict, list[dict]]:
    """Layer rows (bottom-to-top, groups before their children) plus the sprite header."""
    script = _LUA_BASE + _DUMP_LUA.replace("__DIR__", _lua_path(tmp)).replace("__REF__", lua_escape(ref))
    ok, out = AsepriteCommand.execute_lua_script_checked(script, filename)
    if not ok:
        raise ValueError(out.strip())
    head, rows = {}, []
    for line in out.splitlines():
        if line.startswith("SPRITE:"):
            head = json.loads(line[7:])
        elif line.startswith("LAYER:"):
            rows.append(json.loads(line[6:]))
    if not head:
        raise ValueError("Aseprite returned no data: " + out.strip()[-300:])
    return head, rows


def _cel_rgba(cel: dict, head: dict, background: bool) -> np.ndarray:
    raw = np.frombuffer(open(cel["file"], "rb").read(), np.uint8)
    h, w = cel["h"], cel["w"]
    if head["mode"] == "rgb":
        return raw.reshape(h, w, 4)
    if head["mode"] == "gray":
        v = raw.reshape(h, w, 2)
        return np.dstack([v[..., :1]] * 3 + [v[..., 1:]])
    idx = raw.reshape(h, w)
    pal = np.array(head["palette"] or [[0, 0, 0, 255]], np.uint8)
    rgba = pal[np.minimum(idx, len(pal) - 1)]
    if not background:
        rgba[idx == head["transparent"]] = 0
    return rgba


class _World:
    """One layer's cels pasted into a canvas covering all of them (cels may leave the sprite).

    stack[f-1] is frame f; has[f-1] says whether the layer has a cel there.
    """

    def __init__(self, row: dict, head: dict):
        cels = [c for c in row["cels"]]
        self.row, self.cels = row, cels
        self.x0 = min((c["x"] for c in cels), default=0)
        self.y0 = min((c["y"] for c in cels), default=0)
        x1 = max((c["x"] + c["w"] for c in cels), default=0)
        y1 = max((c["y"] + c["h"] for c in cels), default=0)
        n = head["frames"]
        self.stack = np.zeros((n, y1 - self.y0, x1 - self.x0, 4), np.uint8)
        self.has = [False] * n
        for c in cels:
            px = _cel_rgba(c, head, row["background"])
            px = np.where(px[..., 3:4] > 0, px, 0)  # colour of invisible pixels is not content
            y, x = c["y"] - self.y0, c["x"] - self.x0
            self.stack[c["frame"] - 1, y:y + c["h"], x:x + c["w"]] = px
            self.has[c["frame"] - 1] = True
        self.mask = (self.stack[..., 3] > 0).any(axis=0) if n else np.zeros((0, 0), bool)

    def bbox(self, mask: np.ndarray | None = None) -> list[int] | None:
        m = self.mask if mask is None else mask
        ys, xs = np.nonzero(m)
        if not len(ys):
            return None
        return [int(xs.min()) + self.x0, int(ys.min()) + self.y0,
                int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def _label(mask: np.ndarray) -> np.ndarray:
    """8-connected components of a boolean mask (0 = background), via row runs."""
    h, w = mask.shape
    d = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    ry, rs = np.nonzero(d == 1)
    _, re = np.nonzero(d == -1)
    parent = list(range(len(ry)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = np.searchsorted(ry, np.arange(h + 1))  # runs of row y: first[y]..first[y+1]
    for y in range(h - 1):
        j = first[y + 1]
        for i in range(first[y], first[y + 1]):
            while j < first[y + 2] and re[j] < rs[i]:  # next-row run ends left of this run
                j += 1
            k = j
            while k < first[y + 2] and rs[k] <= re[i]:  # touches, diagonals included
                parent[find(k)] = find(i)
                k += 1
    lab = np.zeros((h, w), np.int32)
    ids: dict[int, int] = {}
    for i in range(len(ry)):
        lab[ry[i], rs[i]:re[i]] = ids.setdefault(find(i), len(ids) + 1)
    return lab


def _islands(mask: np.ndarray, gap: int) -> np.ndarray:
    """Label pixels (0 = empty) so that parts at most `gap` empty pixels apart share a label."""
    if not mask.any():
        return np.zeros(mask.shape, np.int32)
    r = (gap + 1) // 2  # each part grows by r, so parts up to 2r apart touch
    p = np.pad(mask, r)
    for axis in (0, 1):
        q = p.copy()
        for s in range(1, r + 1):
            if axis == 0:
                q[s:] |= p[:-s]
                q[:-s] |= p[s:]
            else:
                q[:, s:] |= p[:, :-s]
                q[:, :-s] |= p[:, s:]
        p = q
    lab = _label(p)
    return lab[r:lab.shape[0] - r, r:lab.shape[1] - r] * mask


@mcp.tool()
async def layer_report(filename: str, island_gap: int = 4) -> str:
    """Report on every layer of a document, as JSON, to plan a clean-up.

    Per layer (bottom to top, a group before its children): path (index path,
    "#12/3": 1 = bottom layer, usable wherever a layer name is), name, group,
    parent, visible / effectively_visible, opacity, blend_mode, bbox
    [x, y, width, height] over all frames, opaque_pixels (summed over frames),
    colors, empty, duplicates (paths of other layers with exactly the same
    pixels in every frame, at any position), islands (only when the layer
    holds several parts far apart: bbox and pixel count of each) and
    name_ambiguous (another layer has the same name: use the path).
    A group is empty when all its layers are.

    Args:
        filename: Aseprite file to read
        island_gap: parts with at most this many empty pixels between them count as one
    """
    if not os.path.exists(filename):
        return missing(filename)
    if island_gap < 0:
        return "island_gap must be >= 0"
    tmp = tempfile.mkdtemp(prefix="aseprite-organize-")
    try:
        head, rows = _dump(filename, "", tmp)
        names: dict[str, int] = {}
        for r in rows:
            names[r["name"]] = names.get(r["name"], 0) + 1
        out, sigs = [], {}
        for r in rows:
            o = {"path": r["path"], "name": r["name"], "group": r["group"], "parent": r.get("parent"),
                 "visible": r["visible"], "effectively_visible": r["effective_visible"],
                 "name_ambiguous": names[r["name"]] > 1}
            if r["group"]:
                o["children"] = r["children"]  # bbox and empty: second pass, below
            else:
                o.update(opacity=r["opacity"], blend_mode=r["blend"], tilemap=r["tilemap"])
                if r["tilemap"]:
                    o.update(empty=all(c["empty"] for c in r["cels"]), bbox=None)
                else:
                    w = _World(r, head)
                    box = w.bbox()
                    o.update(empty=box is None, bbox=box, opaque_pixels=int((w.stack[..., 3] > 0).sum()))
                    if box:
                        x, y, bw, bh = box
                        part = w.stack[:, y - w.y0:y - w.y0 + bh, x - w.x0:x - w.x0 + bw]
                        o["colors"] = len(np.unique(part[part[..., 3] > 0], axis=0))
                        sig = hashlib.blake2b(part.tobytes() + repr(part.shape).encode(), digest_size=16).hexdigest()
                        sigs.setdefault(sig, []).append(r["path"])
                        o["_sig"] = sig
                        isl = _islands(w.mask, island_gap)
                        n = int(isl.max())
                        if n > 1:
                            o["islands"] = sorted(
                                ({"bbox": w.bbox(isl == k), "pixels": int((isl == k).sum())} for k in range(1, n + 1)),
                                key=lambda i: -i["pixels"])
            out.append(o)
        for o in reversed(out):  # children come after their group, so nested groups finish first
            if o["group"]:
                kids = [x for x in out if x["path"].startswith(o["path"] + "/")]
                boxes = [x["bbox"] for x in kids if x["bbox"]]
                x0 = min((b[0] for b in boxes), default=0)
                y0 = min((b[1] for b in boxes), default=0)
                o.update(empty=all(x["empty"] for x in kids),
                         bbox=boxes and [x0, y0, max(b[0] + b[2] for b in boxes) - x0,
                                         max(b[1] + b[3] for b in boxes) - y0] or None)
        for o in out:
            twins = sigs.get(o.pop("_sig", None), [])
            if not o["group"]:
                o["duplicates"] = [p for p in twins if p != o["path"]]
        summary = {
            "layers": sum(not o["group"] for o in out), "groups": sum(o["group"] for o in out),
            "empty_layers": [o["path"] for o in out if o["empty"] and not o["group"]],
            "duplicate_layers": [o["path"] for o in out if o.get("duplicates")],
            "multi_island_layers": [o["path"] for o in out if o.get("islands")],
            "ambiguous_names": sorted(n for n, c in names.items() if c > 1),
        }
        return json.dumps({"file": filename, "size": [head["w"], head["h"]], "frames": head["frames"],
                           "summary": summary, "layers": out}, indent=1)
    except ValueError as e:
        return f"Failed to read layers: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_SPLIT_LUA = """
local spec = json.decode("__SPEC__")
local out = "__OUTPUT__"
local src, msg = resolve_layer(spr, spec.path)
if not src then print("ERROR:" .. msg) return end
local doc0, leaves0 = doc_snapshot(), leaf_snapshot()
local created = {}
local ok, err = pcall(function()
    app.transaction(function()
        local function load(file)
            local img = Image{fromFile = file}
            if not img then error("cannot read " .. file, 0) end
            return img
        end
        local anchor = src
        for _, p in ipairs(spec.pieces) do
            local nl = spr:newLayer()
            nl.name = p.name
            nl.parent = src.parent
            nl.stackIndex = anchor.stackIndex + 1
            nl.opacity, nl.blendMode, nl.isVisible = src.opacity, src.blendMode, src.isVisible
            for _, f in ipairs(p.frames) do
                local cel = spr:newCel(nl, f.frame, load(f.file), Point(f.x, f.y))
                cel.opacity = src:cel(f.frame).opacity
            end
            anchor = nl
            created[#created + 1] = nl
        end
        for _, r in ipairs(spec.remain) do
            local cel = src:cel(r.frame)
            local pos = cel.position
            cel.image = load(r.file)
            cel.position = pos
        end
    end)
end)
if not ok then print("ERROR:" .. tostring(err)) return end
local res = compare(doc0, leaves0, {[src.id] = true}, {})
local made = {}
for i, l in ipairs(created) do made[i] = {name = l.name, path = path_of(l)} end
finish({created = made, source = path_of(src)}, res, false, false, out)
"""


@mcp.tool()
async def split_layer(
    filename: str, layer: str, boxes: JsonText = "", gap: int = 4, output: str = ""
) -> str:
    """Move separate parts of one layer onto their own layers, pixels and positions unchanged.

    Use it when one layer holds several unrelated sprites. The new layers sit
    directly above the original in the same group, with its opacity, blend
    mode and visibility, and get a cel in every frame where the original has
    one. The picture does not change (checked; nothing is written otherwise).

    Without `boxes` the parts are found automatically (see layer_report): the
    largest part stays on the original layer and every other part gets a new
    layer named "<layer> (part N)". With `boxes` every pixel inside a box (in
    any frame) moves to a layer of its own named "<layer> (box N)"; boxes must
    not overlap, and what is outside all boxes stays. Needs an RGB sprite.

    Args:
        filename: Aseprite file to modify
        layer: layer to split, by name or index path ("#12"); an ambiguous name is refused
        boxes: JSON list of [x, y, width, height] in sprite pixels, or empty for automatic parts
        gap: automatic mode: parts at most this many empty pixels apart count as one
        output: write the result to this new file and leave `filename` untouched
    """
    if not os.path.exists(filename):
        return missing(filename)
    if err := _check_output(filename, output):
        return f"Invalid output: {err}"
    if gap < 0:
        return "gap must be >= 0"
    rects = None
    if boxes:
        try:
            rects = [[int(v) for v in b] for b in json.loads(boxes)]
        except (ValueError, TypeError):
            return "Invalid boxes: expected a JSON list of [x, y, width, height]"
        if not rects or any(len(b) != 4 or b[2] < 1 or b[3] < 1 for b in rects):
            return "Invalid boxes: each box is [x, y, width, height] with width and height >= 1"
        for i, a in enumerate(rects):
            for j, b in enumerate(rects[:i]):
                if a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]:
                    return f"Invalid boxes: box {j + 1} and box {i + 1} overlap"
    tmp = tempfile.mkdtemp(prefix="aseprite-organize-")
    try:
        head, rows = _dump(filename, layer, tmp)
        if head["mode"] != "rgb":
            return "Failed to split layer: the sprite must be in RGB color mode"
        row = rows[0]
        w = _World(row, head)
        h, wd = w.mask.shape
        if rects is None:
            lab = _islands(w.mask, gap)
            sizes = np.bincount(lab.ravel())[1:]
            if len(sizes) < 2:
                return json.dumps({"split": False, "reason": "the layer holds a single part", "layer": row["path"]})
            order = np.argsort(-sizes, kind="stable")  # biggest first; it stays
            lut = np.zeros(len(sizes) + 1, np.int32)
            lut[order[1:] + 1] = np.arange(1, len(sizes))
            lab, tag = lut[lab], "part"
        else:
            lab, tag = np.zeros((h, wd), np.int32), "box"
            for k, (x, y, bw, bh) in enumerate(rects, 1):
                x, y = x - w.x0, y - w.y0
                reg = np.zeros((h, wd), bool)
                reg[max(y, 0):max(y + bh, 0), max(x, 0):max(x + bw, 0)] = True
                if not (reg & w.mask).any():
                    return f"Failed to split layer: box {k} holds no pixels of '{row['name']}'"
                lab[reg & w.mask] = k
        spec = {"path": row["path"], "pieces": [], "remain": []}
        info = []
        for k in range(1, int(lab.max()) + 1):
            m = lab == k
            box = w.bbox(m)
            y0, x0 = box[1] - w.y0, box[0] - w.x0
            piece = {"name": f"{row['name']} ({tag} {k})", "frames": []}
            for c in row["cels"]:
                f = c["frame"]
                img = np.where(m[..., None], w.stack[f - 1], 0)[y0:y0 + box[3], x0:x0 + box[2]]
                file = f"{tmp}/p{k}_{f}.png"
                Image.fromarray(np.ascontiguousarray(img), "RGBA").save(file)
                piece["frames"].append({"frame": f, "x": box[0], "y": box[1], "file": _lua_path(file)})
            spec["pieces"].append(piece)
            info.append({"name": piece["name"], "bbox": box, "pixels": int(m.sum())})
        moved = lab > 0
        for c in row["cels"]:
            f, y0, x0 = c["frame"], c["y"] - w.y0, c["x"] - w.x0
            img = np.where(moved[..., None], 0, w.stack[f - 1])[y0:y0 + c["h"], x0:x0 + c["w"]]
            file = f"{tmp}/r{f}.png"
            Image.fromarray(np.ascontiguousarray(img), "RGBA").save(file)
            spec["remain"].append({"frame": f, "file": _lua_path(file)})
        script = _LUA_BASE + (_SPLIT_LUA.replace("__SPEC__", lua_escape(json.dumps(spec)))
                              .replace("__OUTPUT__", _lua_path(output) if output else ""))
        rep, err = _run(script, filename)
        if rep is None:
            return f"Failed to split layer: {err}"
        for k in ("created", "order_changes", "not_preserved"):
            rep[k] = _list(rep.get(k))
        rep["composite"]["differences"] = _list(rep["composite"].get("differences"))
        for made, i in zip(rep["created"], info):
            made.update(bbox=i["bbox"], pixels=i["pixels"])
        rep["note"] = "layers above the original shifted up by the number created; re-read paths with layer_report"
        return json.dumps(rep, indent=1)
    except ValueError as e:
        return f"Failed to split layer: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
