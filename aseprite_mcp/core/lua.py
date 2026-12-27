"""Reusable Lua snippets shared by tool modules.

These are embedded at the top of generated batch scripts. Scripts built
with them should print "ERROR:<message>" to signal failure and be run
through AsepriteCommand.execute_lua_script_checked.
"""

# THE layer-name rule. Every tool resolves, creates or writes layers through the
# helpers below; no tool carries its own lookup.
#
#   An index path "#3/2" (1 = bottom layer, as stored in the file) or a group
#   path "hero/body" means exactly that layer. A bare name means the TOP-LEVEL
#   layer of that name.
#   Reading or editing (resolve_layer, find_layer): with no top-level layer of
#   that name, a nested one is accepted only when exactly one layer matches;
#   otherwise the call is refused with the candidates and their index paths.
#   Two top-level layers of that name are always refused, with their paths.
#   Creating (own_layer, layer_for, new_layer_above): a bare name reuses a
#   top-level layer only. A nested namesake is never touched; a new top-level
#   layer is made. A new "G/name" with G a group is made inside G. An exclusive
#   result layer refuses when a top-level namesake (or, inside a group, a
#   sibling) exists.
#
# Details of the lookup: a name that merely looks like an index path (a layer
# literally called "#7") is used only when no layer sits at that path. An exact
# full-name match (including any "/") is tried next, breadth-first. Otherwise
# the name is read as "group/child" with segments matched longest-prefix-first
# and backtracking, since Aseprite allows "/" inside names.
#
#   find_layers(spr, name)      every candidate in that order (any depth)
#   resolve_layer(spr, ref)     layer, or nil + message (not found / ambiguous)
#   find_layer(spr, ref)        layer; nil + message only when ambiguous; plain nil when missing
#   find_pixel_layer(spr, ref)  find_layer, but a tilemap layer is refused (every tool that draws pixels uses it;
#                               normalize_cel refuses tilemap layers too)
#   own_layer(spr, name)        the layer a creating tool reuses: layer | nil (make one) | nil + message
#   layer_for(spr, name)        own_layer, else a new top-level layer; nil + message when refused
#   new_layer_above(spr, name, above, exclusive)
#                               the NEW layer directly above `above` in its group, with its opacity and
#                               blend mode; nil + message when `exclusive` and the name is taken
#   path_of(layer)              the layer's own index path
FIND_LAYER = """
local function path_of(layer)
    local spr, parts = layer.sprite, {}
    while true do
        table.insert(parts, 1, tostring(layer.stackIndex))
        if layer.parent == spr then break end
        layer = layer.parent
    end
    return "#" .. table.concat(parts, "/")
end

local function find_layers(spr, name)
    if string.match(name, "^#[%d/]+$") then
        local layers, found = spr.layers, nil
        for seg in string.gmatch(string.sub(name, 2), "[^/]+") do
            if not layers then found = nil break end
            found = layers[tonumber(seg)]
            if not found then break end
            layers = found.isGroup and found.layers or nil
        end
        if found then return {found} end
    end
    local queue, hits = {}, {}
    for _, layer in ipairs(spr.layers) do queue[#queue + 1] = layer end
    local head = 1
    while head <= #queue do
        local layer = queue[head]
        head = head + 1
        if layer.name == name then hits[#hits + 1] = layer end
        if layer.isGroup then
            for _, child in ipairs(layer.layers) do queue[#queue + 1] = child end
        end
    end
    if #hits > 0 or not string.find(name, "/", 1, true) then return hits end
    local segs = {}
    for segment in string.gmatch(name, "[^/]+") do segs[#segs + 1] = segment end
    local function resolve(layers, i)
        for j = #segs, i, -1 do
            local cand = table.concat(segs, "/", i, j)
            for _, layer in ipairs(layers) do
                if layer.name == cand then
                    if j == #segs then return layer end
                    if layer.isGroup then
                        local found = resolve(layer.layers, j + 1)
                        if found then return found end
                    end
                end
            end
        end
        return nil
    end
    local found = resolve(spr.layers, 1)
    return found and {found} or {}
end

local function is_bare(name)
    return not string.match(name, "^#[%d/]+$") and not string.find(name, "/", 1, true)
end

local function ambiguous(name, list)
    local c = {}
    for _, l in ipairs(list) do c[#c + 1] = path_of(l) .. " '" .. l.name .. "'" end
    return "layer name '" .. name .. "' is ambiguous, candidates: " .. table.concat(c, ", ") ..
        "; use an index path such as " .. path_of(list[1])
end

local function top_level(spr, name)
    local top = {}
    for _, l in ipairs(spr.layers) do if l.name == name then top[#top + 1] = l end end
    return top
end

local function resolve_layer(spr, ref)
    local found = find_layers(spr, ref)
    if #found == 0 then return nil, "layer not found: '" .. ref .. "'" end
    if is_bare(ref) then
        local top = top_level(spr, ref)
        if #top == 1 then return top[1] end
        if #top > 1 then return nil, ambiguous(ref, top) end
    end
    if #found == 1 then return found[1] end
    return nil, ambiguous(ref, found)
end

local function find_layer(spr, ref)
    local l, why = resolve_layer(spr, ref)
    if l or string.sub(why, 1, 15) == "layer not found" then return l end
    return nil, why
end

-- find_layer for a tool that draws pixels: a tilemap layer holds tile numbers, so it is refused.
local function find_pixel_layer(spr, ref)
    local l, why = find_layer(spr, ref)
    if l and l.isTilemap then return nil, "'" .. l.name .. "' is a tilemap layer; pixel tools cannot edit it" end
    return l, why
end

local function own_layer(spr, name)
    if is_bare(name) then
        local top = top_level(spr, name)
        if #top > 1 then return nil, ambiguous(name, top) end
        return top[1]
    end
    local found = find_layers(spr, name)
    if #found > 1 then return nil, ambiguous(name, found) end
    return found[1]
end

-- "G/new" with G a group: the group and the name a new layer takes inside it. The top-level G wins over
-- a nested namesake; several groups with neither is refused (third result).
local function group_for(spr, name)
    local head, leaf = string.match(name, "^(.+)/([^/]+)$")
    if not head or string.match(name, "^#[%d/]+$") then return nil end
    local function groups(list)
        local out = {}
        for _, l in ipairs(list) do if l.isGroup then out[#out + 1] = l end end
        return out
    end
    local found = groups(is_bare(head) and top_level(spr, head) or {})
    if #found == 0 then found = groups(find_layers(spr, head)) end
    if #found == 1 then return found[1], leaf end
    if #found > 1 then return nil, nil, ambiguous(head, found) end
    return nil
end

local function layer_for(spr, name)
    local l, why = own_layer(spr, name)
    if l or why then return l, why end
    if string.match(name, "^#[%d/]+$") then
        return nil, "layer '" .. name .. "' not found (a name like an index path cannot be created)"
    end
    local group, leaf, unclear = group_for(spr, name)
    if unclear then return nil, unclear end
    l = spr:newLayer()
    l.name = leaf or name
    if group then l.parent = group end
    return l
end

local function new_layer_above(spr, name, above, exclusive)
    if string.match(name, "^#[%d/]+$") then
        return nil, "layer name '" .. name .. "' looks like an index path; pick another name"
    end
    if exclusive then
        local sibs = above and above.parent ~= spr and above.parent.layers or {}
        local taken = #top_level(spr, name) > 0
        for _, l in ipairs(sibs) do if l.name == name then taken = true end end
        if taken then return nil, "Layer '" .. name .. "' already exists; give a new name" end
    end
    local group, leaf, unclear = nil, nil, nil
    if not above then group, leaf, unclear = group_for(spr, name) end
    if unclear then return nil, unclear end
    local nl = spr:newLayer()
    nl.name = leaf or name
    if group then nl.parent = group end
    if above then
        nl.parent = above.parent
        nl.stackIndex = above.stackIndex + 1
        nl.opacity, nl.blendMode = above.opacity, above.blendMode
    end
    return nl
end
"""

# is_locked(layer): the layer itself or a group above it is locked (isEditable alone does not look up).
IS_LOCKED = """
local function is_locked(layer)
    local spr = layer.sprite
    while layer ~= spr do
        if not layer.isEditable then return true end
        layer = layer.parent
    end
    return false
end
"""

# Every layer that holds cels, at any depth: spr.layers alone misses the layers inside groups.
# Top-level layers come first, so a search by name finds them before a namesake in a group.
IMAGE_LAYERS = """
local function image_layers(spr)
    local out, level = {}, { spr.layers }
    while #level > 0 do
        local below = {}
        for _, layers in ipairs(level) do
            for _, layer in ipairs(layers) do
                if layer.isGroup then table.insert(below, layer.layers) else table.insert(out, layer) end
            end
        end
        level = below
    end
    return out
end
"""

# flatten_visible(spr): spr:flatten(), minus the art inside hidden groups. Aseprite's own flatten looks only at
# each layer's own eye icon, so it brings back layers of a group that is hidden on screen and in exports.
FLATTEN_VISIBLE = """
local function flatten_visible(spr)
    local function walk(layers, hidden)
        for _, layer in ipairs(layers) do
            if layer.isGroup then walk(layer.layers, hidden or not layer.isVisible)
            elseif hidden then layer.isVisible = false end
        end
    end
    walk(spr.layers, false)
    spr:flatten()
end
"""

# copy_cels(spr, src, dst, overwrite): make frame dst look like frame src on every layer.
# overwrite also empties the layers that src leaves empty; without it existing cels of dst stay.
COPY_CELS = IMAGE_LAYERS + """
local function copy_cels(spr, src, dst, overwrite)
    for _, layer in ipairs(image_layers(spr)) do
        local from, to = layer:cel(src), layer:cel(dst)
        if to and overwrite then
            spr:deleteCel(to)
            to = nil
        end
        if from and not to then
            local cel = spr:newCel(layer, dst, from.image:clone(), from.position)
            cel.opacity = from.opacity
            cel.zIndex = from.zIndex
        end
    end
end
"""

# Replace a cel's image with a canvas-sized image anchored at (0,0) so
# sprite-global coordinates can be used directly without cel offsets.
NORMALIZE_CEL = """
local function normalize_cel(spr, layer, frame, create)
    -- a tilemap cel holds tile numbers, not pixels; error() ends the run with this message (core/commands.py)
    if layer.isTilemap then error("'" .. layer.name .. "' is a tilemap layer; pixel tools cannot edit it") end
    local cel = layer:cel(frame)
    if not cel then
        if not create then return nil end
        local img = Image(spr.width, spr.height, spr.colorMode)
        return spr:newCel(layer, frame, img, Point(0, 0))
    end
    if cel.position.x == 0 and cel.position.y == 0
       and cel.image.width == spr.width and cel.image.height == spr.height then
        return cel
    end
    local p, im, cut = cel.position, cel.image, 0
    if p.x < 0 or p.y < 0 or p.x + im.width > spr.width or p.y + im.height > spr.height then
        for it in im:pixels() do   -- art outside the canvas is lost with the crop; say so (NOTE: lines reach the reply)
            local v, gx, gy = it(), p.x + it.x, p.y + it.y
            if gx < 0 or gy < 0 or gx >= spr.width or gy >= spr.height then
                local a = spr.colorMode == ColorMode.RGB and app.pixelColor.rgbaA(v) > 0
                    or spr.colorMode == ColorMode.GRAY and app.pixelColor.grayaA(v) > 0
                    or spr.colorMode == ColorMode.INDEXED and v ~= spr.transparentColor
                if a then cut = cut + 1 end
            end
        end
    end
    if cut > 0 then
        print("NOTE:" .. cut .. " opaque pixel(s) of '" .. layer.name .. "' lay outside the canvas and were cut off")
    end
    local img = Image(spr.width, spr.height, spr.colorMode)
    img:drawImage(cel.image, cel.position)
    cel.image = img
    cel.position = Point(0, 0)
    return cel
end
"""

# Bounds-guarded putPixel.
PSET = """
local function pset(img, x, y, color)
    if x >= 0 and y >= 0 and x < img.width and y < img.height then
        img:putPixel(x, y, color)
    end
end
"""

# RGB <-> HSL conversion. h in [0,360), s and l in [0,1].
HSL = """
local function rgb_to_hsl(r, g, b)
    r, g, b = r / 255, g / 255, b / 255
    local maxc = math.max(r, g, b)
    local minc = math.min(r, g, b)
    local l = (maxc + minc) / 2
    if maxc == minc then return 0, 0, l end
    local d = maxc - minc
    local s
    if l > 0.5 then s = d / (2 - maxc - minc) else s = d / (maxc + minc) end
    local h
    if maxc == r then
        h = (g - b) / d
        if g < b then h = h + 6 end
    elseif maxc == g then
        h = (b - r) / d + 2
    else
        h = (r - g) / d + 4
    end
    return h * 60, s, l
end

local function hsl_to_rgb(h, s, l)
    h = h % 360
    if s <= 0 then
        local v = math.floor(l * 255 + 0.5)
        return v, v, v
    end
    local c = (1 - math.abs(2 * l - 1)) * s
    local hp = h / 60
    local x = c * (1 - math.abs(hp % 2 - 1))
    local r1, g1, b1 = 0, 0, 0
    if hp < 1 then r1, g1, b1 = c, x, 0
    elseif hp < 2 then r1, g1, b1 = x, c, 0
    elseif hp < 3 then r1, g1, b1 = 0, c, x
    elseif hp < 4 then r1, g1, b1 = 0, x, c
    elseif hp < 5 then r1, g1, b1 = x, 0, c
    else r1, g1, b1 = c, 0, x end
    local m = l - c / 2
    return math.floor((r1 + m) * 255 + 0.5),
           math.floor((g1 + m) * 255 + 0.5),
           math.floor((b1 + m) * 255 + 0.5)
end
"""
