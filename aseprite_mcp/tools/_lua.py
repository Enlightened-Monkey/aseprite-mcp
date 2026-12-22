"""FIND_LAYER of core/lua.py plus the messages the tools print when a layer cannot be used."""
from ..core.lua import FIND_LAYER as _CORE

FIND_LAYER = _CORE + """
local function layer_gone(spr, name)
    local names, n = {}, 0
    local function walk(layers)
        for _, l in ipairs(layers) do
            n = n + 1
            if n <= 20 then names[#names + 1] = "'" .. l.name .. "'" end
            if l.isGroup then walk(l.layers) end
        end
    end
    walk(spr.layers)
    local have = n == 0 and "no layers" or table.concat(names, ", ") .. (n > 20 and ", ..." or "")
    return "Layer not found: '" .. name .. "'. The sprite has " .. have .. ". add_layer creates a layer"
end

-- Tell the caller where a new (or renamed) layer is and whether its name is now shared.
local function note_layer(layer)
    local mine, others = path_of(layer), {}
    local function walk(layers)
        for _, l in ipairs(layers) do
            if l.name == layer.name and path_of(l) ~= mine then others[#others + 1] = path_of(l) end
            if l.isGroup then walk(l.layers) end
        end
    end
    walk(layer.sprite.layers)
    print("NEW:" .. mine)
    if #others > 0 then print("SHARED:" .. table.concat(others, ", ")) end
end
"""


def layer_note(output: str) -> str:
    """Sentence(s) for a tool reply from the NEW:/SHARED: lines that note_layer printed."""
    line = lambda tag: next((l[len(tag):] for l in output.splitlines() if l.startswith(tag)), "")
    path, shared = line("NEW:"), line("SHARED:")
    note = f" Index path: {path}." if path else ""
    if shared:
        note += (f" Warning: the name is now ambiguous (also {shared}); bare-name calls are refused until one of them "
                 f"is renamed, so address layers by index path (this one is {path}).")
    return note
