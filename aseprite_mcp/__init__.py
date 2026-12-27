"""Aseprite MCP - Model Context Protocol implementation for Aseprite."""

import difflib
import os
import re

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from .core import lockguard
from .core.commands import call_notes
from .core.filelock import sprite_locks
from .core.params import rename_aliases, with_named_boxes

_CORE_RULES = os.path.join(os.path.dirname(__file__), "knowledge", "core.md")
with open(_CORE_RULES, encoding="utf-8") as _f:
    INSTRUCTIONS = (
        "Tools for drawing and animating pixel art in Aseprite. "
        "Follow these pixel-art rules; check your work with lint_pixel_art and readability_preview.\n\n"
        + _f.read()
    )


# What the tools print when they refuse: "Failed ...", "Error ...", "File x not found", "Frame 9 out of range ...",
# "Unknown preset ...", "Width and height must be ...", "Slice name cannot be empty". Anything else is a result.
_NOT_FOUND_END = r"($|: | \(tried |\. Call )"   # not a name or path that merely contains these words
_FAILURE = re.compile(
    r"(Failed|Error|ERROR|Invalid|Unknown|Unsupported|Give one of|Export reported success but|Preview server may already be running|No preview server PID)\b"
    r"|(File|Image|Layer|Tag|Slice|Sprite|Font|Frame|Directory)\b[^\n]{0,300}? not found" + _NOT_FOUND_END + r"|Frame -?\d+ out of range"
    r"|[\w/., ]{1,60}? (must be|must use|cannot be empty|requires at least|needs (at least|exactly|layer_name))\b"
    r"|Output file [^\n]+ already exists$|The \w+ layer is empty|No \w+ data returned|\d+ durations for ")
# run_lua_script returns whatever the caller's script printed: only its own refusals count.
_OWN_FAILURE = {"run_lua_script": re.compile(r"Script failed: |Script cannot be empty$|File [^\n]{0,300}? not found($| \(tried )")}


class _Server(FastMCP):
    async def call_tool(self, name, arguments):
        """The one place every client call passes through (direct Python calls skip it):
        accept `frame` for `frame_index` and `layer` for `layer_name` (and back); refuse unknown
        argument names; hold the lock of each sprite file named in the arguments for the whole call;
        give every returned [x, y, w, h] box named fields next to the list; and send a result that
        reports failure (see _FAILURE) to the client as an error with the same text. Notes a script printed
        ("NOTE:...", e.g. art cut off outside the canvas) are appended to the reply."""
        tool = self._tool_manager.get_tool(name)
        if tool and arguments:
            properties = tool.parameters.get("properties", {})
            arguments = rename_aliases(properties, arguments)
            unknown = [a for a in arguments if a not in properties]
            if unknown:
                hint = difflib.get_close_matches(unknown[0], properties, 1)
                raise ToolError(f"Unknown argument '{unknown[0]}' for {name}"
                                + (f" (did you mean '{hint[0]}'?)" if hint else "")
                                + "; valid arguments: " + ", ".join(properties))
        sprites = [v for v in (arguments or {}).values() if isinstance(v, str) and v.lower().endswith((".aseprite", ".ase"))]
        call_notes.set([])
        try:
            async with sprite_locks(sprites):
                call = None
                try:
                    with lockguard.around_call(name, arguments or {}) as call:
                        content = await super().call_tool(name, arguments)
                finally:    # whatever the tool made of it: a change to a locked layer is undone and reported
                    if call and call.violation:
                        raise ToolError(f"Failed: {call.violation}")
        except TimeoutError as e:
            raise ToolError(f"Failed: {e}")
        for c in content:
            if c.type == "text":
                c.text = with_named_boxes(c.text)
        if notes_list := call_notes.get():
            first = next((c for c in content if c.type == "text"), None)
            if first:
                first.text += "\nNote: " + "; ".join(notes_list)
        if len(content) and content[0].type == "text" and _OWN_FAILURE.get(name, _FAILURE).match(content[0].text):
            raise ToolError(content[0].text)
        return content


mcp = _Server("aseprite", instructions=INSTRUCTIONS)

__version__ = "0.2.0"
__author__ = "Divyansh Singh"