"""Argument conventions shared by every tool.

JsonText: FastMCP parses a JSON-looking string argument *before* validation, so a
`str` parameter that expects JSON text receives the list/dict it became and
rejects it ("Input should be a valid string"). Type such a parameter JsonText:
the published schema stays a plain string, text still works, and a list or dict
is turned back into JSON text, so tool bodies keep calling json.loads/parse on a str.

ListText: for "a,b" text parameters (step names, ids, colours, points "x,y;x,y"): a list
of names or of points is accepted too, because replies hand the ids out as a list.

ALIASES: two spellings of one parameter. The published name stays the main one;
rename_aliases() maps the other spelling onto it before validation.
"""
import json
from typing import Annotated

from pydantic import BeforeValidator


def _as_text(value):
    if value is None:
        return ""   # FastMCP turns the text "null" into None
    return json.dumps(value) if isinstance(value, (list, dict)) else value


JsonText = Annotated[str, BeforeValidator(_as_text)]


def _as_list_text(value):
    if not isinstance(value, (list, tuple)):
        return value
    parts = [",".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v) for v in value]
    return (";" if all("," in p for p in parts) else ",").join(parts)


ListText = Annotated[str, BeforeValidator(_as_list_text)]

ALIASES = {"frame": "frame_index", "frame_index": "frame", "layer": "layer_name", "layer_name": "layer"}


def _add_boxes(node) -> bool:
    """Next to every [x, y, w, h] list under a box key (bbox, box, changed_box, region...)
    add the same box with named fields under "<key>_xywh". True when something was added."""
    added = False
    if isinstance(node, dict):
        for k, v in list(node.items()):
            if (k in ("bbox", "region") or k.endswith("box")) and isinstance(v, list) and len(v) == 4 \
                    and all(type(n) is int for n in v):
                node[k + "_xywh"] = dict(zip("xywh", v))
                added = True
            else:
                added = _add_boxes(v) or added
    elif isinstance(node, list):
        for v in node:
            added = _add_boxes(v) or added
    return added


def with_named_boxes(text: str) -> str:
    """A tool's JSON text with every box also given as {x, y, w, h}; other text is returned as it is."""
    if not text.startswith(("{", "[")):
        return text
    try:
        data = json.loads(text)
    except ValueError:
        return text
    return json.dumps(data, indent=1 if "\n" in text else None) if _add_boxes(data) else text


def rename_aliases(properties, arguments: dict) -> dict:
    """Arguments with an alias spelling renamed to the tool's own name for it.

    Only when the tool has no parameter of the alias's name and the main name is absent.
    """
    out = dict(arguments)
    for given, own in ALIASES.items():
        if given in out and given not in properties and own in properties and own not in out:
            out[own] = out.pop(given)
    return out
