"""Reference tools: measure a rough sprite against a finished one, then recolour it to match.

The algorithms live in aseprite_mcp.pixelart.reference (pure numpy); these
tools read the sprite and the reference (an .aseprite layer or an image),
run them, and hand back JSON plus a picture the agent can look at.
"""
import json
import os

import numpy as np

from .. import mcp
from ..core import pixels
from ..core.commands import reject_traversal
from ..core.params import JsonText
from ..pixelart import reference as RF
from .pixelart import _ASE_EXT, _load_any, _png, _save


def _region(text: str, shape) -> tuple[int, int, int, int] | None:
    """'x,y,w,h' (or the JSON list [x, y, w, h]) -> a box clipped to the image; None for an empty string."""
    if not text.strip():
        return None
    try:
        x, y, w, h = (int(v) for v in text.strip("[] ").replace(" ", "").split(","))
    except ValueError:
        raise ValueError(f"region must be 'x,y,w,h' in pixels, got '{text}'") from None
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(shape[1], x + w), min(shape[0], y + h)
    if w <= 0 or h <= 0 or x1 <= x0 or y1 <= y0:
        raise ValueError(f"region '{text}' is empty or outside the {shape[1]}x{shape[0]} image")
    return x0, y0, x1 - x0, y1 - y0


def _crop(img, box):
    return img if box is None else img[box[1]:box[1] + box[3], box[0]:box[0] + box[2]]


def _mapping(text: str) -> dict | None:
    """JSON object or 'src:ref, src2:none' -> {src: ref or None}."""
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"mapping is not valid JSON: {e}") from None
    else:
        raw = {}
        for part in text.split(","):
            if ":" not in part:
                raise ValueError(f"mapping entry '{part.strip()}' needs the form source:reference")
            k, v = part.split(":", 1)
            raw[k.strip()] = v.strip()
    if not isinstance(raw, dict):
        raise ValueError("mapping must be a JSON object or 'source:reference' pairs")
    return {str(k): (None if v is None or str(v).strip().lower() in ("", "none", "null", "exclude") else str(v))
            for k, v in raw.items()}


def _ramps(text: str) -> dict | None:
    """JSON object {source: [target colours]} -> dict; None for an empty string."""
    if not (text or "").strip():
        return None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"ramps is not valid JSON: {e}") from None
    if not isinstance(raw, dict) or not raw:
        raise ValueError('ramps must be a JSON object like {"gold": ["#f0d060", "#c09030", "#704010"]}')
    return raw


def _load_pair(filename, frame_index, layer_name, reference_file, reference_layer, reference_frame, need_ref=True,
               or_ramps=True):
    """Sprite and reference arrays. The reference defaults to another layer of the same file;
    None when need_ref is false (explicit ramps only) and none was given."""
    img, note = _load_any(filename, frame_index, layer_name, True)
    ref_file = reference_file or filename
    if not reference_file and not reference_layer:
        if not need_ref:
            return img, None, note
        raise ValueError("give reference_file, or reference_layer (another layer of the same file)"
                         + (", or ramps" if or_ramps else ""))
    if ref_file == filename and reference_layer == layer_name and reference_frame in (0, frame_index):
        raise ValueError("the reference is the same layer as the sprite")
    ref, _ = _load_any(ref_file, reference_frame or frame_index, reference_layer, True)
    return img, ref, note


def _shift(node, dx, dy):
    """Move every 'boxes' / 'box' in a report by (dx, dy): crop coordinates -> sprite coordinates."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "boxes":
                node[k] = [[b[0] + dx, b[1] + dy, b[2], b[3]] for b in v]
            elif k == "box":
                node[k] = [v[0] + dx, v[1] + dy, v[2], v[3]]
            else:
                _shift(v, dx, dy)
    elif isinstance(node, list):
        for v in node:
            _shift(v, dx, dy)


def _name_boxes(node):
    """Next to every `boxes` [x, y, w, h] (and `box`) put the same as {"x","y","w","h"} dicts."""
    if isinstance(node, dict):
        for k, v in list(node.items()):
            if k == "boxes":
                node["boxes_xywh"] = [dict(zip("xywh", b)) for b in v]
            elif k == "box":
                node["box_xywh"] = dict(zip("xywh", v))
            else:
                _name_boxes(v)
    elif isinstance(node, list):
        for v in node:
            _name_boxes(v)


def _short_materials(materials: list[dict], limit: int = 12) -> list[dict]:
    """Per material: the pixel counts, how many tones move and three examples (not the whole tone table)."""
    out = []
    for m in sorted(materials, key=lambda m: -m.get("pixels_changed", 0))[:limit]:
        m = dict(m)
        pal = m.pop("palette", None)
        if pal is not None:
            moved = [p for p in pal if p["from"] != p["to"]]
            m.update(tones=len(pal), tones_changed=len(moved), examples=moved[:3])
        for key in ("merged_tones", "kept_tones"):   # the lists can run to thousands of colours; detail="full" has them
            if key in m:
                m[key + "_count"] = len(m.pop(key))
        out.append(m)
    if len(materials) > limit:
        out.append({"more_materials": len(materials) - limit})
    return out


def _compact(metrics: dict) -> dict:
    out = {k: v for k, v in metrics.items() if k != "straight_edges"}
    se = metrics["straight_edges"]
    out["straight_edges"] = {"share": se["share"], "cut_px": se["cut_px"], "runs": len(se["runs"])}
    return out


@mcp.tool()
async def compare_to_reference(
    filename: str,
    reference_file: str = "",
    reference_layer: str = "",
    layer_name: str = "",
    frame_index: int = 1,
    reference_frame: int = 0,
    region: JsonText = "",
    reference_region: JsonText = "",
    max_differences: int = 8,
    preview_path: str = "",
):
    """Compare a rough sprite with a finished reference and say what to fix, most important first.

    The reference is the sprite whose finish you want to match: another
    layer of the same file (reference_layer) or any .aseprite / image file
    (reference_file). Nothing is modified.

    Returns JSON and a side-by-side picture at equal zoom (differences are
    boxed and numbered on the left sprite). The JSON has:
    - score: 0-100 match with the reference (100 = same finish), and
      sub_scores: outline (how closed the dark contour is), palette (tones
      against the reference's tones), silhouette (art cut off by straight
      edges), cleanliness (specks, one-off colours, soft pixels), tone
      (light/dark range and saturation), detail (size of colour areas and
      number of colours)
    - differences: ranked by visual importance, each with `what`, `advice`
      (plain steps to act on), `boxes` [x, y, w, h] in sprite pixels and
      the measured numbers
    - materials: which material of the sprite pairs with which of the
      reference (the pairing match_to_reference uses)
    - metrics: finish numbers of both sprites

    Args:
        filename: .aseprite file or image holding the sprite
        reference_file: .aseprite file or image holding the reference
            (default: the same file as filename)
        reference_layer: Layer of the reference (default: its visible composite)
        layer_name: Layer of the sprite to judge (default: the visible composite)
        frame_index: Frame of the sprite, starting at 1
        reference_frame: Frame of the reference (default: same as frame_index)
        region: Judge only this box of the sprite, "x,y,w,h" in pixels; the score,
            materials, metrics and differences all see only that box
        reference_region: Use only this box of the reference, "x,y,w,h"
        max_differences: How many ranked differences to return (1-20)
        preview_path: Also save the side-by-side picture to this .png path
    """
    try:
        img, ref, note = _load_pair(filename, frame_index, layer_name, reference_file, reference_layer, reference_frame,
                                    or_ramps=False)
        box = _region(region, img.shape[:2])
        rbox = _region(reference_region, ref.shape[:2])
        img, ref = _crop(img, box), _crop(ref, rbox)
        if not (img[..., 3] > 0).any() or not (ref[..., 3] > 0).any():
            return "Failed to compare: the sprite or the reference has no opaque pixels"
        report = RF.compare(img, ref)
    except ValueError as e:
        return f"Failed to compare: {e}"

    top = report["differences"][:max(1, min(20, max_differences))]
    area = img.shape[0] * img.shape[1]
    drawn = [(n, b) for n, d in enumerate(top, 1) for b in d["boxes"][:4] if b[2] * b[3] < 0.8 * area]
    picture = RF.side_by_side(img, ref, drawn)
    err = _save(picture, preview_path)
    if err:
        return err
    for n, d in enumerate(top, 1):
        d["n"] = n
    out = {
        "score": report["score"], "sub_scores": report["sub_scores"], "differences": top,
        "materials": report["materials"]["pairing"],
        "metrics": {"img": _compact(report["metrics"]["img"]), "ref": _compact(report["metrics"]["ref"])},
        "picture": "left: the sprite with the numbered differences boxed; right: the reference, same zoom",
    }
    if box:
        _shift(out, box[0], box[1])
        out["region"] = list(box)
    if note:
        out["note"] = note
    _name_boxes(out)
    return [json.dumps(out), _png(picture)]


@mcp.tool()
async def match_to_reference(
    filename: str,
    reference_file: str = "",
    reference_layer: str = "",
    layer_name: str = "",
    frame_index: int = 1,
    reference_frame: int = 0,
    mapping: JsonText = "",
    region: JsonText = "",
    reference_region: JsonText = "",
    ramps: JsonText = "",
    output_layer: str = "",
    output: str = "",
    dry_run: bool = False,
    detail: str = "summary",
    in_place: bool = False,
):
    """Recolour a sprite onto the colour ramps of a finished reference.

    Each material of the sprite (gold, skin, leather, wing, gem hues...)
    is paired with the most similar material of the reference, and every
    tone moves to the reference tone at the same relative position in the
    ramp (shadow to highlight). Distinct tones stay distinct whenever the
    reference ramp has enough tones. Only colours change: pixel positions,
    alpha, outlines and eyes stay, and tones lying outside the reference's
    lightness range (pure whites, deep darks) and materials with no match
    are left as they are.

    Run compare_to_reference first: its `materials` list shows the pairing.
    Pair or exclude materials yourself with `mapping` (ids as in that list), or
    give the target colours yourself with `ramps`. The automatic pairing never
    turns a hue by more than 40 degrees, and the outline and silver, white or
    wing materials never take on a hue family by themselves: ask for those
    through `mapping` or `ramps`. Look at the result and fix leftovers by hand.
    Use dry_run=true first: the report lists, per material, the pixels that
    would change (`pixels_changed`) and how many lie in `region`.

    Output: for an .aseprite file the result goes to a NEW layer directly
    above its source in the same group, with the source's opacity, blend mode
    and cel z-index, the other frames carried over, never over an existing
    layer; the report gives its index path (paths above it shift up by one).
    The original is never changed unless in_place=true with layer_name. For an
    image, a new .png is written next to it (or to `output`; an existing file
    is never overwritten, in_place is refused) and keeps the image's own
    background and alpha. output_layer must be a new name. dry_run writes
    nothing and only reports. Returns a JSON report (one entry per material:
    paired reference material, tones in/out, merged tones, pixels changed and
    how many tones move, with three examples) and a before / after /
    reference picture. detail="full" adds the whole old->new tone table of every
    material (it can be tens of KB).

    Args:
        filename: .aseprite file or image holding the sprite
        reference_file: .aseprite file or image holding the reference
            (default: the same file as filename)
        reference_layer: Layer of the reference (default: its visible composite)
        layer_name: Layer of the sprite to recolour (default: visible composite)
        frame_index: Frame of the sprite, starting at 1
        reference_frame: Frame of the reference (default: same as frame_index)
        mapping: Override the pairing. JSON like {"metal": "skin", "white": "none"}
            or "metal:skin, white:none"; "none" leaves that material alone
        ramps: Explicit target ramps, JSON like {"gold": ["#f0d060", "#c09030", "#704010"]}.
            The key is a material id from compare_to_reference or source colours
            "#rrggbb,#rrggbb"; the colours go light to dark (any order works) and the
            tones keep their lightness order. Beats the pairing and may recolour line
            art. With only `ramps` no reference is needed.
        region: Recolour only this box of the sprite, "x,y,w,h" in pixels
        reference_region: Take ramps from only this box of the reference
        output_layer: Name of the new layer (default "<layer> matched" or "matched")
        output: Path of the new image for an image input
        dry_run: Report and picture only, write nothing
        detail: "summary" (default, a few KB) or "full" (every tone pair)
        in_place: Overwrite layer_name instead of adding a layer
    """
    if detail not in ("summary", "full"):
        return f"Invalid detail '{detail}': use 'summary' or 'full'"
    try:
        want = _ramps(ramps)
        img, ref, note = _load_pair(filename, frame_index, layer_name, reference_file, reference_layer, reference_frame,
                                    need_ref=not want)
        box = _region(region, img.shape[:2])
        if ref is not None:
            ref = _crop(ref, _region(reference_region, ref.shape[:2]))
        if not (img[..., 3] > 0).any() or (ref is not None and not (ref[..., 3] > 0).any()):
            return "Failed to match: the sprite or the reference has no opaque pixels"
        out, report = RF.match_ramps(img, ref, _mapping(mapping), box, want)
    except ValueError as e:
        return f"Failed to match: {e}"

    changed = int((out != img).any(-1).sum())
    mats = report["materials"] if detail == "full" else _short_materials(report["materials"])
    result = {"pixels_changed": changed, "dry_run": dry_run, "materials": mats,
              "ref_materials": report["ref_materials"]}
    if note:
        result["note"] = note
    if not dry_run and changed:
        try:
            saved = out
            if not filename.lower().endswith(_ASE_EXT):   # the file keeps its own background and alpha; only colours change
                raw, _ = _load_any(filename, frame_index, layer_name, False)
                saved = np.where((out != img).any(-1)[..., None], out, raw)
            result["output"] = _write(filename, layer_name, frame_index, saved, output_layer, output, in_place, img)
        except ValueError as e:
            return f"Failed to save the matched sprite: {e}"
    elif not dry_run:
        result["output"] = "nothing to change: the sprite already matches the reference's ramps"
    if ref is None:
        picture = RF.side_by_side(img, out)
        result["picture"] = "left: before, right: after, same zoom"
    else:
        picture = RF.side_by_side(np.concatenate([img, out], axis=1), ref)
        result["picture"] = "left: before | after (same sprite twice), right: the reference, same zoom"
    return [json.dumps(result), _png(picture)]


def _write(filename, layer_name, frame_index, out, output_layer, output, in_place, before) -> dict:
    base = os.path.splitext(filename)[0]
    if filename.lower().endswith(_ASE_EXT):
        if in_place:
            if not layer_name:
                raise ValueError("in_place needs layer_name (the layer to overwrite)")
            target = layer_name
        else:
            target = output_layer or (f"{layer_name} matched" if layer_name else "matched")
            if target == layer_name:
                raise ValueError("output_layer must differ from layer_name (or use in_place)")
        if in_place:
            pixels.write_image(filename, target, frame_index, out, expect=before)
            return {"file": filename, "layer": target}
        res = pixels.write_result_layer(filename, target, frame_index, out, layer_name, hide=False)
        return {"file": filename, "layer": target, "path": res["path"], "note": pixels.result_note(res["path"])}
    path = output or f"{base}_matched.png"
    err = reject_traversal(path)
    if err:
        raise ValueError(err)
    if in_place:
        raise ValueError("in_place works on .aseprite layers only; an image input always gets a new .png")
    if not path.lower().endswith(".png"):
        path += ".png"
    if os.path.exists(path):
        raise ValueError(f"{path} already exists; give another output path")
    pixels.save_png(out, path)
    return {"file": path}
