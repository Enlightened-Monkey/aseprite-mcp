"""Agent-in-the-loop clean-up: list elements, propose fixes, apply the chosen ones.

propose_fixes never writes. It returns a numbered list and a before/after
sheet; the agent looks, then calls apply_fixes with the ids it accepts and
the source_hash propose_fixes gave. apply_fixes recomputes the proposals
(deterministic for the same pixels and settings), refuses if the pixels
changed since, and writes a new layer "<layer> fixed" unless asked otherwise.
"""
import hashlib
import json
import os
import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

from .. import mcp
from ..ai import detector
from ..core import pixels
from ..core.params import JsonText, ListText
from ..pixelart import elements as E
from ..pixelart import fixes as F
from ..pixelart import render
from ..pixelart import segment
from .pixelart import _ASE_EXT, _load_any, _png, _split

SHEET_TILES = 12   # tiles on the proposal sheet
SHEET_COLUMNS = 2
TILE_PIXELS = 88   # target size of one before or after crop


def _fixes_for(img, steps: str, region: str, element: str, min_confidence: float):
    """(numbered fixes for these settings best first, notes on what a proposer could not finish).
    Ids do not depend on the filters."""
    reg = F.registry()
    names = _split(steps) or list(reg)
    unknown = [n for n in names if n not in reg]
    if unknown:
        raise ValueError(f"Invalid steps {', '.join(unknown)}; available: {', '.join(reg)}")
    mask = E.select(img, element) if element else None
    ctx = F.SpriteContext(img, mask)
    found = F.collect(ctx, [reg[n] for n in names])
    if os.environ.get(detector.ENV):  # opt-in: the learned model re-ranks the rules' confidence
        try:
            found = detector.as_scores(img, found)
        except detector.DetectorUnavailable as e:
            raise ValueError(str(e).removeprefix("Failed: ")) from e
    if region:
        x0, y0, w, h = E.parse_box(region)
        found = [f for f in found
                 if all(x0 <= x < x0 + w and y0 <= y < y0 + h for x, y, _ in f.pixels)]
    found = [f for f in found if f.confidence >= min_confidence]
    return sorted(found, key=lambda f: (-f.confidence, -len(f.pixels))), ctx.notes  # stable: ties keep scan order


def _source_hash(img, steps: str, region: str, element: str) -> str:
    """Pixels plus the settings that decide the ids and what was on offer: any change invalidates old ids."""
    h = hashlib.sha1(np.ascontiguousarray(img).tobytes())
    h.update(f"{img.shape}|{','.join(_split(steps) or [])}|{region.replace(' ', '')}|{element}|{os.environ.get(detector.ENV, '')}".encode())
    return h.hexdigest()[:16]


def _tile(img, fix, n: int) -> PILImage.Image:
    """Before and after crops of one fix, changed pixels boxed."""
    x0, y0, x1, y1 = fix.bbox
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0 - 3), max(0, y0 - 3), min(w, x1 + 3), min(h, y1 + 3)
    after, _, _ = F.apply(img, [fix])
    s = max(1, min(12, TILE_PIXELS // max(x1 - x0, y1 - y0)))
    left = render._up(render._on_checker(img[y0:y1, x0:x1], 2), s)
    right = render._up(render._on_checker(after[y0:y1, x0:x1], 2), s)
    d = ImageDraw.Draw(right)
    for x, y, _ in fix.pixels:
        d.rectangle([(x - x0) * s, (y - y0) * s, (x - x0 + 1) * s - 1, (y - y0 + 1) * s - 1],
                    outline=(255, 0, 255), width=max(1, s // 6))
    pad, label_h = 4, 14
    tile = PILImage.new("RGB", (left.width * 2 + 3 * pad, left.height + label_h + 2 * pad), (255, 255, 255))
    ImageDraw.Draw(tile).text((pad, pad), f"{n} {fix.id} {fix.confidence:.2f} {len(fix.pixels)}px", fill=(0, 0, 0))
    tile.paste(left, (pad, pad + label_h))
    tile.paste(right, (2 * pad + left.width, pad + label_h))
    return tile


def _sheet(img, numbered: list) -> PILImage.Image | None:
    """Zoomed before/after tiles of the largest fixes (most pixels first)."""
    top = sorted(numbered, key=lambda nf: -len(nf[1].pixels))[:SHEET_TILES]
    if not top:
        return None
    tiles = [_tile(img, f, n) for n, f in sorted(top, key=lambda nf: nf[0])]
    cw, ch = max(t.width for t in tiles), max(t.height for t in tiles)
    rows = -(-len(tiles) // SHEET_COLUMNS)
    sheet = PILImage.new("RGB", (cw * min(SHEET_COLUMNS, len(tiles)), ch * rows), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % SHEET_COLUMNS) * cw, (i // SHEET_COLUMNS) * ch))
    return sheet


def _items(mode: str, items: str):
    parse = E.parse_box if mode == "boxes" else E.parse_point
    return [parse(t.strip()) for t in items.split(";") if t.strip()] if mode in ("boxes", "points") else None


def _contour_sheet(img, labels, elements) -> PILImage.Image:
    s = render.display_scale(img.shape[1], img.shape[0], 512)
    big_img = np.repeat(np.repeat(img, s, 0), s, 1)
    big = np.repeat(np.repeat(labels, s, 0), s, 1)
    edge = np.zeros(big.shape, bool)
    edge[:, 1:] |= big[:, 1:] != big[:, :-1]
    edge[:, :-1] |= big[:, 1:] != big[:, :-1]
    edge[1:, :] |= big[1:, :] != big[:-1, :]
    edge[:-1, :] |= big[1:, :] != big[:-1, :]
    cols = np.array(segment.label_colours(max(1, len(elements))), np.uint8)
    edge &= big >= 0
    out = big_img.copy()
    out[edge, :3] = cols[big[edge] % len(cols)]
    out[edge, 3] = 255
    im = render._on_checker(out, 8)
    d = ImageDraw.Draw(im)
    for e in elements:
        x, y = e["bbox"][0] * s, e["bbox"][1] * s
        d.rectangle([x, y, x + 8 * len(str(e["label"] + 1)) + 3, y + 11], fill=(0, 0, 0))
        d.text((x + 2, y), str(e["label"] + 1), fill=tuple(int(v) for v in cols[e["label"] % len(cols)]))
    return im


@mcp.tool()
async def list_elements(
    filename: str,
    frame_index: int = 1,
    layer_name: str = "",
    mode: str = "silhouette",
    items: ListText = "",
    min_pixels: int = 4,
    gap: int = 0,
    max_elements: int = 0,
):
    """Split a sprite into elements (body, wing, hat...) the agent can name.

    Modes:
    - silhouette: connected opaque pixels; gap=1 or 2 bridges small holes in
      a broken outline so the body stays one element
    - regions: colour regions (graph segmentation); max_elements merges them
      down to at most that many
    - boxes: items = "x,y,w,h;x,y,w,h": the pixels inside each box
    - points: items = "x,y;x,y": the silhouette under each point

    Elements are numbered largest first (boxes and points keep your order).
    Names like silhouette-2 can be passed as `element` to propose_fixes and
    apply_fixes, but only for the default settings (min_pixels 4, gap 0, no
    max_elements); otherwise pass a point "x,y" there.

    Args:
        filename: .aseprite file or an image (png, gif, jpg, bmp, webp)
        frame_index: Frame, starting at 1
        layer_name: Only this layer (Aseprite files only; default: visible composite)
        mode: silhouette, regions, boxes or points
        items: Boxes or points, ";"-separated (boxes and points modes)
        min_pixels: Smaller pieces are ignored (silhouette, regions modes)
        gap: Pixels of gap that still join one silhouette
        max_elements: Regions mode: merge down to at most this many (0 = no limit).
            Crude: merging tends to leave one large region plus small ones; prefer boxes or points.

    Returns:
        JSON (elements with name, bbox [x, y, w, h], area, colour, and how
        many pixels were ignored) and a PNG with each element outlined and numbered.
        Coordinates are sprite-global.
    """
    try:
        img, _ = _load_any(filename, frame_index, layer_name, True)
        labels, elements = E.find(img, mode, _items(mode, items), min_pixels, gap, max_elements=max_elements)
    except ValueError as e:
        return f"Failed to list elements: {e}"
    ignored = int(((img[..., 3] > 0) & (labels < 0)).sum())
    report = {"mode": mode, "size": [int(img.shape[1]), int(img.shape[0])],
              "elements": elements, "ignored_pixels": ignored}
    return [json.dumps(report), _png(_contour_sheet(img, labels, elements))]


@mcp.tool()
async def propose_fixes(
    filename: str,
    frame_index: int = 1,
    layer_name: str = "",
    steps: ListText = "",
    region: JsonText = "",
    element: ListText = "",
    min_confidence: float = 0.5,
    limit: int = 40,
):
    """Offer clean-up fixes for the agent to judge. Never writes to the file.

    Runs the installed fix steps (comma-separated `steps`, default all) and
    returns each fix as a numbered proposal: id (step-N), reason, confidence
    0-1, bbox [x, y, w, h] and pixel count, best first. The image shows
    before/after crops of the largest fixes with the changed pixels boxed;
    each tile starts with the proposal number and id.

    When the environment variable ASEPRITE_MCP_DETECTOR names a detector
    checkpoint (needs the "ai" extra), the learned model re-ranks the
    confidence; each reason then ends with "[model 0.xx]". It is a weak signal
    on real art: use it to order proposals, not to apply them blindly.

    Look at the sheet, then call apply_fixes with the same settings, the
    returned source_hash and the ids you accept. Each fix is all-or-nothing.

    Args:
        filename: .aseprite file or an image (png, gif, jpg, bmp, webp)
        frame_index: Frame, starting at 1
        layer_name: Only this layer (Aseprite files only; default: visible composite)
        steps: Comma-separated step names (default: all installed)
        region: "x,y,w,h": keep only fixes lying completely inside this box
        element: Work on one element only: a name from list_elements
            (silhouette-1) or a point "x,y"; other elements stay untouched
        min_confidence: Hide fixes below this (default 0.5)
        limit: Return at most this many proposals (default 40)

    Steps: islands, halo, outline, specks, ragged, corners, jaggies, thinning, banding.
    cleanup_sprite applies the sure ones by itself (confidence >= 0.8; 0.75 with
    keep_details=false); everything below that bar, and always the wide halo,
    loose or doubled outlines, ragged edges, repeated specks, banding and full-step
    anti-aliasing, is offered here only: the reason of each proposal says what it
    would change. A proposer that hits its time limit (jaggies: about 2 s) returns
    what it has and says so in `notes`.

    Returns:
        JSON with source_hash, counts per step, the proposals and, when a
        proposer stopped early, `notes`; plus the sheet.
    """
    try:
        img, _ = _load_any(filename, frame_index, layer_name, True)
        found, notes = _fixes_for(img, steps, region, element, min_confidence)
    except ValueError as e:
        return f"Failed to propose fixes: {e}"
    total = len(found)
    shown = found[:max(0, limit)]
    numbered = list(enumerate(shown, 1))
    report = {
        "source_hash": _source_hash(img, steps, region, element),
        "total": total, "returned": len(shown),
        "per_step": {s: sum(f.step == s for f in found) for s in dict.fromkeys(f.step for f in found)},
        "proposals": [{"n": n, "id": f.id, "step": f.step, "reason": f.reason,
                       "confidence": round(f.confidence, 3), "pixels": len(f.pixels),
                       "bbox": [f.bbox[0], f.bbox[1], f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]]}
                      for n, f in numbered],
    }
    if notes:
        report["notes"] = notes
    out = [json.dumps(report)]
    sheet = _sheet(img, numbered)
    if sheet:
        out.append(_png(sheet))
    return out


@mcp.tool()
async def apply_fixes(
    filename: str,
    source_hash: str,
    accept: ListText,
    frame_index: int = 1,
    layer_name: str = "",
    steps: ListText = "",
    region: JsonText = "",
    element: ListText = "",
    reject: ListText = "",
    min_confidence: float = 0.8,
    in_place: bool = False,
    limit: int = 40,
):
    """Apply the fixes the agent chose from propose_fixes.

    Recomputes the proposals from the file with the same steps, element and
    region, so pass the same values you gave propose_fixes. Refuses to write
    when the pixels or those settings changed since (source_hash differs).
    Fixes that would overwrite pixels another accepted fix already changed
    are skipped and listed.

    The result goes to a new layer "<layer> fixed" (or "fixed" without
    layer_name; the source layer, or with no layer_name every other layer,
    is hidden so it shows; other frames are copied over unchanged). That name
    must be free: a second call fails until you rename or delete the layer.
    With in_place=true and a layer_name, that layer is overwritten. Needs an
    .aseprite file.

    Args:
        filename: .aseprite file
        source_hash: The source_hash propose_fixes returned
        accept: "all", step names ("outline,speckles") and/or proposal ids ("outline-2,speckles-1")
        frame_index: Frame, starting at 1
        layer_name: Only this layer (default: visible composite)
        steps: Same as in propose_fixes
        region: Same as in propose_fixes
        element: Same as in propose_fixes
        reject: Proposal ids to leave out of `accept`
        min_confidence: "all" and step names take only fixes at or above this (default 0.8; the
            0.5-0.8 band alters visible detail and the sheet shows only the largest fixes). Name an id to apply it anyway; proposals under 0.5 (a lone speck far from the art is 0.3)
            are only listed with min_confidence=0.0, which must be given to propose_fixes and here.
        in_place: Overwrite layer_name instead of adding a layer
        limit: Same as in propose_fixes: "all" and step names reach only the first
            `limit` proposals (the ones you were shown); the count left out is reported.
            Name an id to apply a later one.

    Returns:
        JSON with applied ids, skipped ids, pixels changed and the output
        layer, plus a before/after image (changed pixels boxed).
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: apply_fixes writes .aseprite files only"
    if not (accept or "").strip():
        return "Invalid accept: give 'all', step names or ids"
    if in_place and not layer_name:
        return "Invalid in_place: it needs layer_name (the layer to overwrite)"
    try:
        img = pixels.read_image(filename, frame_index, layer_name)
        now = _source_hash(img, steps, region, element)
        if now != source_hash:
            return (f"Failed to apply fixes: the sprite or the settings changed since propose_fixes "
                    f"(hash {source_hash} is now {now}); propose again")
        found, notes = _fixes_for(img, steps, region, element, min(min_confidence, 0.5))   # ids as propose_fixes lists them; the threshold limits bulk picks below
    except ValueError as e:
        return f"Failed to apply fixes: {e}"
    by_id = {f.id: f for f in found}
    wanted, rejected = _split(accept) or [], set(_split(reject) or [])
    known = {"all", *by_id, *F.registry()}
    unknown = [r for r in [*wanted, *rejected] if r not in known]
    if unknown:
        return f"Invalid accept/reject: no such id or step {', '.join(unknown)}"
    shown = {f.id for f in found[:max(0, limit)]}   # found is ranked as propose_fixes ranks it
    bulk = {f.id for f in found if f.id not in rejected and f.confidence >= min_confidence
            and (f.step in wanted or "all" in wanted)}
    chosen = [f for f in found if f.id not in rejected and (f.id in wanted or f.id in bulk & shown)]
    if not chosen:
        return "Failed to apply fixes: nothing selected"
    result, applied, skipped = F.apply(img, chosen)
    target = layer_name if in_place else f"{layer_name} fixed" if layer_name else "fixed"
    try:
        # a second call must not replace the first result: exclusive; checks and layer happen in the one save
        if in_place:
            pixels.write_image(filename, target, frame_index, result, expect=img)
            hidden, res = [], None
        else:
            res = pixels.write_result_layer(filename, target, frame_index, result, layer_name)
            hidden = res["hidden"]
    except ValueError as e:
        hint = f"; to add more fixes to it call again with in_place=true and layer_name='{target}'" if "already exists" in str(e) else ""
        return f"Failed to save fixes: {e}{hint}"
    changed = [(int(x), int(y)) for y, x in zip(*np.nonzero((result != img).any(axis=-1)))]
    report = {"applied": [f.id for f in applied], "skipped_overlapping": [f.id for f in skipped],
              "pixels_changed": len(changed),
              "not_applied_beyond_limit": len(bulk - shown - set(wanted)),
              "output": {"file": filename, "layer": target, "hidden_layers": hidden}}
    if notes:
        report["notes"] = notes
    if res:
        report["output"].update(path=res["path"], note=pixels.result_note(res["path"]))
    return [json.dumps(report), _png(render.before_after(img, result, changed))]
