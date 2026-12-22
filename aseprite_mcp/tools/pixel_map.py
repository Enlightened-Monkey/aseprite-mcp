"""Pixel-map tools: read and paint pixels as a text grid, look at zoomed views.

The agent's eyes and hands for hand-pixelling. The algorithms live in
aseprite_mcp.pixelart.pixelmap; these tools read a layer through the pixel
bridge, run them, and write the result back in one step. Coordinates are
sprite-global, so offset cels, cels smaller than the canvas and layers inside
groups all work. Writes replace the named layer's cel at that frame (it ends up
canvas-sized); pass new_layer to leave the original untouched.
"""
import io
import json
import os

import numpy as np
from mcp.server.fastmcp import Image
from PIL import Image as PILImage

from .. import mcp
from ..core import pixels
from ..core.commands import reject_traversal
from ..core.params import JsonText, ListText
from ..pixelart import pixelmap as PM


def _png(im) -> Image:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return Image(data=buf.getvalue(), format="png")


def _layer(filename: str, layer: str | None) -> str:
    """None -> the only layer of the sprite (an error that lists them when there are several); "" = composite."""
    if layer is not None:
        return layer
    names = pixels.list_layers(filename)
    if len(names) != 1:
        raise ValueError(f"layer is needed: the sprite has {len(names)} layers: " + ", ".join(f"'{n}'" for n in names))
    return names[0]


def _commit(filename: str, layer: str, frame: int, before, after, new_layer: str, extra: dict | None = None) -> list | str:
    """Write `after` once (nothing when no pixel changed) and report with a before/after image."""
    mask = PM.changed_mask(before, after)
    n = int(mask.sum())
    info = {"layer": new_layer or layer, "frame": frame, "changed": n, "written": n > 0, **(extra or {})}
    if n == 0:
        return json.dumps(info)
    if new_layer:   # a result layer: above the source, never over an existing layer
        res = pixels.write_result_layer(filename, new_layer, frame, after, layer, hide=False)
        info.update(path=res["path"], note=pixels.result_note(res["path"]))
    else:
        pixels.write_image(filename, layer, frame, after, expect=before)   # an in-place write must not bury another save
    ys, xs = np.nonzero(mask)
    x0, y0 = max(int(xs.min()) - 2, 0), max(int(ys.min()) - 2, 0)
    x1, y1 = min(int(xs.max()) + 3, after.shape[1]), min(int(ys.max()) + 3, after.shape[0])
    info["changed_box"] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    view = PM.render_view([("before", before), ("after", after)], x0, y0, x1 - x0, y1 - y0)
    return [json.dumps(info), _png(view)]


def _need_layer(layer: str) -> str | None:
    return None if layer else "a layer name is required to write (the composite cannot be written)"


@mcp.tool()
async def read_pixel_map(
    filename: str,
    layer: str | None = None,
    frame: int = 1,
    x: int = 0,
    y: int = 0,
    w: int = 96,
    h: int = 96,
    palette: JsonText = "",
) -> str:
    """Read a region as a text grid: one character per pixel, '.' = transparent.

    The result has coordinate rulers (sprite pixels), a legend (character,
    hex, pixel count) and a palette line. Pass that palette line back as
    palette= on the next call and every colour keeps its character, so maps
    from different calls can be compared and edited together. Up to 96x96
    pixels and 90 colours per call; a bigger region or more colours returns an
    error that says so. Edit the grid and send it to write_pixel_map.

    Args:
        filename: Aseprite file to read
        layer: Layer to read (group paths like "group/child" work); empty reads
            the composite of all visible layers; omitted = the only layer
            (an error that lists the layers when there are several)
        frame: Frame index starting at 1 (default 1)
        x: Left edge of the region (sprite coordinates, default 0)
        y: Top edge of the region (default 0)
        w: Width (at most 96, default 96; clipped to the canvas)
        h: Height (at most 96, default 96; clipped to the canvas)
        palette: Legend from an earlier call as JSON, e.g. {"a": "#d04648"}
    """
    try:
        layer = _layer(filename, layer)
        img = pixels.read_image(filename, frame, layer)
        return PM.read_map(img, x, y, w, h, PM.parse_palette(palette), f'layer "{layer or "composite"}" frame {frame}')
    except ValueError as e:
        return f"Failed to read pixel map: {e}"


@mcp.tool()
async def write_pixel_map(
    filename: str,
    layer: str | None = None,
    frame: int = 1,
    x: int = 0,
    y: int = 0,
    rows: list[str] | None = None,
    legend: dict[str, str] | None = None,
    keep: str = " ",
    new_layer: str = "",
):
    """Paint a text grid onto a layer. '.' erases, the keep character leaves the pixel alone.

    Everything is checked first (equal row widths, characters missing from the
    legend, canvas bounds) and the file is written once, or not at all. Rows
    are the grid part only (the text after '|' in read_pixel_map). Returns the
    changed-pixel count and a zoomed before/after image. This is an explicit
    paint call, so it writes to the named layer; give new_layer to put the edited
    copy on a new layer instead: it goes directly above the source in the same
    group (opacity, blend mode and cel z-index copied, other frames carried
    over), the original stays visible, and an existing layer of that name is an
    error. The result gives the new layer's index path; paths above it shift up by one.

    Args:
        filename: Aseprite file to modify
        layer: Layer to paint (group paths work); omitted = the only layer
            (an error that lists the layers when there are several)
        frame: Frame index starting at 1 (default 1)
        x: Canvas x of the grid's left column (default 0)
        y: Canvas y of the grid's top row (default 0)
        rows: The grid, one string per row, all the same width (required)
        legend: Required. Character to colour, e.g. {"a": "#d04648", "b": "#ffffff80"}
        keep: Character that leaves a pixel alone (default: a space)
        new_layer: Optional NEW layer that receives the edited copy (never an existing one)
    """
    try:
        layer = _layer(filename, layer)
        err = _need_layer(layer)
        if err:
            return f"Failed to write pixel map: {err}"
        before = pixels.read_image(filename, frame, layer)
        after = PM.apply_map(before, x, y, rows, legend, keep)
        return _commit(filename, layer, frame, before, after, new_layer)
    except ValueError as e:
        return f"Failed to write pixel map: {e}"


@mcp.tool()
async def view_region(
    filename: str,
    layer: str | None = None,
    frame: int = 1,
    x: int = 0,
    y: int = 0,
    w: int = 0,
    h: int = 0,
    scale: int = 0,
    compare: str = "",
    grid: bool = True,
):
    """Zoomed nearest-neighbour view of a region, for checking pixels by eye.

    Drawn on a neutral checker. Coordinate ticks sit outside the picture
    at every 8th sprite pixel (with numbers), so nothing covers a pixel; the
    grid adds faint pixel lines and stronger lines every 8 px. With compare, the
    same region of another layer or of a PNG (placed at the sprite's origin)
    is shown beside it at the same scale.

    Args:
        filename: Aseprite file to read
        layer: Layer to show (empty = composite of visible layers; omitted = the only
            layer, an error that lists the layers when there are several)
        frame: Frame index starting at 1 (default 1)
        x: Left edge of the region (default 0)
        y: Top edge of the region (default 0)
        w: Width (0 = to the right edge)
        h: Height (0 = to the bottom edge)
        scale: Zoom factor 1-32 (0 = pick so the view is about 640 px)
        compare: Name of another layer, or the path of a PNG file, shown side by side
        grid: Draw the pixel and 8-px grid (default true)
    """
    try:
        if scale < 0 or scale > 32:
            raise ValueError("scale must be 0 (auto) or 1-32")
        layer = _layer(filename, layer)
        img = pixels.read_image(filename, frame, layer)
        x0, y0, x1, y1 = PM.clip_region(img, x, y, w or img.shape[1] - x, h or img.shape[0] - y)
        panels = [(f'{layer or "composite"} f{frame}', img)]
        if compare:
            if os.path.isfile(compare):
                bad = reject_traversal(compare)
                if bad:
                    raise ValueError(bad)
                with PILImage.open(compare) as im:
                    other = np.array(im.convert("RGBA"), dtype=np.uint8)
            else:
                other = pixels.read_image(filename, frame, compare)
            panels.append((os.path.basename(compare) if os.path.isfile(compare) else compare, other))
        view = PM.render_view(panels, x0, y0, x1 - x0, y1 - y0, scale, grid)
        info = {"region": [x0, y0, x1 - x0, y1 - y0], "scale": scale or PM.auto_scale(x1 - x0, y1 - y0),
                "canvas": [img.shape[1], img.shape[0]]}
        return [json.dumps(info), _png(view)]
    except (ValueError, OSError) as e:
        return f"Failed to view region: {e}"


@mcp.tool()
async def replace_colors_in_region(
    filename: str,
    layer: str,
    frame: int,
    region: JsonText,
    mapping_json: JsonText,
    connected_from: ListText = "",
    new_layer: str = "",
):
    """Exact colour remap inside a box or inside one connected area.

    Only pixels whose colour matches a key exactly change ("#rrggbb" matches
    opaque pixels, "#rrggbbaa" includes alpha, "transparent" matches empty
    pixels). With connected_from "x,y" the remap is limited to the area that
    spreads from that pixel over 4-neighbours whose colour is a key of the
    mapping (same colour elsewhere stays), inside the region. Writes to the
    named layer, or to new_layer as an edited copy. Returns counts per colour
    and a before/after image.

    Args:
        filename: Aseprite file to modify
        layer: Layer to edit
        frame: Frame index starting at 1
        region: Box "x,y,w,h" in sprite coordinates (clipped to the canvas)
        mapping_json: JSON object {"#old": "#new", ...}; a value may be "transparent"
        connected_from: Optional "x,y" seed pixel for a flood-connected area
        new_layer: Optional NEW layer that receives the edited copy (never an existing one)
    """
    err = _need_layer(layer)
    if err:
        return f"Failed to replace colours: {err}"
    try:
        seed = None
        if connected_from:
            seed = tuple(int(v) for v in connected_from.replace(" ", "").split(","))
            if len(seed) != 2:
                raise ValueError
        before = pixels.read_image(filename, frame, layer)
        after, counts = PM.replace_colors(before, PM.parse_box(region), mapping_json, seed)
        return _commit(filename, layer, frame, before, after, new_layer, {"replaced": counts})
    except ValueError as e:
        return f"Failed to replace colours: {e}"


@mcp.tool()
async def paint_many(
    filename: str,
    layer: str,
    frame: int,
    ops_json: JsonText,
    new_layer: str = "",
):
    """Paint a batch of shapes in one write, using clean pixel-art primitives.

    ops_json is a JSON list; ops run in order and later ones see earlier ones.
    Every op has a "color" ("#rrggbb", "#rrggbbaa" or "transparent" to erase):
      {"op":"pixel","x":3,"y":4,"color":"#fff"}
      {"op":"pixels","points":[[1,1],[2,1]],"color":"#fff"}
      {"op":"line","x0":0,"y0":0,"x1":9,"y1":4,"color":"#000"}   even-step staircase, no L-corners
      {"op":"polyline","points":[[0,0],[5,5],[9,2]],"closed":false,"color":"#000"}
      {"op":"curve","points":[[0,9],[5,0],[9,9]],"color":"#000"}   Bezier with 2-4+ control points
      {"op":"polygon","points":[[2,2],[9,3],[5,9]],"color":"#c33","outline":"#000"}   filled; outline optional
      {"op":"fill","x":5,"y":5,"color":"#0a0"}   exact-colour flood fill from a pixel
    The whole batch is checked on a copy first; if any op is invalid nothing
    is written. Lines, curves and polygons are clipped to the canvas; single
    pixels and fill seeds outside it are errors. Writes to the named layer, or
    to new_layer as an edited copy. Returns the pixels each op touched and a
    before/after image.

    Args:
        filename: Aseprite file to modify
        layer: Layer to paint
        frame: Frame index starting at 1
        ops_json: JSON list of ops (at most 2000)
        new_layer: Optional NEW layer that receives the edited copy (never an existing one)
    """
    err = _need_layer(layer)
    if err:
        return f"Failed to paint: {err}"
    try:
        before = pixels.read_image(filename, frame, layer)
        after, touched = PM.paint(before, ops_json)
        return _commit(filename, layer, frame, before, after, new_layer, {"ops": len(touched), "touched_per_op": touched})
    except ValueError as e:
        return f"Failed to paint: {e}"
