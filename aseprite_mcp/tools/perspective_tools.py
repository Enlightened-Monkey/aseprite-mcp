"""Perspective tools: recognise the camera of a sprite, check its edges against a camera, draw perspective guides;
and, for scenes in true perspective, guides and checks for vanishing points (pixelart/vanishing.py).

The geometry lives in aseprite_mcp.pixelart.perspective (pure numpy); these tools read and write Aseprite layers
or plain images and hand back JSON plus a picture to look at.
"""
import json
import math
import os

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

from .. import mcp
from ..core import pixels
from ..core.commands import missing
from ..core.params import JsonText
from ..pixelart import perspective as PE
from ..pixelart import vanishing as VA
from ..pixelart.camera import Camera
from .pixelart import _ASE_EXT, _load_any, _out_error, _png, _png_path, _save


def _guide_mask(img):
    """Pixels that have exactly a guide colour."""
    return np.any([np.all(img == c, axis=-1) for c in PE.GUIDE_COLORS.values()], axis=0)


def _crop(filename, layer_name, frame_index, region):
    """Cropped pixels, the corner of the crop, and the number of visible guide pixels that were blanked (a composite read only)."""
    img, _ = _load_any(filename, frame_index, layer_name, True)
    blanked = 0
    if not layer_name and filename.lower().endswith(_ASE_EXT) and any(
            shown and not group and "guide" in path.lower() for path, group, shown in pixels.layer_flags(filename)):
        guide = _guide_mask(img)       # a visible guide layer would be read as art: its lines add fake edges
        blanked = int(guide.sum())
        img = np.where(guide[..., None], 0, img).astype(np.uint8)
    x0, y0, x1, y1 = PE.parse_region(region, img.shape)
    return np.ascontiguousarray(img[y0:y1, x0:x1]), x0, y0, blanked


def _warn(res, blanked):
    if blanked:
        res["warning"] = (f"{blanked} pixels in guide colours were left out of the read (a visible guide layer); hide the guide layer "
                          "or pass layer_name for an exact read, as the art under a guide line is missing")


def _json(value, what, default):
    if isinstance(value, (list, dict)) or not str(value).strip():
        return value or default
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} is not valid JSON: {e}") from None


def _reply(res, picture, output_path, source):
    err = _save(picture, output_path, source)
    if err:
        raise ValueError(err)
    if output_path:
        res["picture"] = _png_path(output_path)
    return [json.dumps(res), _png(picture)]


def _write_guides(filename, layer_name, frame_index, canvas, draw):
    """The layer rules of a guide tool: refuse a locked layer, a group or a layer that holds art, create a missing
    one, let `draw(img)` add to it and save. Returns what `draw` returned."""
    target = pixels.resolve_target(filename, layer_name)
    if target["locked"]:
        raise ValueError(f"layer '{layer_name}' is locked; unlock it with set_layer(filename, layer_name, "
                         "locked=false) or pick another layer_name (nothing was written)")
    if target["group"]:
        raise ValueError(f"layer '{layer_name}' is a group; pick another layer_name")
    known = target["path"]
    img = pixels.read_image(filename, frame_index, known) if known else np.zeros_like(canvas)
    if ((img[..., 3] > 0) & ~_guide_mask(img)).any():
        raise ValueError(f"layer '{layer_name}' already holds art; guides go on a layer of their own (default 'guides')")
    was = img.copy()
    res = draw(img)
    pixels.write_image(filename, known or layer_name, frame_index, img, create=not known, expect=was)
    return res


@mcp.tool()
async def recognize_perspective(
    filename: str,
    layer_name: str = "",
    frame_index: int = 1,
    region: JsonText = "",
    output_path: str = "",
):
    """Recognise the camera (elevation and yaw) of a sprite from its long straight edges and flat round things.

    Finds long straight edges (dark lines and borders between tones; arches and other curves are refused),
    groups them into right-receding, left-receding, vertical and horizontal families, and fits the dominant
    slope of each family. Two receding slopes a (right) and b (left) give the camera exactly:
    sin(elevation) = sqrt(a*b), tan(yaw) = sqrt(a/b). Flat round things (coins, rims) are ellipses whose
    height / width is sin(elevation); they cross-check the edges, or give the elevation when one family is
    missing.

    Returns JSON with: camera (elevation, yaw, slopes and "string" to pass to the construction tools, or null),
    confidence (0-1, with its label) and the evidence behind it (per family: edges used with ends, length and
    slope; edges that do not fit; a competing slope cluster), parallel (false when the edges of a family
    converge: then the vanishing point is reported and no camera is forced), the round things found, and an
    overlay picture (cyan right-receding, magenta left-receding, green vertical, yellow horizontal, orange ellipses).
    It says "not enough evidence" (camera null, best_guess shown) instead of guessing.

    Args:
        filename: .aseprite file or image (png, gif, jpg, bmp, webp)
        layer_name: Only this layer (Aseprite files)
        frame_index: Frame, starting at 1
        region: Only this part, "x,y,width,height" (coordinates in the reply stay in full-image pixels)
        output_path: Also save the overlay picture here (png)
    """
    try:
        img, x0, y0, blanked = _crop(filename, layer_name, frame_index, region)
        res = PE.recognize(img)
        _warn(res, blanked)
        edges = res.pop("_edges")
        pic = PE.overlay(img, edges, ellipses=res["ellipses"])
        res = PE.shift_result(res, x0, y0)
        return _reply(res, pic, output_path, filename)
    except ValueError as e:
        return f"Failed to recognise the perspective: {e}"


@mcp.tool()
async def check_perspective(
    filename: str,
    camera: JsonText = "iso",
    layer_name: str = "",
    frame_index: int = 1,
    region: JsonText = "",
    tolerance: float = 3.0,
    output_path: str = "",
):
    """List every long straight edge that belongs to a receding family but misses the camera's slope.

    A receding edge goes up to the right (family right, slope a) or up to the left (family left, slope b) in the
    camera. An edge belongs to a family when it lies within 18 degrees flatter or 12 degrees steeper than that family's slope; the ones that
    miss are listed with their ends, measured and expected slope (rise per px across), and `drift_px`, how far
    the edge strays from the expected direction over its own length. `pass` is true when at least one edge was
    judged and none exceeds the tolerance; when nothing could be judged (empty sprite, wrong camera) it is false
    and `verdict` says why. Curved outlines (arches) are never straight edges, so they are never listed.
    Verticals and horizontals are not judged; receding edges outside those limits are
    not judged either but listed under `outside_window` (a sign of a wrong camera or a badly drawn edge).
    The picture shows misses red, edges that fit in their family colour (cyan, magenta) and receding edges that
    were not judged white.

    A sprite with straight receding edges is not finished while this fails: fix the listed edges (or redraw
    them with the construction tools) and run it again. A sprite with none (front view, animal, round prop)
    always gives `pass` false with the verdict "nothing was judged": there is nothing to fix, so do not add
    edges to get a pass.

    Args:
        filename: .aseprite file or image (png, gif, jpg, bmp, webp)
        camera: "iso" (2:1), "elevation,yaw" (e.g. "30,45") or a JSON object with those keys
        layer_name: Only this layer (Aseprite files)
        frame_index: Frame, starting at 1
        region: Only this part, "x,y,width,height"
        tolerance: Largest allowed drift in px over an edge's length (default 3)
        output_path: Also save the picture here (png)
    """
    try:
        cam = Camera.parse(camera)
        img, x0, y0, blanked = _crop(filename, layer_name, frame_index, region)
        res = PE.check(img, cam, tolerance)
        _warn(res, blanked)
        edges, marked, outside = res.pop("_edges"), res.pop("_marked"), res.pop("_outside")
        pic = PE.overlay(img, edges, marked, outside=outside)
        res["camera"]["string"] = f"{cam.elevation:g},{cam.yaw:g}"
        res = PE.shift_result(res, x0, y0)
        return _reply(res, pic, output_path, filename)
    except (ValueError, KeyError, TypeError) as e:
        return f"Failed to check the perspective: {e}"


@mcp.tool()
async def draw_perspective_guides(
    filename: str,
    camera: JsonText = "iso",
    points: JsonText = "",
    box: JsonText = "",
    ellipses: JsonText = "",
    layer_name: str = "guides",
    frame_index: int = 1,
):
    """Draw thin perspective guides on their own layer: the camera's lines through points, a box cage, ellipses.

    - points: JSON list of [x, y]; through each goes a right-receding line (cyan), a left-receding line
      (magenta) and a vertical (green), across the whole canvas
    - box: JSON {"x", "y", "width", "depth", "height"}: a cage of 12 edges from the box's nearest bottom corner
      (x, y on the canvas); width runs right (X), depth runs left (Y), height up (Z), in sprite px
    - ellipses: JSON list of [x, y, width] (or {"x", "y", "width"}): a level circle seen from the camera, so its
      height is width * sin(elevation); use for rims, coins, the footprint of a round object
    Lines are 1 px with equal runs. Only transparent pixels of the guide layer are written; every other layer is
    left alone, and a layer that already holds art (pixels in other colours) is refused. Hide the layer
    (set_layer_visibility) before export and never merge it into art. recognize_perspective and check_perspective
    leave guide-coloured pixels out of a composite read, and only when a visible layer with "guide" in its name exists
    (keep "guide" in the name); they say so in `warning`. Pass layer_name to read art only.

    Args:
        filename: Aseprite file to modify
        camera: "iso", "elevation,yaw" or a JSON object with those keys
        points, box, ellipses: What to draw (JSON text), at least one
        layer_name: Guide layer (default "guides", created when missing)
        frame_index: Frame, starting at 1
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: draw_perspective_guides writes .aseprite files only"
    try:
        cam = Camera.parse(camera)
        pts, cage, ell = _json(points, "points", []), _json(box, "box", None), _json(ellipses, "ellipses", [])
        if not (pts or cage or ell):
            raise ValueError("give points, box or ellipses")
        if cage and not all(k in cage for k in ("x", "y", "width", "depth", "height")):
            raise ValueError('box needs "x", "y", "width", "depth" and "height"')
        if not os.path.exists(filename):
            raise ValueError(missing(filename))
        canvas = pixels.read_image(filename, frame_index)   # a bad frame_index fails here
        PE.draw_guides(np.zeros_like(canvas), cam, pts, cage, ell)   # a dry run: bad points fail before a layer is created
        res = _write_guides(filename, layer_name, frame_index, canvas,
                            lambda img: PE.draw_guides(img, cam, pts, cage, ell))
    except (ValueError, KeyError, TypeError) as e:
        return f"Failed to draw guides: {e}"
    return json.dumps({**res, "layer": layer_name, "camera": {**cam.to_dict(), "string": f"{cam.elevation:g},{cam.yaw:g}"}})


def _edges_picture(composite, rows, points):
    h, w = composite.shape[:2]
    s = max(1, min(8, 960 // max(w, h)))
    back = PILImage.new("RGBA", (w, h), (58, 58, 64, 255))
    back.alpha_composite(PILImage.fromarray(composite, "RGBA"))
    view = back.resize((w * s, h * s), PILImage.NEAREST)
    draw = ImageDraw.Draw(view)

    def at(x, y):
        return (x + 0.5) * s, (y + 0.5) * s

    for edge, name, row in rows:
        ends = [(edge[0], edge[1]), (edge[2], edge[3])]
        colour = (255, 255, 255, 255) if "not_judged" in row else (255, 40, 40, 255) if row["miss"] else (60, 230, 90, 255)
        if row.get("miss"):    # where the edge should run: from its near end towards the point
            x, y, _ = points[name]
            near = max(ends, key=lambda p: math.hypot(p[0] - x, p[1] - y))
            length = math.dist(*ends) / math.dist(near, (x, y))
            draw.line([at(*near), at(near[0] + (x - near[0]) * length, near[1] + (y - near[1]) * length)],
                      fill=(255, 255, 255, 255), width=1)
        draw.line([at(*ends[0]), at(*ends[1])], fill=colour, width=max(1, s // 2))
    return view


@mcp.tool()
async def vanishing_guides(
    filename: str,
    horizon: float,
    points: JsonText,
    through: JsonText = "",
    edges: JsonText = "",
    tolerance: float = 1.5,
    layer_name: str = "guides",
    frame_index: int = 1,
    output_path: str = "",
):
    """True perspective: draw guides to vanishing points and measure how far edges miss them.

    For illustrations where edges converge. Game art with a parallel camera has no vanishing points: use
    recognize_perspective, check_perspective and draw_perspective_guides for that.

    Draws on their own layer (the layer rules of draw_perspective_guides): the horizon (yellow), a cross on each
    vanishing point that is on the canvas, and from each point a line through every `through` point to the canvas
    edge. Only transparent pixels of that layer are written and earlier guides stay. Hide it before export.

    Returns JSON: `pass` (true when at least one edge was judged and none misses), `misses` with `miss_px` (how
    far the end nearer the point lies from the line that runs from the other end to the point) and `miss_deg`,
    `not_judged` (zero length), `warnings` (a level vanishing point off the horizon), and a picture: edges green
    or red, white = where a red edge should run.

    Limits: you give the edges as numbers, the tool does not find them in the art; a very short edge can point
    far off and still be within the pixel tolerance, so read `miss_deg` too.

    Args:
        filename: Aseprite file to modify
        horizon: y of the horizon (eye level), may be off the canvas
        points: JSON object of named vanishing points, {"main": [x, y]}; they may lie off the canvas. A point for
            sloped or falling edges: {"at": [x, y], "level": false}
        through: JSON list of [x, y]: guide lines through these points
        edges: JSON list of {"edge": [x1, y1, x2, y2], "to": "<point name>"} to judge ("to" may be left out when
            there is one point)
        tolerance: Largest allowed miss in px (default 1.5)
        layer_name: Guide layer (default "guides", created when missing)
        frame_index: Frame, starting at 1
        output_path: Also save the picture here (png)
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: vanishing_guides writes .aseprite files only"
    try:
        if not -VA.MAX_NUMBER <= horizon <= VA.MAX_NUMBER:
            raise ValueError(f"horizon must be a canvas y, got {horizon}")
        vps = VA.parse_points(_json(points, "points", {}))
        starts = VA.parse_through(_json(through, "through", []))
        judged = VA.parse_edges(_json(edges, "edges", []), vps)
        res = VA.judge(judged, vps, tolerance)
        err = _out_error(output_path, filename)
        if err:
            return err
        if not os.path.exists(filename):
            raise ValueError(missing(filename))
        canvas = pixels.read_image(filename, frame_index)   # a bad frame_index fails here
        drawn = _write_guides(filename, layer_name, frame_index, canvas,
                              lambda img: VA.draw_guides(img, horizon, vps, starts))
        warnings = VA.horizon_warnings(vps, horizon)
        if not 0 <= VA.row_of(horizon) < canvas.shape[0]:
            warnings.append("the horizon is off the canvas and was not drawn")
        res.update(layer=layer_name, pixels=drawn, warnings=warnings)
        rows = [(e, name, VA.judge_edge(e, vps[name], tolerance)) for e, name in judged]
        picture = _edges_picture(pixels.read_image(filename, frame_index), rows, vps)
        return _reply(res, picture, output_path, filename)
    except (ValueError, KeyError, TypeError) as e:
        return f"Failed to draw vanishing guides: {e}"
