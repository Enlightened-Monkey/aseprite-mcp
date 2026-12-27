"""Solid tools: block out round solids (cylinder, frustum, cup, disc, sphere) in a camera and draw on their faces.

The geometry lives in aseprite_mcp.pixelart.solids (pure numpy); these tools read and write Aseprite
layers and hand back JSON plus a picture the agent can look at.
"""
import json

import numpy as np
from PIL import Image as PILImage

from .. import mcp
from ..core import pixels
from ..core.params import JsonText
from ..pixelart import solids as SO
from ..pixelart.camera import Camera
from .pixelart import _ASE_EXT, _out_error, _png, _save


def _json(text, what):
    if isinstance(text, (list, dict)):
        return text
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"{what} is not valid JSON: {e}") from None


def _origin(text):
    if not str(text).strip():
        return None
    try:
        x, y = (int(float(v)) for v in str(text).strip("[] ").split(","))
    except ValueError:
        raise ValueError(f"origin must be 'x,y' in pixels, got '{text}'") from None
    return x, y


def _same_art(a, b):
    ma, mb = a[..., 3] > 0, b[..., 3] > 0
    return np.array_equal(ma, mb) and np.array_equal(a[ma], b[mb])


def _target(filename, name, what):
    """The layer a write to `name` hits (pixels.resolve_target); refused when it is a group or locked."""
    target = pixels.resolve_target(filename, name)
    if target["group"]:
        raise ValueError(f"layer '{name}' is a group; pick another {what}")
    if target["locked"]:
        raise ValueError(f"layer '{name}' is locked; unlock it with set_layer(filename, layer_name, locked=false) "
                         f"or pick another {what} (nothing was written)")
    return target


def _check_targets(filename, frame_index, names, images, replace):
    """Before the first write: no target may be a group, locked or hold art this call would not draw again.
    Returns the hidden targets and, per target, (layer to write, create it, what the write must still find
    there: None with replace)."""
    targets = [_target(filename, n, "layer_prefix") for n in names]
    writes = []
    for n, t, im in zip(names, targets, images):
        expect = None
        if not replace:
            expect = np.zeros_like(im)   # a new layer: if the write finds art there after all, it refuses
            if t["path"]:
                expect = pixels.read_image(filename, frame_index, t["path"])
                if (expect[..., 3] > 0).any() and not _same_art(expect, im):
                    raise ValueError(f"layer '{n}' already holds other pixels (carving or detail?); nothing was written. "
                                     "Pass replace=true to redraw it, or another layer_prefix")
        writes.append((t["path"] or n, not t["path"], expect))
    return [n for n, t in zip(names, targets) if not t["shown"]], writes


def _camera(text):
    try:
        return Camera.parse(text)
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"camera '{text}' is not understood ({e}); use 'iso', 'elevation,yaw' or a JSON object") from None


def _cam_info(cam):
    return {**cam.to_dict(), "string": f"{cam.elevation:g},{cam.yaw:g}"}


def _composite(images, solids, cam):
    out = np.zeros_like(images[0])
    for i in np.argsort([float(s.pos @ SO.basis(cam)[2]) for s in solids]):   # far first; ownership is per pixel anyway
        m = images[i][..., 3] > 0
        out[m] = images[i][m]
    return out


def _preview(rgba, scale=None):
    h, w = rgba.shape[:2]
    scale = scale or max(1, min(8, 640 // max(w, h)))
    bg = np.full((h, w, 4), (58, 58, 64, 255), np.uint8)
    m = rgba[..., 3] > 0
    bg[m] = rgba[m]
    return PILImage.fromarray(bg).resize((w * scale, h * scale), PILImage.NEAREST)


@mcp.tool()
async def block_out(
    filename: str,
    camera: JsonText = "iso",
    solids: JsonText = "",
    layer_prefix: str = "solid_",
    light: str = "top-left",
    outline: bool = False,
    outline_color: str = "",
    origin: JsonText = "",
    frame_index: int = 1,
    output_path: str = "",
    replace: bool = False,
):
    """Draw round solids (cylinder, frustum, cup, disc, sphere) as they look in a camera: the sculpture step before any detail.

    Upright solids only (coins, jars, cups, balls). Boxes, chests and solids lying on their side are not drawn here:
    for a box use draw_perspective_guides, draw along the guides (draw_iso_box / draw_oblique_box), then check_perspective.

    Each solid goes on its own layer (layer_prefix + name). A layer of that name that already holds other pixels
    is refused before anything is written (so colours are chosen here, before carving or detail); replace=true
    redraws it, and an identical re-run is always fine. Hidden parts are
    hidden by depth, also between solids. Faces get flat tones from their normal and
    the light; curved surfaces get a few clean bands that run along the axis (no
    gradients). Radii snap to half pixels and heights to whole pixels, and the ellipses and
    the wall are drawn from clean pixel lines. The snapped numbers come back in each solid's JSON.
    With outline, a 1-px dark line is drawn outside the nearer solid (also where two solids overlap);
    where solids touch it can still come out uneven (see Known limits in the construction guide).
    The pixel check is weak on curves: look at the outer curves by eye.

    solids is a JSON list of objects: kind, name, pos [x, y, z] (world px, default
    0; the base centre of cylinders, frustums, cups and discs, the centre of spheres),
    color (hex),
    colors ({"face": hex}: the MID tone of that face's 5-step ramp, so the light still
    shifts it: a shadowed face comes out darker than the hex you gave, so pick it lighter) and per kind:
    - cylinder: radius, height. disc (coin): radius, thickness.
      frustum: radius, radius_top, height. cup: frustum plus wall (open top)
    - sphere: radius
    A cup needs wall > 0. Faces (the names `colors` takes): cylinder, frustum, disc: side, top, bottom;
    cup: also inner and floor (its top is the rim ring); sphere: surface. A colors key that is no face is refused.
    Any other kind is refused with an error that lists the kinds; an axis other than "z" is refused too.

    Args:
        filename: Aseprite file to modify (its canvas size is used)
        camera: 'iso', 'elevation,yaw' (e.g. '30,45') or the camera string
            recognize_perspective returned
        solids: JSON list described above
        layer_prefix: Layer names are layer_prefix + solid name ("G/" puts them in the group G)
        light: top-left (default), top-right, top, left or right
        outline: Draw the 1-px outline
        outline_color: Hex colour of the outline (default: a dark tint of the first solid)
        origin: 'x,y' pixel where world (0, 0, 0) lands (default: centres all solids)
        frame_index: Frame, starting at 1
        output_path: Optional PNG path for an enlarged picture
        replace: Redraw layers that already hold other pixels (their art is lost)

    Returns:
        JSON with the camera, the origin (pass it to draw_on_face), every solid as
        snapped JSON, and every named face (e.g. barrel.side, barrel.top) with
        its pixel box [x, y, w, h], the screen corners of its (u, v) rectangle and its size in
        world px; and an enlarged picture.
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: block_out writes .aseprite files only"
    try:
        err = _out_error(output_path, filename)
        if err:
            return err
        cam = _camera(camera)
        base = pixels.read_image(filename, frame_index)
        shape = base.shape[:2]
        sol = SO.parse_solids(_json(solids, "solids"), cam)
        org = _origin(origin) or SO.auto_origin(sol, shape)
        res = SO.render(cam, sol, shape, org, light, outline, outline_color or None)
        names = [layer_prefix + s.name for s in sol]
        hidden, writes = _check_targets(filename, frame_index, names, res["images"], replace)
        for im, (layer, create, was) in zip(res["images"], writes):
            pixels.write_image(filename, layer, frame_index, im, create=create, expect=was)
        comp = _composite(res["images"], sol, cam)
        picture = _preview(comp)
        err = _save(picture, output_path, filename)
        if err:
            return err
    except ValueError as e:
        return f"Failed to block out: {e}"
    out = {"camera": _cam_info(cam), "drawn_with": _cam_info(sol[0].cam), "origin": list(org), "canvas": [shape[1], shape[0]], "layers": names,
           "solids": [s.to_json() for s in sol], "faces": SO.face_report(sol, res, org),
           "pixels": int((comp[..., 3] > 0).sum()),
           "note": "face coordinates: u runs to the screen right on vertical faces, v up; see draw_on_face"}
    if hidden:
        out["warning"] = f"hidden layers were written, so the preview of the file does not show them: {', '.join(hidden)}"
    return [json.dumps(out), _png(picture)]


@mcp.tool()
async def draw_on_face(
    filename: str,
    camera: JsonText = "iso",
    solid: JsonText = "",
    face: str = "side",
    marks: JsonText = "",
    layer_name: str = "marks",
    origin: JsonText = "",
    occluders: JsonText = "",
    outline: bool = False,
    frame_index: int = 1,
    output_path: str = "",
    replace: bool = False,
):
    """Draw lines, rectangles, strip rows (staves, bands), points and ellipses given in a face's own coordinates, on a round solid.

    Bands and staves follow the side exactly because every mark is placed on the
    surface and projected through the camera. Marks are clipped to the visible part
    of the face (and to whatever occluders hide). Curves are traced and have no
    doubled corner pixels. New marks are added to the layer's existing pixels; marks that would cover pixels
    of another colour are refused (the message counts them) unless replace=true.

    Face coordinates (u, v), in world px: on a round side u is the arc length from the
    left silhouette (0 .. pi * radius) and v the height; on a top (or floor) u = local x,
    v = local y, from the centre. block_out reports each face's size, so you can place
    marks in fractions of it. Marks on the far side of a curved face are not drawn.
    Not for spheres.

    marks is a JSON list of objects, each with color (hex):
    - {"type": "line", "from": [u, v], "to": [u, v]}
    - {"type": "rect", "box": [u0, v0, u1, v1], "fill": false}
    - {"type": "ellipse", "center": [u, v], "radius": [ru, rv], "fill": false}
    - {"type": "point", "at": [u, v]}
    - {"type": "planks", "n": 4, "dir": "u", "range": [from, to], "fills": [hex, ...]}
      n strips side by side: dir "u" = strips run along u (separator lines at constant
      v), "v" = strips run up (separators at constant u). color = separator colour;
      fills = fill colours used in turn; range limits the stack (default: whole face)

    Args:
        filename: Aseprite file to modify
        camera: Same camera as block_out
        solid: One solid as the JSON block_out returned for it (snapped sizes)
        face: side, top, or floor (cup). inner has no (u, v) and bottom is never seen, so marks on them are refused
        marks: JSON list described above
        layer_name: Layer to draw on (created when missing)
        origin: 'x,y' the origin block_out returned (default: guessed from this solid alone)
        occluders: Optional JSON list of solids in front that hide part of the face
        outline: Set it when block_out drew an outline: the line around an occluder stays free of marks
        frame_index: Frame, starting at 1
        output_path: Optional PNG path for an enlarged picture of the marks over the sprite
        replace: Draw over pixels the layer already has (they are lost where a mark lands)
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: draw_on_face writes .aseprite files only"
    try:
        err = _out_error(output_path, filename)
        if err:
            return err
        cam = _camera(camera)
        base = pixels.read_image(filename, frame_index)
        shape = base.shape[:2]
        spec = _json(solid, "solid")
        if isinstance(spec, list) and len(spec) == 1:
            spec = spec[0]
        if not isinstance(spec, dict):
            raise ValueError("solid must be one JSON object")
        occ = _json(occluders, "occluders") if str(occluders).strip() else []
        if not isinstance(occ, list):
            raise ValueError("occluders must be a JSON list of solids")
        org = _origin(origin)
        guessed = org is None
        if guessed:
            org = SO.auto_origin(SO.parse_solids([spec] + occ, cam), shape)
        mk = _json(marks, "marks")
        if not isinstance(mk, list) or not mk:
            raise ValueError("marks must be a non-empty JSON list")
        layer, info = SO.marks_on_face(cam, spec, face, mk, shape, org, occ, outline)
        if not info["pixels"]:
            raise ValueError(f"no mark landed on the visible part of face '{face}' ({info['visible_pixels']} visible px); "
                             "check the face name, the origin and the (u, v) numbers")
        target = _target(filename, layer_name, "layer_name")
        hidden = not target["shown"]
        expect = np.zeros_like(layer)   # a new layer: if the write finds art there after all, it refuses
        if target["path"]:
            expect = pixels.read_image(filename, frame_index, target["path"])
            covered = int(((layer[..., 3] > 0) & (expect[..., 3] > 0) & (layer != expect).any(-1)).sum())
            if covered and not replace:
                raise ValueError(f"the marks would cover {covered} pixels already on layer '{layer_name}'; nothing was "
                                 "written. Pass replace=true to draw over them, or another layer_name")
            layer = np.where((layer[..., 3] > 0)[..., None], layer, expect)
        pixels.write_image(filename, target["path"] or layer_name, frame_index, layer, create=not target["path"],
                           expect=expect)
        shown = pixels.read_image(filename, frame_index)
        picture = _preview(shown)
        err = _save(picture, output_path, filename)
        if err:
            return err
    except ValueError as e:
        return f"Failed to draw on face: {e}"
    info.update(face=face, origin=list(org), layer=layer_name)
    if hidden:
        info["warning"] = f"layer '{layer_name}' is hidden, so these marks are not shown"
    if guessed:
        info["origin_guessed"] = "origin came from this solid alone; pass block_out's origin when the sprite holds several solids"
    return [json.dumps(info), _png(picture)]
