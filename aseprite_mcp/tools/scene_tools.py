"""A figure in a scene: shade its silhouette as round forms, and check that its feet rest on the ground.

The algorithms live in aseprite_mcp.pixelart.volumes and .grounding (pure numpy); these tools read the layers,
run them and hand back JSON plus a picture to look at. shade_volumes writes one new layer, check_grounding nothing.
"""
import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

from .. import mcp
from ..core import pixels
from ..core.colors import parse_hex_color
from ..core.params import JsonText, ListText
from ..pixelart import composition as CO
from ..pixelart import grounding as GR
from ..pixelart import volumes as VO
from .composition_tools import _json, _names, _reply
from .pixelart import _ASE_EXT, _out_error

VERDICT_COLORS = dict(zip(GR.VERDICTS, ((60, 220, 90, 255), (255, 170, 30, 255), (255, 50, 60, 255))))


def _view(img: np.ndarray, box: tuple[int, int, int, int]) -> tuple[PILImage.Image, int]:
    """box (x0, y0, x1, y1) of img on grey, enlarged by a whole number."""
    x0, y0, x1, y1 = box
    part = img[y0:y1, x0:x1]
    scale = max(1, min(8, 640 // max(part.shape[:2])))
    back = PILImage.new("RGBA", (part.shape[1], part.shape[0]), (58, 58, 64, 255))
    back.alpha_composite(PILImage.fromarray(np.ascontiguousarray(part), "RGBA"))
    return back.resize((back.width * scale, back.height * scale), PILImage.NEAREST), scale


def _around(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0, 0, mask.shape[1], mask.shape[0]
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(mask.shape[1], int(xs.max()) + 1 + pad), min(mask.shape[0], int(ys.max()) + 1 + pad))


# ------------------------------------------------------------ shade_volumes

def _ramp(text: str) -> list[tuple[int, int, int]]:
    items = [t.strip(" \"'") for t in str(text).strip("[] ").split(",") if t.strip(" \"'")]
    colours = [parse_hex_color(t) for t in items]
    if not 3 <= len(colours) <= 12 or None in colours:
        raise ValueError(f"ramp must be 3-12 hex colours from dark to light, got '{text}'")
    if any(c[3] != 255 for c in colours):
        raise ValueError("ramp colours must be opaque (#rrggbb)")
    return [c[:3] for c in colours]


def _light(text: str) -> list[float]:
    try:
        values = [float(v) for v in str(text).strip("[] ").split(",")]
    except ValueError:
        values = []
    if len(values) != 3:
        raise ValueError(f"light must be 'x,y,z' (x right, y down, z to the viewer), got '{text}'")
    return values


@mcp.tool()
async def shade_volumes(
    filename: str,
    layer_name: str,
    forms: JsonText,
    ramp: ListText,
    light: ListText = "-1,-1,1",
    creases: JsonText = "",
    occluders: JsonText = "",
    tones: int = 0,
    output_layer: str = "shaded",
    frame_index: int = 1,
    output_path: str = "",
):
    """Shade a flat silhouette as round forms under one light, on a NEW layer of flat tones.

    Describe the body with a few overlapping forms; the tool lights them, joins them smoothly and cuts the result
    into a few tones of your ramp in uneven steps: the middle tone is widest, the shadow side wider than the light
    side, the darkest and lightest are small accents. The source layer is only read: its non-transparent pixels are the
    silhouette, and the new layer (directly above it) has exactly that alpha. No dithering.

    Forms (JSON list, canvas px, [0, 0] = top-left corner of the canvas):
    - {"kind": "ellipsoid", "center": [x, y], "radii": [rx, ry], "turn": 0 (degrees clockwise), "depth": how far it
      bulges to the viewer (default the smaller radius), "lift": 0 (moves it towards the viewer)}
    - {"kind": "capsule", "from": [x, y], "to": [x, y], "radii": [r_from, r_to], "lift": 0}
    Both take "separate": true for a part that sits in front with a crisp border (a leg in front of a belly);
    separate parts lie over the others in list order. Silhouette pixels that no form covers take the tone of the
    side of the nearest form and are counted in `uncovered_px`.

    Returns JSON (the new layer, the share of each tone, `warnings` when the figure looks bruised or flat) and a
    picture: source and result enlarged.

    Limits: forms are smooth, so feathers, folds and texture are yours to add; only creases and occluders cast
    lines and shade, forms do not shade each other except across a separate part; one frame per call; art
    outside the canvas is not shaded.

    Args:
        filename: Aseprite file
        layer_name: Layer holding the silhouette
        forms: JSON list of forms (above)
        ramp: 3-12 hex colours from dark to light
        light: Direction TOWARDS the light, "x,y,z": x right, y down, z to the viewer. "1,0,1" is from the right
            and half from the front; a negative z lights from behind
        creases: JSON list of {"points": [[x, y], ...], "width": 1, "strength": 1}: a dark line, `strength` tones
            darker than what is on both sides of it
        occluders: Layer or group name, or a JSON list, that casts a short soft shade on the figure
        tones: How many tones of the ramp to use, spread over it (0 = the whole ramp, up to 7). About 5 reads calm; 3-4 under about 48 px
        output_layer: Name of the new layer; an existing one is never overwritten
        frame_index: Frame, starting at 1
        output_path: Also save the picture here (png)
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: shade_volumes writes .aseprite files only"
    try:
        shapes = VO.parse_forms(_json(forms, "forms"))
        lines = VO.parse_creases(_json(creases, "creases")) if creases.strip() else []
        colours, direction = _ramp(ramp), _light(light)
        count = tones or min(len(colours), 7)
        if not 2 <= count <= len(colours):
            raise ValueError(f"tones must be 2-{len(colours)} (the length of the ramp), or 0; got {tones}")
        names = [str(n) for n in _names(occluders, "occluders")]
        if not output_layer.strip():
            raise ValueError("output_layer needs a name")
        pixels.check_layer_name(output_layer)
        err = _out_error(output_path, filename)
        if err:
            return err

        scene = pixels.read_scene(filename, frame_index, (layer_name, *names))
        ref = scene["refs"][layer_name]
        if ref["group"]:
            raise ValueError(f"layer '{layer_name}' is a group; give the layer that holds the silhouette")
        ipath = ref["ipath"]
        source = pixels.read_image(filename, frame_index, ipath)
        mask = source[..., 3] > 0
        if not mask.any():
            raise ValueError(f"layer '{layer_name}' is empty in frame {frame_index}")
        block = np.zeros_like(mask)
        for name in names:
            other = scene["refs"][name]["ipath"]
            if ipath == other or ipath.startswith(other + "/"):
                raise ValueError(f"occluder '{name}' is the shaded layer itself or holds it")
            block |= scene["refs"][name]["img"][..., 3] > 0
        if "/" in ipath and pixels.resolve_target(filename, ipath.rpartition("/")[0])["locked"]:
            raise ValueError(f"layer '{layer_name}' is in a locked group, so no layer can be added next to it; "
                             "unlock the group with set_layer (nothing was written)")

        tone, info = VO.shade(mask, shapes, direction, count, lines, block)
        picked = np.array(colours)[np.round(np.linspace(0, len(colours) - 1, count)).astype(int)]
        out = np.zeros_like(source)
        out[mask, :3] = picked[tone[mask]]
        out[..., 3] = source[..., 3]
        written = pixels.write_image(filename, output_layer, frame_index, out, create=True, exclusive=True, above=ipath)

        share = VO.shares(tone, count)
        warnings = VO.warnings_for(share)
        if info["creases_in_darkest_px"]:
            warnings.append(f"{info['creases_in_darkest_px']} crease px run through the darkest tone and cannot show there")
        dark_first = [sum(w * v for w, v in zip((0.299, 0.587, 0.114), c)) for c in colours]
        if dark_first != sorted(dark_first):
            warnings.append("the ramp is not ordered from dark to light")
        res = {"layer": output_layer, "path": written["path"], "note": pixels.result_note(written["path"]),
               "pixels": int(mask.sum()), "uncovered_px": info["uncovered_px"],
               "tones": [{"color": "#%02x%02x%02x" % tuple(c), "share": s} for c, s in zip(picked, share)],
               "warnings": warnings}
        box = _around(mask, 4)
        picture = CO.sheet([[("source", _view(source, box)[0]), ("shaded", _view(out, box)[0])]])
        return _reply(res, picture, output_path, filename)
    except (ValueError, OSError) as e:
        return f"Failed to shade: {e}"


# ------------------------------------------------------------ check_grounding

def _boxes(text: str) -> list[list[int]] | None:
    if not text.strip():
        return None
    def whole(values):    # type(), so that true and false are no numbers; the bound keeps sums small
        return all(type(v) is int and abs(v) <= VO.MAX_NUMBER for v in values)

    value = _json(text, "feet")
    if isinstance(value, list) and len(value) == 4 and whole(value):
        value = [value]
    if not (isinstance(value, list) and value and all(
            isinstance(b, list) and len(b) == 4 and whole(b) and b[2] > 0 and b[3] > 0 for b in value)):
        raise ValueError("feet must be a JSON list of [x, y, width, height] boxes in whole canvas pixels")
    return value


def _leaves(scene: dict, name: str) -> list[dict]:
    """The pixel layers a name stands for: itself, or what a group shows of its children."""
    top = scene["refs"][name]["ipath"]
    shut = [g["ipath"] + "/" for g in scene["groups"] if not g["visible"] and g["ipath"].startswith(top + "/")]
    return [l for l in scene["layers"] if l["ipath"] == top
            or (l["ipath"].startswith(top + "/") and l["visible"] and not any(l["ipath"].startswith(s) for s in shut))]


def _mask(layers: list[dict], w: int, h: int) -> np.ndarray:
    """Pixels at least half opaque in any of the layers (the cel's own alpha; layer opacity plays no part)."""
    out = np.zeros((h, w), bool)
    for l in layers:
        if l["img"] is None:
            continue
        xs, ys = CO.art_pixels(l)
        solid = (l["img"][ys - l["y"], xs - l["x"], 3] >= 128) & (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
        out[ys[solid], xs[solid]] = True
    return out


def _grounding_picture(composite: np.ndarray, figure: np.ndarray, res: dict, feet: list) -> PILImage.Image:
    view, s = _view(composite, _around(figure, 16))
    x0, y0, _, _ = _around(figure, 16)
    draw = ImageDraw.Draw(view)

    def cell(x, y, fill=None, outline=None):
        px, py = (x - x0) * s, (y - y0) * s
        draw.rectangle([px, py, px + s - 1, py + s - 1], fill=fill, outline=outline)

    for foot, entry in zip(feet, res["feet"]):
        for x, y in zip(foot["xs"], foot["ys"]):
            cell(int(x), int(y), fill=VERDICT_COLORS[entry["verdict"]])
            if entry.get("move"):     # where the sole would go
                cell(int(x) + entry["move"][0], int(y) + entry["move"][1], outline=(255, 255, 255, 255))
    return CO.sheet([[("soles: green stands, orange over the edge, red in the air; white = move here", view)]])


@mcp.tool()
async def check_grounding(
    filename: str,
    figure: JsonText,
    ground: JsonText,
    feet: JsonText = "",
    search: int = 16,
    frame_index: int = 1,
    output_path: str = "",
):
    """Does a figure stand on the ground? Looks at what is UNDER each foot in the ground layers. Nothing is modified.

    The ground layers are read alone, so ground that the figure hides still counts and the figure never counts as
    its own ground. Pixels at least half opaque count. Without `feet` the feet are the low points of the figure's
    outline within its lowest quarter.

    Returns JSON and a picture (soles coloured by verdict, the proposed move in white):
    - pass: true only when every judged foot stands; false with a `verdict` when there are no feet or no ground
    - feet: `at` [x, y] of the middle of the sole, `span`, `width` in px, `support` (share of the sole with ground
      under it), verdict `stands` (80 % or more), `partly over the edge` or `in the air`, and for a failing foot
      `move` [dx, dy]: the smallest move within `search` that makes it stand (null = none found)
    - shared_move: one [dx, dy] for the whole figure that makes every foot stand, or null

    Limits: it cannot tell that a foot is sunk into the ground (a floor seen from above reaches behind the feet),
    nor whether a foot is at the right depth on such a floor; a tail or a hand hanging as low as the feet is read
    as a foot (pass `feet`); the move is for the sole and does not check that the rest of the figure fits there.

    Args:
        filename: Aseprite file
        figure: Layer or group of the figure, or a JSON list of them
        ground: Layer or group that can be stood on, or a JSON list of them
        feet: JSON list of [x, y, width, height] boxes around the feet, instead of finding them
        search: Largest move to try in each direction, in px (0-64)
        frame_index: Frame, starting at 1
        output_path: Also save the picture here (png)
    """
    if not filename.lower().endswith(_ASE_EXT):
        return "Invalid file: check_grounding needs the layers of an .aseprite file"
    try:
        figures = [str(n) for n in _names(figure, "figure")]
        grounds = [str(n) for n in _names(ground, "ground")]
        if not figures or not grounds:
            raise ValueError("give the figure layers and the ground layers")
        boxes = _boxes(feet)
        if not 0 <= search <= GR.MAX_SEARCH:
            raise ValueError(f"search must be 0-{GR.MAX_SEARCH} px, got {search}")
        scene = pixels.read_scene(filename, frame_index, tuple(figures + grounds))
        w, h = scene["w"], scene["h"]
        mine = [l for n in figures for l in _leaves(scene, n)]
        under = [l for n in grounds for l in _leaves(scene, n) if all(l is not m for m in mine)]
        mask = _mask(mine, w, h)
        res = GR.judge(mask, _mask(under, w, h), boxes, search)
        found = res.pop("_feet")
        return _reply(res, _grounding_picture(scene["composite"], mask, res, found), output_path, filename)
    except (ValueError, OSError) as e:
        return f"Failed to check grounding: {e}"
