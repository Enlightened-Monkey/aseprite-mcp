"""Whole-picture tools: grey value study, subject placement and contrast, screen crops, before/after comparison.

The algorithms live in aseprite_mcp.pixelart.composition (pure numpy); these tools only READ sprites and images,
run them, and hand back JSON plus a picture to look at. The only file they write is the PNG at output_path.
"""
import json
import os
import re
import struct

import numpy as np
from PIL import Image as PILImage

from .. import mcp
from ..core import lockguard
from ..core import pixels
from ..core.commands import missing
from ..core.params import JsonText
from ..pixelart import composition as CO
from .pixelart import _ASE_EXT, _load_any, _png, _png_path, _save

MAX_REFERENCES, MAX_SCREENS = 12, 12
STUDY_SIDE = 1280   # larger references are reduced (area average) before the value study


def _json(text: str, what: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} is not valid JSON: {e}") from None


def _names(text: str, what: str) -> list:
    """A JSON list, or a single name."""
    text = (text or "").strip()
    if not text:
        return []
    value = _json(text, what) if text[0] in "[{" else [text]
    return value if isinstance(value, list) else [value]


def _ints(text: str, what: str, form: str) -> list[int]:
    try:
        values = [int(v) for v in str(text).strip("[] ").replace(" ", "").split(",")]
    except ValueError:
        values = []
    if len(values) != len(form.split(",")):
        raise ValueError(f"{what} must be '{form}' in pixels, got '{text}'")
    return values


def _box(text: str, what: str, w: int, h: int, inside: bool = True) -> tuple[int, int, int, int]:
    """'x,y,w,h' in canvas pixels. inside: the box must lie on the canvas; else it only has to touch it."""
    x, y, bw, bh = _ints(text, what, "x,y,w,h")
    if bw <= 0 or bh <= 0:
        raise ValueError(f"{what} '{text}' has a bad size: width and height must be positive")
    if x >= w or y >= h or x + bw <= 0 or y + bh <= 0:
        raise ValueError(f"{what} '{text}' is outside the {w}x{h} canvas")
    if inside and (x < 0 or y < 0 or x + bw > w or y + bh > h):
        raise ValueError(f"{what} '{text}' reaches outside the {w}x{h} canvas")
    return x, y, bw, bh


def _size(text, what: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", str(text))
    if not m or not all(0 < int(v) <= 8192 for v in m.groups()):
        raise ValueError(f"{what} must be 'WxH' with sides of 1-8192 px, got '{text}'")
    return int(m[1]), int(m[2])


def _flat_scene(img: np.ndarray) -> dict:
    layer = {"path": "(image)", "names": ("(image)",), "ipath": "#1", "visible": True, "shown": True, "opacity": 255,
             "cel_opacity": 255, "group_alpha": 1.0, "blend": 0, "z": 0, "normal_blend": True, "x": 0, "y": 0, "img": img}
    return {"w": img.shape[1], "h": img.shape[0], "frames": 1, "composite": img, "layers": [layer], "groups": [], "refs": {}}


def _scene(filename: str, frame_index: int, refs: tuple = ()) -> dict:
    """The layered frame of an .aseprite file, or an image as one layer. Its background is never removed."""
    if filename.lower().endswith(_ASE_EXT):
        return pixels.read_scene(filename, frame_index, refs)
    if refs:
        raise ValueError(f"{filename} is a flat image and has no layers ('{refs[0]}'); use subject_box")
    return _flat_scene(_load_any(filename, frame_index, "", False)[0])


def _layer_image(scene: dict, ref: str, frame_index: int) -> np.ndarray:
    img = scene["refs"][ref]["img"]
    if not img[..., 3].any():
        raise ValueError(f"Layer '{ref}' is empty in frame {frame_index}")
    return img


def _members(layers: list[dict], ipath: str) -> list[dict]:
    return [l for l in layers if l["ipath"] == ipath or l["ipath"].startswith(ipath + "/")]


def _reply(res: dict, picture, output_path: str, *sources: str):
    err = _save(picture, output_path, *sources)
    if err:
        raise ValueError(err)
    if output_path:
        res["picture"] = _png_path(output_path)
    return [json.dumps(res), _png(picture)]


# ------------------------------------------------------------ value_study

@mcp.tool()
async def value_study(
    filename: str,
    layer_name: str = "",
    frame_index: int = 1,
    region: JsonText = "",
    tones: int = 4,
    references: JsonText = "",
    output_path: str = "",
):
    """Study a picture in greys: how many big light and dark masses it has, how far apart and how big they are.

    Nothing is modified. Pass finished pictures with the same problem as `references` to compare against.

    Returns JSON and a picture (one row per image: colour, grey, grouped tones). Per image: `tones` (dark to
    light: CIE L* of the group, `share` of the visible area, `biggest_mass` = the largest connected patch of
    that tone with its box and share), `span` = L* of the lightest group minus the darkest, and `broken_up` =
    share of the area in small islands. An island is a connected same-tone patch smaller than
    `small_island_px`: 0.1 % of the image's visible area, at least 4 px. Transparent pixels are left out.
    Each pixel joins the tone group nearest to its lightness blurred by about 1 px per 1000 px of diagonal;
    references over 1280 px are reduced first.

    Args:
        filename: .aseprite file or image (png, gif, jpg, bmp, webp)
        layer_name: Only this layer or group (Aseprite files)
        frame_index: Frame, starting at 1
        region: Study only "x,y,width,height" of the picture (not of the references)
        tones: Number of tone groups, 2-6
        references: JSON list of up to 12 image or sprite paths to study the same way (frame 1)
        output_path: Optional PNG path for the picture
    """
    try:
        if not 2 <= tones <= 6:
            raise ValueError(f"tones must be 2-6, got {tones}")
        others = _names(references, "references")
        if len(others) > MAX_REFERENCES or not all(isinstance(r, str) and r for r in others):
            raise ValueError(f"references must be a JSON list of at most {MAX_REFERENCES} file paths")
        if layer_name:
            img = _layer_image(_scene(filename, frame_index, (layer_name,)), layer_name, frame_index)
        else:
            img = _load_any(filename, frame_index, "", False)[0]
        x = y = 0
        if region.strip():
            x, y, w, h = _box(region, "region", img.shape[1], img.shape[0])
            img = img[y:y + h, x:x + w]
        entries, rows = [], []
        for i, path in enumerate([filename] + others):
            entry = {"name": os.path.basename(path), "role": "reference" if i else "picture"}
            art = img
            if i:
                art = _load_any(path, 1, "", False)[0]
                if max(art.shape[:2]) > STUDY_SIDE:
                    s = STUDY_SIDE / max(art.shape[:2])
                    small = PILImage.fromarray(art, "RGBA").resize(
                        (max(1, round(art.shape[1] * s)), max(1, round(art.shape[0] * s))), PILImage.BOX)
                    entry["reduced_from"] = [art.shape[1], art.shape[0]]
                    art = np.array(small)
            stats, grey, toned = CO.value_stats(art, tones)
            if not i:
                for t in stats["tones"]:
                    t["biggest_mass"]["box"][0] += x
                    t["biggest_mass"]["box"][1] += y
            if len(stats["tones"]) < tones:
                entry["note"] = f"only {len(stats['tones'])} distinct tone group(s) exist"
            entries.append({**entry, **stats})
            name = entry["name"] if len(entry["name"]) <= 40 else entry["name"][:37] + "..."
            rows.append([(f"{i + 1}. {name}", CO.fit(art)), ("grey", CO.fit(grey)),
                         (f"{len(stats['tones'])} tones, span {stats['span']} L*", CO.fit(toned))])
        res = {"images": entries, "columns": "colour, grey, grouped tones"}
        if region.strip():
            res["region"] = [x, y, img.shape[1], img.shape[0]]
        return _reply(res, CO.sheet(rows), output_path, filename, *others)
    except (ValueError, OSError) as e:
        return f"Failed to study values: {e}"


# ------------------------------------------------------------ check_composition

def _overlay_boxes(text: str) -> list[dict]:
    out = []
    for n, o in enumerate(_names(text, "overlays"), 1):
        try:
            box = [int(o[k]) for k in ("x", "y", "w", "h")]
        except (KeyError, TypeError, ValueError):
            raise ValueError('overlays must be a JSON list of {"name", "x", "y", "w", "h"} with whole numbers') from None
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError(f"overlay {n} has a bad size: w and h must be positive")
        out.append({"name": str(o.get("name") or f"overlay {n}"), "box": box})
    return out


@mcp.tool()
async def check_composition(
    filename: str,
    subject: JsonText = "",
    subject_box: JsonText = "",
    view: JsonText = "",
    overlays: JsonText = "",
    guides: str = "thirds",
    frame_index: int = 1,
    output_path: str = "",
):
    """Check where the subject sits, how well it stands out from what is around it and what competes with it.

    Nothing is modified. The numbers say where to look, not whether the picture is good.

    Returns JSON and the view enlarged with guides, the subject outline, its centre, numbered competitors and
    the overlays. All positions are view pixels (canvas = view + view origin).
    - subject: visible-pixel `centroid`, `box_centre`, the nearest guide point to each (`dx`, `dy` = how far to
      move the subject to hit it, `distance_pct` of the view diagonal), share of the view, share hidden
    - lightness: CIE L* of the subject minus its surroundings (a ring 2-12 px outside it at a 360 px high view,
      scaled), whole and per side (left, right, top, bottom; `weakest_side` has the smallest difference).
      `drawn` = the subject's whole art, as if nothing covered it; `visible` = only what the viewer sees.
      A side uses the subject's pixels near its outline on that side; null = nothing there to judge
    - competitors: up to 5 places outside the subject with the strongest local contrast or saturation (more
      colourful than their surroundings); strength 1.0 = as strong as the subject's strongest places
    - overlays: subject pixels under each, and each layer's share under it
    - layers_cut_by_view (% of the layer's art inside, off-canvas art counts) and layers_outside_view;
      layers covering every canvas pixel are not listed

    Args:
        filename: .aseprite file or image
        subject: Subject layer or group (name, group path or index path), or a JSON list of them
        subject_box: "x,y,width,height" in canvas pixels, instead of subject (for flat images)
        view: "x,y,width,height" of the canvas the player sees (default: the whole canvas)
        overlays: JSON list of {"name", "x", "y", "w", "h"} in view coordinates, e.g. a title or buttons
        guides: "thirds", "golden" or "both"
        frame_index: Frame, starting at 1
        output_path: Optional PNG path for the picture
    """
    try:
        names = [str(n) for n in _names(subject, "subject")]
        if bool(names) == bool(subject_box.strip()):
            raise ValueError("give either subject (layer names) or subject_box 'x,y,w,h'")
        boxes = _overlay_boxes(overlays)
        scene = _scene(filename, frame_index, tuple(names))
        w, h, composite, layers = scene["w"], scene["h"], scene["composite"], scene["layers"]
        layered = filename.lower().endswith(_ASE_EXT)
        vx, vy, vw, vh = _box(view, "view", w, h) if view.strip() else (0, 0, w, h)
        points = CO.guide_points(vw, vh, guides)
        notes = []

        def cut(a):
            return a[vy:vy + vh, vx:vx + vw]

        if names:
            renders = sorted(((scene["refs"][n]["ipath"], _layer_image(scene, n, frame_index)) for n in names),
                             key=lambda r: [int(v) for v in r[0][1:].split("/")])
            drawn = renders[0][1]
            for _, img in renders[1:]:
                drawn = CO.alpha_over(img, drawn)
            mask = drawn[..., 3] > 0
            members = {l["ipath"] for ipath, _ in renders for l in _members(layers, ipath)}
            hidden = [l["path"] for l in layers if l["ipath"] in members and not l["shown"]]
            if hidden:
                notes.append("hidden subject layer(s), not part of what is visible: " + ", ".join(hidden))
            seen, decided, cover = np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w))
            blended = False
            for l in reversed(CO.stacked(layers)):
                if not l["shown"]:
                    continue
                if l["ipath"] in members:
                    here = mask & (CO.coverage(l, w, h) > 0) & ~decided
                    seen |= here & (cover < 0.5)
                    decided |= here
                elif l["normal_blend"]:
                    cover = 1 - (1 - cover) * (1 - CO.coverage(l, w, h))
                else:
                    blended = True
            if blended:
                notes.append("layers with blend modes in front of the subject are not counted as hiding it")
        else:
            x, y, bw, bh = _box(subject_box, "subject_box", w, h)
            mask = np.zeros((h, w), bool)
            mask[y:y + bh, x:x + bw] = True
            mask &= composite[..., 3] > 0
            if not mask.any():
                raise ValueError("subject_box holds only transparent pixels")
            drawn, seen = composite, mask
            notes.append("subject_box judges every pixel in the box, background included")

        whole = int(mask.sum())
        m, visible, around = cut(mask), cut(seen), cut(composite)
        if not m.any():
            raise ValueError("the subject lies outside the view")
        if not visible.any():
            notes.append("nothing of the subject is visible in the view: the centroid is that of the drawn art")
        ys, xs = np.nonzero(visible if visible.any() else m)
        centroid = [round(float(xs.mean()) + 0.5, 1), round(float(ys.mean()) + 0.5, 1)]
        ys, xs = np.nonzero(mask)
        full = [int(xs.min()) - vx, int(ys.min()) - vy, int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]
        centre = [full[0] + full[2] / 2, full[1] + full[3] / 2]
        inner, outer = CO.ring_widths(vh)
        ignore = np.zeros((vh, vw), bool)
        under = []
        shown = [(l["path"], cut(CO.coverage(l, w, h)) > 0) for l in layers if l["shown"]] if layered and boxes else []
        for o in boxes:
            x, y, bw, bh = o["box"]
            area = np.zeros((vh, vw), bool)
            area[max(0, y):max(0, y + bh), max(0, x):max(0, x + bw)] = True
            ignore |= area
            shares = [{"layer": path, "share": round(int((art & area).sum()) / int(art.sum()), 3)}
                      for path, art in shown if (art & area).any()]
            covered = int((m & area).sum())
            under.append({**o, "subject_px": covered, "subject_share": round(covered / int(m.sum()), 3), "layers": shares})
        rivals = CO.competitors(around, m, ignore)
        res = {
            "coords": f"view pixels; canvas = view + ({vx}, {vy})",
            "view": [vx, vy, vw, vh],
            "subject": {
                "layers": names or None, "box": full, "centroid": centroid, "box_centre": centre,
                "nearest_guide": {"from_centroid": CO.nearest_guide(centroid, points, vw, vh),
                                  "from_box_centre": CO.nearest_guide(centre, points, vw, vh)},
                "share_of_view": round(int(visible.sum()) / (vw * vh), 3),
                "drawn_in_view": round(int(m.sum()) / whole, 3),
                "hidden_in_view": round(1 - int(visible.sum()) / int(m.sum()), 3),
            },
            "lightness": {"ring_px": [inner, outer],
                          "drawn": CO.contrast(cut(drawn), m, around, inner, outer),
                          "visible": CO.contrast(around, visible, around, inner, outer)},
            "competitors": rivals,
            "overlays": under,
        }
        if layered:
            res["layers_cut_by_view"], res["layers_outside_view"] = CO.cut_layers(layers, (vx, vy, vw, vh), w, h)
        if notes:
            res["notes"] = notes
        picture = CO.composition_picture(
            around, m, guides, rivals, boxes, centroid,
            f"view {vw}x{vh}: subject magenta, guides "
            f"{ {'thirds': 'yellow', 'golden': 'orange', 'both': 'thirds yellow and golden orange'}[guides]}, "
            "competitors cyan, overlays white")
        return _reply(res, picture, output_path, filename)
    except (ValueError, OSError) as e:
        return f"Failed to check composition: {e}"


# ------------------------------------------------------------ preview_crops

def _overlay_images(text: str) -> list[dict]:
    out = []
    for o in _names(text, "overlays"):
        try:
            path, x, y = str(o["image"]), int(o["x"]), int(o["y"])
        except (KeyError, TypeError, ValueError):
            raise ValueError('overlays must be a JSON list of {"image": path, "x", "y"} with whole numbers') from None
        if not os.path.exists(path):
            raise ValueError(missing(path, "Image"))
        out.append({"image": path, "x": x, "y": y, "img": _load_any(path, 1, "", False)[0]})
    return out


@mcp.tool()
async def preview_crops(
    filename: str,
    view: JsonText = "",
    sizes: JsonText = "",
    overlays: JsonText = "",
    frame_index: int = 1,
    scale: float = 0,
    output_path: str = "",
):
    """Show what each screen shape sees of a canvas drawn larger than the game view, and what gets cut.

    Every screen is cropped 1:1 around the centre of the view. Nothing is modified and nothing is resampled.

    Returns JSON and a picture of the crops. Per crop: `box` in canvas pixels, `covered` (does the canvas fill
    it; else `missing` px per side, hatched red in the picture), `transparent_px`, `layers_cut` (% of the
    layer's art inside; layers in groups are listed by path, layers covering every canvas pixel are left out),
    `layers_outside`, and `overlays_cut`.

    Args:
        filename: .aseprite file or image
        view: The designed view: "WxH" (centred on the canvas) or "x,y,width,height" (default: the canvas)
        sizes: JSON list of screen sizes "WxH" to crop around the view's centre, at most 12
        overlays: JSON list of {"image": path, "x", "y"} in view coordinates (a title, buttons), drawn unscaled
        frame_index: Frame, starting at 1
        scale: Whole-number enlargement of the picture (0 = automatic)
        output_path: Optional PNG path for the picture
    """
    try:
        if not 0 <= scale <= 16:
            raise ValueError(f"scale must be 0 (automatic) or 1-16, got {scale:g}")
        screens = _names(sizes, "sizes")
        if len(screens) > MAX_SCREENS:
            raise ValueError(f"at most {MAX_SCREENS} sizes")
        screens = [_size(s, "a size") for s in screens]
        scene = _scene(filename, frame_index)   # first, so a missing sprite is named before a missing overlay
        art = _overlay_images(overlays)
        w, h, composite = scene["w"], scene["h"], scene["composite"]
        if not view.strip():
            vx, vy, vw, vh = 0, 0, w, h
        elif "x" in view.lower():
            vw, vh = _size(view, "view")
            vx, vy = (w - vw) // 2, (h - vh) // 2
        else:
            vx, vy, vw, vh = _box(view, "view", w, h, inside=False)
        boxes = [("view", (vx, vy, vw, vh))]
        boxes += [(f"{sw}x{sh}", (vx + (vw - sw) // 2, vy + (vh - sh) // 2, sw, sh)) for sw, sh in screens]

        warnings = []
        s = int(scale) or max(1, min(8, 960 // max(b[2] for _, b in boxes)))
        if scale and scale != int(scale):
            s = max(1, int(scale))
            warnings.append(f"scale {scale:g} is not a whole number: drawn at {s}x (never resampled)")
        if max(max(b[2], b[3]) for _, b in boxes) * s > 8192:
            raise ValueError(f"scale {s} makes the picture larger than 8192 px; use a smaller one")

        crops, panels = [], []
        for name, box in boxes:
            x, y, bw, bh = box
            gap = {"left": max(0, -x), "top": max(0, -y), "right": max(0, x + bw - w), "bottom": max(0, y + bh - h)}
            part = composite[max(0, y):max(0, y + bh), max(0, x):max(0, x + bw), 3]
            entry = {"name": name, "box": list(box), "covered": not any(gap.values()),
                     "transparent_px": int((part == 0).sum())}
            if not entry["covered"]:
                entry["missing"] = gap
            if filename.lower().endswith(_ASE_EXT):
                entry["layers_cut"], entry["layers_outside"] = CO.cut_layers(scene["layers"], box, w, h)
            lost = []
            for o in art:
                ys, xs = np.nonzero(o["img"][..., 3])
                xs, ys = xs + vx + o["x"], ys + vy + o["y"]
                inside = int(((xs >= x) & (ys >= y) & (xs < x + bw) & (ys < y + bh)).sum())
                if inside < len(xs):
                    lost.append({"image": os.path.basename(o["image"]),
                                 "visible_pct": min(99.9, round(100 * inside / len(xs), 1))})
            if art:
                entry["overlays_cut"] = lost
            crops.append(entry)
            label = f"{name} {bw}x{bh}" if name == "view" else name
            panels.append((label + ("" if entry["covered"] else " NOT COVERED"),
                           CO.crop_panel(composite, box, art, (vx, vy), s)))
        rows, row, used = [], [], 0
        for label, im in panels:
            if row and used + im.width > 1900:
                rows.append(row)
                row, used = [], 0
            row.append((label, im))
            used += im.width
        res = {"canvas": [w, h], "view": [vx, vy, vw, vh], "scale": s, "crops": crops}
        if warnings:
            res["warnings"] = warnings
        return _reply(res, CO.sheet(rows + [row]), output_path, filename, *[o["image"] for o in art])
    except (ValueError, OSError) as e:
        return f"Failed to preview crops: {e}"


# ------------------------------------------------------------ compare_versions

def _keyed(layers: list[dict]) -> dict:
    """Layers by path; the n-th of several layers with one path pairs with the n-th."""
    out, count = {}, {}
    for l in layers:
        n = count[l["names"]] = count.get(l["names"], 0) + 1
        out[l["names"], n] = l
    return out


def _locks(text: str) -> list[tuple[str, bool]]:
    out = []
    for item in _names(text, "locked"):
        if isinstance(item, str) and item:
            out.append((item, False))
        elif isinstance(item, dict) and isinstance(item.get("layer"), str) and item["layer"]:
            out.append((item["layer"], item.get("move") is True))
        else:
            raise ValueError('locked must be a JSON list of layer names or {"layer": name, "move": true}')
    return out


def _group_changes(old: dict, ref: dict, before: str, after: str) -> list[str]:
    """Groups around a locked item (and inside a locked group) whose own settings differ: they repaint it."""
    target = next(tuple(x["names"]) for x in [*old["layers"], *old["groups"]] if x["ipath"] == ref["ipath"])
    groups = []
    for path in (before, after):
        with open(path, "rb") as f:
            groups.append(lockguard.groups_of(f.read()))
    why = []
    for names, settings in groups[0]:
        around = target[:len(names)] == names
        inside = ref["group"] and names[:len(target)] == target
        if (around or inside) and (names, settings) not in groups[1]:
            why.append(f"{'/'.join(names)}: group opacity, blend mode or visibility changed (or the group is gone)")
    return why


@mcp.tool()
async def compare_versions(
    before: str,
    after: str,
    locked: JsonText = "",
    offset: JsonText = "",
    frame_index: int = 1,
    output_path: str = "",
):
    """Did an edit stay inside its limits? Compare two versions of a picture layer by layer. Nothing is modified.

    Lock what must stay (the subject, the artist's drawing) and require `pass` true. Layers are matched by
    path (layers sharing a path pair up in order); a renamed layer shows as removed plus added.

    Returns JSON and a picture (before, after, changed pixels magenta, same scale):
    - pass: false when a locked layer differs, null (with a note) when nothing was locked; `locked` says why
    - layers: what changed, per layer: status `moved` (every pixel equal, `moved` [dx, dy]), `recoloured`
      (same silhouette and each old colour became one new colour, up to 1 % of the pixels may stray; also
      reports `moved`), `repainted`, `added`, `removed`; changed_px, changed_share, box (after's pixels),
      `settings_changed` (opacity, visibility, blend mode, z-index). Art outside the canvas counts too.
      The rest is listed in `unchanged`
    - composite: changed pixels, new opaque colours, new half-transparent pixels, and the change in single
      stray pixels (a colour none of the 8 neighbours has)
    A locked layer is checked itself, not what is now drawn over it: look at the picture too.

    Args:
        before: The original .aseprite file or image
        after: The edited one. When either is a flat image, both are compared as one layer
        locked: JSON list of layers or groups of `before` that must be identical; give
            {"layer": name, "move": true} for one that may move
        offset: "x,y": where before's top-left corner lies in after (for an enlarged canvas); default 0,0
        frame_index: Frame, starting at 1 (only this frame is compared)
        output_path: Optional PNG path for the picture
    """
    try:
        ox, oy = _ints(offset, "offset", "x,y") if offset.strip() else (0, 0)
        locks = _locks(locked)
        flat = not all(f.lower().endswith(_ASE_EXT) for f in (before, after))
        if flat and locks:
            raise ValueError("layers can be locked only when both files are .aseprite (a flat image has no layers)")
        old = _scene(before, frame_index, tuple(n for n, _ in locks))
        new = _scene(after, frame_index)
        if flat:
            old, new = _flat_scene(old["composite"]), _flat_scene(new["composite"])
        notes = []
        if (old["w"], old["h"]) != (new["w"], new["h"]) and not offset.strip():
            notes.append("canvas sizes differ and no offset was given: compared with the top-left corners together")
        if old["frames"] > 1 or new["frames"] > 1:
            notes.append(f"only frame {frame_index} was compared (before has {old['frames']}, after {new['frames']})")

        was, now = _keyed(old["layers"]), _keyed(new["layers"])
        common = [k for k in was if k in now]
        if common != [k for k in now if k in was]:
            notes.append("the stacking order of layers changed")
        results = {k: CO.compare_layer(was.get(k), now.get(k), ox, oy) for k in [*now, *(k for k in was if k not in now)]}

        checks = []
        for name, may_move in locks:
            ref = old["refs"][name]
            keys = [k for k, l in was.items() if l in _members(old["layers"], ref["ipath"])]
            if ref["group"]:   # anything new inside a locked group breaks it too
                prefix = next(g["names"] for g in old["groups"] if g["ipath"] == ref["ipath"])
                keys += [k for k in now if k not in was and k[0][:len(prefix)] == prefix]
            why = []
            for k in keys:
                r = results[k]
                if r["status"] not in (("unchanged", "moved") if may_move else ("unchanged",)):
                    why.append(f"{r['layer']}: {r['status']}")
                if "settings_changed" in r:
                    why.append(f"{r['layer']}: {', '.join(r['settings_changed'])} changed")
            why += _group_changes(old, ref, before, after)
            checks.append({"layer": name, "may_move": may_move, "ok": not why, "why": why})

        composite, changed = CO.compare_composites(old["composite"], new["composite"], ox, oy)
        touched = [r for r in results.values() if r["status"] != "unchanged" or "settings_changed" in r]
        res = {
            "pass": all(c["ok"] for c in checks) if checks else None,
            "locked": checks,
            "canvas": {"before": [old["w"], old["h"]], "after": [new["w"], new["h"]], "offset": [ox, oy]},
            "layers": touched[:60],
            "unchanged": [r["layer"] for r in results.values() if r not in touched],
            "composite": composite,
        }
        if len(touched) > 60:
            notes.append(f"{len(touched) - 60} more changed layers are not listed")
        if not checks:
            notes.append("nothing was locked, so there is no pass or fail")
        if notes:
            res["notes"] = notes
        picture = CO.comparison_picture(old["composite"], new["composite"], changed, ox, oy)
        return _reply(res, picture, output_path, before, after)
    except (ValueError, OSError, struct.error, IndexError) as e:
        return f"Failed to compare versions: {e}"
