"""Whole-picture measurements: tone groups, subject placement and contrast, crops, and before/after comparison.

Pure numpy on RGBA arrays. A "layer" is a dict as returned by core.pixels.read_scene: "path", "names", "img"
(the cel, or None), "x", "y", "shown", "opacity", "cel_opacity", "group_alpha", "z", "normal_blend".
Lightness is CIE L*; transparent pixels are left out, never counted as black. Everything reports numbers and
places: nothing here says whether a picture is good.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .color import _srgb_to_linear, rgb_to_hex
from .reference import _dilate, _label

ISLAND_SHARE = 0.001      # a same-tone patch under 0.1 % of the visible area (at least ISLAND_MIN px) is a small island
ISLAND_MIN = 4
RECOLOUR_TOLERANCE = 0.01  # recoloured: at most 1 % of the pixels stray from "one old colour -> one new colour"
GUIDES = {"thirds": (1 / 3, 2 / 3), "golden": (0.382, 0.618)}
SIDES = ("left", "right", "top", "bottom")
PULL_FLOOR = 6.0          # competitors: weaker local contrast or saturation than this is nothing to look at
MAGENTA, CYAN, YELLOW, BLACK, WHITE = (255, 0, 200), (0, 200, 255), (255, 220, 0), (0, 0, 0), (255, 255, 255)


# ------------------------------------------------------------ lightness and tones

def lab(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CIE L* and chroma C* (D65) of an RGB(A) array."""
    c = _srgb_to_linear(img[..., :3].astype(np.float64) / 255)
    x = c @ (np.array([0.4124564, 0.3575761, 0.1804375]) / 0.95047)
    y = c @ np.array([0.2126729, 0.7151522, 0.0721750])
    z = c @ (np.array([0.0193339, 0.1191920, 0.9503041]) / 1.08883)
    fx, fy, fz = (np.where(v > 216 / 24389, np.cbrt(v), (24389 / 27 * v + 16) / 116) for v in (x, y, z))
    return 116 * fy - 16, np.hypot(500 * (fx - fy), 200 * (fy - fz))


def lstar(img: np.ndarray) -> np.ndarray:
    return lab(img)[0]


def _window_sum(a: np.ndarray, size: int, step: int = 1) -> np.ndarray:
    """Sum of every size x size window (top-left every `step` px)."""
    s = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (s[size:, size:] - s[:-size, size:] - s[size:, :-size] + s[:-size, :-size])[::step, ::step]


def _blur(values: np.ndarray, mask: np.ndarray, r: int) -> np.ndarray:
    """Box blur of radius r over the masked pixels only."""
    total = _window_sum(np.pad(np.where(mask, values, 0.0), r), 2 * r + 1)
    count = _window_sum(np.pad(mask.astype(np.float64), r), 2 * r + 1)
    return np.where(mask, total / np.maximum(count, 1), 0.0)


def _kmeans_1d(values: np.ndarray, k: int) -> np.ndarray:
    """Centres (ascending) of a deterministic 1-D k-means over L* values, on a 0.1 L* histogram."""
    hist = np.bincount(np.clip(np.round(values * 10).astype(int), 0, 1000), minlength=1001)
    levels = np.nonzero(hist)[0]
    weight, levels = hist[levels].astype(np.float64), levels / 10
    k = min(k, len(levels))
    cum = np.cumsum(weight) / weight.sum()
    centres = np.unique(levels[np.searchsorted(cum, (np.arange(k) + 0.5) / k)])
    if len(centres) < k:   # one level holds several quantiles: spread the start over the range instead
        centres = np.linspace(levels[0], levels[-1], k)
    for _ in range(100):
        near = np.abs(levels[:, None] - centres[None]).argmin(1)
        new = np.array([np.average(levels[near == i], weights=weight[near == i]) for i in np.unique(near)])
        if len(new) == len(centres) and np.allclose(new, centres):
            break
        centres = new
    return centres


def _bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def value_stats(img: np.ndarray, tones: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Tone groups of one picture: (report, grey picture, grouped-tone picture).

    A pixel joins the group nearest to its lightness blurred by about 1 px per 1000 px of diagonal."""
    mask = img[..., 3] > 0
    total = int(mask.sum())
    if not total:
        raise ValueError("nothing visible to judge: every pixel is transparent")
    light = lstar(img)
    soft = _blur(light, mask, max(1, round(float(np.hypot(*mask.shape)) / 1000)))
    centres = _kmeans_1d(light[mask], tones)      # of the real pixels, so a blurred edge never makes a tone of its own
    labels = np.where(mask, np.abs(soft[..., None] - centres[None, None]).argmin(-1), -1)
    comp = _label(labels)
    ids, sizes = np.unique(comp[comp >= 0], return_counts=True)
    tone_of = labels.ravel()[ids]          # a component's id is the flat index of one of its pixels
    limit = max(ISLAND_MIN, round(total * ISLAND_SHARE))
    groups, means = [], np.zeros(len(centres))
    for t in range(len(centres)):
        own = tone_of == t
        if not own.any():
            continue
        big = ids[own][sizes[own].argmax()]
        means[t] = light[labels == t].mean()   # of the real pixels: the blur only decides which group they join
        groups.append({"L": round(float(means[t]), 1), "share": round(float((labels == t).sum()) / total, 3),
                       "biggest_mass": {"box": _bbox(comp == big), "share": round(float(sizes[own].max()) / total, 3)}})
    report = {"size": [img.shape[1], img.shape[0]], "visible_px": total, "tones": groups,
              "span": round(groups[-1]["L"] - groups[0]["L"], 1),
              "broken_up": round(float(sizes[sizes < limit].sum()) / total, 3), "small_island_px": limit}

    def greyscale(values):   # L* -> the sRGB grey with that lightness
        y = np.where(values > 8, ((values + 16) / 116) ** 3, values * 27 / 24389)
        v = np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)
        out = np.zeros_like(img)
        out[..., :3] = np.round(np.clip(v, 0, 1) * 255)[..., None]
        out[..., 3] = img[..., 3]
        return out

    return report, greyscale(light), greyscale(np.where(mask, means[np.maximum(labels, 0)], 0.0))


# ------------------------------------------------------------ pictures

def _font():
    return ImageFont.load_default(size=14)


def on_checker(img: np.ndarray, cell: int = 8) -> Image.Image:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    back = np.where(((xx // cell) + (yy // cell)) % 2 == 0, 236, 204)[..., None]
    a = img[..., 3:4] / 255
    return Image.fromarray(np.round(img[..., :3] * a + back * (1 - a)).astype(np.uint8), "RGB")


def sheet(rows: list[list[tuple[str, Image.Image]]]) -> Image.Image:
    """Labelled pictures in rows; a label is never cut, a cell is at least as wide as its label."""
    font, pad, head = _font(), 8, 20
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength
    widths = [[max(im.width, int(measure(label, font=font)) + 1) for label, im in row] for row in rows]
    width = max(sum(w) + pad * (len(w) + 1) for w in widths)
    heights = [max(im.height for _, im in row) + head + pad for row in rows]
    out = Image.new("RGB", (width, sum(heights) + pad), WHITE)
    draw = ImageDraw.Draw(out)
    y = pad
    for row, w, h in zip(rows, widths, heights):
        x = pad
        for (label, im), cw in zip(row, w):
            draw.text((x, y), label, fill=BLACK, font=font)
            out.paste(im, (x, y + head))
            x += cw + pad
        y += h
    return out


def fit(img: np.ndarray, width: int = 400, height: int = 300) -> Image.Image:
    """A thumbnail for side-by-side study: whole-number enlargement for small art, area average for big."""
    im = on_checker(img)
    s = min(width / im.width, height / im.height)
    if s >= 1:
        return im.resize((im.width * int(s), im.height * int(s)), Image.NEAREST)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BOX)


def _text(draw, xy, text, fill=WHITE, back=BLACK, font=None):
    """Text on a solid tag, kept inside the picture."""
    font = font or _font()
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    w, h = x1 - x0 + 6, y1 - y0 + 6
    x = int(max(0, min(xy[0], draw.im.size[0] - w)))
    y = int(max(0, min(xy[1], draw.im.size[1] - h)))
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=back)
    draw.text((x + 3 - x0, y + 3 - y0), text, fill=fill, font=font)


def _dashed(draw, p, q, fill, dash=6, width=1):
    n = max(1, int(max(abs(q[0] - p[0]), abs(q[1] - p[1])) // dash))
    for i in range(0, n, 2):
        a, b = i / n, min(1, (i + 1) / n)
        draw.line([(p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a),
                   (p[0] + (q[0] - p[0]) * b, p[1] + (q[1] - p[1]) * b)], fill=fill, width=width)


# ------------------------------------------------------------ layers

def alpha_over(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.array(Image.alpha_composite(Image.fromarray(bottom, "RGBA"), Image.fromarray(top, "RGBA")))


def stacked(layers: list[dict]) -> list[dict]:
    """Bottom-to-top drawing order, cel z-index included (Aseprite: by position + z, then z)."""
    return [l for _, l in sorted(enumerate(layers), key=lambda t: (t[0] + t[1]["z"], t[1]["z"], t[0]))]


def art_pixels(layer: dict) -> tuple[np.ndarray, np.ndarray]:
    """Canvas coordinates (xs, ys) of the layer's non-transparent pixels, also those off the canvas."""
    if layer["img"] is None:
        return np.zeros(0, int), np.zeros(0, int)
    ys, xs = np.nonzero(layer["img"][..., 3])
    return xs + layer["x"], ys + layer["y"]


def coverage(layer: dict, w: int, h: int) -> np.ndarray:
    """How strongly the layer covers each canvas pixel (0-1), all opacities included."""
    out = np.zeros((h, w))
    xs, ys = art_pixels(layer)
    inside = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
    a = layer["img"][ys[inside] - layer["y"], xs[inside] - layer["x"], 3] if layer["img"] is not None else 0
    out[ys[inside], xs[inside]] = a
    return out / 255 * (layer["cel_opacity"] / 255) * (layer["opacity"] / 255) * layer["group_alpha"]


def cut_layers(layers: list[dict], box: tuple[int, int, int, int], w: int, h: int) -> tuple[list, list]:
    """(cut, outside): shown layers the box cuts (with % of their art inside) and those wholly outside it.
    Layers with a pixel at every canvas position (backgrounds) are left out."""
    bx, by, bw, bh = box
    cut, outside = [], []
    for l in layers:
        if not l["shown"]:
            continue
        xs, ys = art_pixels(l)
        if not len(xs):
            continue
        on = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
        if on.sum() == w * h:
            continue
        inside = on & (xs >= bx) & (ys >= by) & (xs < bx + bw) & (ys < by + bh)
        n = int(inside.sum())
        if n == len(xs):
            continue
        if not n:
            outside.append(l["path"])
            continue
        over = {"left": max(bx, 0) - int(xs.min()), "top": max(by, 0) - int(ys.min()),
                "right": int(xs.max()) + 1 - min(bx + bw, w), "bottom": int(ys.max()) + 1 - min(by + bh, h)}
        entry = {"layer": l["path"], "visible_pct": min(99.9, round(100 * n / len(xs), 1)),
                 "past_edge_px": {k: v for k, v in over.items() if v > 0}}
        if not on.all():
            entry["off_canvas_px"] = int((~on).sum())
        cut.append(entry)
    return cut, outside


# ------------------------------------------------------------ check_composition

def guide_points(w: int, h: int, guides: str) -> list[dict]:
    names = ["thirds", "golden"] if guides == "both" else [guides]
    if any(n not in GUIDES for n in names):
        raise ValueError(f"guides must be thirds, golden or both, got '{guides}'")
    return [{"guide": n, "point": [round(w * fx, 1), round(h * fy, 1)]} for n in names
            for fy in GUIDES[n] for fx in GUIDES[n]]


def nearest_guide(point: list[float], points: list[dict], w: int, h: int) -> dict:
    best = min(points, key=lambda g: np.hypot(g["point"][0] - point[0], g["point"][1] - point[1]))
    dx, dy = best["point"][0] - point[0], best["point"][1] - point[1]
    return {**best, "dx": round(dx, 1), "dy": round(dy, 1),
            "distance_pct": round(float(100 * np.hypot(dx, dy) / np.hypot(w, h)), 1)}


def ring_widths(view_h: int) -> tuple[int, int]:
    """Nearest and farthest distance (px) of the surroundings: 2 and 12 at a 360 px high view."""
    inner = max(1, round(2 * view_h / 360))
    return inner, max(inner + 2, round(12 * view_h / 360))


def contrast(subject_img, mask, around_img, inner: int, outer: int) -> dict:
    """Lightness of the subject minus its surroundings: whole, and per side.

    Whole: all subject pixels against the ring `inner`..`outer` px outside `mask`. A side: the subject's
    pixels within `outer` px of its outline against the ring, both in that side's quarter of the subject box."""
    if not mask.any():
        return {}
    light, around = lstar(subject_img), lstar(around_img)
    ring = _dilate(mask, outer) & ~_dilate(mask, inner - 1) & (around_img[..., 3] > 0)
    rim = mask & _dilate(~mask, outer)
    x, y, w, h = _bbox(mask)
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    u, v = (xx + 0.5 - x - w / 2) / (w / 2), (yy + 0.5 - y - h / 2) / (h / 2)
    flat = np.abs(u) >= np.abs(v)
    sector = {"left": flat & (u < 0), "right": flat & (u >= 0), "top": ~flat & (v < 0), "bottom": ~flat & (v >= 0)}

    def pair(sub, out):
        if not sub.any() or not out.any():
            return None
        a, b = float(light[sub].mean()), float(around[out].mean())
        return {"subject_L": round(a, 1), "around_L": round(b, 1), "diff": round(a - b, 1)}

    res = {"all": pair(mask, ring), **{s: pair(rim & sector[s], ring & sector[s]) for s in SIDES}}
    judged = [s for s in SIDES if res[s]]
    res["weakest_side"] = min(judged, key=lambda s: abs(res[s]["diff"])) if judged else None
    return res


def competitors(img: np.ndarray, mask: np.ndarray, ignore: np.ndarray, limit: int = 5) -> list[dict]:
    """Places outside the subject that pull the eye most.

    Square blocks of 1/12 of the view height, stepped by half: contrast = standard deviation of L* in the
    block, saturation = how far its mean chroma lies above that of its neighbourhood (5 blocks wide), so a
    large even sky is not a competitor. Both are CIE Lab distances, so they share one scale: strength = the
    larger of the block's two over the larger of the subject's two (its five strongest blocks each), 1.0 = as
    strong as the subject. Listed places lie at least two blocks apart."""
    h, w = mask.shape
    size = min(max(8, round(h / 12)), h, w)
    step = max(1, size // 2)
    light, chroma = lab(img)
    seen = img[..., 3] > 0
    if not seen.any():
        return []

    def mean(a):
        return _window_sum(np.where(seen, a, 0.0), size, step) / np.maximum(n, 1)

    n = _window_sum(seen.astype(float), size, step)
    avg = mean(light)
    spread = np.sqrt(np.maximum(mean(light * light) - avg * avg, 0))
    wide = [_window_sum(np.pad(a, 2 * size), 5 * size, step) for a in (np.where(seen, chroma, 0.0), seen.astype(float))]
    colour = np.maximum(mean(chroma) - wide[0] / np.maximum(wide[1], 1), 0)
    area = size * size
    inside = _window_sum(mask.astype(float), size, step) / area
    blocked = _window_sum(ignore.astype(float), size, step) / area
    own = inside >= 0.25 if (inside >= 0.25).any() else inside > 0
    if not own.any():
        return []
    pull = max(PULL_FLOOR, *(float(np.sort(a[own])[-5:].mean()) for a in (spread, colour)))
    strength = np.maximum(spread, colour) / pull
    free = (inside < 0.05) & (blocked < 0.25) & (n >= area / 2) & (np.maximum(spread, colour) >= PULL_FLOOR)
    found = []
    for i in np.argsort(-np.where(free, strength, -1), axis=None, kind="stable"):
        r, c = np.unravel_index(i, strength.shape)
        if not free[r, c] or len(found) == limit:
            break
        x, y = int(c) * step, int(r) * step
        if any(abs(x - f["box"][0]) < 2 * size and abs(y - f["box"][1]) < 2 * size for f in found):
            continue
        found.append({"n": len(found) + 1, "box": [x, y, size, size],
                      "kind": "contrast" if spread[r, c] >= colour[r, c] else "saturation",
                      "strength": round(float(strength[r, c]), 2)})
    return found


def composition_picture(view: np.ndarray, mask: np.ndarray, guides: str, rivals: list, overlays: list,
                        centroid, label: str) -> Image.Image:
    """The view enlarged: guides (yellow dashes), subject outline (magenta) and centre (cross), numbered
    competitors (cyan), overlays (white, named)."""
    h, w = mask.shape
    s = max(1, min(8, 1280 // max(w, h)))
    im = on_checker(view).resize((w * s, h * s), Image.NEAREST)
    big = np.kron(mask, np.ones((s, s), bool))
    edge = big & _dilate(~big, 1)
    px = np.array(im)
    px[_dilate(edge, 1)] = BLACK
    px[edge] = MAGENTA
    im = Image.fromarray(px)
    draw = ImageDraw.Draw(im)
    for name in (["thirds", "golden"] if guides == "both" else [guides]):
        for f in GUIDES[name]:
            for p, q in (((f * w * s, 0), (f * w * s, h * s)), ((0, f * h * s), (w * s, f * h * s))):
                _dashed(draw, p, q, BLACK, width=3)
                _dashed(draw, p, q, YELLOW if name == "thirds" else (255, 150, 0))
    for o in overlays:
        x, y, ow, oh = o["box"]
        draw.rectangle([x * s, y * s, (x + ow) * s - 1, (y + oh) * s - 1], outline=WHITE, width=2)
        _text(draw, (x * s + 3, y * s + 3), o["name"])
    for r in rivals:
        x, y, rw, rh = r["box"]
        draw.rectangle([x * s - 1, y * s - 1, (x + rw) * s, (y + rh) * s], outline=BLACK, width=3)
        draw.rectangle([x * s, y * s, (x + rw) * s - 1, (y + rh) * s - 1], outline=CYAN, width=1)
        _text(draw, (x * s, y * s), str(r["n"]), fill=BLACK, back=CYAN)
    if centroid:
        cx, cy = centroid[0] * s, centroid[1] * s
        for colour, width in ((BLACK, 5), (MAGENTA, 3)):
            draw.line([cx - 9, cy, cx + 9, cy], fill=colour, width=width)
            draw.line([cx, cy - 9, cx, cy + 9], fill=colour, width=width)
    return sheet([[(label, im)]])


# ------------------------------------------------------------ preview_crops

def crop_canvas(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The box cut out of the canvas; what lies beyond the canvas is transparent."""
    return np.array(Image.fromarray(img, "RGBA").crop((box[0], box[1], box[0] + box[2], box[1] + box[3])))


def crop_panel(img: np.ndarray, box, overlays: list, view_xy, scale: int) -> Image.Image:
    """One screen: canvas art at 1:1, overlays unscaled, red hatching where the canvas has no pixels."""
    x, y, w, h = box
    part = crop_canvas(img, box)
    yy, xx = np.mgrid[y:y + h, x:x + w]
    missing = (xx < 0) | (yy < 0) | (xx >= img.shape[1]) | (yy >= img.shape[0])
    base = np.array(on_checker(part))
    base[missing] = np.where((((xx + yy) % 12) < 6)[..., None], (220, 40, 40), (90, 0, 0))[missing]
    im = Image.fromarray(base).convert("RGBA")
    for o in overlays:
        art = Image.fromarray(o["img"], "RGBA")
        layer = Image.new("RGBA", im.size)
        layer.paste(art, (view_xy[0] + o["x"] - x, view_xy[1] + o["y"] - y))
        im = Image.alpha_composite(im, layer)
    im = im.convert("RGB")
    return im.resize((w * scale, h * scale), Image.NEAREST) if scale > 1 else im


# ------------------------------------------------------------ compare_versions

def _clean(img: np.ndarray) -> np.ndarray:
    """Transparent pixels all equal, whatever colour bytes they carry."""
    return np.where(img[..., 3:4] > 0, img, 0).astype(np.uint8)


def _key(img: np.ndarray) -> np.ndarray:
    return img.view(np.uint32)[..., 0] if img.flags.c_contiguous else np.ascontiguousarray(img).view(np.uint32)[..., 0]


def _hex(key) -> str:
    rgba = np.array([key], np.uint32).view(np.uint8)
    return rgb_to_hex(rgba) + ("" if rgba[3] == 255 else f"{rgba[3]:02X}")


def _art(layer: dict, ox: int, oy: int):
    """(trimmed pixels, x, y) of a layer's whole art, shifted by (ox, oy); None when empty."""
    if layer["img"] is None:
        return None
    box = _bbox(layer["img"][..., 3] > 0)
    if box is None:
        return None
    x, y, w, h = box
    return _clean(layer["img"][y:y + h, x:x + w]), layer["x"] + x + ox, layer["y"] + y + oy


def settings(layer: dict) -> dict:
    return {"opacity": layer["opacity"], "cel_opacity": layer["cel_opacity"], "visible": layer["shown"],
            "blend_mode": layer["blend"], "group_opacity": round(layer["group_alpha"], 3), "z_index": layer["z"]}


def _recolouring(old: np.ndarray, new: np.ndarray) -> tuple[bool, list]:
    """(is it a recolour, [[old, new, px], ...] of the colours that changed) for two equal silhouettes."""
    opaque = old[..., 3] > 0
    a, b = _key(old)[opaque].astype(np.uint64), _key(new)[opaque].astype(np.uint64)
    pairs, counts = np.unique((a << np.uint64(32)) | b, return_counts=True)
    source = pairs >> np.uint64(32)
    order = np.lexsort((-counts, source))
    first = order[np.unique(source[order], return_index=True)[1]]   # each old colour's most common new one
    n, colours = int(counts.sum()), len(first)
    # art where nearly every pixel has its own colour would pass any "one-to-one" test, so it does not count
    ok = n - int(counts[first].sum()) <= RECOLOUR_TOLERANCE * n and colours <= max(64, n // 4)
    moved = sorted(((int(counts[i]), int(source[i]), int(pairs[i]) & 0xFFFFFFFF) for i in first
                    if source[i] != int(pairs[i]) & 0xFFFFFFFF), reverse=True)
    return ok, [[_hex(s), _hex(t), c] for c, s, t in moved]


def compare_layer(before: dict | None, after: dict | None, ox: int, oy: int) -> dict:
    """What happened to one layer. Boxes are in the after file's pixels."""
    a = _art(before, ox, oy) if before else None
    b = _art(after, 0, 0) if after else None
    res = {"layer": (after or before)["path"]}
    if a is None and b is None:
        res["status"] = "unchanged" if before and after else ("added" if after else "removed")
    elif a is None or b is None:
        art, x, y = a or b
        res["status"] = "added" if not before else "removed" if not after else "repainted"
        opaque = art[..., 3] > 0
        res.update(changed_px=int(opaque.sum()), changed_share=1.0, box=[x, y, art.shape[1], art.shape[0]])
    else:
        (old, ax, ay), (new, bx, by) = a, b
        x0, y0 = min(ax, bx), min(ay, by)
        w = max(ax + old.shape[1], bx + new.shape[1]) - x0
        h = max(ay + old.shape[0], by + new.shape[0]) - y0
        was, now = np.zeros((h, w, 4), np.uint8), np.zeros((h, w, 4), np.uint8)
        was[ay - y0:ay - y0 + old.shape[0], ax - x0:ax - x0 + old.shape[1]] = old
        now[by - y0:by - y0 + new.shape[0], bx - x0:bx - x0 + new.shape[1]] = new
        diff = (was != now).any(-1)
        same_shape = old.shape == new.shape and np.array_equal(old[..., 3], new[..., 3])
        if same_shape and np.array_equal(old, new):
            res["status"] = "unchanged" if (ax, ay) == (bx, by) else "moved"
        else:
            recoloured, colours = _recolouring(old, new) if same_shape else (False, [])
            res["status"] = "recoloured" if recoloured else "repainted"
            if recoloured:
                res["colours"] = colours[:8]
                res["colours_changed"] = len(colours)
        if (same_shape or res["status"] == "moved") and (ax, ay) != (bx, by):
            res["moved"] = [bx - ax, by - ay]
        if diff.any():
            box = _bbox(diff)
            res.update(changed_px=int(diff.sum()),
                       changed_share=round(float(diff.sum() / ((was[..., 3] > 0) | (now[..., 3] > 0)).sum()), 3),
                       box=[box[0] + x0, box[1] + y0, box[2], box[3]])
    if before and after:
        s, t = settings(before), settings(after)
        changed = {k: [s[k], t[k]] for k in s if s[k] != t[k]}
        if changed:
            res["settings_changed"] = changed
    return res


def stray_mask(img: np.ndarray) -> np.ndarray:
    """Opaque pixels whose exact colour none of their 8 neighbours has."""
    keys = np.where(img[..., 3] > 0, _key(_clean(img)).astype(np.int64), -1)
    pad = np.pad(keys, 1, constant_values=-1)
    h, w = keys.shape
    same = np.zeros(keys.shape, bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if (dx, dy) != (1, 1):
                same |= pad[dy:dy + h, dx:dx + w] == keys
    return (keys >= 0) & ~same


def compare_composites(before: np.ndarray, after: np.ndarray, ox: int, oy: int) -> tuple[dict, np.ndarray]:
    """(report, changed mask in after's pixels). `before` sits at (ox, oy) in `after`."""
    h, w = after.shape[:2]
    was = crop_canvas(before, (-ox, -oy, w, h))
    was, now = _clean(was), _clean(after)
    inside = np.zeros((h, w), bool)
    inside[max(0, oy):max(0, oy + before.shape[0]), max(0, ox):max(0, ox + before.shape[1])] = True
    changed = inside & (was != now).any(-1)
    old_colours = np.unique(_key(before)[before[..., 3] == 255])
    new_colours, counts = np.unique(_key(now)[now[..., 3] == 255], return_counts=True)
    fresh = ~np.isin(new_colours, old_colours)
    top = sorted(zip(counts[fresh].tolist(), new_colours[fresh].tolist()), reverse=True)[:12]

    def half(img):
        return (img[..., 3] > 0) & (img[..., 3] < 255)

    strays = stray_mask(now)
    n_before = int(stray_mask(before).sum())
    overlap = int(inside.sum())
    box = _bbox(changed)
    report = {
        "changed_px": int(changed.sum()), "changed_share": round(float(changed.sum()) / max(1, overlap), 3),
        "box": box, "new_canvas_px": w * h - overlap, "lost_canvas_px": before.shape[0] * before.shape[1] - overlap,
        "new_opaque_colours": {"count": int(fresh.sum()), "most_used": [_hex(k) for _, k in top]},
        "new_half_transparent_px": int((half(now) & ~half(was)).sum()),
        "stray_pixels": {"before": n_before, "after_same_area": int((strays & inside).sum()),
                         "change": int((strays & inside).sum()) - n_before,
                         "after_whole_canvas": int(strays.sum())},
    }
    return report, changed


def comparison_picture(before: np.ndarray, after: np.ndarray, changed: np.ndarray, ox: int, oy: int) -> Image.Image:
    """Before, after, and after greyed with the changed pixels magenta, aligned and at one scale.
    Canvas the other version does not have is tinted blue on the third panel."""
    h, w = after.shape[:2]
    x0, y0 = min(0, ox), min(0, oy)
    uw, uh = max(w, ox + before.shape[1]) - x0, max(h, oy + before.shape[0]) - y0
    old = crop_canvas(before, (x0 - ox, y0 - oy, uw, uh))
    new = crop_canvas(after, (x0, y0, uw, uh))
    grey = np.array(on_checker(new)).mean(-1, keepdims=True).repeat(3, -1) * 0.55 + 100
    had, has = np.zeros((uh, uw), bool), np.zeros((uh, uw), bool)
    had[oy - y0:oy - y0 + before.shape[0], ox - x0:ox - x0 + before.shape[1]] = True
    has[-y0:-y0 + h, -x0:-x0 + w] = True
    grey[had ^ has] = grey[had ^ has] * 0.6 + np.array((60, 120, 255)) * 0.4
    mark = np.zeros((uh, uw), bool)
    mark[-y0:-y0 + h, -x0:-x0 + w] = changed
    grey[mark] = MAGENTA
    s = max(1, min(8, 640 // max(uw, uh)))
    panels = [(f"before {before.shape[1]}x{before.shape[0]}", on_checker(old)),
              (f"after {w}x{h}", on_checker(new)),
              (f"changed (magenta): {int(changed.sum())} px" + ("; blue: canvas of one version only" if (had ^ has).any() else ""), Image.fromarray(np.round(grey).astype(np.uint8)))]
    panels = [(t, im.resize((uw * s, uh * s), Image.NEAREST)) for t, im in panels]
    return sheet([panels] if 3 * uw * s <= 1900 else [[p] for p in panels])
