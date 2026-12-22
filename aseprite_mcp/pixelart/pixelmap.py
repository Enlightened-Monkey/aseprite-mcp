"""Pixel maps: a text grid an agent can read and write, one character per pixel.

Pure numpy/Pillow on RGBA uint8 arrays (H, W, 4) in sprite-global coordinates,
so every function is testable without Aseprite. The tools in
tools/pixel_map.py do the file I/O and call these.

Conventions: '.' is a fully transparent pixel; a space (the "keep" character)
means "leave this pixel alone" when writing. Colours are "#rrggbb" (opaque) or
"#rrggbbaa". Errors are ValueError with a message meant for the calling agent.
"""
import json
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from . import draw

MAX_SIDE = 96       # largest region per read, so a map fits in a model's attention
MAX_COLOURS = 90
MAX_OUTPUT = 2400   # px per side of a rendered view
AIR = (0, 0, 0, 0)

# Letters first (easy to tell apart), then digits, then symbols. Leaves out
# '.', ' ' and the two characters that need escaping in JSON.
CHARS = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
         "#@%&*+=-~:;!?$^_,<>()[]{}|/'`")


# ------------------------------------------------------------- colours

def parse_color(value) -> tuple[int, int, int, int]:
    """'#rgb', '#rgba', '#rrggbb', '#rrggbbaa' or 'transparent' -> RGBA."""
    s = str(value).strip().lower()
    if s in ("transparent", "none", "erase", "clear"):
        return AIR
    h = s.lstrip("#")
    if len(h) in (3, 4):
        h = "".join(c * 2 for c in h)
    if len(h) not in (6, 8) or any(c not in "0123456789abcdef" for c in h):
        raise ValueError(f"invalid colour {value!r}; use #rrggbb or #rrggbbaa")
    v = [int(h[i:i + 2], 16) for i in range(0, len(h), 2)]
    return v[0], v[1], v[2], v[3] if len(v) == 4 else 255


def color_hex(c) -> str:
    return "#{:02x}{:02x}{:02x}".format(*c[:3]) + ("" if c[3] == 255 else f"{c[3]:02x}")


def _norm(img: np.ndarray) -> np.ndarray:
    """Every fully transparent pixel becomes (0,0,0,0) so equal means equal."""
    return np.where(img[..., 3:4] > 0, img, 0).astype(np.uint8)


def _pack(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.int64)
    return (a[..., 0] << 24) | (a[..., 1] << 16) | (a[..., 2] << 8) | a[..., 3]


def _lightness(key: int) -> float:
    """Perceived lightness of a packed colour (Rec. 709 luma), for ordering."""
    return 0.2126 * (key >> 24 & 255) + 0.7152 * (key >> 16 & 255) + 0.0722 * (key >> 8 & 255)


def _key(rgba) -> int:
    return rgba[0] << 24 | rgba[1] << 16 | rgba[2] << 8 | rgba[3]


def changed_mask(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return (_norm(before) != _norm(after)).any(-1)


# ------------------------------------------------------------- regions

def clip_region(img: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    """Clip a box to the canvas -> (x0, y0, x1, y1), end exclusive."""
    if w <= 0 or h <= 0:
        raise ValueError("width and height must be > 0")
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"region x={x} y={y} {w}x{h} is outside the {W}x{H} canvas")
    return x0, y0, x1, y1


def parse_box(value) -> tuple[int, int, int, int]:
    """'x,y,w,h' or [x,y,w,h] -> ints."""
    try:
        v = json.loads(value) if isinstance(value, str) and value.strip().startswith("[") else value
        parts = v if isinstance(v, (list, tuple)) else str(v).replace(" ", "").split(",")
        x, y, w, h = (int(p) for p in parts)
    except (ValueError, TypeError):
        raise ValueError(f"region must be 'x,y,w,h' (got {value!r})") from None
    return x, y, w, h


# ------------------------------------------------------------- read

def parse_palette(value) -> dict[str, tuple]:
    """A legend returned by read_pixel_map ({char: hex}, as JSON or dict) -> {char: RGBA}."""
    if not value:
        return {}
    try:
        data = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as e:
        raise ValueError(f"palette is not valid JSON ({e}); pass a {{char: hex}} object") from None
    if isinstance(data, dict) and isinstance(data.get("palette", data.get("legend")), dict):
        data = data.get("palette", data.get("legend"))
    if not isinstance(data, dict):
        raise ValueError("palette must be a {char: hex} object")
    out = {}
    for ch, col in data.items():
        if len(ch) != 1 or ch not in CHARS:
            raise ValueError(f"palette key {ch!r} is not a single legend character")
        out[ch] = parse_color(col)
    if len(set(out.values())) != len(out):
        raise ValueError("palette maps two characters to the same colour")
    return out


def _ruler(x0: int, x1: int, pad: str) -> list[str]:
    tens = [" "] * (x1 - x0)
    for x in range(x0, x1):
        label = str(x)
        # label starts at its column; the first one is shown only when it cannot hit the next
        if x % 10 == 0 or (x == x0 and 10 - x % 10 > len(label)):
            for i, c in enumerate(label):
                if x - x0 + i < len(tens):
                    tens[x - x0 + i] = c
    ones = "".join(str(x % 10) for x in range(x0, x1))
    return [f"{pad}|{''.join(tens)}", f"{pad}|{ones}"]


def read_map(img: np.ndarray, x: int, y: int, w: int, h: int, palette=None, name: str = "") -> str:
    """The region as a text grid with rulers, a legend and a palette to pass back."""
    if w > MAX_SIDE or h > MAX_SIDE:
        raise ValueError(f"region {w}x{h} is larger than {MAX_SIDE}x{MAX_SIDE}; "
                         "read it in tiles (change x/y)")
    x0, y0, x1, y1 = clip_region(img, x, y, w, h)
    keys = _pack(_norm(img[y0:y1, x0:x1]))
    uniq, inv, counts = np.unique(keys.ravel(), return_inverse=True, return_counts=True)
    colours = sorted(((int(k), int(c)) for k, c in zip(uniq, counts) if k), key=lambda kc: (-kc[1], kc[0]))
    if len(colours) > MAX_COLOURS:
        raise ValueError(f"region has {len(colours)} distinct colours; the limit is {MAX_COLOURS} per call. "
                         "Read a smaller region or reduce the palette first (cleanup_sprite)")
    palette = palette or {}
    pal = {v: ch for ch, v in palette.items()}
    present = {k for k, _ in colours}
    absent = [ch for ch, v in palette.items() if _key(v) not in present]
    # Letters follow the colour, not the region: the colours of the WHOLE sprite ordered by colour value
    # (lightness, then packed value) take the free characters in turn, so two reads of one sprite agree.
    # Only colours beyond the characters available fall back to the order of this region.
    taken = [c for c in CHARS if c not in palette]
    all_keys = np.unique(_pack(_norm(img)).ravel())
    ranked = sorted((int(k) for k in all_keys if k), key=lambda k: (_lightness(k), k))
    stable = {k: ch for k, ch in zip((k for k in ranked if k not in {_key(v) for v in palette.values()}), taken)}
    spare = iter([c for c in taken if c not in {stable[k] for k, _ in colours if k in stable}] + absent)
    legend, key_char, reused = {}, {0: "."}, []
    for k, c in colours:
        rgba = (k >> 24 & 255, k >> 16 & 255, k >> 8 & 255, k & 255)
        ch = pal.get(rgba) or stable.get(k) or next(spare)
        if ch in absent:
            reused.append(ch)
        legend[ch] = (rgba, c)
        key_char[k] = ch
    lut = np.array([key_char[int(k)] for k in uniq], dtype="<U1")
    grid = lut[inv.reshape(keys.shape)]
    pw = len(str(y1 - 1))
    lines = [f"pixel map {name} x={x0}..{x1 - 1} y={y0}..{y1 - 1} ({x1 - x0}x{y1 - y0}) canvas {img.shape[1]}x{img.shape[0]}"]
    if (x0, y0, x1 - x0, y1 - y0) != (x, y, w, h):
        lines.append(f"(requested x={x} y={y} {w}x{h}; clipped to the canvas)")
    lines += _ruler(x0, x1, " " * pw)
    lines += [f"{y0 + i:>{pw}}|{''.join(row)}" for i, row in enumerate(grid)]
    lines.append("")
    lines.append("legend ('.' = transparent; rows are the part after '|'):")
    lines += [f"  {ch}  {color_hex(rgba)}  {n} px" for ch, (rgba, n) in legend.items()]
    if reused:
        lines.append(f"note: palette characters {''.join(reused)} were absent here and are reused for new colours")
    lines.append("palette (pass back as palette= to keep characters stable): "
                 + json.dumps({ch: color_hex(rgba) for ch, (rgba, _) in legend.items()}))
    return "\n".join(lines)


# ------------------------------------------------------------- write

def apply_map(img: np.ndarray, x: int, y: int, rows, legend, keep: str = " ") -> np.ndarray:
    """Paint a text grid onto a copy of img; nothing is changed unless every check passes."""
    if isinstance(rows, str):
        rows = rows.split("\n")
    if isinstance(legend, str):
        try:
            legend = json.loads(legend)
        except json.JSONDecodeError as e:
            raise ValueError(f"legend is not valid JSON ({e})") from None
    if not rows or not isinstance(legend, dict) or not all(isinstance(r, str) for r in rows):
        raise ValueError("rows must be a non-empty list of strings and legend a {char: hex} object")
    if len(keep) != 1:
        raise ValueError("keep must be exactly one character (default: a space)")
    colours = {}
    for ch, col in legend.items():
        if len(ch) != 1:
            raise ValueError(f"legend key {ch!r} must be a single character")
        if ch == "." or ch == keep:
            raise ValueError(f"legend key {ch!r} is reserved ('.' erases, {keep!r} keeps the pixel)")
        colours[ch] = parse_color(legend[ch])
    width = len(rows[0])
    bad = [i for i, r in enumerate(rows) if len(r) != width]
    if bad:
        raise ValueError(f"rows must have equal width: row 0 has {width} characters but row {bad[0]} has "
                         f"{len(rows[bad[0]])} ({len(bad)} rows differ). Pad with the keep character {keep!r}")
    if width == 0:
        raise ValueError("rows are empty")
    unknown = [(i, j, c) for i, r in enumerate(rows) for j, c in enumerate(r)
               if c not in colours and c not in (".", keep)]
    if unknown:
        shown = ", ".join(f"row {i} col {j} {c!r}" for i, j, c in unknown[:8])
        raise ValueError(f"{len(unknown)} characters are not in the legend: {shown}"
                         + (" ..." if len(unknown) > 8 else ""))
    H, W = img.shape[:2]
    if x < 0 or y < 0 or x + width > W or y + len(rows) > H:
        raise ValueError(f"map {width}x{len(rows)} at x={x} y={y} does not fit the {W}x{H} canvas")
    grid = np.array([list(r) for r in rows])
    out = img.copy()
    box = out[y:y + len(rows), x:x + width]  # a view
    box[grid == "."] = AIR
    for ch, rgba in colours.items():
        box[grid == ch] = rgba
    return out


# ------------------------------------------------------------- replace colours

def flood(allowed: np.ndarray, sx: int, sy: int) -> np.ndarray:
    """4-connected area of True cells in `allowed` that contains (sx, sy)."""
    out = np.zeros_like(allowed)
    if not allowed[sy, sx]:
        return out
    h, w = allowed.shape
    todo = deque([(sx, sy)])
    out[sy, sx] = True
    while todo:
        cx, cy = todo.popleft()
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < w and 0 <= ny < h and allowed[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                todo.append((nx, ny))
    return out


def replace_colors(img: np.ndarray, box, mapping, seed=None) -> tuple[np.ndarray, dict]:
    """Exact colour remap inside a box (x, y, w, h) or inside the area connected to seed (x, y).

    Colours match exactly: '#rrggbb' means opaque, '#rrggbbaa' includes alpha,
    'transparent' matches empty pixels. The connected area spreads over
    4-neighbours whose colour is a key of the mapping, and stays inside the box.
    Returns (new image, {old hex: pixels changed}).
    """
    if isinstance(mapping, str):
        try:
            mapping = json.loads(mapping)
        except json.JSONDecodeError as e:
            raise ValueError(f"mapping is not valid JSON ({e})") from None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError('mapping must be a non-empty {"#old": "#new"} object')
    pairs = {_key(parse_color(k)): parse_color(v) for k, v in mapping.items()}
    x0, y0, x1, y1 = clip_region(img, *box)
    keys = _pack(_norm(img[y0:y1, x0:x1]))
    hit = np.isin(keys, list(pairs))
    if seed:
        sx, sy = seed[0] - x0, seed[1] - y0
        if not (0 <= sx < x1 - x0 and 0 <= sy < y1 - y0):
            raise ValueError(f"connected_from {tuple(seed)} is outside the region")
        if not hit[sy, sx]:
            raise ValueError(f"the pixel at {tuple(seed)} has a colour that is not in the mapping")
        hit = flood(hit, sx, sy)
    out = img.copy()
    box_view = out[y0:y1, x0:x1]
    counts = {}
    for k, new in pairs.items():
        m = hit & (keys == k)
        if m.any():
            box_view[m] = new
            counts[color_hex((k >> 24 & 255, k >> 16 & 255, k >> 8 & 255, k & 255))] = int(m.sum())
    return out, counts


# ------------------------------------------------------------- batch painting

def _int(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise ValueError(f"{what} must be a whole number (got {v!r})")
    return int(v)


def _pt(v) -> tuple[int, int]:
    if isinstance(v, dict):
        v = (v.get("x"), v.get("y"))
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ValueError(f"point must be [x, y] (got {v!r})")
    return _int(v[0], "x"), _int(v[1], "y")


def _pts(op, minimum: int) -> list[tuple[int, int]]:
    pts = [_pt(p) for p in op.get("points", [])]
    if len(pts) < minimum:
        raise ValueError(f"'{op['op']}' needs at least {minimum} points")
    return pts


def _set(img: np.ndarray, pts, rgba) -> int:
    """Write points that lie on the canvas; returns how many."""
    H, W = img.shape[:2]
    pts = [(x, y) for x, y in pts if 0 <= x < W and 0 <= y < H]
    for x, y in pts:
        img[y, x] = rgba
    return len(pts)


def _polygon_mask(shape, pts) -> np.ndarray:
    """Pixels whose centre lies inside the polygon (even-odd rule), plus its boundary pixels."""
    H, W = shape
    mask = np.zeros(shape, bool)
    ys = np.arange(H) + 0.5
    cross = [[] for _ in range(H)]
    for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]):
        if ya == yb:
            continue
        lo, hi = sorted((ya + 0.5, yb + 0.5))
        for r in np.nonzero((ys >= lo) & (ys < hi))[0]:
            cross[r].append((xa + 0.5) + (ys[r] - (ya + 0.5)) / (yb - ya) * (xb - xa))
    for r, xs in enumerate(cross):
        xs.sort()
        for a, b in zip(xs[::2], xs[1::2]):
            mask[r, max(0, int(np.ceil(a - 0.5))):max(0, min(W, int(np.ceil(b - 0.5))))] = True
    for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]):
        for px, py in draw.line_points(xa, ya, xb, yb):
            if 0 <= px < W and 0 <= py < H:
                mask[py, px] = True
    return mask


def _boundary(pts) -> list[tuple[int, int]]:
    return [p for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]) for p in draw.line_points(xa, ya, xb, yb)]


def _run_op(img: np.ndarray, op) -> int:
    if not isinstance(op, dict) or "op" not in op:
        raise ValueError('each op must be an object with an "op" field')
    kind = op["op"]
    if "color" not in op:
        raise ValueError("missing 'color'")
    rgba = parse_color(op["color"])
    H, W = img.shape[:2]
    if kind in ("pixel", "fill"):
        x, y = _int(op.get("x"), "x"), _int(op.get("y"), "y")
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"({x},{y}) is outside the {W}x{H} canvas")
        if kind == "pixel":
            return _set(img, [(x, y)], rgba)
        keys = _pack(_norm(img))
        area = flood(keys == keys[y, x], x, y)
        n = int((area & (_norm(img) != np.array(rgba, np.uint8)).any(-1)).sum())
        img[area] = rgba
        return n
    if kind == "pixels":
        pts = _pts(op, 1)
        bad = [p for p in pts if not (0 <= p[0] < W and 0 <= p[1] < H)]
        if bad:
            raise ValueError(f"{bad[0]} is outside the {W}x{H} canvas")
        return _set(img, pts, rgba)
    if kind == "line":
        a, b = _pt([op.get("x0"), op.get("y0")]), _pt([op.get("x1"), op.get("y1")])
        return _set(img, draw.line_points(*a, *b), rgba)
    if kind == "polyline":
        pts = _pts(op, 2)
        if op.get("closed"):
            pts = pts + [pts[0]]
        return _set(img, [p for a, b in zip(pts, pts[1:]) for p in draw.line_points(*a, *b)], rgba)
    if kind == "curve":
        return _set(img, draw.curve_points(_pts(op, 2)), rgba)
    if kind == "polygon":
        pts = _pts(op, 3)
        mask = _polygon_mask((H, W), pts)
        img[mask] = rgba
        n = int(mask.sum())
        if op.get("outline"):
            _set(img, _boundary(pts), parse_color(op["outline"]))
        return n
    raise ValueError(f"unknown op {kind!r}; use pixel, pixels, line, polyline, curve, polygon or fill")


def paint(img: np.ndarray, ops) -> tuple[np.ndarray, list[int]]:
    """Run ops in order on a copy (later ops see earlier ones). Returns (image, pixels touched per op)."""
    if isinstance(ops, str):
        try:
            ops = json.loads(ops)
        except json.JSONDecodeError as e:
            raise ValueError(f"ops_json is not valid JSON ({e})") from None
    if not isinstance(ops, list) or not ops:
        raise ValueError("ops_json must be a non-empty JSON list of ops")
    if len(ops) > 2000:
        raise ValueError("at most 2000 ops per call")
    out, touched = img.copy(), []
    for i, op in enumerate(ops):
        try:
            touched.append(_run_op(out, op))
        except (ValueError, TypeError, KeyError) as e:
            raise ValueError(f"op {i}: {e}") from None
    return out, touched


# ------------------------------------------------------------- views

def _crop(img: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Region of img, padded with transparent where it lies outside the image."""
    out = np.zeros((h, w, 4), np.uint8)
    H, W = img.shape[:2]
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if sx0 < sx1 and sy0 < sy1:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def auto_scale(w: int, h: int) -> int:
    return max(1, min(32, 640 // max(w, h)))


def _panel(crop: np.ndarray, x0: int, y0: int, s: int, grid: bool) -> Image.Image:
    """Nearest-neighbour zoom on a neutral checker, optional pixel and 8-px grid."""
    h, w = crop.shape[:2]
    cell = max(2, s // 2)
    yy, xx = np.mgrid[0:h * s, 0:w * s]
    bg = np.where(((xx // cell + yy // cell) % 2)[..., None] == 0, 188, 156).astype(np.float64)
    up = np.repeat(np.repeat(crop, s, 0), s, 1).astype(np.float64)
    a = up[..., 3:4] / 255
    rgb = up[..., :3] * a + bg * (1 - a)
    if grid:
        edge_x, edge_y = xx % s == 0, yy % s == 0
        major_x = edge_x & (((xx // s) + x0) % 8 == 0)
        major_y = edge_y & (((yy // s) + y0) % 8 == 0)
        for m, k in (((edge_x | edge_y) if s >= 6 else None, 0.18), ((major_x | major_y), 0.5)):
            if m is not None:
                rgb[m] = rgb[m] * (1 - k) + np.array([30, 60, 140]) * k
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def render_view(panels, x: int, y: int, w: int, h: int, scale: int = 0, grid: bool = True) -> Image.Image:
    """Zoomed region(s) side by side: [(title, image), ...] cropped to the same box.

    Titles sit in a banner and coordinate numbers in a gutter above and left of
    each panel, so no text is ever drawn over pixels. Ticks mark every 8th
    sprite coordinate; numbers are thinned so they never overlap.
    """
    s = scale if scale > 0 else auto_scale(w, h)
    gut_l, gut_t, banner, gap = 7 * len(str(y + h)) + 6, 14, 16, 12
    pw, ph = w * s, h * s
    width = gap + len(panels) * (gut_l + pw + gap)
    if max(width, banner + gut_t + ph) > MAX_OUTPUT:
        raise ValueError(f"the view would be {width}x{banner + gut_t + ph}px; the limit is {MAX_OUTPUT}. "
                         "Use a smaller scale or region")
    sheet = Image.new("RGB", (width, banner + gut_t + ph + gap), (246, 246, 246))
    d = ImageDraw.Draw(sheet)
    every = 8 * max(1, -(-34 // (8 * s)))  # label step in sprite px: labels at least ~34 px apart
    ox = gap
    for title, im in panels:
        d.text((ox, 2), title, fill=(0, 0, 0))
        px0, py0 = ox + gut_l, banner + gut_t
        sheet.paste(_panel(_crop(im, x, y, w, h), x, y, s, grid), (px0, py0))
        for gx in range(x, x + w):
            if gx % 8 == 0:
                d.line([(px0 + (gx - x) * s, py0 - 5), (px0 + (gx - x) * s, py0 - 1)], fill=(60, 60, 60))
                if gx % every == 0:
                    d.text((px0 + (gx - x) * s + 2, py0 - gut_t), str(gx), fill=(0, 0, 0))
        for gy in range(y, y + h):
            if gy % 8 == 0:
                d.line([(px0 - 5, py0 + (gy - y) * s), (px0 - 1, py0 + (gy - y) * s)], fill=(60, 60, 60))
                if gy % every == 0:
                    d.text((ox, py0 + (gy - y) * s + 1), str(gy), fill=(0, 0, 0))
        ox += gut_l + pw + gap
    return sheet
