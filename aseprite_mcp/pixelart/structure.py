"""Structure of a sprite: which pixels are line art, fills, shading, AA...

Every opaque pixel gets a role:

    outline     - line art on the silhouette edge (touches transparency)
    inner_line  - line art inside the sprite (separations, folds, details)
    aa          - in-between tones next to lines (anti-aliasing)
    base        - the main colour of a part
    shadow      - darker tones of a part
    highlight   - lighter tones of a part
    dither      - checkerboard pixels
    detail      - tiny isolated marks (eyes, shines, specks)

Line art is found by shape first: a 1-2 px strip that is clearly darker
than what lies on both sides of it (or transparency on one side), forming
an elongated stroke. On the silhouette edge that is enough, so black,
coloured and shaded outlines are all found. Inside the sprite the strip's
colour must also be a line colour (used mostly as thin strips), so a dark
shading band is not mistaken for line art.
"""
import copy
import hashlib
from collections import Counter

import numpy as np

from . import lint as L
from .color import hue_delta, lightness, rgb_to_hsv

ROLES = ("transparent", "outline", "inner_line", "aa", "base", "shadow", "highlight", "dither", "detail")
ROLE_COLORS = {
    "outline": (230, 30, 30), "inner_line": (255, 140, 0), "aa": (255, 230, 60), "base": (120, 170, 240),
    "shadow": (50, 80, 170), "highlight": (190, 230, 255), "dither": (180, 80, 220), "detail": (40, 200, 90),
}
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]
_N4 = [(0, -1), (-1, 0), (1, 0), (0, 1)]
_N8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def _shifted(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """a moved so that out[y, x] == a[y + dy, x + dx] (fill outside)."""
    h, w = a.shape
    out = np.full_like(a, fill)
    ys = slice(max(0, -dy), min(h, h - dy))
    xs = slice(max(0, -dx), min(w, w - dx))
    ys2 = slice(max(0, dy), min(h, h + dy))
    xs2 = slice(max(0, dx), min(w, w + dx))
    out[ys, xs] = a[ys2, xs2]
    return out


def _label(mask: np.ndarray, conn8: bool = True, link=None) -> np.ndarray:
    """Connected-component labels of a mask (-1 outside it), numpy only.

    Union-find over the neighbour pairs: hook the higher root onto the lower
    one and compress, until no pair spans two roots. A label is the lowest
    pixel index of its component. `link(dx, dy)` may return a bool array
    saying which pixels may join their neighbour at (+dx, +dy).
    """
    h, w = mask.shape
    idx = np.arange(h * w).reshape(h, w)
    ea, eb = [], []
    for dx, dy in (_DIRS if conn8 else _DIRS[:2]):
        ok = mask & _shifted(mask, dx, dy, False)
        if link is not None:
            ok &= link(dx, dy)
        ea.append(idx[ok])
        eb.append(_shifted(idx, dx, dy, 0)[ok])
    a, b = np.concatenate(ea), np.concatenate(eb)
    parent = idx.ravel().copy()
    while a.size:
        ra, rb = parent[a], parent[b]
        span = ra != rb
        a, b, ra, rb = a[span], b[span], ra[span], rb[span]
        np.minimum.at(parent, np.maximum(ra, rb), np.minimum(ra, rb))
        while not (parent[parent] == parent).all():
            parent = parent[parent]
    return np.where(mask, parent.reshape(h, w), -1)


def _components(mask: np.ndarray, conn8: bool = True) -> list[list[tuple[int, int]]]:
    """Connected components of a mask as lists of (y, x), in scan order of their first pixel."""
    lab = _label(mask, conn8)
    ys, xs = np.nonzero(mask)
    out: dict[int, list[tuple[int, int]]] = {}
    for y, x, k in zip(ys.tolist(), xs.tolist(), lab[ys, xs].tolist()):
        out.setdefault(k, []).append((y, x))
    return list(out.values())


def _count_by(lab: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(lab[lab >= 0], minlength=n)


def line_candidates(img: np.ndarray, contrast: float = 0.1, edge_contrast: float = 0.05) -> np.ndarray:
    """Pixels of 1-2 px strips darker than both sides by `contrast` (OKLab L).

    Transparency counts as "lighter", so silhouette outlines (with the lower
    edge_contrast) and strokes on an otherwise empty line-art layer are
    found. Plain edges of a dark fill are not lines: the fill continues on
    the inner side.
    """
    opaque = img[..., 3] > 0
    lum = lightness(img[..., :3]).astype(np.float64)
    LIGHTER = 9.0  # transparency: lighter than anything
    lum_t = np.where(opaque, lum, LIGHTER)
    cand = np.zeros(opaque.shape, dtype=bool)
    # Outside the canvas is unknown, not transparent: repeat the edge, so a
    # full scene does not get a fake outline along the canvas border.
    edge_pad = np.pad(lum_t, 2, mode="edge")
    h, w = lum.shape

    def side(dx, dy):
        """Lightness of the neighbour at (+dx, +dy)."""
        return edge_pad[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]

    for dx, dy in _DIRS:
        a = side(dx, dy)       # one side
        b = side(-dx, -dy)     # other side
        # Against transparency a lower contrast suffices: an outline next to
        # the shadow side of a part is only slightly darker than it.
        need = np.where((a >= LIGHTER) | (b >= LIGHTER), edge_contrast, contrast)
        w1 = (a > lum + need) & (b > lum + need)
        # Two-pixel strips: P and its neighbour Q (in +d) are similar and
        # both darker than what lies beyond them.
        q = side(dx, dy)
        beyond_q = side(2 * dx, 2 * dy)
        pair = (np.abs(q - lum) < 0.06) & (q < LIGHTER)
        need2 = np.where((b >= LIGHTER) | (beyond_q >= LIGHTER), edge_contrast, contrast)
        w2 = pair & (b > lum + need2) & (beyond_q > np.maximum(lum, q) + need2)
        w2_partner = _shifted(w2, -dx, -dy, False)  # mark Q as well
        cand |= w1 | w2 | w2_partner
    return cand & opaque


RIM_CONTRAST = 0.12   # |dL| against the inside that makes a silhouette pixel a rim
RIM_SHARE = 0.7       # ... along this share of the silhouette


def rim_pixels(lum: np.ndarray, opaque: np.ndarray, near_air: np.ndarray) -> np.ndarray:
    """Silhouette pixels that form a rim: lighter OR darker than the inside.

    The test is relative and local: each silhouette pixel is compared with the
    mean of its non-silhouette neighbours, and the rim counts only when
    |dL| >= RIM_CONTRAST holds, with one sign, along >= RIM_SHARE of the
    silhouette. So a
    light rim on a dark sprite is an outline just as a dark one is on a light
    sprite; a silhouette that merely continues its fill inward is not.
    """
    edge = opaque & near_air
    inner = opaque & ~near_air
    total = np.zeros(lum.shape)
    n = np.zeros(lum.shape)
    for dx, dy in _N8:
        total += _shifted(np.where(inner, lum, 0.0), dx, dy, 0.0)
        n += _shifted(inner, dx, dy, False)
    d = lum - total / np.maximum(n, 1)
    for sign in (1, -1):    # a rim is consistently lighter or consistently darker
        rim = edge & (n > 0) & (sign * d >= RIM_CONTRAST)
        if rim.sum() >= RIM_SHARE * max(1, edge.sum()):
            return rim
    return np.zeros_like(edge)


_MEMO: dict = {}


def analyze(img: np.ndarray, contrast: float = 0.1) -> dict:
    """Classify every opaque pixel by role and summarise the structure.

    Returns {"roles": int array (index into ROLES), "lines", "outline"
    (silhouette line pixels: the certain ones), "gaps", "summary": {...}}.
    The last result is memoised by image content, so the many lint checks
    that ask for it share one pass; arrays are read-only.
    """
    sig = (img.shape, hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=16).digest(), contrast)
    if _MEMO.get("sig") != sig:
        _MEMO.update(sig=sig, res=_analyze(img, contrast))
    res = _MEMO["res"]
    return {**res, "gaps": list(res["gaps"]), "summary": copy.deepcopy(res["summary"])}


def _analyze(img: np.ndarray, contrast: float) -> dict:
    h, w = img.shape[:2]
    keys = L._keys(img)
    opaque = keys != -1
    lum = lightness(img[..., :3])
    roles = np.zeros((h, w), dtype=np.int8)
    pad = np.pad(keys, 1, mode="edge")  # the canvas border is not air
    near_air = np.zeros((h, w), dtype=bool)
    for dx, dy in _N4:
        near_air |= pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == -1

    # --- line art: candidate strips (and a consistent rim) that form elongated strokes
    cand = (line_candidates(img, contrast) | rim_pixels(lum, opaque, near_air)) & opaque
    uniq, inv = np.unique(keys[opaque], return_inverse=True)
    # Inside the sprite a strip only counts as line art when its colour is a
    # line colour: one used mostly as thin strips across the sprite. A
    # shading colour that also fills areas makes thin bands that are shading.
    total = np.bincount(inv, minlength=len(uniq))
    strips = np.bincount(inv[cand[opaque]], minlength=len(uniq))
    cand &= near_air | np.isin(keys, uniq[strips >= 0.6 * total])
    lab = _label(cand)
    ys, xs = np.nonzero(cand)
    ls = lab[ys, xs]
    n = h * w
    size = _count_by(lab, n)
    ext = np.zeros(n, dtype=np.int64)
    for c in (ys, xs):
        lo, hi = np.full(n, 10**6), np.full(n, -1)
        np.minimum.at(lo, ls, c)
        np.maximum.at(hi, ls, c)
        ext = np.maximum(ext, hi - lo)
    good = (size >= 4) & (ext >= 3)
    lines = (lab >= 0) & good[np.maximum(lab, 0)]
    # A line pixel touching air only diagonally (a staircase corner) is still the silhouette.
    touches_air = near_air.copy()
    for dx, dy in _DIRS[2:]:
        touches_air |= (pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == -1) | (pad[1 - dy:1 - dy + h, 1 - dx:1 - dx + w] == -1)
    roles[lines & touches_air] = ROLES.index("outline")
    roles[lines & ~touches_air] = ROLES.index("inner_line")

    # --- dither: connected checker areas outside the lines
    dither = L.dither_regions(img) & ~lines
    roles[dither] = ROLES.index("dither")

    # --- anti-aliasing: short runs next to a line, between the line and the fill
    same = np.zeros((h, w), dtype=np.int8)
    near_line = np.full((h, w), np.inf)   # lightness of the darkest 8-neighbour line pixel
    fill_max = np.full((h, w), -np.inf)   # lightest 8-neighbour fill pixel of another colour
    fill = opaque & ~lines
    line_l = np.where(lines, lum, np.inf)
    fill_l = np.where(fill, lum, -np.inf)
    for dx, dy in _N8:
        near_line = np.minimum(near_line, _shifted(line_l, dx, dy, np.inf))
        fill_max = np.maximum(fill_max, np.where(_shifted(keys, dx, dy, -1) != keys, _shifted(fill_l, dx, dy, -np.inf), -np.inf))
    for dx, dy in _N4:
        same += pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == keys
    aa = fill & ~dither & (same <= 1) & np.isfinite(near_line) & np.isfinite(fill_max) \
        & (near_line + 0.03 < lum) & (lum < fill_max - 0.03)
    roles[aa] = ROLES.index("aa")

    # --- parts: same-hue regions separated by lines; base / shadow / highlight
    rest = opaque & (roles == 0)
    hue = np.zeros((h, w))
    grey = np.zeros((h, w), dtype=bool)
    rk, rinv = np.unique(keys[rest], return_inverse=True)
    hsv = np.array([rgb_to_hsv(L._rgb(int(k))) for k in rk]).reshape(-1, 3)
    hue[rest] = hsv[rinv, 0]
    grey[rest] = ((hsv[:, 1] < 12) | (hsv[:, 2] < 12))[rinv]

    def link(dx, dy):
        g, hn = _shifted(grey, dx, dy, False), _shifted(hue, dx, dy, 0.0)
        d = (hn - hue + 180) % 360 - 180
        return (g == grey) & (grey | (np.abs(d) <= 25)) & _shifted(rest, dx, dy, False)

    plab = _label(rest, conn8=False, link=link)
    psize = _count_by(plab, n)
    tiny = rest & (psize[np.maximum(plab, 0)] <= 2)
    roles[tiny] = ROLES.index("detail")
    parts = rest & ~tiny
    part_info = []
    if parts.any():
        pk = np.unique(keys[parts])
        kidx = np.searchsorted(pk, keys)
        pairs, cnt = np.unique(plab[parts] * len(pk) + kidx[parts], return_counts=True)
        owner, kk = pairs // len(pk), pairs % len(pk)
        order = np.lexsort((-cnt, owner))           # per part: most common colour first
        first = order[np.r_[True, owner[order][1:] != owner[order][:-1]]]
        base_key = np.zeros(n, dtype=np.int64)
        base_key[owner[first]] = pk[kk[first]]
        tones = np.bincount(owner, minlength=n)
        pk_l = lightness(np.array([L._rgb(int(k)) for k in pk]))
        base_l = np.zeros(n)
        base_l[owner[first]] = pk_l[kk[first]]
        pl = np.maximum(plab, 0)
        is_base = keys == base_key[pl]
        roles[parts & (is_base | (np.abs(lum - base_l[pl]) <= 0.02))] = ROLES.index("base")
        roles[parts & ~is_base & (lum < base_l[pl] - 0.02)] = ROLES.index("shadow")
        roles[parts & ~is_base & (lum > base_l[pl] + 0.02)] = ROLES.index("highlight")
        py, px = np.nonzero(parts)
        pp = plab[py, px]
        box = []
        for c in (px, py):
            lo, hi = np.full(n, 10**6), np.full(n, -1)
            np.minimum.at(lo, pp, c)
            np.maximum.at(hi, pp, c)
            box += [lo, hi]
        for p in owner[first]:
            part_info.append({"base": L.rgb_to_hex(L._rgb(int(base_key[p]))), "pixels": int(psize[p]),
                              "tones": int(tones[p]),
                              "bbox": [int(box[0][p]), int(box[2][p]), int(box[1][p] - box[0][p] + 1),
                                       int(box[3][p] - box[2][p] + 1)]})
    part_info.sort(key=lambda p: -p["pixels"])

    # --- summary
    edge = opaque & near_air
    n_edge = int(edge.sum())
    outline_mask = roles == ROLES.index("outline")
    line_px = int(lines.sum())
    coverage = float((edge & outline_mask).sum() / n_edge) if n_edge else 0.0
    line_cols = Counter(int(k) for k in keys[lines])
    # Line width: share of line pixels not inside a 2x2 block of line pixels.
    width1 = L._thin_ratio(lines) if line_px else 0.0
    gaps = [(int(x), int(y)) for y, x in zip(*np.nonzero(edge & ~outline_mask))] if coverage >= 0.6 else []
    counts = {r: int((roles == i).sum()) for i, r in enumerate(ROLES) if i}
    total_px = max(1, int(opaque.sum()))
    summary = {
        "has_outline": coverage >= 0.6,
        "outline_coverage": round(coverage, 2),
        "outline_gaps": len(gaps),
        "inner_line_share": round(counts["inner_line"] / total_px, 3),
        "line_width": "1px" if width1 >= 0.85 else "mixed 1-2px" if width1 >= 0.5 else "2px+",
        "line_width_1px_share": round(width1, 2),
        "line_colors": [{"color": L.rgb_to_hex(L._rgb(k)), "pixels": n} for k, n in line_cols.most_common(6)],
        "role_pixels": counts,
        "parts": part_info[:12],
        "part_count": len(part_info),
    }
    for a in (roles, lines, outline_mask):
        a.flags.writeable = False
    return {"roles": roles, "lines": lines, "outline": outline_mask, "gaps": gaps, "summary": summary}


def role_mask(result: dict, *names: str) -> np.ndarray:
    idx = [ROLES.index(n) for n in names]
    return np.isin(result["roles"], idx)


def role_image(img: np.ndarray, result: dict) -> np.ndarray:
    """RGBA map with one flat colour per role (transparent stays clear)."""
    out = np.zeros_like(img)
    for i, name in enumerate(ROLES):
        if i == 0:
            continue
        out[result["roles"] == i] = (*ROLE_COLORS[name], 255)
    return out


# ------------------------------------------------------- operations

def _fill_from_neighbours(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace masked pixels by the most common unmasked neighbour colour,
    growing inward so 2-px lines fill too. Pixels with only transparency
    around become transparent."""
    out = img.copy()
    todo = mask.copy()
    keys = L._keys(img)
    h, w = mask.shape
    for _ in range(4):
        if not todo.any():
            break
        done = []
        for y, x in zip(*np.nonzero(todo)):
            cands = [int(keys[y + dy, x + dx]) for dx, dy in _N4
                     if 0 <= y + dy < h and 0 <= x + dx < w and not todo[y + dy, x + dx]]
            opaque = [k for k in cands if k != -1]
            if opaque:
                k = Counter(opaque).most_common(1)[0][0]
                done.append((y, x, k))
            elif cands:
                done.append((y, x, -1))
        for y, x, k in done:
            out[y, x] = 0 if k == -1 else (*L._rgb(k), k & 255)
            keys[y, x] = k
            todo[y, x] = False
    out[todo] = 0
    return out


def split_lineart(img: np.ndarray, include_aa: bool = False):
    """(lineart, rest): line pixels on their own, and the art with the line
    pixels filled from the neighbouring colours (flats + shading)."""
    res = analyze(img)
    mask = res["lines"].copy()
    if include_aa:
        mask |= res["roles"] == ROLES.index("aa")
    lineart = np.zeros_like(img)
    lineart[mask] = img[mask]
    return lineart, _fill_from_neighbours(img, mask), res


def recolor_lineart(img: np.ndarray, mode: str = "colored", color=None, which: str = "all"):
    """Recolour detected line art.

    colored - each line pixel takes the darkest shade of the part it borders
              (coloured line art: softer, more modern)
    tinted  - one tinted near-black matched to the sprite instead of black
    single  - one given colour
    which: all, outline or inner.
    """
    from .color import suggest_outline
    from .draw import _part_dark
    if mode not in ("colored", "tinted", "single"):
        raise ValueError("mode must be colored, tinted or single")
    if which not in ("all", "outline", "inner"):
        raise ValueError("which must be all, outline or inner")
    res = analyze(img)
    names = {"all": ("outline", "inner_line"), "outline": ("outline",), "inner": ("inner_line",)}[which]
    mask = role_mask(res, *names)
    keys = L._keys(img)
    fill = (keys != -1) & ~res["lines"]
    palette = [L._rgb(int(k)) for k in np.unique(keys[fill])]
    counts = Counter(int(k) for k in keys[keys != -1])
    out = img.copy()
    h, w = mask.shape
    if mode == "single":
        if color is None:
            raise ValueError("single mode needs a colour")
        target = tuple(color[:3])
    elif mode == "tinted":
        target = suggest_outline([(L._rgb(k), n) for k, n in counts.items()])
    changed = 0
    for y, x in zip(*np.nonzero(mask)):
        if mode == "colored":
            near = Counter(int(keys[y + dy, x + dx]) for dx, dy in _N8
                           if 0 <= y + dy < h and 0 <= x + dx < w and fill[y + dy, x + dx])
            if not near:
                continue
            rgb = _part_dark(L._rgb(near.most_common(1)[0][0]), palette)
        else:
            rgb = target
        out[y, x, :3] = rgb
        changed += 1
    return out, changed
