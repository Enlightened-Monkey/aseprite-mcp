"""Find the camera of a sprite from its long straight edges and flat round things, and check edges against a camera.

An edge is a run of boundary points between two pixels that differ clearly in tone (or in opacity), so
a dark 1-px line gives two boundaries that are merged into its centre line. Straight edges are found by a
vectorised Hough vote over slope and offset, then followed along the line (small gaps allowed) and refitted.
Curves are refused by their sagitta, so an arch is never listed as a straight edge.

Image slopes are dy/dx with y down: an edge receding right goes up to the right (negative), one receding
left has a positive slope. See camera.py for how those relate to elevation and yaw.
"""
from __future__ import annotations

import math

import numpy as np

from .camera import Camera
from .clusters import _label
from .color import oklab
from .lint import _keys

TONE = 0.05          # OKLab distance that makes a border between two tones
MIN_LEN = 14         # shortest edge that counts as long
FLAT = 2.5           # degrees from horizontal / vertical under which an edge is not receding
_BIN = 0.25          # offset bin of the vote, px
_TOL = 0.7           # how far a boundary point may lie from its line, px
_SAGITTA = 0.6       # largest bow of a straight edge, px
MAX_WINDOW = 12.0    # degrees steeper than a camera slope in which an edge counts as that family (arch rims and corners sit there)
TONE_JUMP = 0.14      # OKLab change of the colour on a side of an edge that ends the edge
FLATTER_WINDOW = 18.0  # and flatter: planks drawn too flat are the usual error


def parse_region(region: str, shape) -> tuple[int, int, int, int]:
    """'x,y,w,h' -> (x0, y0, x1, y1) inside the image; '' is the whole image."""
    h, w = shape[:2]
    if not str(region).strip():
        return 0, 0, w, h
    try:
        x, y, rw, rh = (int(float(v)) for v in str(region).strip("[] ").split(","))
    except ValueError:
        raise ValueError("region must be 'x,y,width,height'") from None
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + rw), min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("region is outside the image")
    return x0, y0, x1, y1


def boundary_points(img: np.ndarray, tone: float = TONE) -> tuple[np.ndarray, np.ndarray]:
    """Points between two pixels of clearly different tone: (x, y+.5, side) between vertical neighbours, (x+.5, y, side)
    between horizontal ones. `side` tells which way the tone steps (0 lighter after, 1 darker after, 2 opaque after,
    3 transparent after): a real edge keeps its side along its whole length, texture does not. Six more columns hold the
    OKLab colour of the pixel before and of the pixel after (0 for a transparent one): a run is cut where these change."""
    opaque = img[..., 3] > 0
    lab = oklab(img[..., :3])

    def side(ao, bo, al, bl):
        both = ao & bo
        big = np.linalg.norm(al - bl, axis=-1) > tone
        cls = np.where(both, np.where(bl[..., 0] >= al[..., 0], 0, 1), np.where(bo, 2, 3))
        return np.where(both & ~big, -1, np.where(ao | bo, cls, -1))

    sv = side(opaque[:-1], opaque[1:], lab[:-1], lab[1:])
    sh = side(opaque[:, :-1], opaque[:, 1:], lab[:, :-1], lab[:, 1:])
    (yv, xv), (yh, xh) = np.nonzero(sv >= 0), np.nonzero(sh >= 0)
    lab = np.where(opaque[..., None], lab, 0.0)
    cv = np.concatenate([lab[:-1][yv, xv], lab[1:][yv, xv]], 1)
    ch = np.concatenate([lab[:, :-1][yh, xh], lab[:, 1:][yh, xh]], 1)
    return (np.column_stack([xv, yv + 0.5, sv[yv, xv], cv]).astype(float), np.column_stack([xh + 0.5, yh, sh[yh, xh], ch]).astype(float))


def _by_column(u: np.ndarray, v: np.ndarray):
    """Point number by (column, row), so that those near a line are found without reading all of them.
    u are whole numbers and v lie a whole number of px apart, one point per place (boundary_points)."""
    u0, v0 = int(u.min()), float(v.min())
    ui, vi = u.astype(np.int64) - u0, np.rint(v - v0).astype(np.int64)
    ncol, tall = int(ui.max()) + 1, int(vi.max()) + 5      # two spare rows of -1 at each end of a column
    table = np.full(ncol * tall, -1, np.int64)
    table[ui * tall + vi + 2] = np.arange(len(u))
    return table, np.arange(ncol) * tall, tall, np.arange(u0, u0 + ncol, dtype=float), v0


def _line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares y = s*x + b."""
    xm, ym = x.sum() / len(x), y.sum() / len(y)
    dx = x - xm
    s = float(dx @ (y - ym)) / float(dx @ dx)
    return s, float(ym - s * xm)


def _bend(x: np.ndarray, y: np.ndarray) -> float:
    """Quadratic coefficient of the least-squares parabola (x centred on its mean)."""
    xx = float(x @ x)
    z = x * x - xx / len(x) - (float((x * x) @ x) / xx) * x
    zz = float(z @ z)
    return float(z @ y) / zz if zz > 1e-9 else 0.0


def _fit_run(u, v, s, b, alive, max_gap, grid, tol=_TOL):
    """Collect the live points near the line, keep its longest run, refit by least squares."""
    table, base, tall, cols, v0 = grid
    low = np.ceil(s * cols + (b - v0 - tol - 1e-6)).astype(np.int64) + 2
    low = base + np.minimum(np.maximum(low, 0), tall - 2)   # a band of 2 * tol < 2 holds two rows of a column at most
    at = np.empty(2 * len(low), np.int64)
    at[0::2], at[1::2] = low, low + 1
    idx = table[at]
    idx = idx[idx >= 0]
    idx = idx[alive[idx] & (np.abs(v[idx] - s * u[idx] - b) <= tol)]
    if idx.size < 2:
        return None
    c = u[idx]                                          # idx is in column order here
    cut = np.flatnonzero(c[1:] - c[:-1] > max_gap + 1) + 1
    if cut.size:                                        # keep the longest run (gaps up to max_gap columns)
        first, end = np.concatenate(([0], cut)), np.concatenate((cut, [len(c)]))
        i = int((c[end - 1] - c[first]).argmax())
        idx, c = idx[first[i]:end[i]], c[first[i]:end[i]]
    if idx.size < 2 or c[-1] == c[0]:
        return None
    idx = np.sort(idx)
    s, b = _line(u[idx], v[idx])
    return s, b, idx


class _Peak:
    """First largest cell of an array whose cells only ever decrease: block maxima stay upper bounds,
    so only the block that looks largest is read again (the whole array every time was most of the run)."""

    def __init__(self, flat: np.ndarray, size: int = 1024):
        self.flat, self.size = flat, size
        self.top = np.maximum.reduceat(flat, np.arange(0, len(flat), size))

    def find(self) -> int:
        while True:
            j = int(self.top.argmax())
            block = self.flat[j * self.size:(j + 1) * self.size]
            i = int(block.argmax())
            if block[i] == self.top[j]:
                return j * self.size + i
            self.top[j] = block[i]


def _sweep(u, v, min_len, step=0.01, max_gap=4, max_segments=500):
    """Straight runs v = s*u + b with |s| <= 1 in a point set with integer-ish u; each as an index array."""
    n = len(u)
    if n < min_len:
        return []
    slopes = np.arange(-1, 1 + 1e-9, step)
    b = v[None, :] - slopes[:, None] * u[None, :]
    k = np.floor(b / _BIN).astype(np.int64)
    kmin = int(k.min()) - 3
    k -= kmin
    nb = int(k.max()) + 5
    flat = np.arange(len(slopes))[:, None] * nb + k
    acc = np.bincount(flat.ravel(), minlength=len(slopes) * nb).reshape(len(slopes), nb)
    win = sum(np.roll(acc, d, 1) for d in range(-2, 3))   # votes of a bin and its two neighbours each side; kept up to date below
    peak = _Peak(win.ravel())
    grid = _by_column(u, v)
    alive = np.ones(n, bool)
    out = []
    for _ in range(max_segments * 6):
        si, bi = divmod(peak.find(), nb)
        if win[si, bi] < min_len:
            break
        s0, b0 = slopes[si], (bi + kmin + 0.5) * _BIN
        fit = _fit_run(u, v, s0, b0, alive, max_gap, grid)
        if fit:
            fit = _fit_run(u, v, fit[0], fit[1], alive, max_gap, grid)
        ok = False
        if fit:
            s, b1, idx = fit
            span = np.ptp(u[idx]) + 1
            hit = u[idx].astype(np.int64)
            cols = np.count_nonzero(np.bincount(hit - hit.min()))
            res = v[idx] - s * u[idx] - b1
            sag = abs(_bend(u[idx] - u[idx].mean(), v[idx])) * (span / 2) ** 2 if idx.size > 4 else 0
            ok = span >= min_len and cols / span >= 0.75 and sag <= _SAGITTA and res.std() <= 0.5
        if ok:
            out.append(idx)
            alive[idx] = False
            for d in range(-2, 3):
                np.subtract.at(win.ravel(), (flat[:, idx] + d).ravel(), 1)
            if len(out) >= max_segments:
                break
        else:
            win[max(0, si - 2):si + 3, max(0, bi - 3):bi + 4] = -10 ** 6
    return out


def _tone_runs(u: np.ndarray, cols: np.ndarray, min_len: int, jump: float | None = None) -> list[np.ndarray]:
    """Cut a run where the colours on its two sides change (a corner, another plank, a gap bridged by accident):
    indices of the pieces that stay at least min_len long. cols holds the colour before and after, per point."""
    jump = TONE_JUMP if jump is None else jump
    order = np.argsort(u, kind="stable")
    c = cols[order]
    n = len(order)
    if n < 2 * 3:
        return [order]
    k = 3
    cs = np.vstack([np.zeros((1, 6)), np.cumsum(c, 0)])
    left = (cs[k:n - k + 1] - cs[:n - 2 * k + 1]) / k          # mean of the k points before position i (i = k..n-k)
    right = (cs[2 * k:] - cs[k:n - k + 1]) / k                 # and of the k points from i on
    step = np.maximum(np.linalg.norm(left[:, :3] - right[:, :3], axis=1), np.linalg.norm(left[:, 3:] - right[:, 3:], axis=1))
    cuts = [i + k for i in np.flatnonzero(step > jump) if step[i] >= step[max(0, i - k):i + k + 1].max()]
    out = []
    for piece in np.split(order, cuts):
        if len(piece) >= 2 and np.ptp(u[piece]) + 1 >= min_len:
            out.append(piece)
    return out


def _describe(xy: np.ndarray) -> dict:
    c = xy.mean(0)
    d = np.linalg.svd(xy - c, full_matrices=False)[2][0]
    if d[0] < -1e-9 or (abs(d[0]) < 1e-9 and d[1] < 0):
        d = -d
    t = (xy - c) @ d
    p0, p1 = c + d * t.min(), c + d * t.max()
    ang = math.degrees(math.atan2(d[1], d[0]))
    kind = "horizontal" if abs(ang) < FLAT else "vertical" if abs(ang) > 90 - FLAT else "right" if ang < 0 else "left"
    return {"p0": (float(p0[0]), float(p0[1])), "p1": (float(p1[0]), float(p1[1])), "length": float(t.max() - t.min() + 1),
            "angle": float(ang), "kind": kind, "pts": xy}


def _distance(seg, p) -> float:
    (x0, y0), (x1, y1) = seg["p0"], seg["p1"]
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    return abs((x1 - x0) * (p[1] - y0) - (y1 - y0) * (p[0] - x0)) / L


def _overlap(a, b) -> float:
    """Shared stretch of two near-parallel edges along a's direction, over the shorter one."""
    (x0, y0), (x1, y1) = a["p0"], a["p1"]
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    d = ((x1 - x0) / L, (y1 - y0) / L)
    ta = (0.0, L)
    tb = sorted(((q[0] - x0) * d[0] + (q[1] - y0) * d[1]) for q in (b["p0"], b["p1"]))
    return max(0.0, min(ta[1], tb[1]) - max(ta[0], tb[0])) / max(1.0, min(a["length"], b["length"]))


def _merge(segs: list[dict]) -> list[dict]:
    """The two boundaries of a dark line, and a line found by both passes, become one edge."""
    kept: list[dict] = []
    for s in sorted(segs, key=lambda s: -s["length"]):
        mid = ((s["p0"][0] + s["p1"][0]) / 2, (s["p0"][1] + s["p1"][1]) / 2)
        for i, k in enumerate(kept):
            dang = abs((s["angle"] - k["angle"] + 90) % 180 - 90)
            if dang <= 2.5 and _distance(k, mid) <= 1.7 and _overlap(k, s) >= 0.5:
                kept[i] = _describe(np.vstack([k["pts"], s["pts"]]))
                break
        else:
            kept.append(s)
    return kept


def _drop_curves(segs: list[dict]) -> list[dict]:
    """An arch or a bowl shows as short 'straight' pieces that meet at a joint turning by only 4-32 degrees.
    A real corner turns more (iso corners turn 53 degrees or more), so such pieces are curve fragments, not straight edges."""
    def dirs(s):
        (x0, y0), (x1, y1) = s["p0"], s["p1"]
        return np.array([x1 - x0, y1 - y0]) / (math.hypot(x1 - x0, y1 - y0) or 1.0)

    def turn(d0, d1):
        return math.degrees(math.atan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1))

    steep = [a for a in segs if abs(a["angle"]) <= 85]
    ends = np.array([(a["p0"], a["p1"]) for a in steep], float).reshape(-1, 2)     # p0, p1 of every candidate in turn
    lengths = np.repeat([a["length"] for a in steep], 2)

    def touching(b, end):
        """Edges that continue b through its end (0 = p0, 1 = p1), with that end of theirs. A piece of a curve stops where the
        bow passes the straightness limit, so the next piece may start a few px on (up to 40% of the shorter piece, straight ahead) or overlap it by 5 px (two boundaries of one outline)."""
        pb, db = np.array(b["p1"] if end else b["p0"]), (dirs(b) if end else -dirs(b))
        g = ends - pb
        gap = np.hypot(g[:, 0], g[:, 1])
        near = (gap <= 5) | ((gap <= 0.4 * np.minimum(lengths, b["length"])) & (g @ db >= gap * math.cos(math.radians(35))))
        return [(steep[i // 2], i % 2) for i in np.flatnonzero(near) if steep[i // 2] is not b]

    inclined = lambda s: 5 <= abs(s["angle"]) <= 85   # a level or upright edge meeting an inclined one is a real corner, not a bend
    level = lambda s: abs(s["angle"]) < 5        # the top of an arch is level: it can pair with its shoulder, but only with a modest turn
    curved = set()
    for b in filter(inclined, segs):
        for end in (0, 1):
            db = dirs(b) if end else -dirs(b)       # walking out of b through this end
            for a, ea in touching(b, end):
                da = dirs(a) if ea == 0 else -dirs(a)
                t = turn(db, da)
                low_corner = abs(b["angle"]) < 20 and abs(a["angle"]) < 20 and not level(a)  # a right/left corner at a low camera is a real corner
                lo, hi = (8, 25) if level(a) else (4, 32)
                if lo <= abs(t) <= hi and max(a["length"], b["length"]) <= 40 and not low_corner:
                    curved |= {id(b)} | ({id(a)} if inclined(a) else set())
    return [s for s in segs if id(s) not in curved]


def find_edges(img: np.ndarray, min_len: int = MIN_LEN) -> list[dict]:
    """Long straight edges: p0, p1 (left end first), length, angle (deg, y down), kind (right, left, vertical, horizontal)."""
    ps, pt = boundary_points(img)
    segs = []
    for allpts, steep in ((ps, False), (pt, True)):
        for cls in range(4):
            sel = allpts[allpts[:, 2] == cls]
            pts, cols = sel[:, :2], sel[:, 3:]
            if len(pts) < min_len:
                continue
            u, v = (pts[:, 1], pts[:, 0]) if steep else (pts[:, 0], pts[:, 1])
            for idx in _sweep(u, v, min_len):
                for piece in _tone_runs(u[idx], cols[idx], min_len):
                    segs.append(_describe(pts[idx[piece]]))
    return sorted(_drop_curves([s for s in _merge(segs) if s["length"] >= min_len]), key=lambda s: -s["length"])


# ------------------------------------------------------------------ round things

def _components(pts: np.ndarray) -> list[np.ndarray]:
    """Groups of boundary points that touch (within one pixel)."""
    if not len(pts):
        return []
    q2 = (pts * 2).astype(np.int64)
    q2 -= q2.min(0) - 2
    tall = int(q2[:, 1].max()) + 3
    codes = (q2[:, 0] * tall + q2[:, 1]).tolist()                # one whole number per place
    key = {c: i for i, c in enumerate(codes)}
    seen, out = bytearray(len(codes)), []
    nbr = [dx * tall + dy for dx in range(-2, 3) for dy in range(-2, 3) if 0 < dx * dx + dy * dy <= 4]
    for i in range(len(codes)):
        if seen[i]:
            continue
        seen[i], stack, comp = 1, [i], []
        while stack:
            j = stack.pop()
            comp.append(j)
            c = codes[j]
            for d in nbr:
                k = key.get(c + d)
                if k is not None and not seen[k]:
                    seen[k] = 1
                    stack.append(k)
        out.append(np.array(comp))
    return out


def _fit_axis_ellipse(p: np.ndarray):
    """Least-squares x²/a² + y²/b² form without a tilt term: centre, radii, Sampson distance per point."""
    mx, my = p.mean(0)  # centred, so the origin lies inside the ellipse and the right side of the equation can be 1
    x, y = p[:, 0] - mx, p[:, 1] - my
    A = np.stack([x * x, y * y, x, y], 1)
    (a, b, c, d), *_ = np.linalg.lstsq(A, np.ones(len(p)), rcond=None)
    if a <= 0 or b <= 0:
        return None
    x0, y0 = -c / (2 * a), -d / (2 * b)
    f = 1 + c * c / (4 * a) + d * d / (4 * b)
    if f <= 0:
        return None
    rx, ry = math.sqrt(f / a), math.sqrt(f / b)
    q = ((x - x0) / rx) ** 2 + ((y - y0) / ry) ** 2
    grad = np.hypot(2 * (x - x0) / rx ** 2, 2 * (y - y0) / ry ** 2)
    return x0 + mx, y0 + my, rx, ry, (q - 1) / np.maximum(grad, 1e-9)


def find_ellipses(img: np.ndarray, edges: list[dict] | None = None, tone: float = 0.03) -> list[dict]:
    """Flat round things: closed (or nearly closed) contours that fit an ellipse with level axes.

    The width gives the diameter and height / width is sin(elevation). Points on straight edges are left out first.
    `source` says what the ring is: "silhouette", "dark outline" or "patch" (see _ring_kind).
    """
    ps, pt = boundary_points(img, tone)
    pts = np.vstack([ps, pt])[:, :2]
    if edges:
        keep = np.ones(len(pts), bool)
        by_x = np.argsort(pts[:, 0])
        xs_sorted = pts[by_x, 0]
        for e in edges:
            if e["length"] >= 2 * MIN_LEN:
                (x0, y0), (x1, y1) = e["p0"], e["p1"]
                L = math.hypot(x1 - x0, y1 - y0) or 1.0
                near = by_x[np.searchsorted(xs_sorted, min(x0, x1) - 3):np.searchsorted(xs_sorted, max(x0, x1) + 3, "right")]
                px, py = pts[near, 0], pts[near, 1]
                t = ((px - x0) * (x1 - x0) + (py - y0) * (y1 - y0)) / L
                dist = np.abs((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)) / L
                keep[near[(dist <= 1.2) & (t >= -1) & (t <= L + 1)]] = False
        pts = pts[keep]
    cands = [pts[c] for c in _components(pts)] if len(pts) else []
    keys = _keys(img)
    labels, sizes = _label(keys)
    h, w = labels.shape
    order = np.argsort(labels, axis=None, kind="stable")       # pixels grouped by blob, row by row inside each
    start = np.searchsorted(labels.ravel()[order], np.arange(len(sizes) + 1))
    for lab in np.flatnonzero((sizes >= 24) & (sizes <= 4000)):  # flat-coloured blobs: a coin without an outline
        ys, xs = np.divmod(order[start[lab]:start[lab + 1]], w)
        if np.ptp(xs) < 7 or np.ptp(ys) < 3:
            continue
        edge = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = xs + dx, ys + dy
            out_ = (x < 0) | (x >= w) | (y < 0) | (y >= h)
            out_[~out_] = labels[y[~out_], x[~out_]] != lab
            edge.append(np.stack([xs[out_] + dx / 2, ys[out_] + dy / 2], 1))
        cands.append(np.vstack(edge).astype(float))
    out = []
    for p in cands:
        e = _try_ellipse(p)
        if e and not any(abs(e["cx"] - o["cx"]) < 2 and abs(e["cy"] - o["cy"]) < 2 and abs(e["width"] - o["width"]) < 3 for o in out):
            out.append(e)
    for e in out:
        e["source"] = _ring_kind(img, e)
    return sorted(out, key=lambda e: (e["cy"], e["cx"]))


def _ring_kind(img: np.ndarray, e: dict) -> str:
    """What the ring of a round thing is: "silhouette" (empty space outside), "dark outline" (a line darker than both sides)
    or "patch" (a lighter or similar tone inside other art: a highlight, a shine, a spot)."""
    h, w = img.shape[:2]
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    at = lambda k, pad: (np.round(e["cx"] + (k * e["width"] / 2 + pad) * np.cos(a)).astype(int), np.round(e["cy"] + (k * e["height"] / 2 + pad) * np.sin(a)).astype(int))
    (xo, yo), (xr, yr), (xi, yi) = at(1, 2.5), at(1, 0), at(0.6, 0)
    inb = lambda x, y: (x >= 0) & (x < w) & (y >= 0) & (y < h)
    op = lambda x, y: np.where(inb(x, y), img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1), 3] > 0, False)
    if (~op(xo, yo)).mean() >= 0.6:
        return "silhouette"
    lum = lambda x, y: oklab(img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1), :3])[..., 0]
    both = op(xo, yo) & op(xr, yr) & op(xi, yi)
    if both.any() and (lum(xr, yr) < np.minimum(lum(xo, yo), lum(xi, yi)) - 0.1)[both].mean() >= 0.6:
        return "dark outline"
    return "patch"


def _try_ellipse(p: np.ndarray) -> dict | None:
    if len(p) < 16:
        return None
    fit, n0 = None, len(p)
    for _ in range(3):  # drop what does not belong (a shadow, a neighbour touching) and refit
        fit = _fit_axis_ellipse(p)
        if fit is None:
            return None
        good = np.abs(fit[4]) <= 1.0
        if good.all() or good.sum() < 16:
            break
        p = p[good]
    x0, y0, rx, ry, d = fit
    ang = np.arctan2((p[:, 1] - y0) / ry, (p[:, 0] - x0) / rx)
    sectors = len(np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12))
    rms = float(np.sqrt((d ** 2).mean()))
    if not (4 <= rx <= 70 and 2 <= ry <= rx * 1.08 and sectors >= 8 and len(p) >= max(16, 0.7 * n0) and rms <= 0.6 and np.abs(d).max() <= 1.5):
        return None
    return {"cx": round(float(x0), 1), "cy": round(float(y0), 1), "width": round(2 * rx, 1), "height": round(2 * ry, 1),
            "elevation": round(math.degrees(math.asin(min(1.0, ry / rx))), 1), "sectors_of_12": int(sectors), "rms": round(rms, 2)}


# ------------------------------------------------------------------ recognition

def _family(segs: list[dict]) -> dict | None:
    """Dominant slope of one family of receding edges and the edges that keep it."""
    if not segs:
        return None
    th = np.array([abs(s["angle"]) for s in segs])
    w = np.array([s["length"] for s in segs])
    grid = np.arange(FLAT, 90 - FLAT + 0.01, 0.25)
    dens = (w[None, :] * np.exp(-0.5 * ((grid[:, None] - th[None, :]) / 1.0) ** 2)).sum(1)
    peak = grid[int(dens.argmax())]
    inl = np.abs(th - peak) <= 2.0
    mean = float((th[inl] * w[inl] ** 2).sum() / (w[inl] ** 2).sum())
    inl = np.abs(th - mean) <= 1.5
    if not inl.any():
        return None
    mean = float((th[inl] * w[inl] ** 2).sum() / (w[inl] ** 2).sum())
    rest = np.abs(grid - mean) > 4
    second = float(dens[rest].max() / dens.max()) if rest.any() else 0.0
    second_at = float(grid[rest][int(dens[rest].argmax())]) if rest.any() else None
    return {"angle": mean, "slope": math.tan(math.radians(mean)), "inliers": [i for i in range(len(segs)) if inl[i]],
            "length": float(w[inl].sum()), "share": float(w[inl].sum() / w.sum()), "competing": round(second, 2),
            "competing_slope": None if second_at is None else round(math.tan(math.radians(second_at)), 3)}


def _converge(segs: list[dict], around: float | None) -> dict | None:
    """Do the edges of a family meet in one point? Needs 3+ edges (within MAX_WINDOW of the family's angle) whose angle changes steadily with their position."""
    segs = [s for s in segs if s["length"] >= 1.3 * MIN_LEN and (around is None or abs(abs(s["angle"]) - around) <= MAX_WINDOW)]
    if len(segs) < 3:
        return None
    th = np.array([abs(s["angle"]) for s in segs])
    w = np.array([s["length"] for s in segs])
    if np.ptp(th) < 3:
        return None
    mid = np.array([[(s["p0"][0] + s["p1"][0]) / 2, (s["p0"][1] + s["p1"][1]) / 2] for s in segs])
    a = math.radians((th * w).sum() / w.sum() * (1 if segs[0]["angle"] > 0 else -1))
    d = -mid[:, 0] * math.sin(a) + mid[:, 1] * math.cos(a)  # across the mean direction
    if np.ptp(d) < 6:
        return None
    wm = lambda z: (w * z).sum() / w.sum()
    cov = wm((d - wm(d)) * (th - wm(th)))
    r = cov / math.sqrt(wm((d - wm(d)) ** 2) * wm((th - wm(th)) ** 2) + 1e-12)
    if abs(r) < 0.85:
        return None
    A, rhs = np.zeros((2, 2)), np.zeros(2)
    for s, wi in zip(segs, w):
        (x0, y0), (x1, y1) = s["p0"], s["p1"]
        L = math.hypot(x1 - x0, y1 - y0)
        n = np.array([-(y1 - y0), x1 - x0]) / L
        A += wi * np.outer(n, n)
        rhs += wi * n * (n @ np.array([x0, y0]))
    if np.linalg.cond(A) > 1e6:
        return None
    vp = np.linalg.solve(A, rhs)
    return {"vanishing_point": [round(float(vp[0]), 1), round(float(vp[1]), 1)], "correlation": round(float(r), 2),
            "angle_range_deg": [round(float(th.min()), 1), round(float(th.max()), 1)], "edges": len(segs)}


def _faces(segs: list[dict]) -> dict | None:
    """Two-point perspective with the horizon inside the object: the top and bottom edge of one face recede in opposite
    directions (one 'right', one 'left'), lie over each other and meet far beyond their ends. Needs 2+ such pairs;
    two edges meeting at a shared corner (a box top) are not a pair, and a pair must be the two sides of one face: a vertical
    edge joins their ends at both sides, and at one of them nothing else of the opposite kind starts (a box's silhouette has the same
    two diverging edges, but a third edge of its top face leaves the same corner)."""
    long_ = [s for s in segs if s["length"] >= 1.3 * MIN_LEN]
    verts = [s for s in segs if s["kind"] == "vertical"]

    def free(pt, kind, skip):
        return not any(o is not skip and o["kind"] == kind and min(math.dist(pt, o["p0"]), math.dist(pt, o["p1"])) <= 3 for o in segs)

    def joined(a, b):
        return any(abs(v["p0"][0] - a[0]) <= 3 and abs(v["p0"][0] - b[0]) <= 3 and min(v["p0"][1], v["p1"][1]) - 3 <= min(a[1], b[1])
                   and max(a[1], b[1]) <= max(v["p0"][1], v["p1"][1]) + 3 for v in verts)

    vps = []
    for r in (s for s in long_ if s["kind"] == "right"):
        for l in (s for s in long_ if s["kind"] == "left"):
            lo, hi = max(r["p0"][0], l["p0"][0]), min(r["p1"][0], l["p1"][0])
            if hi - lo < 0.6 * min(r["p1"][0] - r["p0"][0], l["p1"][0] - l["p0"][0]):
                continue
            if not (joined(r["p0"], l["p0"]) and joined(r["p1"], l["p1"])) or not any(free(r[e], "left", l) and free(l[e], "right", r) for e in ("p0", "p1")):
                continue
            mr, ml = [(s["p1"][1] - s["p0"][1]) / (s["p1"][0] - s["p0"][0]) for s in (r, l)]
            if abs(mr - ml) < 1e-6:
                continue
            x = (l["p0"][1] - r["p0"][1] + mr * r["p0"][0] - ml * l["p0"][0]) / (mr - ml)
            y = r["p0"][1] + mr * (x - r["p0"][0])
            yr, yl = (r["p0"][1] + mr * (lo - r["p0"][0]), l["p0"][1] + ml * (lo - l["p0"][0]))
            if (x < lo - 0.5 * (hi - lo) or x > hi + 0.5 * (hi - lo)) and max(abs(yr - yl), abs(r["p0"][1] + mr * (hi - r["p0"][0]) - l["p0"][1] - ml * (hi - l["p0"][0]))) >= 6:
                vps.append((x, y))
    if len(vps) < 2:
        return None
    return {"pairs": len(vps), "vanishing_points": [[round(float(x), 1), round(float(y), 1)] for x, y in vps[:6]]}


def _edge_out(s: dict, **extra) -> dict:
    m = None if s["kind"] in ("vertical",) else round(abs(math.tan(math.radians(s["angle"]))), 3)
    return {"from": [round(s["p0"][0], 1), round(s["p0"][1], 1)], "to": [round(s["p1"][0], 1), round(s["p1"][1], 1)],
            "length": round(s["length"], 1), "slope": m, "kind": s["kind"], **extra}


def recognize(img: np.ndarray, min_len: int = MIN_LEN) -> dict:
    """Camera, confidence and evidence of one sprite (RGBA array). camera is None when the evidence is not enough."""
    edges = find_edges(img, min_len)
    ellipses = find_ellipses(img, edges)
    fams, used, notes = {}, set(), []
    for kind in ("right", "left"):
        members = [s for s in edges if s["kind"] == kind]
        f = _family(members)
        conv = _converge(members, f and f["angle"])
        fams[kind] = (members, f, conv)
    res: dict = {"edges_found": len(edges), "families": {}, "ellipses": ellipses,
                 "vertical_edges": sum(s["kind"] == "vertical" for s in edges), "horizontal_edges": sum(s["kind"] == "horizontal" for s in edges)}
    converging = False
    faces = _faces(edges)
    if faces:
        converging, res["converging_faces"] = True, faces
    for kind, (members, f, conv) in fams.items():
        info = {"edges": len(members), "parallel": conv is None}
        if conv:
            converging = True
            info["converging"] = conv
        if f:
            info.update({"slope": round(f["slope"], 3), "angle": round(f["angle"], 1), "kept_length": round(f["length"], 1),
                         "share_of_family_length": round(f["share"], 2), "competing_slope_cluster": f["competing"], "competing_slope": f["competing_slope"],
                         "evidence": [_edge_out(members[i]) for i in f["inliers"]][:12],
                         "off_family": [_edge_out(s) for i, s in enumerate(members) if i not in f["inliers"]][:12]})
        res["families"][kind] = info
    R, L = fams["right"][1], fams["left"][1]
    cam, conf, why = None, 0.0, ""
    el_ell = None
    for e in ellipses:  # a patch (maybe only a highlight) counts when a contour or another round thing agrees with it
        e["used"] = e["source"] != "patch" or any(o is not e and abs(o["elevation"] - e["elevation"]) <= 3 for o in ellipses)
    if any(e["used"] for e in ellipses):
        el_ell = round(float(np.median([e["elevation"] for e in ellipses if e["used"]])), 1)
    if converging:
        why = "edges converge, so this is a perspective drawing (or the horizon lies inside the object); the vanishing points are reported instead of a camera"
    elif R and L and R["length"] >= 2 * min_len and L["length"] >= 2 * min_len and R["slope"] * L["slope"] > 1.1:
        why = "not enough evidence: the two slopes multiply to more than 1, which no camera produces (a flat shape, a gem or a roof, not a box)"
    elif R and L and R["length"] >= 2 * min_len and L["length"] >= 2 * min_len:
        sin_e = math.sqrt(R["slope"] * L["slope"])
        cam = Camera(math.degrees(math.asin(min(1.0, sin_e))), math.degrees(math.atan(math.sqrt(R["slope"] / L["slope"]))))
        support = min(1.0, min(R["length"], L["length"]) / 80)
        share = (R["share"] * R["length"] + L["share"] * L["length"]) / (R["length"] + L["length"])
        conf = support * (0.4 + 0.6 * share)
        if max(R["competing"], L["competing"]) >= 0.5:
            conf *= 0.6
            notes.append("a second slope cluster of similar weight exists in a family; check the off_family edges")
        if el_ell is not None:
            diff = abs(el_ell - cam.elevation)
            notes.append(f"round things give elevation {el_ell}, edges {cam.elevation:.1f}")
            conf = min(1.0, conf + 0.1) if diff <= 3 else max(0.0, conf - 0.2)
    elif (R or L) and el_ell is not None and not converging:
        f, kind = (R, "right") if R else (L, "left")
        if f["length"] >= 2 * min_len and el_ell < 89:
            s = math.sin(math.radians(el_ell))
            yaw = math.degrees(math.atan(f["slope"] / s)) if kind == "right" else math.degrees(math.atan(s / f["slope"]))
            cam = Camera(el_ell, yaw)
            conf = min(1.0, f["length"] / 80) * 0.5
            notes.append(f"only the {kind}-receding family was found; the yaw comes from it and the elevation from round things")
    if cam is not None and conf < 0.3:
        res["best_guess"] = {**cam.to_dict(), "string": f"{cam.elevation:.1f},{cam.yaw:.1f}"}
        cam, why = None, "not enough evidence: the edges do not agree well enough (see best_guess, families and off_family)"
    if cam is None and not why:
        why = "not enough evidence: a camera needs a right-receding and a left-receding family of long edges (or one family plus a flat round thing)"
    res["camera"] = None if cam is None else {**cam.to_dict(), "string": f"{cam.elevation:.1f},{cam.yaw:.1f}"}
    res["confidence"] = round(conf, 2)
    res["confidence_label"] = "high" if conf >= 0.7 else "medium" if conf >= 0.4 else "low"
    res["parallel"] = not converging
    res["elevation_from_round_things"] = el_ell
    if why:
        res["verdict"] = why
    if notes:
        res["notes"] = notes
    res["_edges"] = edges
    return res


def check(img: np.ndarray, camera, tolerance: float = 3.0, min_len: int = MIN_LEN, window: float | None = None) -> dict:
    """Long edges of a receding family that miss the camera's slope.

    An edge belongs to a family when its angle lies within `window` degrees of the camera's slope for that side
    (default: 18 degrees flatter, 12 steeper)
    (right-receding edges go up to the right). `drift` is how far in px the measured edge strays from the expected
    direction over its own length. Receding edges outside every window are not judged but listed (`outside_window`);
    when nothing at all could be judged `pass` is false, because a check that looked at nothing proves nothing.
    """
    cam = Camera.parse(camera)
    edges = find_edges(img, min_len)
    win_flat, win_steep = (FLATTER_WINDOW, MAX_WINDOW) if window is None else (window, window)
    exp = {}
    for kind, slope in zip(("right", "left"), cam.slopes):
        if not math.isinf(slope) and FLAT < math.degrees(math.atan(slope)) < 90 - FLAT:
            exp[kind] = math.degrees(math.atan(slope))
    misses, fine, raw, outside = [], 0, [], []
    for s in edges:
        if s["kind"] not in ("right", "left"):
            continue
        e = exp.get(s["kind"])
        d = None if e is None else abs(s["angle"]) - e
        if d is None or d < -win_flat or d > win_steep:
            outside.append(s)
            continue
        drift = s["length"] * math.sin(math.radians(abs(d)))
        if drift > tolerance:
            misses.append(_edge_out(s, family=s["kind"], expected_slope=round(math.tan(math.radians(e)), 3), drift_px=round(drift, 1),
                                    rotated="flatter" if d < 0 else "steeper"))
            raw.append(s)
        else:
            fine += 1
    res = {"camera": cam.to_dict(), "tolerance_px": tolerance, "edges_checked": fine + len(misses), "edges_ok": fine,
           "misses": misses, "pass": fine + len(misses) > 0 and not misses}
    if outside:
        res["outside_window"] = {"count": len(outside), "edges": [_edge_out(s, family=s["kind"], off_by_deg=None if exp.get(s["kind"]) is None
                                 else round(abs(abs(s["angle"]) - exp[s["kind"]]), 1)) for s in outside[:12]]}
    if not fine + len(misses):
        res["verdict"] = (f"nothing was judged: {len(outside)} receding edges lie too far from this camera's slopes "
                          "(is the camera right? run recognize_perspective)" if outside else "nothing was judged: no long receding edge found")
    elif outside:
        res["note"] = f"{len(outside)} receding edges lie outside the family window and were not judged (see outside_window)"
    res.update({"_edges": edges, "_marked": raw, "_outside": outside})
    return res


# ------------------------------------------------------------------ pictures

def overlay(img: np.ndarray, edges: list[dict], marked: list[dict] | None = None, ellipses=(), scale: int | None = None, outside=()):
    """The sprite enlarged on grey with the edges drawn: cyan right-receding, magenta left-receding, green vertical, yellow
    horizontal; edges in `marked` red, receding edges that were not judged (`outside`) white; round things orange."""
    from PIL import Image, ImageDraw
    h, w = img.shape[:2]
    s = scale or max(2, min(10, 800 // max(w, h)))
    base = Image.new("RGBA", (w, h), (96, 96, 104, 255))
    base.alpha_composite(Image.fromarray(img, "RGBA"))
    pic = base.resize((w * s, h * s), Image.NEAREST).convert("RGB")
    d = ImageDraw.Draw(pic)
    col = {"right": (0, 230, 255), "left": (255, 70, 220), "vertical": (90, 255, 90), "horizontal": (255, 240, 60)}
    for e in edges:
        c = (255, 40, 40) if any(e is m for m in marked or []) else (245, 245, 245) if any(e is o for o in outside) else col[e["kind"]]
        d.line([(e["p0"][0] + .5) * s, (e["p0"][1] + .5) * s, (e["p1"][0] + .5) * s, (e["p1"][1] + .5) * s], fill=c, width=max(1, s // 3))
    for el in ellipses:
        d.ellipse([(el["cx"] + .5 - el["width"] / 2) * s, (el["cy"] + .5 - el["height"] / 2) * s,
                   (el["cx"] + .5 + el["width"] / 2) * s, (el["cy"] + .5 + el["height"] / 2) * s], outline=(255, 150, 0), width=max(1, s // 3))
    return pic


# ------------------------------------------------------------------ results of a cropped region

def shift_result(res: dict, dx: int, dy: int) -> dict:
    """Move every coordinate of a recognize / check result from a crop back to the full image."""
    if not (dx or dy):
        return res

    def edge(e):
        e["from"] = [round(e["from"][0] + dx, 1), round(e["from"][1] + dy, 1)]
        e["to"] = [round(e["to"][0] + dx, 1), round(e["to"][1] + dy, 1)]

    for f in res.get("families", {}).values():
        for e in f.get("evidence", []) + f.get("off_family", []):
            edge(e)
        if "converging" in f:
            vp = f["converging"]["vanishing_point"]
            f["converging"]["vanishing_point"] = [round(vp[0] + dx, 1), round(vp[1] + dy, 1)]
    for vp in res.get("converging_faces", {}).get("vanishing_points", []):
        vp[0], vp[1] = round(vp[0] + dx, 1), round(vp[1] + dy, 1)
    for e in res.get("ellipses", []):
        e["cx"], e["cy"] = round(e["cx"] + dx, 1), round(e["cy"] + dy, 1)
    for e in res.get("misses", []) + res.get("outside_window", {}).get("edges", []):
        edge(e)
    return res


# ------------------------------------------------------------------ guides

GUIDE_COLORS = {"right": (0, 200, 255, 255), "left": (255, 80, 200, 255), "vertical": (90, 230, 90, 255),
                "box": (255, 220, 60, 255), "ellipse": (255, 150, 0, 255)}


def _through(img: np.ndarray, x: float, y: float, slope: float | None, color) -> None:
    """A thin line through (x, y) with image slope dy/dx (None = vertical), clipped to the canvas; equal runs by rounding up."""
    h, w = img.shape[:2]
    if slope is None or abs(slope) > 1:
        ys = np.arange(h)
        xs = np.full(h, math.floor(x + 0.5)) if slope is None else np.floor(x + (ys - y) / slope + 0.5).astype(int)
    else:
        xs = np.arange(w)
        ys = np.floor(y + slope * (xs - x) + 0.5).astype(int)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    img[ys[ok], xs[ok]] = color


def _ellipse_outline(img: np.ndarray, cx: float, cy: float, width: float, height: float, color) -> None:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - cx) / (width / 2)) ** 2 + ((yy - cy) / (height / 2)) ** 2 <= 1 + 1e-9
    p = np.pad(inside, 1)
    edge = inside & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    img[edge] = color


def draw_guides(img: np.ndarray, camera, points=(), box: dict | None = None, ellipses=()) -> dict:
    """Thin guide lines on a canvas-sized RGBA array: receding and vertical lines through each point, a box cage from a
    corner, level ellipses. Only transparent pixels are written. Returns a count of what was drawn."""
    from .draw import line_points
    cam = Camera.parse(camera)
    before = img[..., 3] > 0
    layer = img.copy()
    layer[...] = 0
    a, b = cam.slopes
    for x, y in points:
        if not math.isinf(a):
            _through(layer, x, y, -a, GUIDE_COLORS["right"])
        if not math.isinf(b):
            _through(layer, x, y, b, GUIDE_COLORS["left"])
        _through(layer, x, y, None, GUIDE_COLORS["vertical"])
    if box:
        ox, oy = float(box["x"]), float(box["y"])
        w, d, hh = float(box["width"]), float(box["depth"]), float(box["height"])
        pts = {}
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    sx, sy = cam.project(ix * w, iy * d, iz * hh)
                    pts[ix, iy, iz] = (round(ox + sx), round(oy + sy))
        for (i, j) in [(i, j) for i in pts for j in pts if i < j and sum(p != q for p, q in zip(i, j)) == 1]:
            for x, y in line_points(*pts[i], *pts[j]):
                if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                    layer[y, x] = GUIDE_COLORS["box"]
    for e in ellipses:
        cx, cy, width = (e["x"], e["y"], e["width"]) if isinstance(e, dict) else e
        _ellipse_outline(layer, float(cx), float(cy), float(width), float(width) * cam.flat, GUIDE_COLORS["ellipse"])
    new = (layer[..., 3] > 0) & ~before
    img[new] = layer[new]
    return {"pixels": int(new.sum())}
