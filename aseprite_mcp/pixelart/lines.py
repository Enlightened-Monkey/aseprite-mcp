"""Integer 2D primitives: clean 1-px lines and curves, the way a pixel artist places them.

Pixels are (x, y) integer pairs; curves work in pixel-centre coordinates (pixel i sits at i). Every function returns
an ordered list of pixels that is 8-connected and has no L-corner.
- edge: a straight line; run lengths differ by at most 1, spread evenly, edge(a, b) is edge(b, a) reversed.
- ellipse: a level ellipse of whole width x height, mirrored both ways, runs monotone from each extreme.
- curve: any smooth curve sampled densely; runs are also monotone on each side of an inflection.
- fill: the pixels enclosed by closed outlines (outlines included).
"""
from __future__ import annotations

import itertools
import math
from collections import deque

import numpy as np


def _rnd(v) -> int:
    return int(math.floor(v + 0.5))


def _even(offs) -> bool:
    """Runs of equal values differ by at most 1, and the rarer length recurs at gaps that differ by at most 1."""
    r = [len(list(g)) for _, g in itertools.groupby(offs)]
    minor = [i for i, x in enumerate(r) if x == min(r)] if len(set(r)) == 2 else []
    gaps = [q - p for p, q in zip(minor, minor[1:])]
    return max(r) - min(r) <= 1 and not (len(minor) * 2 <= len(r) and len(gaps) >= 2 and max(gaps) - min(gaps) > 1)


def edge(a, b, tangent: bool = False) -> list[tuple[int, int]]:
    """Pixels of the straight line a -> b, one per column (or row when steep): all runs differ by at most 1, spread evenly
    (4-5-4, not 3-6-4), and edge(a, b) is edge(b, a) reversed. Rounded Bresenham from the end that sorts first is kept where
    it already does that (an iso 2:1 edge is 1-2-2-2). tangent=True: the line runs into a curve at both ends (a cup wall touching its rim
    ellipses), whose own run supplies the rest of each end run, so the plain rounded line with its short end runs is kept."""
    (x0, y0), (x1, y1) = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
    if (x1, y1) < (x0, y0):
        return edge(b, a, tangent)[::-1]
    dx, dy = x1 - x0, y1 - y0
    steep = abs(dy) > abs(dx)
    n, m = (abs(dy), abs(dx)) if steep else (abs(dx), abs(dy))   # major and minor extent
    sa, sb = (1 if dx > 0 else -1 if dx < 0 else 0), (1 if dy > 0 else -1 if dy < 0 else 0)
    offs = [(2 * i * m + n) // (2 * n) if n else 0 for i in range(n + 1)]
    if not tangent and not _even(offs):   # plain rounding leaves half-length end runs (3-6-4): split the n+1 pixels into m+1 even runs instead
        offs = [(2 * i + 1) * (m + 1) // (2 * (n + 1)) for i in range(n + 1)]
    return [(x0 + (o * sa if steep else i * sa), y0 + (i * sb if steep else o * sb)) for i, o in enumerate(offs)]


def _l_free(path, keep=(), closed=False):
    """Drop duplicates and the corner pixel of an E-then-S (or any perpendicular) step: the path steps diagonally instead."""
    p = [q for i, q in enumerate(path) if i == 0 or q != path[i - 1]]
    if closed and p[0] == p[-1]:
        p.pop()
    again = True
    while again:
        again = False
        for i in range(1, len(p) - 1):
            a, b, c = p[i - 1], p[i], p[i + 1]
            if b in keep:
                continue
            if abs(a[0] - c[0]) == 1 and abs(a[1] - c[1]) == 1 and (a[0] == b[0] or a[1] == b[1]) and (c[0] == b[0] or c[1] == b[1]):
                del p[i]
                again = True
                break
    return p


def _join(path):
    """Fill any gap between consecutive pixels with a straight edge."""
    out = [path[0]]
    for q in path[1:]:
        p = out[-1]
        if max(abs(p[0] - q[0]), abs(p[1] - q[1])) > 1:
            out += edge(p, q)[1:]
        else:
            out.append(q)
    return out


def _drift_sorted(lens):
    best = None
    for cand in (sorted(lens), sorted(lens, reverse=True)):
        cost = int(np.abs(np.cumsum(cand) - np.cumsum(lens)).sum())
        if best is None or cost < best[0]:
            best = (cost, cand)
    return best[1]


def curve(xs, ys) -> list[tuple[int, int]]:
    """Pixels of the smooth curve sampled at (xs[i], ys[i]) (dense: well under 1/4 px between samples).
    One pixel per column where the curve is flat, per row where it is steep. The runs of every stretch are sorted to change
    monotonically between the horizontal / vertical tangents and the inflections; the end runs of a stretch stay as they are."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    dx, dy = np.gradient(xs), np.gradient(ys)
    xm = np.abs(dy) <= np.abs(dx)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    cv = dx * ddy - dy * ddx
    cs = np.where(np.abs(cv) > 1e-7 * max(np.abs(cv).max(), 1e-12), np.sign(cv), 0)
    out: list[tuple[int, int]] = []
    for idx in np.split(np.arange(len(xs)), np.flatnonzero(xm[1:] != xm[:-1]) + 1):
        flat = bool(xm[idx[0]])
        mj, mn = (xs[idx], ys[idx]) if flat else (ys[idx], xs[idx])
        dmn = (dy if flat else dx)[idx]
        a, b = _rnd(mj[0]), _rnd(mj[-1])
        step = 1 if b >= a else -1
        pos = np.arange(a, b + step, step)
        order = np.argsort(mj, kind="stable")
        lv = np.floor(np.interp(pos, mj[order], mn[order]) + 0.5).astype(int).tolist()
        ev = {}   # position -> 'peak' (runs longest there: a tangent along the stretch) or 'valley' (an inflection on a flat stretch)
        for j in range(1, len(idx)):
            at = min(len(pos) - 1, max(0, (_rnd(mj[j]) - a) * step))
            if dmn[j - 1] * dmn[j] < 0:
                ev[at] = "peak"
            elif cs[idx[j]] * cs[idx[j - 1]] < 0:
                ev[at] = "valley" if flat else "peak"
        runs = []
        for i, v in enumerate(lv):
            if runs and runs[-1][0] == v:
                runs[-1][2] += 1
            else:
                runs.append([v, i, 1])
        kind = {k: t for k, r in enumerate(runs) for e, t in ev.items() if r[1] <= e < r[1] + r[2]}
        # the end runs of the whole curve are partial; at a stretch change (a diagonal) the runs are real, so they are sorted too
        piv = sorted({-1, len(runs)} | set(kind) | ({0} if idx[0] == 0 else set()) | ({len(runs) - 1} if idx[-1] == len(xs) - 1 else set()))
        new = [r[2] for r in runs]
        for _ in range(3):
            for p, q in zip(piv, piv[1:]):
                if q - p > 1:
                    seg = sorted(new[p + 1:q])
                    want = [kind.get(p), kind.get(q)]
                    if want[0] == "peak" or want[1] == "valley":
                        seg = seg[::-1]
                    elif want[0] == "valley" or want[1] == "peak":
                        pass
                    else:
                        seg = _drift_sorted(new[p + 1:q])
                    new[p + 1:q] = seg
            for k, t in kind.items():   # the extreme run itself must be the longest (or shortest): take the difference from a neighbour
                for nb in (k - 1, k + 1):
                    if 0 <= nb < len(new) and nb not in kind:
                        while (t == "peak" and new[k] < new[nb] and new[nb] > 1) or (t == "valley" and new[k] > new[nb] and new[k] > 1):
                            d = 1 if t == "peak" else -1
                            new[k], new[nb] = new[k] + d, new[nb] - d
        lv = [r[0] for r, ln in zip(runs, new) for _ in range(ln)]
        out += [(int(p_), int(v)) if flat else (int(v), int(p_)) for p_, v in zip(pos, lv)]
    return _l_free(_join(_l_free(out)))


def ellipse(w: int, h: int, fillable: bool = False) -> list[tuple[int, int]]:
    """Closed outline of a level ellipse w x h px filling the box (0, 0)..(w-1, h-1): one quadrant, mirrored. By default it is a
    1-px line (no 2x2 block: a flat even-height ellipse gets a longer top row than its curve explains, 10 px for 12 x 4).
    fillable=True is for regions: the sampled top row is kept and the tips may hold a 2x2 block, which a fill hides."""
    w, h = int(w), int(h)
    if w < 1 or h < 1:
        raise ValueError("ellipse needs a width and height of at least 1 px")
    if w <= 2 or h <= 2:
        return [(x, y) for y in range(h) for x in range(w)]
    cx, cy, a, b = (w - 1) / 2, (h - 1) / 2, (w - 1) / 2, (h - 1) / 2
    t = np.linspace(math.pi / 2, 0, max(400, 8 * (w + h)))
    q = [p for p in curve(cx + a * np.cos(t), cy - b * np.sin(t)) if p[0] >= w // 2 and p[1] <= (h - 1) // 2]
    if q[0][0] != w // 2 or q[-1][1] != (h - 1) // 2 or q[0][1] != 0 or q[-1][0] != w - 1:
        q = _join([(w // 2, 0)] + q + [(w - 1, (h - 1) // 2)])
    m = (h - 1) // 2
    if h % 2 == 0 and q[-1][0] == w - 1 and not fillable:   # a flat ellipse: the last row must not meet its mirror as a 2x2 block
        q = [(x, y - 1) if (y == m and x < w - 1 and q[-1] == (w - 1, m)) else (x, y) for x, y in q]
        q = [p for i, p in enumerate(q) if i == 0 or p != q[i - 1]]
    mx, my = (lambda p: (w - 1 - p[0], p[1])), (lambda p: (p[0], h - 1 - p[1]))
    loop = q + [my(p) for p in q[::-1]] + [mx(my(p)) for p in q] + [mx(p) for p in q[::-1]]
    loop = [p for i, p in enumerate(loop) if i == 0 or p != loop[i - 1]]
    return loop[:-1] if loop[0] == loop[-1] else loop


def fill(boundary, shape=None):
    """Mask of everything the closed (8-connected) outline `boundary` (bool mask) encloses, the outline included."""
    m = np.asarray(boundary, bool)
    p = np.pad(m, 1)
    H, W = p.shape
    out = np.zeros_like(p)
    q = deque([(0, 0)])
    out[0, 0] = True
    while q:
        y, x = q.popleft()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < H and 0 <= xx < W and not out[yy, xx] and not p[yy, xx]:
                out[yy, xx] = True
                q.append((yy, xx))
    return ~out[1:-1, 1:-1]
