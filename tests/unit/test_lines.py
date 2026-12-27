"""Property tests of the 2D primitives in pixelart/lines.py. They look at pixel lists only (no hygiene or lint code)."""
import math

import numpy as np
import pytest

from aseprite_mcp.pixelart import lines as L

ORI = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def moves(path):
    return [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]


def connected(path, closed=False):
    pts = path + ([path[0]] if closed else [])
    return all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in zip(pts, pts[1:]))


def l_corners(path, closed=False):
    pts = path + path[:2] if closed else path
    return [b for a, b, c in zip(pts, pts[1:], pts[2:])
            if abs(a[0] - c[0]) == 1 and abs(a[1] - c[1]) == 1 and (a[0] == b[0] or a[1] == b[1]) and (c[0] == b[0] or c[1] == b[1])]


def blocks(path, closed=False):
    """[(kind, [pixel counts])]: the straight runs of the path (E horizontal, S vertical; diagonal steps separate them). A block
    ends where the kind changes or where the curve turns back across its own direction (a vertical tangent ends an E block, a
    horizontal one an S block). Inside a block the runs may rise and fall once (a peak), never fall and rise."""
    pts = path + path[:1] if closed else path
    runs, flip, sx, sy = [], [], 0, 0
    cur = None
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        fx, fy = bool(sx and dx and (dx > 0) != (sx > 0)), bool(sy and dy and (dy > 0) != (sy > 0))
        sx, sy = dx or sx, dy or sy
        flip.append((fx, fy))
        k = "E" if dy == 0 else "S" if dx == 0 else "D"
        if cur and cur[0] == k and not (fx or fy):
            cur[1] += 1
            continue
        if cur and cur[0] != "D":
            runs.append((cur[0], cur[1] + 1, cur[2], i))
        cur = [k, 1, i]
    if cur and cur[0] != "D":
        runs.append((cur[0], cur[1] + 1, cur[2], len(pts) - 1))
    out = []
    for k, n, i0, i1 in runs:
        if out and out[-1][0] == k:
            between = flip[out[-1][3]:i0 + 1]
            if not any((f[0] if k == "E" else f[1]) for f in between):
                out[-1][1].append(n)
                out[-1][3] = i1
                continue
        out.append([k, [n], i0, i1])
    return [(k, v) for k, v, _, _ in out]


def has_valley(r):
    return any(r[i] > r[j] < r[k] for i in range(len(r)) for j in range(i + 1, len(r)) for k in range(j + 1, len(r)))


def no_valley(path, closed=False):
    return [b for b in blocks(path, closed) if has_valley(b[1])] == []


# ---------------------------------------------------------------- edge

@pytest.mark.parametrize("dx", range(0, 61))
def test_edge_runs_even_and_reversible_all_orientations(dx):
    for dy in range(0, dx + 1):
        for sx, sy in ORI:
            for swap in (False, True):
                a = (5, 7)
                b = (a[0] + sx * dx, a[1] + sy * dy) if not swap else (a[0] + sx * dy, a[1] + sy * dx)
                e = L.edge(a, b)
                assert e[0] == a and e[-1] == b and connected(e) and not l_corners(e)
                assert len(e) == max(dx, dy) + 1 and len(set(e)) == len(e)
                assert L.edge(b, a) == e[::-1]
                major = 1 if swap else 0
                runs = []
                for p in e:
                    if runs and runs[-1][0] == p[1 - major]:
                        runs[-1][1] += 1
                    else:
                        runs.append([p[1 - major], 1])
                r = [x[1] for x in runs]
                assert max(r) - min(r) <= 1, (a, b, r)   # every run, the end ones included (plain rounding gave 3-6-4 for 12 across, 2 down)
                minor = [i for i, x in enumerate(r) if x == min(r)] if len(set(r)) == 2 else []
                if len(minor) * 2 <= len(r) and len(minor) >= 3:
                    g = [q - p for p, q in zip(minor, minor[1:])]
                    assert max(g) - min(g) <= 1, (a, b, r)   # the rarer length recurs evenly


def test_edge_splits_a_long_gentle_line_into_even_runs():
    ys = lambda b: [len(list(g)) for _, g in __import__("itertools").groupby(p[1] for p in L.edge((0, 0), b))]
    assert ys((12, 2)) == [4, 5, 4] and ys((40, 2)) == [14, 13, 14]


def test_edge_iso_keeps_2_to_1_steps():
    ys = [p[1] for p in L.edge((0, 0), (40, 20))]
    r = [ys.count(v) for v in range(21)]
    assert set(r[1:]) == {2} and r[0] == 1, r


# ---------------------------------------------------------------- level ellipse

def _ellipse_cases():
    out = set()
    for w in range(2, 61):
        for e in (15, 20, 25, 30, 35, 45, 60, 90):
            out.add((w, max(1, round(w * math.sin(math.radians(e))))))
    return sorted(out)


@pytest.mark.parametrize("w,h", _ellipse_cases())
def test_level_ellipse(w, h):
    e = L.ellipse(w, h)
    s = set(e)
    assert len(s) == len(e)
    assert (min(p[0] for p in e), max(p[0] for p in e), min(p[1] for p in e), max(p[1] for p in e)) == (0, w - 1, 0, h - 1)
    assert s == {(w - 1 - x, y) for x, y in s} == {(x, h - 1 - y) for x, y in s}
    if w < 3 or h < 3:
        return
    assert connected(e, True) and not l_corners(e, True)
    assert not any({(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)} <= s for x, y in s), "a 2x2 block thickens the line"
    assert all(sum((x + dx, y + dy) in s for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy) == 2 for x, y in s) or h <= 4 or w <= 4
    assert no_valley(e, True), blocks(e, True)
    top = [x for x, y in e if y == 0]
    explained = 2 * ((w - 1) / 2) * math.sqrt(1 - (1 - 0.5 / ((h - 1) / 2)) ** 2) + 3
    assert max(top) - min(top) + 1 <= (max(explained, w - 2) if h <= 4 else explained), "flat tip longer than the curve explains"


@pytest.mark.parametrize("w,h", [(w, h) for w, h in _ellipse_cases() if 3 <= h <= 6 and w >= 6])
def test_fillable_ellipse_keeps_the_sampled_top_row(w, h):
    # a region is filled, so a flat ellipse keeps the top row its curve explains (12 x 4: 8 px, not the clipped-corner 10)
    e = L.ellipse(w, h, fillable=True)
    s = set(e)
    assert len(s) == len(e) and s == {(w - 1 - x, y) for x, y in s} == {(x, h - 1 - y) for x, y in s} and connected(e, True)
    a, b = (w - 1) / 2, (h - 1) / 2
    top = [x for x, y in e if y == 0]
    assert max(top) - min(top) + 1 <= 2 * a * math.sqrt(1 - (1 - 0.5 / b) ** 2) + 1, (w, h, len(top))


def test_thin_flat_ellipse_has_the_forced_clipped_corners():
    # a 1-px line without a 2x2 block cannot do better: the tips are 2 px tall, so the top row of 12 x 4 is 10 px
    e = L.ellipse(12, 4)
    assert sorted(x for x, y in e if y == 0) == list(range(1, 11))
