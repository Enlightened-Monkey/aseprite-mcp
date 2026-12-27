"""Strict pixel check: the faults a human pixel artist spots at once.

Five checks, each pixel exact; a finding is `fix` (certain) or `look` (needs an eye):

    double_outline  a dark contour 2-3 px thick where the line should be 1 px: on the silhouette
                    and where two objects touch (two outlines side by side). Compact dark fills
                    (an eye, a dark opening) are masses, not outlines.
    doubled_pixel   L-corner doubles that only thicken a 1-px line
    jaggy           a step that breaks the rhythm of its neighbours on a contour (silhouette,
                    inner line or border between two tones)
    stray_pixel     a pixel (or two) whose colour does not belong: it does not lie near the
                    straight line between two neighbouring colours in OKLab, hue included
    outline_gap     a break in an otherwise closed outline

Reuses lint.py (L-corners, chains, runs, outline gaps) and structure.py (line detection).
Not reported: a dotted 1-px hairline of fill colour between two 1-px rims 2 px apart.
"""
from itertools import islice, takewhile

import numpy as np

from . import lint as L
from . import structure as ST
from .color import oklab

CHECKS = ("double_outline", "doubled_pixel", "jaggy", "stray_pixel", "outline_gap")
DARK_ABOVE_EDGE = 0.06   # a dark pixel: OKLab L this far above the median silhouette pixel at most
DARK_MAX = 0.4
BLOB_THICKNESS = 5       # dark squares this big are a fill, not an outline
BAND_CONTRAST = 0.25     # OKLab L the lit pixels around a dark band must be lighter than it (25th percentile) for a certain double outline
MIN_BAND = 6             # pixels of a 2-3 px dark band that count (a 2x2 or 2x3 pupil does not)
SMOOTH = 0.05           # OKLab distance to a neighbour-to-neighbour line under which a pixel reads as smoothing
STRAY = 0.10             # OKLab distance to the nearest neighbour-to-neighbour line from which a mid-tone pixel is reported
MATERIAL = 0.2          # OKLab L step that makes a border between two tones a border between two materials
MIN_CONTACT = 8          # contact pixels two tones need before their border is judged
MAX_FINDING_PIXELS = 12  # pixels listed per finding
COLORED = 0.04          # OKLab chroma that counts as a colour, not a grey
HUE_AWAY = 50            # degrees of hue from every coloured neighbour that make a pixel an intruder
NEAR_AREA = 2            # px across which an area of the stray's own colour makes it that area's rim, not a stray
TEXTURE_SPECKS = 3       # a colour that occurs this often as 1-2 px specks is a deliberate texture colour
RANGE_TOL = 0.04         # OKLab L a stray may lie beyond its brightest/darkest neighbour and still read as shading
LONG_RUN = 6             # a run this long, whose axis differs from a neighbour's, is an edge of its own (a side between two slopes)
ORGANIC = 0.34           # a chain whose steps are this irregular is drawn that way (rocks, heaps)


def _near(m: np.ndarray, nbrs) -> np.ndarray:
    out = np.zeros_like(m)
    for dx, dy in nbrs:
        out |= ST._shifted(m, dx, dy, False)
    return out


def _square(m: np.ndarray, kmax: int = 6) -> np.ndarray:
    """Side of the largest all-True square (up to kmax) that covers each pixel; 0 where m is False."""
    out = m.astype(np.int8)
    for k in range(2, kmax + 1):
        h, w = m.shape
        if h < k or w < k:
            break
        win = np.ones((h - k + 1, w - k + 1), bool)
        for dy in range(k):
            for dx in range(k):
                win &= m[dy:dy + h - k + 1, dx:dx + w - k + 1]
        cov = np.zeros_like(m)
        for dy in range(k):
            for dx in range(k):
                cov[dy:dy + h - k + 1, dx:dx + w - k + 1] |= win
        out[cov] = k
    return out


def _comps(mask: np.ndarray, conn8=True):
    return [(np.array([p[0] for p in c]), np.array([p[1] for p in c])) for c in ST._components(mask, conn8)]  # ys, xs


def _finding(check, cls, ys, xs, note):
    pts = sorted(zip(xs.tolist(), ys.tolist()), key=lambda p: (p[1], p[0]))
    return {"check": check, "class": cls, "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
            "pixels": [list(p) for p in pts], "note": note}


class Sprite:
    def __init__(self, img: np.ndarray):
        self.img = img
        self.keys = L._keys(img)
        self.opaque = self.keys != -1
        self.lab = oklab(img[..., :3])
        self.lum = self.lab[..., 0]
        self.edge = L._silhouette_edge(self.keys)
        edge_l = float(np.median(self.lum[self.edge])) if self.edge.any() else 0.15
        self.dark = self.opaque & (self.lum <= min(DARK_MAX, edge_l + DARK_ABOVE_EDGE))
        lines = ST.analyze(img)["lines"] if self.opaque.any() else np.zeros_like(self.opaque)
        self.lines = lines | self.dark & (_square(self.dark, 2) < 2)
        self.contour = self.edge | self.lines

    @property
    def contour_px(self) -> int:
        return int(self.contour.sum())


# ------------------------------------------------------------- double outline

def _two_materials(labs: np.ndarray) -> bool:
    """Two of these colours are MATERIAL apart. Compared in slices: all pairs at once took gigabytes on a long band."""
    colours = np.unique(labs, axis=0)
    step = max(1, 250_000 // max(1, len(colours)))
    return any(np.linalg.norm(colours[i:i + step, None] - colours[None], axis=2).max() >= MATERIAL for i in range(0, len(colours), step))


def _separates(s: Sprite, ys: np.ndarray, xs: np.ndarray, parts: np.ndarray) -> tuple[str, float]:
    """(why, contrast): why this dark band is a contour: "silhouette" (air on one side), "objects" (it keeps two lit areas
    apart, or two materials) or "" (a dark shape of its own, such as a slit inside one material). contrast = how much
    lighter the lit pixels around it are (25th percentile, OKLab L): a dark band on dark wood is a fill, not an outline."""
    h, w = s.dark.shape
    cells = set(zip(ys.tolist(), xs.tolist()))
    ring = {(y + dy, x + dx) for y, x in cells for dx, dy in L._N8} - cells
    lit = [(y, x) for y, x in ring if 0 <= y < h and 0 <= x < w and s.opaque[y, x] and not s.dark[y, x]]
    labs = np.array([s.lab[y, x] for y, x in lit]) if lit else np.zeros((0, 3))
    contrast = float(np.percentile(labs[:, 0], 25) - s.lum[ys, xs].mean()) if len(labs) else 0.0
    if any(not (0 <= y < h and 0 <= x < w) or not s.opaque[y, x] for y, x in ring):
        return "silhouette", contrast
    if len({int(parts[y, x]) for y, x in lit}) >= 2 or _two_materials(labs):
        return "objects", contrast
    return "", contrast


def double_outlines(s: Sprite):
    """-> (band findings, 2x2 knots, mask of band pixels). Thickness at a pixel = side of the largest dark square covering it.
    Pixels are split by thickness first, so one fat spot does not change the verdict on the 2-3 px stretches around it."""
    t = _square(s.dark, BLOB_THICKNESS + 1)
    near_thin = _near(t == 1, L._N8)
    parts = ST._label(s.opaque & ~s.dark, conn8=False)
    out, knots, band = [], [], np.zeros_like(s.dark)
    for lo, hi in ((2, 3), (4, BLOB_THICKNESS)):      # 2-3 px: a doubled line; 4-5 px: a heavy mass between objects
        for ys, xs in _comps((t >= lo) & (t <= hi)):
            n, top = len(ys), int(t[ys, xs].max())
            if lo == 2 and n <= 6 and top == 2 and np.ptp(ys) <= 2 and np.ptp(xs) <= 2 and near_thin[ys, xs].sum() >= 3:
                knots.append(_finding("doubled_pixel", "fix", ys, xs, "2x2 knot: a line thickened by a block of dark pixels"))
                continue
            if n < MIN_BAND or n < (2.5 if top > 2 else 0) * top * top:
                # too small, or as long as it is thick: a compact dark fill (mouth, eye); on the silhouette it may be a short doubled line
                if n >= 4 and _separates(s, ys, xs, parts)[0] == "silhouette":
                    out.append(_finding("double_outline", "look", ys, xs, f"short dark band {top} px thick over {n} px on the silhouette; a doubled line or a dark tip?"))
                continue
            if n < 2 * MIN_BAND and not near_thin[ys, xs].any():
                continue
            why, contrast = _separates(s, ys, xs, parts)
            band[ys, xs] = True
            what = f"dark contour {top} px thick over {n} px; the line should be 1 px"
            if not why:
                out.append(_finding("double_outline", "look", ys, xs, what + " (it separates nothing: a dark shape of its own?)"))
            elif contrast < BAND_CONTRAST:
                out.append(_finding("double_outline", "look", ys, xs, what + " (little lighter around it: dark wood or a shadow?)"))
            else:
                out.append(_finding("double_outline", "fix" if hi <= 3 else "look", ys, xs,
                                    what + (" (silhouette)" if why == "silhouette" else " (between two objects)")
                                    + ("" if hi <= 3 else "; 4-5 px: may be a heavy shape")))
    return out, knots, band


# ------------------------------------------------------------- doubled pixel

def doubled_pixels(s: Sprite, band: np.ndarray):
    out, seen = [], set()
    for m, certain in ((s.dark & ~band, True), (s.lines & ~band & ~s.dark, False)):
        if m.sum() < 8:
            continue
        for x, y in L.find_l_corners(m, s.edge):
            if (x, y) not in seen:
                seen.add((x, y))
                # certain only on the silhouette: finished art keeps lone L-corners inside dark detail, so those are for an eye
                out.append(_finding("doubled_pixel", "fix" if certain and s.edge[y, x] else "look", np.array([y]), np.array([x]),
                                    "L-corner: this pixel only thickens a 1-px line"))
    return out


# --------------------------------------------------------------------- jaggies

def _pair_masks(s: Sprite):
    """Border masks, one per unordered pair of tones: the darker side's pixels that touch the other (air = lightest)."""
    k = s.keys
    pairs = {}
    for dx, dy in L._N4:
        n = ST._shifted(k, dx, dy, -1)
        diff = (k != n) & (k != -1)
        ys, xs = np.nonzero(diff)
        for y, x in zip(ys.tolist(), xs.tolist()):
            a, b = int(k[y, x]), int(n[y, x])
            la, lb = s.lum[y, x], _lum_at(s, y + dy, x + dx)
            if b == -1:
                a = -2                # the whole silhouette is one chain, whatever tones its outline switches between
            elif s.dark[y, x]:
                a = -3                # inner lines likewise: group by the tone they border, not by their own
            if b != -1 and (la > lb or (min(la, lb) > 0.3 and lb - la < MATERIAL)):
                continue              # the lighter side is not the line; a shading step inside one material is not a border
            pairs.setdefault((min(a, b), max(a, b)), []).append((y, x))
    for pair, pts in pairs.items():
        if len(pts) >= MIN_CONTACT:
            m = np.zeros(k.shape, bool)
            ys, xs = zip(*pts)
            m[list(ys), list(xs)] = True
            yield pair, m


def _lum_at(s, y, x):
    h, w = s.lum.shape
    return s.lum[y, x] if 0 <= y < h and 0 <= x < w else 9.0


def _pieces(runs: list[dict]) -> list[list[int]]:
    """Run indices cut into stretches that are judged alone: at corners (lint's breaks), at tips where the sideways step
    reverses (the bottom of an iso box, the top of an arch), and round a long run whose axis differs from a neighbour's
    (a vertical side between two slopes). A long run on its neighbours' axis (2-2-7-2-2) is a slip, not an edge."""
    cut = {i for i, r in enumerate(runs) if r["break"]}
    for i in range(1, len(runs) - 1):
        a, b, c = runs[i - 1:i + 2]
        axes = {r["axis"] for r in (a, b, c)} - {None}      # a 1-px run has no axis
        if b["len"] >= LONG_RUN and {a["axis"], c["axis"]} - {None} != {b["axis"]}:
            cut |= {i, i + 1}
        elif len(axes) == 1 and not b["break"] and not c["break"]:
            k = 1 if axes == {"h"} else 0
            if L._turn(a, b, k) * L._turn(b, c, k) < 0:
                cut |= {i, i + 1}
    pieces = []
    for i in range(len(runs)):
        if i in cut or not pieces:
            pieces.append([])
        pieces[-1].append(i)
    return pieces


def _periodic(vals: list[float]) -> bool:
    """A line: two step lengths that are neighbours (or 3-1-3-1: same axis, strictly alternating) and the rarer one recurs
    evenly, at most 3 of the other between (2-2-1-2-2-1: 3:5, 2-3-2-3: 2:5); three or more recurrences at equal gaps count at any
    gap (a long-period slope). A lone one, or two far apart (2x6, 1, 2x6, 1), is not a slope: see _slips, where it is a `look`."""
    lo, hi = min(vals), max(vals)
    if len(set(vals)) != 2 or hi - lo > 2 or (hi - lo == 2 and lo * hi < 0):
        return False
    n = min(vals.count(lo), vals.count(hi))
    if n < 2:
        return False
    for v in (lo, hi):
        if vals.count(v) != n:
            continue
        at = [i for i, x in enumerate(vals) if x == v]
        gaps = [b - a - 1 for a, b in zip(at, at[1:])]
        g = max(gaps)
        # the gaps are equal, or two neighbouring lengths of which the rarer recurs: one odd gap in a row of equal ones is a phase slip
        even = len(gaps) <= 3 or len(set(gaps)) == 1 or min(gaps.count(g), gaps.count(g - 1)) >= 2
        if (g <= 3 or n >= 3) and even and g - min(gaps) <= 1 and at[0] <= g + 1 and len(vals) - 1 - at[-1] <= g + 1 and len(vals) >= 2 * (g + 1) and (hi - lo < 2 or set(gaps) == {1}):
            return True
    return False


def _bounded(vals: list[float], i: int, e: int) -> bool:
    """A stretch whose rarer step occurs only twice is a line only if the common length does not go on beyond its margins
    (2-2-2-2-1-2-1-2-2-2-2 is two slips, not a 2-1-2-1 line)."""
    seg = vals[i:e + 1]
    cnt = {v: seg.count(v) for v in set(seg)}
    if min(cnt.values()) >= 3:
        return True
    rare = min(cnt, key=cnt.get)
    common = next(v for v in cnt if v != rare)
    at = [k for k, v in enumerate(seg) if v == rare]
    g = max(b - a - 1 for a, b in zip(at, at[1:]))
    left = at[0] + sum(1 for _ in takewhile(lambda v: v == common, reversed(vals[:i])))
    right = len(seg) - 1 - at[-1] + sum(1 for _ in takewhile(lambda v: v == common, vals[e + 1:]))
    return left <= g + 1 and right <= g + 1


def _lines(vals: list[float]) -> list[tuple[int, int]]:
    """Leftmost, longest stretches (4+ steps) of vals that are lines (see _periodic), as (first, last)."""
    out, i = [], 0
    while i < len(vals) - 3:
        j = i
        while j + 1 < len(vals) and len(set(vals[i:j + 2])) <= 2 and max(vals[i:j + 2]) - min(vals[i:j + 2]) <= 2:
            j += 1
        for e in range(j, i + 2, -1):
            if _periodic(vals[i:e + 1]) and _bounded(vals, i, e):
                out.append((i, e))
                i = e
                break
        i += 1
    return out


def _dents(items: list[tuple]) -> set[int]:
    """Items of a dent or bump: 2-4 steps, all on one side of the length that the same stretch of 2+ equal steps shows on both sides.
    Whatever else the contour does, those steps are the slip, not the plateaus (a curve never comes back to a length it left)."""
    out = set()
    for k in range(1, len(items)):
        for n in (2, 3, 4):
            e = k + n
            if e >= len(items) or any(items[m][2] is None for m in range(k - 1, e + 1)):
                continue
            a, c = items[k - 1][0], items[e][0]
            vs = [items[m][0] for m in range(k, e)]
            if a == c and (all(v < a for v in vs) or all(v > a for v in vs)) and \
                    sum(1 for _ in takewhile(lambda q: q[0] == a and q[2] is not None, items[k - 1::-1])) >= 2 and \
                    sum(1 for _ in takewhile(lambda q: q[0] == c and q[2] is not None, items[e:])) >= 2:
                out |= set(range(k, e))
    return out


def _off_monotone(vals: list[float]) -> list[tuple[int, bool]]:
    """(index, certain) of the steps to drop so that the rest only grows or only shrinks (a curve); every line (see _lines) counts as one
    step of its mean value, as heavy as it is long, and is never dropped. The cheaper way out of the two directions wins."""
    items, j, lines = [], 0, _lines(vals)
    for a, b in lines + [(len(vals), len(vals))]:
        items += [(v, 1, k) for k, v in enumerate(vals[j:a], j)]
        if a < len(vals):
            items.append((sum(vals[a:b + 1]) / (b - a + 1), b - a + 1, None))
        j = b + 1
    # two lines of one slope that meet end to end are one line with a phase slip at the join (2-3-2-3 | 3-2-3-2)
    joins = [(b, True) for (a, b), (c, d) in zip(lines, lines[1:])
             if c == b + 1 and b - a >= 3 and d - c >= 3 and abs(sum(vals[a:b + 1]) / (b - a + 1) - sum(vals[c:d + 1]) / (d - c + 1)) <= 0.25]
    dents = _dents(items)
    best = None
    for sign in (1, -1):
        score, prev = [], []
        for k, (v, w, _) in enumerate(items):
            opts = [(score[m], m) for m in range(k) if sign * items[m][0] <= sign * v and m not in dents]
            s, m = max(opts, default=(0, -1))
            score.append(s + w + 0.5 * (k in (0, len(items) - 1)) if k not in dents else -1e9)   # a tie keeps the ends: the dent is what sits between them
            prev.append(m)
        k = max(range(len(items)), key=lambda q: score[q], default=-1)
        total, keep = (score[k] if k >= 0 else 0), set()
        while k >= 0:
            keep.add(k)
            k = prev[k]
        if best is None or total > best[0]:
            best = (total, keep)
    few = sum(1 for m, it in enumerate(items) if it[2] is not None and m not in best[1]) <= 3     # two slips beside each other excuse nothing in a contour that is all slips
    out, k = [], 0
    while k < len(items):
        if items[k][2] is None or k in best[1]:
            k += 1
            continue
        e = k
        while e + 1 < len(items) and items[e + 1][2] is not None and e + 1 not in best[1]:
            e += 1
        kept = lambda r: [items[m] for m in r if m in best[1]]        # noqa: E731
        before, after = kept(range(k - 1, -1, -1)), kept(range(e + 1, len(items)))
        a, c = (before[0][0] if before else None), (after[0][0] if after else None)
        vs = [items[m][0] for m in range(k, e + 1)]
        # certain when a stretch of equal steps (2+, or a line) beside it shows the rhythm it breaks, on the same axis, and
        # it lies well off its neighbours or they are alike (a bump or dent); a wobble inside a changing curve is for an eye.
        # 1-px diagonals (0) open and close curves and corners: beside them the rhythm must show on both sides (4+ steps in all),
        # and a dent made of them needs neighbours at least as long as itself.
        free = lambda r: sum(items[m][1] for m in takewhile(lambda m: m in best[1], r)) + (not any(m not in best[1] for m in r))   # noqa: E731 steps to the next slip (the cut-short end run counts one more)
        fa, fc = free(range(k - 1, -1, -1)), free(range(e + 1, len(items)))
        # a slip with no good step beside it on both sides is an irregular, drawn shape; one good step between two slips is enough
        # when the other side of each shows a rhythm (3+ steps)
        sure = a is not None and c is not None and all(v * a >= 0 and v * c >= 0 for v in vs) and min(fa, fc) >= 1 and max(fa, fc) >= 2
        if sure:
            pa, pc = (sum(w for _, w, _ in takewhile(lambda q: q[0] == x, side)) for x, side in ((a, before), (c, after)))
            sure = (min(fa, fc) >= 2 or few and (pa if fa > fc else pc) >= 3) and (min(pa, pc) >= min(e - k + 1, 2) if set(vs) == {0} else pa + pc >= 4 and min(pa, pc) >= 2 if 0 in (a, c) else max(pa, pc) >= 2) and \
                (e > k or abs(a - c) <= 0.5 or max(max(min(a, c) - v, v - max(a, c)) for v in vs) >= 2)
        out += [(items[m][2], sure) for m in range(k, e + 1)]
        k = e + 1
    return out + joins


def _slips(runs: list[dict]) -> list[tuple[int, bool]]:
    """The runs that break the rhythm. Each piece (see _pieces) is a curve, whose steps only grow or only shrink,
    with lines in it, whose two neighbouring step lengths recur evenly; whatever has to go to make it so is a slip. The end runs of
    a piece, and the steps beside them, are cut short by what they meet (a corner, a join) and are not judged."""
    bad = []
    for piece in _pieces(runs):
        idx = piece[1:-1]
        if idx and runs[idx[0]]["axis"] is None:       # a 1-px diagonal join beside an end run is cut short as well
            idx = idx[1:]
        if idx and runs[idx[-1]]["axis"] is None:
            idx = idx[:-1]
        vals = [L._slope_value(runs[i]) for i in idx]
        found = _off_monotone(vals)
        weak = _long_period(vals, [j for j, _ in found])
        # the steps at its ends are cut short too: reported only as a look, and only when far off
        bad += [(idx[j], sure and j not in weak) for j, sure in found if 0 < j < len(idx) - 1]
        bad += [(idx[j], False) for j, _ in found if j in (0, len(idx) - 1) and len(idx) > 1 and abs(vals[j] - vals[1 if j == 0 else -2]) >= 2]
    return bad


def _long_period(vals: list[float], flagged: list[int]) -> set[int]:
    """Flagged steps that recur at equal gaps of 7 or more (2x8, 1, 2x8, 1): a long-period slope would look the same, so a `look`, not a `fix`.
    shortcut: a period of 5-7 steps with two recurrences stays a fix, as a slip every few steps is more likely than a slope that long."""
    out = set()
    for v in {vals[j] for j in flagged}:
        at = [j for j in flagged if vals[j] == v]
        gaps = [b - a - 1 for a, b in zip(at, at[1:])]
        if len(at) >= 2 and min(gaps) >= 7 and max(gaps) - min(gaps) <= 1 and all(len({vals[k] for k in range(a + 1, b)}) == 1 for a, b in zip(at, at[1:])):
            out |= set(at)
    return out


def _junctions(dark: np.ndarray) -> np.ndarray:
    """Dark pixels where three or more lines meet: walking round the pixel, dark and not-dark alternate at least three times."""
    p = np.pad(dark, 1)
    ring = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    return dark & (sum((~a & b).astype(int) for a, b in zip(ring, ring[1:] + ring[:1])) >= 3)


def jaggies(s: Sprite, band: np.ndarray):
    out, seen = [], set()
    meet = _junctions(s.dark)
    meet |= _near(meet, L._N8)            # the first step beside a junction is cut short too, like a chain end
    for _, m in _pair_masks(s):
        m = m & ~band
        for chain in L._thin_chains(m, s.edge):
            runs = L.chain_runs(chain)
            bad = _slips(runs)
            if not bad:
                continue
            inner = len(runs) - 2
            organic = len(runs) >= L.ORGANIC_MIN_RUNS and len(bad) >= ORGANIC * inner
            for i, sure in bad:
                px = [p for p in runs[i]["pixels"]]
                if any(p in seen for p in px):
                    continue
                seen.update(px)
                ys, xs = np.array([p[1] for p in px]), np.array([p[0] for p in px])
                # certain: a break in an otherwise regular line; breaks all along it mean a bend or an organic shape
                joint = bool(meet[ys, xs].any())          # a third line meets the contour here, so the step is cut short by a corner
                out.append(_finding("jaggy", "fix" if sure and not organic and not joint and len(runs) >= 6 else "look", ys, xs,
                                    f"step of {runs[i]['len']} px breaks the rhythm of its neighbours"
                                    + (" (the whole contour is irregular: organic shape?)" if organic else
                                       " (another line meets it here: a corner?)" if joint else "")))
    return out


# ---------------------------------------------------------------- stray pixels

def _line_dist(c, cols) -> float:
    """OKLab distance from c to the nearest straight segment between any two of the colours (one colour: that point)."""
    a = cols[:, None]
    ab = cols[None] - a
    d = (ab * ab).sum(-1)
    t = np.clip(((c - a) * ab).sum(-1) / np.where(d < 1e-12, 1.0, d), 0.0, 1.0)
    t = np.where(d < 1e-12, 0.0, t)
    return float(np.linalg.norm(c - (a + t[..., None] * ab), axis=-1).min())


def _intruder(c, cols) -> bool:
    """Brightness fits but the colour family does not: a neutral grey among warm tones, or a hue far from every neighbour's."""
    lit = [v for v in cols if v[0] > 0.3]                 # near-black outlines carry no hue
    chroma = np.hypot(c[1], c[2])
    colored = [v for v in lit if np.hypot(v[1], v[2]) > COLORED]
    if not colored:
        return False
    mean = float(np.mean([np.hypot(v[1], v[2]) for v in lit]))
    if chroma < 0.4 * mean and mean > 1.5 * COLORED:
        return True                                       # neutral among coloured neighbours
    if chroma < COLORED:
        return False
    hue = np.degrees(np.arctan2(c[2], c[1]))
    return all(abs((np.degrees(np.arctan2(v[2], v[1])) - hue + 180) % 360 - 180) > HUE_AWAY for v in colored)


def stray_pixels(s: Sprite):
    k = s.keys
    h, w = k.shape
    lab = ST._label(s.opaque, link=lambda dx, dy: k == ST._shifted(k, dx, dy, -2))   # exact-colour 8-connected pieces
    size = ST._count_by(lab, h * w)
    pieces = []
    small = (lab >= 0) & (size[np.maximum(lab, 0)] <= 2)
    sy, sx = np.nonzero(small)
    order = np.argsort(lab[sy, sx], kind="stable")
    sy, sx = sy[order], sx[order]
    _, starts = np.unique(lab[sy, sx], return_index=True)
    for ys, xs in zip(np.split(sy, starts[1:]), np.split(sx, starts[1:])):
        cells = set(zip(ys.tolist(), xs.tolist()))
        nb = {}
        for cy, cx in cells:
            for dx, dy in L._N8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and (ny, nx) not in cells and k[ny, nx] != -1:
                    nb[int(k[ny, nx])] = s.lab[ny, nx]
        if nb:                            # else floating in air: lint's orphan check
            pieces.append((ys, xs, nb))
    by_colour = {}
    for o in pieces:
        by_colour.setdefault(int(k[o[0][0], o[1][0]]), []).append(o)
    out = []
    for ys, xs, nb in pieces:
        c = s.lab[ys[0], xs[0]]
        cols = np.array(list(nb.values()))
        d = _line_dist(c, cols)
        lo, hi = min(v[0] for v in cols), max(v[0] for v in cols)
        fits = lo - RANGE_TOL < c[0] < hi + RANGE_TOL           # its brightness could be smoothing or shading
        flat = float(np.linalg.norm(cols[:, None] - cols[None], axis=-1).max()) < SMOOTH   # one flat material around it
        # texture: the same colour recurs as a speck in the same surroundings (sparkles in gold, pores): deliberate, so for
        # an eye, not a fix. A large area of the colour does not excuse it, and neither do two lone pixels.
        same = islice((o for o in by_colour[int(k[ys[0], xs[0]])] if o[2] is not nb and len(nb.keys() & o[2].keys()) >= 2), TEXTURE_SPECKS - 1)
        y0, x0 = max(0, ys.min() - NEAR_AREA), max(0, xs.min() - NEAR_AREA)
        near = lab[y0:ys.max() + NEAR_AREA + 1, x0:xs.max() + NEAR_AREA + 1]
        # or it touches the edge of a bigger piece of its own colour across a one-pixel gap (a gem's rim colour)
        rim = bool((((size[np.maximum(near, 0)] >= 3) & (near >= 0)) & (k[y0:ys.max() + NEAR_AREA + 1, x0:xs.max() + NEAR_AREA + 1] == k[ys[0], xs[0]])).any())
        texture = len(list(same)) >= TEXTURE_SPECKS - 1 or rim
        # a hue or grey that does not fit, or (in one flat material) a brightness beyond all its neighbours; not on the silhouette
        fix = not texture and d >= SMOOTH and not s.edge[ys, xs].any() and (fits and _intruder(c, cols) or flat and not fits and lo > 0.5 and d >= 0.14)    # in a dark or mid fill a lighter pixel may be a shine: a look
        if not fix and (d < (SMOOTH if flat else STRAY if fits else 0.12) or texture and not fits):
            continue                      # lies near a line between its neighbours, or is a repeated shine/speck
        out.append(_finding("stray_pixel", "fix" if fix else "look", ys, xs,
                            f"colour is {d * 100:.0f} units from any line between its neighbours"
                            + ((", and it is far " + ("lighter" if c[0] > hi else "darker") + " than the flat fill around it") if fix and not fits else ", and its hue or greyness does not fit them" if fix else "")
                            + (" (this colour recurs as specks: texture?)" if texture else "")
                            + ("" if fits else " (lighter/darker than all of them: a shine or a speck?)")))
    return out


# ------------------------------------------------------------------- outline gap

def outline_gaps(s: Sprite):
    """Silhouette pixels of another colour that break a one-colour outline: one pixel by lint's rule, or 2-3 in a row between
    outline pixels (a `fix`); 4-8 in a row are a `look`."""
    gaps, outline = L.find_outline_gaps(s.img)
    out, taken = [], set()
    if outline is not None:
        h, w = s.keys.shape
        for ys, xs in _comps(s.edge & (s.keys != outline)):
            if len(ys) < 2 or len(ys) > 8:
                continue
            cells = set(zip(ys.tolist(), xs.tolist()))
            ring = {(y + dy, x + dx) for y, x in cells for dx, dy in L._N8} - cells
            if sum(1 for y, x in ring if 0 <= y < h and 0 <= x < w and s.edge[y, x] and s.keys[y, x] == outline) >= 2:
                out.append(_finding("outline_gap", "fix" if len(ys) <= 3 else "look", ys, xs,
                                    "the closed outline is broken here" + ("" if len(ys) <= 3 else " (a long break: an opening or another material's border?)")))
                taken |= {(x, y) for y, x in cells}
    return out + [_finding("outline_gap", "fix", np.array([y]), np.array([x]), "the closed outline is broken here")
                  for x, y in gaps if (x, y) not in taken]


# -------------------------------------------------------------------------- run

def inspect(img: np.ndarray) -> dict:
    s = Sprite(img)
    bands, knots, band = double_outlines(s)
    findings = bands + knots + doubled_pixels(s, band) + jaggies(s, band) + stray_pixels(s) + outline_gaps(s)
    return {"sprite": s, "findings": findings}


def summarize(findings: list[dict], contour_px: int) -> dict:
    """Counts per check and class, and rates per 100 contour px (a double outline counts by its pixels, a corner by one)."""
    counts = {c: {"fix": 0, "look": 0} for c in CHECKS}
    units = {c: {"fix": 0, "look": 0} for c in CHECKS}
    for f in findings:
        counts[f["check"]][f["class"]] += 1
        units[f["check"]][f["class"]] += len(f["pixels"]) if f["check"] == "double_outline" else 1
    fix = sum(v["fix"] for v in counts.values())
    look = sum(v["look"] for v in counts.values())
    per100 = lambda n: round(100.0 * n / max(1, contour_px), 2)  # noqa: E731
    return {"counts": counts, "fix": fix, "look": look, "contour_px": contour_px,
            "fix_per_100_contour_px": per100(fix), "look_per_100_contour_px": per100(look),
            "per_check_per_100_contour_px": {c: {k: per100(n) for k, n in v.items()} for c, v in units.items()}}


# ---------------------------------------------------------------------- picture

_COLOR = {"fix": (255, 30, 30), "look": (0, 140, 255)}


def render(img: np.ndarray, findings: list[dict], crop=None, scale: int | None = None):
    """Enlarged sprite; each finding is boxed (red = fix, blue = look) with its number."""
    from PIL import ImageDraw
    from .render import _on_checker, _up
    x0, y0, w, h = crop or (0, 0, img.shape[1], img.shape[0])
    s = scale or max(2, min(24, 900 // max(w, h)))
    base = _up(_on_checker(img[y0:y0 + h, x0:x0 + w], 1), s)
    d = ImageDraw.Draw(base)
    for i, f in enumerate(findings, 1):
        bx, by, bw, bh = f["box"]
        if bx + bw <= x0 or by + bh <= y0 or bx >= x0 + w or by >= y0 + h:
            continue
        c = _COLOR[f["class"]]
        for px, py in f["pixels"]:
            d.rectangle([(px - x0) * s, (py - y0) * s, (px - x0) * s + s - 1, (py - y0) * s + s - 1], outline=c)
        d.text(((bx - x0) * s + 1, (by - y0) * s - 9), str(f.get("id", i)), fill=c)
    return base


# ----------------------------------------------------------------------- report

MAX_FINDINGS = 60


def parse_region(region: str, w: int, h: int):
    if not region.strip():
        return None
    try:
        x, y, rw, rh = (int(v) for v in region.replace(" ", "").strip("[]").split(","))
    except ValueError:
        raise ValueError("region must be 'x,y,width,height' in pixels") from None
    if rw < 1 or rh < 1 or x < 0 or y < 0 or x + rw > w or y + rh > h:
        raise ValueError(f"region {region!r} lies outside the {w}x{h} image")
    return x, y, rw, rh


def report(img: np.ndarray, region: str = "", reference: np.ndarray | None = None) -> dict:
    """The tool's answer plus the findings in full (key "all", for the picture). The whole image is judged;
    a region only limits what is listed and counted, so a region edge makes no false breaks."""
    box = parse_region(region, img.shape[1], img.shape[0])
    if not (img[..., 3] > 0).any():
        raise ValueError("nothing to inspect: the image has no opaque pixel (wrong layer or frame?)")
    res = inspect(img)
    found = res["findings"]
    if box:
        x0, y0, rw, rh = box
        found = [f for f in found if any(x0 <= x < x0 + rw and y0 <= y < y0 + rh for x, y in f["pixels"])]
    contour = res["sprite"].contour_px if not box else int(res["sprite"].contour[box[1]:box[1] + box[3], box[0]:box[0] + box[2]].sum())
    found.sort(key=lambda f: (f["class"] != "fix", f["check"], f["box"][1], f["box"][0]))
    for i, f in enumerate(found, 1):
        f["id"] = i
    out = {"size": [img.shape[1], img.shape[0]], **summarize(found, contour)}
    out["pass"] = out["fix"] == 0
    shown = found[:MAX_FINDINGS]
    out["findings"] = [{**f, "pixels": f["pixels"][:MAX_FINDING_PIXELS], "pixels_total": len(f["pixels"])} for f in shown]
    if len(found) > len(shown):
        out["note"] = f"{len(shown)} of {len(found)} findings listed (all 'fix' first); the counts cover all of them."
    if reference is not None:
        if not (reference[..., 3] > 0).any():
            raise ValueError("the reference image has no opaque pixel")
        ref = inspect(reference)
        out["reference"] = summarize(ref["findings"], ref["sprite"].contour_px)
    out["all"] = found
    return out
