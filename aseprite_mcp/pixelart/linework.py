"""Line repair as proposals: close the outline, even out jaggies, thin and tidy strokes.

Every step is `propose_*(ctx) -> list[Fix]` (see fixes.py) and never edits the
image. Outline work is judged against the sprite itself: the outline colour
near a gap is taken from the dark outline pixels nearby that sit next to the
same material. Fixes that remove pixels never change the silhouette, and no
step invents a line on a sprite or element that has no outline of its own.

    outline        dark 1-px silhouette outline, also across long stretches
                   with no outline at all
    jaggies        staircase rhythm: at most 6 verified pixel moves per line
    thinning       2-px parts of an otherwise 1-px contour (45 degrees too)
    corners        L-corner doubles
    banding        a strip of in-between tone that follows a line step for step
    doubles        sketchy parallel strokes one pixel apart
"""
from collections import Counter

import numpy as np

from . import lint as L
from .fixes import AIR, Fix, Proposer, SpriteContext, make_fix
from .structure import _N4, _N8, _components, _shifted

DARK = 0.35       # OKLab L at or below which a silhouette pixel reads as outline (as in lint)
RELATIVE = 0.15   # ... or this much darker than the body behind it (coloured outline)
MIN_SHARE = 0.35  # a shape needs this share of outline pixels to count as outlined
MAX_MOVES = 6     # jaggy moves per line chain
CROP_RUN = 20     # a perfectly straight silhouette run this long with little outline is a crop edge
STRAY_MAX = 3     # a gap this small that only touches outline pixels is a stray bit, not a gap
CROP_BREAK = 2    # a crop run may have breaks this short
SPARKLE_L = 0.85 # OKLab L above which a thin protrusion is a glint, not a limb
SPARKLE_MAX = 24  # a glint has at most this many pixels
PALE_L, PALE_C = 0.55, 0.07  # a hole in a pale, grey-ish material (gem, silver) is damage
JAGGY_WORK = 600_000  # window pixels propose_jaggies may scan for defects (about 2 s on an idle desktop); it then says so in ctx.notes
_VERIFY_REACH = 9  # _verify reads +-6 px around a move (plus 1 for q and _move's side pixel, plus 1 slack)


# ------------------------------------------------------------------ helpers

def _cache(ctx: SpriteContext, name: str, fn):
    store = ctx.__dict__.setdefault("_linework", {})
    if name not in store:
        store[name] = fn()
    return store[name]


def _near(mask: np.ndarray, nbrs=_N4) -> np.ndarray:
    """True where any neighbour in `nbrs` is set."""
    out = np.zeros_like(mask)
    for dx, dy in nbrs:
        out |= _shifted(mask, dx, dy, False)
    return out


def _outside_air(opaque: np.ndarray, min_hole: int = 24, pale: np.ndarray | None = None) -> np.ndarray:
    """Air that is outside the shape: reaches the canvas border or is a real hole.

    Small enclosed gaps (missing pixels inside a gem) are damage, not silhouette, and so is
    a gap of any size whose rim is mostly `pale` (a gem or silver part, not a ring or a handle).
    """
    h, w = opaque.shape
    out = np.zeros_like(opaque)
    for comp in _components(~opaque, conn8=False):
        ys, xs = np.array(comp).T
        if ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1:
            out[ys, xs] = True
        elif len(comp) >= min_hole:
            hole = np.zeros_like(opaque)
            hole[ys, xs] = True
            rim = _near(hole) & opaque
            if pale is None or pale[rim].mean() < 0.5:
                out[ys, xs] = True
    return out


def _air(ctx: SpriteContext) -> np.ndarray:
    def make():
        lab = ctx.lab
        pale = ctx.opaque & (lab[..., 0] > PALE_L) & (np.hypot(lab[..., 1], lab[..., 2]) < PALE_C)
        return _outside_air(ctx.opaque, pale=pale)
    return _cache(ctx, "air", make)


def _lined(ctx: SpriteContext) -> np.ndarray:
    """Silhouette pixels that read as outline: dark, or clearly darker than the body behind them."""
    def make():
        edge, lum = _edge(ctx), ctx.lab[..., 0]
        inner = ctx.opaque & ~edge
        cnt_in = _box3(inner.astype(float)) - inner
        mean_in = (_box3(np.where(inner, lum, 0.0)) - np.where(inner, lum, 0.0)) / np.maximum(cnt_in, 1)
        return edge & ((lum <= DARK) | ((cnt_in > 0) & (lum + RELATIVE < mean_in)))
    return _cache(ctx, "lined", make)


def crop_edges(ctx: SpriteContext) -> np.ndarray:
    """Crop cuts of the sprite (see _crop_edges), cached: other steps keep their hands off them too."""
    return _cache(ctx, "crop", lambda: _crop_edges(ctx, _lined(ctx)))


def _crop_edges(ctx: SpriteContext, lined: np.ndarray) -> np.ndarray:
    """Straight crop cuts: silhouette runs of CROP_RUN+ pixels, all facing air on one side, that are mostly not outline.

    A drawn contour is rarely dead straight for that long without a line on it; a cut-off pile is.
    Runs joined across 1-2 missing pixels count as one. A side with a dark outline 1-2 px behind it
    (a fringe along the straight side of an outlined object) is an outlined side, not a crop cut.
    """
    air, out = _air(ctx), np.zeros_like(ctx.opaque)
    dark = ctx.opaque & (ctx.lab[..., 0] <= DARK)
    for dx, dy in _N4:
        m = ctx.opaque & _shifted(air, dx, dy, False)
        outlined = lined | _shifted(dark, -dx, -dy, False) | _shifted(dark, -2 * dx, -2 * dy, False)
        m, ln, o = (m, outlined, out) if dy else (m.T, outlined.T, out.T)   # o is a view of out: runs along x
        for y in range(m.shape[0]):
            d = np.diff(np.r_[0, m[y], 0])
            runs: list[list[int]] = []
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if runs and a - runs[-1][1] <= CROP_BREAK:      # a missing pixel or two does not end the cut
                    runs[-1][1] = b
                else:
                    runs.append([a, b])
            for a, b in runs:
                if b - a >= CROP_RUN and ln[y, a:b].sum() < MIN_SHARE * m[y, a:b].sum():
                    o[y, a:b] = m[y, a:b]
    return out


def _sparkles(ctx: SpriteContext) -> np.ndarray:
    """Bright plus-shaped glints (1-px arms): thin in the silhouette, a few pixels, near-white."""
    opq = ctx.opaque
    solid = _box3((_box3(opq.astype(int)) == 9).astype(int)) > 0                # opening: 1-px arms do not survive
    thin = opq & ~solid & (ctx.lab[..., 0] > SPARKLE_L)
    out = np.zeros_like(opq)
    for comp in _components(thin):
        ys, xs = np.array(comp).T
        if len(comp) <= SPARKLE_MAX and any(
                all(0 <= y + dy < opq.shape[0] and 0 <= x + dx < opq.shape[1] and thin[y + dy, x + dx] for dx, dy in _N4)
                for y, x in comp):
            out[ys, xs] = True
    return out


def _edge(ctx: SpriteContext) -> np.ndarray:
    """Silhouette pixels: opaque, next to outside air, not touching another element."""
    return _cache(ctx, "edge", lambda: ctx.opaque & _near(_air(ctx)) & ~ctx.contact)


def _rgba(key: int) -> tuple[int, int, int, int]:
    return AIR if key == -1 else (*L._rgb(key), key & 255)


def _run_len(m: np.ndarray) -> np.ndarray:
    """Length of the horizontal run of True through each pixel."""
    out = np.zeros(m.shape, dtype=np.int32)
    for y in range(m.shape[0]):
        x = 0
        while x < m.shape[1]:
            if not m[y, x]:
                x += 1
                continue
            x2 = x
            while x2 < m.shape[1] and m[y, x2]:
                x2 += 1
            out[y, x:x2] = x2 - x
            x = x2
    return out


def _fill_key(keys: np.ndarray, line: np.ndarray, x: int, y: int) -> int | None:
    """Most common opaque non-line colour among the 4 neighbours, None when there is none."""
    h, w = keys.shape
    cands = [int(keys[y + dy, x + dx]) for dx, dy in _N4
             if 0 <= x + dx < w and 0 <= y + dy < h and not line[y + dy, x + dx] and keys[y + dy, x + dx] != -1]
    return Counter(cands).most_common(1)[0][0] if cands else None


def _box3(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    for dx, dy in _N8:
        out = out + _shifted(a, dx, dy, 0)
    return out


# ------------------------------------------------------------ outline close

def propose_outline_close(ctx: SpriteContext) -> list[Fix]:
    """Close gaps in the dark silhouette outline with a clean 1-px line.

    A gap is a connected run of silhouette pixels that are neither dark nor
    clearly darker than the body behind them, on a shape that is mostly
    outlined. Where the body is at least 3 px thick the edge pixels are
    recoloured; where it is thinner the line is added in the air instead, so
    no feature is eaten. Shapes with too little outline of their own (smoke,
    sparkles, selective outlines) are skipped as a whole, and bright plus-shaped
    glints are skipped even when they touch an outlined gem. Straight crop cuts
    (20+ px, hardly any outline, 1-2 missing pixels do not end one) are only
    reported, with a low confidence. A 1-3 px bit that hangs off the outline from
    outside is never ringed: removing it is offered at a low confidence.
    """
    opq, edge = ctx.opaque, _edge(ctx)
    if edge.sum() < 12:
        return []
    lum = ctx.lab[..., 0]
    lined = _lined(ctx)

    # Only shapes that carry an outline of their own: skips smoke, sparkles, selective outlines.
    ok_shape = np.zeros_like(opq)
    for comp in _components(opq):
        ys, xs = np.array(comp).T
        n_edge, n_lined = int(edge[ys, xs].sum()), int(lined[ys, xs].sum())
        if n_edge >= 8 and n_lined >= 4 and n_lined >= MIN_SHARE * n_edge:
            ok_shape[ys, xs] = True
    gaps = edge & ~lined & ok_shape & ~_sparkles(ctx)      # a glint keeps its white arms
    if not gaps.any():
        return []
    crop = crop_edges(ctx)

    # Local material colour: mean OKLab of the non-outline pixels around each pixel.
    body_ok = opq & ~lined
    cnt = _box3(body_ok.astype(float))
    body = np.stack([_box3(np.where(body_ok, ctx.lab[..., c], 0.0)) for c in range(3)], -1) / np.maximum(cnt, 1)[..., None]
    src = np.argwhere(lined & (cnt > 0))
    if not len(src):
        return []
    src_body, src_rgba = body[src[:, 0], src[:, 1]], ctx.img[src[:, 0], src[:, 1]]
    src_pen = 40 * np.maximum(0, lum[src[:, 0], src[:, 1]] - DARK)     # prefer the darker line colour
    thin = np.minimum(_run_len(opq), _run_len(opq.T).T) < 3
    air, free = _air(ctx), ctx.full[..., 3] == 0
    h, w = opq.shape

    ink = lined | (opq & (lum <= DARK))          # a line pixel with art on both sides is no longer a silhouette pixel
    fixes = []
    for comp, cropped in [(c, False) for c in _components(gaps & ~crop)] + [(c, True) for c in _components(gaps & crop)]:
        cells = set(comp)
        around = [[(y + dy, x + dx) for dx, dy in _N4
                   if 0 <= x + dx < w and 0 <= y + dy < h and opq[y + dy, x + dx] and (y + dy, x + dx) not in cells]
                  for y, x in comp]
        # A stray bit sticks out of the silhouette (one neighbour per pixel); a light pixel in the line
        # itself (outline of a dark body, outer layer of a 2-px outline) has the line on two sides: a gap.
        if len(comp) <= STRAY_MAX and all(len(a) <= 1 and all(ink[q] for q in a) for a in around):
            # A bit hanging off the outline from outside: ringing it would draw a knob, so only offer to remove it.
            fixes.append(make_fix("outline", f"stray {len(comp)} px bit outside the outline: remove it, do not ring it",
                                  0.6, [(x, y, AIR) for y, x in comp]))
            continue
        q = np.array(comp)                          # (y, x) rows
        pick = np.empty(len(q), dtype=int)
        for s in range(0, len(q), 512):             # nearest outline pixel of the same material
            part = q[s:s + 512]
            dist = np.hypot(part[:, None, 0] - src[None, :, 0], part[:, None, 1] - src[None, :, 1])
            d_e = np.linalg.norm(body[part[:, 0], part[:, 1]][:, None] - src_body[None], axis=-1)
            pick[s:s + 512] = np.argmin(dist + 40 * d_e + src_pen, axis=1)
        col = {(int(x), int(y)): tuple(int(v) for v in src_rgba[i]) for (y, x), i in zip(q, pick)}
        for (x, y) in list(col):                    # smooth: majority colour within 3 px
            votes = Counter(col[(x + dx, y + dy)] for dx in range(-3, 4) for dy in range(-3, 4)
                            if (x + dx, y + dy) in col)
            top = votes.most_common(1)[0]
            if votes[col[(x, y)]] < top[1]:
                col[(x, y)] = top[0]
        ends = {(x + dx, y + dy) for x, y in col for dx, dy in _N8
                if 0 <= x + dx < w and 0 <= y + dy < h and lined[y + dy, x + dx]}
        flanked = len(ends) >= 2 and len(col) <= 6   # a short break with line on both sides: recolour, even at a spike's tip
        px, added = {}, 0
        for (x, y), c in col.items():
            c = (*c[:3], 255)
            spots = [(x + dx, y + dy) for dx, dy in _N4
                     if 0 <= x + dx < w and 0 <= y + dy < h and free[y + dy, x + dx] and air[y + dy, x + dx]]
            if thin[y, x] and spots and not flanked:
                for s in spots:
                    px[s] = c
                added += 1
            else:
                px[(x, y)] = c
        px = {k: c for k, c in px.items() if free[k[1], k[0]] or edge[k[1], k[0]]}   # inside the sprite nothing is touched (eyes, nostrils, mouths)
        if not px:
            continue
        n = len(col)
        conf = 0.85 if len(ends) >= 2 and n <= 6 else 0.65 if len(ends) >= 2 and n <= 25 else 0.55   # only a short break is closed unasked
        what = f"close an outline gap of {n} px ({added} drawn in the air)"
        if added:      # a ring around a thin light part grows the silhouette and may be a blade or horn: only offered
            conf, what = min(conf, 0.6), what + ": a thin part, may be a blade or horn that needs no line"
        if cropped:    # a cut-off edge needs a redrawn silhouette, not a ruled line
            conf, what = min(conf, 0.5), f"straight crop edge of {n} px: redraw the silhouette instead of ruling a line"
        fixes.append(make_fix("outline", what, conf,
                              [(x, y, c) for (x, y), c in px.items()]))
    return fixes


# ----------------------------------------------------------------- jaggies

def _iso_regular(runs: list[dict]) -> bool:
    """A straight 2:1, 3:1, 1:2 or 1:3 line: the runs between its ends (tips where two lines meet left out)
    run along one axis and all have one length of 2-4, or two lengths that alternate."""
    inner = [r for i, r in enumerate(runs) if 0 < i < len(runs) - 1 and not L.is_vertex(runs, i)]
    if len(inner) < 3 or len({r["axis"] for r in inner}) != 1 or inner[0]["axis"] is None:
        return False
    lens = [r["len"] for r in inner]
    kinds = set(lens)
    return (len(kinds) == 1 and kinds <= {2, 3, 4}) or (len(kinds) == 2 and kinds <= {1, 2, 3, 4}
                                                         and all(a == b for a, b in zip(lens, lens[2:])))


def _bumps(runs: list[dict]) -> list[int]:
    """Runs of <= 2 px between longer same-axis runs whose sideways step reverses (a bump or a notch)."""
    out = []
    for i in range(1, len(runs) - 1):
        a, b, c = runs[i - 1], runs[i], runs[i + 1]
        if b["break"] or c["break"] or b["len"] > 2 or a["axis"] is None or a["axis"] != c["axis"]:
            continue
        if min(a["len"], c["len"]) < 2 or min(a["len"], c["len"]) <= b["len"]:
            continue
        s1 = (b["pixels"][0][0] - a["pixels"][-1][0], b["pixels"][0][1] - a["pixels"][-1][1])
        s2 = (c["pixels"][0][0] - b["pixels"][-1][0], c["pixels"][0][1] - b["pixels"][-1][1])
        k = 1 if a["axis"] == "h" else 0
        if s1[k] * s2[k] < 0:
            out.append(i)
    return out


def _defects(mask: np.ndarray) -> tuple[dict, int]:
    """Pixels that break the staircase rhythm (jaggies, bumps, L-corners) -> length of their run; score = flagged runs + 3 per L-corner (not pixels: a long flagged run must not outweigh the odd pixel)."""
    flagged, score = {}, 0
    for chain in L._thin_chains(mask):
        runs = L.chain_runs(chain)
        for i in set(L.jaggy_runs(runs)) | set(_bumps(runs)):
            flagged.update({p: runs[i]["len"] for p in runs[i]["pixels"]})
            score += 1
    corners = L.find_l_corners(mask)
    flagged.update({p: 1 for p in corners})
    return flagged, score + 3 * len(corners)


def _blocks(m: np.ndarray) -> int:
    return int((m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]).sum())


def _loose_edge(keys: np.ndarray, line: np.ndarray) -> int:
    """Silhouette pixels that are not line pixels (a move must not add any)."""
    opq = keys != -1
    return int((opq & _near(np.pad(~opq, 1, constant_values=False)[1:-1, 1:-1]) & ~line).sum())


def _clusters(flagged: dict) -> list[list]:
    """8-connected groups of flagged pixels (one defect each), the one with the shortest run first."""
    seen, out = set(), []
    for start in flagged:
        if start in seen:
            continue
        seen.add(start)
        group, stack = [], [start]
        while stack:
            c = stack.pop()
            group.append(c)
            for dx, dy in _N8:
                n = (c[0] + dx, c[1] + dy)
                if n in flagged and n not in seen:
                    seen.add(n)
                    stack.append(n)
        out.append(group)
    return sorted(out, key=lambda g: (min(flagged[p] for p in g), min(g, key=lambda p: (p[1], p[0]))))


def propose_jaggies(ctx: SpriteContext) -> list[Fix]:
    """Fix staircase jaggies of detected lines by minimal verified pixel moves.

    A move shifts one line pixel by 1 px (the line takes the neighbour's place,
    the freed pixel takes the colour from the other side, so no hole opens).
    Each candidate is tried on a small window and kept only when it lowers the
    defect score without splitting the line, thickening it, or exposing a
    non-line pixel on the silhouette. Greedy: the best move for the
    shortest-run defect that a move improves, at most MAX_MOVES per chain.
    Straight 2:1 / 3:1 / 1:2 / 1:3 lines and contours that are irregular all along are skipped. After scanning JAGGY_WORK pixels it returns what it has and
    appends a note to ctx.notes (never a silent cut).
    """
    h, w = ctx.opaque.shape
    wk = ctx.keys.copy()
    lines = ctx.lines.copy()
    fixes = []
    spent = [0]   # counted work, not time: the same sprite gives the same list however busy the machine is
    for _, mask, certain in ctx.line_masks:
        wm = mask.copy()
        memo: dict = {}          # (p, dir) -> (move, gain); a move only changes results within _VERIFY_REACH px
        for chain in L._thin_chains(mask):
            if spent[0] >= JAGGY_WORK:
                return _out_of_time(ctx, fixes)
            runs = L.chain_runs(chain)
            bad = L.jaggy_runs(runs)
            # Irregular all along (rocks, a heap of coins, foliage): drawn that way, as the linter says too.
            if _iso_regular(runs) or (len(runs) >= L.ORGANIC_MIN_RUNS and len(bad) >= L.ORGANIC_SHARE * (len(runs) - 2)):
                continue
            xs, ys = [p[0] for p in chain], [p[1] for p in chain]
            x0, x1, y0, y1 = max(0, min(xs) - 4), min(w, max(xs) + 5), max(0, min(ys) - 4), min(h, max(ys) + 5)
            changed: dict = {}
            for _ in range(MAX_MOVES):
                spent[0] += (y1 - y0) * (x1 - x0)
                flagged, _s = _defects(wm[y0:y1, x0:x1])
                if not flagged:
                    break
                best = None
                # Defects are tried shortest run first and the search stops at the first one a move can improve:
                # scoring every move around every defect (a window scan each) dominated the run time.
                for cluster in _clusters(flagged):
                    cand: dict = {}
                    for fx, fy in cluster:
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                c = (x0 + fx + dx, y0 + fy + dy)
                                cand[c] = min(cand.get(c, flagged[fx, fy]), flagged[fx, fy])
                    for (px, py), rl in sorted(cand.items()):
                        if spent[0] >= JAGGY_WORK:
                            break
                        if not (0 <= px < w and 0 <= py < h and wm[py, px]) or not ctx.editable[py, px] or ctx.contact[py, px]:
                            continue
                        for dx, dy in _N4:
                            if (px, py, dx, dy) not in memo:
                                mv = _move(ctx, wk, lines, px, py, px + dx, py + dy, dx, dy)
                                memo[px, py, dx, dy] = None if mv is None else (mv, _verify(wk, wm, lines, mv, (px, py), (px + dx, py + dy), memo, spent))
                            if memo[px, py, dx, dy] is None:
                                continue
                            mv, gain = memo[px, py, dx, dy]
                            # ties go to the pixel in the shortest run: the odd one out, not a long straight run
                            if gain is not None and (best is None or (gain, -rl) > best[0]):
                                best = ((gain, -rl), mv, (px, py), (px + dx, py + dy))
                    if best is not None:
                        break
                if best is None:
                    break
                _, mv, p, q = best
                for (mx, my), k in mv.items():
                    wk[my, mx] = k
                    changed[(mx, my)] = k
                wm[p[1], p[0]], wm[q[1], q[0]] = False, True
                lines[p[1], p[0]], lines[q[1], q[0]] = False, True
                memo = {k: v for k, v in memo.items()
                        if abs(k[0] - p[0]) > _VERIFY_REACH or abs(k[1] - p[1]) > _VERIFY_REACH}
            moved = [(x, y, _rgba(k)) for (x, y), k in changed.items() if k != ctx.keys[y, x]]
            if moved:
                n = len({m for m in changed})
                fixes.append(make_fix("jaggies", f"even out a line step with {n // 2 or 1} pixel move(s)",
                                      (0.8 if n <= 4 else 0.65) - (0 if certain else 0.1), moved))
    return _out_of_time(ctx, fixes) if spent[0] >= JAGGY_WORK else fixes


def _out_of_time(ctx: SpriteContext, fixes: list[Fix]) -> list[Fix]:
    ctx.notes.append(f"propose_jaggies stopped at its work limit ({JAGGY_WORK} window pixels): the jaggy list is incomplete; "
                     "run it again on one element (mask) or after fixing the worst lines")
    return fixes


def _move(ctx, wk, lines, px, py, qx, qy, dx, dy) -> dict | None:
    """New keys for moving the line pixel p onto its 4-neighbour q, or None when not allowed."""
    h, w = wk.shape
    ox, oy = px - dx, py - dy                      # the side the line leaves
    if not (0 <= qx < w and 0 <= qy < h and 0 <= ox < w and 0 <= oy < h):
        return None
    if lines[qy, qx] or not ctx.editable[qy, qx] or ctx.contact[qy, qx]:
        return None
    kp, kq, ko = int(wk[py, px]), int(wk[qy, qx]), int(wk[oy, ox])
    if kq == -1:                                   # outward: p takes the inner colour
        return None if ko == -1 or lines[oy, ox] or ctx.full[qy, qx, 3] else {(qx, qy): kp, (px, py): ko}
    if ko == -1:                                   # inward: the freed outer pixel becomes air
        return {(qx, qy): kp, (px, py): -1}
    return {(qx, qy): kp, (px, py): kq}            # inner swap


def _verify(wk, wm, lines, mv, p, q, memo, spent) -> int | None:
    """Score gain of a move on a window, None when any rule is broken.

    The window is centred on p, so the four moves of p share the "before" numbers (kept in memo).
    """
    h, w = wk.shape
    x0, x1, y0, y1 = max(0, p[0] - 7), min(w, p[0] + 8), max(0, p[1] - 7), min(h, p[1] + 8)
    sl = (slice(y0, y1), slice(x0, x1))
    m0, k0, l0 = wm[sl], wk[sl], lines[sl]
    m1, k1, l1 = m0.copy(), k0.copy(), l0.copy()
    for (mx, my), k in mv.items():
        k1[my - y0, mx - x0] = k
    for arr in (m1, l1):
        arr[p[1] - y0, p[0] - x0], arr[q[1] - y0, q[0] - x0] = False, True
    if (p[0], p[1], 0, 0) not in memo:
        spent[0] += m0.size
        memo[p[0], p[1], 0, 0] = (_defects(m0)[1], _blocks(m0), len(_components(m0)), int((k0 != -1).sum()), _loose_edge(k0, l0))
    before, blocks, ncomp, nopq, loose = memo[p[0], p[1], 0, 0]
    # cheap rules first: most candidates fail one of them and never reach the defect scan
    if _blocks(m1) > blocks or abs(int((k1 != -1).sum()) - nopq) > 1 or _loose_edge(k1, l1) > loose:
        return None
    if len(_components(m1)) != ncomp:
        return None
    spent[0] += m1.size
    after = _defects(m1)[1]
    return before - after if after < before else None


# ------------------------------------------------------- corners and thinning

def _mask_of(comp, shape) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    ys, xs = np.array(comp).T
    m[ys, xs] = True
    return m


def _fat(m: np.ndarray) -> np.ndarray:
    """Pixels inside a 2x2 block."""
    block = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    out = np.zeros_like(m)
    for dy in (0, 1):
        for dx in (0, 1):
            out[dy:dy + block.shape[0], dx:dx + block.shape[1]] |= block
    return out


def _doubled(m: np.ndarray) -> np.ndarray:
    """Pixels that double a stroke: inside a 2x2 block, or the corner of an L of three with an empty diagonal."""
    out = _fat(m)
    for hx in (-1, 1):
        for vy in (-1, 1):
            out |= m & _shifted(m, hx, 0, False) & _shifted(m, 0, vy, False) & ~_shifted(m, hx, vy, False)
    return out


def _simple(m: np.ndarray, x: int, y: int) -> bool:
    """Removing (x, y) keeps its 8 neighbours connected to each other: the line stays in one piece."""
    h, w = m.shape
    ring = {(x + dx, y + dy) for dx, dy in _N8 if 0 <= x + dx < w and 0 <= y + dy < h and m[y + dy, x + dx]}
    if not ring:
        return False
    seen, stack = set(), [next(iter(ring))]
    while stack:
        c = stack.pop()
        if c not in seen:
            seen.add(c)
            stack += [(c[0] + dx, c[1] + dy) for dx, dy in _N8 if (c[0] + dx, c[1] + dy) in ring]
    return seen == ring


def _contours(ctx: SpriteContext) -> np.ndarray:
    """Line pixels of silhouette contours: the outline plus the layer right under it."""
    return _cache(ctx, "contour", lambda: ctx.lines & _near(ctx.structure["roles"] == 1, _N8 + [(0, 0)]))


def propose_thinning(ctx: SpriteContext) -> list[Fix]:
    """Hand the inner layer of 2-px stretches of a contour back to the fill.

    Only contours whose width is mixed (mostly 1 px with 2-px parts, also on
    45 degree runs) are touched, and only the pixel that does not touch the
    air, so the silhouette and the outer line never move. A contour that is
    mostly 2 px wide is a deliberate weight and is left alone. Short parts and
    heavier contours are proposal-only (0.65, below the thorough-mode bar).
    """
    edge, keys, contour = _edge(ctx), ctx.keys, _contours(ctx)
    fixes = []
    for comp in _components(contour):
        sub = _mask_of(comp, contour.shape)
        if len(comp) < 12 or not (sub & edge).any():
            continue
        doubled = _doubled(sub)
        if doubled.sum() >= 0.4 * len(comp):
            continue
        work, removed = sub.copy(), np.zeros_like(sub)
        for y, x in zip(*np.nonzero(doubled & ~edge)):
            if _simple(work, x, y) and _fill_key(keys, contour, x, y) is not None:
                work[y, x], removed[y, x] = False, True
        for part in _components(removed):
            px = [(x, y, _rgba(_fill_key(keys, contour, x, y))) for y, x in part]
            fixes.append(make_fix("thinning", f"thin a 2-px part of a 1-px contour ({len(px)} px)",
                                  0.8 if 3 <= len(px) <= 12 and doubled.sum() < 0.2 * len(comp) else 0.65, px))
    return fixes


def propose_corners(ctx: SpriteContext) -> list[Fix]:
    """Remove L-corner doubles of 1-px lines. A corner on the silhouette is kept: it is the boundary pixel."""
    edge, keys, lines, contour = _edge(ctx), ctx.keys, ctx.lines, _contours(ctx)
    fixes = []
    straight = np.zeros_like(lines)                  # next to a straight 2:1 / 3:1 line nothing is a double
    for comp in _components(lines):
        sub = _mask_of(comp, lines.shape)
        for chain in L._thin_chains(sub):
            if _iso_regular(L.chain_runs(chain)):
                ys, xs = np.array(chain).T[::-1]
                straight[ys, xs] = True
    straight = straight | _near(straight, _N8)
    for comp in _components(lines):
        sub = _mask_of(comp, lines.shape)
        found = L.find_l_corners(sub)
        if not found or len(found) + _fat(sub).sum() >= 0.4 * len(comp):
            continue                                # a stroke drawn 2 px wide on purpose
        for x, y in found:
            k = _fill_key(keys, lines, x, y)
            if not edge[y, x] and not ctx.contact[y, x] and k is not None and not straight[y, x]:
                conf = 0.75 if contour[y, x] else 0.6       # a double is a drawing habit; inner line art may be drawn that way
                fixes.append(make_fix("corners", "remove an L-corner double", conf, [(x, y, _rgba(k))]))
    return fixes


def propose_banding(ctx: SpriteContext) -> list[Fix]:
    """Hand an anti-aliasing strip that hugs a line step for step back to the fill beyond it.

    Uses the linter's band finder (see lint.find_aa_bands); the pixels in the concave corners
    of steps, where AA belongs, stay. Proposal-only (0.6, below the thorough bar): a soft, doubled line can be the style.
    """
    keys, lines = ctx.keys, ctx.lines
    fixes = []
    for band in L.find_aa_bands(ctx.img):
        keep, px = set(band["keep"]), []
        for x, y in band["pixels"]:
            if (x, y) in keep:
                continue
            k = int(keys[y, x])
            fill = Counter(int(keys[y + dy, x + dx]) for dx, dy in _N4
                           if 0 <= y + dy < keys.shape[0] and 0 <= x + dx < keys.shape[1]
                           and keys[y + dy, x + dx] not in (-1, k) and not lines[y + dy, x + dx])
            if fill:
                px.append((x, y, _rgba(fill.most_common(1)[0][0])))
        if px:
            fixes.append(make_fix("banding", f"anti-aliasing strip follows a line step for step ({len(px)} px): offered, not applied automatically, "
                                  "because soft doubled lines can be the style", 0.6, px))
    return fixes


# ------------------------------------------------------------------ doubles

def propose_doubles(ctx: SpriteContext) -> list[Fix]:
    """Merge sketchy parallel strokes one pixel apart over at least 5 px.

    The outer stroke is kept (the one with air behind it), else the longer
    one. The other stroke's pixels become the colour beyond it; its two ends
    are bridged to the kept stroke so no stub is left. Medium confidence:
    two lines with a 1-px band between them can also be drawn that way.
    """
    lines, opq, keys, air, edge = ctx.lines, ctx.opaque, ctx.keys, _air(ctx), _edge(ctx)
    size = np.zeros(lines.shape, dtype=int)
    for comp in _components(lines):
        ys, xs = np.array(comp).T
        size[ys, xs] = len(comp)
    h, w = lines.shape
    fixes = []
    for ox, oy in ((0, 2), (2, 0)):
        mx, my = ox // 2, oy // 2
        pair = lines & _shifted(lines, ox, oy, False) & ~_shifted(lines, mx, my, False) & _shifted(opq, mx, my, False)
        for band in _components(pair):
            if len(band) < 5:
                continue
            ys, xs = np.array(band).T
            band.sort(key=lambda p: p[0] if np.ptp(ys) > np.ptp(xs) else p[1])   # along the stroke
            a = [(x, y) for y, x in band]
            b = [(x + ox, y + oy) for x, y in a]
            m = [(x + mx, y + my) for x, y in a]

            def behind(pts, sx, sy):
                return sum(any(0 <= x + sx * k < w and 0 <= y + sy * k < h and air[y + sy * k, x + sx * k]
                               for k in (1, 2, 3)) for x, y in pts)

            sa, sb = behind(a, -mx, -my), behind(b, mx, my)
            keep_a = sa > sb + 1 or (abs(sa - sb) <= 1 and max(size[y, x] for x, y in a) >= max(size[y, x] for x, y in b))
            drop, other = (b, a) if keep_a else (a, b)
            away = (mx, my) if keep_a else (-mx, -my)
            if any(edge[y, x] for x, y in drop):
                continue
            px = {}
            for i, (x, y) in enumerate(drop):
                if i in (0, len(drop) - 1):          # ends: bridge to the kept stroke
                    px[m[i]] = _rgba(int(keys[y, x]))
                    continue
                bx, by = x + away[0], y + away[1]
                far = int(keys[by, bx]) if 0 <= bx < w and 0 <= by < h and keys[by, bx] != -1 and not lines[by, bx] else None
                px[(x, y)] = _rgba(far if far is not None else int(keys[m[i][1], m[i][0]]))
            fixes.append(make_fix("doubles", f"merge a doubled stroke ({len(band)} px)", 0.55,
                                  [(x, y, c) for (x, y), c in px.items()]))
    return fixes


PROPOSERS: dict[str, Proposer] = {
    "outline": propose_outline_close,
    "jaggies": propose_jaggies,
    "thinning": propose_thinning,
    "corners": propose_corners,
    "banding": propose_banding,
    "doubles": propose_doubles,
}
