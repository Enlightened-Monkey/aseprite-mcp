"""Pixel-art linter: detects common craft mistakes in an RGBA image.

Every check takes an RGBA uint8 array (H, W, 4) and returns a list of
issues: {"check", "severity", "message", "pixels": [[x, y], ...]}.
Severities: "warning" (very likely a mistake) and "info" (worth a look;
may be intentional, e.g. a single highlight pixel).

Pixels with alpha 0 are transparent; everything else counts as opaque.
"""
from collections import Counter

import numpy as np

from .color import hue_delta, lightness, oklab, palette_budget, rgb_to_hex, rgb_to_hsv

_N8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
_N4 = [(0, -1), (-1, 0), (1, 0), (0, 1)]


def _keys(img: np.ndarray) -> np.ndarray:
    """Pack RGBA into one int per pixel; transparent pixels become -1."""
    a = img.astype(np.int64)
    k = (a[..., 0] << 24) | (a[..., 1] << 16) | (a[..., 2] << 8) | a[..., 3]
    return np.where(img[..., 3] > 0, k, -1)


def _rgb(key: int) -> tuple[int, int, int]:
    return (key >> 24) & 255, (key >> 16) & 255, (key >> 8) & 255


def _issue(check, severity, message, pixels):
    return {"check": check, "severity": severity, "message": message,
            "pixels": [[int(x), int(y)] for x, y in pixels]}


def _opaque_bbox_height(img: np.ndarray) -> int:
    rows = np.where((img[..., 3] > 0).any(axis=1))[0]
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


# ---------------------------------------------------------------- orphans

PARTICLE_REPEATS = 6


def check_orphans(img: np.ndarray) -> list[dict]:
    """Single pixels that share their colour with none of their 8 neighbours.

    A lone opaque pixel floating in transparency is a warning. Inside the
    sprite, singles whose lightness lies between two neighbours are treated
    as deliberate anti-aliasing and skipped; the rest are reported as info
    because a single pixel can be an intentional eye or highlight.
    """
    keys = _keys(img)
    h, w = keys.shape
    pad = np.pad(keys, 1, constant_values=-1)
    same = np.zeros((h, w), dtype=np.int8)
    transparent_nb = np.zeros((h, w), dtype=np.int8)
    for dx, dy in _N8:
        nb = pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        same += (nb == keys)
        transparent_nb += (nb == -1)
    singles = (keys != -1) & (same == 0)
    floating, noise = [], []
    light = lightness(img[..., :3])
    lpad = np.pad(light, 1, constant_values=np.nan)
    for y, x in zip(*np.nonzero(singles)):
        if transparent_nb[y, x] == 8:
            floating.append((x, y))
            continue
        nbs = [lpad[1 + y + dy, 1 + x + dx] for dx, dy in _N8 if pad[1 + y + dy, 1 + x + dx] != -1]
        lo, hi = min(nbs), max(nbs)
        if lo + 0.02 < light[y, x] < hi - 0.02:
            continue  # sits between neighbour values: reads as AA
        noise.append((x, y))
    # A colour used as a single pixel many times is a deliberate particle or
    # texture (snow, stars, rain, sparkle), not noise.
    per_colour = Counter(int(keys[y, x]) for x, y in noise)
    particle_keys = {k for k, n in per_colour.items() if n >= PARTICLE_REPEATS}
    particles = [(x, y) for x, y in noise if int(keys[y, x]) in particle_keys]
    noise = [(x, y) for x, y in noise if int(keys[y, x]) not in particle_keys]
    issues = []
    if floating:
        issues.append(_issue("orphans", "warning",
            f"{len(floating)} isolated pixel(s) floating in transparency; delete them or connect them to the sprite.",
            floating))
    if noise:
        issues.append(_issue("orphans", "info",
            f"{len(noise)} single pixel(s) differ from all neighbours and are not between neighbour values. "
            "Keep only deliberate ones (eye, shine); stray dots read as noise.", noise))
    if particles:
        cols = ", ".join(rgb_to_hex(_rgb(k)) for k in sorted(particle_keys)[:6])
        issues.append(_issue("particles", "info",
            f"{len(particles)} single pixel(s) in {len(particle_keys)} colour(s) that repeat as single pixels "
            f"({cols}): read as deliberate particles or texture (snow, stars, sparkle). Left out of the noise "
            "count.", particles))
    return issues


# ---------------------------------------------------------- line colours

def _thin_ratio(mask: np.ndarray) -> float:
    """Share of a mask's pixels that are not part of any 2x2 block."""
    block = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    fat = np.zeros_like(mask)
    for dy in (0, 1):
        for dx in (0, 1):
            fat[dy:dy + block.shape[0], dx:dx + block.shape[1]] |= block
    n = mask.sum()
    return float((mask & ~fat).sum() / n) if n else 0.0


def line_colors(img: np.ndarray) -> list[tuple[int, bool]]:
    """Colours that are used as lines (outline / line art).

    The colour dominating the silhouette edge (>= 25% of edge pixels), plus
    any dark colour (in the darkest third) whose pixels are almost all 1 px
    thin. Line rules (L-corners, staircase rhythm) apply to these colours
    only; shading clusters have their own logic. Returns (colour key,
    is_outline) pairs; findings on non-outline colours are less certain.
    """
    keys = _keys(img)
    h, w = keys.shape
    pad = np.pad(keys, 1, constant_values=-1)
    edge = np.zeros((h, w), dtype=bool)
    for dx, dy in _N4:
        edge |= pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == -1
    edge &= keys != -1
    out = set()
    edge_counts = Counter(int(k) for k in keys[edge])
    total = sum(edge_counts.values())
    outline = {k for k, n in edge_counts.items() if n >= 0.25 * total}
    out |= outline
    opaque = keys != -1
    if opaque.any():
        light = lightness(img[..., :3])
        dark_cut = float(np.percentile(light[opaque], 33))
        for k in np.unique(keys[opaque]):
            k = int(k)
            mask = keys == k
            if mask.sum() >= 12 and float(lightness(_rgb(k))) <= dark_cut and _thin_ratio(mask) >= 0.85:
                out.add(k)
    return [(k, k in outline) for k in sorted(out)]


def _resolve_line_colors(img, colors):
    """(key, certain) pairs: auto-detected, or exactly the given hex colours."""
    if colors is None:
        return line_colors(img)
    from .color import hex_to_rgb
    wanted = {hex_to_rgb(c) for c in colors}
    return [(int(k), True) for k in np.unique(_keys(img)) if k != -1 and _rgb(int(k)) in wanted]


def line_masks(img, colors=None) -> list[tuple[int, np.ndarray, bool]]:
    """(colour key, mask, certain) for every line colour.

    With explicit colours, the mask is every pixel of that colour. Otherwise
    the line art is detected by shape (see structure.analyze) and certainty
    is judged per pixel: a colour yields one mask of its silhouette outline
    pixels (certain) and one of its inner line pixels (reported at info
    level), so dark shading in the same colour is left out and an outline
    colour reused inside does not make the inner lines "certain".
    """
    keys = _keys(img)
    if colors is not None:
        return [(k, keys == k, True) for k, _ in _resolve_line_colors(img, colors)]
    from .structure import analyze as _structure
    res = _structure(img)
    out = []
    for k in np.unique(keys[res["lines"]]):
        k = int(k)
        mask = res["lines"] & (keys == k)
        for certain in (True, False):
            part = mask & (res["outline"] == certain)
            if part.any():
                out.append((k, part, certain))
    return out


def _split_by_certainty(check, found, warn_msg):
    sure = [p for p, c in found if c]
    unsure = [p for p, c in found if not c]
    issues = []
    if sure:
        issues.append(_issue(check, "warning", warn_msg(len(sure)), sure))
    if unsure:
        issues.append(_issue(check, "info", warn_msg(len(unsure)) +
                             " (On inner line art; ignore if the line is drawn that way on purpose.)", unsure))
    return issues


# ---------------------------------------------------------- L-corners

def _l_candidates(m: np.ndarray, keep_joins: bool = True) -> np.ndarray:
    """Pixels that are redundant corners of a 1-px stroke, judged on mask `m`.
    keep_joins=False also takes the corner at the end of a 4+ px run (for a stroke known to be one curve)."""
    h, w = m.shape
    pad = np.zeros((h + 6, w + 6), dtype=bool)   # views of one padded copy: this runs thousands of times on small windows
    pad[3:-3, 3:-3] = m

    def at(dx, dy):
        return pad[3 + dy:3 + dy + h, 3 + dx:3 + dx + w]

    straight = (at(-1, 0) & at(1, 0)) | (at(0, -1) & at(0, 1))  # middle of a run or a T-junction
    out = np.zeros_like(m)
    for hx in (-1, 1):
        for vy in (-1, 1):
            ok = m & ~straight & at(hx, 0) & at(0, vy) & ~at(hx, vy)  # empty diagonal: a thin line
            if not ok.any():
                continue
            for ox, oy in _N8:
                # Every other stroke neighbour must stay connected to H or V without P.
                if (ox, oy) not in ((hx, 0), (0, vy)) and max(abs(ox - hx), abs(oy)) > 1 \
                        and max(abs(ox), abs(oy - vy)) > 1:
                    ok &= ~at(ox, oy)
            # Both arms >= 3 px long: a deliberate right angle.
            ok &= ~(at(hx, 0) & at(2 * hx, 0) & at(0, vy) & at(0, 2 * vy))
            # A 4+ px wall meeting a line is a join (an isometric edge on a vertical), not a double.
            if keep_joins:
                ok &= ~(at(hx, 0) & at(0, vy) & at(0, 2 * vy) & at(0, 3 * vy))
                ok &= ~(at(0, vy) & at(hx, 0) & at(2 * hx, 0) & at(3 * hx, 0))
            out |= ok
    return out


def find_l_corners(mask: np.ndarray, silhouette: np.ndarray | None = None, keep_joins: bool = True) -> list[tuple[int, int]]:
    """Redundant corner pixels of 1-px strokes ("pixel-perfect" violations).

    A pixel P is redundant when it has a horizontal neighbour H and a
    vertical neighbour V in the stroke, the cell diagonal between H and V is
    empty (so this is a thin line, not a filled area), every other stroke
    neighbour of P stays connected to H or V without P, and the corner is not
    a deliberate right angle (both arms at least 3 px long).

    Two corners side by side on a staircase are alternatives: either one can
    go, not both. All candidates are collected first and conflicts are
    resolved by position, not scan order: the pixel on the silhouette boundary
    (`silhouette`, bool mask; air touching) stays and its inner twin goes.
    Without a silhouette, ties are settled by coordinates and carry no meaning.
    """
    m = mask.copy()
    found = []
    while True:
        ys, xs = np.nonzero(_l_candidates(m, keep_joins))
        if not len(ys):
            return found
        order = sorted(zip(ys.tolist(), xs.tolist()),
                       key=lambda p: (bool(silhouette[p]) if silhouette is not None else False, p))
        blocked = np.zeros_like(m)
        for y, x in order:
            if blocked[y, x]:
                continue
            found.append((x, y))
            m[y, x] = False
            # A removal can change candidates up to 2 px away: settle them next round.
            blocked[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = True


def check_l_corners(img: np.ndarray, colors: list[str] | None = None) -> list[dict]:
    edge = _silhouette_edge(_keys(img))
    found = []
    for key, mask, certain in line_masks(img, colors):
        found += [(p, certain) for p in find_l_corners(mask, edge)]
    return _split_by_certainty("l_corners", found, lambda n:
        f"{n} doubled corner pixel(s) thicken 1-px lines into L-shapes; remove them so the "
        "line steps diagonally (pixel-perfect).")


# ------------------------------------------------------------ jaggies

def _thin_chains(mask: np.ndarray, silhouette: np.ndarray | None = None) -> list[list[tuple[int, int]]]:
    """Ordered pixel chains of the 1-px-wide parts of a mask.

    Pixels inside any 2x2 block are fills, not lines, and are dropped; so
    are redundant L-corners. Junction pixels (3+ neighbours) split chains.
    """
    m = mask.copy()
    block = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    fat = np.zeros_like(m)
    for dy in (0, 1):
        for dx in (0, 1):
            fat[dy:dy + block.shape[0], dx:dx + block.shape[1]] |= block
    m &= ~fat
    for x, y in find_l_corners(m, silhouette):
        m[y, x] = False
    pts = list(zip(*np.nonzero(m)))
    on = {(x, y) for y, x in pts}   # a set lookup beats indexing the array: this runs thousands of times on small windows

    def nbs(x, y):
        return [(x + dx, y + dy) for dx, dy in _N8 if (x + dx, y + dy) in on]

    degree = {(x, y): len(nbs(x, y)) for y, x in pts}
    ok = {p for p, d in degree.items() if d <= 2}
    seen, chains = set(), []
    starts = [p for p in ok if degree[p] <= 1 or any(q not in ok for q in nbs(*p))]
    starts += sorted(ok)  # loops have no endpoint; any pixel will do
    for s in starts:
        if s in seen or s not in ok:
            continue
        chain, cur = [s], s
        seen.add(s)
        while True:
            nxt = [q for q in nbs(*cur) if q in ok and q not in seen]
            if not nxt:
                break
            # Prefer orthogonal steps so diagonal shortcuts do not skip pixels.
            nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
            cur = nxt[0]
            seen.add(cur)
            chain.append(cur)
        if len(chain) >= 4:
            chains.append(chain)
    return chains


def chain_runs(chain: list[tuple[int, int]]) -> list[dict]:
    """Split an ordered chain into runs (steps) between diagonal moves.

    Each run is {"axis": "h"|"v"|None, "len": n, "pixels": [...]}; runs of
    one pixel have no axis. A turn without a diagonal (a deliberate corner)
    starts a new segment, marked by "break": True on the next run.
    """
    runs = [{"axis": None, "len": 1, "pixels": [chain[0]], "break": False}]
    for a, b in zip(chain, chain[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        cur = runs[-1]
        if dx and dy:
            runs.append({"axis": None, "len": 1, "pixels": [b], "break": False})
            continue
        axis = "h" if dy == 0 else "v"
        if cur["axis"] in (None, axis):
            cur["axis"] = axis
            cur["len"] += 1
            cur["pixels"].append(b)
        else:
            runs.append({"axis": axis, "len": 1, "pixels": [b], "break": True})
    return runs


def _slope_value(run) -> float:
    """Order runs by steepness: long horizontal > ... > 45 deg > ... > long vertical."""
    if run["axis"] == "v":
        return -float(run["len"] - 1)
    return float(run["len"] - 1)


def _turn(a: dict, b: dict, k: int) -> int:
    """Sideways step (-1, 0, 1) from the end of run a to the start of run b along axis k (0 = x, 1 = y)."""
    d = int(b["pixels"][0][k] - a["pixels"][-1][k])
    return (d > 0) - (d < 0)


def is_vertex(runs: list[dict], i: int) -> bool:
    """Run i is the tip where two straight lines meet: the sideways step reverses and the run is longer than both neighbours."""
    a, b, c = runs[i - 1], runs[i], runs[i + 1]
    if a["axis"] is None or a["axis"] != c["axis"] or b["axis"] != a["axis"] or b["len"] <= max(a["len"], c["len"]):
        return False
    k = 1 if a["axis"] == "h" else 0
    return _turn(a, b, k) * _turn(b, c, k) < 0


def jaggy_runs(runs: list[dict]) -> list[int]:
    """Indices of runs that break the staircase rhythm.

    Interior runs only (the first and last are truncated by the chain ends).
    Plateaus are collapsed, then a run is a jaggy when it is a local extreme
    that sits right next to another local extreme (a zig-zag such as 1-2-1
    or 3-2-3 inside a trend), or an outlier between two equal neighbours
    (2-2-1-2-2). Steady alternation of two lengths over 4+ runs (2-3-2-3,
    3-1-3-1) is how non-integer slopes look and is accepted, and so is the
    longer run at the tip where two straight lines meet (the corner of an
    isometric tile).
    """
    segs, cur = [], []
    for i, r in enumerate(runs):
        if r["break"] and cur:
            segs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        segs.append(cur)

    bad = set()
    for seg in segs:
        idx = seg[1:-1]
        if len(idx) < 3:
            continue
        vals = [_slope_value(runs[i]) for i in idx]
        # Collapse plateaus to (value, [indices]).
        groups = []
        for i, v in zip(idx, vals):
            if groups and groups[-1][0] == v:
                groups[-1][1].append(i)
            else:
                groups.append((v, [i]))
        ext = []
        for g in range(1, len(groups) - 1):
            a, b, c = groups[g - 1][0], groups[g][0], groups[g + 1][0]
            if (b > a and b > c) or (b < a and b < c):
                ext.append(g)
        # Windows of consecutive extremes = zig-zags.
        g = 0
        while g < len(ext):
            j = g
            while j + 1 < len(ext) and ext[j + 1] == ext[j] + 1:
                j += 1
            window = list(range(ext[g] - 1, ext[j] + 2))
            wvals = {groups[k][0] for k in window}
            periodic = len(wvals) == 2 and len(window) >= 4
            if j > g and not periodic:
                for k in range(ext[g], ext[j] + 1):
                    bad.update(groups[k][1])
            elif j == g:
                k = ext[g]
                single = len(groups[k][1]) == 1
                same_sides = groups[k - 1][0] == groups[k + 1][0]
                plateau_sides = len(groups[k - 1][1]) >= 2 or len(groups[k + 1][1]) >= 2
                if single and same_sides and plateau_sides and not is_vertex(runs, groups[k][1][0]):
                    bad.update(groups[k][1])
            g = j + 1
    return sorted(bad)


ORGANIC_SHARE = 0.5   # share of a chain's steps that are irregular
ORGANIC_MIN_RUNS = 12


def check_jaggies(img: np.ndarray, colors: list[str] | None = None) -> list[dict]:
    found, organic = [], []
    for key, mask, certain in line_masks(img, colors):
        for chain in _thin_chains(mask):
            runs = chain_runs(chain)
            bad = jaggy_runs(runs)
            # A contour that is irregular all along (rocks, a heap, foliage) is drawn
            # that way; a step that breaks an otherwise regular line is a mistake.
            if len(runs) >= ORGANIC_MIN_RUNS and len(bad) >= ORGANIC_SHARE * (len(runs) - 2):
                organic += [p for i in bad for p in runs[i]["pixels"]]
                continue
            for i in bad:
                found += [(p, certain) for p in runs[i]["pixels"]]
    issues = _split_by_certainty("jaggies", found, lambda n:
        f"{n} pixel(s) in line steps that break the staircase rhythm. Straight lines need equal "
        "steps; curves need step lengths that shrink then grow smoothly (e.g. 4-3-2-1-1-2-3-4, not 3-1-3 "
        "or 1-2-1).")
    if organic:
        issues.append(_issue("jaggies", "info",
            f"{len(organic)} pixel(s) in contours that are irregular all along (rocks, a heap, foliage). "
            "Fine when the shape is organic; smooth the steps only if it should read as a clean curve.",
            organic))
    return issues


# ------------------------------------------------------------ banding

def _row_runs(keys_row: np.ndarray) -> list[tuple[int, int, int]]:
    runs, start = [], 0
    for x in range(1, len(keys_row) + 1):
        if x == len(keys_row) or keys_row[x] != keys_row[start]:
            if keys_row[start] != -1:
                runs.append((int(keys_row[start]), start, x - 1))
            start = x
    return runs


def band_chains(keys: np.ndarray, min_rows: int = 3) -> list[list[dict]]:
    """Runs of colour B that copy a staircase of colour A step for step.

    Row by row, an A-run (a step, at most 8 px) is directly followed (or
    preceded, `side` -1) by a B-run (a strip, at most 3 px wide). A band is
    3+ consecutive rows where the A-runs form a staircase,
    the B-runs keep the same length and cover more than 60% of the A-step
    they hug (anti-aliasing about half a step long is fine; a full copy of
    the step is banding). Thin 1-px bands need one more row. A-B-A / B-A-B
    stripes between parallel lines are not bands.

    Returns chains of {"row", "a": (a0, a1), "b": (b0, b1), "side", "a_color",
    "b_color"} in row order.
    """
    rows = [_row_runs(keys[y]) for y in range(keys.shape[0])]
    pairs = []  # per row: list of (a, b, a_run, b_run, side)
    for runs in rows:
        p = []
        for i, (ca, a0, a1) in enumerate(runs):
            for j, side in ((i + 1, 1), (i - 1, -1)):
                if 0 <= j < len(runs):
                    cb, b0, b1 = runs[j]
                    if cb == ca or not (b0 == a1 + 1 if side == 1 else b1 == a0 - 1):
                        continue
                    # Bands are thin strips along a line's steps, not shading regions.
                    if b1 - b0 + 1 > 3 or a1 - a0 + 1 > 8:
                        continue
                    k, m = j + side, i - side
                    if 0 <= k < len(runs) and runs[k][0] == ca and (
                            runs[k][1] == b1 + 1 if side == 1 else runs[k][2] == b0 - 1):
                        continue
                    if 0 <= m < len(runs) and runs[m][0] == cb and (
                            runs[m][2] == a0 - 1 if side == 1 else runs[m][1] == a1 + 1):
                        continue
                    p.append((ca, cb, (a0, a1), (b0, b1), side))
        pairs.append(p)
    # Next-row lookup by (colours, side): chains look for the same band one row down.
    index = []
    for p in pairs:
        row = {}
        for cand in p:
            row.setdefault((cand[0], cand[1], cand[4]), []).append(cand)
        index.append(row)

    chains, used = [], set()
    for y in range(len(pairs)):
        for start in pairs[y]:
            if (y, start) in used:
                continue
            chain = [(y, start)]
            cy, cur = y, start
            while cy + 1 < len(pairs):
                ca, cb, (a0, a1), (b0, b1), side = cur
                nxt = None
                for cand in index[cy + 1].get((ca, cb, side), ()):
                    na, nb, (c0, c1), (d0, d1), nside = cand
                    stair = c0 == a1 + 1 or c1 == a0 - 1
                    if stair and d1 - d0 == b1 - b0:
                        nxt = cand
                        break
                if not nxt:
                    break
                cy, cur = cy + 1, nxt
                chain.append((cy, cur))
            thin = all(b1 == b0 for _, (_, _, _, (b0, b1), _) in chain)
            cover = sum((b1 - b0 + 1) / (a1 - a0 + 1) for _, (_, _, (a0, a1), (b0, b1), _) in chain) / len(chain)
            if len(chain) >= (min_rows + 1 if thin else min_rows) and cover > 0.6:
                used.update(chain)
                chains.append([{"row": ry, "a": a, "b": b, "side": side, "a_color": ca, "b_color": cb}
                               for ry, (ca, cb, a, b, side) in chain])
    return chains


def band_is_aa(chain: list[dict], k: np.ndarray, lmask: np.ndarray, lum: np.ndarray) -> bool:
    """Is this band anti-aliasing copying a line's staircase?

    True when most of the staircase it hugs is detected line art and the
    band's tone lies between the line and what is beyond the band. Parallel
    tone strips that model a form (a tusk, a rope, a pipe) are not.
    """
    first = chain[0]
    a_line = sum(lmask[st["row"], st["a"][0]:st["a"][1] + 1].sum() * 2 > st["a"][1] - st["a"][0] + 1
                 for st in chain)
    far = first["b"][1] + 1 if first["side"] == 1 else first["b"][0] - 1
    if a_line < len(chain) / 2 or not 0 <= far < k.shape[1] or k[first["row"], far] == -1:
        return False
    la = float(lum[first["row"], first["a"][0]])
    lb = float(lum[first["row"], first["b"][0]])
    lf = float(lum[first["row"], far])
    return min(la, lf) < lb < max(la, lf)


def check_banding(img: np.ndarray, min_rows: int = 3) -> list[dict]:
    from .structure import analyze as _structure
    keys = _keys(img)
    lines = _structure(img)["lines"]
    lum = lightness(img[..., :3])
    aa_px, form_px = [], []
    for transposed in (False, True):
        k = keys.T if transposed else keys
        lm, lu = (lines.T, lum.T) if transposed else (lines, lum)
        for chain in band_chains(k, min_rows):
            px = [(st["row"], c) if transposed else (c, st["row"])
                  for st in chain for c in range(st["b"][0], st["b"][1] + 1)]
            (aa_px if band_is_aa(chain, k, lm, lu) else form_px).extend(px)
    issues = []
    if aa_px:
        issues.append(_issue("banding", "warning",
            f"{len(aa_px)} pixel(s) of anti-aliasing copy a line's staircase step for step (banding). Shorten "
            "the AA to about half a step from the corner, drop it on some steps, or use a darker shade so it "
            "merges with the line.", aa_px))
    if form_px:
        issues.append(_issue("banding", "info",
            f"{len(form_px)} pixel(s) form parallel tone strips that follow a staircase. Fine when they model "
            "a form (a tusk, a rope, a rounded edge); if they only echo the outline, vary their length.",
            form_px))
    return issues


# ------------------------------------------------------------- pillow

PILLOW_SPREAD = 0.05  # lightness within a ring


def check_pillow_shading(img: np.ndarray) -> list[dict]:
    """Shading that brightens toward the centre equally from every side.

    Rings are measured by distance from the silhouette edge; a uniform
    outline ring (one colour) is skipped. Pillow shading shows lightness
    rising ring after ring while the first shaded ring is about equally
    dark on all four sides (no light direction) and every ring is one tone
    all round.
    """
    opaque = img[..., 3] > 0
    if opaque.sum() < 64:
        return []
    keys = _keys(img)
    light = lightness(img[..., :3])
    depth = np.zeros(opaque.shape, dtype=np.int32)
    cur = opaque.copy()
    d = 0
    while cur.any() and d < 10:
        d += 1
        depth[cur] = d
        pad = np.pad(cur, 1)
        cur = cur & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    first = 1
    ring1 = Counter(int(k) for k in keys[depth == 1])
    if ring1 and ring1.most_common(1)[0][1] >= 0.7 * sum(ring1.values()):
        first = 2  # skip a solid outline
    # Bands may be wider than one ring: lightness must never fall, and rise
    # in at least two clear steps.
    rings = [k for k in range(first, first + 6) if (depth == k).sum() >= 8]
    if len(rings) < 3:
        return []
    # Pillow shading is a function of depth alone: each ring is about one tone all
    # round. Painted texture, features and a light direction spread the rings.
    # Only the outer four are judged: deeper rings of an irregular shape are mixed by its far ends.
    for k in rings[:4]:
        r = light[depth == k]
        if (np.abs(r - np.median(r)) < PILLOW_SPREAD).mean() < 0.8:
            return []
    means = [light[depth == k].mean() for k in rings]
    steps = np.diff(means)
    if steps.min() < -0.02 or (steps > 0.02).sum() < 2:
        return []
    ring = depth == rings[0]
    ys, xs = np.nonzero(ring)
    cy, cx = ys.mean(), xs.mean()
    row = np.arange(opaque.shape[0])[:, None]
    col = np.arange(opaque.shape[1])[None, :]
    sides = [light[ring & (row < cy)].mean(), light[ring & (row >= cy)].mean(),
             light[ring & (col < cx)].mean(), light[ring & (col >= cx)].mean()]
    if max(sides) - min(sides) > 0.04:
        return []
    return [_issue("pillow_shading", "warning",
        "Shading gets lighter toward the centre equally from every edge (pillow shading). Pick one light "
        "direction: lit side lighter, opposite side darker, and let shadows follow the form.",
        [(x, y) for y, x in zip(*np.nonzero(ring))])]


# ------------------------------------------------------------ colours

NEAR_DELTA = 3.0
SPECK_SIZE = 3       # same-colour regions up to this size are specks, not ramp steps
MAX_PAIR_COLORS = 3000


def near_duplicate_pairs(cols: np.ndarray, delta: float = NEAR_DELTA) -> np.ndarray:
    """(i, j) index pairs, i < j, of colours (n, 3) closer than `delta` in OKLab x 100."""
    lab = oklab(cols) * 100
    out = []
    step = max(1, 2_000_000 // max(1, len(cols)))
    for i0 in range(0, len(cols), step):
        d = np.linalg.norm(lab[i0:i0 + step, None] - lab[None], axis=-1)
        i, j = np.nonzero(d < delta)
        keep = j > i + i0
        out.append(np.stack([i[keep] + i0, j[keep]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=int)


def check_colors(img: np.ndarray) -> list[dict]:
    keys = _keys(img)
    counts = Counter(int(k) for k in keys[keys != -1])
    issues = []
    height = _opaque_bbox_height(img)
    budget = palette_budget(height)
    n = len(counts)
    if n > budget["max_colors"]:
        issues.append(_issue("color_count", "warning" if n > budget["max_colors"] * 1.5 else "info",
            f"{n} colours for a sprite {height} px tall; around {budget['max_colors']} is a typical ceiling "
            f"({budget['steps_per_ramp']} shades per ramp). Merge near-identical shades.", []))
    cols = list(counts)
    # shortcut: no pair search above MAX_PAIR_COLORS colours (that is noise, and color_count says so).
    pairs = near_duplicate_pairs(np.array([_rgb(k) for k in cols])) if 1 < n <= MAX_PAIR_COLORS else []
    if len(pairs):
        dupes = [(cols[i], cols[j]) for i, j in pairs]
        desc = ", ".join(f"{rgb_to_hex(_rgb(a))}~{rgb_to_hex(_rgb(b))}" for a, b in dupes[:8])
        minor = list({c for a, b in dupes for c in ((a,) if counts[a] < counts[b] else (b,) if counts[b] < counts[a] else (a, b))})
        # A near-duplicate is a mistake where it speckles its twin: a region of a
        # few pixels touching the other colour. Larger regions are ramp steps
        # chosen on purpose (hand-finished art has many close shades).
        from .structure import _label
        k = np.where(np.isin(keys, minor), keys, -1)
        lab = _label(k != -1, conn8=False, link=lambda dx, dy: k == _nb(k, dx, dy, -2))
        size = np.bincount(lab[lab >= 0], minlength=lab.size)[np.maximum(lab, 0)]
        ids = np.where(keys != -1, np.searchsorted(np.unique(keys[keys != -1]), keys), -1)   # colour index per pixel, -1 for air
        ncol = len(cols)
        order = {c: i for i, c in enumerate(sorted(cols))}
        codes = np.array([order[a] * ncol + order[b] for a, b in dupes] + [order[b] * ncol + order[a] for a, b in dupes])
        twin = np.zeros(keys.shape, dtype=bool)
        for dx, dy in _N8:
            nb = _nb(ids, dx, dy, -1)
            twin |= (nb >= 0) & (keys != -1) & np.isin(ids * ncol + nb, codes)
        speck = (k != -1) & (size <= SPECK_SIZE) & twin
        msg = f"{len(dupes)} pair(s) of colours are nearly indistinguishable ({desc})."
        if speck.any():
            issues.append(_issue("near_duplicates", "warning", msg + " Specks of one touch the other; merge each pair.",
                                 [(x, y) for y, x in zip(*np.nonzero(speck))]))
        rest = (k != -1) & ~speck
        if rest.any():
            issues.append(_issue("near_duplicates", "info", msg + " In regions of 4+ px: fine as deliberate "
                                 "ramp steps, merge them if they only add noise.",
                                 [(x, y) for y, x in zip(*np.nonzero(rest))]))
    black = [k for k in cols if _rgb(k) == (0, 0, 0)]
    if black:
        share = counts[black[0]] / max(1, sum(counts.values()))
        if share > 0.02:
            issues.append(_issue("pure_black", "info",
                f"Pure black covers {share:.0%} of the sprite. A tinted near-black (dark plum, brown or teal, "
                "value 8-25%) usually looks richer; see suggest_outline_color.", []))
    return issues


# ------------------------------------------------------------- dither

_DIAG = [(-1, -1), (1, -1), (-1, 1), (1, 1)]


def _nb(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """out[y, x] == a[y + dy, x + dx] (fill outside the canvas)."""
    h, w = a.shape
    out = np.full_like(a, fill)
    out[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = a[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return out


def dither_regions(img: np.ndarray, min_size: int = 12) -> np.ndarray:
    """Mask of checkerboard-dithered areas.

    A dot is a pixel with >= 3 diagonal partners of its own colour whose
    4-neighbours are (at least 3 of 4) one other opaque colour. Single
    diagonal lines (2 partners) and scattered 2x2 checkers (1 partner) have
    no such dot. The mask holds the dots, their partners and the pixels of
    the second colour between them, kept only where they form a connected
    area of >= min_size pixels.
    """
    from .structure import _label
    keys = _keys(img)
    partners = sum((_nb(keys, dx, dy, -2) == keys).astype(np.int8) for dx, dy in _DIAG)
    orth = [_nb(keys, dx, dy, -2) for dx, dy in _N4]
    other = np.full(keys.shape, -1, dtype=keys.dtype)   # the colour between the dots
    for cand in orth[:2]:
        votes = sum((o == cand).astype(np.int8) for o in orth)
        other = np.where((other == -1) & (votes >= 3) & (cand >= 0) & (cand != keys), cand, other)
    core = (keys != -1) & (partners >= 3) & (other != -1)
    region = core.copy()
    for dx, dy in _DIAG:
        region |= _nb(core, dx, dy, False) & (keys == _nb(keys, dx, dy, -2))
    for dx, dy in _N4:
        region |= _nb(core, dx, dy, False) & (keys == _nb(other, dx, dy, -1))
    if not region.any():
        return region
    lab = _label(region)
    size = np.bincount(lab[lab >= 0])
    return region & (size[np.maximum(lab, 0)] >= min_size)


def check_dither(img: np.ndarray) -> list[dict]:
    keys = _keys(img)
    a, b = keys[:-1, :-1], keys[:-1, 1:]
    c, d = keys[1:, :-1], keys[1:, 1:]
    checker = (a == d) & (b == c) & (a != b) & (a != -1) & (b != -1)
    if not checker.any():
        return []
    mark = np.zeros(keys.shape, dtype=bool)
    for dy in (0, 1):
        for dx in (0, 1):
            mark[dy:dy + checker.shape[0], dx:dx + checker.shape[1]] |= checker
    height = _opaque_bbox_height(img)
    share = mark.sum() / max(1, (keys != -1).sum())
    if height >= 48 or share < 0.05:
        return []
    return [_issue("dither_small_sprite", "warning",
        f"{share:.0%} of a {height}px-tall sprite is checker-dithered. Dithering makes small sprites noisy; "
        "use flat shading here and keep dither for large static areas.",
        [(x, y) for y, x in zip(*np.nonzero(mark))])]


# --------------------------------------------------- AA outside outline

def check_outer_aa(img: np.ndarray) -> list[dict]:
    """Lighter pixels placed outside a dark outline, against transparency."""
    keys = _keys(img)
    h, w = keys.shape
    pad = np.pad(keys, 1, constant_values=-1)
    edge = np.zeros((h, w), dtype=bool)
    for dx, dy in _N4:
        edge |= pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == -1
    edge &= keys != -1
    edge_counts = Counter(int(k) for k in keys[edge])
    if not edge_counts:
        return []
    outline, count = edge_counts.most_common(1)[0]
    if count < 0.6 * edge.sum():
        return []
    out_l = float(lightness(_rgb(outline)))
    pixels = []
    for y, x in zip(*np.nonzero(edge & (keys != outline))):
        k = int(keys[y, x])
        if float(lightness(_rgb(k))) <= out_l + 0.05:
            continue
        nb = [pad[1 + y + dy, 1 + x + dx] for dx, dy in _N4]
        if outline in nb and -1 in nb:
            # Outside the outline if the outline neighbour is opposite the transparent one.
            for (dx, dy) in _N4:
                if pad[1 + y + dy, 1 + x + dx] == outline and pad[1 + y - dy, 1 + x - dx] == -1:
                    pixels.append((x, y))
                    break
    if not pixels:
        return []
    return [_issue("aa_outside_outline", "warning",
        f"{len(pixels)} lighter pixel(s) sit outside the outline against transparency. Anti-aliasing "
        "belongs inside the shape; outside it looks spotty on unknown backgrounds.", pixels)]


# --------------------------------------------------- line consistency

def _silhouette_edge(keys: np.ndarray) -> np.ndarray:
    h, w = keys.shape
    pad = np.pad(keys, 1, constant_values=-1)
    edge = np.zeros((h, w), dtype=bool)
    for dx, dy in _N4:
        edge |= pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == -1
    return edge & (keys != -1)


def find_outline_gaps(img: np.ndarray) -> tuple[list, int | None]:
    """Silhouette-edge pixels where a single-colour outline is interrupted.

    Applies when one dark colour covers >= 60% of the silhouette edge; a gap
    is an edge pixel of another colour with at least two outline-coloured
    edge pixels among its 8 neighbours. Returns (pixels, outline key)."""
    keys = _keys(img)
    edge = _silhouette_edge(keys)
    counts = Counter(int(k) for k in keys[edge])
    if not counts:
        return [], None
    outline, n = counts.most_common(1)[0]
    if n < 0.6 * edge.sum() or float(lightness(_rgb(outline))) >= 0.35:
        return [], None
    pad = np.pad(keys, 1, constant_values=-1)
    epad = np.pad(edge, 1)
    gaps = []
    for y, x in zip(*np.nonzero(edge & (keys != outline))):
        near = sum(1 for dx, dy in _N8 if pad[1 + y + dy, 1 + x + dx] == outline and epad[1 + y + dy, 1 + x + dx])
        if near >= 2:
            gaps.append((int(x), int(y)))
    return gaps, outline


def check_outline_gaps(img: np.ndarray) -> list[dict]:
    gaps, _ = find_outline_gaps(img)
    if not gaps:
        return []
    return [_issue("outline_gaps", "warning",
        f"{len(gaps)} pixel(s) interrupt the outline on the silhouette. Close the gaps with the outline colour.",
        gaps)]


def find_thick_lines(img: np.ndarray) -> list[tuple[int, int]]:
    """Inner pixels of spots where 1-px line art thickens to 2 px.

    Only for line colours drawn mostly 1 px wide (>= 80% of their detected
    line pixels outside 2x2 blocks). In each 2x2 block of line pixels, the
    pixels not touching transparency are the thickening (the outline itself
    stays on the silhouette)."""
    from .structure import analyze as _structure
    keys = _keys(img)
    lines = _structure(img)["lines"]
    edge = _silhouette_edge(keys)
    out = set()
    for k in np.unique(keys[lines]):
        m = lines & (keys == k)
        if m.sum() < 8 or _thin_ratio(m) < 0.8:
            continue
        block = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
        for y, x in zip(*np.nonzero(block)):
            for dy in (0, 1):
                for dx in (0, 1):
                    if not edge[y + dy, x + dx]:
                        out.add((int(x + dx), int(y + dy)))
    return sorted(out)


def check_line_width(img: np.ndarray) -> list[dict]:
    px = find_thick_lines(img)
    if not px:
        return []
    return [_issue("line_width", "warning",
        f"{len(px)} pixel(s) thicken 1-px line art to 2 px. Keep one line width: remove the inner layer "
        "(ignore where a heavier line is a deliberate weight).", px)]


def find_aa_bands(img: np.ndarray, min_len: int = 6) -> list[dict]:
    """1-px strips of an in-between tone glued to line art along a stretch.

    Anti-aliasing belongs in the corners of a line's steps, about half a
    step long; a strip that follows the line pixel by pixel (along a flat run
    or every step of a diagonal) just doubles the line in a lighter tone.
    A band: >= min_len pixels of one colour, 8-connected, 1 px wide, each
    touching the line, each lighter than the line and darker than what lies
    just beyond it. Returns [{"pixels", "keep"}] - keep = band pixels in the
    concave corners of steps, where AA is right."""
    from .structure import analyze as _structure
    keys = _keys(img)
    h, w = keys.shape
    lines = _structure(img)["lines"]
    lum = lightness(img[..., :3])
    cand = np.zeros((h, w), dtype=bool)
    for y, x in zip(*np.nonzero((keys != -1) & ~lines)):
        for dx, dy in _N4:
            lx, ly, fx, fy = x - dx, y - dy, x + dx, y + dy
            if 0 <= lx < w and 0 <= ly < h and 0 <= fx < w and 0 <= fy < h and lines[ly, lx] \
                    and keys[fy, fx] not in (-1, keys[y, x]) and not lines[fy, fx] \
                    and lum[ly, lx] + 0.03 < lum[y, x] < lum[fy, fx] - 0.03:
                cand[y, x] = True
                break
    bands = []
    seen = np.zeros_like(cand)
    for y, x in zip(*np.nonzero(cand)):
        if seen[y, x]:
            continue
        k = keys[y, x]
        stack, comp = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            comp.append((cx, cy))
            for dx, dy in _N8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not seen[ny, nx] and keys[ny, nx] == k:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(comp) < min_len:
            continue
        m = np.zeros((h, w), dtype=bool)
        for cx, cy in comp:
            m[cy, cx] = True
        if _thin_ratio(m) < 0.9:
            continue
        def at(x, y):
            return 0 <= x < w and 0 <= y < h and lines[y, x]

        # A concave corner: line on one horizontal and one vertical side.
        keep = [(cx, cy) for cx, cy in comp
                if any(at(cx + hx, cy) and at(cx, cy + vy) for hx in (-1, 1) for vy in (-1, 1))]
        bands.append({"pixels": comp, "keep": keep})
    return bands


def check_aa_bands(img: np.ndarray) -> list[dict]:
    bands = find_aa_bands(img)
    if not bands:
        return []
    px = [p for b in bands for p in b["pixels"]]
    return [_issue("aa_band", "warning",
        f"{len(px)} pixel(s) of in-between tone follow line art pixel by pixel in {len(bands)} band(s), "
        "doubling the line. Keep AA only in the corners of steps, about half a step long (ignore if soft, "
        "doubled lines are the intended style).", px)]


# -------------------------------------------------------------- runner

CHECKS = {
    "orphans": check_orphans,
    "l_corners": check_l_corners,
    "jaggies": check_jaggies,
    "banding": check_banding,
    "pillow_shading": check_pillow_shading,
    "colors": check_colors,
    "dither": check_dither,
    "outer_aa": check_outer_aa,
    "outline_gaps": check_outline_gaps,
    "line_width": check_line_width,
    "aa_band": check_aa_bands,
}


def lint(img: np.ndarray, checks: list[str] | None = None,
         line_colors: list[str] | None = None) -> list[dict]:
    """Run the named checks (all by default). line_colors (hex) overrides
    the automatic detection of which colours are lines."""
    names = checks or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        raise ValueError(f"Unknown check(s): {', '.join(unknown)}. Available: {', '.join(CHECKS)}")
    issues = []
    for n in names:
        if n in ("l_corners", "jaggies"):
            issues += CHECKS[n](img, line_colors)
        else:
            issues += CHECKS[n](img)
    issues.sort(key=lambda i: i["severity"] != "warning")
    return [_on_sprite(img, i) for i in issues]


def _on_sprite(img: np.ndarray, issue: dict) -> dict:
    """Every reported coordinate is an opaque pixel: a transparent one (a gap in a line, a hole) is replaced by the nearest opaque pixel."""
    px = np.array(issue["pixels"], dtype=int).reshape(-1, 2)
    h, w = img.shape[:2]
    inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    solid = np.zeros(len(px), bool)
    solid[inside] = img[px[inside, 1], px[inside, 0], 3] > 0
    if solid.all():
        return issue
    ys, xs = np.nonzero(img[..., 3] > 0)
    if not len(ys):
        return {**issue, "pixels": []}
    fixed, seen = [], set()
    for (x, y), ok in zip(px.tolist(), solid):
        if not ok:
            j = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
            x, y = int(xs[j]), int(ys[j])
        if (x, y) not in seen:
            seen.add((x, y))
            fixed.append([x, y])
    return {**issue, "pixels": fixed}


def summarize(issues: list[dict]) -> list[dict]:
    """The compact view: one entry per check, so a report stays small however many issues there are.

    Each entry: check, severity (warning when any issue of the check is one), count (pixels), places (groups of
    touching flagged pixels), example {x, y, pixels, box: {x, y, w, h}} (the biggest group; (x, y) is its flagged
    pixel nearest the centre, so an opaque pixel of the sprite whenever the issue's pixels are) and advice
    (the first sentence of the message).
    """
    out: dict[str, dict] = {}
    for i in issues:
        left = {(int(x), int(y)) for x, y in i["pixels"]}
        groups = []
        while left:
            stack, group = [left.pop()], []
            while stack:
                p = stack.pop()
                group.append(p)
                for dx, dy in _N8:
                    q = (p[0] + dx, p[1] + dy)
                    if q in left:
                        left.discard(q)
                        stack.append(q)
            groups.append(group)
        e = out.setdefault(i["check"], {"check": i["check"], "severity": i["severity"], "count": 0, "places": 0,
                                        "example": None, "advice": i["message"].split(". ")[0][:140].rstrip(" .")})
        e["count"] += len(i["pixels"])
        e["places"] += len(groups)
        if i["severity"] == "warning":
            e["severity"] = "warning"
        if groups:
            g = max(groups, key=lambda g: (len(g), tuple(-c for c in min(g))))
            if e["example"] is None or len(g) > e["example"]["pixels"]:
                xs, ys = [p[0] for p in g], [p[1] for p in g]
                cx, cy = sum(xs) / len(g), sum(ys) / len(g)
                x, y = min(g, key=lambda p: ((p[0] - cx) ** 2 + (p[1] - cy) ** 2, p))
                e["example"] = {"x": x, "y": y, "pixels": len(g),
                                "box": {"x": min(xs), "y": min(ys), "w": max(xs) - min(xs) + 1, "h": max(ys) - min(ys) + 1}}
    return list(out.values())


# ------------------------------------------------- palette analysis

def shading_pairs(img: np.ndarray, min_contacts: int = 3) -> list[dict]:
    """Colour pairs that touch in the image and look like shading steps.

    Both colours saturated (S >= 15), hues within 60 deg, clearly different
    lightness. For each pair reports the hue rotation going from the darker
    to the lighter colour and whether it heads toward yellow (expected).
    """
    keys = _keys(img)
    contacts = Counter()
    for a, b in ((keys[:, :-1], keys[:, 1:]), (keys[:-1, :], keys[1:, :])):
        m = (a != b) & (a != -1) & (b != -1)
        for p, q in zip(a[m].tolist(), b[m].tolist()):
            contacts[(min(p, q), max(p, q))] += 1
    out = []
    for (p, q), n in contacts.items():
        if n < min_contacts:
            continue
        rp, rq = _rgb(p), _rgb(q)
        lp, lq = float(lightness(rp)), float(lightness(rq))
        if abs(lp - lq) < 0.06:
            continue
        dark, light = (rp, rq) if lp < lq else (rq, rp)
        hd, sd, _ = rgb_to_hsv(dark)
        hl, sl, _ = rgb_to_hsv(light)
        if sd < 15 or sl < 15 or abs(hue_delta(hd, hl)) > 60:
            continue
        shift = hue_delta(hd, hl)
        toward_light = hue_delta(hd, 60.0)
        if abs(shift) < 4:
            verdict = "flat"
        elif (shift > 0) == (toward_light > 0) or abs(toward_light) < 4:
            verdict = "ok"
        else:
            verdict = "reversed"
        out.append({"dark": rgb_to_hex(dark), "light": rgb_to_hex(light), "contacts": n,
                    "hue_shift": round(shift, 1), "verdict": verdict})
    out.sort(key=lambda r: -r["contacts"])
    return out


# -------------------------------------------------------- pixel scale

def detect_scale(img: np.ndarray) -> int:
    """Integer factor the art was upscaled by (1 for native pixel art).

    Every same-colour run, horizontal and vertical, of an image upscaled k
    times starts and ends on multiples of k; the largest such k wins. Simple
    images are ambiguous (a 16x16 square at (8,8) is "8x"), so a factor only
    counts when the 1x result is at least 16 px each way with 3+ colours.
    """
    keys = _keys(img)
    h, w = keys.shape
    if len(np.unique(keys)) < 3:
        return 1
    best = 1
    for k in range(2, min(h, w) // 16 + 1):
        if h % k or w % k:
            continue
        cols = keys[:, ::k]
        rows = keys[::k, :]
        if (np.repeat(cols, k, axis=1)[:, :w] == keys).all() and \
           (np.repeat(rows, k, axis=0)[:h, :] == keys).all():
            best = k
    return best


def downscale(img: np.ndarray, k: int) -> np.ndarray:
    return img[::k, ::k].copy() if k > 1 else img
