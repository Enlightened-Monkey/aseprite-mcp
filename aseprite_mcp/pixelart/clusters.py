"""Cluster clean-up for lineless and painted art: halo, islands, specks, ragged edges, noise, foreign colours.

Every proposer is `propose_*(ctx) -> list[Fix]` (see fixes.py) and never edits the image. The
judgement is about shapes of same-colour clusters, not about line art: a pixel is touched only
when the cluster around it is calm, large and of one material. Risky candidates are still
proposed, with a low confidence, so the caller can show them without applying them.

Lightness and chroma are OKLab; delta_e is OKLab distance x 100.
"""
from types import SimpleNamespace

import numpy as np

from . import lint as L
from .color import delta_e
from .fixes import AIR, Fix, Proposer, SpriteContext, make_fix
from .linework import crop_edges
from .structure import _N4, _N8, _shifted

DARK = 0.36          # OKLab L below this counts as outline-dark
MIN_REGION = 12      # a "flat region" is at least this many same-colour pixels
CALM_REGION = 24     # the region around a speck must be at least this big
REPEAT_DE = 16       # a speck with another of about this colour (delta_e) within REPEAT_REACH px is deliberate: rivets, buttons, sparkles, eyes repeat
REPEAT_REACH = 40    # ...far-apart strays are not a pattern
NEAR_REPEAT = 6      # a speck's exact colour found this close, outside the blob, is a mark (crease, stitch), not a stray
FAR = 4              # an island this many px from everything else is a stray speck


# ----------------------------------------------------------------- shared analysis

def _label(grid: np.ndarray, conn8: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Connected components of equal values in a grid (negative cells are ignored).

    Returns (label per cell, -1 where ignored; size per label).
    """
    h, w = grid.shape
    if not grid.size:
        return np.full((h, w), -1, np.int32), np.zeros(0, np.int64)
    start = np.ones((h, w), bool)                        # join whole runs of a row, not single pixels (big pictures)
    start[:, 1:] = grid[:, 1:] != grid[:, :-1]
    run = np.cumsum(start.ravel()).reshape(h, w) - 1
    n = int(run[-1, -1]) + 1
    pairs = []
    for dx in ((-1, 0, 1) if conn8 else (0,)):           # a run and those it touches in the row above
        here, up = (slice(None), slice(max(dx, 0), w + min(dx, 0))), (slice(None), slice(max(-dx, 0), w + min(-dx, 0)))
        low, high = grid[1:][here], grid[:-1][up]
        same = (low == high) & (low >= 0)
        pairs.append(run[1:][here][same] * n + run[:-1][up][same])
    root = list(range(n))
    for pair in np.unique(np.concatenate(pairs)).tolist():
        i, j = divmod(pair, n)
        while root[i] != i:
            root[i] = i = root[root[i]]
        while root[j] != j:
            root[j] = j = root[root[j]]
        if i != j:
            root[max(i, j)] = min(i, j)                  # the root stays the first run, so labels follow reading order
    for i in range(n):
        root[i] = root[root[i]]
    root = np.array(root)
    used = grid.ravel()[np.flatnonzero(start.ravel())] >= 0
    first = used & (root == np.arange(n))
    number = np.where(used, (np.cumsum(first) - 1)[root], -1)
    lab = number[run].astype(np.int32)
    return lab, np.bincount(lab[lab >= 0], minlength=int(first.sum())).astype(np.int64)


def _near(mask: np.ndarray, conn8: bool = False) -> np.ndarray:
    """Pixels that have a neighbour inside `mask` (the mask itself is not included unless touched)."""
    out = np.zeros_like(mask)
    for dx, dy in (_N8 if conn8 else _N4):
        out |= _shifted(mask, dx, dy, False)
    return out


def _derived(ctx: SpriteContext) -> SimpleNamespace:
    """Per-image arrays every proposer needs, computed once and kept on the context."""
    d = ctx.__dict__.get("_cluster_data")
    if d is None:
        lab = ctx.lab
        lab_l = np.where(ctx.opaque, lab[..., 0], 1.0)
        k = ctx.keys
        same4 = sum((_shifted(k, dx, dy, -2) == k) for dx, dy in _N4) * ctx.opaque
        d = SimpleNamespace(L=lab_l, chroma=np.hypot(lab[..., 1], lab[..., 2]), same4=same4)
        d.dark = ctx.opaque & (d.L < DARK)
        d.labels, d.sizes = _label(k)
        ctx.__dict__["_cluster_data"] = d
    return d


def _rgba(ctx: SpriteContext, x: int, y: int) -> tuple:
    return tuple(int(v) for v in ctx.img[y, x])


def _de(ctx: SpriteContext, p, q) -> float:
    return delta_e(ctx.img[p[1], p[0], :3], ctx.img[q[1], q[0], :3])


def _ring(ctx: SpriteContext, pix: set, conn8: bool = True) -> list[tuple[int, int]] | None:
    """Pixels around a blob; None when the blob touches air or the canvas border."""
    h, w = ctx.opaque.shape
    ring = set()
    for x, y in pix:
        for dx, dy in (_N8 if conn8 else _N4):
            q = (x + dx, y + dy)
            if q in pix:
                continue
            if not (0 <= q[0] < w and 0 <= q[1] < h) or not ctx.opaque[q[1], q[0]]:
                return None
            ring.add(q)
    return sorted(ring)


def _blob_pixels(d: SimpleNamespace, size_max: int) -> list[list[tuple[int, int]]]:
    """Same-colour 4-connected blobs of at most `size_max` pixels."""
    small = np.nonzero((d.sizes <= size_max))[0]
    if not len(small):
        return []
    mark = np.isin(d.labels, small) & (d.labels >= 0)
    ys, xs = np.nonzero(mark)
    out: dict[int, list] = {}
    for y, x in zip(ys, xs):
        out.setdefault(int(d.labels[y, x]), []).append((int(x), int(y)))
    return list(out.values())


# ----------------------------------------------------------------------- 1. halo

def propose_halo(ctx: SpriteContext) -> list[Fix]:
    """Fringe outside the dark outline: thin light bits touching air and the outline, plus partial alpha.

    A thin cluster of non-dark pixels that touches the transparent background and a dark
    pixel sits on the outer side of the outline and belongs to nothing. Colours that only ever
    occur in such fringes are the surest sign (a leftover background tint).
    """
    d = _derived(ctx)
    op = ctx.opaque
    out = []
    # partial alpha: nothing in pixel art is half transparent
    semi = op & (ctx.img[..., 3] < 255)
    if semi.any():
        lab, _ = _label(np.where(semi, 0, -1), conn8=True)
        for n in range(lab.max() + 1):
            ys, xs = np.nonzero(lab == n)
            px = [(x, y, AIR if ctx.img[y, x, 3] < 128 else (*ctx.img[y, x, :3], 255)) for x, y in zip(xs, ys)]
            out.append(make_fix("halo", "semi-transparent pixels", 0.9, px))
    free = op & ~d.dark & ~semi
    halo = np.zeros_like(op)
    dark_n = _near(d.dark, conn8=True)
    # A canvas border is not background: the art may simply be cropped there.
    air = ~op
    # (a) 1-2 px of light next to air with the outline right behind it, in any of the 4 directions
    for dx, dy in _N4:
        at_air = free & _shifted(air, dx, dy, False)
        one = at_air & _shifted(d.dark, -dx, -dy, False)
        two = at_air & _shifted(free, -dx, -dy, False) & _shifted(d.dark, -2 * dx, -2 * dy, False)
        halo |= one | two | _shifted(two, dx, dy, False)
    # (b) a thin non-dark cluster that touches air and the outline (gaps between objects)
    lab, sizes = _label(np.where(free, 0, -1))
    air_n = _near(air)
    for n in range(len(sizes)):
        m = lab == n
        if sizes[n] > 400 or not (m & air_n).any() or not (m & dark_n).any():
            continue
        e = m.copy()  # erode twice (4-neighbourhood): nothing may survive in a thin cluster
        for _ in range(2):
            e = e & _shifted(e, 1, 0, False) & _shifted(e, -1, 0, False) & _shifted(e, 0, 1, False) & _shifted(e, 0, -1, False)
        if not e.any():
            halo |= m
    if not halo.any():
        return out
    # A fringe is only sure when it touches a dark *line* with art behind it: an outline is thin, a
    # dark body is not (a light sleeve beside an outline-less dark torso is a limb, not a fringe), and
    # a light part with a dark edge on one side only (blade, horn) has air behind that edge.
    body = d.dark.copy()
    for dx, dy in _N8:
        body &= _shifted(d.dark, dx, dy, False)
    line = d.dark & ~(body | _near(body, conn8=True))
    backed = np.zeros_like(op)
    solid = np.zeros_like(op)  # a 1-px fringe pixel: air on one side, a line pixel with art behind it on the other
    sides = []                 # the same, per direction: a fringe along one straight side only may be a blade
    for dx, dy in _N4:  # fringe on one side of the line pixel, opaque art on the other
        b = line & _shifted(halo, dx, dy, False) & _shifted(op, -dx, -dy, False)
        backed |= b
        sides.append(halo & _shifted(air, dx, dy, False) & _shifted(b, -dx, -dy, False))
        solid |= sides[-1]
    hlab, _ = _label(np.where(halo, 0, -1), conn8=True)
    sure = halo & np.isin(hlab, np.unique(hlab[halo & _near(backed, conn8=True)]))
    # A colour with many pixels in the fringe is a leftover tint: its small patches that are
    # boxed in by objects (gaps between coins) belong to the same background, so take them too.
    keys = ctx.keys
    tint = {int(k): (sure & (keys == k)).sum() >= 8 and (sure & (keys == k)).sum() >= 0.3 * (keys == k).sum()
            for k in np.unique(keys[sure])}
    boxed = np.zeros_like(op)
    klab, ksz = d.labels, d.sizes
    for k in (k for k, t in tint.items() if t):
        for n in np.unique(klab[keys == k]):
            m = klab == n
            if ksz[n] <= 30 and (m & dark_n).any():
                boxed |= m
    boxed &= ~halo
    # one Fix per connected fringe, cut into 16 px tiles so a ring round the sprite stays reviewable
    groups: dict[tuple, list] = {}
    for y, x in zip(*np.nonzero(halo)):
        groups.setdefault((int(hlab[y, x]), int(x) // 16, int(y) // 16), []).append((int(x), int(y)))
    # Light pixels all the way round a sprite are its outline (a light rim on a dark body), not a fringe.
    # Judged per silhouette, and a cropped canvas border is not an edge.
    sil, sil_n = _label(np.where(op, 0, -1), conn8=True)
    p = np.pad(op, 1, constant_values=True)
    edge = op & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    crop = crop_edges(ctx)
    rim = np.bincount(sil[halo & edge], minlength=len(sil_n)) >= 0.6 * np.bincount(sil[edge], minlength=len(sil_n))
    for pts in groups.values():
        # Applied automatically only for a 1-px fringe of which 80% of the pixels touch an outline pixel with art
        # behind it. Wider or looser fringes are offered: a light blade, horn, wing tip or feather looks the same.
        share = np.mean([solid[y, x] for x, y in pts])
        round_the_art = sum(int(s[hlab == hlab[pts[0][1], pts[0][0]]].sum() >= 3) for s in sides) >= 2
        if share >= 0.8 and (hlab == hlab[pts[0][1], pts[0][0]]).sum() <= 3:
            score, why = 0.75, "loose light speck outside the outline"   # too short for a blade: thorough mode only
        elif share >= 0.8 and not round_the_art:
            score, why = 0.7, "1-px light line along one straight side only: may be a blade or spear, check before removing"
        elif share >= 0.8:
            score = 0.9 if np.mean([tint[int(keys[y, x])] for x, y in pts]) >= 0.5 else 0.85
            why = "1-px fringe outside the outline"
        elif all(sure[y, x] for x, y in pts):
            score, why = 0.6, "wide or irregular fringe outside the outline: check it is not a blade, horn or wing tip"
        else:
            score, why = 0.35, "light bits beside the outline: may be part of the art"
        # a straight cut-off edge is the art's end: only a leftover tint colour may be taken off it
        if np.mean([crop[y, x] for x, y in pts]) > 0.5 and score < 0.9:
            score = min(score, 0.35)
        if rim[sil[pts[0][1], pts[0][0]]]:
            score = min(score, 0.35)
        out.append(make_fix("halo", why, score, [(x, y, AIR) for x, y in pts]))
    lab, _ = _label(np.where(boxed, 0, -1), conn8=True)
    for n in range(lab.max() + 1):
        m = lab == n
        ys, xs = np.nonzero(m)
        ring = _near(m) & ~m & op
        dk = ring & d.dark
        if (m & air_n).any() or dk.sum() < 0.5 * ring.sum():
            continue
        else:  # an enclosed gap becomes the outline colour around it, not a hole
            vals, cnt = np.unique(keys[dk], return_counts=True)
            kk = int(vals[cnt.argmax()])
            fill = (*L._rgb(kk), kk & 255)
        out.append(make_fix("halo", "background tint boxed in between objects", 0.65, [(x, y, fill) for x, y in zip(xs, ys)]))
    return out


# --------------------------------------------------------------------- 2. islands

def _mask(ctx: SpriteContext, pix: set) -> np.ndarray:
    m = np.zeros_like(ctx.opaque)
    for x, y in pix:
        m[y, x] = True
    return m


def _near_any(other: np.ndarray, pix: set, reach: int) -> bool:
    """True when a pixel of `other` lies within `reach` px (Chebyshev) of the shape."""
    return any(other[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1].any() for x, y in pix)


def propose_islands(ctx: SpriteContext) -> list[Fix]:
    """Detached bits. 1-3 px loose pixels go; sparkles, particles and loose objects are reported only.

    A dull speck of up to 8 px with nothing within 4 px is offered at 0.55: far from the art, it is a stray.
    """
    d = _derived(ctx)
    lab, sizes = _label(np.where(ctx.opaque, 0, -1), conn8=True)
    if len(sizes) < 2:
        return []
    main = int(sizes.argmax())
    parts = {}
    for n in range(len(sizes)):
        if n != main and sizes[n] <= 40:
            parts[n] = [(int(x), int(y)) for y, x in zip(*np.nonzero(lab == n))]
    # a colour repeated over many tiny bits is a deliberate particle (snow, stars, sparks)
    tiny_keys = [int(ctx.keys[p[0][1], p[0][0]]) for p in parts.values() if len(p) <= 3]
    out = []
    for px in parts.values():
        pix = set(px)
        light = float(np.mean([d.L[y, x] for x, y in px]))
        if len(px) <= 3:
            k = int(ctx.keys[px[0][1], px[0][0]])
            conf = 0.85
            if tiny_keys.count(k) >= 4:
                conf, why = 0.3, "repeated particle"
            elif light > 0.85:
                conf, why = 0.35, "bright, may be a sparkle"
            elif len(px) > 1 and _near_any(ctx.opaque & ~_mask(ctx, pix), pix, 2):
                conf, why = 0.55, "small bit right beside the art: may be a tip or feather"
            else:
                why = "loose pixel"
        else:
            sparkle = len(px) in (5, 9) and all(sum((x + dx, y + dy) in pix for dx, dy in _N4) in (1, 2, 4) for x, y in px)
            plus = any(all((x + dx, y + dy) in pix for dx, dy in _N4) for x, y in px)   # a star's centre
            conf = 0.1 if sparkle or plus else 0.25
            why = "small detached shape, may be an object or sparkle"
            if conf == 0.25 and len(px) <= 8 and not (_near_any(ctx.opaque & ~_mask(ctx, pix), pix, FAR)):
                conf, why = 0.55, "stray speck far from everything else"
        out.append(make_fix("islands", f"{why} ({len(px)} px)", conf, [(x, y, AIR) for x, y in px]))
    return out


# ---------------------------------------------------------------------- 3. specks

def _recurs_nearby(keys: np.ndarray, px: list, key: int) -> bool:
    xs, ys = [x for x, _ in px], [y for _, y in px]
    win = keys[max(0, min(ys) - NEAR_REPEAT):max(ys) + NEAR_REPEAT + 1, max(0, min(xs) - NEAR_REPEAT):max(xs) + NEAR_REPEAT + 1]
    return int((win == key).sum()) > sum(int(keys[y, x]) == key for x, y in px)


def propose_specks(ctx: SpriteContext) -> list[Fix]:
    """1-3 px blobs of one colour inside a big calm region, recoloured to that region.

    Whatever looks deliberate gets a low confidence: partner blob at the same height (a pair of
    eyes, rivets), a colour (or near shade) repeated on 3+ blobs (rivets, texture), a colour that
    occurs nowhere else or a strong light/dark contrast (a glint or a pupil). Only a speck with no
    similar speck (colour within REPEAT_DE) within REPEAT_REACH px stays automatic in thorough mode. On dense
    piles of small parts most blobs are held back on purpose (a finished sprite has as many, and
    restricting the repeat test to one material makes it propose as much on art that needs nothing),
    so specks there are for the calling agent to review at confidence < 0.8.
    """
    d = _derived(ctx)
    keys = ctx.keys
    key_count = dict(zip(*np.unique(keys[ctx.opaque], return_counts=True)))
    found = []  # (pixels, ring majority pixel, index among all blobs) of every blob in a calm region
    blobs = _blob_pixels(d, 3)
    for n, px in enumerate(blobs):
        ring = _ring(ctx, set(px))
        if ring is None:
            continue
        rk = [int(keys[y, x]) for x, y in ring]
        major = max(set(rk), key=rk.count)
        mx, my = next(q for q in ring if int(keys[q[1], q[0]]) == major)
        calm = sum(delta_e(ctx.img[y, x, :3], ctx.img[my, mx, :3]) < 10 for x, y in ring) / len(ring) >= 0.85
        region = max(d.sizes[d.labels[y, x]] for x, y in ring if int(keys[y, x]) == major)
        if calm and region >= CALM_REGION and not d.dark[my, mx]:
            found.append((px, (mx, my), n))
    heads = np.array([px[0] for px in blobs]).reshape(-1, 2)   # a repeat counts any small blob and near-equal shades (rivets are rarely identical)
    hlab = ctx.lab[heads[:, 1], heads[:, 0]] * 100 if len(heads) else np.zeros((0, 3))
    out = []
    for px, (mx, my), i in found:
        x0, y0 = px[0]
        kk = int(keys[y0, x0])
        dE = _de(ctx, (x0, y0), (mx, my))
        dl = float(d.L[y0, x0] - d.L[my, mx])
        conf, why = 0.85, "speck in a calm region"
        if dE < 10:
            conf, why = 0.6, "barely visible, may be texture"
        if dE >= 30:
            conf, why = 0.65, "strong contrast, may be a feature"
        if (abs(dl) >= 0.2 and (d.L[y0, x0] > 0.8 or dl < -0.3)) or (d.L[y0, x0] > 0.95 and dl >= 0.1):
            conf, why = min(conf, 0.4), "glint or pupil shaped"
        if key_count[kk] <= 3 and dE >= 20:
            conf, why = min(conf, 0.45), "colour occurs nowhere else"
        if len(px) > 1 and _recurs_nearby(keys, px, kk):   # a lone pixel of a reused colour is still noise
            conf, why = min(conf, 0.35), "same colour recurs nearby: a stroke"
        off = heads - heads[i]                              # every other blob, nearest region only, in one numpy pass
        de = np.linalg.norm(hlab - hlab[i], axis=1)
        near = (np.abs(off).max(axis=1) <= REPEAT_REACH) & (np.arange(len(blobs)) != i)
        if (near & (de < REPEAT_DE)).any():
            conf, why = min(conf, 0.35), "a similar speck lies within 40 px: rivets, buttons, sparkles and eyes repeat"
        out.append(make_fix("specks", f"{why} ({len(px)} px, dE {dE:.0f})", conf, [(x, y, _rgba(ctx, mx, my)) for x, y in px]))
    return out


# ---------------------------------------------------------------------- 4. ragged

def propose_ragged(ctx: SpriteContext) -> list[Fix]:
    """1-px spurs, notches and pinholes on the boundary of two flat regions (>= 12 px each).

    A spur is one pixel whose only same-colour neighbour is part of a flat (>= 5 px) edge: the
    tip of a cone or the end of a line fails that test and stays. The fix gives the pixel the
    colour of the region it pokes into. Notches are the same shape seen from the other side.
    """
    d = _derived(ctx)
    k, op = ctx.keys, ctx.opaque
    h, w = k.shape
    out = []
    diag = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    cand = op & (d.same4 <= 1) & (d.L >= 0.2)
    lines = None
    for y, x in zip(*np.nonzero(cand)):
        x, y = int(x), int(y)
        if not (1 <= x < w - 1 and 1 <= y < h - 1):
            continue
        key = int(k[y, x])
        nb = {(dx, dy): int(k[y + dy, x + dx]) for dx, dy in _N4}
        same = [dd for dd, v in nb.items() if v == key]
        others = {v for dd, v in nb.items() if v != key}
        if len(others) != 1 or -1 in others:
            continue
        a = others.pop()
        ax, ay = next((x + dx, y + dy) for (dx, dy), v in nb.items() if v == a)
        if d.sizes[d.labels[ay, ax]] < MIN_REGION:
            continue
        if sum(int(k[y + dy, x + dx]) == key for dx, dy in diag) >= (3 if same else 1):
            continue  # dither or a diagonal chain (a spur has two same-colour diagonals on its stem side)
        if delta_e(L._rgb(key), L._rgb(a)) >= 25:
            continue
        if not same:  # pinhole: surrounded on all four sides
            if delta_e(L._rgb(key), L._rgb(a)) >= 15:
                continue
            kind, conf = "pinhole", 0.7
        else:
            sx, sy = same[0]
            if d.sizes[d.labels[y + sy, x + sx]] < MIN_REGION:
                continue
            px_, py_ = -sy, sx  # the edge runs along this axis through the stem pixel
            edge = [(2 * px_, 2 * py_), (px_, py_), (-px_, -py_), (-2 * px_, -2 * py_)]
            if not all(0 <= x + sx + ex < w and 0 <= y + sy + ey < h and int(k[y + sy + ey, x + sx + ex]) == key
                       for ex, ey in edge):
                continue
            kind, conf = "spur", 0.7
        if lines is None:
            lines = ctx.lines
        if lines[y, x] or lines[ay, ax]:
            continue
        if delta_e(L._rgb(key), L._rgb(a)) < 6:
            conf = 0.55  # barely visible
        out.append((x, y, kind, conf, _rgba(ctx, ax, ay)))
    # Several hits close together are the artist's texture, not damage: one stray pixel is.
    fixes = []
    for x, y, kind, conf, rgba in out:
        crowd = sum(abs(x - x2) <= 4 and abs(y - y2) <= 4 for x2, y2, *_ in out) - 1
        fixes.append(make_fix("ragged", f"1-px {kind} on a region boundary" + (", dense: texture" if crowd >= 2 else ""),
                              0.55 if crowd >= 2 else conf, [(x, y, rgba)]))
    return fixes


# ------------------------------------------------------------- 5. noise texture

def propose_noise_texture(ctx: SpriteContext) -> list[Fix]:
    """High-frequency 1-px mottling inside one material, merged into the majority tone of clean clusters.

    A mottled pixel belongs to a 1-2 px blob of its colour, is not part of a checker pattern or
    line art and differs little from all eight neighbours. Grain made of runs (wood) and anything
    next to dark outlines (coins) does not qualify. One Fix per mottled region.
    """
    d = _derived(ctx)
    k, op = ctx.keys, ctx.opaque
    lab = ctx.lab
    inner = op & ~_near(~op, conn8=True)
    worst = np.zeros(k.shape)
    for dx, dy in _N8:
        worst = np.maximum(worst, np.linalg.norm(lab - np.stack([_shifted(lab[..., c], dx, dy, 0.0) for c in range(3)], -1), axis=-1) * 100)
    checker = sum((_shifted(k, dx, dy, -2) == k) for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1))) >= 3
    mot = inner & (np.append(d.sizes, 0)[d.labels] <= 2) & ~checker & (d.L >= DARK) & (worst < 25)
    if mot.sum() < 6:
        return []
    clean = op & (d.same4 >= 2) & ~mot
    zone = mot
    for _ in range(2):  # spots up to 5 px apart belong to one region
        zone = zone | (_near(zone, conn8=True) & op)
    zl, zs = _label(np.where(zone, 0, -1), conn8=True)
    out = []
    for n in range(len(zs)):
        pts = [(int(x), int(y)) for y, x in zip(*np.nonzero((zl == n) & mot))]
        if len(pts) < 6:
            continue
        zone_mask = zl == n
        lab_z = lab[zone_mask & (d.L >= DARK)]
        spread = np.linalg.norm(lab_z - np.median(lab_z, axis=0), axis=1) * 100
        if np.percentile(spread, 80) > 20:
            continue  # more than one material in this region
        px = []
        for x, y in pts:
            win = clean[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            wk = k[max(0, y - 2):y + 3, max(0, x - 2):x + 3][win]
            if len(wk) < 3:
                continue
            vals, cnt = np.unique(wk, return_counts=True)
            if cnt.max() / len(wk) < 0.4 or int(vals[cnt.argmax()]) == int(k[y, x]):
                continue
            kk = int(vals[cnt.argmax()])
            px.append((x, y, (*L._rgb(kk), kk & 255)))
        if len(px) >= 6:
            out.append(make_fix("noise_texture", f"{len(px)} mottled pixels inside one material", 0.55, px))
    return out


# ----------------------------------------------------------- 6. foreign colours

def _hue(ab: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(ab[..., 1], ab[..., 0]))


def _hue_gap(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def propose_foreign_colours(ctx: SpriteContext) -> list[Fix]:
    """Small chromatic patches whose hue matches no neighbouring material (mint on gold, salmon on grey).

    Patches of 2-24 px with a calm single-hue ring and no outline around them are recoloured, pixel
    by pixel, to the step of the surrounding ramp with the closest lightness. Outlined objects
    (gems), neutral patches (glints) and patches in mixed surroundings are left alone.
    """
    d = _derived(ctx)
    lab, k = ctx.lab, ctx.keys
    out = []
    for px in _blob_pixels(d, 24):
        if len(px) < 2:
            continue
        pix = set(px)
        ring = _ring(ctx, pix, conn8=False)
        if not ring:
            continue
        rab = np.array([lab[y, x, 1:] for x, y in ring])
        rl = np.array([d.L[y, x] for x, y in ring])
        pab = lab[px[0][1], px[0][0], 1:]
        if np.mean(rl < DARK) > 0.2 or np.hypot(*pab) < 0.05:
            continue
        rc = np.hypot(rab[:, 0], rab[:, 1])
        rh = _hue(rab)
        mean_h = float(np.degrees(np.arctan2(rab[:, 1].mean(), rab[:, 0].mean())))
        if rc.mean() < 0.05 or np.mean(_hue_gap(rh, mean_h) < 40) < 0.8:
            continue
        if _hue_gap(_hue(pab), mean_h) < 55:
            continue
        # ramp = colours of the same hue family within 5 px, never the patch itself
        x0, y0, x1, y1 = min(x for x, _ in px) - 5, min(y for _, y in px) - 5, max(x for x, _ in px) + 6, max(y for _, y in px) + 6
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(k.shape[1], x1), min(k.shape[0], y1)
        win = (d.labels[y0:y1, x0:x1] >= 0) & ctx.opaque[y0:y1, x0:x1]
        wl = lab[y0:y1, x0:x1][win]
        wc = np.hypot(wl[:, 1], wl[:, 2])
        fam = (_hue_gap(_hue(wl[:, 1:]), mean_h) < 30) & (wc > 0.04) & (wl[:, 0] >= DARK)
        if not fam.any():
            continue
        cols, cnt = np.unique(wl[fam].round(4), axis=0, return_counts=True)
        cols = cols[cnt >= 2]
        if not len(cols):
            continue
        fixed = []
        for x, y in px:
            best = cols[np.argmin(np.abs(cols[:, 0] - lab[y, x, 0]))]
            # find the actual pixel colour of that ramp step
            pos = np.argwhere(np.isclose(lab[y0:y1, x0:x1], best, atol=1e-4).all(axis=-1) & win)
            yy, xx = pos[0]
            fixed.append((x, y, _rgba(ctx, x0 + int(xx), y0 + int(yy))))
        out.append(make_fix("foreign_colours", f"{len(px)} px patch with a hue foreign to its surroundings", 0.5, fixed))
    return out


PROPOSERS: dict[str, Proposer] = {
    "halo": propose_halo,
    "islands": propose_islands,
    "specks": propose_specks,
    "ragged": propose_ragged,
    "noise_texture": propose_noise_texture,
    "foreign_colours": propose_foreign_colours,
}
