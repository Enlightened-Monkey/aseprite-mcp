"""Injectors for rough native art: the damage a hand-sketched or AI-drawn
sprite has even at its true pixel size (not resampling or JPEG blur).

Same contract as benchmarks/defects.py: inject(img, rng) -> (corrupted, mask),
mask = exactly the pixels changed. They work on any RGBA sprite, because the
outline is taken from the silhouette (opaque pixels beside air), not from a
fixed ink colour. ROUGH maps a name to (injector, lint checks expected to
fire; [] when no check exists yet and the defect is only repairable).
"""
import colorsys

import numpy as np

from benchmarks.defects import FILL, INK, N4, N8, _diff_mask, _mix, _opaque, _spread

DARK = (*INK, 255)


def _edge(img):
    """Opaque pixels with a transparent 4-neighbour (the canvas border counts as air)."""
    op = np.pad(_opaque(img), 1)
    inner = op[:-2, 1:-1] & op[2:, 1:-1] & op[1:-1, :-2] & op[1:-1, 2:]
    return _opaque(img) & ~inner


def _air_side(img, x, y):
    """The 4-neighbour of (x, y) that is air, or None."""
    h, w = img.shape[:2]
    for dx, dy in N4:
        nx, ny = x + dx, y + dy
        if not (0 <= nx < w and 0 <= ny < h) or not img[ny, nx, 3]:
            return dx, dy
    return None


def _fill_side(img, edge, x, y):
    """The 4-neighbour of (x, y) that is opaque and not edge (the fill just inside), or None."""
    h, w = img.shape[:2]
    for dx, dy in N4:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h and img[ny, nx, 3] and not edge[ny, nx]:
            return nx, ny
    return None


def _stretch(edge, rng, length):
    """Walk 8-connected along the edge from a random start; returns up to `length` pixels in order."""
    h, w = edge.shape
    pts = list(zip(*np.nonzero(edge.T)))
    if not pts:
        return []
    cur = pts[int(rng.integers(len(pts)))]
    seen, out = {cur}, [cur]
    while len(out) < length:
        nxt = [(cur[0] + dx, cur[1] + dy) for dx, dy in N8
               if 0 <= cur[0] + dx < w and 0 <= cur[1] + dy < h and edge[cur[1] + dy, cur[0] + dx]
               and (cur[0] + dx, cur[1] + dy) not in seen]
        if not nxt:
            break
        cur = nxt[int(rng.integers(len(nxt)))]
        seen.add(cur)
        out.append(cur)
    return out


def _stretches(img, rng, n, length):
    edge = _edge(img)
    out = []
    for _ in range(n):
        out.append(_stretch(edge, rng, int(rng.integers(length[0], length[1] + 1))))
    return edge, out


def _interior(img, margin=2):
    """Opaque pixels at least `margin` px from the silhouette edge."""
    inner = _opaque(img)
    for _ in range(margin):
        pad = np.pad(inner, 1)
        inner = inner & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return inner


# --------------------------------------------------------------- injectors

def wobble(img, rng, n=2, amp=1, period=9):
    """Low-frequency waver: an outline stretch drifts 1 px in and out along its normal."""
    out = img.copy()
    edge, runs = _stretches(img, rng, n, (14, 28))
    phi = float(rng.uniform(0, 2 * np.pi))
    for run in runs:
        for s, (x, y) in enumerate(run):
            d = int(round(amp * np.sin(2 * np.pi * s / period + phi)))
            ink = img[y, x].copy()
            if d > 0 and (side := _air_side(img, x, y)):
                out[y + side[1], x + side[0]] = ink
                nb = _fill_side(img, edge, x, y)
                out[y, x] = img[nb[1], nb[0]] if nb else 0
            elif d < 0 and (nb := _fill_side(img, edge, x, y)):
                out[y, x] = 0
                out[nb[1], nb[0]] = ink
    return out, _diff_mask(img, out)


def sketch_double(img, rng, n=2, coverage=(0.4, 0.8)):
    """A broken second stroke 1 px inside the outline."""
    out = img.copy()
    edge, runs = _stretches(img, rng, n, (12, 24))
    for run in runs:
        keep = rng.uniform(*coverage)
        for x, y in run:
            nb = _fill_side(img, edge, x, y)
            if nb and rng.random() < keep:
                out[nb[1], nb[0]] = img[y, x]
    return out, _diff_mask(img, out)


def uneven_weight(img, rng, n=3):
    """Line weight swells over 6-10 px; on diagonals the extra pixel sits outside half the time."""
    out = img.copy()
    edge, runs = _stretches(img, rng, n, (6, 10))
    for run in runs:
        for x, y in run:
            outside = rng.random() < 0.5
            side = _air_side(img, x, y) if outside else None
            if side:
                out[y + side[1], x + side[0]] = img[y, x]
                continue
            nb = _fill_side(img, edge, x, y)
            if nb:
                out[nb[1], nb[0]] = img[y, x]
    return out, _diff_mask(img, out)


def _specks(img, rng, n, colour):
    out = img.copy()
    cands = list(zip(*np.nonzero(_interior(img).T)))
    for x, y in _spread(rng, cands, n, 5):
        out[y, x] = colour
        if rng.random() < 0.25 and out[y, x + 1, 3] and _interior(img)[y, x + 1]:   # a domino
            out[y, x + 1] = colour
    return out, _diff_mask(img, out)


def dark_specks(img, rng, n=6):
    """Dark single pixels (and a few dominoes) inside flat fills."""
    return _specks(img, rng, n, DARK)


def light_specks(img, rng, n=6):
    """Bright single pixels inside fills, like stray highlights."""
    return _specks(img, rng, n, (255, 250, 236, 255))


def ragged_clusters(img, rng, share=(0.1, 0.2)):
    """Colour boundaries inside the fill get ragged: 10-20% of boundary pixels flip to the neighbour."""
    out = img.copy()
    edge = _edge(img)
    h, w = edge.shape
    flips = []
    for y in range(h):
        for x in range(w):
            for nx, ny in ((x + 1, y), (x, y + 1)):
                if nx >= w or ny >= h:
                    continue
                a, b = img[y, x], img[ny, nx]
                if (a[3] and b[3] and not edge[y, x] and not edge[ny, nx] and (a[:3] != b[:3]).any()
                        and tuple(a[:3]) != INK and tuple(b[:3]) != INK):
                    flips.append(((x, y), (nx, ny)))
    k = int(len(flips) * rng.uniform(*share))
    for i in sorted(rng.choice(len(flips), size=min(k, len(flips)), replace=False)) if flips else []:
        (x, y), (nx, ny) = flips[i]
        if (out[y, x] == img[y, x]).all():
            out[y, x] = img[ny, nx]
    return out, _diff_mask(img, out)


def holes(img, rng, n=4):
    """Single-pixel pinholes: fill pixels gone transparent."""
    out = img.copy()
    cands = list(zip(*np.nonzero(_interior(img).T)))
    for x, y in _spread(rng, cands, n, 6):
        out[y, x] = 0
    return out, _diff_mask(img, out)


def missing_outline(img, rng, n=3):
    """3-6 px stretches of outline replaced by the fill behind them."""
    out = img.copy()
    edge, runs = _stretches(img, rng, n, (3, 6))
    for run in runs:
        for x, y in run:
            nb = _fill_side(img, edge, x, y)
            if nb:
                out[y, x] = img[nb[1], nb[0]]
    return out, _diff_mask(img, out)


def halo_fringe(img, rng, coverage=0.5):
    """A pale fringe on the air side of the outline, as left by a light background."""
    out = img.copy()
    h, w = img.shape[:2]
    pale = (*_mix(INK, (255, 255, 255), 0.75), 255)
    edge, runs = _stretches(img, rng, 3, (10, 20))
    for run in runs:
        for x, y in run:
            side = _air_side(img, x, y)
            if side and rng.random() < coverage + 0.3:
                out[y + side[1], x + side[0]] = pale
    return out, _diff_mask(img, out)


def colour_noise_patch(img, rng, n=3, radius=5, amount=6):
    """A few patches of fill whose colours are all slightly different (a brushed, not flat, fill)."""
    out = img.astype(int)
    inner = _interior(img, 1)
    cands = list(zip(*np.nonzero(inner.T)))
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    for cx, cy in _spread(rng, cands, n, 2 * radius):
        patch = inner & ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2)
        out[patch, :3] += rng.integers(-amount, amount + 1, (int(patch.sum()), 3))
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, _diff_mask(img, out)


def foreign_patches(img, rng, n=3):
    """3x3 patches in a hue that belongs to no ramp of the sprite (same value, hue turned 150 degrees)."""
    out = img.copy()
    inner = _interior(img, 2)
    cands = list(zip(*np.nonzero(inner.T)))
    for cx, cy in _spread(rng, cands, n, 8):
        for y in range(cy - 1, cy + 2):
            for x in range(cx - 1, cx + 2):
                if inner[y, x]:
                    r, g, b = (c / 255 for c in img[y, x, :3])
                    hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
                    out[y, x, :3] = [round(c * 255) for c in colorsys.hsv_to_rgb((hh + 150 / 360) % 1, max(ss, 0.5), vv)]
    return out, _diff_mask(img, out)


ROUGH = {
    "wobble": (wobble, ["jaggies", "l_corners"]),
    "sketch_double": (sketch_double, ["line_width"]),
    "uneven_weight": (uneven_weight, ["line_width"]),
    "dark_specks": (dark_specks, ["orphans"]),
    "light_specks": (light_specks, ["orphans"]),
    "ragged_clusters": (ragged_clusters, ["orphans"]),
    "holes": (holes, []),
    "missing_outline": (missing_outline, ["outline_gaps"]),
    "halo_fringe": (halo_fringe, ["aa_outside_outline"]),
    "colour_noise_patch": (colour_noise_patch, ["near_duplicates"]),
    "foreign_patches": (foreign_patches, []),
}


def rough_mix(img, rng):
    """3-5 random injectors on one sprite; mask = every pixel that differs from the input."""
    names = list(ROUGH)
    cur = img
    for i in rng.choice(len(names), size=int(rng.integers(3, 6)), replace=False):
        cur, _ = ROUGH[names[i]][0](cur, rng)
    return cur, _diff_mask(img, cur)
