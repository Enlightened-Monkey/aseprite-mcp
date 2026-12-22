"""Automatic clean-up of rough, resized or noisy pixel art.

The pipeline only makes changes that are safe to do without judgement and
leaves the rest to the artist (reported by the linter afterwards):

1. alpha     - soft (semi-transparent) edges become fully opaque or clear
2. grid      - recover the true pixel grid of art that was upscaled, also by
               non-integer factors or with blur, and sample one colour per cell
3. palette   - merge near-identical colours; reduce to a colour budget when
               the art has far too many colours (blur, resampling, JPEG)
4. islands   - delete pixels floating alone in transparency
5. halo      - fringe and partial alpha outside the outline become transparent
6. outline   - close gaps in a dark silhouette outline
7. specks, corners, jaggies, thinning - thorough mode only

Steps 4-7 apply the fixes the proposers (linework, clusters) suggest: default
mode only those of confidence >= HIGH from steps 4-6 (a 1-px fringe whose pixels
touch outline with art behind it; never a light blade, horn or wing tip), thorough
mode >= MEDIUM from steps 4-7 (specks with no similar speck within 40 px, strict thinning,
L-corners, jaggies). Everything else - ragged edges, banding, wide halo, loose thinning, repeated
specks - stays a proposal (confidence below MEDIUM) for apply_fixes. Fixes in dithered areas
are dropped (except steps 4-6).
"""
import numpy as np
from PIL import Image

from . import fixes as F
from . import lint as L
from .color import oklab, palette_budget

_N4 = [(0, -1), (-1, 0), (1, 0), (0, 1)]


# ------------------------------------------------------------- alpha

def _plain(obj):
    """Plain Python types for a JSON log (numpy ints and floats are not serialisable)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj.item() if isinstance(obj, np.generic) else obj


def binarize_alpha(img: np.ndarray, threshold: int = 128) -> tuple[np.ndarray, int]:
    out = img.copy()
    a = out[..., 3]
    soft = (a > 0) & (a < 255)
    out[..., 3] = np.where(a >= threshold, 255, 0)
    out[out[..., 3] == 0] = 0
    return out, int(soft.sum())


# -------------------------------------------------------- background

def _fill_runs(mask: np.ndarray, seed: np.ndarray, axis: int) -> np.ndarray:
    """Every run of True in `mask` along `axis` that holds a seed pixel."""
    m = np.pad(np.moveaxis(mask, axis, -1), ((0, 0), (0, 1)))  # a False after each line keeps runs apart
    s = np.pad(np.moveaxis(seed, axis, -1), ((0, 0), (0, 1)))
    flat, hit = m.reshape(-1), (m & s).reshape(-1)
    run = np.cumsum(flat & ~np.r_[False, flat[:-1]])
    seeded = np.bincount(run[hit], minlength=run[-1] + 1) > 0
    return np.moveaxis((flat & seeded[run]).reshape(m.shape)[:, :-1], -1, axis)


def remove_border_background(arr: np.ndarray, max_share: float = 0.6, force: bool = False) -> tuple[np.ndarray, str | None]:
    """Make the backdrop of an opaque image transparent, or say why not.

    The backdrop is the colour all four corners share, reached by a 4-connected
    flood fill from the border: the same colour inside the art (a pupil, a gem)
    stays. A fill that covers more than `max_share` of the image and meets art at
    the border is a scene background, not a backdrop, and is kept; so is a fill of
    over 90% (art clear of the border is then a speck on the scene). `force` clears the backdrop at
    any coverage (the caller knows it is a backdrop); an image that is only backdrop is still kept.
    Returns (image, note).
    """
    if not (arr[..., 3] == 255).all():
        return arr, None
    corners = {tuple(arr[0, 0]), tuple(arr[0, -1]), tuple(arr[-1, 0]), tuple(arr[-1, -1])}
    if len(corners) != 1:
        return arr, None
    bg = arr[0, 0].copy()
    same = (arr == bg).all(axis=-1)
    fill = np.zeros_like(same)
    fill[0], fill[-1], fill[:, 0], fill[:, -1] = same[0], same[-1], same[:, 0], same[:, -1]
    while True:  # alternate row and column passes until the fill stops growing
        grown = _fill_runs(same, _fill_runs(same, fill, 0), 1)
        if (grown == fill).all():
            break
        fill = grown
    hexcode = L.rgb_to_hex(bg)
    deep = np.concatenate([fill[0] & fill[1], fill[-1] & fill[-2], fill[:, 0] & fill[:, 1], fill[:, -1] & fill[:, -2]])
    if not force and deep.mean() <= 0.5:   # a frame under 2 px deep is the art's outline or border, not a backdrop
        return arr, f"Colour {hexcode} frames the image but is under 2 px deep on most of the border: kept (a frame, not a backdrop; force_background clears it)."
    art = ~fill
    at_border = art[0].any() or art[-1].any() or art[:, 0].any() or art[:, -1].any()
    if fill.all() or (not force and fill.mean() > (max_share if at_border else max(max_share, 0.9))):
        return arr, (f"Background colour {hexcode} reaches from the border over {fill.mean():.0%} of the image; "
                     "kept (a scene, not a backdrop; force_background clears it).")
    out = arr.copy()
    out[fill] = 0
    return out, f"Background colour {hexcode} (all four corners) made transparent by flood fill from the border."


# -------------------------------------------------------------- grid

def _profile(img: np.ndarray, axis: int) -> np.ndarray:
    """Colour change between neighbouring columns (axis=1) or rows (axis=0)."""
    f = img.astype(np.float64)
    d = np.abs(np.diff(f, axis=axis)).sum(axis=2)
    return d.sum(axis=0 if axis == 1 else 1)


def _spectral_period(profile: np.ndarray, max_period: float) -> tuple[float, float]:
    """Candidate grid period of an edge profile from its power spectrum.

    Boundaries every `p` pixels put power at 1/p and its multiples, even
    when blur smears each edge. The frequency whose harmonics carry the most
    power on average is returned as a period, with its strength (mean
    harmonic power over the median power of the band; native art ~1-5).
    The caller still has to decide between this period and its multiples.
    """
    x = profile - profile.mean()
    n = len(x)
    size = 1 << int(np.ceil(np.log2(max(n * 16, 1024))))
    power = np.abs(np.fft.rfft(x * np.hanning(n), size)) ** 2
    freqs = np.fft.rfftfreq(size)
    band = (freqs >= 1 / max_period) & (freqs <= 1 / 2.0)
    if not band.any():
        return 1.0, 0.0
    idx = np.nonzero(band)[0]
    median = np.median(power[idx]) + 1e-9
    best_i, best_score = idx[0], -1.0
    for i in idx:
        harmonics = [power[k * i] for k in range(1, 5) if k * i < len(power) and freqs[k * i] <= 0.5]
        score = float(np.mean(harmonics))
        if score > best_score:
            best_i, best_score = i, score
    return float(1 / freqs[best_i]), best_score / median


def _refine(profile: np.ndarray, period: float) -> tuple[float, float, float]:
    """Fine-tune period (+-3%) and pick the phase whose boundaries hit most change."""
    n = len(profile)
    mean = profile.mean() + 1e-9
    best = (period, 0.0, 0.0)
    for p in np.linspace(period * 0.97, period * 1.03, 25):
        for ph in np.arange(0, p, 0.1):
            pos = np.floor(ph + np.arange(0, int(n / p) + 2) * p).astype(int) - 1
            pos = pos[(pos >= 0) & (pos < n)]
            if len(pos) >= 4:
                score = float(profile[pos].mean() / mean)
                if score > best[2]:
                    best = (float(p), float(ph), score)
    return best


def _lattice_axis(dup: np.ndarray, max_period: float) -> tuple[float, float] | None:
    """Period and edge offset of a crisp upscale along one axis, or None.

    `dup[i]` says line i+1 equals line i. In a nearest-neighbour upscale the
    lines that differ from their predecessor sit on one lattice (spacing p,
    rounded to whole pixels), every other pair is an exact duplicate. The
    smallest gaps between changes give p; a least-squares fit gives the phase.
    Shortcut: one lattice per axis, so art whose own changes are all multiples
    of a larger gap reads as upscaled by that gap; the round trip is the judge.
    """
    n = len(dup) + 1
    t = np.nonzero(~dup)[0] + 1.0  # edge coordinate of every change
    if len(t) < 8 or dup.mean() <= 0.10:
        return None
    gaps = np.diff(t)
    p = float(gaps[gaps <= gaps.min() + 1].mean())
    if not 2.0 <= p <= max_period:
        return None
    for _ in range(4):  # p from the cell count between changes
        p = float(gaps.sum() / np.maximum(np.round(gaps / p), 1).sum())
    k = np.concatenate([[0], np.cumsum(np.maximum(np.round(gaps / p), 1))])
    total = len(t)
    for _ in range(2):  # fit, drop outliers, refit
        p, e0 = np.polyfit(k, t, 1)
        fits = np.abs(t - (e0 + p * k)) <= 0.7
        if fits.sum() < 8:
            return None
        t, k = t[fits], k[fits]
    # >= 98% of the changes (so of the predicted duplicate pairs) sit on the lattice
    if not 2.0 <= p <= max_period or len(t) < 0.98 * total or len(t) < 0.25 * n / p:
        return None
    return float(p), float(e0 % p)


def _lattice_grid(img: np.ndarray, max_period: float) -> dict | None:
    """Grid of a crisp, non-integer (or cropped) nearest-neighbour upscale."""
    fit = []
    for axis in (0, 1):
        same = (img[1:] == img[:-1]).all(axis=(1, 2)) if axis == 0 else (img[:, 1:] == img[:, :-1]).all(axis=(0, 2))
        got = _lattice_axis(same, max_period)
        if got is None:
            return None
        fit.append(got)
    (py, oy), (px, ox) = fit
    if abs(px - py) > 0.08 * max(px, py):  # pixels are square
        return None
    return {"scale_x": round(px, 3), "scale_y": round(py, 3), "offset_x": round(ox, 2), "offset_y": round(oy, 2),
            "confidence": 1.0, "method": "duplicate lattice"}


def _dents(img: np.ndarray, tol: float = 10.0, flat: float = 4.0) -> int:
    """Pixels that are a 1-px-wide row or column dent: both sides, two pixels deep, share one flat colour and the
    pixel differs from it (a rivet, a lone feather tip, a 1-px stroke on a plate). No upscale or blur of
    cell size >= 2 makes one, native art does."""
    a = img[..., 3] > 0
    lab = np.concatenate([oklab(img[..., :3]) * 100, a[..., None] * 100.0], axis=-1)
    total = 0
    for axis in (0, 1):
        v = np.moveaxis(lab, axis, 0)
        d = lambda s, t: np.linalg.norm(v[s] - v[t], axis=-1)  # noqa: E731
        total += int(((d(slice(1, -3), slice(3, -1)) < flat) & (d(slice(0, -4), slice(1, -3)) < flat)
                      & (d(slice(3, -1), slice(4, None)) < flat) & (d(slice(2, -2), slice(1, -3)) > tol)).sum())
    return total


def estimate_grid(img: np.ndarray) -> dict:
    """Estimate the pixel-art grid of an image (period and phase per axis).

    Returns {"scale_x", "scale_y", "offset_x", "offset_y", "confidence"};
    scale 1 means the image is already at native resolution.
    """
    h, w = img.shape[:2]
    native = {"scale_x": 1.0, "scale_y": 1.0, "offset_x": 0.0, "offset_y": 0.0}
    exact = L.detect_scale(img)
    if exact > 1:
        return {"scale_x": float(exact), "scale_y": float(exact), "offset_x": 0.0, "offset_y": 0.0,
                "confidence": 1.0}
    if min(h, w) < 24:
        return {**native, "confidence": 0.0}
    max_p = min(32.0, min(h, w) / 6)
    hard, _ = binarize_alpha(img)  # soft edges blur the boundaries
    # Crisp upscales by a non-integer factor (or an integer one that was cropped)
    # leave exact duplicate lines; native art, dither and tiles do not.
    lattice = _lattice_grid(img, max_p)
    if lattice is not None:
        match, edge_match = _round_trip_match(img, lattice)
        if match >= 0.95:
            return {**lattice, "round_trip_match": round(match, 2), "round_trip_edges": round(edge_match, 2)}
    if _dents(hard) >= 2:  # sparse flat art with 1-px features looks periodic but is native (rivets, feather tips)
        return {**native, "confidence": 0.0, "message": "1-px features narrower than any grid cell: native resolution"}
    prof_x, prof_y = _profile(hard, 1), _profile(hard, 0)
    px, strength_x = _spectral_period(prof_x, max_p)
    py, strength_y = _spectral_period(prof_y, max_p)
    # Pixels are square: when the axes disagree (a regular staircase along
    # one axis can out-shout the grid there), trust the stronger axis and
    # judge confidence on it; the round trip below still guards the result.
    agree = abs(px - py) <= 0.08 * max(px, py)
    if not agree:
        px = py = px if strength_x >= strength_y else py
    p = (px + py) / 2
    px, ox, sx = _refine(prof_x, p)
    py, oy, sy = _refine(prof_y, p)
    strength = min(strength_x, strength_y) if agree else max(strength_x, strength_y)
    confidence = min(sx, sy) if agree else max(sx, sy)
    # Native art scores ~1-7 on strength; even blurred upscales score 10+.
    if strength < 10 or confidence < 1.3:
        return {**native, "confidence": round(confidence, 2), "spectral_strength": round(float(strength), 1)}

    def build(px, ox, py, oy, confidence):
        s = (px + py) / 2
        return {"scale_x": round(s, 3), "scale_y": round(s, 3), "offset_x": round(ox, 2),
                "offset_y": round(oy, 2), "confidence": round(confidence, 2),
                "spectral_strength": round(float(strength), 1)}

    grid = build(px, ox, py, oy, confidence)
    # A regular pattern in native art (stripes, a long 45-degree edge,
    # tiles) also has a strong period. A real upscale survives a round trip:
    # sampled down to the grid and back up, it still matches itself. Measured
    # on the defect benchmark: real upscales 0.88-1.00, native art <= 0.83.
    match, edge_match = _round_trip_match(hard, grid)
    # Every divisor of the true period round-trips too (a cropped x4 reads as
    # x2), so try the multiples and keep the largest that is still as good a
    # fit: its edge score must be ~m times larger (>= 0.75 m) and the round trip not worse.
    for m in (4, 3, 2):
        if m * p > max_p:
            continue
        qx, qox, sqx = _refine(prof_x, m * px)
        qy, qoy, sqy = _refine(prof_y, m * py)
        if min(sqx, sqy) < 0.75 * m * min(sx, sy):
            continue
        cand = build(qx, qox, qy, qoy, min(sqx, sqy))
        cmatch, cedge = _round_trip_match(hard, cand)
        if cmatch >= max(0.95, match - 0.02):
            grid, match, edge_match = cand, cmatch, cedge
            break
    grid["round_trip_match"] = round(match, 2)
    grid["round_trip_edges"] = round(edge_match, 2)
    if match < 0.85:
        return {**native, "confidence": grid["confidence"], "spectral_strength": grid["spectral_strength"],
                "round_trip_match": grid["round_trip_match"], "round_trip_edges": grid["round_trip_edges"],
                "message": "periodic pattern, but not an upscale (round trip does not match)"}
    return grid


def _cells(n: int, period: float, offset: float) -> np.ndarray:
    """(lo, hi) bounds of the grid cells along one axis; edge cells under
    half inside the image are dropped."""
    start = offset - period * np.ceil(offset / period)
    lo = start + period * np.arange(int(np.ceil((n - start) / period)))
    hi = lo + period
    keep = np.minimum(hi, n) - np.maximum(lo, 0) >= period / 2
    return np.stack([lo[keep], hi[keep]], axis=1)


def _cell_index(n: int, period: float, offset: float) -> np.ndarray:
    """For each of n pixels, the index of the grid cell holding its centre
    (-1 outside), matching resample_grid's cells."""
    cells = _cells(n, period, offset)
    centre = np.arange(n) + 0.5
    idx = np.searchsorted(cells[:, 0], centre, side="right") - 1
    return np.where((idx >= 0) & (centre < cells[np.maximum(idx, 0), 1]), idx, -1)


def _round_trip_match(img: np.ndarray, grid: dict, tolerance: float = 10.0) -> tuple[float, float]:
    """(all pixels, edge pixels): shares whose colour survives grid
    down/up-sampling. The edge share (pixels at real colour changes) is
    reported for diagnosis; blur makes it unreliable as a gate."""
    small = resample_grid(img, grid)
    h, w = img.shape[:2]
    iy = _cell_index(h, grid["scale_y"], grid["offset_y"])
    ix = _cell_index(w, grid["scale_x"], grid["offset_x"])
    ok = (iy[:, None] >= 0) & (ix[None, :] >= 0) & (img[..., 3] > 0)
    if not ok.any():
        return 0.0, 0.0
    # Edges = real colour changes (not noise): a perceptual jump above 10.
    lab = oklab(img[..., :3]) * 100
    edge = np.zeros((h, w), dtype=bool)
    jump_x = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1) > 10
    jump_y = np.linalg.norm(lab[1:] - lab[:-1], axis=-1) > 10
    edge[:, 1:] |= jump_x
    edge[:, :-1] |= jump_x
    edge[1:, :] |= jump_y
    edge[:-1, :] |= jump_y

    def share(mask):
        yy, xx = np.nonzero(mask)
        if not len(yy):
            return 0.0
        recon = small[iy[yy], ix[xx]]
        d = np.linalg.norm(oklab(img[yy, xx, :3]) - oklab(recon[:, :3]), axis=-1) * 100
        return float(((d < tolerance) & (recon[:, 3] > 0)).mean())

    return share(ok), share(ok & edge)


def _prequantize(img: np.ndarray, colors: int = 64) -> np.ndarray:
    """Median-cut the opaque colours so blurred cells share exact colours."""
    opaque = img[..., 3] > 0
    if not opaque.any():
        return img
    px = img[opaque][:, :3]
    if len(np.unique(px, axis=0)) <= colors:
        return img
    strip = Image.fromarray(px.reshape(1, -1, 3).astype(np.uint8), "RGB")
    q = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
    out = img.copy()
    out[opaque, :3] = np.array(q).reshape(-1, 3)
    return out


def _centre_windows(n: int, period: float, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """[lo, hi) pixel range of the middle half of each cell, at least 1 px."""
    cells = _cells(n, period, offset)
    lo = np.clip(np.floor(cells[:, 0] + 0.25 * period), 0, n - 1).astype(int)
    hi = np.clip(np.ceil(cells[:, 1] - 0.25 * period), lo + 1, n).astype(int)
    return lo, hi


def resample_grid(img: np.ndarray, grid: dict) -> np.ndarray:
    """Sample one colour per grid cell: the most common colour in its centre."""
    sx, sy = grid["scale_x"], grid["scale_y"]
    if sx <= 1 and sy <= 1:
        return img
    src = _prequantize(img)
    h, w = img.shape[:2]
    x0, x1 = _centre_windows(w, sx, grid["offset_x"])
    y0, y1 = _centre_windows(h, sy, grid["offset_y"])
    ncol, nrow = len(x0), len(y0)
    out = np.zeros((nrow, ncol, 4), np.uint8)
    if not ncol or not nrow:
        return out

    def cell_of(n, lo, hi):  # cell index per pixel, -1 outside every window
        idx = np.searchsorted(lo, np.arange(n), side="right") - 1
        return np.where((idx >= 0) & (np.arange(n) < hi[np.maximum(idx, 0)]), idx, -1)

    cy, cx = cell_of(h, y0, y1), cell_of(w, x0, x1)
    inside = (cy[:, None] >= 0) & (cx[None, :] >= 0)
    cid = (cy[:, None] * ncol + cx[None, :])[inside]
    keys = L._keys(src)[inside]
    total = np.bincount(cid, minlength=nrow * ncol)
    air = np.bincount(cid[keys == -1], minlength=nrow * ncol)
    cid, keys = cid[keys != -1], keys[keys != -1]
    # most common colour per cell; ties go to the smaller packed value
    code, count = np.unique(cid * (1 << 32) + keys, return_counts=True)
    cell, key = code >> 32, code & 0xFFFFFFFF
    order = np.lexsort((-count, cell))
    first = order[np.r_[True, cell[order][1:] != cell[order][:-1]]]
    cell, key = cell[first], key[first]
    keep = air[cell] * 2 < total[cell]  # a cell at least half air stays empty
    cell, key = cell[keep], key[keep]
    rgba = np.stack([(key >> 24) & 255, (key >> 16) & 255, (key >> 8) & 255, key & 255], axis=1)
    out.reshape(-1, 4)[cell] = rgba
    return out


# ----------------------------------------------------------- palette

def estimate_noise(img: np.ndarray) -> dict:
    """How filtered (blurred, resampled, JPEG) the colours are.

    share: part of the neighbouring opaque pixel pairs that differ by a barely
    visible amount (OKLab x100 in 0..2). Native art, even with painted texture,
    stays under ~0.05 (flat areas are exactly equal, edges differ a lot); blur
    and JPEG score 0.16+. sigma: median of the small (< 8) non-zero
    differences, the size of the jitter to merge away.
    """
    opaque = img[..., 3] > 0
    lab = oklab(img[..., :3]) * 100
    parts = [np.linalg.norm(a - b, axis=-1)[m] for a, b, m in (
        (lab[:, 1:], lab[:, :-1], opaque[:, 1:] & opaque[:, :-1]),
        (lab[1:], lab[:-1], opaque[1:] & opaque[:-1]))]
    d = np.concatenate(parts)
    small = d[(d > 0) & (d < 8)]
    return {"share": float(((d > 0) & (d < 2)).mean()) if len(d) else 0.0,
            "sigma": float(np.median(small)) if len(small) else 0.0}


def _largest_component(mask: np.ndarray) -> int:
    """Size of the biggest 4-connected group of True pixels."""
    todo = {(int(y), int(x)) for y, x in zip(*np.nonzero(mask))}
    best = 0
    while todo:
        stack = [todo.pop()]
        size = 0
        while stack:
            y, x = stack.pop()
            size += 1
            for dx, dy in _N4:
                if (y + dy, x + dx) in todo:
                    todo.remove((y + dy, x + dx))
                    stack.append((y + dy, x + dx))
        best = max(best, size)
    return best


def reduce_colors(img: np.ndarray, target: int | None = None, min_delta: float = 3.0,
                  rare_share: float = 0.02, touching: bool = True) -> tuple[np.ndarray, list]:
    """Merge colours: first near-duplicates, then (only if `target` is given)
    the cheapest pairs until `target` remain.

    A near-duplicate pair (closer than min_delta in OKLab x100) merges only
    when it looks like noise: the colours touch each other (touching=False
    drops this for filtered art, where jitter is everywhere), the smaller one is rare (<= rare_share of
    the opaque pixels) or the two are indistinguishable (< 1), no original
    colour drifts further than min_delta, and the pair is not two dark colours
    that each own a 16+ px area (outline versus shadow). Colours with more than
    256 shades are median-cut to 256 first. The less-used colour of a pair
    takes the more-used one. Returns the image and the merges done.
    """
    keys = L._keys(img)
    opaque = keys != -1
    if len(np.unique(keys[opaque])) > 256:
        img = _prequantize(img, 256)
        keys = L._keys(img)
    uniq, inv, counts = np.unique(keys[opaque], return_inverse=True, return_counts=True)
    n = len(uniq)
    if n < 2:
        return img, []
    ids = np.full(keys.shape, -1)
    ids[opaque] = inv
    rgb = np.stack([(uniq >> 24) & 255, (uniq >> 16) & 255, (uniq >> 8) & 255], axis=1)
    lab = oklab(rgb) * 100
    dist = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    contact = np.zeros(n * n)
    for a, b in ((ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])):
        m = (a >= 0) & (b >= 0) & (a != b)
        contact += np.bincount(a[m] * n + b[m], minlength=n * n) + np.bincount(b[m] * n + a[m], minlength=n * n)
    contact = contact.reshape(n, n)
    dark = lab[:, 0] < 35
    big = np.array([bool(dark[i]) and _largest_component(ids == i) >= 16 for i in range(n)])
    # A small high-contrast detail (eye white, pupil: a patch of at most 8 px that touches a colour 30+ L apart and
    # no colour within min_delta, which would make it jitter) keeps its own entry.
    far = (contact > 0) & (np.abs(lab[:, None, 0] - lab[None, :, 0]) >= 30)
    near = (contact > 0) & (dist < min_delta)
    prot = np.array([counts[i] <= 12 and far[i].any() and not near[i].any() and _largest_component(ids == i) <= 8
                     for i in range(n)])
    counts = counts.astype(float)
    total = counts.sum()
    parent = np.arange(n)
    members = [[i] for i in range(n)]  # original colours now drawn as i
    alive = np.ones(n, dtype=bool)
    merges = []

    def merge(a, b, d):
        keep, drop = (a, b) if counts[a] >= counts[b] else (b, a)
        counts[keep] += counts[drop]
        big[keep] |= big[drop]
        prot[keep] |= prot[drop]
        members[keep] += members[drop]
        contact[keep] += contact[drop]
        contact[:, keep] += contact[:, drop]
        contact[keep, keep] = 0
        contact[drop] = contact[:, drop] = 0
        dist[drop] = dist[:, drop] = np.inf
        alive[drop] = False
        parent[drop] = keep
        merges.append({"from": L.rgb_to_hex(rgb[drop]), "to": L.rgb_to_hex(rgb[keep]), "distance": round(float(d), 1)})

    while alive.sum() > 1:
        small = np.minimum.outer(counts, counts)
        guard = (big[:, None] & big[None, :])
        noise = (dist < min_delta) & ((contact > 0) | (not touching)) & ~guard & ((small <= rare_share * total) | (dist < 1.0))
        a = b = None
        for i, j in sorted(zip(*np.nonzero(np.triu(noise))), key=lambda ij: dist[ij]):
            keep = i if counts[i] >= counts[j] else j
            if prot[i + j - keep] and dist[i, j] >= 1.0:
                continue
            if all(np.linalg.norm(lab[m] - lab[keep]) < min_delta for m in members[i] + members[j]):
                a, b = i, j
                break
        if a is None:
            if target is None or alive.sum() <= target:
                break
            # over budget: cheapest pair (distance x smaller usage); two big dark areas last
            cost = dist * np.sqrt(small) * np.where(guard, 10.0, 1.0)
            cost[np.where(counts[:, None] >= counts[None, :], prot[None, :], prot[:, None])] = np.inf   # a detail is never the one dropped
            if not np.isfinite(cost).any():
                break
            a, b = np.unravel_index(np.argmin(cost), cost.shape)
        merge(a, b, dist[a, b])
    if not merges:
        return img, []
    root = parent.copy()
    for i in range(n):
        while root[i] != root[root[i]]:
            root[i] = root[root[i]]
    out = img.copy()
    out[opaque] = np.stack([(uniq[root] >> 24) & 255, (uniq[root] >> 16) & 255, (uniq[root] >> 8) & 255,
                            uniq[root] & 255], axis=1)[inv].astype(np.uint8)
    return out, merges


def dither_mask(img: np.ndarray) -> np.ndarray:
    """Pixels that belong to checkerboard dithering (plus a 1-px margin).

    Pixel-level fixes leave these alone: a dither pattern is made of
    "single" pixels and short diagonal strips on purpose.
    """
    keys = L._keys(img)
    a, b = keys[:-1, :-1], keys[:-1, 1:]
    c, d = keys[1:, :-1], keys[1:, 1:]
    checker = (a == d) & (b == c) & (a != b) & (a != -1) & (b != -1)
    mask = np.zeros(keys.shape, dtype=bool)
    for dy in (0, 1):
        for dx in (0, 1):
            mask[dy:dy + checker.shape[0], dx:dx + checker.shape[1]] |= checker
    grown = mask.copy()
    grown[1:] |= mask[:-1]
    grown[:-1] |= mask[1:]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    return grown


# ------------------------------------------------------------ runner

HIGH, MEDIUM = 0.8, 0.75  # proposal confidence: default mode applies HIGH and up, thorough mode MEDIUM and up
PROPOSED = ("islands", "halo", "outline", "specks", "ragged", "corners", "jaggies", "thinning", "banding")
DEFAULT_STEPS = ("alpha", "grid", "palette", "islands", "halo", "outline")  # what a finished sprite survives untouched
THOROUGH_STEPS = DEFAULT_STEPS + ("specks", "corners", "jaggies", "thinning")
STEPS = ("alpha", "grid", "palette") + PROPOSED
_NO_DITHER_CHECK = ("islands", "halo", "outline")  # the others may not touch a dithered area


def cleanup(img: np.ndarray, steps=None, max_colors: int = 0, keep_details: bool = True,
            style: dict | None = None) -> tuple[np.ndarray, dict]:
    """Run the clean-up pipeline. Returns (clean image, log).

    max_colors: 0 = automatic (reduce to the size budget only for truly
    filtered input - blur, resampling, JPEG - with far too many colours),
    -1 = never reduce (noise-like near-duplicates still merge),
    N = reduce to N colours. keep_details=True (default) only fixes what the
    linter rates as a warning: lines on the outline, low-contrast specks;
    inner line art, textures and high-contrast single pixels are reported
    but kept. keep_details=False fixes those too. `style` (from analyze_style) keeps deliberate traits:
    a selective outline keeps its light edge pixels.

    steps=None runs DEFAULT_STEPS, or THOROUGH_STEPS in thorough mode (keep_details=False).
    The fixing steps apply the proposers' fixes (linework, clusters) at confidence
    >= HIGH in default mode, >= MEDIUM in thorough mode.
    """
    forced = steps is not None   # an explicit list asks for each step it names, grid included
    if steps is None:
        steps = DEFAULT_STEPS if keep_details else THOROUGH_STEPS
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"Unknown step(s): {', '.join(unknown)}. Available: {', '.join(STEPS)}")
    log = {"steps": []}
    cur = img

    def note(step, **info):
        log["steps"].append(_plain({"step": step, **info}))

    if "alpha" in steps:
        cur, n = binarize_alpha(cur)
        note("alpha", soft_pixels_fixed=n)
    noise = estimate_noise(cur)
    filtered = noise["share"] >= 0.10  # blur / resampling / JPEG: measured, not guessed from the colour count
    if "grid" in steps:
        grid = estimate_grid(cur)
        # An unproven (non-integer) grid resamples native art when it is wrong: by default it needs a round trip of 0.97
        # (blurred or noisy input cannot reach it, so there the measured filter noise stands in) and no 1-px features.
        if grid["scale_x"] > 1 and not forced and "round_trip_match" in grid and (
                grid["round_trip_match"] < (0.85 if filtered else 0.97) or _dents(binarize_alpha(cur)[0])):
            note("grid", **grid, applied=False, message=f"grid {grid['scale_x']} suspected but not applied (round trip "
                 f"{grid['round_trip_match']}, 1-px features: {bool(_dents(binarize_alpha(cur)[0]))}); "
                 "call with steps=\"grid,...\" to apply it")
        elif grid["scale_x"] > 1:
            before = cur.shape
            cur = resample_grid(cur, grid)
            note("grid", **grid, from_size=[before[1], before[0]], to_size=[cur.shape[1], cur.shape[0]])
        else:
            note("grid", scale_x=1.0, scale_y=1.0, message="already at native resolution")
    if "palette" in steps:
        keys = L._keys(cur)
        n = len(np.unique(keys[keys != -1]))
        rows = np.where((cur[..., 3] > 0).any(axis=1))[0]
        height = int(rows[-1] - rows[0] + 1) if rows.size else 0
        budget = palette_budget(height)["max_colors"]
        target = None
        if max_colors > 0:
            target = max_colors
        elif max_colors == 0 and filtered and n > 2 * budget:
            # Only blurred/resampled art gets cut to the budget; a clean
            # sprite's palette is the artist's choice.
            target = budget
        # Filtered art carries colour jitter of a measurable size: merge that wide.
        delta = min(8.0, max(3.0, 5 * noise["sigma"])) if filtered else 1.0  # clean art: only indistinguishable twins merge
        cur, merges = reduce_colors(cur, target, min_delta=delta, rare_share=1.0 if filtered else 0.02,
                                  touching=not filtered)
        keys = L._keys(cur)
        note("palette", colors_before=n, merge_distance=round(delta, 1), noise_share=round(noise["share"], 3),
             colors_after=len(np.unique(keys[keys != -1])), target=target, merges=merges[:20],
             merge_count=len(merges))
        if target and log["steps"][-1]["colors_after"] > target:
            log["steps"][-1]["message"] = (f"kept {log['steps'][-1]['colors_after']} colours, over the {target} asked for: "
                                           "small high-contrast details (eye white, pupil) keep their own colour")

    def propose(names, min_conf):
        """Apply the proposers' fixes of at least min_conf for these steps to `cur`; log each step."""
        nonlocal cur
        names = [n for n in names if n in steps]
        if not names:
            return
        ctx = F.SpriteContext(cur)
        dither = dither_mask(cur)
        reg = F.registry()
        todo = [f for f in F.collect(ctx, [reg[n] for n in names]) if f.confidence >= min_conf
                and (f.step in _NO_DITHER_CHECK or not any(dither[y, x] for x, y, _ in f.pixels))]
        cur, applied, _ = F.apply(cur, todo)
        if ctx.notes:
            log.setdefault("notes", []).extend(ctx.notes)
        for n in names:
            px = [(x, y) for f in applied if f.step == n for x, y, _ in f.pixels]
            note(n, fixes=sum(f.step == n for f in applied), changed=len(px), pixels=px[:40])

    min_conf = HIGH if keep_details else MEDIUM
    # Fringe and loose bits go first, or a light pixel touching two outline pixels would become outline.
    if (style or {}).get("outline", {}).get("style") == "selective":
        for n in {"halo", "outline"} & set(steps):
            note(n, skipped="selective outline lightens edges on purpose")
        steps = [n for n in steps if n not in ("halo", "outline")]
    propose(["islands", "halo"], min_conf)
    propose([n for n in PROPOSED if n not in ("islands", "halo")], min_conf)
    return cur, log


def changed_pixels(before: np.ndarray, after: np.ndarray) -> list[tuple[int, int]]:
    """Pixels whose visible value differs (transparent pixels are all equal)."""
    a = np.where(before[..., 3:4] > 0, before, 0)
    b = np.where(after[..., 3:4] > 0, after, 0)
    return [(int(x), int(y)) for y, x in zip(*np.nonzero((a != b).any(axis=-1)))]
