"""Degrade clean pixel art into realistic rough versions, with per-pixel labels.

Works on ANY RGBA uint8 image (opaque scenes, transparent sprites, black or
coloured or selective outlines). Line pixels come from the shape-based
detector in aseprite_mcp.pixelart.structure, never from one fixed colour.

Every injector is `fn(img, rng, ctx) -> (out, changed)` at native 1x, where
`changed` is exactly the mask of pixels that differ. `ctx.budget` is the
approximate number of pixels the call may damage.

Defect class ids (part of the label format): see INJECTORS.
"""
import numpy as np

from aseprite_mcp.pixelart import lint as L
from aseprite_mcp.pixelart.structure import _shifted as sh, analyze

N4 = ((0, -1), (-1, 0), (1, 0), (0, 1))
N8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def normalise(img):
    """Copy with every transparent pixel set to (0, 0, 0, 0)."""
    out = np.ascontiguousarray(img, dtype=np.uint8).copy()
    out[out[..., 3] == 0] = 0
    return out


def detect_line(img, min_share=0.02):
    """Line / outline pixels of an image (shape and contrast based).

    Art without line art (scenes, painterly sprites) has no strokes, so when
    fewer than `min_share` of the opaque pixels are found, the darker side of
    every colour edge (thin parts only) counts as line-like as well.
    """
    line = analyze(img)["lines"]
    op = img[..., 3] > 0
    if line.sum() >= min_share * op.sum():
        return line
    luma = img[..., :3].astype(float) @ (0.299, 0.587, 0.114)
    h, w = op.shape
    pop, pluma = np.pad(op, 1, mode="edge"), np.pad(luma, 1, mode="edge")  # the frame is not an edge
    edge = np.zeros_like(op)
    for dx, dy in N4:
        nb_op, nb_luma = pop[1 + dy:1 + dy + h, 1 + dx:1 + dx + w], pluma[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        edge |= op & (~nb_op | (nb_luma > luma + 12))
    fat = np.zeros_like(op)
    block = edge[:-1, :-1] & edge[1:, :-1] & edge[:-1, 1:] & edge[1:, 1:]
    for dy in (0, 1):
        for dx in (0, 1):
            fat[dy:dy + block.shape[0], dx:dx + block.shape[1]] |= block
    return line | (edge & ~fat)


class Ctx:
    """What injectors may know about the current image."""

    def __init__(self, img, line, budget):
        self.h, self.w = img.shape[:2]
        self.op = img[..., 3] > 0
        self.keys = L._keys(img)
        self.line = line & self.op
        self.budget = budget
        self.luma = img[..., :3].astype(float) @ (0.299, 0.587, 0.114)
        self._chains = None

    @property
    def chains(self):
        if self._chains is None:
            self._chains = L._thin_chains(self.line)
        return self._chains

    def inb(self, y, x):
        return 0 <= y < self.h and 0 <= x < self.w

    def full(self, img, out):
        """True once the call has damaged its pixel budget."""
        return int((img != out).any(-1).sum()) >= self.budget

    def n(self, px_per_event):
        return max(1, int(round(self.budget / px_per_event)))


# ---------------------------------------------------------------- helpers

def _spread(rng, cands, n, d=4):
    """Up to n candidates (y, x, ...) at least d apart (manhattan), random order."""
    out = []
    for i in rng.permutation(len(cands)):
        p = cands[i]
        if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) >= d for q in out):
            out.append(p)
            if len(out) >= n:
                break
    return out


def _cells(mask):
    return [tuple(int(v) for v in p) for p in np.argwhere(mask)]


def _walk(ctx, mask, y, x, n):
    """Up to n pixels of `mask` connected to (y, x), nearest first."""
    seen, q, i = {(y, x)}, [(y, x)], 0
    while i < len(q) and len(q) < n:
        cy, cx = q[i]
        i += 1
        for dx, dy in N8:
            p = (cy + dy, cx + dx)
            if ctx.inb(*p) and mask[p] and p not in seen and len(q) < n:
                seen.add(p)
                q.append(p)
    return q


def _free_nbs(ctx, y, x):
    """In-bounds 4-neighbours that are not line pixels."""
    return [(y + dy, x + dx) for dx, dy in N4 if ctx.inb(y + dy, x + dx) and not ctx.line[y + dy, x + dx]]


def _diff(a, b):
    return (a != b).any(-1)


def _mix(a, b, t):
    return np.round(np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t).astype(np.uint8)


def _shift_rgb(rng, c, lo, hi):
    """c moved by lo..hi levels per channel, never equal to c."""
    for _ in range(20):
        v = np.clip(np.asarray(c, int) + rng.integers(-hi, hi + 1, 3), 0, 255)
        d = np.abs(v - np.asarray(c, int))
        if d.max() >= lo:
            return v.astype(np.uint8)
    return np.clip(np.asarray(c, int) + (hi if c[0] < 128 else -hi), 0, 255).astype(np.uint8)


# --------------------------------------------------------------- injectors

def wobble(img, rng, ctx):
    """A short outline stretch pushed 1 px outward or inward."""
    out, line, op = img.copy(), ctx.line, ctx.op
    cands = []
    for dx, dy in N4:  # (dx, dy) points outward
        m = line & ~sh(line, dx, dy, True) & sh(op, -dx, -dy, False) & ~sh(line, -dx, -dy, True)
        cands += [(y, x, dx, dy, m) for y, x in _cells(m)]
    for y, x, dx, dy, m in _spread(rng, cands, ctx.n(2.2), 8):
        if ctx.full(img, out):
            break
        tx, ty = -dy, dx
        inward = rng.integers(2)
        for s in range(int(rng.integers(2, 5))):
            py, px = y + ty * s, x + tx * s
            if not (ctx.inb(py, px) and m[py, px]):
                break
            o, i = (py + dy, px + dx), (py - dy, px - dx)
            if inward:
                out[i], out[py, px] = img[py, px], img[o]
            else:
                out[o], out[py, px] = img[py, px], img[i]
    return out, _diff(img, out)


def jaggies(img, rng, ctx):
    """Break the staircase rhythm: a run's end pixel steps sideways."""
    out = img.copy()
    cands = []
    for ch in ctx.chains:
        runs = L.chain_runs(ch)
        for r in runs[1:-1]:
            if r["len"] >= 2 and not r["break"] and r["axis"]:
                x, y = r["pixels"][-1]
                cands.append((y, x, r["axis"]))
    for y, x, axis in _spread(rng, cands, ctx.n(0.5), 4):
        if ctx.full(img, out):
            break
        side = ((0, -1), (0, 1)) if axis == "h" else ((-1, 0), (1, 0))
        nbs = [(y + dy, x + dx) for dx, dy in side
               if ctx.inb(y + dy, x + dx) and ctx.op[y + dy, x + dx] and not ctx.line[y + dy, x + dx]]
        if nbs:
            q = nbs[int(rng.integers(len(nbs)))]
            out[y, x], out[q] = img[q], img[y, x]
    return out, _diff(img, out)


def l_corners(img, rng, ctx):
    """A doubled corner pixel on a diagonal step of a line."""
    out, line = img.copy(), ctx.line
    cands = []
    for hx in (-1, 1):
        for vy in (-1, 1):
            m = ~line & sh(line, hx, 0, False) & sh(line, 0, vy, False) & ~sh(line, hx, vy, True)
            cands += [(y, x, hx) for y, x in _cells(m)]
    for y, x, hx in _spread(rng, cands, ctx.n(0.7), 3):
        if ctx.full(img, out):
            break
        out[y, x] = img[y, x + hx]
    return out, _diff(img, out)


def thick_line(img, rng, ctx):
    """A stretch of the line doubled to 2 px on one side."""
    out = img.copy()
    for y, x in _spread(rng, _cells(ctx.line), ctx.n(2.5), 8):
        if ctx.full(img, out):
            break
        free = [d for d in N4 if ctx.inb(y + d[1], x + d[0]) and not ctx.line[y + d[1], x + d[0]]]
        if not free:
            continue
        dx, dy = free[int(rng.integers(len(free)))]
        for qy, qx in _walk(ctx, ctx.line, y, x, int(rng.integers(3, 7))):
            if ctx.inb(qy + dy, qx + dx) and not ctx.line[qy + dy, qx + dx]:
                out[qy + dy, qx + dx] = img[qy, qx]
    return out, _diff(img, out)


def gaps(img, rng, ctx):
    """Line pixels replaced by a neighbouring fill colour or air."""
    out = img.copy()
    for y, x in _spread(rng, _cells(ctx.line), ctx.n(0.9), 5):
        if ctx.full(img, out):
            break
        hit = [(y, x)]
        if rng.random() < 0.3:
            nb = [(y + dy, x + dx) for dx, dy in N8 if ctx.inb(y + dy, x + dx) and ctx.line[y + dy, x + dx]]
            if nb:
                hit.append(nb[int(rng.integers(len(nb)))])
        for p in hit:
            free = _free_nbs(ctx, *p)
            if free:
                out[p] = img[free[int(rng.integers(len(free)))]]
    return out, _diff(img, out)


def specks(img, rng, ctx):
    """Dark or off-colour single pixels inside fills, a few floating near the silhouette."""
    out, op = img.copy(), ctx.op
    n = ctx.n(1)
    fill = op & ~ctx.line
    inside = fill.copy()
    for dx, dy in N8:
        inside &= sh(fill, dx, dy, False)
    lines = _cells(ctx.line)
    ink = img[lines[int(rng.integers(len(lines)))]] if lines else None
    for y, x in _spread(rng, _cells(inside), n, 4):
        if ctx.full(img, out):
            break
        if ink is not None and rng.random() < 0.5:
            out[y, x, :3] = ink[:3]
        else:
            out[y, x, :3] = _shift_rgb(rng, img[y, x, :3], 20, 40)
    near, ring = np.zeros_like(op), np.zeros_like(op)  # within 3 px of the art / within 1 px
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            near |= sh(op, dx, dy, False)
            if max(abs(dx), abs(dy)) <= 1:
                ring |= sh(op, dx, dy, False)
    air = _cells(near & ~ring & ~op)
    fills = _cells(fill)
    for y, x in _spread(rng, air, int(rng.integers(0, 2 + n // 3)) if air and fills else 0, 6):
        out[y, x] = img[fills[int(rng.integers(len(fills)))]]
    return out, _diff(img, out)


def outer_halo(img, rng, ctx):
    """Light AA pixels outside the silhouette (beside the line in scenes without air)."""
    out, op = img.copy(), ctx.op
    adj = np.zeros_like(op)
    for dx, dy in N4:
        adj |= sh(op, dx, dy, False)
    cand = ~op & adj
    ref_mask = op
    if cand.sum() < 3:  # opaque scene: the side of a line pixel that is not line
        adj = np.zeros_like(op)
        for dx, dy in N4:
            adj |= sh(ctx.line, dx, dy, False)
        cand, ref_mask = op & ~ctx.line & adj, ctx.line
    if not cand.any():
        return out, _diff(img, out)
    light = img[np.unravel_index(np.argmax(np.where(op, ctx.luma, -1)), op.shape)][:3]
    for y, x in _spread(rng, _cells(cand), ctx.n(5), 8):
        if ctx.full(img, out):
            break
        for qy, qx in _walk(ctx, cand, y, x, int(rng.integers(3, 9))):
            ref = [(qy + dy, qx + dx) for dx, dy in N4 if ctx.inb(qy + dy, qx + dx) and ref_mask[qy + dy, qx + dx]]
            if ref:
                out[qy, qx] = (*_mix(img[ref[0]][:3], light, 0.6), 255)
    return out, _diff(img, out)


def aa_band(img, rng, ctx):
    """An AA tone beside every step of a line stretch (banding)."""
    out = img.copy()
    for y, x in _spread(rng, _cells(ctx.line), ctx.n(6), 12):
        if ctx.full(img, out):
            break
        free = [d for d in N4 if ctx.inb(y + d[1], x + d[0]) and ctx.op[y + d[1], x + d[0]]
                and not ctx.line[y + d[1], x + d[0]]]
        if not free:
            continue
        dx, dy = free[int(rng.integers(len(free)))]
        for qy, qx in _walk(ctx, ctx.line, y, x, int(rng.integers(8, 17))):
            ty, tx = qy + dy, qx + dx
            if ctx.inb(ty, tx) and ctx.op[ty, tx] and not ctx.line[ty, tx]:
                out[ty, tx, :3] = _mix(img[qy, qx, :3], img[ty, tx, :3], 0.5)
    return out, _diff(img, out)


def near_dup_colours(img, rng, ctx):
    """Some pixels of a colour drift to a new, almost identical colour."""
    out, left = img.copy(), ctx.budget
    vals, counts = np.unique(ctx.keys[ctx.op], return_counts=True)
    for _ in range(6):
        if left < 1 or not len(vals):
            break
        k = vals[rng.choice(len(vals), p=counts / counts.sum())]
        cells = _cells(ctx.keys == k)
        take = min(int(round(left)), max(1, int(len(cells) * rng.uniform(0.2, 0.6))))
        new = _shift_rgb(rng, L._rgb(int(k)), 3, 8)
        for i in rng.permutation(len(cells))[:take]:
            out[cells[i] + (slice(0, 3),)] = new
        left -= take
    return out, _diff(img, out)


def sketch_double(img, rng, ctx):
    """A second, roughly parallel 1-px stroke beside a line, with holes."""
    out = img.copy()
    for y, x in _spread(rng, _cells(ctx.line), ctx.n(5), 12):
        if ctx.full(img, out):
            break
        dx, dy = N8[int(rng.integers(8))]
        for qy, qx in _walk(ctx, ctx.line, y, x, int(rng.integers(8, 21))):
            ty, tx = qy + dy, qx + dx
            if ctx.inb(ty, tx) and not ctx.line[ty, tx] and rng.random() < 0.75:
                out[ty, tx] = img[qy, qx]
    return out, _diff(img, out)


def ragged_edge(img, rng, ctx):
    """1-px spurs, notches and pinholes on the border of two flat regions."""
    out, line, op = img.copy(), ctx.line, ctx.op
    cands = []
    flat = np.zeros_like(op)  # has a same-colour 4-neighbour
    for dx, dy in N4:
        flat |= op & (ctx.keys == sh(ctx.keys, dx, dy, -2))
    for dx, dy in N4:
        m = (op & sh(op, dx, dy, False) & (ctx.keys != sh(ctx.keys, dx, dy, -1)) & ~line & ~sh(line, dx, dy, True)
             & flat & sh(flat, dx, dy, False))
        cands += [(y, x, dx, dy) for y, x in _cells(m)]
    for y, x, dx, dy in _spread(rng, cands, ctx.n(1), 3):
        if ctx.full(img, out):
            break
        p, q, r = (y, x), (y + dy, x + dx), (y - dy, x - dx)
        kind = rng.integers(3)
        if kind == 1:
            out[p] = img[q]  # notch into region A
        elif kind == 2 and ctx.inb(*r) and ctx.keys[r] == ctx.keys[p]:
            out[r] = img[q]  # pinhole inside region A
        else:
            out[q] = img[p]  # spur of A into region B
    return out, _diff(img, out)


def mixed_blacks(img, rng, ctx):
    """The darkest line colour split into 2-3 near-identical shades."""
    out = img.copy()
    if not ctx.line.any():
        return out, _diff(img, out)
    keys = np.unique(ctx.keys[ctx.line])
    lum = {int(k): float(np.dot(L._rgb(int(k)), (0.299, 0.587, 0.114))) for k in keys}
    k = min(lum, key=lum.get)
    cells = _cells(ctx.line & (ctx.keys == k))
    alts = [_shift_rgb(rng, L._rgb(k), 3, 10) for _ in range(int(rng.integers(2, 4)))]
    take = min(len(cells), max(2, int(round(ctx.budget))))
    for i in rng.permutation(len(cells))[:take]:
        out[cells[i] + (slice(0, 3),)] = alts[int(rng.integers(len(alts)))]
    return out, _diff(img, out)


INJECTORS = {1: ("wobble", wobble), 2: ("jaggies", jaggies), 3: ("l_corners", l_corners),
             4: ("thick_line", thick_line), 5: ("gaps", gaps), 6: ("specks", specks),
             7: ("outer_halo", outer_halo), 8: ("aa_band", aa_band), 9: ("near_dup_colours", near_dup_colours),
             10: ("sketch_double", sketch_double), 11: ("ragged_edge", ragged_edge), 12: ("mixed_blacks", mixed_blacks)}
NAMES = {k: v[0] for k, v in INJECTORS.items()}


# ------------------------------------------------------------------- chain

def degrade(clean, rng, line=None, density=(0.005, 0.05), passes=2, max_chain=4, tries=3):
    """Apply `passes` random injector chains and return the label dict.

    density: (low, high) target share of opaque pixels damaged, drawn
    log-uniformly per pair. Returns clean, dirty (RGBA), changed (bool),
    defect (uint8, class id of the last injector that touched a pixel, 0 =
    untouched) and line (bool, line pixels of the clean image).
    """
    clean = normalise(clean)
    line = detect_line(clean) if line is None else line
    for _ in range(tries):
        target = np.exp(rng.uniform(np.log(density[0]), np.log(density[1])))
        seq = []
        for _ in range(passes):
            seq += [int(i) + 1 for i in rng.choice(len(INJECTORS), int(rng.integers(1, max_chain + 1)), replace=False)]
        budget = max(1.0, target * int((clean[..., 3] > 0).sum()) / len(seq))
        cur, defect = clean.copy(), np.zeros(clean.shape[:2], np.uint8)
        for i in seq:
            changed = _diff(cur, clean)
            cur, m = INJECTORS[i][1](cur, rng, Ctx(cur, line & ~changed, budget))
            defect[m] = i
        changed = _diff(cur, clean)  # a pixel restored by a later step is untouched
        defect[~changed] = 0
        if changed.any():
            break
    return dict(clean=clean, dirty=cur, changed=changed, defect=defect, line=line.copy())
