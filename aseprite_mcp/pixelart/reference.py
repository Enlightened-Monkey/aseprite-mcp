"""Make a rough sprite match a finished one: measure, compare, recolour.

Pure numpy, no Aseprite. Arrays are uint8 RGBA (height, width, 4); boxes are
[x, y, w, h] in sprite pixels. All measures are shares or OKLab values, so
sprites of different sizes can be compared.

- finish_metrics(img): numbers that tell a finished sprite from a rough one.
- materials(img): colours grouped into materials, each with an ordered ramp.
- compare(img, ref): ranked differences with advice, plus a 0-100 match score.
- match_ramps(img, ref, ramps=...): recolour each material onto the matching ref ramp or an explicit one.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image, ImageDraw

from .color import oklab, rgb_to_hex

DARK_L = 0.30          # OKLab L below this reads as outline-dark
RAMP_MIN_SHARE = 0.008  # a ref tone needs this share of its material to be a recolour target
RAMP_MAX_TONES = 24
MAX_COLOURS = 1500     # materials / pairing need an n x n contact table and a pass per colour: reduce rough art first
_REACH = 0.06          # a source ramp this far outside the ref ramp's lightness is not recoloured
_HUE_COST = 1.0        # weight of the hue difference against the ramp position when choosing a tone
_TARGET_HUE = 40        # degrees from the material's mean hue: no automatic hue jump beyond this
_SAME = 0.02           # OKLab distance under which a tone already is a colour of the ref
_NEUTRAL = ('metal', 'white', 'wing', 'outline')  # silver, white, pale wings and line art never jump into a hue family on their own


def _f(x, nd=4):
    return round(float(x), nd)


def _hex(rgb) -> str:
    return rgb_to_hex(rgb)


# ------------------------------------------------------------ shared analysis

def _label(idx: np.ndarray, conn8: bool = False) -> np.ndarray:
    """Connected components of equal values (>= 0) in a 2-D int array; -1 stays -1.

    Vectorised hook-and-compress union-find: a few rounds, no per-pixel loop.
    """
    h, w = idx.shape
    n = h * w
    flat = idx.ravel()
    ids = np.arange(n).reshape(h, w)
    pairs = [(ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])]
    if conn8:
        pairs += [(ids[:-1, :-1], ids[1:, 1:]), (ids[:-1, 1:], ids[1:, :-1])]
    u = np.concatenate([a.ravel() for a, _ in pairs])
    v = np.concatenate([b.ravel() for _, b in pairs])
    keep = (flat[u] == flat[v]) & (flat[u] >= 0)
    u, v = u[keep], v[keep]
    parent = np.arange(n)
    while len(u):
        pu, pv = parent[u], parent[v]
        if (pu == pv).all():
            break
        m = np.minimum(pu, pv)
        np.minimum.at(parent, pu, m)
        np.minimum.at(parent, pv, m)
        parent = parent[parent]
    while (parent != parent[parent]).any():
        parent = parent[parent]
    out = np.where(flat >= 0, parent, -1)
    return out.reshape(h, w)


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def _boxes(mask: np.ndarray, gap: int = 2, limit: int = 8, tile: int = 24) -> list[list[int]]:
    """Bounding boxes [x, y, w, h] of pixel groups, groups closer than `gap` joined; biggest first.

    A group wider or taller than 2 tiles is cut into tile-sized boxes so a box points at a place.
    """
    if not mask.any():
        return []
    lab = _label(np.where(_dilate(mask, gap), 0, -1), conn8=True)
    lab = np.where(mask, lab, -1)
    out = []
    for key in np.unique(lab[lab >= 0]):
        ys, xs = np.nonzero(lab == key)
        if max(np.ptp(xs), np.ptp(ys)) + 1 <= 2 * tile:
            cells = np.zeros(len(xs), int)
        else:
            cells = (ys // tile) * 100000 + xs // tile
        for cell in np.unique(cells):
            sel = cells == cell
            cx, cy = xs[sel], ys[sel]
            out.append((len(cx), [int(cx.min()), int(cy.min()), int(np.ptp(cx) + 1), int(np.ptp(cy) + 1)]))
    out.sort(key=lambda t: -t[0])
    return [b for _, b in out[:limit]]


@dataclass
class _A:
    """An image with the shared, lazily computed analysis every function here uses."""

    img: np.ndarray

    def __post_init__(self):
        a = np.asarray(self.img)
        if a.ndim != 3 or a.shape[2] != 4:
            raise ValueError("image must have shape (height, width, 4)")
        self.img = a.astype(np.uint8)
        self.h, self.w = a.shape[:2]
        self.opaque = self.img[..., 3] > 0
        self.n = int(self.opaque.sum())
        rgb = self.img[..., :3].astype(np.int64)
        key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        self.uniq, inv = np.unique(key[self.opaque], return_inverse=True)
        self.idx = np.full((self.h, self.w), -1, np.int64)
        self.idx[self.opaque] = inv
        self.counts = np.bincount(inv, minlength=len(self.uniq))
        self.rgb = np.stack([self.uniq >> 16, (self.uniq >> 8) & 255, self.uniq & 255], -1).astype(np.uint8)
        self.lab = oklab(self.rgb) if len(self.uniq) else np.zeros((0, 3))
        self.chroma = np.hypot(self.lab[:, 1], self.lab[:, 2])
        self.hue = np.degrees(np.arctan2(self.lab[:, 2], self.lab[:, 1])) % 360

    @cached_property
    def edge(self) -> np.ndarray:
        """Opaque pixels with a transparent 4-neighbour; the canvas border counts as air."""
        p = np.pad(self.opaque, 1)
        inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        return self.opaque & ~inner

    @cached_property
    def pixel_L(self) -> np.ndarray:
        out = np.zeros((self.h, self.w))
        out[self.opaque] = self.lab[self.idx[self.opaque], 0]
        return out

    @cached_property
    def clusters(self) -> tuple[np.ndarray, np.ndarray]:
        """(label per pixel, size per pixel) of same-colour 4-connected clusters."""
        lab = _label(self.idx)
        sizes = np.zeros((self.h, self.w), np.int64)
        m = lab >= 0
        sizes[m] = np.bincount(lab[m])[lab[m]]
        return lab, sizes

    @cached_property
    def line_colours(self) -> np.ndarray:
        """Per colour: dark, low chroma and thin (a contour or inner line, not a dark panel of fill)."""
        dark = (self.lab[:, 0] < DARK_L) & (self.chroma < 0.08)
        m = self.opaque & dark[np.maximum(self.idx, 0)]
        p = np.pad(m, 1)
        fill = m.copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                fill &= p[dy:dy + self.h, dx:dx + self.w]
        thick = np.bincount(self.idx[fill], minlength=len(dark))
        return dark & (thick < 0.25 * self.counts)

    @cached_property
    def adjacency(self) -> np.ndarray:
        """n x n count of 4-neighbour contacts between different colours, line colours ignored."""
        n = len(self.uniq)
        if n > MAX_COLOURS:
            raise ValueError(f"the image has {n} distinct colours (limit {MAX_COLOURS}); run reduce_colors or "
                             "cleanup_sprite on it first, this analysis needs a quantised sprite")
        adj = np.zeros((n, n), np.int64)
        dark = self.line_colours
        for a, b in ((self.idx[:, :-1], self.idx[:, 1:]), (self.idx[:-1, :], self.idx[1:, :])):
            ok = (a >= 0) & (b >= 0) & (a != b)
            a, b = a[ok], b[ok]
            ok = ~(dark[a] | dark[b])
            np.add.at(adj, (a[ok], b[ok]), 1)
            np.add.at(adj, (b[ok], a[ok]), 1)
        return adj


def _straight_runs(A: _A) -> list[dict]:
    """Long axis-aligned stretches of silhouette. `cut`: on the canvas border or a third of the
    sprite long, i.e. the art was cut off by a rectangle; otherwise just a flat edge."""
    if not A.n:
        return []
    ys, xs = np.nonzero(A.opaque)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    p = np.pad(A.opaque, 1)
    out = []
    for side, air in (("top", p[:-2, 1:-1]), ("bottom", p[2:, 1:-1]), ("left", p[1:-1, :-2]), ("right", p[1:-1, 2:])):
        e = A.opaque & ~air
        horiz = side in ("top", "bottom")
        e2 = e if horiz else e.T
        extent = bw if horiz else bh
        need = max(10, round(0.12 * extent))
        for line in np.nonzero(e2.any(axis=1))[0]:
            row = np.concatenate([[0], e2[line].astype(np.int8), [0]])
            d = np.diff(row)
            for s, t in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                if t - s >= need:
                    box = [int(s), int(line), int(t - s), 1] if horiz else [int(line), int(s), 1, int(t - s)]
                    at_border = (line == 0 if side in ("top", "left") else line == (A.h if horiz else A.w) - 1)
                    out.append({"side": side, "length": int(t - s), "box": box, "at_canvas_border": bool(at_border),
                                "cut": bool(at_border or t - s >= 0.35 * extent)})
    return out


# ------------------------------------------------------------ finish_metrics

def finish_metrics(img: np.ndarray) -> dict:
    """Numbers that separate finished pixel art from rough art.

    Keys: size, opaque_px, edge (silhouette edge pixels, how many are dark and
    the outline colours), single_pixel_share (pixels that are a one-pixel
    cluster of their colour), colours / rare_colours, tone (OKLab L p5/p50/p95),
    chroma, clusters (same-colour 4-connected cluster sizes, pixel weighted),
    straight_edges (axis-aligned silhouette runs), soft_pixels (alpha 1..254).
    """
    return _metrics(_A(img))


def _metrics(A: _A) -> dict:
    n = max(A.n, 1)
    base = {"size": [A.w, A.h], "opaque_px": A.n}
    if not A.n:
        return {**base, "edge": {"pixels": 0, "dark_share": 0.0, "outline_colours": []},
                "single_pixel_share": 0.0, "colours": 0, "rare_colours": 0,
                "tone": {"p5": 0.0, "p50": 0.0, "p95": 0.0}, "chroma": {"mean": 0.0, "p95": 0.0},
                "clusters": {"count": 0, "median_px": 0.0, "p10_px": 0.0, "share_le3": 0.0},
                "straight_edges": {"runs": [], "share": 0.0, "cut_px": 0}, "soft_pixels": 0}
    el = A.pixel_L[A.edge]
    dark_edge = A.edge & (A.pixel_L < DARK_L)
    di = A.idx[dark_edge]
    oc = np.bincount(di, minlength=len(A.uniq))
    order = np.argsort(-oc)
    outline_colours = [{"color": _hex(A.rgb[i]), "share": _f(oc[i] / max(len(di), 1))}
                       for i in order[:6] if oc[i] >= max(2, 0.03 * len(di))]
    _, sizes = A.clusters
    sz = np.sort(sizes[A.opaque])
    L = A.lab[A.idx[A.opaque], 0]
    c = A.chroma[A.idx[A.opaque]]
    rare = A.counts < max(4, 0.0005 * A.n)
    runs = _straight_runs(A)
    alpha = A.img[..., 3]
    return {
        **base,
        "edge": {"pixels": int(A.edge.sum()), "dark_share": _f(dark_edge.sum() / max(A.edge.sum(), 1)),
                 "median_L": _f(np.median(el)), "outline_colours": outline_colours},
        "single_pixel_share": _f((sizes[A.opaque] == 1).sum() / n),
        "colours": int(len(A.uniq)), "rare_colours": int(rare.sum()),
        "rare_pixel_share": _f(A.counts[rare].sum() / n),
        "tone": {k: _f(v) for k, v in zip(("p5", "p50", "p95"), np.percentile(L, (5, 50, 95)))},
        "chroma": {"mean": _f(c.mean()), "p95": _f(np.percentile(c, 95))},
        "clusters": {"count": int(len(np.unique(A.clusters[0][A.opaque]))),
                     "median_px": _f(sz[len(sz) // 2], 1), "p10_px": _f(sz[len(sz) // 10], 1),
                     "share_le3": _f((sz <= 3).mean())},
        "straight_edges": {"runs": runs[:12], "share": _f(sum(r["length"] for r in runs) / max(A.edge.sum(), 1)),
                           "cut_px": int(sum(r["length"] for r in runs if r["cut"]))},
        "soft_pixels": int(((alpha > 0) & (alpha < 255)).sum()),
    }


# ------------------------------------------------------------ materials

_STEP_L = 0.5          # lightness steps weigh less than hue steps: a ramp is mostly a change of L
_STEP_MAX = 0.085      # largest colour step inside one ramp (OKLab units, L scaled by _STEP_L)
_STRENGTH = 0.12      # share of the smaller tone's contacts a shared border must cover


def _step(lab: np.ndarray, i, j) -> np.ndarray:
    d = lab[i] - lab[j]
    return np.sqrt((_STEP_L * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _group_colours(A: _A) -> np.ndarray:
    """Material id per colour: single-linkage over touching colours with small steps."""
    n = len(A.uniq)
    group = np.arange(n)
    dark = A.line_colours
    if dark.any():
        group[dark] = np.nonzero(dark)[0][0]
    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(int(group[i]), []).append(i)
    ii, jj = np.nonzero(np.triu(A.adjacency, 1) > 0)
    if len(ii):
        # A ramp step is a long shared border; a glove touching a hat is not.
        contact = A.adjacency.sum(1)
        strong = (A.adjacency[ii, jj] >= np.minimum(3, np.minimum(A.counts[ii], A.counts[jj]))) & \
            (A.adjacency[ii, jj] >= _STRENGTH * np.minimum(contact[ii], contact[jj]))
        ii, jj = ii[strong], jj[strong]
        order = np.argsort(_step(A.lab, ii, jj))
        for k in order:
            i, j = int(ii[k]), int(jj[k])
            gi, gj = int(group[i]), int(group[j])
            if gi == gj or dark[i] or dark[j]:
                continue
            if _step(A.lab, np.array([i]), np.array([j]))[0] > _STEP_MAX:
                break
            ma, mb = members[gi], members[gj]
            if _centroid_apart(A, ma, mb):
                continue
            members[gi] = ma + mb
            del members[gj]
            group[mb] = gi
    # Rare colours join the closest touching material (the closest overall if none touches).
    tiny = A.counts < max(4, 0.0008 * A.n)
    for i in np.nonzero(tiny & ~dark)[0]:
        touch = np.nonzero(A.adjacency[i] > 0)[0]
        cand = [t for t in touch if not tiny[t] and not dark[t]] or [t for t in np.nonzero(~tiny & ~dark)[0]]
        if cand:
            cand = np.array(cand)
            group[i] = group[cand[np.argmin(_step(A.lab, np.full(len(cand), i), cand))]]
    return group


_CENTROID_L = 0.27
_CENTROID_C = 0.045
_CENTROID_HUE = 45


def _centroid_apart(A: _A, a: list[int], b: list[int]) -> bool:
    """Two groups whose averages are far apart stay apart however smooth the chain between them."""
    ca, cb = (np.average(A.lab[g], axis=0, weights=A.counts[g]) for g in (a, b))
    if abs(ca[0] - cb[0]) > _CENTROID_L or abs(np.hypot(*ca[1:]) - np.hypot(*cb[1:])) > _CENTROID_C:
        return True
    c = sorted((np.hypot(*ca[1:]), np.hypot(*cb[1:])))
    if c[0] < 0.04 and c[1] > 0.055 and max(ca[0], cb[0]) < 0.75:
        return True  # grey metal next to coloured wood
    if c[0] > 0.05:
        d = abs((np.degrees(np.arctan2(ca[2], ca[1])) - np.degrees(np.arctan2(cb[2], cb[1])) + 180) % 360 - 180)
        return d > _CENTROID_HUE
    return False


def _kind(L: float, C: float, h: float) -> str:
    if C < 0.05 and not 22 <= h < 62 or C < 0.035:
        return "white" if L > 0.8 else "metal"
    if L > 0.74 and C < 0.1 and 180 <= h <= 260:
        return "wing"
    if 62 <= h <= 118 and C >= 0.08 and L >= 0.5:
        return "gold"
    if h < 22 or h >= 330:
        return "gem_red" if C >= 0.12 else "skin"
    if 22 <= h < 62:
        if L >= 0.7 and C < 0.14:
            return "skin"
        return "leather" if L < 0.55 and C < 0.11 else "copper"
    if 118 < h < 175:
        return "gem_green"
    if 175 <= h < 262:
        return "gem_cyan"
    return "gem_purple"


def _materials(A: _A) -> list[dict]:
    """Materials as dicts with member colour indices (`colours`), biggest first, unique ids."""
    if not A.n:
        return []
    group = _group_colours(A)
    mats = []
    for g in np.unique(group):
        cols = np.nonzero(group == g)[0]
        cols = cols[np.argsort(A.lab[cols, 0], kind="stable")]
        w = A.counts[cols]
        mean = (A.lab[cols] * w[:, None]).sum(0) / w.sum()
        C, h = float(np.hypot(mean[1], mean[2])), float(np.degrees(np.arctan2(mean[2], mean[1])) % 360)
        outline = bool(A.line_colours[cols].all())
        pm = np.zeros((A.h, A.w), bool)
        for c in cols:
            pm |= A.idx == c
        ys, xs = np.nonzero(pm)
        mats.append({
            "name": "outline" if outline else _kind(float(mean[0]), C, h),
            "pixels": int(w.sum()), "colours": cols,
            "mean": [float(v) for v in mean], "chroma": C, "hue": h,
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
        })
    mats.sort(key=lambda m: -m["pixels"])
    seen: dict[str, int] = {}
    for m in mats:
        k = seen.get(m["name"], 0) + 1
        seen[m["name"]] = k
        m["id"] = m["name"] if k == 1 else f"{m['name']}_{k}"
    return mats


def materials(img: np.ndarray) -> list[dict]:
    """Group the colours of a sprite into materials, each with an ordered ramp.

    Colours join one material when they touch and differ by a small
    OKLab step (mostly in lightness), so a skin ramp and a gold ramp stay
    apart although both are warm. Dark low-chroma colours form `outline`.

    Returns, biggest first: id, name (outline, gold, skin, leather, copper,
    metal, white, wing, gem_*), pixels, share of the opaque pixels, bbox
    [x, y, w, h], mean_L / mean_chroma / mean_hue, and ramp: the tones
    ordered shadow to highlight as {color, pixels, L}.
    """
    A = _A(img)
    out = []
    for m in _materials(A):
        out.append({
            "id": m["id"], "name": m["name"], "pixels": m["pixels"], "share": _f(m["pixels"] / A.n),
            "bbox": m["bbox"], "mean_L": _f(m["mean"][0]), "mean_chroma": _f(m["chroma"]),
            "mean_hue": _f(m["hue"], 1),
            "ramp": [{"color": _hex(A.rgb[c]), "pixels": int(A.counts[c]), "L": _f(A.lab[c, 0])} for c in m["colours"]],
        })
    return out


# ------------------------------------------------------------ pairing and ramps

_FAMILY = {"wing": "white"}  # pale wings and white highlights are one kind of material


def _cost(a: dict, b: dict) -> float:
    """How badly material a fits ref material b: colour distance, a kind mismatch, too few ref tones."""
    d = np.array(a["mean"]) - np.array(b["mean"])
    same = _FAMILY.get(a["name"], a["name"]) == _FAMILY.get(b["name"], b["name"])
    thin = min(0.06, 0.03 * max(0.0, np.log2(len(a["colours"]) / len(b["colours"]))))
    return float(np.sqrt((0.5 * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2)) + (0.0 if same else 0.05) + thin


PAIR_ONE = 0.17    # largest cost for a first, one-to-one pairing
PAIR_MANY = 0.09   # largest cost for sharing an already used ref material


def _hue_jump(s: dict, r: dict) -> float | None:
    """Degrees the pairing would turn the hue of s into r's when that is over _TARGET_HUE, else None.

    Both coloured: the hue gap. A neutral material (silver, white, wing, outline) paired with a coloured
    one counts as a jump of 180 (grey takes on a hue). Whoever asks for the pairing by `mapping` is exempt.
    """
    cs, cr = s["chroma"], r["chroma"]
    if cs >= 0.05 and cr >= 0.05:
        gap = abs((s["hue"] - r["hue"] + 180) % 360 - 180)
        return gap if gap > _TARGET_HUE else None
    if s["name"] in _NEUTRAL and cs < 0.05 <= cr:
        return 180.0
    return None


def _pair(ms: list[dict], mr: list[dict], mapping: dict | None) -> dict[str, dict]:
    """src material id -> {ref: id | None, why, cost}. Caller mapping wins; the rest by lowest cost."""
    sid = {m["id"]: m for m in ms}
    rid = {m["id"]: m for m in mr}
    out: dict[str, dict] = {}
    for k, v in (mapping or {}).items():
        if k not in sid:
            raise ValueError(f"mapping: no material '{k}' in the sprite (has: {', '.join(sid)})")
        if v is not None and v not in rid:
            raise ValueError(f"mapping: no material '{v}' in the reference (has: {', '.join(rid)})")
        out[k] = {"ref": v, "why": "excluded by caller" if v is None else "paired by caller",
                  "cost": None if v is None else _f(_cost(sid[k], rid[v]))}
    free = [m for m in ms if m["id"] not in out]
    used = {o["ref"] for o in out.values() if o["ref"]}
    total = sum(r["pixels"] for r in mr)

    def usable(s, r):  # a one-tone or tiny ref material is no ramp to recolour a big material onto
        return len(r["colours"]) >= 2 and (r["pixels"] >= 0.01 * total or r["pixels"] >= 0.25 * s["pixels"])

    pairs = sorted(((_cost(s, r), s["id"], r["id"]) for s in free for r in mr if usable(s, r) and _hue_jump(s, r) is None))
    for c, s, r in pairs:
        if s in out:
            continue
        lim = PAIR_MANY if r in used else PAIR_ONE
        if c <= lim:
            out[s] = {"ref": r, "why": "closest material by colour", "cost": _f(c)}
            used.add(r)
    for m in free:
        if m["id"] not in out:
            best = min(((_cost(m, r), r["id"]) for r in mr if usable(m, r) and _hue_jump(m, r) is None), default=(None, None))
            jumped = min(((_hue_jump(m, r), r["id"]) for r in mr if usable(m, r) and _hue_jump(m, r) is not None), default=None)
            why = (f"no ref material with a usable ramp is close enough (nearest: {best[1]}); kept as is. "
                   f"Pair it with mapping={{\"{m['id']}\": \"<ref material>\"}}")
            if best[0] is None and jumped:
                why = (f"the only ref materials would turn its hue by {jumped[0]:.0f} degrees (limit {_TARGET_HUE}, nearest: {jumped[1]}); "
                       f"kept as is. Ask for it with mapping={{\"{m['id']}\": \"{jumped[1]}\"}} or ramps")
            out[m["id"]] = {"ref": None, "cost": None if best[0] is None else _f(best[0]), "why": why}
    return out


def _targets(R: _A, mat: dict) -> list[int]:
    """Ref colours a material offers as recolour targets: its main tones, shadow to highlight.

    Tones of a clearly different hue (a gem folded into a gold ramp by contact) and rare tones are left out.
    """
    cols = np.array(mat["colours"])
    ok = np.ones(len(cols), bool)
    if mat["chroma"] > 0.06:
        d = np.abs((R.hue[cols] - mat["hue"] + 180) % 360 - 180)
        ok = (d <= _TARGET_HUE) | (R.lab[cols, 0] > 0.93)  # near-whites are highlights of any hue
    keep = [c for c, k in zip(cols, ok) if k and R.counts[c] >= max(3, RAMP_MIN_SHARE * mat["pixels"])] or list(cols)
    if len(keep) > RAMP_MAX_TONES:
        keep = sorted(sorted(keep, key=lambda c: -R.counts[c])[:RAMP_MAX_TONES], key=lambda c: R.lab[c, 0])
    return list(keep)


def _assign(cost: np.ndarray) -> np.ndarray:
    """Source tone i (ascending) -> target tone j (ascending), minimising cost[i, j].

    Order preserving and, when there are enough targets, strictly increasing so
    two distinct source tones never land on the same target.
    """
    n, m = cost.shape
    strict = n <= m
    dp = np.full((n, m), np.inf)
    back = np.zeros((n, m), int)
    dp[0] = cost[0]
    for i in range(1, n):
        for j in range(m):
            hi = j if strict else j + 1
            if hi == 0:
                continue
            k = int(np.argmin(dp[i - 1, :hi]))
            dp[i, j] = dp[i - 1, k] + cost[i, j]
            back[i, j] = k
    j = int(np.argmin(dp[-1]))
    out = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        out[i] = j
        j = back[i, j]
    return out


def _ramp_map(A: _A, sm: dict, R: _A, rm: dict, strict: bool = True) -> tuple[dict[int, np.ndarray] | None, dict]:
    """New RGB per source colour of one material, by relative position in its ramp.

    A source tone far outside the ref ramp's lightness (a pure white, a deep dark) stays as it is. With `strict` (the
    pairing was not asked for by the caller) so does a tone that already is a colour of the ref (within _SAME) and one
    the ramp would turn by more than _TARGET_HUE degrees.
    """
    tgt = np.array(_targets(R, rm))
    tL = R.lab[tgt, 0]
    every = np.array(sm["colours"])
    # Rare colours (specks) are not ramp tones: they follow the nearest main tone below.
    main = A.counts[every] >= max(3, RAMP_MIN_SHARE * sm["pixels"])
    src_all = every[main] if main.any() else every
    reach = (A.lab[src_all, 0] <= tL.max() + _REACH) & (A.lab[src_all, 0] >= tL.min() - _REACH)
    if not reach.any():
        return None, {"why": "its lightness lies outside the ref ramp, so it stays as it is"}
    src = src_all[reach]
    sL = A.lab[src, 0]
    s_span, t_span = max(sL.max() - sL.min(), 1e-6), max(tL.max() - tL.min(), 1e-6)
    rel = (sL - sL.min()) / s_span
    absolute = np.clip((sL - tL.min()) / t_span, 0, 1)
    k = min(1.0, s_span / t_span)  # a flat source ramp keeps its own lightness instead of being stretched
    p = k * rel + (1 - k) * absolute
    q = (tL - tL.min()) / t_span
    hue = np.hypot(*(A.lab[src, None, 1:] - R.lab[None, tgt, 1:]).transpose(2, 0, 1))  # keep hues apart too
    pick = _assign(np.abs(p[:, None] - q[None, :]) + _HUE_COST * hue)
    new = {int(c): R.rgb[tgt[j]] for c, j in zip(src, pick)}
    for c in every[~np.isin(every, src_all)]:
        near = int(np.argmin(np.abs(sL - A.lab[c, 0])))
        if abs(sL[near] - A.lab[c, 0]) <= _REACH:
            new[int(c)] = new[int(src[near])]
    if strict:
        for c in list(new):
            t = oklab(new[c][None])[0]
            ca, ct = A.chroma[c], np.hypot(t[1], t[2])
            gap = abs((A.hue[c] - np.degrees(np.arctan2(t[2], t[1])) % 360 + 180) % 360 - 180)
            if np.linalg.norm(A.lab[c] - R.lab, axis=1).min() < _SAME or (ca >= 0.05 and ct >= 0.05 and gap > _TARGET_HUE):
                del new[c]
    merged = [[_hex(A.rgb[src[i]]) for i in range(len(src)) if pick[i] == j]
              for j in set(pick.tolist()) if (pick == j).sum() > 1]
    info = {"tones_in": int(len(src_all)), "tones_out": int(len(set(pick.tolist())) + (~reach).sum()),
            "palette": [{"from": _hex(A.rgb[c]), "to": _hex(new[int(c)])} for c in every if int(c) in new
                        and (new[int(c)] != A.rgb[c]).any()]}   # only tones that change
    if merged:
        info["merged_tones"] = merged  # source has more tones than the ref ramp offers
    if not reach.all():
        info["kept_tones"] = [_hex(A.rgb[c]) for c in src_all[~reach]]
    return new, info


def _region_mask(shape, region) -> np.ndarray:
    h, w = shape
    if region is None:
        return np.ones((h, w), bool)
    if isinstance(region, np.ndarray):
        if region.shape != (h, w):
            raise ValueError("region mask must have the image's height and width")
        return region.astype(bool)
    x, y, rw, rh = (int(v) for v in region)
    if rw <= 0 or rh <= 0:
        raise ValueError("region width and height must be positive")
    m = np.zeros((h, w), bool)
    m[max(0, y):max(0, y + rh), max(0, x):max(0, x + rw)] = True
    return m


def _ramp_colours(value) -> np.ndarray:
    """A list of '#rrggbb' strings or RGB triples -> uint8 (n, 3), ordered dark to light (the caller may list light to dark)."""
    cols = []
    for c in value if isinstance(value, (list, tuple)) else [value]:
        if isinstance(c, str):
            h = c.strip().lstrip("#")
            if len(h) not in (6, 8) or any(ch not in "0123456789abcdefABCDEF" for ch in h):
                raise ValueError(f"ramps: invalid colour {c!r}; use #rrggbb")
            cols.append([int(h[k:k + 2], 16) for k in (0, 2, 4)])
        else:
            cols.append([int(v) for v in c[:3]])
    if not cols:
        raise ValueError("ramps: a target ramp needs at least one colour")
    rgb = np.array(cols, np.uint8)
    return rgb[np.argsort(oklab(rgb)[:, 0], kind="stable")]


def _explicit_map(A: _A, src: np.ndarray, target: np.ndarray) -> tuple[dict[int, np.ndarray], dict]:
    """New RGB per source colour index: tones keep their order along the target ramp (ascending lightness)."""
    src = src[np.argsort(A.lab[src, 0], kind="stable")]
    sL, tL = A.lab[src, 0], oklab(target)[:, 0]
    p = (sL - sL.min()) / max(sL.max() - sL.min(), 1e-6)
    q = (tL - tL.min()) / max(tL.max() - tL.min(), 1e-6)
    pick = _assign(np.abs(p[:, None] - q[None, :])) if len(src) > 1 else np.array([int(np.argmin(np.abs(tL - sL[0])))])
    new = {int(c): target[j] for c, j in zip(src, pick)}
    return new, {"tones_in": int(len(src)), "tones_out": int(len(set(pick.tolist()))),
                 "palette": [{"from": _hex(A.rgb[c]), "to": _hex(new[int(c)])} for c in src]}


def _explicit_sources(A: _A, key: str, ms: list[dict]) -> tuple[np.ndarray, str]:
    """Colour indices a `ramps` key stands for: a material id, or '#rrggbb' colours separated by commas."""
    mat = next((m for m in ms if m["id"] == key), None)
    if mat is not None:
        return np.array(mat["colours"]), mat["id"]
    hexes = [k.strip() for k in key.split(",") if k.strip()]
    if not hexes or not all(h.startswith("#") for h in hexes):
        raise ValueError(f"ramps: '{key}' is neither a material of the sprite (has: {', '.join(m['id'] for m in ms)}) "
                         "nor a list of '#rrggbb' source colours")
    rgb = [tuple(int(h.lstrip('#')[k:k + 2], 16) for k in (0, 2, 4)) for h in hexes]
    have = {tuple(int(v) for v in c): i for i, c in enumerate(A.rgb)}
    missing = [h for h, c in zip(hexes, rgb) if c not in have]
    if missing:
        raise ValueError(f"ramps: the sprite has no pixel of colour {', '.join(missing)}")
    return np.array([have[c] for c in rgb]), key


def match_ramps(img: np.ndarray, ref: np.ndarray | None, mapping: dict | None = None, region=None,
                ramps: dict | None = None) -> tuple[np.ndarray, dict]:
    """Recolour each material of img onto the matching ramp of ref.

    A tone goes to the ref tone at the same relative position in the ramp
    (a flat source ramp keeps its own lightness instead of being stretched).
    Distinct tones stay distinct whenever the ref ramp has enough tones;
    otherwise the report lists `merged_tones`. Alpha, pixel positions, line
    art and materials without a match are untouched. No automatic pairing turns a hue by more than
    40 degrees, and silver, white, wing and outline never take on a hue by themselves.

    mapping: {src material id: ref material id, or None to leave it alone} (this asks for the pairing).
    ramps: {source: target colours}: the source is a material id of the sprite or '#rrggbb' source colours
        (comma separated), the target a list of '#rrggbb' colours (listed light to dark; any order works,
        tones keep their order of lightness). An explicit ramp beats the pairing and may change line art
        or hue on request. `ref` may be None when only `ramps` is given.
    region: [x, y, w, h] box or bool mask limiting where pixels change.
    Nothing is written: `pixels_changed` per material (and in total) is the dry-run count.
    Returns (new image, report with one entry per source material).
    """
    if ref is None and not ramps:
        raise ValueError("give a reference image or ramps")
    A = _A(img)
    R = _A(ref) if ref is not None else None
    ms, mr = _materials(A), (_materials(R) if R is not None else [])
    pairs = _pair(ms, mr, mapping) if mr else {m["id"]: {"ref": None, "cost": None, "why": "no reference given"} for m in ms}
    where = _region_mask((A.h, A.w), region)
    out = A.img.copy()
    rid = {m["id"]: m for m in mr}
    explicit = {}
    for key, target in (ramps or {}).items():
        src, label = _explicit_sources(A, str(key), ms)
        explicit[label] = (src, _ramp_colours(target))
    report = []
    for sm in ms:
        pr = pairs[sm["id"]]
        in_region = int((np.isin(A.idx, sm["colours"]) & where).sum())
        if sm["name"] == "outline" and sm["id"] not in (mapping or {}) and sm["id"] not in explicit:
            pr = {"ref": None, "cost": None, "why": "line art is left alone; map it with "
                  f"mapping={{\"{sm['id']}\": \"<ref material>\"}} or ramps to recolour it"}
        entry = {"material": sm["id"], "pixels": sm["pixels"], "pixels_in_region": in_region, "pixels_changed": 0,
                 "ref": pr["ref"], "why": pr["why"], "cost": pr["cost"]}
        if sm["id"] in explicit:
            new, info = _explicit_map(A, *explicit[sm["id"]])
            entry.update(ref="explicit ramp", why="ramp given by the caller", cost=None)
        elif pr["ref"] is None:
            entry["status"] = "excluded" if "caller" in pr["why"] else "kept"
            report.append(entry)
            continue
        else:
            new, info = _ramp_map(A, sm, R, rid[pr["ref"]], strict=sm["id"] not in (mapping or {}))
            if new is None:
                report.append({**entry, "ref": None, "status": "kept", "why": info["why"]})
                continue
        changed = 0
        for c, rgb in new.items():
            m = (A.idx == c) & where
            changed += int((m & (out[..., :3] != rgb).any(-1)).sum())
            out[m, :3] = rgb
        entry.update(info, status="recoloured", pixels_changed=changed)
        report.append(entry)
    # explicit ramps keyed by colours that are not a whole material
    for label, (src, target) in explicit.items():
        if label in {m["id"] for m in ms}:
            continue
        new, info = _explicit_map(A, src, target)
        changed = 0
        for c, rgb in new.items():
            m = (A.idx == c) & where
            changed += int((m & (out[..., :3] != rgb).any(-1)).sum())
            out[m, :3] = rgb
        report.append({"material": label, "pixels": int(A.counts[src].sum()), "ref": "explicit ramp", "why": "ramp given by the caller",
                       "cost": None, "status": "recoloured", "pixels_changed": changed, **info})
    return out, {"materials": report, "ref_materials": [m["id"] for m in mr],
                 "pixels_changed": int(sum(e.get("pixels_changed", 0) for e in report)),
                 "region_pixels": int((where & A.opaque).sum())}


# ------------------------------------------------------------ compare

WEIGHTS = {"outline": 0.25, "palette": 0.25, "silhouette": 0.15, "cleanliness": 0.15, "tone": 0.10, "detail": 0.10}


def _score(excess: float, tol: float) -> float:
    """100 when excess <= 0, 0 when excess >= tol."""
    return float(100 * np.clip(1 - max(excess, 0.0) / tol, 0, 1))


def _palette_error(A: _A, ms: list[dict], R: _A, pairs: dict) -> tuple[float, list[dict]]:
    """Pixel-weighted OKLab distance (x100) of each tone to the nearest tone of the ref.

    Measured against the whole ref palette, so the result does not depend on how either
    image happens to be split into materials.
    """
    d = np.sqrt(((A.lab[:, None, :] - R.lab[None]) ** 2).sum(-1)).min(1) * 100 if len(A.lab) and len(R.lab) else np.zeros(len(A.lab))
    per = []
    for m in ms:
        e = float((d[m["colours"]] * A.counts[m["colours"]]).sum() / m["pixels"])
        per.append({"material": m["id"], "ref": pairs[m["id"]]["ref"], "error": _f(e, 2), "pixels": m["pixels"]})
    return float((d * A.counts).sum() / max(A.n, 1)), per


def _limit(img: np.ndarray, region) -> tuple[np.ndarray, int, int]:
    """The part of img a region (box or mask) covers, cropped to its bounding box, pixels outside a mask cleared."""
    where = _region_mask(img.shape[:2], region)
    if not where.any():
        raise ValueError("region is empty or outside the image")
    ys, xs = np.nonzero(where)
    x0, y0 = int(xs.min()), int(ys.min())
    part = np.where(where[..., None], img, 0).astype(np.uint8)[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1]
    return part, x0, y0


def _shift_boxes(node, dx: int, dy: int) -> None:
    """Move every 'box' / 'boxes' / 'bbox' ([x, y, w, h]) of a report by (dx, dy): crop -> sprite coordinates."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("box", "bbox") and isinstance(v, list) and len(v) == 4 and not isinstance(v[0], list):
                node[k] = [v[0] + dx, v[1] + dy, v[2], v[3]]
            elif k == "boxes":
                node[k] = [[b[0] + dx, b[1] + dy, b[2], b[3]] for b in v]
            else:
                _shift_boxes(v, dx, dy)
    elif isinstance(node, list):
        for v in node:
            _shift_boxes(v, dx, dy)


def compare(img: np.ndarray, ref: np.ndarray, region=None, ref_region=None) -> dict:
    """Compare a sprite with a finished reference.

    Returns score (0-100; 100 for an identical look), sub_scores (outline,
    palette, silhouette, cleanliness, tone, detail), differences ranked by
    visual importance (each with what, advice, importance 0-1, boxes and the
    measured values), both metrics blocks and the material pairing. `region` (box or mask) and
    `ref_region` limit every part of the report, the material pairing and palette error included.
    """
    if region is not None or ref_region is not None:
        # region limits everything: metrics, materials, pairing and palette error see only those pixels;
        # boxes come back in sprite coordinates.
        part, x0, y0 = _limit(img, region) if region is not None else (img, 0, 0)
        rpart = _limit(ref, ref_region)[0] if ref_region is not None else ref
        report = compare(part, rpart)
        _shift_boxes(report, x0, y0)
        report["region"] = {"x": x0, "y": y0, "w": part.shape[1], "h": part.shape[0]}
        return report
    A, R = _A(img), _A(ref)
    a, r = _metrics(A), _metrics(R)
    ms, mr = _materials(A), _materials(R)
    pairs = _pair(ms, mr, None)
    perr, per_mat = _palette_error(A, ms, R, pairs)

    d_dark = r["edge"]["dark_share"] - a["edge"]["dark_share"]
    d_single = a["single_pixel_share"] - r["single_pixel_share"]
    d_rare = a["rare_pixel_share"] - r["rare_pixel_share"]
    d_soft = (a["soft_pixels"] - r["soft_pixels"]) / max(A.n, 1)
    d_crop = (a["straight_edges"]["share"] - r["straight_edges"]["share"]) + \
        (a["straight_edges"]["cut_px"] - r["straight_edges"]["cut_px"]) / max(a["edge"]["pixels"], 1)
    d_tone = [abs(a["tone"][k] - r["tone"][k]) for k in ("p5", "p50", "p95")]
    d_chroma = abs(a["chroma"]["mean"] - r["chroma"]["mean"])
    # one-sided: smaller colour areas and more colours than the reference are rough; the opposite is fine
    d_clus = np.log2(max(r["clusters"]["median_px"], 1) / max(a["clusters"]["median_px"], 1))
    d_cols = np.log2(max(a["colours"], 1) / max(r["colours"], 1))
    sub = {
        "outline": _score(d_dark, 0.35),
        "palette": _score(perr, 6.0),
        "silhouette": _score(d_crop, 0.3),
        "cleanliness": (_score(d_single, 0.04) + _score(d_rare, 0.02) + _score(d_soft, 0.01)) / 3,
        "tone": (_score(float(np.mean(d_tone)), 0.15) + _score(d_chroma, 0.05)) / 2,
        "detail": (_score(d_clus, 2.0) + _score(d_cols, 2.0)) / 2,
    }
    sub = {k: int(round(v)) for k, v in sub.items()}
    score = int(round(sum(WEIGHTS[k] * v for k, v in sub.items())))

    diffs = []

    def add(key, weight, severity, what, advice, boxes, measured):
        if severity <= 0.03:
            return
        diffs.append({"id": key, "importance": _f(severity * weight * 4, 3), "what": what, "advice": advice,
                      "boxes": boxes, "measured": measured})

    # Outline: where the silhouette edge is not dark.
    light_edge = A.edge & (A.pixel_L >= DARK_L)
    oc = r["edge"]["outline_colours"]
    oc_hex = oc[0]["color"] if oc else "a dark tinted near-black"
    add("outline_open", WEIGHTS["outline"], 1 - sub["outline"] / 100,
        f"Only {a['edge']['dark_share']:.0%} of the silhouette edge is dark; the reference has {r['edge']['dark_share']:.0%}.",
        f"Close the outline: draw a 1 px line in {oc_hex} on the light edge pixels in the boxes "
        f"({int(light_edge.sum())} px), so the silhouette is one unbroken dark contour.",
        _boxes(light_edge, 2, 12), {"img": a["edge"]["dark_share"], "ref": r["edge"]["dark_share"]})

    # Silhouette: art cut off by the canvas or a ruler-straight edge.
    cut = [s for s in a["straight_edges"]["runs"] if s["cut"]]
    flat = [s for s in a["straight_edges"]["runs"] if not s["cut"]]
    ref_runs = r["straight_edges"]["share"]
    if cut:
        add("cropped_edge", WEIGHTS["silhouette"], 1 - sub["silhouette"] / 100,
            f"{sum(s['length'] for s in cut)} px of the silhouette run in long straight lines "
            f"({', '.join(sorted({s['side'] for s in cut}))}): the art is cut off by a rectangle.",
            "Redraw those sides as a natural, outlined silhouette (rounded, irregular, with a dark 1 px edge) "
            "instead of a straight cut; extend the canvas first if the art runs to its border.",
            [s["box"] for s in cut], {"img": a["straight_edges"]["share"], "ref": ref_runs})
    if flat and a["straight_edges"]["share"] > ref_runs + 0.03:
        add("flat_edge", WEIGHTS["silhouette"] * 0.6, min(1.0, (a["straight_edges"]["share"] - ref_runs) / 0.3),
            "Long ruler-straight silhouette edges the reference does not have.",
            "Break these edges up: vary the run lengths and add a few bumps so the contour reads as hand drawn.",
            [s["box"] for s in flat], {"img": a["straight_edges"]["share"], "ref": ref_runs})

    # Cleanliness: specks, rare colours, soft pixels.
    _, sizes = A.clusters
    specks = A.opaque & (sizes == 1)
    add("specks", WEIGHTS["cleanliness"], 1 - _score(d_single, 0.04) / 100,
        f"{a['single_pixel_share']:.1%} of the pixels are single-pixel specks; the reference has {r['single_pixel_share']:.1%}.",
        "Remove specks: give each single pixel the colour of its neighbours, unless it is an eye, a shine or a deliberate sparkle.",
        _boxes(specks, 1), {"img": a["single_pixel_share"], "ref": r["single_pixel_share"]})
    rare = np.isin(A.idx, np.nonzero(A.counts < max(4, 0.0005 * A.n))[0]) & A.opaque
    add("rare_colours", WEIGHTS["cleanliness"] * 0.7, 1 - _score(d_rare, 0.02) / 100,
        f"{a['rare_colours']} colours are used by only a handful of pixels each ({a['rare_pixel_share']:.1%} of the art).",
        "Fold these one-off colours into the nearest ramp tone, or repeat them where they belong so they become part of the ramp.",
        _boxes(rare, 3), {"img": a["rare_pixel_share"], "ref": r["rare_pixel_share"]})
    alpha = A.img[..., 3]
    soft = (alpha > 0) & (alpha < 255)
    add("soft_pixels", WEIGHTS["cleanliness"] * 0.7, 1 - _score(d_soft, 0.01) / 100,
        f"{a['soft_pixels']} pixels are semi-transparent.",
        "Make every pixel fully opaque or fully clear: pixel art has no soft edges.", _boxes(soft, 2),
        {"img": a["soft_pixels"], "ref": r["soft_pixels"]})

    # Palette: material by material.
    for e in per_mat:
        if e["error"] < 5:
            continue
        m = next(x for x in ms if x["id"] == e["material"])
        if e["ref"] is None:
            adv = (f"Material '{m['id']}' has no counterpart in the reference. Decide: repaint it in a reference ramp "
                   f"(match_to_reference with mapping {{\"{m['id']}\": \"<ref material>\"}}) or leave it.")
            what = f"Material '{m['id']}' ({m['pixels'] / A.n:.0%} of the art) is unlike anything in the reference."
        else:
            adv = (f"Recolour '{m['id']}' onto the reference ramp '{e['ref']}': run match_to_reference "
                   f"(it keeps tone order, outlines and shapes), then check the highlights.")
            what = f"Material '{m['id']}' differs from the reference ramp '{e['ref']}' by about {e['error']:.0f} (OKLab x100)."
        add(f"palette_{m['id']}", WEIGHTS["palette"] * m["pixels"] / A.n * 2, min(1.0, e["error"] / 12), what, adv,
            [m["bbox"]], {"error": e["error"], "ref_material": e["ref"], "share": _f(m["pixels"] / A.n)})

    # Tone.
    if max(d_tone) > 0.04:
        lo, hi = a["tone"]["p5"] - r["tone"]["p5"], a["tone"]["p95"] - r["tone"]["p95"]
        bits = []
        if lo > 0.04:
            bits.append("the darks are too light: add deeper shadow tones")
        elif lo < -0.04:
            bits.append("the darks are darker than the reference")
        if hi < -0.04:
            bits.append("the highlights are too dull: add a bright, warm highlight tone")
        elif hi > 0.04:
            bits.append("the highlights are brighter than the reference")
        add("tone_range", WEIGHTS["tone"], min(1.0, max(d_tone) / 0.15),
            f"Tonal range differs (OKLab L p5/p50/p95 {a['tone']['p5']:.2f}/{a['tone']['p50']:.2f}/{a['tone']['p95']:.2f} "
            f"vs {r['tone']['p5']:.2f}/{r['tone']['p50']:.2f}/{r['tone']['p95']:.2f}).",
            "; ".join(bits).capitalize() + "." if bits else "Shift the overall lightness toward the reference.",
            [[0, 0, A.w, A.h]], {"img": a["tone"], "ref": r["tone"]})
    if d_chroma > 0.02:
        more = a["chroma"]["mean"] > r["chroma"]["mean"]
        add("saturation", WEIGHTS["tone"] * 0.7, min(1.0, d_chroma / 0.05),
            f"Colours are {'more' if more else 'less'} saturated than the reference.",
            f"{'Desaturate the mids a little' if more else 'Raise saturation in the mids, keep shadows and highlights calmer'}.",
            [[0, 0, A.w, A.h]], {"img": a["chroma"]["mean"], "ref": r["chroma"]["mean"]})

    # Detail.
    if a["clusters"]["median_px"] < r["clusters"]["median_px"] and d_clus > 0.5:
        add("noisy_clusters", WEIGHTS["detail"], min(1.0, d_clus / 2),
            f"Colour areas are small and busy (typical area {a['clusters']['median_px']:.0f} px vs {r['clusters']['median_px']:.0f} px).",
            "Merge tiny colour patches into broad calm bands; keep fewer, clearer shapes (coins, facets) instead of texture noise.",
            [[0, 0, A.w, A.h]], {"img": a["clusters"], "ref": r["clusters"]})
    if a["colours"] > r["colours"] * 1.5:
        add("too_many_colours", WEIGHTS["detail"] * 0.7, min(1.0, d_cols / 2),
            f"{a['colours']} colours against {r['colours']} in the reference.",
            "Reduce to one consistent ramp per material (3-6 tones each).", [[0, 0, A.w, A.h]],
            {"img": a["colours"], "ref": r["colours"]})

    diffs.sort(key=lambda d: -d["importance"])
    return {
        "score": score, "sub_scores": sub, "weights": WEIGHTS, "differences": diffs,
        "metrics": {"img": a, "ref": r},
        "materials": {"pairing": [{"material": k, **v} for k, v in pairs.items()], "palette_error": per_mat},
    }


# ------------------------------------------------------------ side-by-side picture

def side_by_side(img: np.ndarray, ref: np.ndarray, boxes: list[tuple[int, list[int]]] | None = None,
                 width: int = 1600) -> Image.Image:
    """Both sprites at the same integer zoom on a neutral ground; `boxes` are (label, [x, y, w, h])
    pairs outlined and numbered on the left one."""
    gap = 8
    h = max(img.shape[0], ref.shape[0])
    zoom = max(1, min(10, (width - gap * 4) // (img.shape[1] + ref.shape[1]), 900 // h))
    canvas = Image.new("RGBA", (img.shape[1] * zoom + ref.shape[1] * zoom + gap * 3, h * zoom + gap * 2), (72, 72, 82, 255))
    x = gap
    for k, a in enumerate((img, ref)):
        im = Image.fromarray(np.asarray(a, np.uint8), "RGBA").resize((a.shape[1] * zoom, a.shape[0] * zoom), Image.NEAREST)
        canvas.alpha_composite(im, (x, gap))
        if k == 0 and boxes:
            d = ImageDraw.Draw(canvas)
            for n, (bx, by, bw, bh) in boxes:
                d.rectangle([x + bx * zoom - 1, gap + by * zoom - 1, x + (bx + bw) * zoom, gap + (by + bh) * zoom],
                            outline=(255, 40, 120, 255))
                d.text((x + bx * zoom + 2, gap + by * zoom + 1), str(n), fill=(255, 255, 255, 255))
        x += a.shape[1] * zoom + gap
    return canvas
