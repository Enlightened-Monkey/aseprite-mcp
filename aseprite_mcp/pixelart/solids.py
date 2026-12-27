"""Round solids (cylinder, frustum, cup, disc, sphere) seen through a Camera, drawn like a sculpture: shape first, detail on the faces later.

Every pixel is a ray (orthographic, along Camera.toward_viewer). A solid is a list of surface pieces
(planes and quadrics); the outline of each face comes from clean pixel lines (see regions), and the
rays give the depth, the face and the face coordinates, so hidden parts are hidden by depth, also
between solids. Tones are flat per face; curved faces get a few clean bands that run along the axis.
Solids stand upright (axis Z): one lying on its side does not come out clean and is refused.

World axes as in camera.py: X recedes right, Y recedes left, Z up. Face coordinates (u, v): on a round
side u is the arc length from the left silhouette and v the height; on top faces u = local x, v = local y
(from the centre).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .camera import Camera
from .color import hex_to_rgb, shade
from . import lines
from .lint import find_l_corners

EPS = 1e-6
NEG = -1e30
KINDS = ("cylinder", "frustum", "cup", "disc", "sphere")
DEFAULT_COLORS = ["#B08A5A", "#8A94A8", "#6E9A5A", "#B0604A", "#5A7AB0", "#B0A04A"]


def basis(cam: Camera):
    """Screen right, screen up and toward-the-viewer as world unit vectors."""
    t, e = math.radians(cam.yaw), math.radians(cam.elevation)
    return (np.array([math.cos(t), -math.sin(t), 0.]),
            np.array([math.sin(t) * math.sin(e), math.cos(t) * math.sin(e), math.cos(e)]),
            np.array(cam.toward_viewer()))


_NICE = [1, 4 / 3, 3 / 2, 5 / 3] + [k / 2 for k in range(4, 81)]   # px across per px of rise (or its inverse): the ones that raster cleanly


def _nice_slope(s: float) -> float:
    """Slope (rise per px across) near s whose edge steps recur evenly: a whole or half number of px across per px of rise, or 4/3, 3/2,
    5/3 when steeper than 1:2 (measured: a ray-sampled line of any other slope shows a lone longer or shorter step, which reads as a jaggy)."""
    n = 1 / s if s < 1 else s
    if n > 40:
        return s
    v = min(_NICE, key=lambda c: abs(c / n - 1))
    return 1 / v if s < 1 else v


def nice_camera(cam: Camera) -> Camera:
    """The camera the pictures are drawn with: its two receding slopes moved (by a few percent) to the nearest even ones.
    Idempotent; a camera with an edge seen end-on or with slopes that cannot be nudged is kept."""
    a, b = cam.slopes
    if math.isinf(a) or math.isinf(b) or a <= 0 or b <= 0:
        return cam
    na, nb = _nice_slope(a), _nice_slope(b)
    if abs(na - a) < 1e-9 and abs(nb - b) < 1e-9:
        return cam
    try:
        return Camera.from_slopes(na, nb)
    except ValueError:
        return cam


# ------------------------------------------------------------------ surface pieces

class Piece:
    """One surface patch. plane: n.q = k; quad: sum(A q^2 + B q) + C = 0."""

    def __init__(self, face, kind, ramp, ok=None, **p):
        self.face, self.kind, self.ramp, self.ok, self.p = face, kind, ramp, ok or (lambda q: True), p
        self.clamp = None   # q -> the nearest point of the patch: a plane continued past its edge takes the depth of the edge

    def cast(self, q0, dl):
        """(c, q): the depth along the ray where this piece, continued beyond its edges, is hit from the viewer, NEG where it is not.
        Only the pixels a region already assigned to the piece are looked up (see trace)."""
        p = self.p
        if self.kind == "plane":
            nd = float(np.dot(p["n"], dl))
            if nd <= 1e-9:
                return np.full(q0.shape[:2], NEG), None
            c = (p["k"] - q0 @ p["n"]) / nd
            q = q0 + c[..., None] * dl
            if self.clamp is not None:
                q = self.clamp(q)
                c = np.where(c > NEG / 2, np.einsum("...i,...i->...", q - q0, np.broadcast_to(dl, q.shape)), NEG)
            return c, q
        A, B, C = p["A"], p["B"], p["C"]
        a = float(np.dot(A, dl * dl))
        b = 2 * (q0 * A) @ dl + float(np.dot(B, dl))
        cc = ((q0 * q0) @ A) + q0 @ B + C
        if abs(a) < 1e-9:
            with np.errstate(all="ignore"):
                cands = [-cc / b]
        else:
            s = np.sqrt(np.maximum(b * b - 4 * a * cc, 0))   # a ray that just misses takes the nearest point of the patch
            cands = [(-b + s) / (2 * a), (-b - s) / (2 * a)]
        best, loose = np.full(q0.shape[:2], NEG), np.full(q0.shape[:2], NEG)
        zr, miss = p.get("zr"), np.full(q0.shape[:2], np.inf)
        for c in cands:
            c = np.nan_to_num(c, nan=NEG, posinf=NEG, neginf=NEG)
            fin = c > NEG / 2
            best = np.where(fin & self.ok(q0 + c[..., None] * dl) & (c > best), c, best)
            z = q0[..., 2] + c * dl[2]
            d = np.abs(z - np.clip(z, *zr)) if zr else 0.0   # how far the root lies from the patch along its axis
            take = fin & ((d < miss - 1e-9) | ((d <= miss + 1e-9) & (c > loose)))
            loose, miss = np.where(take, c, loose), np.where(take, d, miss)
        # prefer the root on the patch (the far wall inside a cup, the right nappe of a cone); a ray that misses it takes the root
        # nearest the patch (the larger one when no range is known), not the one above a cup's rim
        c = np.where(best > NEG / 2, best, loose)
        return c, q0 + np.where(c > NEG / 2, c, 0)[..., None] * dl

    def normal(self, q):
        p = self.p
        if self.kind == "plane":
            return np.broadcast_to(p["n"], q.shape)
        n = 2 * q * p["A"] + p["B"]
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        return -n if p.get("flip") else n


def _radial(lo, hi):
    """q -> q moved along the plane to the nearest radius in [lo, hi] around the z axis."""
    def clamp(q):
        rho = np.maximum(np.hypot(q[..., 0], q[..., 1]), 1e-12)
        k = np.clip(rho, lo, hi) / rho
        return np.concatenate([q[..., :2] * k[..., None], q[..., 2:]], -1)
    return clamp


class Solid:
    def __init__(self, spec: dict, index: int, cam: Camera):
        if not isinstance(spec, dict):
            raise ValueError(f"solid {index} must be a JSON object")
        self.kind = str(spec.get("kind", "")).lower()
        if self.kind not in KINDS:
            raise ValueError(f"solid {index}: kind '{self.kind}' is not available; the kinds are {', '.join(KINDS)}. "
                             "Boxes and chests: draw_perspective_guides, draw along the guides (draw_iso_box / draw_oblique_box), then check_perspective")
        self.name = str(spec.get("name") or f"{self.kind}{index + 1}")
        self.cam, self.index = cam, index
        self.pos = np.array([float(v) for v in spec.get("pos", [0, 0, 0])])
        if str(spec.get("axis", "z")).lower() != "z":
            raise ValueError(f"solid '{self.name}': solids stand upright; one lying on its side does not come out clean, so axis is not available")
        self.spec = dict(spec)
        self.base = hex_to_rgb(spec.get("color") or DEFAULT_COLORS[index % len(DEFAULT_COLORS)])
        self.snap = spec.get("snap", True)
        self.flat, self.curved, self.pieces = {}, {}, []
        self.names: list[str] = []
        self.parity = 0.0   # fractional screen position its centre should have (round things with an odd diameter)
        (self._build_sphere if self.kind == "sphere" else self._build_cyl)(spec)
        bad = [f for f in (spec.get("colors") or {}) if f not in self.names]
        if bad:
            raise ValueError(f"solid '{self.name}': colors has no face '{bad[0]}'; the faces of a {self.kind} are {', '.join(self.names)}")

    # ---- helpers
    def _ramp(self, color=None):
        base = hex_to_rgb(color) if isinstance(color, str) else (color or self.base)
        return [shade(base, "shadow", 2), shade(base, "shadow", 1), base, shade(base, "highlight", 1), shade(base, "highlight", 2)]

    def _color_for(self, face, default):
        c = (self.spec.get("colors") or {}).get(face)
        return self._ramp(c) if c else default

    def _add(self, face, kind, ramp, ok=None, **p):
        self.pieces.append(Piece(face, kind, self._color_for(face, ramp), ok, **p))
        if face not in self.names:
            self.names.append(face)

    def _flat(self, name, O, U, V, ext, ramp, n, k):
        """A planar face: q = O + u U + v V, extent (u0, u1, v0, v1); the plane is n.q = k."""
        self.flat[name] = (np.array(O, float), np.array(U, float), np.array(V, float), ext)
        self._add(name, "plane", ramp, n=np.array(n, float), k=float(k))

    # ---- builders
    def _build_cyl(self, spec):
        k = self.kind
        if k == "disc":
            R0 = R1 = float(spec.get("radius", 0) or 0)
            h = float(spec.get("thickness", 0) or 0)
        else:
            R0 = float(spec.get("radius", 0) or 0)
            R1 = float(spec.get("radius_top", R0) or 0) if k in ("frustum", "cup") else R0
            h = float(spec.get("height", 0) or 0)
        if R0 <= 0 or h <= 0 or R1 < 0:
            raise ValueError(f"solid '{self.name}': needs radius > 0 and {'thickness' if k == 'disc' else 'height'} > 0")
        if self.snap:
            R0, R1 = round(2 * R0) / 2, round(2 * R1) / 2
            e = math.radians(self.cam.elevation)
            h = max(1, round(h * math.cos(e))) / math.cos(e) if math.cos(e) > 1e-6 else h
            R0 = max(R0, 0.5)
        self.parity = 0.5 if round(2 * R0) % 2 else 0.0
        self.dims = (R0, R1, h)
        wall = float(spec.get("wall", 0) or 0) if k == "cup" else 0.0
        if k == "cup" and wall <= 0:
            raise ValueError(f"solid '{self.name}': a cup needs wall > 0 (the thickness of its rim and side, e.g. 1.5)")
        r = self._ramp()
        s = (R1 - R0) / h
        A, B, C = np.array([1, 1, -s * s]), np.array([0, 0, -2 * R0 * s]), -R0 * R0
        self._add("side", "quad", r, lambda q: (q[..., 2] >= -1e-6) & (q[..., 2] <= h + 1e-6), A=A, B=B, C=C, zr=(0.0, h))
        self._flat("top", (0, 0, h), (1, 0, 0), (0, 1, 0), (-R1, R1, -R1, R1), r, (0, 0, 1), h)
        self.pieces[-1].clamp = _radial(0 if wall <= 0 else max(R1 - wall, 0), R1)
        self._flat("bottom", (0, 0, 0), (1, 0, 0), (0, 1, 0), (-R0, R0, -R0, R0), r, (0, 0, -1), 0)
        self.pieces[-1].clamp = _radial(0, R0)
        if wall > 0:
            Ri0, Ri1 = max(R0 - wall, 0.2), max(R1 - wall, 0.2)
            floor = max(wall, 1.0)
            si = (Ri1 - Ri0) / h
            self._add("inner", "quad", r, lambda q: (q[..., 2] >= floor - 1e-6) & (q[..., 2] <= h + 1e-6),
                      A=np.array([1, 1, -si * si]), B=np.array([0, 0, -2 * Ri0 * si]), C=-Ri0 * Ri0, flip=True, zr=(floor, h))
            self._flat("floor", (0, 0, floor), (1, 0, 0), (0, 1, 0), (-Ri0, Ri0, -Ri0, Ri0), r, (0, 0, 1), floor)
            self.pieces[-1].clamp = _radial(0, Ri0 + si * floor)
        self._round_side(R0, R1, h)

    def _round_side(self, R0, R1, h):
        # theta of the point facing the viewer, and the direction in which theta runs to the screen right
        r_, u_, d_ = basis(self.cam)
        th0 = math.atan2(d_[1], d_[0])
        sgn = 1.0 if (-math.sin(th0) * r_[0] + math.cos(th0) * r_[1]) > 0 else -1.0
        s = (R1 - R0) / h

        def pt(u, v):
            th = th0 + sgn * (np.asarray(u) / R0 - math.pi / 2)
            rad = R0 + s * np.asarray(v)
            q = np.zeros(np.broadcast(u, v).shape + (3,))
            q[..., 0], q[..., 1], q[..., 2] = rad * np.cos(th), rad * np.sin(th), v
            return q

        def uv(q):
            dlt = (sgn * (np.arctan2(q[..., 1], q[..., 0]) - th0) + math.pi) % (2 * math.pi) - math.pi
            return R0 * (dlt + math.pi / 2), q[..., 2]
        self.curved["side"] = (pt, uv, (0, math.pi * R0, 0, h))

    def _build_sphere(self, spec):
        R = float(spec.get("radius", 0) or 0)
        if R <= 0:
            raise ValueError(f"solid '{self.name}': needs radius > 0")
        R = max(0.5, round(2 * R) / 2) if self.snap else R
        self.parity = 0.5 if round(2 * R) % 2 else 0.0
        self.dims = (R,)
        self._add("surface", "quad", self._ramp(), A=np.ones(3), B=np.zeros(3), C=-R * R)

    # ---- geometry in the world
    def hull_points(self):
        """World points whose screen positions bound the solid."""
        r, u, _ = basis(self.cam)
        if self.kind == "sphere":
            R = self.dims[0]
            return [self.pos + s * R * v for v in (r, u) for s in (1, -1)]
        R0, R1, h = self.dims
        loc = [(R * math.cos(t), R * math.sin(t), z) for R, z in ((R0, 0), (R1, h)) for t in np.linspace(0, 2 * math.pi, 24)]
        return [self.pos + np.array(p) for p in loc]

    def place(self, origin):
        """Nudge the position (sideways on the screen, never in depth) so the anchor sits on the pixel grid."""
        r, u, _ = basis(self.cam)
        sx, sy = origin[0] + self.pos @ r, origin[1] - self.pos @ u
        f = self.parity
        tx, ty = round(sx - f) + f, round(sy - f) + f
        self.pos_used = self.pos + (tx - sx) * r - (ty - sy) * u
        self.anchor = (tx, ty)

    # ---- faces
    def extent(self, face):
        if face in self.flat:
            return self.flat[face][3]
        if face in self.curved:
            return self.curved[face][2]
        raise ValueError(f"solid '{self.name}' ({self.kind}) has no face '{face}' with coordinates; faces: {', '.join(sorted(self.flat) + sorted(self.curved))}")

    def point(self, face, u, v):
        """Local point of face coordinates (u, v)."""
        self.extent(face)
        u, v = np.asarray(u, float), np.asarray(v, float)
        if face in self.flat:
            O, U, V, _ = self.flat[face]
            return O + u[..., None] * U + v[..., None] * V
        return self.curved[face][0](u, v)

    def uv(self, face, q):
        if face in self.flat:
            O, U, V, _ = self.flat[face]
            return (q - O) @ U, (q - O) @ V
        return self.curved[face][1](q)

    def to_screen(self, q, origin):
        r, u, _ = basis(self.cam)
        p = self.pos_used + q
        return origin[0] + p @ r, origin[1] - p @ u

    def to_json(self):
        out = dict(self.spec)
        out.update(kind=self.kind, name=self.name, pos=[float(v) for v in self.pos], snap=False)   # already snapped; unrounded, so the same picture comes back
        out["radius"] = self.dims[0]
        if self.kind in ("frustum", "cup"):
            out["radius_top"] = self.dims[1]
        if self.kind == "disc":
            out["thickness"] = self.dims[2]
        elif self.kind != "sphere":
            out["height"] = self.dims[2]
        return out


# ------------------------------------------------------------------ regions: faces drawn from clean lines, then filled

def _mask(pix_sets, shape):
    """bool mask of the pixels enclosed by the union of 1-px lines (the lines included)."""
    pts = [p for ps in pix_sets for p in ps]
    H, W = shape
    x0, x1 = min(p[0] for p in pts) - 1, max(p[0] for p in pts) + 1
    y0, y1 = min(p[1] for p in pts) - 1, max(p[1] for p in pts) + 1
    b = np.zeros((y1 - y0 + 1, x1 - x0 + 1), bool)
    for x, y in pts:
        b[y - y0, x - x0] = True
    m = lines.fill(b)
    out = np.zeros(shape, bool)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y1 + 1, H), min(x1 + 1, W)
    if ye > ys and xe > xs:
        out[ys:ye, xs:xe] = m[ys - y0:ye - y0, xs - x0:xe - x0]
    return out


def _ellipse_at(cx, cy, w, h):
    """Outline pixels of a level ellipse of w x h px whose centre sits at the screen point (cx, cy)."""
    x0, y0 = int(math.floor(cx - w / 2 + 0.5)), int(math.floor(cy - h / 2 + 0.5))
    return [(x + x0, y + y0) for x, y in lines.ellipse(w, h, fillable=True)]


def regions(s: "Solid", origin, shape):
    """{piece index: bool mask}: the visible faces as regions between clean lines."""
    sc = lambda *q: tuple(float(v[()]) for v in s.to_screen(np.array(q, float), origin))
    pidx = lambda face: [i for i, p in enumerate(s.pieces) if p.face == face]
    out: dict[int, np.ndarray] = {}

    def put(face, m):
        for i in pidx(face):
            for j in out:
                if j != i:
                    out[j] = out[j] & ~m
            out[i] = out.get(i, np.zeros(shape, bool)) | m

    if s.kind != "sphere":
        return _round_regions(s, sc, shape, put, out)
    d = int(round(2 * s.dims[0]))
    cx, cy = sc(0, 0, 0)
    put("surface", _mask([_ellipse_at(cx, cy, d, d)], shape))
    return out


def _round_regions(s, sc, shape, put, out):
    R0, R1, h = s.dims
    flat = s.ask_flat   # the camera asked for, not the evened one: a circle w wide is round(w * flat) high
    wall = float(s.spec.get("wall", 0) or 0) if s.kind == "cup" else 0.0
    par = max(1, int(round(2 * R0))) % 2   # every ellipse of the solid has the parity of the base one (it sets the centre, see Solid.parity), so one centre line mirrors them all

    def wide(R):
        w = max(1, int(round(2 * R)))
        return w + (1 if 2 * R > w or w == 1 else -1) if (w - par) % 2 else w

    ell = lambda R, z: _ellipse_at(*sc(0, 0, z), *(lambda w: (w, max(1, int(round(w * flat)))))(wide(R)))
    top, bot = ell(R1, h), ell(R0, 0)

    def box(E):
        xs, ys = [p[0] for p in E], [p[1] for p in E]
        return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (max(xs) - min(xs)) / 2   # centre x, centre y, half width

    (cxt, cyt, at), (cxb, cyb, ab) = box(top), box(bot)
    # The straight wall touches both ellipses where their normal is turned up by this angle (a circle seen from above: external tangent).
    sin_t = (at - ab) / ((cyb - cyt) / flat) if cyb > cyt and flat > 0 else 0.0   # flat 0: seen from the side, the wall touches at the extremes
    sin_t = sin_t if abs(sin_t) < 1 else 0.0
    cos_t = math.sqrt(1 - sin_t * sin_t)
    def near(E, cx, cy, a):   # outline pixels of the right half within 1.5 px of where the wall touches, nearest first
        tx, ty = cx + a * cos_t, cy + a * flat * sin_t
        c = sorted(((p[0] - tx) ** 2 + (p[1] - ty) ** 2, p) for p in E if p[0] >= cx)
        return [(d, p) for d, p in c if d <= 2.25] or c[:1]

    def lone(path):   # True when one run of an edge breaks its rhythm (a long-rhythm line is only clean with a whole ratio between its ends)
        xs, ys = [p[0] for p in path], [p[1] for p in path]
        v = ys if max(xs) - min(xs) >= max(ys) - min(ys) else xs
        runs = [len(list(g)) for _, g in itertools.groupby(v)][1:-1]
        return len(set(runs)) > 1 and sorted(runs).count(sorted(set(runs))[0]) < 2 and sorted(runs).count(sorted(set(runs))[-1]) < 2

    best = min(((dt + db + 4 * lone(lines.edge(pt, pb, True)), pt, pb) for dt, pt in near(top, cxt, cyt, at) for db, pb in near(bot, cxb, cyb, ab)),
               key=lambda t: t[0])
    right = lines.edge(best[1], best[2], True)
    edges = [[(int(2 * cxt) - x, y) for x, y in right], right]   # the left wall is the mirror image: edge() only reverses on a tie
    sil = _mask([top, bot] + edges, shape)
    topface = _mask([top], shape)
    put("side", sil & ~topface)
    if wall <= 0:
        put("top", topface)
        return out
    Ri1, Ri0 = max(R1 - wall, 0.5), max(R0 - wall, 0.5)
    floor = max(wall, 1.0)
    # the rim ring is what lies outside the inner ellipse's line: that line belongs to the inner wall, so the ring is as wide as the wall
    wo, wi = wide(R1), wide(Ri1)
    ho, hi = max(1, int(round(wo * flat))), max(1, int(round(wi * flat)))
    hi = max(1, ho - max(2, 2 * int(round((ho - hi) / 2))))   # at least 1 px of ring front and back, with the parity of the outer one
    rim = _ellipse_at(*sc(0, 0, h), wi, hi)
    rim_in = _mask([rim], shape)
    flo = ell(Ri0, floor)
    floor_m = _mask([flo], shape) & rim_in
    put("top", topface & ~rim_in)
    put("floor", floor_m & rim_in)
    put("inner", rim_in & ~floor_m)
    return out


# ------------------------------------------------------------------ rendering

def parse_solids(specs, cam: Camera) -> list[Solid]:
    if isinstance(specs, dict):
        specs = [specs]
    if not isinstance(specs, list) or not specs:
        raise ValueError("solids must be a non-empty JSON list of objects")
    ask, cam = cam, nice_camera(cam)
    seen: dict = {}
    for s in specs:   # unnamed solids are called by their kind: cup, then cup2 ...
        if isinstance(s, dict) and not s.get("name"):
            k = str(s.get("kind", "solid")).lower()
            seen[k] = seen.get(k, 0) + 1
            s["name"] = k if seen[k] == 1 else f"{k}{seen[k]}"
    out = []
    for i, s in enumerate(specs):
        try:
            out.append(Solid(s, i, cam))
            out[-1].ask_flat = ask.flat
        except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as e:
            raise ValueError(f"solid {i} has a missing or badly shaped field ({type(e).__name__}: {e})") from None
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError("solid names must be unique: " + ", ".join(names))
    _touch_stacks(out)
    return out


def _touch_stacks(solids):
    """Round solids that rest on each other. Heights are drawn as whole px (thickness 2 at 30 degrees: 2.5 world px, not 2), so a
    coin placed `thickness` above another would overlap or leave a gap of a fraction of a px. A disc or cylinder of the same radius
    on the same spot (within 0.5) whose z was asked within 1 px of the top of the one below is moved onto its drawn top (not when it
    has snap false, as in the JSON block_out returns: its z is already there); a gap or an
    inset of more than 1 px is left alone. Whatever rests on another round solid within 1 px of its top (same spot or not, a lid on
    a cup) is listed in `rests_on`: where their depths differ by under 1 px the upper one is drawn (see trace)."""
    rd = ("disc", "cylinder", "frustum", "cup")
    cand = sorted((s for s in solids if s.kind in rd), key=lambda s: s.pos[2])
    asked = {id(s): s.pos.copy() for s in cand}   # compare with what was asked, not with a neighbour already moved
    for s in solids:
        s.rests_on = []
    for i, s in enumerate(cand):
        near = None   # (distance from the asked height, the coin s is lifted onto)
        for p in cand[i - 1::-1] if i else ():
            req = float(p.spec.get("thickness" if p.kind == "disc" else "height") or 0)
            gap = asked[id(s)][2] - asked[id(p)][2] - req
            dist = float(np.hypot(*(asked[id(p)][:2] - asked[id(s)][:2])))
            if abs(gap) > 1 or dist >= p.dims[0] + s.dims[0]:
                continue
            s.rests_on.append(solids.index(p))
            if s.snap and s.kind in ("disc", "cylinder") and p.kind in ("disc", "cylinder") and abs(p.dims[0] - s.dims[0]) < 1e-9 and dist < 0.5:
                if near is None or abs(gap) < near[0]:
                    near = (abs(gap), p)
        if near:
            s.pos = s.pos.copy()
            s.pos[2] = near[1].pos[2] + near[1].dims[2]


def auto_origin(solids, shape, margin=2):
    """Integer screen position of the world origin that centres the solids in the canvas."""
    r, u, _ = basis(solids[0].cam)
    pts = [p for s in solids for p in s.hull_points()]
    xs, ys = [float(p @ r) for p in pts], [float(-(p @ u)) for p in pts]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    if w + 2 * margin > shape[1] or h + 2 * margin > shape[0]:
        raise ValueError(f"the solids need about {math.ceil(w) + 2 * margin}x{math.ceil(h) + 2 * margin} px, the canvas is {shape[1]}x{shape[0]}")
    return (round(shape[1] / 2 - (min(xs) + max(xs)) / 2), round(shape[0] / 2 - (min(ys) + max(ys)) / 2))


LIGHTS = {"top-left": (-0.5, 0.7, 0.5), "top-right": (0.5, 0.7, 0.5), "top": (0.0, 0.8, 0.6), "left": (-0.8, 0.3, 0.5), "right": (0.8, 0.3, 0.5)}


def trace(cam, solids, shape, origin):
    """Per pixel: nearest solid (-1 none), global face id (-1 none), depth (NEG none), plus each solid's hit points."""
    H, W = shape
    cam = solids[0].cam
    r, u, d = basis(cam)
    sx, sy = np.arange(W) + 0.5 - origin[0], np.arange(H) + 0.5 - origin[1]
    P0 = sx[None, :, None] * r - sy[:, None, None] * u
    depth = np.full(shape, NEG)
    owner = np.full(shape, -1)
    piece = np.full(shape, -1)
    hits = []
    for si, s in enumerate(solids):
        q0, dl = P0 - s.pos_used, d
        best, bp, bq = np.full(shape, NEG), np.full(shape, -1), np.zeros(shape + (3,))
        regs = regions(s, origin, shape)
        dr = [float(p @ d) for p in s.hull_points()]
        dr = (min(dr) - 1e-6, max(dr) + 1e-6)
        for pi, p in enumerate(s.pieces):
            if pi not in regs:
                continue
            c, q = p.cast(q0, dl)
            c = np.where(regs[pi] & (c > NEG / 2), np.clip(c, *dr), NEG)   # a ray that just misses its patch took the nearest root: keep that depth inside the solid's own range
            # depth in world: ray parameter equals world depth because |d| = 1
            better = c > best + 1e-7
            best = np.where(better, c, best)
            bp = np.where(better, pi, bp)
            if q is not None:
                bq = np.where(better[..., None], q, bq)
        wd = best   # the ray starts on the plane through the world origin, so the parameter already is the world depth
        # a solid resting on another wins its shared border: the lower one's top plane, continued past its edge, must not show through
        up = np.isin(owner, getattr(s, "rests_on", ()))
        down = np.array([si in getattr(solids[o], "rests_on", ()) if o >= 0 else False for o in range(len(solids))])[np.maximum(owner, 0)] & (owner >= 0)
        win = (best > NEG / 2) & (wd + np.where(up, 1.0, 0.0) - np.where(down, 1.0, 0.0) > depth + 1e-7)
        depth = np.where(win, wd, depth)
        owner = np.where(win, si, owner)
        piece = np.where(win, bp, piece)
        hits.append(bq)
    return owner, piece, depth, hits


def _despeckle(idx, region):
    """One pass: a pixel whose tone differs from at least 3 of its 4 neighbours (all equal) takes theirs."""
    p = np.pad(idx, 1, constant_values=-9)
    nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    same = (nb[0] == nb[1]) & (nb[1] == nb[2]) & (nb[2] == nb[3]) & (nb[0] >= 0)
    fix = region & same & (nb[0] != idx)
    return np.where(fix, nb[0], idx)


def render(cam, solids, shape, origin, light="top-left", outline=False, outline_color=None, bands=5):
    """RGBA picture per solid (visible pixels only, outline pixels on the nearer solid's picture) and the maps."""
    cam = solids[0].cam   # the camera parse_solids drew them with (see nice_camera)
    for s in solids:
        s.place(origin)
    owner, piece, depth, hits = trace(cam, solids, shape, origin)
    r, u, d = basis(cam)
    la, lb, lc = LIGHTS.get(light) or _bad_light(light)
    lw = la * r + lb * u + lc * d
    lw /= np.linalg.norm(lw)
    H, W = shape
    face_id = np.full(shape, -1)
    faces = []   # (solid index, face name)
    tone = np.full(shape, -1)
    for si, s in enumerate(solids):
        base = len(faces)
        faces += [(si, n) for n in s.names]
        for pi, p in enumerate(s.pieces):
            m = (owner == si) & (piece == pi)
            if not m.any():
                continue
            face_id[m] = base + s.names.index(p.face)
            n = p.normal(hits[si][m])
            lam = np.clip(n @ lw, 0, 1)
            tone[m] = np.clip(np.rint((0.3 + 0.7 * lam) * (bands - 1)), 0, bands - 1).astype(int) * 10 + pi
    # tones carry the piece number so a despeckle never mixes pieces; strip it again below
    t10 = tone // 10
    for _ in range(2):
        t10 = np.where(tone >= 0, _despeckle(np.where(tone >= 0, t10, -1), tone >= 0), -1)
    ramp_i = np.rint(t10 * (4 / max(bands - 1, 1))).astype(int)
    rgb = np.zeros(shape + (3,), np.uint8)
    for si, s in enumerate(solids):
        for pi, p in enumerate(s.pieces):
            m = (owner == si) & (piece == pi)
            for k in range(5):
                mk = m & (ramp_i == k)
                rgb[mk] = p.ramp[k]
    out_owner = None
    line = np.zeros(shape, bool)
    if outline:
        line, out_owner = _outline(owner, depth)
    oc = hex_to_rgb(outline_color) if outline_color else shade(solids[0].base, "shadow", 4)
    imgs = []
    for si in range(len(solids)):
        im = np.zeros(shape + (4,), np.uint8)
        m = (owner == si) & ~line
        im[m, :3], im[m, 3] = rgb[m], 255
        lm = line & (out_owner == si)
        im[lm, :3], im[lm, 3] = oc, 255
        imgs.append(im)
    return {"images": imgs, "owner": owner, "face": face_id, "faces": faces, "depth": depth, "outline": line, "outline_owner": out_owner}


def _bad_light(light):
    raise ValueError(f"light must be one of {', '.join(LIGHTS)}, got '{light}'")


def _outline(owner, depth):
    """1-px outline outside the nearer solid, in front of whatever lies behind it; L-corner doubles removed."""
    H, W = owner.shape
    po, pd = np.pad(owner, 1, constant_values=-1), np.pad(depth, 1, constant_values=NEG)
    line = np.zeros((H, W), bool)
    near = np.full((H, W), -1)
    best = np.full((H, W), NEG)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        no = po[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
        nd = pd[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]
        c = (no >= 0) & (no != owner) & (nd > depth + 1e-7) & (nd > best)
        line |= c
        near = np.where(c, no, near)
        best = np.where(c, nd, best)
    # a nearer solid's line can eat a farther solid's whole 1-px strip; the silhouette line outside that strip would sit beside it
    # as a 2-px bar. An air pixel whose solid neighbours are all line pixels is dropped: the line inside already is the border.
    pl = np.pad(line & (owner >= 0), 1)
    po = np.pad(owner >= 0, 1)
    sol_nb = [(po[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx], pl[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx]) for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    has_plain = np.zeros((H, W), bool)
    for isolid, isline in sol_nb:
        has_plain |= isolid & ~isline
    line &= ~((owner < 0) & line & ~has_plain)
    # a 2-px strip of one solid squeezed between two nearer solids would get a line on each side (a doubled line): keep the first
    for tr in (False, True):
        ln, ow, dp = (line.T, owner.T, depth.T) if tr else (line, owner, depth)
        f = ow[1:-2]
        both = (ln[1:-2] & ln[2:-1] & (ow[1:-2] == ow[2:-1]) & (f >= 0)
                & (ow[:-3] >= 0) & (ow[:-3] != f) & ~ln[:-3] & (dp[:-3] > dp[1:-2])
                & (ow[3:] >= 0) & (ow[3:] != f) & ~ln[3:] & (dp[3:] > dp[2:-1]))
        ln[2:-1] &= ~both
    for x, y in find_l_corners(line):
        line[y, x] = False
    return line, near


# ------------------------------------------------------------------ drawing on faces

def _segment_pixels(p0, p1):
    """Pixels of a straight screen segment: one per column (or row for steep ones) at its exact slope, so runs are regular."""
    (x0, y0), (x1, y1) = p0, p1
    out = []
    if abs(x1 - x0) >= abs(y1 - y0):
        if x1 < x0:
            x0, y0, x1, y1 = x1, y1, x0, y0
        m = (y1 - y0) / (x1 - x0) if x1 > x0 else 0.0
        a = math.floor(x0 + 1e-9)
        for i in range(a, max(a, math.floor(x1 - 1e-9)) + 1):   # first to last pixel that holds an end point
            cx = min(max(i + 0.5, x0), x1)
            out.append((i, math.floor(y0 + (cx - x0) * m)))
    else:
        if y1 < y0:
            x0, y0, x1, y1 = x1, y1, x0, y0
        m = (x1 - x0) / (y1 - y0)
        a = math.floor(y0 + 1e-9)
        for j in range(a, max(a, math.floor(y1 - 1e-9)) + 1):
            cy = min(max(j + 0.5, y0), y1)
            out.append((math.floor(x0 + (cy - y0) * m), j))
    return list(dict.fromkeys(out))


def _clean(pix):
    m = {p for p in pix}
    if len(m) < 3:
        return m
    xs, ys = [p[0] for p in m], [p[1] for p in m]
    x0, y0 = min(xs) - 1, min(ys) - 1
    a = np.zeros((max(ys) - y0 + 2, max(xs) - x0 + 2), bool)
    for x, y in m:
        a[y - y0, x - x0] = True
    for x, y in find_l_corners(a):
        m.discard((x + x0, y + y0))
    return m


def mark_pixels(solid: Solid, face: str, mark: dict, origin, vis, shape, hit_q, depth=None):
    """Pixels (x, y) -> colour for one mark. Lines that are straight on the screen keep their exact slope; curves are traced densely."""
    t = str(mark.get("type", "line")).lower()
    col = hex_to_rgb(mark.get("color", "#2A1B22"))
    u0f, u1f, v0f, v1f = solid.extent(face)
    scr = lambda uu, vv: solid.to_screen(solid.point(face, uu, vv), origin)
    cells: dict = {}
    H, W = shape
    if depth is not None and face in solid.curved:   # a curved face hides its own far side: a point counts when it is the nearest surface in its pixel
        dm = np.where(vis, depth, np.nan)
        gr = np.zeros(shape)   # depth change per px: the nearer-surface test must allow for it on steep parts
        for ax in (0, 1):
            df = np.nan_to_num(np.abs(np.diff(dm, axis=ax)))
            lo, hi = [slice(None)] * 2, [slice(None)] * 2
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            gr[tuple(lo)], gr[tuple(hi)] = np.maximum(gr[tuple(lo)], df), np.maximum(gr[tuple(hi)], df)
        dview = basis(solid.cam)[2]

        def seen(uu, vv, sx, sy):
            z = (solid.pos_used + solid.point(face, uu, vv)) @ dview
            xi, yi = np.clip(np.floor(sx).astype(int), 0, W - 1), np.clip(np.floor(sy).astype(int), 0, H - 1)
            return np.abs(dm[yi, xi] - z) <= 0.75 + gr[yi, xi]
    else:
        seen = lambda uu, vv, sx, sy: np.ones(np.shape(sx), bool)

    def curve(f, n=None):
        """Screen pixels of a curve f(t) -> (u, v), t in [0, 1]."""
        a = np.array(f(np.linspace(0, 1, 3)))
        P = [scr(np.array([uu]), np.array([vv])) for uu, vv in zip(*a)]
        p0, pm, p1 = [(float(x[0]), float(y[0])) for x, y in P]
        chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if chord > 0 and abs((p1[0] - p0[0]) * (p0[1] - pm[1]) - (p0[0] - pm[0]) * (p1[1] - p0[1])) / chord < 0.02:
            # straight on the screen: seen as a whole or not at all (a line along the side keeps its depth)
            return _segment_pixels(p0, p1) if seen(a[0][1:2], a[1][1:2], np.array([pm[0]]), np.array([pm[1]]))[0] else []
        uu, vv = f(np.linspace(0, 1, 256))
        sx, sy = scr(np.asarray(uu), np.asarray(vv))
        k = max(64, int(float(np.hypot(np.diff(sx), np.diff(sy)).sum()) * 4))   # under 1/4 px per step, closed curves included
        uu, vv = f(np.linspace(0, 1, k))
        sx, sy = scr(np.asarray(uu), np.asarray(vv))
        ok = seen(np.asarray(uu), np.asarray(vv), sx, sy)
        pix = list(dict.fromkeys(zip(np.floor(sx[ok]).astype(int).tolist(), np.floor(sy[ok]).astype(int).tolist())))
        return list(_clean(pix) if len(pix) > 2 else pix)

    def put(pix, c=col):
        for p in pix:
            cells[p] = c

    def region(mask_fn):
        ys, xs = np.nonzero(vis)
        q = np.stack([hit_q[ys, xs]], 0)[0]
        uu, vv = solid.uv(face, q)
        uu, vv = np.clip(uu, u0f, u1f), np.clip(vv, v0f, v1f)   # a pixel of the face's edge row whose centre lies just past the edge is on the face
        ok = mask_fn(uu, vv)
        return list(zip(xs[ok].tolist(), ys[ok].tolist())), (uu, vv, ys, xs)

    if t == "line":
        (ua, va), (ub, vb) = mark["from"], mark["to"]
        put(curve(lambda s_: (ua + (ub - ua) * s_, va + (vb - va) * s_)))
    elif t == "point":
        ua, va = mark["at"]
        x, y = scr(np.array([ua]), np.array([va]))
        put([(math.floor(x[0]), math.floor(y[0]))])
    elif t == "rect":
        ua, va, ub, vb = mark["box"]
        if mark.get("fill"):
            pix, _ = region(lambda uu, vv: (uu >= ua) & (uu <= ub) & (vv >= va) & (vv <= vb))
            put(pix)
        else:
            sides = [((ua, va), (ub, va)), ((ub, va), (ub, vb)), ((ub, vb), (ua, vb)), ((ua, vb), (ua, va))]
            allp = []
            for (a, b) in sides:
                allp += curve(lambda s_, a=a, b=b: (a[0] + (b[0] - a[0]) * s_, a[1] + (b[1] - a[1]) * s_))
            put(_clean(allp))
    elif t == "ellipse":
        cu, cv = mark["center"]
        ru, rv = mark["radius"] if isinstance(mark["radius"], (list, tuple)) else (mark["radius"],) * 2
        if mark.get("fill"):
            pix, _ = region(lambda uu, vv: ((uu - cu) / ru) ** 2 + ((vv - cv) / rv) ** 2 <= 1)
            put(pix)
        else:
            put(curve(lambda s_: (cu + ru * np.cos(2 * np.pi * s_), cv + rv * np.sin(2 * np.pi * s_))))
    elif t == "planks":
        n = int(mark.get("n", 3))
        if n < 1:
            raise ValueError("planks n must be 1 or more")
        along_u = str(mark.get("dir", "u")).lower() == "u"
        lo, hi = mark.get("range") or ([v0f, v1f] if along_u else [u0f, u1f])
        s0, s1 = (u0f, u1f) if along_u else (v0f, v1f)
        fills = [hex_to_rgb(c) for c in mark.get("fills", [])]
        if fills:
            def idx(uu, vv):
                x = vv if along_u else uu
                return np.clip(np.floor((x - lo) / ((hi - lo) / n)).astype(int), 0, n - 1)
            pix, (uu, vv, ys, xs) = region(lambda uu, vv: ((vv if along_u else uu) >= lo - 1e-9) & ((vv if along_u else uu) <= hi + 1e-9))
            k = idx(uu, vv)
            m = ((vv if along_u else uu) >= lo - 1e-9) & ((vv if along_u else uu) <= hi + 1e-9)
            for x, y, kk in zip(xs[m].tolist(), ys[m].tolist(), k[m].tolist()):
                cells[(x, y)] = fills[kk % len(fills)]
        sep = mark.get("color")
        if sep or not fills:
            sc = hex_to_rgb(sep or "#2A1B22")
            for i in range(1, n):
                x = lo + (hi - lo) * i / n
                a, b = ((s0, x), (s1, x)) if along_u else ((x, s0), (x, s1))
                put(curve(lambda s_, a=a, b=b: (a[0] + (b[0] - a[0]) * s_, a[1] + (b[1] - a[1]) * s_)), sc)
    else:
        raise ValueError(f"mark type '{t}' is not one of line, rect, ellipse, point, planks")
    H, W = shape
    return {p: c for p, c in cells.items() if 0 <= p[0] < W and 0 <= p[1] < H and vis[p[1], p[0]]}


def marks_on_face(cam, spec, face, marks, shape, origin, occluders=(), outline=False):
    """Draw marks on one face; returns (RGBA layer, info). Hidden parts (and other solids in front) clip the marks;
    with outline, the 1-px line block_out drew on this face around a solid in front is kept free too."""
    solids = parse_solids([spec] + list(occluders), cam)
    for s in solids:
        s.place(origin)
    owner, piece, depth, hits = trace(cam, solids, shape, origin)
    s = solids[0]
    s.extent(face)
    pis = [i for i, p in enumerate(s.pieces) if p.face == face]
    vis = (owner == 0) & np.isin(piece, pis)
    if outline:
        vis &= ~_outline(owner, depth)[0]
    out = np.zeros(shape + (4,), np.uint8)
    n = 0
    for i, m in enumerate(marks):
        try:
            if not isinstance(m, dict):
                raise ValueError("it must be a JSON object")
            pix = mark_pixels(s, face, m, origin, vis, shape, hits[0], depth)
        except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as e:
            raise ValueError(f"mark {i} has a missing or badly shaped field ({type(e).__name__}: {e})") from None
        except ValueError as e:
            raise ValueError(f"mark {i}: {e}") from None
        for (x, y), c in pix.items():
            out[y, x, :3], out[y, x, 3] = c, 255
        n += len(pix)
    return out, {"visible_pixels": int(vis.sum()), "marks": len(marks), "pixels": int((out[..., 3] > 0).sum())}


def face_report(solids, res, origin):
    """Every named face: visible pixel box and count, screen corners of its (u, v) rectangle, and its size in world px."""
    out = {}
    for fid, (si, name) in enumerate(res["faces"]):
        s = solids[si]
        m = res["face"] == fid
        ent = {"visible_px": int(m.sum())}
        if m.any():
            ys, xs = np.nonzero(m)
            ent["box"] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1]   # x, y, w, h like every box
        try:
            u0, u1, v0, v1 = s.extent(name)
            cs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            ent["corners"] = [[round(float(a), 2), round(float(b), 2)] for a, b in
                              (s.to_screen(s.point(name, np.array(c[0]), np.array(c[1])), origin) for c in cs)]
            ent["size"] = [round(u1 - u0, 2), round(v1 - v0, 2)]
        except ValueError:
            pass
        out[f"{s.name}.{name}"] = ent
    return out
