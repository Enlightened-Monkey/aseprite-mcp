"""Shade a flat silhouette as round forms under one light, in few wide tones. Pure numpy, no Aseprite.

Each form is a height field over the canvas (towards the viewer). The blended forms are joined with a smooth maximum,
each "separate" form keeps its own field, the light reads the slope, and the tones are then tidied per part.
Coordinates are canvas pixels with (0, 0) at the top-left CORNER of the first pixel: a pixel is sampled at its centre.
"""
import math

import numpy as np

from .clusters import _label
from .draw import line_points

MAX_FORMS, MAX_CREASES, MAX_POINTS = 64, 32, 200
MAX_NUMBER = 100_000     # coordinates and sizes beyond this are a typing slip
WRAP = 0.3               # light wraps this far past the terminator, so the shadow side is not all one tone
FALLOFF = 1.0            # outside a form its height drops this much per px: an uncovered pixel reads as the form's side
BOUNCE = 0.15            # reflected light on the edge that faces away (share of the whole value range)
CAST = 1.5               # tones taken off where an occluder's shade is full
MAX_WORK = 32_000_000    # window px x forms (at least 8): above this shading takes many seconds and gigabytes
MAX_CREASE_WORK = 50_000_000   # px looked at to draw all the creases
NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
FORM_KEYS = {"ellipsoid": ("kind", "center", "radii", "turn", "depth", "lift", "separate"),
             "capsule": ("kind", "from", "to", "radii", "lift", "separate")}


def _number(value, what, low=-MAX_NUMBER, high=MAX_NUMBER):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{what} must be a number from {low:g} to {high:g}, got {value!r}")
    return float(value)


def _pair(value, what, low=-MAX_NUMBER):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{what} must be a pair [a, b], got {value!r}")
    return _number(value[0], what, low), _number(value[1], what, low)


def _keys(item, allowed, what):
    if not isinstance(item, dict):
        raise ValueError(f"{what} must be a JSON object, got {item!r}")
    unknown = [k for k in item if k not in allowed]
    if unknown:
        raise ValueError(f"{what} has an unknown key '{unknown[0]}'; allowed: {', '.join(allowed)}")


def parse_forms(forms) -> list[dict]:
    if not isinstance(forms, list) or not 1 <= len(forms) <= MAX_FORMS:
        raise ValueError(f"forms must be a JSON list of 1-{MAX_FORMS} objects")
    out = []
    for n, f in enumerate(forms, 1):
        what = f"form {n}"
        kind = f.get("kind") if isinstance(f, dict) else None
        if not isinstance(kind, str) or kind not in FORM_KEYS:
            raise ValueError(f'{what} needs "kind": "ellipsoid" or "capsule"')
        _keys(f, FORM_KEYS[kind], what)
        separate = f.get("separate", False)
        if not isinstance(separate, bool):
            raise ValueError(f"{what}: separate must be true or false")
        form = {"kind": kind, "separate": separate, "lift": _number(f.get("lift", 0), f"{what}: lift")}
        need = ("center", "radii") if kind == "ellipsoid" else ("from", "to", "radii")
        missing = [k for k in need if k not in f]
        if missing:
            raise ValueError(f'{what} ({kind}) needs "{missing[0]}"')
        if kind == "ellipsoid":
            rx, ry = _pair(f["radii"], f"{what}: radii", 0.5)
            form.update(center=_pair(f["center"], f"{what}: center"), radii=(rx, ry),
                        turn=_number(f.get("turn", 0), f"{what}: turn"),
                        depth=_number(f.get("depth", min(rx, ry)), f"{what}: depth", 0))
        else:
            radii = _pair(f["radii"], f"{what}: radii", 0)
            if max(radii) < 0.5:
                raise ValueError(f"{what}: one of the two radii must be at least 0.5")
            form.update(a=_pair(f["from"], f"{what}: from"), b=_pair(f["to"], f"{what}: to"), radii=radii)
        out.append(form)
    return out


def parse_creases(creases) -> list[dict]:
    if not isinstance(creases, list) or len(creases) > MAX_CREASES:
        raise ValueError(f"creases must be a JSON list of at most {MAX_CREASES} objects")
    out = []
    for n, c in enumerate(creases, 1):
        what = f"crease {n}"
        _keys(c, ("points", "width", "strength"), what)
        points = c.get("points")
        if not isinstance(points, list) or not 2 <= len(points) <= MAX_POINTS:
            raise ValueError(f'{what} needs "points": a list of 2-{MAX_POINTS} [x, y]')
        strength = _number(c.get("strength", 1), f"{what}: strength", 1, 11)
        if strength != int(strength):
            raise ValueError(f"{what}: strength is a whole number of tones")
        out.append({"points": [_pair(p, f"{what}: point") for p in points],
                    "width": _number(c.get("width", 1), f"{what}: width", 0.5, 64), "strength": int(strength)})
    return out


def _segment(xx, yy, a, b):
    """Per pixel: distance to the segment a-b and where along it (0-1) the nearest point lies."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = np.clip(((xx - a[0]) * dx + (yy - a[1]) * dy) / length, 0, 1) if length else np.zeros_like(xx)
    return np.hypot(xx - a[0] - t * dx, yy - a[1] - t * dy), t


def _height(form, xx, yy) -> tuple[np.ndarray, np.ndarray]:
    """(height towards the viewer, covered) of one form on every sample."""
    if form["kind"] == "ellipsoid":
        (cx, cy), (rx, ry) = form["center"], form["radii"]
        c, s = math.cos(math.radians(form["turn"])), math.sin(math.radians(form["turn"]))
        u = ((xx - cx) * c + (yy - cy) * s) / rx
        v = ((yy - cy) * c - (xx - cx) * s) / ry
        q = u * u + v * v
        inside = q < 1
        z = np.where(inside, form["depth"] * np.sqrt(np.clip(1 - q, 0, 1)), -(np.sqrt(q) - 1) * min(rx, ry) * FALLOFF)
    else:
        d, t = _segment(xx, yy, form["a"], form["b"])
        r = form["radii"][0] + (form["radii"][1] - form["radii"][0]) * t
        inside = d < r
        z = np.where(inside, np.sqrt(np.clip(r * r - d * d, 0, None)), -(d - r) * FALLOFF)
    return z + form["lift"], inside


def _blur(a: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        for axis in (0, 1):
            p = np.pad(a, [(1, 1) if i == axis else (0, 0) for i in (0, 1)], mode="edge")
            low, high = (p[:-2], p[2:]) if axis == 0 else (p[:, :-2], p[:, 2:])
            a = (2 * a + (low + high)) / 4       # low + high first: a mirrored input gives the exact mirror
    return a


def _value(nx, ny, nz, light: np.ndarray) -> np.ndarray:
    """Light (0-1) on surface normals: wrapped lambert plus a little reflected back on the far edge, so the
    darkest tone lies inside the shadow side and the form turns away round."""
    value = np.clip((nx * light[0] + ny * light[1] + nz * light[2] + WRAP) / (1 + WRAP), 0, 1)
    across = float(np.hypot(light[0], light[1]))
    if across > 1e-9:
        away = np.clip(-(nx * light[0] + ny * light[1]) / across, 0, 1)    # turned away from the light
        value = value + BOUNCE * away * (1 - nz) ** 2
    return value


def _lambert(z: np.ndarray, light: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(_blur(z, 2))
    norm = np.sqrt(gx * gx + gy * gy + 1)
    return _value(-gx / norm, -gy / norm, 1 / norm, light)


def _ball() -> np.ndarray:
    """The light values over a ball lit from the upper left front: how a round form's area spreads over them."""
    at = (np.arange(200) + 0.5) / 100 - 1
    x, y = np.meshgrid(at, at)
    inside = x * x + y * y < 1
    x, y = x[inside], y[inside]
    return _value(x, y, np.sqrt(1 - x * x - y * y), np.array([-1, -1, 1]) / math.sqrt(3))


BALL = _ball()


def _steps(tones: int) -> np.ndarray:
    """Where the light values are cut into tones: unevenly, the way a painter does it (equal cuts give rings). On a
    ball the middle tone takes the largest share, the shadow side is wider than the light side, and the darkest and
    lightest tones are small accents."""
    if tones == 2:
        share = np.array([0.4, 0.6])
    else:
        middle = tones // 2
        share = np.array([(0.8 if i < middle else 0.65) ** abs(i - middle) for i in range(tones)])
        share[0] *= 0.5
        share[-1] *= 0.3
    return np.quantile(BALL, np.cumsum(share / share.sum())[:-1])


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """mask moved by (dx, dy), nothing wrapping around."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    if abs(dy) < h and abs(dx) < w:
        out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _box(mask: np.ndarray, pad: int) -> tuple[slice, slice]:
    """The window round the pixels of a mask, so that a small part costs what its size costs."""
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    return (slice(max(0, int(ys[0]) - pad), int(ys[-1]) + 1 + pad), slice(max(0, int(xs[0]) - pad), int(xs[-1]) + 1 + pad))


def _shade_of(caster: np.ndarray, away: tuple[float, float], reach: int) -> np.ndarray:
    """A short soft shade (0-1) thrown by `caster` away from the light."""
    total = np.zeros(caster.shape)
    for i in range(1, reach + 1):
        total += _shift(caster, round(away[1] * i), round(away[0] * i))
    return _blur(total / reach, 1)


def _majority(tone: np.ndarray, part: np.ndarray, fixed: np.ndarray, patch: int, lines: np.ndarray) -> np.ndarray:
    """Join patches of one tone smaller than `patch` px (lone pixels, crumbs) to the tone around them in the same part.

    `fixed` pixels (creases, contact lines) are never changed and give their tone to nobody; nor does a crease
    (`lines`) to a pixel beside it, so an area it encloses keeps its own tone. Only a single pixel with no other
    neighbour takes such a tone."""
    tone = tone.copy()
    for _ in range(12):
        key = np.where(tone >= 0, part * 16 + tone, -1)
        lab, sizes = _label(key, conn8=True)
        small = (tone >= 0) & ~fixed & (sizes[np.maximum(lab, 0)] < patch)
        if not small.any():
            break
        ys, xs = np.nonzero(small)
        ids, mine = np.unique(lab[ys, xs], return_inverse=True)
        big, any_, other, barred = (np.zeros((len(ids), 16), int) for _ in range(4))
        for dy, dx in NEIGHBOURS:
            ny, nx = ys + dy, xs + dx
            ok = (ny >= 0) & (nx >= 0) & (ny < tone.shape[0]) & (nx < tone.shape[1])
            py, px, ny, nx, who = ys[ok], xs[ok], ny[ok], nx[ok], mine[ok]
            around = (tone[ny, nx] >= 0) & (lab[ny, nx] != ids[who])
            no = fixed[ny, nx] | (lines[ny, nx] & ~lines[py, px])
            same = part[ny, nx] == part[py, px]
            for counted, where in ((barred, around & no), (other, around & ~no & ~same)):
                np.add.at(counted, (who[where], tone[ny[where], nx[where]]), 1)
            there = around & ~no & same
            ny, nx, who = ny[there], nx[there], who[there]
            np.add.at(any_, (who, tone[ny, nx]), 1)
            solid = sizes[lab[ny, nx]] >= patch
            np.add.at(big, (who[solid], tone[ny[solid], nx[solid]]), 1)
        own = np.zeros(len(ids), int)
        own[mine] = tone[ys, xs]
        # towards a solid neighbour; a crumb with only crumbs around may only go darker, so two never swap for ever
        darker = np.where(np.arange(16)[None, :] < own[:, None], any_, 0)
        counts = np.where(big.any(1)[:, None], big, darker)
        alone = ~any_.any(1) & (np.bincount(mine) == 1)     # a single pixel of its part showing: join the next part
        counts = np.where(alone[:, None], np.where(other.any(1)[:, None], other, barred), counts)
        new = np.where(counts.any(1), counts.argmax(1), own)
        if np.array_equal(new, own):
            break
        tone[ys, xs] = new[mine]
    return tone


def _around(a: np.ndarray, fill, steps) -> list[np.ndarray]:
    """For each (dy, dx) of `steps`, the value of every pixel's neighbour that way (`fill` past the edge)."""
    h, w = a.shape
    p = np.pad(a, 1, constant_values=fill)
    return [p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy, dx in steps]


def _darkest(tone: np.ndarray, line: np.ndarray, tones: int) -> np.ndarray:
    """Along a line each pixel takes the darkest of its neighbours on it, so no tone stands alone there."""
    near = np.minimum.reduce(_around(np.where(line, tone, tones), tones, NEIGHBOURS))
    return np.where(line, np.minimum(tone, near), tone)


def _contact(tone: np.ndarray, part: np.ndarray, mask: np.ndarray, n: int, tones: int) -> np.ndarray:
    """The contact line of part n, written into `tone`; returns its pixels."""
    higher = np.where(mask & (part > n), tone, tones)
    beside = _around(higher, tones, ((0, 1), (0, -1), (1, 0), (-1, 0)))
    lowest = np.minimum.reduce(beside)                      # of the parts over the pixel; `tones` = none there
    ring = mask & (part == n) & (lowest < tones)
    clash = ring & np.logical_or.reduce([b == tone for b in beside])
    line = ring & np.logical_or.reduce([clash, *_around(clash, False, NEIGHBOURS)])   # never one pixel long
    highest = np.maximum.reduce([np.where(b < tones, b, -1) for b in beside])
    lighter = np.minimum(highest + 1, tones - 1)            # against the darkest tone there is only lighter
    tone[line] = np.where(lowest > 0, np.minimum(tone, lowest - 1), lighter)[line]
    lit = line & (lowest > 0)
    tone[lit] = _darkest(tone, lit, tones)[lit]
    return line


def _border(tone, part, mask, parts: int, tones: int) -> tuple[np.ndarray, np.ndarray]:
    """A part keeps a crisp border: where the pixel behind it has its tone, a short contact line one tone darker
    than the part is drawn (one lighter against the darkest tone). Returns the tones and the line."""
    tone, lines = tone.copy(), np.zeros(tone.shape, bool)
    for n in range(parts - 1):
        here = mask & (part == n)
        if here.any():
            window = _box(here, 2)
            lines[window] |= _contact(tone[window], part[window], mask[window], n, tones)
    return tone, lines


def _clip(a, b, low, high):
    """The piece of the segment a-b inside the rectangle low-high, or None."""
    enter, leave = 0.0, 1.0
    for i in (0, 1):
        d = b[i] - a[i]
        if not d:
            if not low[i] <= a[i] <= high[i]:
                return None
            continue
        s, t = sorted(((low[i] - a[i]) / d, (high[i] - a[i]) / d))
        enter, leave = max(enter, s), min(leave, t)
    if enter > leave:
        return None
    return [tuple(a[i] + t * (b[i] - a[i]) for i in (0, 1)) if 0 < t < 1 else (a if t == 0 else b) for t in (enter, leave)]


def _crease_masks(creases, xx, yy, x0, y0) -> list[np.ndarray]:
    """One mask per crease. Each segment is first cut to the window, so far points cost nothing."""
    h, w = xx.shape
    masks, work = [], 0
    for crease in creases:
        mask, reach = np.zeros((h, w), bool), crease["width"] / 2 + 1
        points = crease["points"]
        for a, b in zip(points, points[1:]):
            seen = _clip(a, b, (x0 - reach, y0 - reach), (x0 + w + reach, y0 + h + reach))
            if not seen:
                continue
            (ax, ay), (bx, by) = seen
            thin = crease["width"] < 1.5        # a true 1-px line, no doubled corners
            left, right = max(0, math.floor(min(ax, bx) - reach) - x0), max(0, math.ceil(max(ax, bx) + reach) - x0)
            top, bottom = max(0, math.floor(min(ay, by) - reach) - y0), max(0, math.ceil(max(ay, by) + reach) - y0)
            work += 20 * int(max(abs(bx - ax), abs(by - ay)) + 1) if thin else (right - left) * (bottom - top)
            if work > MAX_CREASE_WORK:
                raise ValueError("the creases are too long or too many for one call; use fewer points or shorter creases")
            if thin:
                for x, y in line_points(math.floor(ax) - x0, math.floor(ay) - y0, math.floor(bx) - x0, math.floor(by) - y0):
                    if 0 <= x < w and 0 <= y < h:
                        mask[y, x] = True
            else:
                window = slice(top, bottom), slice(left, right)
                mask[window] |= _segment(xx[window], yy[window], a, b)[0] <= crease["width"] / 2
        masks.append(mask)
    return masks


def shade(silhouette: np.ndarray, forms: list[dict], light, tones: int, creases=(), occluder: np.ndarray | None = None):
    """(tone per pixel: 0 darkest .. tones - 1, -1 outside the silhouette; counts).

    silhouette, occluder: canvas-sized bool masks. light: (x right, y down, z to the viewer), towards the light.
    forms and creases: from parse_forms / parse_creases."""
    light = np.asarray(light, float)
    length = float(np.linalg.norm(light))
    if light.shape != (3,) or not math.isfinite(length) or length < 1e-9:
        raise ValueError("light must be three numbers x,y,z that are not all zero")
    light = light / length
    ys, xs = np.nonzero(silhouette)
    if not len(ys):
        raise ValueError("the silhouette is empty")
    size = int(max(np.ptp(xs), np.ptp(ys))) + 1
    reach = max(2, min(12, round(size * 0.06)))
    margin = reach + 4
    x0, y0 = int(xs.min()) - margin, int(ys.min()) - margin
    w, h = int(xs.max()) + margin + 1 - x0, int(ys.max()) + margin + 1 - y0
    if max(len(forms), 8) * w * h > MAX_WORK:
        raise ValueError(f"the figure's {w}x{h} window with {len(forms)} forms is too large to shade: window area x forms "
                         f"(counted as at least 8) may be {MAX_WORK // 1_000_000} million at most. Use fewer forms or a "
                         "smaller silhouette")
    yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w] + 0.5
    mask, block = np.zeros((h, w), bool), np.zeros((h, w), bool)
    mask[ys - y0, xs - x0] = True
    if occluder is not None:    # the part of the occluder that lies in this window
        top, left = max(y0, 0), max(x0, 0)
        piece = occluder[top:y0 + h, left:x0 + w]
        block[top - y0:top - y0 + piece.shape[0], left - x0:left - x0 + piece.shape[1]] = piece

    fields = [_height(f, xx, yy) for f in forms]
    body = [i for i, f in enumerate(forms) if not f["separate"]]
    front = [i for i, f in enumerate(forms) if f["separate"]]
    layers = []                                    # height fields: the blended body first, then each separate part
    covered = np.zeros((h, w), bool)
    if body:
        radius = float(np.median([min(forms[i]["radii"]) if forms[i]["kind"] == "ellipsoid" else max(forms[i]["radii"])
                                  for i in body]))
        k = min(6.0, max(0.75, 0.1 * radius))
        stack = np.stack([fields[i][0] for i in body])
        top = stack.max(0)
        layers.append(top + k * np.log(np.sort(np.exp((stack - top) / k), axis=0).sum(0)))   # sorted: order-free
    else:
        layers.append(np.full((h, w), -np.inf))
    layers += [fields[i][0] for i in front]
    nearest = np.argmax(np.stack(layers), axis=0)
    part = nearest.copy()                          # an uncovered pixel belongs to the form that comes closest to it
    for i in body:
        part[fields[i][1]] = 0
    for n, i in enumerate(front, 1):               # a later separate part lies in front of an earlier one
        part[fields[i][1]] = n
    for _, inside in fields:
        covered |= inside

    away = -light[:2] / max(float(np.hypot(*light[:2])), 1e-9) if np.hypot(*light[:2]) > 1e-9 else (0.0, 0.0)
    cast = _shade_of(block, away, reach)
    value, steps = np.zeros((h, w)), _steps(tones)
    for n, z in enumerate(layers):
        here = mask & (part == n)
        if not here.any():
            continue
        window = _box(here, 8)
        here, z = here[window], np.where(np.isfinite(z[window]), z[window], 0.0)
        v = _lambert(z, light)
        weight = _blur(here.astype(float), 2)      # smooth within the part only, so its border stays crisp
        v = _blur(np.where(here, v, 0.0), 2) / np.maximum(weight, 1e-9)
        limb = forms[front[n - 1]] if n else None
        # A lit dot on a limb's round end reads as a knob. Not with 2 tones (the whole end would be the dark one),
        # nor on a capsule no longer than its larger radius, which is a ball and keeps its highlight.
        if n and tones > 2 and limb["kind"] == "capsule" and math.dist(limb["a"], limb["b"]) > max(limb["radii"]):
            t = _segment(xx[window], yy[window], limb["a"], limb["b"])[1]
            v = np.where((t <= 0) | (t >= 1), np.minimum(v, steps[-1] - 1e-6), v)
        value[window][here] = v[here]
    for n in range(1, len(layers)):                # separate parts shade what lies behind them
        caster = mask & (part == n)
        if caster.any():
            window = _box(caster, reach + 2)
            cast[window] = np.maximum(cast[window], np.where(part[window] < n, _shade_of(caster[window], away, reach), 0))
    level = np.interp(value, [0, *steps, 1], np.arange(tones + 1)) - cast * CAST   # in tones
    tone = np.where(mask, np.clip(np.floor(level + 1e-9), 0, tones - 1), -1).astype(int)

    patch = max(3, min(12, size // 16))
    nothing = np.zeros((h, w), bool)
    tone = _majority(tone, part, nothing, patch, nothing)

    flat, lines = 0, []
    if creases:
        reach_of = [np.where(mask, tone, tones).astype(np.int8)]   # reach_of[r]: the darkest tone within r px
        for crease, line in zip(creases, _crease_masks(creases, xx, yy, x0, y0)):
            spread = math.ceil(crease["width"] / 2) + 1
            while len(reach_of) <= spread:
                reach_of.append(np.minimum.reduce([reach_of[-1], *_around(reach_of[-1], tones, NEIGHBOURS)]))
            lines.append((line & mask, reach_of[spread], crease["strength"]))
    fixed = np.zeros((h, w), bool)
    for line, around, strength in lines:
        tone = np.where(line, np.minimum(tone, np.maximum(around - strength, 0)), tone)
        fixed |= line
        flat += int((line & (around == 0)).sum())
    tone = _darkest(tone, fixed, tones)
    creased = fixed.copy()                         # the crease pixels, without the contact lines added below

    for _ in range(3):                             # tidying may give a part's tone to the pixel behind it, so again
        tone, contact = _border(tone, part, mask, len(layers), tones)
        fixed |= contact
        if not fixed.any():
            break
        tone = _majority(tone, part, fixed, patch, creased)
        if not contact.any():
            break
    tone = _majority(tone, np.zeros_like(part), nothing, 2, creased)   # whatever happened above: no pixel stands alone

    out = np.full(silhouette.shape, -1)
    out[ys, xs] = tone[ys - y0, xs - x0]
    return out, {"uncovered_px": int((mask & ~covered).sum()), "creases_in_darkest_px": flat}


def shares(tone: np.ndarray, tones: int) -> list[float]:
    counts = np.bincount(tone[tone >= 0], minlength=tones)
    return [round(float(c) / max(int(counts.sum()), 1), 3) for c in counts]


def warnings_for(share: list[float]) -> list[str]:
    out, n = [], len(share)
    dark = sum(s for i, s in enumerate(share) if (i + 0.5) / n < 1 / 3)
    if dark > 0.5:
        out.append(f"{dark:.0%} of the figure is in the darkest third: it looks bruised. Turn the light towards the viewer (larger z)")
    if max(share) > 0.7:
        out.append(f"one tone covers {max(share):.0%} of the figure: it looks flat. Turn the light to the side or give the forms more depth")
    return out
