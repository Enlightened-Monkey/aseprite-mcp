"""True perspective: guide lines to vanishing points and how far edges miss them. Pure numpy, no Aseprite.

The parallel cameras of camera.py and perspective.py have no vanishing points; nothing here changes them.
"""
import math

import numpy as np

from .draw import line_points
from .perspective import GUIDE_COLORS

MAX_POINTS, MAX_THROUGH, MAX_EDGES = 8, 64, 200
MAX_NUMBER = 1_000_000                                     # vanishing points may lie far off the canvas
HORIZON_COLOR = GUIDE_COLORS["box"]                        # guide colours, so composite reads leave the lines out
POINT_COLORS = [GUIDE_COLORS[k] for k in ("right", "left", "vertical", "ellipse")]


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -MAX_NUMBER <= value <= MAX_NUMBER:
        raise ValueError(f"{what} must be a number, got {value!r}")
    return float(value)


def _numbers(value, what, count):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"{what} must be a list of {count} numbers, got {value!r}")
    return [_number(v, what) for v in value]


def parse_points(points) -> dict:
    """{name: [x, y]} or {name: {"at": [x, y], "level": false}} -> {name: (x, y, level)}."""
    if not isinstance(points, dict) or not 1 <= len(points) <= MAX_POINTS:
        raise ValueError(f'points must be a JSON object of 1-{MAX_POINTS} named vanishing points, e.g. {{"main": [120, 60]}}')
    out = {}
    for name, value in points.items():
        level = True
        if isinstance(value, dict):
            if set(value) - {"at", "level"} or not isinstance(value.get("level", True), bool) or "at" not in value:
                raise ValueError(f'vanishing point \'{name}\' must be [x, y] or {{"at": [x, y], "level": true or false}}')
            value, level = value["at"], value.get("level", True)
        x, y = _numbers(value, f"vanishing point '{name}'", 2)
        out[name] = (x, y, level)
    return out


def parse_edges(edges, points: dict) -> list[tuple[list[float], str]]:
    if not isinstance(edges, list) or len(edges) > MAX_EDGES:
        raise ValueError(f"edges must be a JSON list of at most {MAX_EDGES} objects")
    out = []
    for n, e in enumerate(edges, 1):
        if not isinstance(e, dict) or set(e) - {"edge", "to"} or "edge" not in e:
            raise ValueError(f'edge {n} must be {{"edge": [x1, y1, x2, y2], "to": "<point name>"}}')
        name = e.get("to", next(iter(points)) if len(points) == 1 else None)
        if not isinstance(name, str) or name not in points:
            raise ValueError(f'edge {n}: "to" must name a vanishing point ({", ".join(points)}), got {name!r}')
        out.append((_numbers(e["edge"], f"edge {n}", 4), name))
    return out


def parse_through(through) -> list[list[float]]:
    if not isinstance(through, list) or len(through) > MAX_THROUGH:
        raise ValueError(f"through must be a JSON list of at most {MAX_THROUGH} [x, y] points")
    return [_numbers(p, "a through point", 2) for p in through]


def judge_edge(edge, point, tolerance: float) -> dict:
    """The end farther from the vanishing point is held; the other (far) end is compared with the line to the point."""
    x1, y1, x2, y2 = edge
    ends = [(x1, y1), (x2, y2)]
    far, near = sorted(ends, key=lambda p: math.hypot(p[0] - point[0], p[1] - point[1]))   # far = closer to the point
    ex, ey = far[0] - near[0], far[1] - near[1]
    rx, ry = point[0] - near[0], point[1] - near[1]
    reach = math.hypot(rx, ry)
    if math.hypot(ex, ey) < 1e-6 or reach < 1e-6:
        return {"edge": list(edge), "not_judged": "zero length"}
    cross, dot = abs(rx * ey - ry * ex), rx * ex + ry * ey
    miss = cross / reach
    res = {"edge": list(edge), "miss_px": round(miss, 2), "miss_deg": round(math.degrees(math.atan2(cross, abs(dot))), 2),
           "miss": miss > tolerance}
    if dot > reach * reach:
        res["runs_past_the_point"] = True
    return res


def judge(edges: list, points: dict, tolerance: float) -> dict:
    if not 0 <= tolerance <= 100:
        raise ValueError(f"tolerance must be 0-100 px, got {tolerance:g}")
    rows = [{**judge_edge(edge, points[name], tolerance), "to": name} for edge, name in edges]
    judged = [r for r in rows if "not_judged" not in r]
    misses = [{k: v for k, v in r.items() if k != "miss"} for r in judged if r["miss"]]
    res = {"pass": bool(judged) and not misses, "edges_checked": len(judged), "misses": misses}
    skipped = [r for r in rows if "not_judged" in r]
    if skipped:
        res["not_judged"] = skipped
    res["verdict"] = ("nothing was judged: give edges" if not judged else
                      f"{len(misses)} of {len(judged)} edges miss their vanishing point" if misses else
                      f"all {len(judged)} edges run to their vanishing point")
    return res


def horizon_warnings(points: dict, horizon: float) -> list[str]:
    return [f"vanishing point '{name}' is {abs(y - horizon):g} px off the horizon; level edges meet ON it "
            '(for edges that slope, pass {"at": [x, y], "level": false})'
            for name, (x, y, level) in points.items() if level and abs(y - horizon) > 0.5]


def _clip_ray(origin, to, w: int, h: int):
    """The piece of the ray from `origin` through `to` that lies on the canvas, as two pixels, or None."""
    low, high = 0.0, math.inf
    for o, d, size in ((origin[0], to[0] - origin[0], w), (origin[1], to[1] - origin[1], h)):
        if abs(d) < 1e-9:
            if not -0.5 <= o < size - 0.5:
                return None
            continue
        a, b = (-0.5 - o) / d, (size - 0.5 - o) / d
        low, high = max(low, min(a, b)), min(high, max(a, b))
    if low > high or not math.isfinite(high):
        return None
    return [(min(w - 1, max(0, round(origin[0] + t * (to[0] - origin[0])))),
             min(h - 1, max(0, round(origin[1] + t * (to[1] - origin[1]))))) for t in (low, high)]


def row_of(horizon: float) -> int:
    """The canvas row the horizon is drawn on."""
    return math.floor(horizon + 0.5)


def draw_guides(img: np.ndarray, horizon: float, points: dict, through=()) -> int:
    """Horizon, a cross on each vanishing point on the canvas, and from each point a line through each `through`
    point to the canvas edge. Only transparent pixels of img are written; returns how many."""
    h, w = img.shape[:2]
    layer = np.zeros_like(img)

    def put(x, y, colour):
        if 0 <= x < w and 0 <= y < h:
            layer[y, x] = colour

    row = row_of(horizon)
    if 0 <= row < h:
        layer[row, :] = HORIZON_COLOR
    for n, (x, y, _) in enumerate(points.values()):
        colour = POINT_COLORS[n % len(POINT_COLORS)]
        for point in through:
            ends = _clip_ray((x, y), point, w, h) if math.dist((x, y), point) > 1e-6 else None
            for px, py in line_points(*ends[0], *ends[1]) if ends else ():
                put(px, py, colour)
        for d in range(-2, 3):
            put(round(x) + d, round(y), colour)
            put(round(x), round(y) + d, colour)
    new = (layer[..., 3] > 0) & (img[..., 3] == 0)
    img[new] = layer[new]
    return int(new.sum())
