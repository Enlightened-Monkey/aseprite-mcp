"""Does a figure stand on the ground? Feet and what lies under them, from two bool masks. Pure numpy, no Aseprite.

The ground mask is read alone: whatever of the figure is drawn over it plays no part.
"""
import numpy as np

STANDS = 0.8       # share of the sole that must rest on ground
MAX_SEARCH = 64
VERDICTS = ("stands", "partly over the edge", "in the air")


def _split(bottom: np.ndarray, first: int, notch: int) -> list[tuple[int, int]]:
    """Columns [first, last) of a run of low columns, cut where the outline rises by `notch` px between two low points."""
    out, runs = [], [(0, len(bottom))]
    while runs:                                    # a list, not recursion: a wide comb has thousands of cuts
        a, b = runs.pop()
        if b - a > 2:
            part = bottom[a:b]
            left, right = np.maximum.accumulate(part), np.maximum.accumulate(part[::-1])[::-1]
            depth = np.minimum(left[:-2], right[2:]) - part[1:-1]
            i = int(depth.argmax()) + 1
            if depth[i - 1] >= notch:
                runs += [(a + i, b), (a, a + i)]   # the left part is taken next, so the order stays left to right
                continue
        out.append((first + a, first + b))
    return out


def _bottoms(mask: np.ndarray) -> np.ndarray:
    """Per column the lowest row that holds a pixel, -1 for an empty column."""
    return np.where(mask.any(0), mask.shape[0] - 1 - mask[::-1].argmax(0), -1)


def find_feet(figure: np.ndarray, boxes=None) -> list[dict]:
    """Each foot: {"xs": sole columns, "ys": lowest figure row per column, "peak": the lowest of them}.

    Without boxes the feet are the low points of the outline within the lowest quarter of the figure."""
    rows = np.nonzero(figure.any(1))[0]
    if not len(rows):
        return []
    height = int(rows[-1] - rows[0]) + 1
    sole_depth, notch = max(1, round(0.02 * height)), max(2, round(0.06 * height))

    def foot(bottom, first):
        peak = int(bottom.max())
        near = np.nonzero((bottom >= 0) & (bottom >= peak - sole_depth))[0]
        return {"xs": near + first, "ys": bottom[near], "peak": peak}

    if boxes is not None:
        out = []
        for n, (x, y, w, h) in enumerate(boxes, 1):
            left, top = max(x, 0), max(y, 0)
            part = figure[top:max(y + h, 0), left:max(x + w, 0)]
            if not part.any():
                raise ValueError(f"foot box {n} [{x}, {y}, {w}, {h}] holds no pixel of the figure")
            bottom = _bottoms(part)
            out.append(foot(np.where(bottom >= 0, bottom + top, -1), left))
        return out

    bottom = _bottoms(figure)
    low = bottom >= max(0, rows[-1] - max(3, round(0.25 * height)))
    edges = np.nonzero(np.diff(np.concatenate([[False], low, [False]]).astype(int)))[0]
    return [foot(bottom[a:b], a) for start, stop in zip(edges[::2], edges[1::2])
            for a, b in _split(bottom[start:stop], int(start), notch)]


def _support(foot: dict, total: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of the sole on ground for every move (dy x dx), and the same share counting only the ground's surface
    (no ground in the row just above the sole). A column rests when there is ground between its lowest pixel and
    the row under the foot's lowest one, so a rounded sole on flat ground counts whole.

    total: cumulative count of ground down each column, with a leading zero row."""
    h, w = total.shape[0] - 1, total.shape[1]
    x = foot["xs"][None, :] + dx[:, None]
    on_canvas = (x >= 0) & (x < w)
    x = np.clip(x, 0, w - 1)
    rows = []
    for move in dy:                                # one row of moves at a time: a wide sole stays small in memory
        top = np.clip(foot["ys"] + move, 0, h)
        rest = on_canvas & (total[min(max(foot["peak"] + 2 + int(move), 0), h), x] > total[top, x])
        above = on_canvas & (total[top, x] > total[np.clip(foot["ys"] + move - 1, 0, h), x])
        rows.append((rest.mean(1), (rest & ~above).mean(1)))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def _nearest(good: np.ndarray, surface: np.ndarray, moves: np.ndarray) -> list[int] | None:
    """The smallest [dx, dy] in `good` (dy x dx), preferring one that lands on top of the ground over one inside it."""
    for allowed in (good & surface, good):
        if allowed.any():
            i, j = np.nonzero(allowed)
            dx, dy = moves[j], moves[i]
            best = np.lexsort((dy, dx, np.abs(dx), np.abs(dy), dx * dx + dy * dy))[0]
            return [int(dx[best]), int(dy[best])]
    return None


def judge(figure: np.ndarray, ground: np.ndarray, boxes=None, search: int = 16) -> dict:
    """figure, ground: canvas-sized bool masks. Returns {"pass", "verdict", "feet", "shared_move"?} and, under
    "_feet", the soles for drawing."""
    if not 0 <= search <= MAX_SEARCH:
        raise ValueError(f"search must be 0-{MAX_SEARCH} px, got {search}")
    feet = find_feet(figure, boxes)
    if not feet:
        return {"pass": False, "verdict": "no feet: the figure layers are empty", "feet": [], "_feet": []}
    if not ground.any():
        return {"pass": False, "verdict": "no ground: the ground layers are empty, so there is nothing to stand on",
                "feet": [], "_feet": []}
    total = np.zeros((ground.shape[0] + 1, ground.shape[1]), np.int32)
    total[1:] = np.cumsum(ground, axis=0)
    moves = np.arange(-search, search + 1)
    still = np.array([0])
    out, everywhere, on_top = [], True, True
    for f in feet:
        share = float(_support(f, total, still, still)[0][0, 0])
        verdict = VERDICTS[0] if share >= STANDS else VERDICTS[2] if share == 0 else VERDICTS[1]
        x0, x1 = int(f["xs"].min()), int(f["xs"].max())
        entry = {"at": [(x0 + x1) // 2, f["peak"]], "span": [x0, x1], "width": len(f["xs"]),
                 "support": round(share, 3), "verdict": verdict}
        rest, surface = _support(f, total, moves, moves)
        everywhere, on_top = everywhere & (rest >= STANDS), on_top & (surface >= STANDS)
        if verdict != VERDICTS[0]:
            entry["move"] = _nearest(rest >= STANDS, surface >= STANDS, moves)
        out.append(entry)
    failed = sum(f["verdict"] != VERDICTS[0] for f in out)
    res = {"pass": not failed,
           "verdict": f"all {len(out)} feet stand" if not failed else f"{failed} of {len(out)} feet do not stand",
           "feet": out}
    if failed:
        res["shared_move"] = _nearest(everywhere, on_top, moves)
    res["_feet"] = feet
    return res
