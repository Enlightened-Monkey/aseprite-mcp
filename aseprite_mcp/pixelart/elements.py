"""Split a sprite into named elements: the unit an agent points at.

Four ways to get a label image (-1 = air), all numpy + segment.py only:

- silhouette: connected opaque pixels (8-neighbour), optionally bridging
  gaps of `gap` pixels so a broken outline still counts as one body
- regions: colour regions from segment.felzenszwalb, optionally merged down
- boxes: the opaque pixels inside caller-given boxes (x, y, w, h)
- points: the silhouette under each caller-given point (x, y)

`find` returns (labels, elements); elements are dicts with label, name
(mode-N, N counted from 1), bbox [x, y, w, h], area and dominant colour.
Coordinates are sprite-global. Shortcut: `select` re-runs `find` with
default settings, so a name is only valid for a default `list_elements` call.
"""
import numpy as np

from . import segment
from .structure import _components

MODES = ("silhouette", "regions", "boxes", "points")


def parse_box(text: str) -> tuple[int, int, int, int]:
    """"x,y,w,h" -> ints; raises ValueError on anything else."""
    try:
        x, y, w, h = (int(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"Invalid box {text!r}: expected x,y,w,h") from None
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid box {text!r}: width and height must be positive")
    return x, y, w, h


def parse_point(text: str) -> tuple[int, int]:
    try:
        x, y = (int(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"Invalid point {text!r}: expected x,y") from None
    return x, y


def _silhouettes(opaque: np.ndarray, gap: int) -> np.ndarray:
    grown = opaque
    for _ in range(gap):
        p = np.pad(grown, 1)
        h, w = grown.shape
        grown = np.any([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], axis=0)
    labels = np.full(opaque.shape, -1)
    for i, comp in enumerate(_components(grown)):
        ys, xs = zip(*comp)
        labels[list(ys), list(xs)] = i
    labels[~opaque] = -1
    return labels


def _finish(img: np.ndarray, labels: np.ndarray, mode: str, min_pixels: int, by_area: bool = True):
    """Drop tiny labels, renumber (largest first, or in given order) and describe them."""
    counts = np.bincount(labels[labels >= 0], minlength=int(labels.max()) + 1) if (labels >= 0).any() else []
    keep = [i for i, n in enumerate(counts) if n >= min_pixels]
    if by_area:
        keep.sort(key=lambda i: (-counts[i], i))  # ties keep scan order: deterministic
    out = np.full(labels.shape, -1)
    elements = []
    for n, old in enumerate(keep):
        m = labels == old
        out[m] = n
        ys, xs = np.nonzero(m)
        cols, freq = np.unique(img[m][:, :3], axis=0, return_counts=True)
        top = cols[int(np.argmax(freq))]
        elements.append({
            "label": n, "name": f"{mode}-{n + 1}", "area": int(m.sum()),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
            "colour": "#%02X%02X%02X" % tuple(int(v) for v in top),
        })
    return out, elements


def find(img: np.ndarray, mode: str = "silhouette", items: list | None = None, min_pixels: int = 4,
         gap: int = 0, k: float = 60.0, max_elements: int = 0) -> tuple[np.ndarray, list[dict]]:
    """Label the elements of an RGBA image. items: boxes (x, y, w, h) or points (x, y) for those modes.

    Raises ValueError on an unknown mode, missing items, or a box/point that holds no pixels.
    """
    if mode not in MODES:
        raise ValueError(f"Invalid mode {mode!r}: use one of {', '.join(MODES)}")
    opaque = img[..., 3] > 0
    h, w = opaque.shape
    if mode == "regions":
        labels = segment.felzenszwalb(img, k=k)
        if max_elements > 0:
            labels = segment.merge_regions(img, labels, max_objects=max_elements)
        return _finish(img, labels, mode, min_pixels)
    if mode == "silhouette":
        labels = _silhouettes(opaque, max(0, gap))
        return _finish(img, labels, mode, min_pixels)
    if not items:
        raise ValueError(f"Mode {mode} needs items")
    if mode == "boxes":
        labels = np.full((h, w), -1)
        masks = []
        for x, y, bw, bh in items:
            m = np.zeros((h, w), bool)
            m[max(0, y):max(0, y + bh), max(0, x):max(0, x + bw)] = True
            m &= opaque
            if not m.any():
                raise ValueError(f"Box {x},{y},{bw},{bh} holds no pixels")
            masks.append(m)
        for i in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):
            labels[masks[i]] = i  # a smaller box wins over a bigger one that contains it
        return _finish(img, labels, mode, 1, by_area=False)
    body = _silhouettes(opaque, max(0, gap))
    ids = []
    for x, y in items:
        if not (0 <= x < w and 0 <= y < h) or body[y, x] < 0:
            raise ValueError(f"Point {x},{y} is not on a pixel")
        if body[y, x] not in ids:
            ids.append(int(body[y, x]))
    labels = np.full((h, w), -1)
    for n, old in enumerate(ids):
        labels[body == old] = n
    return _finish(img, labels, mode, 1, by_area=False)


def select(img: np.ndarray, spec: str) -> np.ndarray:
    """Mask for one element: a name from `find` with default settings ("silhouette-2") or a point "x,y"."""
    spec = spec.strip()
    mode, _, num = spec.rpartition("-")
    if mode in ("silhouette", "regions") and num.isdigit():
        labels, elements = find(img, mode)
        for e in elements:
            if e["name"] == spec:
                return labels == e["label"]
        raise ValueError(f"No element {spec!r}: call list_elements first")
    if "," in spec:
        labels, _ = find(img, "points", [parse_point(spec)])
        return labels == 0
    raise ValueError(f"Invalid element {spec!r}: use a name like silhouette-1 or a point x,y")
