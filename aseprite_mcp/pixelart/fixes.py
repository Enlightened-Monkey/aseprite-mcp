"""Shared contract for clean-up steps: propose fixes first, apply them later.

A step module exposes `propose(ctx) -> list[Fix]` and never edits the image.
The caller (a tool, an agent or the automatic pipeline) decides which fixes
to apply, so bold fixes can be offered on rough art without ever touching
good art by default.

Coordinates are (x, y) in sprite pixels; colours are RGBA tuples.
"""
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from . import lint as L
from . import structure
from .color import oklab

AIR = (0, 0, 0, 0)


@dataclass(frozen=True)
class Fix:
    """One self-contained change: all of its pixels apply together or not at all."""

    step: str
    reason: str
    confidence: float  # 0..1; the automatic mode applies only high values
    pixels: tuple[tuple[int, int, tuple[int, int, int, int]], ...]  # (x, y, new RGBA)
    id: str = ""

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        xs = [p[0] for p in self.pixels]
        ys = [p[1] for p in self.pixels]
        return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def make_fix(step: str, reason: str, confidence: float, pixels: Iterable) -> Fix:
    """Build a Fix with plain Python numbers (numpy ints are not JSON-safe)."""
    px = tuple((int(x), int(y), tuple(int(v) for v in rgba)) for x, y, rgba in pixels)
    if not px:
        raise ValueError("a fix needs at least one pixel")
    return Fix(step, reason, float(confidence), px)


class SpriteContext:
    """An image plus lazily computed, cached analysis shared by all steps.

    mask (optional, bool, image-sized) limits work to one element. `img` then
    shows only that element, `full` keeps everything, and `contact` marks
    element pixels that touch another element: those are not a silhouette.
    """

    def __init__(self, img: np.ndarray, mask: np.ndarray | None = None):
        self.notes: list[str] = []  # what a proposer could not finish (time limit): callers show these with the proposals
        self.full = np.where(img[..., 3:4] > 0, img, 0).astype(np.uint8)
        self.mask = None if mask is None else np.asarray(mask, dtype=bool)
        if self.mask is not None and self.mask.shape != img.shape[:2]:
            raise ValueError("mask must have the image's height and width")
        self.img = self.full if self.mask is None else np.where(self.mask[..., None], self.full, 0).astype(np.uint8)

    @cached_property
    def opaque(self) -> np.ndarray:
        return self.img[..., 3] > 0

    @cached_property
    def keys(self) -> np.ndarray:
        """Packed colour per pixel, -1 for transparent (see lint._keys)."""
        return L._keys(self.img)

    @cached_property
    def lab(self) -> np.ndarray:
        return oklab(self.img[..., :3])

    @cached_property
    def edge4(self) -> np.ndarray:
        """Opaque pixels with a transparent 4-neighbour (the canvas border counts as air)."""
        o = np.pad(self.opaque, 1)
        inner = o[:-2, 1:-1] & o[2:, 1:-1] & o[1:-1, :-2] & o[1:-1, 2:]
        return self.opaque & ~inner

    @cached_property
    def contact(self) -> np.ndarray:
        if self.mask is None:
            return np.zeros(self.opaque.shape, dtype=bool)
        other = np.pad((self.full[..., 3] > 0) & ~self.mask, 1)
        near = other[:-2, 1:-1] | other[2:, 1:-1] | other[1:-1, :-2] | other[1:-1, 2:]
        return self.opaque & near

    @cached_property
    def editable(self) -> np.ndarray:
        """Where a fix may write: the element (minus contact edges) and free air."""
        if self.mask is None:
            return np.ones(self.opaque.shape, dtype=bool)
        return (self.mask & ~self.contact) | (self.full[..., 3] == 0)

    @cached_property
    def structure(self) -> dict:
        return structure.analyze(self.img)

    @cached_property
    def line_masks(self) -> list[tuple[int, np.ndarray, bool]]:
        return L.line_masks(self.img)

    @cached_property
    def lines(self) -> np.ndarray:
        """Every pixel that belongs to a detected line, sure or not."""
        out = np.zeros(self.opaque.shape, dtype=bool)
        for _, m, _ in self.line_masks:
            out |= m
        return out


Proposer = Callable[[SpriteContext], list[Fix]]


def registry() -> dict[str, Proposer]:
    """Every installed proposer by step name (imported late: the step modules import this one)."""
    from . import clusters, linework
    return {**linework.PROPOSERS, **clusters.PROPOSERS}


def collect(ctx: SpriteContext, proposers: Iterable[Proposer]) -> list[Fix]:
    """Run steps on the same image; drop no-ops and fixes outside the element; number the rest."""
    out: list[Fix] = []
    h, w = ctx.opaque.shape
    for propose in proposers:
        for fix in propose(ctx):
            inside = all(0 <= x < w and 0 <= y < h and ctx.editable[y, x] for x, y, _ in fix.pixels)
            if not inside:
                continue
            if all(tuple(int(v) for v in ctx.full[y, x]) == rgba for x, y, rgba in fix.pixels):
                continue
            out.append(replace(fix, id=f"{fix.step}-{sum(f.step == fix.step for f in out) + 1}"))
    return out


def apply(img: np.ndarray, fixes: Iterable[Fix]) -> tuple[np.ndarray, list[Fix], list[Fix]]:
    """Apply fixes, best confidence first. Returns (image, applied, skipped).

    A fix that would write a pixel another applied fix already wrote is
    skipped: it was judged against an image that no longer exists.
    """
    out = img.copy()
    taken: set[tuple[int, int]] = set()
    applied, skipped = [], []
    for fix in sorted(fixes, key=lambda f: -f.confidence):
        spots = {(x, y) for x, y, _ in fix.pixels}
        if spots & taken:
            skipped.append(fix)
            continue
        for x, y, rgba in fix.pixels:
            out[y, x] = rgba if rgba[3] else AIR
        taken |= spots
        applied.append(fix)
    return out, applied, skipped
