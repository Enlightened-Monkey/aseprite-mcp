"""The band test of the hygiene pass stays small on a long dark band."""
import tracemalloc
from types import SimpleNamespace

import numpy as np

from aseprite_mcp.pixelart import hygiene


def _band(length: int, below: float):
    """A 1 px dark row between a lit row above and another below (L = below)."""
    shape = (3, length + 2)
    dark = np.zeros(shape, bool)
    dark[1, 1:-1] = True                                  # lit all round, so no air makes it a silhouette
    lab = np.zeros(shape + (3,))
    lab[0, :, 0] = 0.6 + np.arange(shape[1]) * 1e-9      # every pixel its own colour, the worst case
    lab[1, :, 0] = 0.6
    lab[2, :, 0] = below + np.arange(shape[1]) * 1e-9
    sprite = SimpleNamespace(dark=dark, opaque=np.ones(shape, bool), lab=lab, lum=np.where(dark, 0.1, lab[..., 0]))
    ys, xs = np.nonzero(dark)
    return sprite, ys, xs, np.zeros(shape, int)


def test_a_long_band_is_judged_in_bounded_memory():
    for below, why in ((0.6, ""), (0.95, "objects")):      # one material, then two
        sprite, ys, xs, parts = _band(2000, below)
        tracemalloc.start()
        try:
            got = hygiene._separates(sprite, ys, xs, parts)
        finally:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert peak < 40e6, f"{peak / 1e6:.0f} MB"
        assert got[0] == why
