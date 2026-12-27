"""The shortcuts of the edge search on big pictures give what the plain way gives."""
import numpy as np

from aseprite_mcp.pixelart import clusters
from aseprite_mcp.pixelart import perspective as PE

RNG = np.random.default_rng(7)


def test_peak_is_the_first_maximum_while_values_fall():
    values = RNG.integers(0, 40, 5000)
    peak = PE._Peak(values, size=64)
    for _ in range(600):
        i = peak.find()
        assert i == int(values.argmax())
        values[i] -= int(RNG.integers(1, 30))
        values[RNG.integers(0, len(values), 20)] -= 1


def test_points_near_a_line_match_a_scan_of_all_points():
    places = np.unique(RNG.integers(0, 60, (900, 2)), axis=0)
    u, v = places[:, 0] + 3.0, places[:, 1] + 0.5
    alive = RNG.random(len(u)) < 0.9
    grid = PE._by_column(u, v)
    for s, b in zip(RNG.uniform(-1, 1, 300), RNG.uniform(-20, 80, 300)):
        near = np.flatnonzero(alive & (np.abs(v - s * u - b) <= PE._TOL))
        if near.size:
            cols = np.sort(u[near])
            runs = np.split(cols, np.flatnonzero(np.diff(cols) > 5) + 1)
            best = max(runs, key=lambda r: r[-1] - r[0])
            near = near[(u[near] >= best[0]) & (u[near] <= best[-1])]
        fit = PE._fit_run(u, v, s, b, alive, 4, grid)
        if near.size < 2 or np.ptp(u[near]) == 0:
            assert fit is None
        else:
            assert np.array_equal(fit[2], near)


def test_labels_are_the_connected_areas_in_reading_order():
    for _ in range(200):
        grid = RNG.integers(-1, 3, (int(RNG.integers(1, 9)), int(RNG.integers(1, 9))))
        for conn8 in (False, True):
            labels, sizes = clusters._label(grid, conn8)
            want = np.full(grid.shape, -1)
            n = 0
            for start in zip(*np.nonzero(grid >= 0)):
                if want[start] >= 0:
                    continue
                stack = [start]
                want[start] = n
                while stack:
                    y, x = stack.pop()
                    for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if conn8 else []):
                        p = (y + dy, x + dx)
                        if 0 <= p[0] < grid.shape[0] and 0 <= p[1] < grid.shape[1] and want[p] < 0 and grid[p] == grid[start]:
                            want[p] = n
                            stack.append(p)
                n += 1
            assert np.array_equal(labels, want)
            assert sizes.tolist() == [int((want == i).sum()) for i in range(n)]
