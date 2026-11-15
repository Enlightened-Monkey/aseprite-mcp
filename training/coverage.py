"""Per injector: share of source images where it damages anything, and median damaged px.

    uv run --no-sync python training/coverage.py --pj <pixel-art dir> --user <sprite dir> [--n 50]

One random crop (same sampler as make_dataset) per image; each injector runs alone
with a budget of 2% of the crop's opaque pixels.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import degrade as D  # noqa: E402
from training.make_dataset import load, random_crop  # noqa: E402


def run(paths, seed):
    rng = np.random.default_rng(seed)
    res = {i: [] for i in D.INJECTORS}
    for p in paths:
        img = load(p)
        line = D.detect_line(img)
        c = random_crop(rng, img, line=line)
        y, x, s = c if c else (0, 0, min(img.shape[:2]))
        crop, ln = img[y:y + s, x:x + s], line[y:y + s, x:x + s]
        budget = 0.02 * (crop[..., 3] > 0).sum()
        for i, fn in ((i, f) for i, (_, f) in D.INJECTORS.items()):
            _, m = fn(crop, np.random.default_rng([seed, i]), D.Ctx(crop, ln, budget))
            res[i].append(int(m.sum()))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pj", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    idx = json.load(open(os.path.join(a.pj, "index.json")))
    rng = np.random.default_rng(a.seed)
    pj = [os.path.join(a.pj, "clean", f"{idx[i]['id']}.png") for i in rng.choice(len(idx), min(a.n, len(idx)), replace=False)]
    sets = {"user sprites": run(sorted(glob.glob(os.path.join(a.user, "*.png"))), a.seed),
            f"{len(pj)} random": run(pj, a.seed)}
    print(f"{'injector':18s}" + "".join(f"{k + ' share':>20s}{'median px':>11s}" for k in sets))
    for i, name in D.NAMES.items():
        row = f"{i:2d} {name:15s}"
        for r in sets.values():
            v = np.array(r[i])
            row += f"{100 * (v > 0).mean():19.0f}%{np.median(v):11.0f}"
        print(row)


if __name__ == "__main__":
    main()
