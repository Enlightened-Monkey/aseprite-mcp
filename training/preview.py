"""Preview sheet of random training pairs: clean | dirty | changed overlay (colour = defect class).

    uv run --no-sync python training/preview.py [--data out/train_pairs] [--split train] [-k 8] [--seed 0] [--zoom 6]

Writes <data>/preview_<split>_<seed>.png.
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import degrade as D  # noqa: E402

COLOURS = np.array([(0, 0, 0), (255, 60, 60), (255, 150, 0), (255, 235, 0), (120, 220, 0), (0, 200, 90), (0, 210, 210),
                    (60, 130, 255), (150, 80, 255), (255, 80, 220), (255, 255, 255), (150, 90, 40), (120, 120, 120)], np.uint8)


def tile(clean, dirty, defect, zoom):
    """Three zoomed panels side by side: clean, dirty, the defect overlay on a dimmed clean image."""
    bg = np.where((clean[..., 3] > 0)[..., None], 90 + clean[..., :3] // 3, 40).astype(np.uint8)
    over = np.where((defect > 0)[..., None], COLOURS[defect], bg)
    panels = []
    for a in (clean, dirty):
        base = np.full(a.shape[:2] + (3,), (60, 60, 70), np.uint8)
        panels.append(np.where((a[..., 3] > 0)[..., None], a[..., :3], base))
    panels.append(over)
    return np.concatenate([np.kron(p, np.ones((zoom, zoom, 1), np.uint8)) for p in panels], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="out/train_pairs")
    ap.add_argument("--split", default="train")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zoom", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    shards = sorted(glob.glob(os.path.join(a.data, a.split, "shard_*.npz")))
    z = np.load(shards[int(rng.integers(len(shards)))])
    rows = []
    for i in rng.choice(len(z["hw"]), min(a.k, len(z["hw"])), replace=False):
        h, w = z["hw"][i]
        t = tile(z["clean"][i, :h, :w], z["dirty"][i, :h, :w], z["defect"][i, :h, :w], a.zoom)
        classes = [D.NAMES[c] for c in np.unique(z["defect"][i]) if c]
        im = Image.fromarray(t)
        ImageDraw.Draw(im).text((3, 3), ", ".join(classes), fill=(255, 255, 255))
        rows.append(np.array(im))
    W = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 6), (0, W - r.shape[1]), (0, 0))) for r in rows])
    out = os.path.join(a.data, f"preview_{a.split}_{a.seed}.png")
    Image.fromarray(sheet).save(out)
    print(out, sheet.shape)


if __name__ == "__main__":
    main()
