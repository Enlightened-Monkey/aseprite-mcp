"""Build (clean, dirty, labels) training pairs from folders of clean pixel art.

    uv run --no-sync python training/make_dataset.py --pj <pixel-art dir> --user <test sprites dir> \
        --train 2000 --test 200

--pj is a folder with `clean/<id>.png` and `index.json` (fields id, split);
train pairs come only from its split == "train" images, test pairs only from
its split == "test" images plus every png in --user. Output (gitignored):

  <out>/<split>/shard_XXXX.npz  arrays, N pairs padded top-left to S x S (S = max crop size):
      clean, dirty (N,S,S,4 uint8), changed, line (N,S,S bool), defect (N,S,S uint8),
      hw (N,2) real crop height/width, src (N,) index into meta["<split>"]["sources"]
  <out>/meta.json               per split: pair count, per-class pairs/pixels, crop sizes, sources
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import degrade as D  # noqa: E402

SHARD = 256


def random_crop(rng, img, lo=64, hi=128, min_opaque=0.25, line=None):
    """(y0, x0, size) of a random square crop with enough art (and, if `line`
    is given, preferably some line pixels) in it, or None."""
    h, w = img.shape[:2]
    fallback = None
    for _ in range(20):
        s = min(int(rng.integers(lo, hi + 1)), h, w)
        y0, x0 = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
        n_op = int((img[y0:y0 + s, x0:x0 + s, 3] > 0).sum())
        if n_op < min_opaque * s * s:
            continue
        if line is None or line[y0:y0 + s, x0:x0 + s].sum() >= 0.01 * n_op:
            return y0, x0, s
        fallback = fallback or (y0, x0, s)
    return fallback


def load(path):
    return D.normalise(np.array(Image.open(path).convert("RGBA")))


def sources(pj, user, split):
    """(paths, labels) of the images for a split (see module docstring).

    Labels are the index ids for the first folder and `user/<i>` for the second,
    so no user file name reaches meta.json.
    """
    idx = json.load(open(os.path.join(pj, "index.json")))
    ids = [r["id"] for r in idx if r["split"] == split]
    paths = [os.path.join(pj, "clean", f"{i}.png") for i in ids]
    labels = [str(i) for i in ids]
    if split == "test":
        extra = sorted(glob.glob(os.path.join(user, "*.png")))
        paths += extra
        labels += [f"user/{i}" for i in range(len(extra))]
    return paths, labels


def work(job):
    """Make n pairs from one source image. job = (path, n, seed, args)."""
    path, n, seed, (lo, hi, density) = job
    rng = np.random.default_rng(seed)
    img = load(path)
    line = D.detect_line(img)
    pairs = []
    for _ in range(n * 5):
        if len(pairs) >= n:
            break
        c = random_crop(rng, img, lo, hi, line=line)
        if c is None:
            break
        y, x, s = c
        r = D.degrade(img[y:y + s, x:x + s], rng, line[y:y + s, x:x + s], density)
        if r["changed"].any():
            pairs.append(r)
    return pairs


def write_shard(path, pairs, srcs, size):
    n = len(pairs)
    arr = {k: np.zeros((n, size, size) + ((4,) if k in ("clean", "dirty") else ()),
                       np.uint8 if k in ("clean", "dirty", "defect") else bool)
           for k in ("clean", "dirty", "changed", "defect", "line")}
    hw = np.zeros((n, 2), np.int32)
    for i, p in enumerate(pairs):
        h, w = p["clean"].shape[:2]
        hw[i] = h, w
        for k in arr:
            arr[k][i, :h, :w] = p[k]
    np.savez_compressed(path, hw=hw, src=np.array(srcs, np.int32), **arr)


def build(split, paths, names, n, out, seed, workers, lo, hi, density):
    rng = np.random.default_rng([seed, 0 if split == "train" else 1])
    counts = np.bincount(rng.integers(0, len(paths), n), minlength=len(paths))
    seeds = rng.integers(0, 2**32, (4, len(paths)))
    results = [[] for _ in paths]
    want = counts.copy()
    with mp.Pool(workers) as pool:
        for rnd in range(4):  # top up what unusable crops left short
            jobs = [(i, (paths[i], int(c), int(seeds[rnd, i]), (lo, hi, density))) for i, c in enumerate(want) if c]
            for (i, _), res in zip(jobs, pool.map(work, [j for _, j in jobs], chunksize=1)):
                results[i] += res
            short = n - sum(len(r) for r in results)
            if short <= 0:
                break
            full = [i for i in range(len(paths)) if len(results[i]) >= counts[i]]
            want = np.bincount(rng.choice(full or range(len(paths)), short), minlength=len(paths))
    items = [(i, p) for i, res in enumerate(results) for p in res]
    items = [items[i] for i in rng.permutation(len(items))[:n]]
    os.makedirs(os.path.join(out, split), exist_ok=True)
    for old in glob.glob(os.path.join(out, split, "shard_*.npz")):
        os.remove(old)
    for k in range(0, len(items), SHARD):
        part = items[k:k + SHARD]
        write_shard(os.path.join(out, split, f"shard_{k // SHARD:04d}.npz"),
                    [p for _, p in part], [j for j, _ in part], hi)
    defect = [p["defect"] for _, p in items]
    px = np.sum([np.bincount(d.ravel(), minlength=13) for d in defect], axis=0)
    pairs_with = np.sum([np.bincount(d.ravel(), minlength=13) > 0 for d in defect], axis=0)
    frac = np.array([p["changed"].sum() / max(1, (p["clean"][..., 3] > 0).sum()) for _, p in items])
    return {"pairs": len(items), "requested": n,
            "per_class": {D.NAMES[c]: {"pairs": int(pairs_with[c]), "pixels": int(px[c])} for c in D.NAMES},
            "damage_share_pct": {"min": 100 * float(frac.min()), "p10": 100 * float(np.percentile(frac, 10)),
                                 "median": 100 * float(np.median(frac)), "p90": 100 * float(np.percentile(frac, 90)),
                                 "max": 100 * float(frac.max())},
            "crop_sizes": {str(s): int(c) for s, c in zip(*np.unique([p["clean"].shape[0] for _, p in items], return_counts=True))},
            "sources": names,
            "pairs_per_source": [len(r) for r in results]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pj", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", default="out/train_pairs")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--min-size", type=int, default=64)
    ap.add_argument("--max-size", type=int, default=128)
    ap.add_argument("--density", type=float, nargs=2, default=(0.005, 0.05), help="damaged share of opaque px (lo hi)")
    a = ap.parse_args()
    meta_path = os.path.join(a.out, "meta.json")
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for split, n in (("train", a.train), ("test", a.test)):
        if n <= 0:
            continue
        t = time.time()
        paths, names = sources(a.pj, a.user, split)
        meta[split] = build(split, paths, names, n, a.out, a.seed, a.workers, a.min_size, a.max_size, tuple(a.density))
        meta[split].update(seconds=round(time.time() - t, 1), sources_count=len(paths), seed=a.seed)
        print(f"{split}: {meta[split]['pairs']} pairs from {len(paths)} images in {meta[split]['seconds']} s")
        for k, v in meta[split]["per_class"].items():
            print(f"  {k:17s} pairs {v['pairs']:5d}  pixels {v['pixels']}")
        print("  damage share % of opaque px:", {k: round(v, 2) for k, v in meta[split]["damage_share_pct"].items()})
    json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
