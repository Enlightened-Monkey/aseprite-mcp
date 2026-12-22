"""Measure the linter and cleanup on injected defects, built so it cannot flatter the code.

usage: python benchmarks/run_defects.py [OUT_DIR] [--seeds 10] [--groups defects,rough,controls]
                                        [--bases orb,shapes,bean] [--jobs N] [--sheets] [--smoke]

Cases: clean base x injector (benchmarks/defects.py, benchmarks/rough.py) x seed
(7..16 by default). Every metric is reported as mean / p10 / p95 over bases x seeds.

  fix_valid   share of defect pixels repaired in ANY legal way, judged per site in a
              5x5 window: restored exactly, or something changed there AND the expected
              lint checks raise no new flag AND ink count is within 1 of the truth AND the
              silhouette moved <= 1 px AND the ink line is within 1 px (Hausdorff) of the
              truth. A defect that flipped alpha must get its alpha back. Defects with no
              lint check (holes, foreign patches) only count when restored exactly. Doing
              nothing and erasing the line both score 0.
  fix_exact   restored to the clean colour (diagnostic only; a right repair can differ)
  harm_delta  pixels that were fine and are now wrong (alpha flips count 3x), minus the
              same count for cleanup run on the clean sprite
  harm_far    the same harm more than 3 px from any defect pixel (collateral damage);
              `harm_far_zero` is the share of cases where it is 0
  detect_*    share of defect pixels within 1 px of a lint warning / any issue (diagnostic);
              false_flags = warning pixels away from the damage
Metrics with suffix _aggr are for cleanup(keep_details=False). "resolved" is gone: erasing
a defect's neighbourhood also "resolves" it.

Negative controls (benchmarks/defects.py CONTROLS plus the clean bases): drawn
procedurally, deliberate styles; reported as pixels changed by cleanup (0 is right).
--smoke: one base, 2 seeds, under a minute. Workers: at most 8.
"""
import argparse
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core, not threads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aseprite_mcp.pixelart import cleanup as CL  # noqa: E402
from aseprite_mcp.pixelart import lint as L  # noqa: E402
from aseprite_mcp.pixelart.color import oklab  # noqa: E402
from aseprite_mcp.pixelart.style import analyze_style  # noqa: E402
from benchmarks import defects as D  # noqa: E402
from benchmarks import rough as R  # noqa: E402

BG = (200, 203, 208)
TRAITS = {"pillow", "dither_small", "mixed_blacks"}  # judged as a whole, not pixel by pixel
WHOLE = {"soft_alpha", "upscale_blur"}               # every pixel is touched: score the whole image
STRICT = 1.0                                         # OKLab x100 below which a colour counts as restored
FAR = 3                                              # harm_far: px from any defect pixel
SEEDS0 = 7
MAX_JOBS = 8
try:
    FONT = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSans-Regular.ttf", 16)
except OSError:
    FONT = ImageFont.load_default()


# ---------------------------------------------------------------- image maths

def same(a, b, thr=5.0):
    """Per pixel: visually the same (both clear, or both opaque and OKLab distance x100 < thr)."""
    ca, cb = a[..., 3] > 0, b[..., 3] > 0
    d = np.linalg.norm(oklab(a[..., :3]) - oklab(b[..., :3]), axis=-1) * 100
    return (~ca & ~cb) | (ca & cb & (d < thr) & (np.abs(a[..., 3].astype(int) - b[..., 3]) < 40))


def box(mask, r):
    """Count of True pixels in the (2r+1)^2 window around every pixel (clipped at the border)."""
    h, w = mask.shape
    c = np.pad(mask.astype(np.int32), ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]


def dilate(mask, r):
    return box(mask, r) > 0


def flagged(issues, checks=None, severity=None):
    """Pixels flagged by issues of the given checks / severity as a set of (x, y)."""
    return {tuple(p) for i in issues if checks is None or i["check"] in checks
            if severity in (None, i["severity"]) for p in i["pixels"]}


def _mask_of(points, shape):
    m = np.zeros(shape, bool)
    for x, y in points:
        m[y, x] = True
    return m


def ink_of(img):
    return D._ink_mask(img)


# -------------------------------------------------------------------- metrics

def fix_valid_map(bad, res, clean, new_flags, checks):
    """Per pixel: is the 5x5 window around it legally repaired (see module docstring)?"""
    # Noise-like defects stay under the "looks the same" threshold, so restoring and acting use a strict one.
    exact = same(res, clean, STRICT)
    acted = box(~same(res, bad, STRICT), 2) >= 1
    ink_r, ink_c = ink_of(res), ink_of(clean)
    ok = (box(new_flags, 2) == 0) & (np.abs(box(ink_r, 2) - box(ink_c, 2)) <= 1) \
        & (box((res[..., 3] > 0) != (clean[..., 3] > 0), 2) <= 1) \
        & (box(ink_r & ~dilate(ink_c, 1), 2) == 0) & (box(ink_c & ~dilate(ink_r, 1), 2) == 0)
    # A defect that flipped alpha must get that pixel's alpha back, whatever else is quiet.
    flipped = (bad[..., 3] > 0) != (clean[..., 3] > 0)
    alpha_back = ~flipped | ((res[..., 3] > 0) == (clean[..., 3] > 0))
    return exact | (bool(checks) & acted & ok & alpha_back)


def harm_map(res, clean, bad, mask):
    """Weight per pixel that was right in `bad` (and not a defect pixel) and is wrong in `res`."""
    flip = (res[..., 3] > 0) != (clean[..., 3] > 0)
    return np.where(same(bad, clean) & ~mask & ~same(res, clean), np.where(flip, 3, 1), 0)


def _clean_pass(img, aggressive):
    """The pipeline under test: one place to point at a new one."""
    st = analyze_style(img)
    return CL.cleanup(img, style=st, keep_details=not aggressive)[0]


@lru_cache(maxsize=None)
def _floor(base, aggressive):
    """Harm weights of cleanup run on the clean sprite itself: the floor harm_delta subtracts."""
    clean = D.BASES[base]()
    res = _clean_pass(clean, aggressive)
    flip = (res[..., 3] > 0) != (clean[..., 3] > 0)
    return np.where(~same(res, clean), np.where(flip, 3, 1), 0)


@lru_cache(maxsize=None)
def _clean_issues(base):
    return L.lint(D.BASES[base]())


def _injector(group, name):
    if name == "rough_mix":
        return R.rough_mix, sorted({c for _, e in R.ROUGH.values() for c in e})
    return (D.DEFECTS if group == "defects" else R.ROUGH)[name]


def run_case(task):
    """One (group, base, defect, seed) -> metrics row."""
    group, base, name, seed = task
    inject, expected = _injector(group, name)
    clean = D.BASES[base]()
    bad, mask = inject(clean, np.random.default_rng(seed))
    row = {"group": group, "base": base, "defect": name, "seed": seed}
    t0 = time.time()
    results = {m: _clean_pass(bad, m == "aggr") for m in ("default", "aggr")}
    if mask is None or name in WHOLE or bad.shape != clean.shape:
        for m, suffix in (("default", ""), ("aggr", "_aggr")):
            res = results[m]
            row["fix_valid" + suffix] = float(same(res, clean).mean()) if res.shape == clean.shape else 0.0
        row["defect_px"] = int(mask.sum()) if mask is not None else None
        row["sec"] = round(time.time() - t0, 1)
        return row
    n = int(mask.sum())
    row["defect_px"] = n
    if n == 0:
        return {**row, "skipped": "injector found no site"}
    iss, floor_iss = L.lint(bad), _clean_issues(base)
    seen = {bad.tobytes(): iss}   # lint is slow on noisy art: never lint the same pixels twice

    def lint_of(img):
        key = img.tobytes()
        if key not in seen:
            seen[key] = L.lint(img)
        return seen[key]

    warn, anyf = flagged(iss, severity="warning"), flagged(iss)
    row["detect_warn"] = round(float((box(_mask_of(warn, mask.shape), 1) > 0)[mask].sum() / n), 3) if expected else None
    row["detect_any"] = round(float((box(_mask_of(anyf, mask.shape), 1) > 0)[mask].sum() / n), 3) if expected else None
    near = dilate(mask, 1)
    row["false_flags"] = sum(1 for x, y in warn if not near[y, x])
    far = ~dilate(mask, FAR)
    for m, suffix in (("default", ""), ("aggr", "_aggr")):
        res = results[m]
        if res.shape != clean.shape:  # the grid step resized a sprite already at 1x: nothing is right any more
            row.update({"fix_valid" + suffix: 0.0, "fix_exact" + suffix: 0.0, "resized" + suffix: True,
                        "harm_delta" + suffix: 3 * int((clean[..., 3] > 0).sum()), "harm_far" + suffix: 3 * int((clean[..., 3] > 0).sum())})
            continue
        w = harm_map(res, clean, bad, mask)
        floor = np.where(mask, 0, _floor(base, m == "aggr"))
        row["harm_delta" + suffix] = int(w.sum() - floor.sum())
        row["harm_far" + suffix] = int(w[far].sum())
        row["fix_exact" + suffix] = round(float(same(res, clean, STRICT)[mask].mean()), 3)
        res_iss = lint_of(res)
        new = flagged(res_iss, expected) - flagged(floor_iss, expected)
        if name in TRAITS:
            sil = ((res[..., 3] > 0) & (clean[..., 3] > 0)).sum() / max(1, ((res[..., 3] > 0) | (clean[..., 3] > 0)).sum())
            gone = not any(i["check"] in expected for i in res_iss) or any(i["check"] in expected for i in floor_iss)
            valid = float(gone and sil >= 0.99 and bool((~same(res, bad, STRICT)).any()))
        else:
            valid = float(fix_valid_map(bad, res, clean, _mask_of(new, mask.shape), expected)[mask].mean())
        row["fix_valid" + suffix] = round(valid, 3)
    row["sec"] = round(time.time() - t0, 1)
    return row


def control_case(name):
    """Pixels cleanup changes on a deliberate style (0 is right)."""
    img = (D.CONTROLS | D.BASES)[name]()
    row = {"group": "controls", "defect": name, "opaque": int((img[..., 3] > 0).sum())}
    for m in ("default", "aggr"):
        res = _clean_pass(img, m == "aggr")
        if res.shape != img.shape:  # the grid step resized a sprite that was already at 1x: everything is harm
            row[f"changed_{m}"], row[f"flips_{m}"], row[f"resized_{m}"] = row["opaque"], row["opaque"], list(res.shape[1::-1])
            continue
        row[f"changed_{m}"] = int((~same(res, img)).sum())
        row[f"flips_{m}"] = int(((res[..., 3] > 0) != (img[..., 3] > 0)).sum())
    row["warn_px"] = len(flagged(L.lint(img), severity="warning"))
    return row


# ------------------------------------------------------------------- report

METRICS = ["fix_valid", "fix_exact", "harm_delta", "harm_far", "detect_warn", "false_flags",
           "fix_valid_aggr", "harm_delta_aggr", "harm_far_aggr"]


def stats(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return None
    return {"mean": round(float(np.mean(v)), 3), "p10": round(float(np.percentile(v, 10)), 3),
            "p95": round(float(np.percentile(v, 95)), 3), "n": len(v)}


def aggregate(rows):
    """{group: {defect: {metric: {mean, p10, p95, n}, harm_far_zero}}} over all bases and seeds."""
    out = {}
    for r in rows:
        if r["group"] == "controls" or r.get("skipped"):
            continue
        out.setdefault(r["group"], {}).setdefault(r["defect"], []).append(r)
    agg = {}
    for g, byd in out.items():
        agg[g] = {}
        for d, rs in byd.items():
            agg[g][d] = {k: s for k in METRICS if (s := stats(rs, k))}
            agg[g][d]["cases"] = len(rs)
            hf = [r["harm_far"] == 0 for r in rs if "harm_far" in r]
            agg[g][d]["resized"] = sum(bool(r.get("resized") or r.get("resized_aggr")) for r in rs)
            if hf:
                agg[g][d]["harm_far_zero"] = round(float(np.mean(hf)), 3)
    return agg


def render(agg, controls):
    lines = []
    for g, byd in agg.items():
        lines.append(f"\n[{g}]  fix_valid mean/p10 | harm_delta mean/p95 | harm_far p95, share==0 | fix_exact | detect_warn   (thorough: fix_valid, harm_far p95)")
        for d, a in byd.items():
            f = lambda k, *fs: "/".join(f"{a[k][x]:g}" for x in fs) if k in a else "-"
            lines.append(f"{d:20} {f('fix_valid', 'mean', 'p10'):>10} | {f('harm_delta', 'mean', 'p95'):>9} | "
                         f"{f('harm_far', 'p95'):>4} {a.get('harm_far_zero', '-'):>5} | {f('fix_exact', 'mean'):>5} | "
                         f"{f('detect_warn', 'mean'):>5}   ({f('fix_valid_aggr', 'mean')}, {f('harm_far_aggr', 'p95')})"
                         + (f"  RESIZED in {a['resized']} cases" if a.get("resized") else ""))
    if controls:
        lines.append("\n[controls]  px changed by cleanup (default / thorough), alpha flips, warning px on the input")
        for c in controls:
            lines.append(f"{c['defect']:20} {c['changed_default']:>4} / {c['changed_aggr']:<4} flips {c['flips_default']}/{c['flips_aggr']}"
                         f"   warn_px {c['warn_px']}   (of {c['opaque']} px)"
                         + "".join(f"  RESIZED({m}) to {c['resized_' + m]}" for m in ("default", "aggr") if "resized_" + m in c))
    return "\n".join(lines)


def _flat(a):
    al = a[..., 3:4] / 255.0
    return (a[..., :3] * al + np.array(BG) * (1 - al)).astype(np.uint8)


def _panel(a, s, boxes=()):
    im = Image.fromarray(_flat(a)).resize((a.shape[1] * s, a.shape[0] * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for (x, y), c in boxes:
        d.rectangle([x * s, y * s, x * s + s - 1, y * s + s - 1], outline=c, width=max(1, s // 4))
    return im


def save_sheet(task, path, s=8):
    """clean | damaged (defect pixels boxed) | default | thorough; boxes: green fixed, red not, pink new harm."""
    group, base, name, seed = task
    clean = D.BASES[base]()
    bad, mask = _injector(group, name)[0](clean, np.random.default_rng(seed))
    if mask is None or bad.shape != clean.shape:
        return
    panels = [("clean", _panel(clean, s)), (f"damaged ({int(mask.sum())} px)", _panel(bad, s, [((x, y), (255, 0, 200)) for y, x in zip(*np.nonzero(mask))]))]
    for m, label in (("default", "cleanup"), ("aggr", "cleanup thorough")):
        res = _clean_pass(bad, m == "aggr")
        if res.shape != clean.shape:
            panels.append((f"{label}: RESIZED to {res.shape[1]}x{res.shape[0]}", _panel(res, max(1, s // 2))))
            continue
        ok, was_ok = same(res, clean), same(bad, clean)
        boxes = [((x, y), (0, 170, 0) if ok[y, x] else (230, 0, 0)) for y, x in zip(*np.nonzero(mask))]
        boxes += [((x, y), (255, 0, 200)) for y, x in zip(*np.nonzero(was_ok & ~ok & ~mask))]
        panels.append((label, _panel(res, s, boxes)))
    pad, lab = 12, 26
    out = Image.new("RGB", (sum(p.width for _, p in panels) + pad * (len(panels) + 1), max(p.height for _, p in panels) + lab + 2 * pad), "white")
    d, x = ImageDraw.Draw(out), pad
    for t, p in panels:
        d.text((x, pad), t, fill=(20, 20, 20), font=FONT)
        out.paste(p, (x, pad + lab))
        x += p.width + pad
    out.save(path)


def build_tasks(groups, bases, seeds):
    tasks = []
    for g in ("defects", "rough"):
        if g in groups:
            names = list(D.DEFECTS) if g == "defects" else list(R.ROUGH) + ["rough_mix"]
            tasks += [(g, b, n, s) for n in names for b in bases for s in seeds]
    # Slowest first (colour noise makes lint quadratic) so the pool is not left waiting on one case.
    tasks.sort(key=lambda t: t[2] not in ("colour_noise", "colour_noise_patch"))
    return tasks


def run(out_dir, seeds=10, groups=("defects", "rough", "controls"), bases=None, jobs=0, sheets=False):
    os.makedirs(out_dir, exist_ok=True)
    bases = bases or list(D.BASES)
    seed_list = range(SEEDS0, SEEDS0 + seeds)
    tasks = build_tasks(groups, bases, seed_list)
    jobs = min(MAX_JOBS, jobs or os.cpu_count() or 2)
    ctl = list(D.CONTROLS) + bases if "controls" in groups else []
    with Pool(jobs) as pool:
        ctl_res = pool.map_async(control_case, ctl) if ctl else None
        rows = pool.map(run_case, tasks, chunksize=1)
        controls = ctl_res.get() if ctl_res else []
        if sheets:
            os.makedirs(f"{out_dir}/sheets", exist_ok=True)
            pool.starmap(save_sheet, [(t, f"{out_dir}/sheets/{t[1]}_{t[2]}.png") for t in tasks
                                      if t[3] == SEEDS0 and t[1] == bases[0]])
    agg = aggregate(rows)
    json.dump({"rows": rows + controls, "aggregate": agg}, open(f"{out_dir}/results.json", "w"), indent=1)
    return agg, controls, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", default="out/defects")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--groups", default="defects,rough,controls")
    ap.add_argument("--bases", default=",".join(D.BASES))
    ap.add_argument("--jobs", type=int, default=0, help=f"workers (default: all cores, at most {MAX_JOBS})")
    ap.add_argument("--sheets", action="store_true", help="write a clean|damaged|cleanup sheet per defect (orb, first seed)")
    ap.add_argument("--smoke", action="store_true", help="one base, 2 seeds: finishes in under a minute")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.bases = 2, "orb"
    t0 = time.time()
    agg, controls, rows = run(a.out_dir, a.seeds, tuple(a.groups.split(",")), a.bases.split(","), a.jobs, a.sheets)
    print(render(agg, controls))
    print(f"\n{len(rows)} cases, {len(controls)} controls, {time.time() - t0:.0f}s -> {a.out_dir}/results.json")


if __name__ == "__main__":
    main()
