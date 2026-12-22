"""Does the finisher leave a finished sprite alone and finish a rough one?

usage: python benchmarks/finish.py --reference REF.png [REF2.png ...] --rough A.png B.png C.png [--out DIR]
                                   [--conf 0.8] [--jobs N] [--timeout SEC] [--smoke]

Paths come from the command line only; nothing is read from a fixed place and
inputs are never copied. For every sprite it measures

  * each proposer step (linework.PROPOSERS, clusters.PROPOSERS: loaded when the
    module exists, skipped with a note when not): fixes and px changed at
    confidence >= --conf and at any confidence, per 1000 opaque px;
  * all those proposers together (the fixes applied on one image);
  * cleanup's pipeline (default and thorough mode), with a timeout per run;
  * the dark-edge share before / after: share of silhouette-edge pixels with
    OKLab L < 0.35 (a closed dark outline is near 1), plus the median edge L.

Pass: on EVERY reference each automatic step changes <= 25 px (at >= conf), default mode
<= 25 visible px (OKLab dE >= 2) and thorough mode <= 60 visible px in total. How many more
proposals per 1000 px each rough sprite gets than the WORST reference is reported as information.
One sheet per sprite goes to DIR: before | proposers applied | diff | cleanup | diff.
--smoke draws a reference and rough sprites procedurally (no inputs needed).
"""
import argparse
import importlib
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core, not threads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aseprite_mcp.pixelart import cleanup as CL  # noqa: E402
from aseprite_mcp.pixelart import fixes as F  # noqa: E402
from aseprite_mcp.pixelart.color import oklab  # noqa: E402

MODULES = ("linework", "clusters")
DARK_L = 0.35         # OKLab L below this on the silhouette edge = dark outline
STEP_LIMIT = 25       # px a step may change on a reference at confidence >= conf, and default mode in total
THOROUGH_LIMIT = 60   # px thorough mode may change on a reference in total
MAX_JOBS = 8
BG = (200, 203, 208)
try:
    FONT = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSans-Regular.ttf", 15)
except OSError:
    FONT = ImageFont.load_default()


def load_proposers():
    """([(name, proposer)], [notes]): every PROPOSERS entry of the step modules that exist."""
    found, notes = [], []
    for mod in MODULES:
        try:
            m = importlib.import_module(f"aseprite_mcp.pixelart.{mod}")
        except ModuleNotFoundError as e:
            if e.name != f"aseprite_mcp.pixelart.{mod}":
                raise
            notes.append(f"{mod}: module not found, skipped")
            continue
        props = getattr(m, "PROPOSERS", None)
        if not props:
            notes.append(f"{mod}: no PROPOSERS, skipped")
            continue
        items = props.items() if isinstance(props, dict) else enumerate(props)
        for key, fn in items:
            found.append((f"{mod}.{key if isinstance(key, str) else getattr(fn, '__name__', key)}", fn))
    return found, notes


def load(path):
    return np.array(Image.open(path).convert("RGBA"))


def changed(a, b):
    """Pixels whose visible value differs (transparent pixels are all equal)."""
    if a.shape != b.shape:
        return np.ones(a.shape[:2], bool)
    both_clear = (a[..., 3] == 0) & (b[..., 3] == 0)
    return (a != b).any(-1) & ~both_clear


def changed_visible(a, b, thr=2.0):
    """Like changed(), but a colour must move by OKLab distance x100 >= thr (about the first visible step)."""
    if a.shape != b.shape:
        return np.ones(a.shape[:2], bool)
    d = np.linalg.norm(oklab(a[..., :3]) - oklab(b[..., :3]), axis=-1) * 100
    return changed(a, b) & ((d >= thr) | ((a[..., 3] > 0) != (b[..., 3] > 0)))


def dark_edge(img):
    """(share of silhouette-edge pixels darker than DARK_L, median edge L); (nan, nan) without edge."""
    ctx = F.SpriteContext(img)
    lum = ctx.lab[..., 0][ctx.edge4]
    return (round(float((lum < DARK_L).mean()), 3), round(float(np.median(lum)), 3)) if lum.size else (float("nan"), float("nan"))


def measure_proposers(img, proposers, conf=0.8):
    """Per proposer {fixes, px, fixes_hi, px_hi, per1000_hi, error?} and the image with all high-confidence fixes applied."""
    ctx = F.SpriteContext(img)
    opaque = max(1, int(ctx.opaque.sum()))
    steps, every = {}, []
    for name, fn in proposers:
        try:
            fixes = F.collect(ctx, [fn])
        except Exception as e:  # a broken step must not hide the others
            steps[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        hi = [f for f in fixes if f.confidence >= conf]
        every += hi
        px = lambda fs: int(changed(img, F.apply(img, fs)[0]).sum()) if fs else 0
        steps[name] = {"fixes": len(fixes), "px": px(fixes), "fixes_hi": len(hi), "px_hi": px(hi),
                       "per1000_hi": round(1000 * len(hi) / opaque, 2)}
    return steps, F.apply(img, every)[0]


def job(task):
    """(label, kind, path or array, conf) -> result dict; kind: proposers | default | thorough."""
    label, kind, src, conf = task
    img = load(src) if isinstance(src, str) else src
    t0 = time.time()
    res = {"label": label, "kind": kind, "opaque": int((img[..., 3] > 0).sum())}
    if kind == "proposers":
        props, notes = load_proposers()
        res["steps"], out = measure_proposers(img, props, conf)
        res["notes"] = notes
    elif kind == "steps":  # each cleanup step alone: which one rewrites the sprite?
        res["cleanup_steps"] = {st: int(changed_visible(img, CL.cleanup(img, steps=(st,))[0]).sum()) for st in CL.STEPS}
        out = img
    else:
        out, _ = CL.cleanup(img, keep_details=(kind == "default"))
    res["px_changed"] = int(changed(img, out).sum())
    res["px_visible"] = int(changed_visible(img, out).sum())
    res["resized"] = list(out.shape[1::-1]) if out.shape != img.shape else None
    res["dark_before"], res["dark_after"] = dark_edge(img), dark_edge(out)
    res["sec"] = round(time.time() - t0, 1)
    return res, out


def _flat(a):
    al = a[..., 3:4] / 255.0
    return (a[..., :3] * al + np.array(BG) * (1 - al)).astype(np.uint8)


def _panel(a, s):
    return Image.fromarray(_flat(a)).resize((a.shape[1] * s, a.shape[0] * s), Image.NEAREST)


def _diff_panel(before, after, s):
    """Before, faded, with every changed pixel in magenta."""
    flat = (_flat(before) * 0.35 + np.array(BG) * 0.65).astype(np.uint8)
    if before.shape == after.shape:
        flat[changed(before, after)] = (255, 0, 200)
    return Image.fromarray(flat).resize((before.shape[1] * s, before.shape[0] * s), Image.NEAREST)


def save_sheet(path, img, cols):
    """cols: [(title, image or None, 'plain' | 'diff')]; diff panels are drawn against `img`."""
    s = max(2, min(5, 560 // max(img.shape[:2][::-1])))
    panels = [("before", _panel(img, s))]
    for title, out, kind in cols:
        if out is None:
            continue
        panels.append((title, _diff_panel(img, out, s) if kind == "diff" else _panel(out, s) if out.shape == img.shape else _panel(out, 1)))
    pad, lab = 10, 24
    sheet = Image.new("RGB", (sum(p.width for _, p in panels) + pad * (len(panels) + 1), max(p.height for _, p in panels) + lab + 2 * pad), "white")
    d, x = ImageDraw.Draw(sheet), pad
    for t, p in panels:
        d.text((x, pad), t, fill=(20, 20, 20), font=FONT)
        sheet.paste(p, (x, pad + lab))
        x += p.width + pad
    sheet.save(path)


def run(reference, rough, out_dir, conf=0.8, jobs=0, timeout=120):
    """reference: one path or a list of paths."""
    os.makedirs(out_dir, exist_ok=True)
    refs = [reference] if isinstance(reference, str) else list(reference)
    sprites = [("reference", p) for p in refs] + [("rough", p) for p in rough]
    names = []
    for role, p in sprites:
        n = os.path.splitext(os.path.basename(p))[0]
        names.append(n if n not in names else f"{role}_{n}")
    tasks = [(n, k, p, conf) for n, (_, p) in zip(names, sprites) for k in ("proposers", "default", "thorough", "steps")]
    pool = Pool(min(MAX_JOBS, jobs or os.cpu_count() or 2))
    t0 = time.time()
    pending = [(t, pool.apply_async(job, (t,))) for t in tasks]
    results = {}
    for t, r in pending:
        try:
            results[(t[0], t[1])] = r.get(timeout=max(1.0, t0 + timeout - time.time()))
        except Exception as e:  # timeout or crash: keep going, the report says so
            results[(t[0], t[1])] = ({"label": t[0], "kind": t[1], "error": f"{type(e).__name__}: {e}"}, None)
    pool.terminate()  # drops a hung cleanup; these are our own workers
    report = []
    for n, (role, p) in zip(names, sprites):
        img = load(p)
        entry = {"sprite": n, "role": role, "size": list(img.shape[1::-1]), "dark_before": dark_edge(img)}
        cols = []
        for kind, title in (("proposers", "proposers applied"), ("default", "cleanup"), ("thorough", "cleanup thorough"), ("steps", "")):
            res, out = results[(n, kind)]
            entry[kind] = res
            if out is not None and kind not in ("thorough", "steps") and (kind != "proposers" or res.get("steps")):
                cols += [(title, out, "plain"), (title + " diff", out, "diff")]
        save_sheet(os.path.join(out_dir, f"{n}_finish.png"), img, cols)
        report.append(entry)
    notes = next((r["notes"] for e in report if (r := e["proposers"]).get("notes")), [])
    json.dump({"conf": conf, "notes": notes, "sprites": report}, open(os.path.join(out_dir, "finish.json"), "w"), indent=1)
    return report, notes


def render(report, notes, conf):
    lines = [f"conf >= {conf}; dark edge = share of edge px with L < {DARK_L} (median edge L)"] + [f"note: {n}" for n in notes]
    refs = [e for e in report if e["role"] == "reference"]
    for e in report:
        d0 = e["dark_before"]
        lines.append(f"\n{e['role']:9} {e['sprite']} {e['size'][0]}x{e['size'][1]}  dark edge {d0[0]:.2f} (L {d0[1]:.2f})")
        for step, v in (e["proposers"].get("steps") or {}).items():
            if "error" in v:
                lines.append(f"  {step:28} ERROR {v['error']}")
                continue
            flag = " OVER LIMIT" if e["role"] == "reference" and v["px_hi"] > STEP_LIMIT else ""
            lines.append(f"  {step:28} fixes {v['fixes_hi']:>3}/{v['fixes']:<3} px {v['px_hi']:>4}/{v['px']:<4} per1000 {v['per1000_hi']:>6}{flag}")
        for kind in ("proposers", "default", "thorough"):
            r = e[kind]
            if "error" in r:
                lines.append(f"  {'pipeline ' + kind if kind != 'proposers' else 'all proposers':28} FAILED {r['error']}")
                continue
            if kind == "proposers" and not r.get("steps"):
                continue
            da = r["dark_after"]
            tail = f" RESIZED to {r['resized']}" if r["resized"] else ""
            lines.append(f"  {('cleanup ' + kind) if kind != 'proposers' else 'all proposers':28} px changed {r['px_changed']:>5} "
                         f"({1000 * r['px_changed'] / max(1, r['opaque']):.1f}/1000), visible dE>=2 {r['px_visible']:>4}  dark edge {d0[0]:.2f} -> {da[0]:.2f}  {r['sec']}s{tail}")
    for e in report:
        steps = e["steps"].get("cleanup_steps")
        if steps:
            lines.append(f"cleanup steps alone, visible px, {e['sprite']}: " + " ".join(f"{k}={v}" for k, v in steps.items() if v))
    for ref in refs:
        lines.append(f"\nreference {ref['sprite']} stays: " + ", ".join(f"{k} {ref[k]['px_changed']} px ({ref[k]['px_visible']} visible)" for k in ("proposers", "default", "thorough")
                                                                  if "px_changed" in ref[k] and (k != "proposers" or ref[k].get("steps"))))
    worst = max((_rate(e) for e in refs), default=0.0)
    for e in report:
        if e["role"] == "rough" and e["proposers"].get("steps"):
            lines.append(f"info: rough {e['sprite']} gets {_rate(e):.2f} proposals/1000 px; the worst reference {worst:.2f}")
    return "\n".join(lines)


def _rate(e):
    """Proposals per 1000 opaque px at confidence >= conf, all steps added."""
    return sum(v.get("per1000_hi", 0) for v in (e["proposers"].get("steps") or {}).values())


def problems(report, notes=()):
    """What fails the run: an unmeasured proposer module, any error/timeout, and on every reference a step over
    STEP_LIMIT px, default mode over STEP_LIMIT or thorough mode over THOROUGH_LIMIT visible px.
    (Proposals per 1000 px on rough sprites are information, not a pass criterion.)"""
    out = [f"not measured: {n}" for n in notes if "skipped" in n]
    for e in report:
        for kind in ("proposers", "default", "thorough", "steps"):
            if "error" in e[kind]:
                out.append(f"{e['sprite']}: {kind} failed: {e[kind]['error']}")
        if "error" not in e["proposers"] and not e["proposers"].get("steps"):
            out.append(f"{e['sprite']}: no proposer was measured")
        for step, v in (e["proposers"].get("steps") or {}).items():
            if "error" in v:
                out.append(f"{e['sprite']}: {step} failed: {v['error']}")
            elif e["role"] == "reference" and v["px_hi"] > STEP_LIMIT:
                out.append(f"{e['sprite']}: {step} changes {v['px_hi']} px (limit {STEP_LIMIT})")
        if e["role"] == "reference":
            for kind, limit in (("default", STEP_LIMIT), ("thorough", THOROUGH_LIMIT)):
                if e[kind].get("px_visible", 0) > limit:
                    out.append(f"{e['sprite']}: {kind} mode changes {e[kind]['px_visible']} visible px (limit {limit})")
    return out


def smoke_inputs(out_dir):
    """Procedural stand-ins: a reference (clean base) and rough versions of two other bases."""
    from benchmarks import defects as D
    from benchmarks import rough as R
    d = os.path.join(out_dir, "inputs")
    os.makedirs(d, exist_ok=True)
    ref = D.BASES["orb"]()
    paths = [os.path.join(d, "ref.png")] + [os.path.join(d, f"rough_{b}.png") for b in ("shapes", "bean")]
    imgs = [ref] + [R.rough_mix(D.BASES[b](), np.random.default_rng(11))[0] for b in ("shapes", "bean")]
    for p, a in zip(paths, imgs):
        Image.fromarray(a, "RGBA").save(p)
    return paths[0], paths[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", nargs="+", default=[], help="finished sprites: steps should change ~nothing on each")
    ap.add_argument("--rough", nargs="+", default=[], help="rough sprites of the same kind")
    ap.add_argument("--out", default="out/finish")
    ap.add_argument("--conf", type=float, default=0.8)
    ap.add_argument("--jobs", type=int, default=0, help=f"workers (default: all cores, at most {MAX_JOBS})")
    ap.add_argument("--timeout", type=float, default=120, help="seconds for the whole run before a cleanup counts as hung")
    ap.add_argument("--smoke", action="store_true", help="procedural inputs, 30 s timeout")
    a = ap.parse_args()
    if a.smoke:
        ref, a.rough = smoke_inputs(a.out)
        a.reference = [ref]
        a.timeout = min(a.timeout, 30)
    if not a.reference or not a.rough:
        ap.error("--reference and --rough are required (or use --smoke)")
    report, notes = run(a.reference, a.rough, a.out, a.conf, a.jobs, a.timeout)
    print(render(report, notes, a.conf))
    print(f"\nsheets and finish.json -> {a.out}")
    bad = problems(report, notes)
    for b in bad:
        print("FAIL " + b, file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
