"""Pixel-art craft tools: linting, readability views, colour helpers, guide.

The algorithms live in aseprite_mcp.pixelart (pure Python); these tools read
pixels out of Aseprite, run them, and hand back JSON plus an image the agent
can look at.
"""
import io
import json
import os
from collections import Counter

from mcp.server.fastmcp import Image

from .. import mcp
from ..core import pixels
from ..core.params import ListText
from ..core.commands import reject_traversal, missing
from ..pixelart import color as C
from ..pixelart import lint as L
from ..pixelart import render

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "knowledge")


def _png(im) -> Image:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return Image(data=buf.getvalue(), format="png")


def _png_path(path: str) -> str:
    return path if path.lower().endswith(".png") else path + ".png"


def _out_error(path: str, *sources: str) -> str | None:
    """The reason a picture may not be saved at `path` (checked before anything else is written), or None."""
    if not path:
        return None
    err = reject_traversal(path)
    if err:
        return err
    path = _png_path(path)
    if any(s and os.path.realpath(s) == os.path.realpath(path) for s in sources):
        return f"Failed: output_path {path} is an input file; pick another path (the picture would replace it)"
    there = full = os.path.abspath(path)
    if os.path.isdir(full):
        return f"Failed to save the picture: cannot write {path}: it is a folder"
    while not os.path.exists(there):   # the nearest existing ancestor decides whether the rest can be made
        there = os.path.dirname(there)
    if (there != full and not os.path.isdir(there)) or not os.access(there, os.W_OK):
        return f"Failed to save the picture: cannot write {path}: {there} is not a writable folder or file"
    return None


def _save(im, path: str, *sources: str) -> str | None:
    """Save an image when a path is given; returns an error message or None.

    sources: input files the picture must never replace (the same file under another spelling counts)."""
    err = _out_error(path, *sources)
    if err or not path:
        return err
    path = _png_path(path)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        im.save(path)
    except OSError as e:
        return f"Failed to save the picture: cannot write {path}: {e.strerror or e}"
    return None


def _split(value: str) -> list[str] | None:
    items = [v.strip() for v in (value or "").split(",") if v.strip()]
    return items or None


@mcp.tool()
async def lint_pixel_art(
    filename: str,
    frame_index: int = 1,
    layer_name: str = "",
    checks: ListText = "",
    line_colors: ListText = "",
    overlay_path: str = "",
    max_pixels: int = 40,
    respect_style: bool = False,
    detail: str = "auto",
):
    """Check a frame for common pixel-art mistakes and show where they are.

    Run after each drawing pass and fix what it reports. Checks:
    - orphans: stray single pixels (floating ones are warnings; single pixels
      inside the sprite are info, since an eye or shine pixel can be deliberate)
    - l_corners: doubled corner pixels that thicken 1-px lines (fix: delete them)
    - jaggies: line steps that break the staircase rhythm (straight lines need
      equal steps; curves need step lengths that change gradually)
    - banding: shading/AA bands that copy a neighbouring staircase step for step
    - pillow_shading: shading that brightens toward the centre from every edge
    - colors: too many colours for the size, near-duplicate colours, pure black
    - dither: checker dithering on a small sprite
    - outer_aa: lighter pixels outside the outline against transparency

    Line checks apply to line colours only (the outline colour and thin dark
    lines, auto-detected); pass line_colors to choose them yourself.
    Upscaled art (e.g. imported at 3x) is detected and analysed at 1x.

    Args:
        filename: Aseprite file to read
        frame_index: Frame to check, starting at 1
        layer_name: Check only this layer (default: everything visible)
        checks: Comma-separated subset of the checks above (default: all)
        line_colors: Comma-separated hex colours to treat as lines (default: auto)
        overlay_path: Optional path to also save the marked-up PNG
        max_pixels: Max coordinates listed per issue (default 40)
        respect_style: Recognise the style first (analyze_style) and skip
            findings that are part of it: pure black in a black-outline
            style, dither on a large deliberately dithered sprite, light
            edge pixels of a selective outline
        detail: "summary" = per rule the count, the number of places and the
            worst 5 places (x, y, pixels, box); "full" = every issue with its
            pixel list (up to max_pixels); "auto" (default) = full unless that
            report would exceed 4 KB, then summary. Every coordinate is an
            opaque pixel of the sprite.

    Returns:
        JSON report (pixel coordinates are sprite x,y) and an overlay image
        with each flagged pixel boxed (colour per check).
    """
    if detail not in ("auto", "summary", "full"):
        return "Invalid detail: use auto, summary or full"
    try:
        img = pixels.read_image(filename, frame_index, layer_name)
        scale = L.detect_scale(img)
        work = L.downscale(img, scale)
        names = _split(checks)
        skipped = {}
        if respect_style:
            from ..pixelart.style import analyze_style as _analyze
            style = _analyze(work)
            skipped = style["lint"]["skipped"]
            if names is None:
                names = style["lint"]["checks"]
        issues = L.lint(work, names, _split(line_colors))
        if "colors.pure_black" in skipped:
            issues = [i for i in issues if i["check"] != "pure_black"]
    except ValueError as e:
        return f"Failed to lint: {e}"

    report = {
        "size": [int(work.shape[1]), int(work.shape[0])],
        "warnings": sum(i["severity"] == "warning" for i in issues),
        "info": sum(i["severity"] == "info" for i in issues),
        "issues": [{
            "check": i["check"], "severity": i["severity"], "message": i["message"],
            "count": len(i["pixels"]), "pixels": i["pixels"][:max(0, max_pixels)],
        } for i in issues],
    }
    if detail == "summary" or (detail == "auto" and len(json.dumps(report)) > 4096):
        report["issues"] = L.summarize(issues)
        report["detail"] = 'summary; detail="full" lists the pixels of every issue'
    if scale > 1:
        report["note"] = f"Image is pixel art upscaled {scale}x; analysed at 1x (coordinates are 1x)."
    if skipped:
        report["skipped_for_style"] = skipped
    if not issues:
        report["summary"] = "No issues found."
        return json.dumps(report)
    overlay = render.lint_overlay(work, issues)
    err = _save(overlay, overlay_path)
    if err:
        return err
    if overlay_path:
        report["overlay_path"] = overlay_path
    return [json.dumps(report), _png(overlay)]


@mcp.tool()
async def readability_preview(
    filename: str,
    frame_index: int = 1,
    layer_name: str = "",
    output_path: str = "",
):
    """Show a frame the way viewers will see it, to judge readability.

    Returns one contact sheet: true size (1x, 2x), zoomed, blurred (as seen
    from a distance; blobs and banding show up here), silhouette (must read
    as the subject on its own), value-only greyscale (checks light/dark
    structure), and the sprite on light, mid and dark backgrounds. Look at it
    after every major pass: if something is unclear at 1x it is unclear.

    Args:
        filename: Aseprite file to read
        frame_index: Frame to show, starting at 1
        layer_name: Show only this layer (default: everything visible)
        output_path: Optional path to also save the sheet as PNG
    """
    try:
        img = pixels.read_image(filename, frame_index, layer_name)
    except ValueError as e:
        return f"Failed to render preview: {e}"
    img = L.downscale(img, L.detect_scale(img))
    sheet = render.readability_sheet(img)
    err = _save(sheet, output_path)
    if err:
        return err
    text = f"Readability sheet for frame {frame_index} ({img.shape[1]}x{img.shape[0]})"
    if output_path:
        text += f", saved to {output_path}"
    return [text, _png(sheet)]


@mcp.tool()
async def shade_color(color: str, direction: str = "shadow", steps: int = 1) -> str:
    """Get a shadow or highlight of a colour, with hue shifting.

    shadow: hue turns toward violet, saturation drops a little, value drops
    about 22 per step. highlight: hue turns toward yellow, value rises about
    15 per step. Use for quick shading decisions; for a full material use
    generate_color_ramp.

    Args:
        color: Hex colour, e.g. "#D04648"
        direction: "shadow" or "highlight"
        steps: How many steps away from the colour (1-6)

    Returns:
        JSON array of hex colours, one per step, moving away from the input.
    """
    if not 1 <= steps <= 6:
        return "steps must be between 1 and 6"
    try:
        rgb = C.hex_to_rgb(color)
        return json.dumps([C.rgb_to_hex(C.shade(rgb, direction, k)) for k in range(1, steps + 1)])
    except ValueError as e:
        return str(e)


def _colour_counts(img) -> list[tuple[tuple[int, int, int], int]]:
    opaque = img[..., 3] > 0
    counts = Counter(map(tuple, img[opaque][:, :3].tolist()))
    return [(tuple(int(v) for v in rgb), n) for rgb, n in counts.items()]


@mcp.tool()
async def suggest_outline_color(filename: str, frame_index: int = 1, layer_name: str = "") -> str:
    """Suggest a tinted near-black outline colour that suits the sprite.

    Pure black outlines look flat; a dark plum, brown or teal tuned to the
    sprite's own dark shades looks richer. Pass the result to outline_cel /
    outline_native or use it for line art.

    Args:
        filename: Aseprite file to read
        frame_index: Frame to sample, starting at 1
        layer_name: Sample only this layer (default: everything visible)
    """
    try:
        img = pixels.read_image(filename, frame_index, layer_name)
    except ValueError as e:
        return f"Failed to suggest outline colour: {e}"
    rgb = C.suggest_outline(_colour_counts(img))
    h, s, v = C.rgb_to_hsv(rgb)
    return json.dumps({"color": C.rgb_to_hex(rgb), "h": round(h), "s": round(s), "v": round(v)})


@mcp.tool()
async def analyze_palette(filename: str, frame_index: int = 1, layer_name: str = "") -> str:
    """Review the colours a frame actually uses.

    Reports colour count against a budget for the sprite's height,
    near-duplicate colours (merge them), pure black, and every pair of
    touching colours that looks like a shading step, with its hue shift:
    "ok" (lighter step turns toward yellow), "flat" (no hue shift: shading
    by brightness only, looks dull) or "reversed" (lighter step turns away
    from yellow, e.g. shadows pushed toward green/yellow).

    Args:
        filename: Aseprite file to read
        frame_index: Frame to analyse, starting at 1
        layer_name: Analyse only this layer (default: everything visible)
    """
    try:
        img = pixels.read_image(filename, frame_index, layer_name)
    except ValueError as e:
        return f"Failed to analyse palette: {e}"
    img = L.downscale(img, L.detect_scale(img))
    counts = _colour_counts(img)
    rows = (img[..., 3] > 0).any(axis=1).nonzero()[0]
    height = int(rows[-1] - rows[0] + 1) if rows.size else 0
    pairs = L.shading_pairs(img)
    verdicts = Counter(p["verdict"] for p in pairs)
    color_issues = L.check_colors(img)
    report = {
        "unique_colors": len(counts),
        "sprite_height": height,
        "budget": C.palette_budget(height),
        "colors": [{"color": C.rgb_to_hex(rgb), "count": n}
                   for rgb, n in sorted(counts, key=lambda c: -c[1])][:32],
        "shading_pairs": {"ok": verdicts["ok"], "flat": verdicts["flat"],
                          "reversed": verdicts["reversed"]},
        "problem_pairs": [p for p in pairs if p["verdict"] != "ok"][:12],
        "issues": [{"check": i["check"], "severity": i["severity"], "message": i["message"]}
                   for i in color_issues],
    }
    return json.dumps(report)


def _topics() -> list[str]:
    return sorted(f[:-3] for f in os.listdir(KNOWLEDGE_DIR) if f.endswith(".md"))


def read_guide(topic: str) -> str:
    topic = (topic or "core").strip().lower()
    if topic not in _topics():
        return f"Unknown topic '{topic}'. Available: {', '.join(_topics())}"
    with open(os.path.join(KNOWLEDGE_DIR, f"{topic}.md"), encoding="utf-8") as f:
        return f.read()


@mcp.tool()
async def pixel_art_guide(topic: str = "core") -> str:
    """Pixel-art technique guide: rules of thumb with concrete numbers.

    Read "core" first, then the topic you are about to work on. Topics:
    core, workflow, composition, characters, construction, style, lineart, antialiasing, color,
    readability, dithering, perspective, cleanup, subpixel, animation.

    Args:
        topic: Guide topic (default "core")
    """
    return read_guide(topic)


@mcp.resource("pixelart://guide/{topic}")
def guide_resource(topic: str) -> str:
    """Pixel-art technique guide for one topic (see pixel_art_guide)."""
    return read_guide(topic)


# ------------------------------------------------- style and clean-up

_ASE_EXT = (".aseprite", ".ase")


def _load_any(filename: str, frame_index: int, layer_name: str, remove_background: bool, force_background: bool = False):
    """Pixels from an Aseprite file or a plain image (png/gif/jpg/bmp/webp).

    For plain images without transparency whose four corners share one
    colour, that colour is made transparent by flood fill from the border
    (when remove_background is true), unless it covers more than 60% and meets
    art at the border, or over 90% (force_background clears it regardless).
    """
    if filename.lower().endswith(_ASE_EXT):
        return pixels.read_image(filename, frame_index, layer_name), None
    if not os.path.exists(filename):
        raise ValueError(missing(filename))
    from PIL import Image as PILImage
    import numpy as np
    from ..pixelart.cleanup import remove_border_background
    with PILImage.open(filename) as im:
        try:
            im.seek(max(0, frame_index - 1))
        except EOFError:
            raise ValueError("Frame index out of range") from None
        arr = np.array(im.convert("RGBA"))
    note = None
    if remove_background:
        arr, note = remove_border_background(arr, force=force_background)
    return arr, note


@mcp.tool()
async def analyze_style(
    filename: str,
    frame_index: int = 1,
    layer_name: str = "",
    remove_background: bool = True,
    force_background: bool = False,
) -> str:
    """Recognise a sprite's pixel-art style and file it under the matching rules.

    Measures: outline style (none, black_contour, black_inline, dark_contour,
    colored, shaded, selective), shading (flat, cel, soft, pillow, dithered),
    light direction, anti-aliasing / soft-edge level, dithering, palette size
    and tones per ramp, hue-shift direction, sprite size class, and whether
    the image is clean pixel art at all (blurred, resized or filtered images
    are flagged). Gives a style label (1-bit, minimal 4-shade, 8-bit retro,
    16-bit, modern hi-bit, not clean pixel art).

    Use it before editing or extending someone else's sprite: the "rules"
    list says which guide rules govern each trait so new pixels match the
    existing style, and "lint" gives style-aware settings for lint_pixel_art.

    Args:
        filename: .aseprite file or an image (png, gif, jpg, bmp, webp)
        frame_index: Frame to analyse, starting at 1
        layer_name: Analyse only this layer (Aseprite files only)
        remove_background: For opaque images, treat a colour shared by all
            four corners as background and clear it by flood fill from the
            border (default true; kept, with a note, above 60% coverage when
            the art meets the canvas edge, or above 90%)
        force_background: Clear that colour even above those limits (use it
            when the colour is a backdrop: a sprite standing on the bottom
            row, or a small sprite on a big canvas)
    """
    from ..pixelart.style import analyze_style as _analyze

    try:
        img, note = _load_any(filename, frame_index, layer_name, remove_background, force_background)
    except ValueError as e:
        return f"Failed to analyse style: {e}"
    profile = _analyze(img)
    if note:
        profile["note"] = note
    return json.dumps(profile)


@mcp.tool()
async def cleanup_sprite(
    filename: str,
    frame_index: int = 1,
    layer_name: str = "",
    output: str = "",
    steps: ListText = "",
    max_colors: int = 0,
    keep_details: bool = True,
    line_colors: ListText = "",
    in_place: bool = False,
    remove_background: bool = True,
    force_background: bool = False,
    overwrite: bool = False,
):
    """Finish a rough, resized or noisy sprite: the automatic clean-up pass.

    Works on an .aseprite file or a plain image a user supplied. It first
    recognises the style (see analyze_style) so deliberate traits are kept,
    then runs these steps (all by default, or a comma-separated subset):
    - alpha: semi-transparent edge pixels become fully opaque or clear
    - grid: art that was upscaled - also by non-integer factors, blurred or
      saved as JPEG - is resampled back to its true pixel grid
    - palette: scattered near-identical colours merge (touching, rare, never
      two big dark areas); blurred/JPEG input is reduced to a size budget
    - islands: pixels floating alone in transparency are deleted
    - halo: half-transparent pixels and a 1-px fringe along the outline are
      removed, only when most of the fringe touches outline that has art behind
      it; a light blade, horn, finger or wing tip is never taken
    - outline: gaps in a dark contour are closed (never inside the sprite:
      eyes, nostrils and mouths are left alone)
    - specks: single noise pixels in a calm region take the surrounding colour
      (distinct pixels such as pupils, shines and rivets are kept: a speck with
      a similar speck within 40 px is never touched automatically)
    - ragged: 1-px spurs, notches and pinholes on a region boundary
    - corners: L-corner doubles of a contour are removed
    - jaggies: line staircases get an even rhythm (end points stay put; straight
      isometric lines with 2:1 or 3:1 runs are left alone)
    - thinning: 2-px parts of a 1-px contour are thinned
    - banding: an anti-aliasing strip that follows a line step for step
    The first group (through outline) runs by default and applies only fixes
    the analysis is sure of (confidence >= 0.8); on a finished sprite it
    changes next to nothing. keep_details=false (thorough mode) adds specks,
    corners, jaggies and strict thinning at confidence >= 0.75. ragged and
    banding, the wide halo, loose thinning and doubled outlines stay below
    that bar: they are never applied automatically, even when named in
    `steps`; propose_fixes offers them (with a reason) for you to apply.
    Dithered areas are never touched by the pixel-level fixes.
    Afterwards it lints the result and lists what still needs a human eye
    (pillow shading, remaining jaggies, readability) - fix those by hand.

    Output: for an Aseprite file of unchanged size, the result goes to a new
    layer "<layer> clean" (or "clean") directly above the source, which is
    hidden (without layer_name every other layer is hidden; other frames are
    copied over unchanged). That name must be free: a second call fails until
    you rename or delete the layer. With in_place=true and a layer_name, that
    layer is overwritten. When the size
    changes (grid recovered) or the input is an image, a new .aseprite (or
    .png when output ends with .png) is written to `output`, default
    "<name>_clean.aseprite" next to the input. An existing output file is
    never overwritten unless overwrite=true.

    Args:
        filename: .aseprite file or image (png, gif, jpg, bmp, webp)
        frame_index: Frame to clean, starting at 1
        layer_name: Clean only this layer (default: the visible composite)
        output: Output path for a new file (see above)
        steps: Comma-separated subset of: alpha, grid, palette, islands, halo,
            outline, specks, ragged, corners, jaggies, thinning, banding (default: up to
            outline; plus specks, corners, jaggies, thinning with keep_details=false)
        max_colors: 0 = automatic (measurably blurred/JPEG input is reduced to
            a size budget; clean art keeps its palette apart from invisible
            near-duplicates), -1 = keep colour count, N = reduce to N colours
        keep_details: Default true: only the sure fixes on the outline and
            stray pixels; inner line art, textures, particles (snow, stars) and
            high-contrast single pixels are kept and reported. False (thorough):
            also specks, corners, jaggies and strict thinning (confidence >= 0.75).
        line_colors: Comma-separated hex colours that are lines, for the
            remaining-issues lint (default: auto)
        in_place: Overwrite layer_name instead of adding a layer
        remove_background: For opaque images, make a colour shared by all
            four corners transparent by flood fill from the border (default
            true; kept, with a note, above 60% coverage when the art meets the
            canvas edge, or above 90%)
        force_background: Clear that colour even above those limits (use it
            when the colour is a backdrop: a sprite standing on the bottom
            row, or a small sprite on a big canvas)
        overwrite: Allow replacing an existing output file (default false)

    Returns:
        JSON log of every change, the style profile label, remaining lint
        issues, and a before/after image (changed pixels boxed when the size
        is unchanged).
    """
    from ..pixelart import cleanup as CL
    from ..pixelart.style import analyze_style as _analyze

    try:
        img, note = _load_any(filename, frame_index, layer_name, remove_background, force_background)
        style = _analyze(img)
        clean, log = CL.cleanup(
            img, _split(steps) or None, max_colors, keep_details, style)
    except ValueError as e:
        return f"Failed to clean up: {e}"

    is_ase = filename.lower().endswith(_ASE_EXT)
    same_size = clean.shape == img.shape
    base = os.path.splitext(filename)[0]
    try:
        if is_ase and same_size and not output:
            if in_place:
                if not layer_name:
                    return "in_place needs layer_name (the layer to overwrite)"
                target = layer_name
            else:
                target = f"{layer_name} clean" if layer_name else "clean"
            if in_place:
                pixels.write_image(filename, target, frame_index, clean, expect=img)
                hidden, res = [], None
            else:   # exclusive: a second run never replaces the first result or a layer of that name
                res = pixels.write_result_layer(filename, target, frame_index, clean, layer_name)
                hidden = res["hidden"]
            where = {"file": filename, "layer": target, "hidden_layers": hidden}
            if res:
                where.update(path=res["path"], note=pixels.result_note(res["path"]))
        else:
            out = output or f"{base}_clean.aseprite"
            err = reject_traversal(out)
            if err:
                return err
            if os.path.exists(out) and not overwrite:
                return f"Failed to save clean-up: {out} already exists; give another output path or overwrite=true"
            if out.lower().endswith(".png"):
                pixels.save_png(clean, out)
            else:
                pixels.create_sprite(out, clean, "clean")
            where = {"file": out}
    except ValueError as e:
        return f"Failed to save clean-up: {e}"

    changed = CL.changed_pixels(img, clean) if same_size else None
    remaining = L.lint(clean, style["lint"]["checks"], _split(line_colors))
    report = {
        "output": where,
        "style": {"label": style["label"], "outline": style["outline"]["style"],
                  "shading": style["shading"], "light_from": style["lighting"]["from"]},
        "size": {"before": [int(img.shape[1]), int(img.shape[0])],
                 "after": [int(clean.shape[1]), int(clean.shape[0])]},
        "pixels_changed": len(changed) if changed is not None else "size changed",
        "steps": log["steps"],
        "remaining_issues": [{"check": i["check"], "severity": i["severity"], "message": i["message"],
                              "count": len(i["pixels"]), "pixels": i["pixels"][:20]} for i in remaining],
    }
    if note:
        report["note"] = note
    if log.get("notes"):
        report["notes"] = log["notes"]
    if remaining:
        report["next"] = ("Automatic fixes are done. Review remaining_issues with lint_pixel_art on the "
                          "output and fix them by hand, then check readability_preview.")
    return [json.dumps(report), _png(render.before_after(img, clean, changed))]
