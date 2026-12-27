"""Strict pixel check tool: exact pixel faults, classified fix (certain) or look (needs an eye)."""
import json
from .. import mcp
from ..core.params import JsonText
from ..pixelart import hygiene as H
from .pixelart import _load_any, _png_path, _save


@mcp.tool()
async def inspect_pixels(
    filename: str,
    layer_name: str = "",
    frame_index: int = 1,
    region: JsonText = "",
    reference: str = "",
    output_path: str = "",
) -> str:
    """Strict pixel check: the faults a human pixel artist sees at once. A sprite is not finished while `pass` is false.

    Finds, with exact pixels, and classifies each as `fix` (certain) or `look` (needs an eye):
    - double_outline: a dark contour 2-3 px thick where the line should be 1 px, on the silhouette and where two
      objects touch (two outlines side by side, black masses between objects). Compact dark fills (an eye, a dark
      opening) are not outlines. Separate objects with a 1-px line or a coloured rim.
    - doubled_pixel: L-corner doubles and 2x2 knots that only thicken a 1-px line
    - jaggy: a step that breaks the rhythm of its neighbours on the silhouette, an inner line or a border between two
      materials. Straight edges need constant runs, curves monotonic ones.
    - stray_pixel: a pixel (or two) whose colour does not belong: a mid-tone whose hue or greyness fits none of its
      neighbours and does not lie on the OKLab line between two of them (matching brightness is not enough)
    - outline_gap: a break in an otherwise closed outline

    Returns JSON: counts per check and class, `pass` (no `fix`), findings (numbered, with box and pixels, capped and
    saying so) and fix findings per 100 contour px. With `reference` (a finished sprite) it also gives the same counts and per-check rates for
    that sprite. With output_path an enlarged picture is saved there: red boxes = fix, blue = look, numbered.

    Args:
        filename: .aseprite file or image (png, gif, jpg, bmp, webp)
        layer_name: Only this layer (Aseprite files)
        frame_index: Frame, starting at 1
        region: Only list findings in "x,y,width,height" (the whole image is still judged)
        reference: Optional finished sprite (image or .aseprite) to compare the rate against
        output_path: Optional PNG path for the marked-up picture
    """
    try:
        img, _ = _load_any(filename, frame_index, layer_name, True)
        ref = _load_any(reference, 1, "", True)[0] if reference else None
        res = H.report(img, region, ref)
        found = res.pop("all")
        if output_path:
            err = _save(H.render(img, found, H.parse_region(region, img.shape[1], img.shape[0])), output_path, filename, reference)
            if err:
                return f"Failed to inspect pixels: {err}" if err.startswith("Failed to save") else err
            res["picture"] = _png_path(output_path)
    except (ValueError, OSError) as e:
        return f"Failed to inspect pixels: {e}"
    return json.dumps(res)
