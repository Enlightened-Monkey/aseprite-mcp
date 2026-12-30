# Construction first

Pixels without a camera come out as a mess: lines that rise at another slope than the frame, double outlines, stray tones. Build like a sculptor: **camera, guides, plain solids (round) or a box drawn along the guides, carve, shade per face, detail along the faces, strict check.** Pixel detail comes last.

## What the tools cover
- Round props, upright: `block_out` draws cylinder, frustum, cup, disc and sphere (coins, jars, cups, balls, barrels' bodies) with clean ellipses and walls. `draw_on_face` puts bands, rings and strips on their sides and tops.
- A drawn silhouette (a character, an animal): `shade_volumes` shades it as ellipsoids and capsules; `check_grounding` tells whether it stands on the ground; `vanishing_guides` serves scenes in true perspective.
- Boxes and chests: not drawn by `block_out` (it refuses them with an error that lists the kinds). Draw the guides, then draw by hand along them (`draw_iso_box` / `draw_oblique_box` give exact 2:1 / 1:1 edges), then run `check_perspective` and `inspect_pixels`. A solid lying on its side is refused too.

## Key rules
- One camera per sprite and per scene. Every receding edge follows its slope (iso: 2 px across per 1 px up, exact runs).
- Look at the plain solids before you carve (show them to the user if one is there). Wrong proportions are cheap to fix now and expensive later.
- Not finished while `inspect_pixels` fails, or `check_perspective` fails on a sprite that has straight receding edges (a front view, an animal or a round prop has none: `pass` is false with the verdict "nothing was judged", which is nothing to fix; never add edges to get a pass). A similarity score (`compare_to_reference`) proves nothing about construction.
- The pixel check is weak on curves: trace outer curves (rims, round silhouettes) by eye, enlarged, even when `inspect_pixels` passes.

## Steps and tools
A camera is a string: `"iso"`, `"elevation,yaw"` (`"30,45"` is iso) or what `recognize_perspective` returned. Calls below were run as written on a 100 x 90 canvas.

1. **Recognise the camera** of a finished reference, or of your sketch.
```python
recognize_perspective(filename="ref.png", output_path="rec.png")
```
   Take `camera.string`, but **round it to the nearest named camera** when it is within about 1 degree (30.1,44.9 becomes `iso`): an odd camera loses the exact runs. Check `confidence_label` and `parallel`, and open the overlay (cyan = right-receding, magenta = left, green = vertical, yellow = horizontal, orange = round things). Restrict it with `region="x,y,w,h"` to one box-like object.
2. **Guides** on their own layer (never merged into art; hide it before export).
```python
draw_perspective_guides(filename="jar.aseprite", camera="iso", ellipses='[[50, 40, 28]]')
draw_perspective_guides(filename="crate.aseprite", camera="iso", box='{"x": 44, "y": 71, "width": 45, "depth": 28, "height": 30}')
```
   `points` gives a receding pair plus a vertical through each point, `ellipses` a level circle `[x, y, width]` for rims and coins, `box` a box cage.
3. **Round solids**: one layer per solid, flat tones by normal and light, hidden parts hidden.
```python
block_out(filename="jar.aseprite", camera="iso", solids='[{"kind": "cup", "name": "jar", "radius": 14, "radius_top": 16, "height": 24, "wall": 2, "color": "#8A5A32"}, {"kind": "disc", "name": "coin", "radius": 6, "thickness": 2, "pos": [30, -10, 0], "color": "#D8B040"}]', outline=True, output_path="blocks.png")
```
   Kinds: `cylinder` (radius, height), `frustum` (radius, radius_top, height), `cup` (frustum plus `wall`, open top), `disc` (radius, thickness), `sphere` (radius). `pos` [x, y, z] is the base centre (the centre of a sphere). A cup needs `wall` > 0. `colors` takes the face names above (`side`, `top`, `bottom`, and for a cup `inner`, `floor`; a sphere has `surface`) and refuses any other key. Radii snap to half pixels and heights to whole pixels: pass the returned solid JSON on. Each rim is a level ellipse `round(width x height-per-width)` high for the camera you asked for, a straight wall touches both, the left wall mirrors the right, and the regions between those lines are filled. The reply lists every face (`jar.side`, `jar.top`, `jar.inner`, `jar.floor`, ...) with its size in world px and the `origin`. Any other kind (`box`, `chest`, `mound`) gives an error that lists the available kinds; `axis` other than `z` is refused too.
   For a box, skip this step and do step 6.
4. **Show the solids** (open `blocks.png`, or `export_frame` at scale 6) and let the user confirm size and proportions. Without a user, compare against the reference yourself.
5. **Shade per face** (before carving: `block_out` refuses to redraw a layer that already holds other pixels unless `replace=true`, and replacing loses the carving): each face is one tone, lit faces lighter and warmer, shadow faces darker and cooler (hue-shifted ramp, see `color`). Override a tone with `colors` in `block_out`, e.g. `"colors": {"side": "#6A3A28"}`; it is the MID tone of that face's 5-step ramp and the light shifts it (a shadowed face comes out darker than the hex), so read the result enlarged. Curved faces get a few bands, never a gradient.
6. **Boxes and chests by hand, along the guides**: draw the cage in step 2, then the box with the exact-edge helpers, then outline it.
```python
draw_iso_box(filename="crate.aseprite", layer_name="crate", x=50, y=60, right=14, left=12, height=18, color="#8A5A32")
outline_sprite(filename="crate.aseprite", layer_name="crate", style="black", output_layer="outline")
```
   An L-shape is two boxes placed flush. Cutting pixels away with transparent polygons is the last resort: run step 8 right after it.
7. **Detail along the faces of a round solid**: bands, rings and staves in face coordinates (side: u around from the left silhouette, 0 .. pi x radius, v up; top, and the floor of a cup: u, v from the centre; `inner` and `bottom` take no marks, the first has no coordinates and the second is never seen). `face` defaults to `side`, clipped to what is visible.
```python
draw_on_face(filename="jar.aseprite", camera="iso", solid='{"kind": "cup", "name": "jar", "radius": 14, "radius_top": 16, "height": 24.2487, "wall": 2, "color": "#8A5A32", "pos": [0, 0, 0], "snap": false}', face="side", marks='[{"type": "line", "from": [0, 8], "to": [60, 8], "color": "#4A2E1E"}, {"type": "line", "from": [0, 16], "to": [60, 16], "color": "#4A2E1E"}]', layer_name="detail", origin="41,56", outline=True)
```
   Marks: `line`, `rect`, `ellipse`, `point`, `planks` (strips side by side, as staves or bands). Pass the `origin` and the solid JSON that `block_out` returned. Put more marks on the same layer name; they add up. Marks on the far side of a curved face are not drawn; not for spheres. Detail on a box is drawn by hand along the guides.
8. **Strict check** with exact pixels, then perspective. Hide the guide layer first.
```python
set_layer_visibility(filename="jar.aseprite", layer_name="guides", visible=False)
inspect_pixels(filename="jar.aseprite", output_path="inspect.png")
check_perspective(filename="crate.aseprite", camera="iso", output_path="check.png")
```
   `inspect_pixels` classifies findings as `fix` (certain: repair them) and `look` (judge by eye); `pass` means no `fix`. Pass `reference="ref.png"` to see the rate of a finished sprite for comparison. `check_perspective` lists every long edge that misses the camera's slope with its drift in px; `pass` means at least one edge was judged and none misses (no receding edge at all, as on a jar: `pass` false, `verdict` "nothing was judged").
9. **Look enlarged, region by region**: `view_region` with a grid over each part (rim, wall, corners, each junction), then at 1x. Fix with `paint_many` or `write_pixel_map` and run step 8 again.
```python
view_region(filename="jar.aseprite", layer="", x=20, y=30, w=40, h=30, scale=12)
```

## Worked example: a jar with bands
Camera `iso`. Guides: one ellipse at the rim. `block_out`: a cup (radius 14, top 16, height 24, wall 2) and a coin beside it, outline on. The jar's side is 586 visible px; two `line` marks at v = 8 and v = 16 (u from 0 to 60, clipped to the side) follow the curve of the wall because they are projected from the surface. Final `inspect_pixels`: 0 `fix`, 0 `look` findings; `check_perspective` has nothing to judge (a jar has no straight receding edge). The coin and the jar rim still deserve a look at 12x.

## When recognition says "not enough evidence"
It returns `camera: null` and a verdict. Organic art (animals, people, plants) has no long straight edges, and perspective drawings give converging edges (`parallel: false`, vanishing points reported, no camera forced). Then:
- run it on one box-like object only (a crate, a wall) with `region`, or on the coins and rims (flat ellipses give the elevation: height / width = sin(elevation)); or
- choose the camera by hand: `"iso"` or `"30,45"` for strategy and props, a lower elevation (`"20,30"`) for side-on scenes, a higher one (`"45,45"`) for maps. Then use the same camera for every object in the scene.
Build rounded organic bodies from spheres and frustums and carve (for a figure whose silhouette is already drawn, `shade_volumes` shades it as round forms under one light: topic `characters`); the check still applies to any box-like props.

## Known limits
- `block_out` draws only upright round solids: cylinder, frustum, cup, disc, sphere. Boxes, chests, mounds and solids lying on their side were removed because their edges came out with jaggies the pixel check flagged; use the guides and `draw_iso_box` / `draw_oblique_box`.
- Measured with `inspect_pixels` on a block-out alone (outline off, `iso` and `35,45`, radius 4 to 14 in steps of 1, cylinder, frustum narrowing upward, cup, disc, sphere): 0 `fix` findings. One shape is not clean: a frustum that widens upward (base radius 0.6 r, top radius r, height r + 2) has 1 jaggy `fix` on its straight wall (a run of 3 inside a 2-run line) at `iso` with r = 10, 12, 13 and at `35,45` with r = 10; its other sizes are clean. The wall's two ends are fixed by the two ellipses, so a better line may not exist. The test file pins this table. Outline on is covered at fewer sizes and cameras (see the tests); where two solids touch the outline is only reduced, not always single, so run `inspect_pixels` on a scene.
- `block_out` draws with a camera whose two receding slopes are moved to the nearest even ones (a whole or half number of px across per px of rise, or 4/3, 3/2, 5/3): `iso` is unchanged. The slopes used come back as `drawn_with`; only the ellipses keep the asked camera's height-per-width. Round things carry no straight receding edge, so `check_perspective` has nothing to judge on them.
- The pixel check is weak on curves: a notch or flat spot near the extreme of a circle, or a bad run on a long ellipse arc, can pass. Trace outer curves by eye at 12x.
- Stacks: discs or cylinders of one radius on the same spot, placed `thickness` apart, are lifted onto each other in the snapped height (thickness 2 at 30 degrees is drawn 2 px, not 1.73), so each coin keeps a 2-px side and one line between coins. A stack whose coins are offset by 1.5 px is not lifted but is drawn so the upper coin wins its shared border; a gap or an inset of more than 1 px in a stack is left as asked.
- Rim of a cup: the ring is as wide as the wall (the inner ellipse's line belongs to the inner wall), the same front and back.
- Limits of `inspect_pixels` (jaggies): a long step at the very end of a piece (`2 2 2 2 2 5 2`) reads as the start of a curve and is not reported; a notch or flat spot near the extreme of a curve is cut away with its piece and is mostly silent (a 3-px notch in a r=14 circle); a clean line whose rarer step recurs only twice at gaps of 7 or more is a `look`, and 5 to 7 a `fix`; a dent or bump of 2-4 steps is a `fix` only with 2+ equal steps on both sides, and two slips with one good step between them are a `fix` only when the rest of the contour is regular; a line cut by a T-junction is judged in pieces (a false `fix` is possible); steps beside corners, junctions and line ends are cut short and at most a `look`; an inward L-corner is `look`; a lone lighter pixel in a dark or mid fill is `look` (it may be a shine); outline gaps of 4-8 px are `look`, longer ones are not reported; a dark band of 3 px thickness under about 23 px is a `look` at most, and not reported away from the silhouette; a dotted 1-px hairline of fill colour between two 1-px rims 2 px apart is not reported.
- Hidden and locked layers: no tool changes a locked layer or a layer in a locked group. `block_out`, `draw_on_face` and `draw_perspective_guides` refuse it before writing, under any spelling (name, group path, index path), also for a new layer that would go into a locked group (`layer_prefix="G/"` creates inside the group `G`). A hidden target is written and named in `warning`.
- `draw_on_face` does not paint over pixels of another colour that the layer already has: marks on the solid's own layer need `replace=true`; marks on a layer of their own (default `marks`) do not.
- `draw_on_face` is not for spheres. No crease lines between faces of one solid.
- `recognize_perspective` needs long straight edges: a sprite that is mostly curves gives no camera. Read `confidence_label` and `parallel`, and look at the overlay.
- `check_perspective` does not judge verticals, horizontals or curves; receding edges far off the camera's slope are listed under `outside_window`, not judged.
- `inspect_pixels` can flag a deliberate dark knot or a tiny junction jaggy on good art (finished human work scored about 0.5 `fix` per 100 contour px). Open every finding enlarged: repair it, or keep it knowingly.
