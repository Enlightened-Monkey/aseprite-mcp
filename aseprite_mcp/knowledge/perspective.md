# Perspective and projections

## Key rules
- Pick one projection for gameplay, then draw the world, the characters and the props in it. Never mix camera angles in one scene.
- Game projections are orthographic: no vanishing points, and objects don't shrink with distance. Depth comes from parallax layers, overlap and value.
- Receding edges use clean, constant ratios: **2:1** for isometric and **1:1** for 45° oblique or dimetric. Vertical edges stay perfectly vertical.
- Work on a grid. Build objects from primitives (box, cylinder, pyramid, cone, sphere) before adding detail: see the `construction` topic.
- A projection is a camera: elevation and yaw. Take it from a finished reference with `recognize_perspective`, or choose it once; check every sprite against it with `check_perspective`.
- Cheat for readability. Characters and upright objects show their front even in top-down views.

## Projection catalogue
| Projection | Receding lines | Faces shown | Typical use |
|---|---|---|---|
| Side view | none (only horizontal and vertical) | 1 (front), optionally a sliver of top | platformers, fighting games |
| Top-down (3/4) | none; top and front faces stacked vertically | top + front | RPGs, adventure games |
| Top (90°) | none | top only | maps, shooters, vehicles |
| Isometric | 2:1 (≈26.6°) | top + 2 sides | tactics, city builders |
| 45° dimetric (planometric) | 1:1 | top (an unsquashed square rotated 45°) + 2 tall sides | maps with tall structures |
| Oblique | 1:1 (sometimes 2:1) for depth only | flat front + top + one side | towns, interiors, furniture |
| True perspective | converge to vanishing points | any | illustrations, not grids |

## Side view
- Only 1-2 planes are visible. Build depth from parallax layers: nearer layers move faster and have more contrast, farther layers move slower and are lighter or less saturated.
- A slight top tilt that shows the walkable ground surface is common. Keep it consistent across all tiles.

## Top-down (3/4)
- Use a square tile grid. The camera height is set by the ratio of a block's visible **front** face to its **top** face:

| Front : Top | Camera | Feel |
|---|---|---|
| >1 | low | brawlers, lots of character front |
| ≈1 | medium | most RPGs |
| =1 exactly | medium | easiest tiles (one top tile plus one front tile, same size) |
| <1 | high | terrain and altitude read well |
- Every block in a scene must use the same ratio.
- Draw characters at about 45° tilt (face plus top of head visible), whatever the room geometry.
- Walls drawn converging toward the centre of a room clash with 45° sprites near the bottom wall. Omit the near wall.

## Isometric
- Lines are 2 px horizontal per 1 px vertical, with constant runs. Never mix in 1 px or 3 px runs.
```
##
  ##
    ##
      ##
```
- **Tiles**: a diamond W wide × W/2 tall. Use widths that are multiples of 4 (16×8, 32×16, 64×32).
- **Lineless diamond** (best for tiling floors): the top and bottom tips are 2 px wide, the left and right tips are 2 px tall, and each row grows by 2 px per side. For a 16×8 pitch the rows are 2, 6, 10, 14, 14, 10, 6, 2, centred. Neighbouring diamonds in an alternate colour fill the 1 px leftovers.
```
.......##.......
.....######.....
...##########...
.##############.
.##############.
...##########...
.....######.....
.......##.......
```
- Outlined diamonds on a strict grid create chunky 4 px blobs where the lines of neighbouring tiles cross. Prefer lineless tiles separated by colour, or accept free-form outlines that aren't grid-exact.
- **Odd/even**: an even width gives symmetric 2 px tips. An odd width forces a 1 px or 3 px tip and an asymmetric shape. Keep all iso dimensions even.
- **Screen position** of tile (c, r) at height h: `sx = ox + (c - r) * W/2`, `sy = oy + (c + r) * W/4 - h`. Draw back to front, by ascending c + r, then by height.
- **Cube**: draw the top diamond, then drop vertical edges from its left, right and front corners by the cube height, then close the bottom with 2:1 lines parallel to the top edges. For a cube, the height is commonly W/2 px (a mathematically true iso cube is about 0.58 × W tall). Use one convention for the whole scene. Shade with three tones: top lightest, the side facing the light mid, the other side darkest.
- **Circle on the floor**: an ellipse at 2:1 (horizontal axis ≈ 0.71 × diamond width, vertical axis half that), touching the midpoints of the diamond's edges.
- **Circle on a wall**: draw a normal circle at the face's size, shear it vertically by 0.5 px per px in the direction of the face, then clean the jaggies by hand.
- **Pyramid or cone apex**: raise the centre of the base by the height and connect it to the base corners, or to the outer points of the ellipse for a cone.
- **Flat side art to iso**: scale the width to about 87%, shear 1 px up per 2 px across, then re-pose the parts and clean up. Shear in the direction the object faces.
- Terrain is mostly flat, with height as stacked cubes. Slopes run only along the grid axes.

## 45° dimetric and oblique
- **Dimetric**: the top face is a true square rotated 45°. Edges are 1:1 single-pixel diagonals. Sides look taller than in iso.
- **Oblique**: the front face stays undistorted on a 90° grid. Depth edges are parallel 1:1 lines (or 2:1, or chunky 2×2 or 3×3 steps) and never converge. A top-down map sheared 1:1 vertically becomes oblique.
- Use the same depth direction and slope for every object.

## Organic objects and consistency
- Block organic forms with a few ovals on a sketch layer, trace their union as the silhouette, then add masses, details and light.
- Put objects side by side to compare top/front ratio, slope and light direction. If an object seen from one view can be misread, change its silhouette.

## True perspective (illustrations)
- One horizon, at eye level. Level edges that are parallel in the world meet in one point ON it; sloped or falling edges have their own point above or below.
- `vanishing_guides(filename, horizon, points)` draws the horizon and lines from each vanishing point (they may lie off the canvas) through your points, on the guide layer, and measures listed `edges`: the miss in px and degrees. Run it in every revision.
- The camera tools (`recognize_perspective`, `check_perspective`, `draw_perspective_guides`) stay parallel: they do not use vanishing points.
- Known limits of `vanishing_guides`: you give the edges as numbers, it does not find them in the art; a very short edge can point far off and still be within the pixel tolerance (read `miss_deg`); it does not check that sizes shrink correctly with distance.

## The camera as numbers
- Elevation e (0 = side view, 90 = top view) and yaw (the turn about the vertical axis). Edges receding to the right rise sin e * tan(yaw) px per px across, edges receding to the left rise sin e / tan(yaw), and a level circle is an ellipse of height / width = sin e. Isometric is e 30, yaw 45: both slopes 0.5.
- Pass a camera as `"iso"`, as `"elevation,yaw"` or as the string `recognize_perspective` returned. Round a recognised camera to a named one when it is within about 1 degree: odd values lose the exact runs.
- Drawn objects whose receding edges rise at the wrong slope (planks on a lid, a roof line, a table edge) look wrong even when every pixel is clean. `check_perspective` lists them with the drift in px.
- Converging edges (true perspective) are reported by `recognize_perspective` with their vanishing point and no camera. Game art is parallel: redraw such edges parallel, or accept that no camera applies. In an illustration meant to converge, check them with `vanishing_guides`.

## Building with the construction tools
1. `recognize_perspective` on a finished reference (or `region` on one box-like object) gives the camera; no evidence means choosing it by hand.
2. `draw_perspective_guides` draws receding lines through points, a box cage and ellipses on a `guides` layer. Hide it before export.
3. `block_out` draws upright cylinders, frustums, cups, discs and spheres with hidden parts hidden and clean ellipses (no boxes, chests or lying solids). For a box or chest, draw it by hand along the guides (`draw_iso_box` / `draw_oblique_box` give exact edges).
4. `draw_on_face` draws lines, rectangles, strips, points and ellipses in a round solid's face coordinates, so bands follow the curve exactly.
5. `check_perspective` (misses listed with ends, slopes and drift) and `inspect_pixels` must both pass. `inspect_pixels` is weak on curves: trace outer curves by eye.

## Building with the projection tools (exact 2:1 / 1:1 helpers)
1. Pick one projection for the whole scene. Draw its guide with `draw_projection_grid` on a separate layer and hide it before export.
2. Isometric ground: use `draw_iso_floor`. Tile (c, r) sits at origin + ((c - r)·W/2, (c + r)·W/4). Draw back to front, ordered by c + r.
3. Masses (crates, walls, buildings): use `draw_iso_box`, anchored at the 2-px bottom tip. Give it one base colour, or three face colours with the top lightest and the side toward the light lighter.
4. Surface detail: draw it flat (bricks, doors, windows, planks), then map it onto a wall or roof with `skew_to_projection`. Clean up afterwards.
5. Single receding edges: use `draw_projection_line` (exact 2:1 for iso, 1:1 for 45° projections).
6. Other views: `draw_oblique_box` (true-shape front, 45° depth) and `draw_topdown_block`. Keep the same top:front ratio in the whole scene.
7. Verify with `check_projection_lines` (every receding step keeps the rhythm) and `check_perspective` (every long edge keeps the slope).

## Tools in this MCP
`recognize_perspective`, `check_perspective`, `draw_perspective_guides`, `vanishing_guides`, `check_grounding` (does a figure stand on the ground), `block_out`, `draw_on_face`, `inspect_pixels`, `draw_iso_floor`, `draw_iso_box`, `draw_projection_line`, `skew_to_projection`, `draw_oblique_box`, `draw_topdown_block`, `draw_projection_grid`, `check_projection_lines`, `draw_line`, `draw_line_at`, `draw_polygon`, `draw_path`, `draw_ellipse_at`, `fill_area`, `create_tilemap_layer`, `set_tiles`, `draw_on_tile`, `get_tilemap_info`, `add_layer` (grid and sketch layers), `set_layer_opacity`, `offset_cel_positions` (parallax), `lint_pixel_art` (jaggy runs), `readability_preview`.
