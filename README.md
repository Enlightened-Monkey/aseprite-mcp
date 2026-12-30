# Aseprite MCP Tools

A Python MCP server that gives AI assistants full control over [Aseprite](https://www.aseprite.org/) for creating pixel art and animated sprites.

**178 tools** — canvas, drawing, layers, animation, palettes, effects, slices, tilemaps, exports, visual-feedback/analysis tools, pixel-art linting and style analysis, construction-first tools (camera recognition and check, round solids, drawing on their faces, a strict pixel check), whole-picture checks (grey value study, subject placement and contrast, screen crops, before/after comparison), figures in a scene (shading a silhouette as round forms, a check that the feet rest on the ground, vanishing-point guides for true perspective), a finishing toolkit (review-and-apply clean-up fixes, matching a rough sprite to a finished one, layer tidy-up, text-grid pixel editing) and a raw Lua escape hatch. The tool set is designed so an LLM has everything it needs to produce *good* pixel art, not just primitives: shading ramps with hue shifting, ordered dithering, outlines, retro palette presets with quantization, onion-skin renders, and frame diffing for animation work.

## Example: a swordsman, drawn and animated by Claude

<table>
  <tr>
    <td align="center"><img src="examples/swordsman/swordsman.png" width="256" alt="Pixel-art swordsman drawn by Claude Fable 5"></td>
    <td align="center"><img src="examples/swordsman/swordsman_slash.gif" width="256" alt="4-frame sword slash animation by Claude Fable 5"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Task 1</b> — <em>"Draw me a pixel art of a swordsman."</em><br>32×32 still, exported at 10×.</sub></td>
    <td align="center"><sub><b>Task 2</b> — <em>"…a sword slash attack sequence, from windup to follow-through."</em><br>4-frame animation, exported with <code>export_tag</code>.</sub></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="examples/swordsman/swordsman_slash_sheet.png" width="520" alt="Slash sequence spritesheet: windup, extension, swing, follow-through"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><sub>The same slash as a spritesheet (<code>export_spritesheet</code>): windup → extension → swing → follow-through.</sub></td>
  </tr>
</table>

Both were created end-to-end by Claude Fable 5 through this server's MCP tools — drawing, checking its own work with scaled `export_frame` previews and `render_onion_skin`, then exporting. The tasks recreate the benchmark from [Draw Me a Swordsman](https://ljvmiranda921.github.io/notebook/2025/07/20/draw-me-a-swordsman/) by Lj Miranda, whose findings inspired this server's expanded toolset.

## Tool Categories

| Category | Tools | Description |
|----------|------:|-------------|
| [Canvas](#canvas) | 6 | Create sprites, manage layers/frames, set the active state |
| [Drawing](#drawing) | 14 | Pixels, lines, rectangles, circles, ellipses, polygons, paths, fills, gradients |
| [Text](#text) | 3 | Draw and measure text with bitmap sprite-sheet or TrueType fonts |
| [Layers](#layers) | 7 | Delete, rename, duplicate, reorder, blend modes, merge, flatten |
| [Selection & Regions](#selection--regions) | 4 | Move, copy, and erase rectangular regions or colors |
| [Effects](#effects) | 5 | Outlines, color replacement, HSL adjustment, ordered dithering |
| [Animation](#animation) | 24 | Frames, cels, tags, tweening with easing, propagation |
| [Palette](#palette) | 8 | Get/set palettes, retro presets, color ramps, quantization, color modes |
| [Transform](#transform) | 4 | Flip, rotate, resize, crop |
| [Slices](#slices) | 5 | Named regions, 9-patch centers, pivot points |
| [Tilemap](#tilemap) | 5 | Tilemap layers, tileset editing, tile placement |
| [Export & Import](#export--import) | 7 | PNG, GIF, sprite sheets, per-layer/per-tag export, image import |
| [Inspection](#inspection) | 3 | Read pixels and sprite metadata |
| [Analysis & Visual Feedback](#analysis--visual-feedback) | 3 | Onion-skin renders, frame diffing, color statistics |
| [Quality](#quality) | 4 | Validate and sanitize animation consistency |
| [Scene](#scene) | 1 | Copy layers between sprite files |
| [Preview & Guide](#preview--guide) | 3 | Local HTTP preview server, workflow guide |
| [Construction & strict check](#construction--strict-check) | 7 | Recognise or check the camera, draw perspective and vanishing-point guides, block out round solids, draw on their faces, find exact pixel faults |
| [Pixel maps & region edits](#pixel-maps--region-edits) | 5 | Read and write a region as a text grid, zoomed views, exact colour swaps, batched shapes |
| [Clean-up proposals](#clean-up-proposals) | 3 | Name the parts of a sprite, propose fixes, apply the ones the agent accepts |
| [Reference matching](#reference-matching) | 2 | Measure a rough sprite against a finished one, recolour it onto the reference's ramps |
| [Composition](#composition) | 4 | Grey value study, subject placement and contrast, screen crops, before/after comparison with locked layers |
| [Figures in a scene](#figures-in-a-scene) | 2 | Shade a silhouette as round forms under one light, check that the feet rest on the ground |
| [Layer organisation](#layer-organisation) | 3 | Report on layers, tidy structure in one transaction, split a layer into its parts |
| [Scripting](#scripting) | 1 | Raw Lua escape hatch for anything not covered above |

### Canvas

| Tool | Description |
|------|-------------|
| `create_canvas` | Create a new sprite with the given dimensions |
| `add_layer` | Add a new layer, optionally inside a named group |
| `add_group` | Add a new (optionally nested) group layer |
| `add_frame` | Append a new frame |
| `set_frame` | Set the active frame |
| `set_frame_duration` | Set one frame's duration in ms |
| `set_layer` | Check that a layer exists or create it; not remembered between calls, so draw on a chosen layer with the `draw_*_at` tools |

### Drawing

All `_at` variants target a specific layer/frame and can create the cel on demand. Coordinates are sprite-global.

| Tool | Description |
|------|-------------|
| `draw_pixels` | Plot individual pixels with per-pixel colors |
| `draw_pixels_at` | Plot pixels on a specific layer/frame |
| `draw_line` / `draw_line_at` | Lines with thickness |
| `draw_rectangle` / `draw_rectangle_at` | Outlined or filled rectangles |
| `draw_circle` / `draw_circle_at` | Outlined or filled circles |
| `draw_ellipse_at` | Outlined or filled ellipses with separate x/y radii |
| `draw_polygon` | Outlined or filled polygons from a point list |
| `draw_path` | Polyline through a point list with thickness |
| `fill_area` / `fill_area_at` | Paint-bucket flood fill |
| `apply_gradient_rect` | Smooth linear gradient fill in a rectangle |

### Text

Aseprite's Lua API has no text drawing, so glyphs are rasterised on the server and composited into the sprite. Two font backends are supported: **bitmap** sprite-sheet fonts (the right choice for pixel art — glyphs are already pixels and `size` scales them by whole numbers) and **TrueType** `.ttf`/`.otf` files, rendered without antialiasing unless you ask for it.

Fonts are discovered in `~/.aseprite-mcp/fonts`: a bitmap font is a directory containing `font.json` plus its sheet PNGs; a TrueType font is just the font file. Installed system fonts are listed too. `font` also accepts a direct path.

| Tool | Description |
|------|-------------|
| `list_text_fonts` | List the bitmap and TrueType fonts available to `draw_text` |
| `measure_text` | Width, height, advance and baseline extents — size a panel or centre a label without redrawing to find out |
| `draw_text` | Draw text with anchors, faux bold, outline, drop shadow and letter spacing |

Call `measure_text` first when the layout depends on the text: it returns the same metrics `draw_text` will use, so a label can be centred or a plate sized in one pass.

```
measure_text(text="MODERATOR", font="minecraft", size=2, bold=1)
  -> width=115 height=15 advance_width=117 above_baseline=14 below_baseline=1 left_bearing=0

draw_text(filename="badge.aseprite", text="MODERATOR", x=64, y=17,
          font="minecraft", size=2, anchor="baseline", bold=1,
          color="#FFFFFF", shadow_color="#14237A")
```

Anchors are `topleft`/`top`/`topright`, `left`/`center`/`right`, `bottomleft`/`bottom`/`bottomright`, plus `baselineleft`/`baseline`/`baselineright` for pinning several labels to one baseline. Outline and shadow grow the stamp but never move the glyphs.

#### font.json

```json
{
  "name": "my-font",
  "letter_gap": 1,
  "space_width": 3,
  "sheets": [{
    "file": "sheet.png",
    "cell_w": 8, "cell_h": 8,
    "ascent": 7,
    "chars": [" !\"#$%&'()*+,-./", "0123456789:;<=>?"]
  }],
  "overrides": {
    "86": {"ascent": 7, "rows": ["#...#", "#...#", ".#.#.", "..#.."]}
  }
}
```

Each sheet carries its own `ascent`, so sheets with different cell sizes still share a baseline — that is how a compact ASCII sheet and a taller accented sheet combine into one run. `origin` shifts the cell grid when the sheet has a margin, `ink_rule: "dark"` reads sheets that use an opaque white background to delimit variable-width glyph boxes, and `advance: "box"` takes the advance from the box rather than the ink. `overrides` replaces individual glyphs with hand-drawn rows, which is useful when a sheet ships a glyph that is off-centre or too tall to sit on the line.

### Layers

| Tool | Description |
|------|-------------|
| `delete_layer` | Delete a layer by name |
| `rename_layer` | Rename a layer |
| `duplicate_layer` | Duplicate a layer with all cels, opacity, and blend mode, optionally into a group |
| `reorder_layer` | Move a layer to a position in the stack |
| `set_layer_blend_mode` | Set blend mode (multiply, screen, overlay, ... 19 modes) |
| `merge_layer_down` | Merge a layer into the one below it |
| `flatten_sprite` | Flatten all layers into one |

### Selection & Regions

| Tool | Description |
|------|-------------|
| `move_region` | Cut a rectangle of pixels and paste it elsewhere |
| `copy_region` | Copy a rectangle to another position, layer, or frame |
| `erase_region` | Make a rectangle transparent |
| `erase_color` | Magic-eraser: make all pixels of a color transparent (with tolerance) |

### Effects

The pixel-art toolbox: clean outlines, palette-respecting blends, and shading variants.

| Tool | Description |
|------|-------------|
| `outline_cel` | Add a 1px outline around all opaque pixels |
| `replace_color` | Replace one color with another (with tolerance), preserving alpha |
| `adjust_hsl` | Shift hue/saturation/lightness of a cel — palette swaps, night scenes, shadows |
| `apply_dither_gradient` | Two-color gradient using Bayer 4×4 ordered dithering |
| `apply_dither_pattern` | Uniform dithered mix of two colors at a given density |

### Animation

| Tool | Description |
|------|-------------|
| `add_frames` | Append N frames with optional duration |
| `delete_frame` | Delete a frame |
| `set_frame_duration_all` | Set every frame's duration |
| `duplicate_frame_range` | Duplicate a frame range N times |
| `copy_frame` / `propagate_frame_to_range` | Copy all cels of a frame to other frames |
| `create_cel` / `clear_cel` / `copy_cel` | Cel lifecycle on a layer/frame |
| `propagate_cels` | Copy selected layers' cels across a frame range |
| `set_cel_position` | Place a cel at x,y |
| `set_cel_opacity` | Set a single cel's opacity |
| `offset_cel_positions` | Shift cels by a delta across frames |
| `tween_cel_positions` | Linear position tween across frames |
| `tween_cel_positions_eased` | Position tween with easing (ease_in/out, smoothstep) |
| `tween_cel_opacity_eased` | Opacity tween with easing |
| `tween_cel_scale_eased` | Scale tween with easing and anchor |
| `oscillate_cel_positions` | Sine-wave motion (bobbing, breathing, hovering) |
| `set_tag` / `delete_tag` | Animation tags with direction (forward/reverse/pingpong) |
| `set_layer_visibility` / `set_layer_opacity` | Layer-level visibility and opacity |
| `set_onion_skin` | Configure onion-skin UI prefs (see `render_onion_skin` for batch use) |
| `get_sprite_info` | Sprite metadata: size, layers, frames, durations, tags |

### Palette

| Tool | Description |
|------|-------------|
| `get_palette` | Read the palette as hex colors |
| `set_palette` | Set the palette from a list of hex colors |
| `list_palette_presets` | List built-in retro palettes |
| `apply_palette_preset` | Apply a preset: `gameboy`, `pico8`, `c64`, `cga`, `dawnbringer16`, `dawnbringer32`, `grayscale_4`, `monochrome` |
| `generate_color_ramp` | Build a dark→light shading ramp: shadows turn toward violet, highlights toward yellow (shortest arc), with a saturation arc |
| `shade_color` | One or more hue-shifted shadow/highlight steps from a colour |
| `suggest_outline_color` | Tinted near-black outline colour that harmonises with the sprite |
| `analyze_palette` | Colour budget for the sprite size, near-duplicate colours, pure black, hue-shift direction of every shading pair |
| `quantize_to_palette` | Snap every pixel to the nearest palette color |
| `remap_colors_in_cel_range` | Remap specific colors across a frame range |
| `set_color_mode` | Convert between RGB, grayscale, and indexed |

### Transform

| Tool | Description |
|------|-------------|
| `flip_layer` | Flip a cel horizontally or vertically |
| `rotate_layer` | Rotate a cel 90/180/270° |
| `resize_canvas` | Scale the sprite to new dimensions |
| `crop_canvas` | Crop to a rectangle |

### Slices

| Tool | Description |
|------|-------------|
| `create_slice` | Create a named rectangular region |
| `set_slice_center` | Set the 9-patch stretchable center |
| `set_slice_pivot` | Set the pivot point |
| `list_slices` | List all slices with bounds, centers, pivots as JSON |
| `delete_slice` | Delete a slice |

### Tilemap

| Tool | Description |
|------|-------------|
| `create_tilemap_layer` | Add a tilemap layer with its own tileset and tile grid |
| `draw_on_tile` | Paint pixels into a tileset tile (auto-appends new tiles) |
| `set_tiles` | Place tiles on the map by grid position |
| `get_tile_at` | Read which tile occupies a grid cell |
| `get_tilemap_info` | Tile size, tile count, and map dimensions as JSON |

### Export & Import

| Tool | Description |
|------|-------------|
| `export_sprite` | Export to PNG, GIF, JPG, ... |
| `export_frame` | Export one frame as PNG with integer upscaling — the core visual-feedback loop: draw, export at 8×, look, iterate |
| `export_spritesheet` | Sprite sheet (horizontal/vertical/rows/columns/packed) with optional JSON metadata and per-tag filtering |
| `export_layers` | One PNG per layer |
| `export_tag` | Export an animation tag as GIF or PNG sequence |
| `import_image_as_layer` | Import a PNG into a layer (references, premade parts) |
| `copy_sprite` | Duplicate the .aseprite file |

### Inspection

| Tool | Description |
|------|-------------|
| `get_pixel_color` | Read one pixel's RGBA |
| `get_pixels_rect` | Read a rectangle of pixels as JSON |
| `get_sprite_info` | Sprite metadata (also listed under Animation) |

### Analysis & Visual Feedback

Batch-mode equivalents of what a human artist gets from the Aseprite UI.

| Tool | Description |
|------|-------------|
| `render_onion_skin` | Render a frame over translucent ghosts of neighboring frames — check motion continuity without opening Aseprite |
| `compare_frames` | Diff two frames: changed pixel count, percentage, bounding box |
| `get_color_stats` | Color histogram of a frame — catches palette drift and near-duplicate colors |

### Quality

| Tool | Description |
|------|-------------|
| `ensure_layers_present` | Create missing cels for layers across a frame range |
| `validate_scene` | Report missing layers/cels as JSON |
| `audit_animation` | Audit frames for overlaps and out-of-range layer activity |
| `animation_sanitize` | Normalize layer order, coverage, and overlaps |

### Scene

| Tool | Description |
|------|-------------|
| `copy_layers_between_sprites` | Copy layers by name from one .aseprite file to another |

### Preview & Guide

| Tool | Description |
|------|-------------|
| `start_preview_server` / `stop_preview_server` | Serve exported files over local HTTP |
| `animation_workflow_guide` | Returns a step-by-step workflow guide for the LLM |

### Pixel-Art Craft

Pixel-art technique knowledge and checks. Algorithms run in Python on the frame's pixels (`aseprite_mcp/pixelart/`); the server's instructions carry the core rules, and each topic has a detailed guide.

| Tool | Description |
|------|-------------|
| `lint_pixel_art` | (`respect_style=true` skips traits that belong to the recognised style.) Finds stray pixels, L-corner doubles, jaggy line steps, banding, pillow shading, too many / near-duplicate colours, pure black, dither on small sprites and AA outside the outline. Returns a JSON report plus an image with every flagged pixel boxed |
| `readability_preview` | One contact sheet: 1x, 2x, zoomed, blurred, silhouette, value-only and on light/mid/dark backgrounds |
| `analyze_style` | Recognises a sprite's style (outline type, shading, light direction, AA, dithering, palette, hue shift, size; label such as 8-bit / 16-bit / hi-bit / not clean pixel art) and lists the rules that govern each trait. Accepts .aseprite or plain images |
| `cleanup_sprite` | Automatic clean-up of a rough, resized or noisy sprite: soft alpha, pixel-grid recovery (also non-integer upscales, blur, JPEG), colour merging, floating pixels, halo and outline gaps. By default it applies only fixes it is sure of (a few dozen pixels at most on a finished sprite; a few loose light pixels outside the outline are only likely, so they wait for `keep_details=false`); `keep_details=false` adds those, specks, spurs, L-corner doubles, staircases and thinning. Style-aware, leaves dither alone; writes a new layer or file and reports what still needs a manual pass. For fixes you want to judge one by one use `propose_fixes` / `apply_fixes` |
| `draw_clean_line` | 1-px line with a clean staircase: `exact` (odd steps pushed to the ends or alternated evenly) or `snap` to 1:1 / 2:1 / 3:1... so every step is identical |
| `draw_smooth_curve` | Bezier control points → pixel-perfect curve whose step lengths change gradually |
| `outline_sprite` | Outline a layer's shape: black (auto tinted near-black), colored, shaded or selective (sel-out) by light direction; outside or inside; optional separate layer |
| `antialias_lines` | Corner anti-aliasing for a line colour: about half a step, 1-2 shades, never onto transparency, palette-snapped |
| `dither_fill` | Ramp gradient with ordered dither (clean 4x4 density ladder), canvas-aligned, optional shape or colour mask |
| `gradient_map` | Recolour a greyscale value drawing with a ramp (optional checker steps), across frames |
| `reduce_colors` | Reduce to N colours with one shared mapping across layers and frames (no animation flicker) |
| `analyze_animation` | Timing/motion review of an .aseprite or reference GIF: drawing sequence (ping-pong, A-B-A-C), holds, per-frame shift + redraw residual, two-frame loops, duplicates, mechanical spacing, odd frames, one-frame colours; with a frame strip |
| `set_frame_timing` | Durations from presets (idle, walk, run, jump, attack, smear, impact, UI...), explicit ms, ones/twos at 60/30/24 fps, or easing by timing |
| `animate_layer_path` | Move a layer's drawing over frames along a straight or arced path (breakdown point) with easing, overshoot (`back_out`) or sub-pixel rendering |
| `squash_stretch` | Area-preserving squash/stretch anchored at the contact point |
| `subpixel_move` | Fractional move that slides edges by tone using only existing colours; protected colours stay crisp |
| `apply_overlap` | Followers (hair, cape, tail) repeat the leader's movement 1-3 frames late |
| `build_loop` | Re-arrange key frames into ping-pong, A-B-A-C or a custom loop (all layers, durations kept) |
| `generate_smear` | Elongated or after-image smear in-between, in-palette |
| `draw_slash_arc` | Multi-frame weapon trail: full crescent, fading body, tail |
| `draw_iso_floor` | Isometric floor of lineless 2:1 diamonds (2-px tips) in a seamless checkerboard |
| `draw_iso_box` | Iso / 45° dimetric box with three-tone faces from a base colour or explicit colours; exact receding edges |
| `draw_projection_line` | Receding edge with the projection's exact step rhythm (iso 2:1, dimetric/oblique 1:1) |
| `skew_to_projection` | Map a flat texture (bricks, door, window) onto an iso left/right wall or top face |
| `draw_oblique_box` / `draw_topdown_block` | Oblique boxes (true-shape front) and 3/4-view blocks with a consistent camera ratio |
| `draw_projection_grid` | Guide grid layer for side, top-down, top, oblique, iso or dimetric views |
| `check_projection_lines` | Flags receding edges that break the projection's rhythm |
| `analyze_structure` | Detects line art by shape (outline vs inner lines, width, coverage, gaps, line colours) and the role of every pixel (AA, base/shadow/highlight per part, dither, detail); role-map image. Linter and clean-up use it for line rules |
| `extract_lineart` | Moves detected line art to its own layer and fills its place with neighbouring colours |
| `recolor_lineart` | Coloured line art (darkest shade of each part), tinted near-black or one colour; outline only, inner only or all |
| `pixel_art_guide` | Rules of thumb with numbers per topic: workflow, composition, characters, construction, style, lineart, antialiasing, color, readability, dithering, perspective, cleanup, subpixel, animation (also served as `pixelart://guide/{topic}` resources) |

### Construction & strict check

Build like a sculptor: camera, guides, plain solids, carve, shade per face, detail along the faces, strict check (`pixel_art_guide("construction")`). Solids are round and upright only (cylinder, frustum, cup, disc, sphere); for a box or chest set the guides, draw it with `draw_iso_box` / `draw_oblique_box` along them, then run `check_perspective` and `inspect_pixels`. The pixel check is weak on curves: trace outer curves by eye. A camera is `"iso"`, `"elevation,yaw"` (`"30,45"` is iso) or the string `recognize_perspective` returns. Geometry lives in `aseprite_mcp/pixelart/{camera,perspective,solids,hygiene}.py`.

| Tool | Description |
|------|-------------|
| `recognize_perspective` | Finds long straight edges and flat round things in a sprite, groups them into right-receding, left-receding, vertical and horizontal families and returns the camera with its confidence and evidence (edges with ends, length, slope), whether the edges stay parallel (converging edges report a vanishing point, no camera), and an overlay picture. Says "not enough evidence" instead of guessing |
| `check_perspective` | Lists every long receding edge that misses the camera's slope, with ends, measured and expected slope and its drift in px; `pass` is true when at least one edge was judged and none misses (a sprite with no receding edge is not judged: `pass` false, `verdict` says so). Curved outlines are never reported |
| `draw_perspective_guides` | Thin receding and vertical guide lines through points, a box cage and ellipse guides, on their own layer (never mixed into art layers) |
| `block_out` | Upright round solids (cylinder, frustum, cup, disc, sphere) in the camera, one layer each, hidden parts hidden, flat tones by face and light, ellipses and walls drawn from clean pixel lines, optional 1 px outline. Any other kind (box, chest, mound) is refused with the list of kinds, and so is a solid lying on its side. Returns every named face with its box, corners and size |
| `draw_on_face` | Lines, rectangles, strip rows (staves, bands), points and ellipses in a round solid's face coordinates (side: arc length and height; top: from the centre), clipped to the visible part, so bands follow the curve exactly. Not for spheres |
| `vanishing_guides` | True perspective (illustrations): horizon and guide lines to named vanishing points, which may lie off the canvas, on their own layer; measures listed edges (miss in px and degrees) and warns when a level point is off the horizon. It does not find edges in the art; the other camera tools stay parallel. Algorithm in `pixelart/vanishing.py` |
| `inspect_pixels` | Strict check with exact pixels: `double_outline`, `doubled_pixel`, `jaggy`, `stray_pixel`, `outline_gap`, each classified `fix` (certain) or `look` (needs an eye). `pass` means no `fix`. Numbered enlarged picture; with `reference` also the finished sprite's own rate per 100 contour px |

### Composition
Scenes and key art: clean pixels do not save a picture whose subject is lost (`pixel_art_guide("composition")`). All four only read the files they judge; they write nothing but the PNG at `output_path`, and they report facts, not verdicts. Algorithms live in `aseprite_mcp/pixelart/composition.py`.

| Tool | Description |
|------|-------------|
| `value_study` | The big light and dark masses of a picture and of up to 12 reference pictures: lightness (CIE L*) per tone group, span, shares, biggest mass, share of small islands; picture: colour, grey, grouped tones |
| `check_composition` | Subject against thirds or golden guides, lightness against its surroundings per side (as drawn and as visible), up to 5 competing spots, what overlays cover and what the view edge cuts |
| `preview_crops` | What each screen size sees of a canvas larger than the view, at 1:1: coverage, cut layers, overlays; never resampled |
| `compare_versions` | Layer by layer: unchanged, moved, recoloured, repainted, added, removed; `locked` layers give a pass or fail; new colours, soft pixels and stray pixels |

### Figures in a scene
Keep the artist's shapes, shade volumes, stand the figure on the ground (`pixel_art_guide("characters")`, which lists the known limits). Algorithms live in `aseprite_mcp/pixelart/{volumes,grounding}.py`.

| Tool | Description |
|------|-------------|
| `shade_volumes` | Takes a flat silhouette layer plus a few forms (ellipsoids, tapering capsules; parts in front stay crisp), one light, optional creases and occluders, and writes flat tones of your 3-12 colour ramp, in uneven steps (wide middle tone, small dark and light accents), to a NEW layer with exactly the same alpha. No dithering; reports the share of each tone and warns when the figure looks bruised or flat. Smooth forms only: no texture or folds |
| `check_grounding` | Looks under each foot in the ground layers (the figure is ignored): support share and `stands` / `partly over the edge` / `in the air`, plus the smallest move that fixes it. Cannot tell that a foot is sunk in, and needs foot boxes when a tail or hand hangs as low as the feet. Changes nothing |

### Locked layers
Lock the art that must survive with `set_layer(filename, layer_name, locked=true)` (or in Aseprite): no tool of this server, `run_lua_script` included, can change, move or delete the pixels of a locked layer or of a layer in a locked group. Such a call fails and the file stays as it was. Renaming, reordering and regrouping stay allowed while the layer stays locked (only `set_layer(..., locked=false)` unlocks). Frames: `add_frame`, `add_frames`, `duplicate_frame_range`, `copy_frame` to a new frame, `delete_frame` and `build_loop` work on whole frames and are allowed; `copy_frame` onto an existing frame and `propagate_frame_to_range` are refused when they would change a locked cel. `crop_canvas` (cuts at the new border) and `set_color_mode` are allowed.

How it works: a call on a file with a locked layer runs on a hidden copy next to it (`.<name>.mcp-stage-*`), which replaces the file only after the locked layers were checked and only if no other program saved the file in between; otherwise nothing is written. A read-only folder or a full disk refuses the write. Limits: replacing the file ends a hard link to it; a layer name or text equal to the sprite's own path gets the name of the copy; a `run_lua_script` that builds a file path at run time is not seen; inside a script, `spr.filename` names the copy; a save by another program in the instant between the last check and the replacement is not noticed. Files without a locked layer are written directly, as before.

### Pixel maps & region edits

For small, exact edits that a model can check by eye. All of them take a layer (name or [index path](#layer-index-paths)) and a frame (starting at 1). The editing tools check everything first and then write once, so an invalid edit changes nothing.

| Tool | Description |
|------|-------------|
| `read_pixel_map` | A region (up to 96x96 px, 90 colours) as a text grid, one character per pixel, with coordinate rulers, a legend and a palette line. Pass the palette line back as `palette` so colours keep their characters across calls |
| `write_pixel_map` | Paint an edited grid back (`.` erases, the `keep` character leaves a pixel alone). Everything is validated first. Writes to the named layer, or to an edited copy on `new_layer` |
| `view_region` | Zoomed nearest-neighbour view with coordinate ticks and an optional pixel grid; `compare` shows another layer or a PNG beside it |
| `replace_colors_in_region` | Exact colour remap inside a box, or only inside the area connected to a seed pixel (`connected_from`) |
| `paint_many` | A JSON list of up to 2000 ops (pixel, pixels, line, polyline, curve, polygon, fill) painted in one write with the clean-line primitives; the whole batch is checked on a copy first |

### Clean-up proposals

The agent decides what is damage; the server only finds candidates and applies the chosen ones.

| Tool | Description |
|------|-------------|
| `list_elements` | Split a sprite into named elements (`silhouette`, `regions`, `boxes` or `points` mode) with an outlined, numbered picture. A name such as `silhouette-2` (default settings only) or a point `"x,y"` can limit the next two tools to one element |
| `propose_fixes` | Runs the fix steps (`outline`, `jaggies`, `thinning`, `corners`, `doubles`, `halo`, `islands`, `specks`, `ragged`, `noise_texture`, `foreign_colours`) and returns numbered proposals with a reason, confidence, bounding box and pixel count, plus a before/after sheet. Never writes. Filters: `steps`, `region`, `element`, `min_confidence`, `limit` |
| `apply_fixes` | Applies the proposals you accept (`all`, step names and/or ids such as `outline-2`; `reject` removes ids). `all` and step names take only fixes at confidence >= `min_confidence` (default 0.8) and only the first `limit` proposals (the ones `propose_fixes` showed; the count left out is reported); name an id (from 0.5 up) to apply a lower or later one. Refuses if the pixels or settings changed since `propose_fixes` (`source_hash`). Each fix is all-or-nothing; fixes that overlap an already accepted one are skipped and listed. The result goes to a new layer `<layer> fixed` just above its source; with `layer_name` only that source layer is hidden (without it, every other top-level layer is). An existing layer of that name is never replaced: the call fails, so a second run needs `in_place=true` on the result layer. `in_place=true` with `layer_name` overwrites that layer instead |

#### Optional learned detector (off by default)

`propose_fixes` can re-rank the rules' confidence with a small trained model. It is off unless the environment variable `ASEPRITE_MCP_DETECTOR` names a trained checkpoint (a `.pt` file written by `training/train.py`; checkpoints are git-ignored). It needs the `ai` extra (torch): `uv sync --extra ai` or `pip install "aseprite-mcp[ai]"`. When it is on, each proposal's reason ends with `[model 0.xx]`. The model learned from synthetic damage and is a weak signal on real art, so use it to order proposals, never to apply them blindly. If the variable points at a missing or unusable checkpoint, the tool returns an error instead of silently falling back.

### Reference matching

Both tools take a rough sprite and a finished reference: another layer of the same file (`reference_layer`) or any `.aseprite` / image file (`reference_file`). `region` and `reference_region` (`"x,y,w,h"`) limit either side.

| Tool | Description |
|------|-------------|
| `compare_to_reference` | Never modifies anything. Returns a 0-100 `score` with sub-scores (outline, palette, silhouette, cleanliness, tone, detail), up to `max_differences` ranked differences (each with advice and boxes in sprite pixels), the material pairing and the finish metrics of both sprites, plus a side-by-side picture with the differences boxed and numbered |
| `match_to_reference` | Pairs each material of the sprite (gold, skin, a gem hue...) with the most similar material of the reference and moves every tone to the reference tone at the same position in its ramp. Only colours change: positions, alpha and outlines stay, and materials without a match are left alone. Override the pairing with `mapping` (`{"metal": "skin", "white": "none"}` or `"metal:skin, white:none"`, ids from `compare_to_reference`'s `materials`). For an `.aseprite` file the result goes to a new layer (`<layer> matched`, or `output_layer`); `in_place=true` with `layer_name` overwrites. For an image a new `<name>_matched.png` (or `output`) is written. `dry_run` writes nothing |

### Layer organisation

For documents with many, badly named or duplicated layers.

| Tool | Description |
|------|-------------|
| `layer_report` | JSON for every layer, bottom to top: index path, name, visibility, opacity, blend mode, bounding box, opaque pixels, colours, empty, exact duplicates, separate islands and whether the name is ambiguous |
| `organize_layers` | One plan (JSON list of `group`, `move`, `rename`, `show`, `hide`, `delete` steps) applied as a single transaction. `dry_run` is **on** by default. It reports whether the visible picture stays identical and refuses to save otherwise unless `accept_visual_change=true`. `output` writes a new file and leaves the original alone. `delete` only removes empty layers unless the step has `"force": true` |
| `split_layer` | Moves separate parts of one layer (found automatically, or given as `boxes`) onto their own layers, pixels and positions unchanged; the picture is checked to be identical before saving |

#### Layer index paths

Several layers can share a name, and Aseprite allows the same name in different groups. Wherever a tool takes a layer (most tools that read or write by layer, and every layer reference in `organize_layers` and `split_layer`) you can give an index path instead of a name: `#12` is the 12th layer of the sprite counted from the bottom, as stored in the file, and `#12/3` is the 3rd child of the group at `#12`. `layer_report` lists the path of every layer. An ambiguous name is refused with the candidates and their paths. A layer literally named `#7` is used only when no layer sits at that path.

### Walkthrough: finish a rough sprite to match a finished one

You have a rough sprite (say AI-generated) and one sprite of the same set that is finished by hand.

1. **Get both into one file** (or keep two files). `import_image_as_layer` brings a PNG in as a layer, e.g. `rough` and `ref`. If the file is a mess, run `layer_report` first, then `split_layer` / `organize_layers` (dry run first) so each sprite has its own layer.
2. **Measure the gap.** `compare_to_reference(filename, layer_name="rough", reference_layer="ref")`. Look at the picture and read the ranked differences: typically an outline that is not closed, art cut off by a straight edge, stray pixels, too many colours, small busy colour patches.
3. **Remove damage.** `propose_fixes` on the `rough` layer, look at the sheet, then `apply_fixes` with the ids you trust. Use `list_elements` and `element=` to work on one part at a time: the first `apply_fixes` writes the new layer `rough fixed`; apply the next parts to it with `layer_name="rough fixed"` and `in_place=true` (a second non-in-place call fails because that layer exists). Use `rough fixed` as the sprite from here on.
4. **Recolour onto the reference's ramps.** `match_to_reference(..., layer_name="rough fixed", reference_layer="ref", dry_run=true)`, check the pairing, correct it with `mapping`, then run it for real (new layer `rough fixed matched`).
5. **Finish by hand where the tools stop.** `view_region` to inspect an area, `read_pixel_map` / `write_pixel_map` to redraw a few pixels, `replace_colors_in_region` for exact swaps and `paint_many` to close an outline or cut a natural silhouette. Pass a fresh `new_layer` to each of these, or they overwrite the layer you give them. Aim for what the reference shows: a closed dark outline, no cropped edges, one ramp per material, broad calm colour areas, no strays (see `pixel_art_guide("cleanup")`).
6. **Check.** `compare_to_reference` again (the score should rise and the top differences should change), then `readability_preview` and `lint_pixel_art`.

`cleanup_sprite`, `apply_fixes` and `match_to_reference` write a new layer by default and refuse to replace an existing one, so you can go back to the layer before. The pixel-edit tools in step 5 write to the layer you name unless you give `new_layer`.

### Scripting

| Tool | Description |
|------|-------------|
| `run_lua_script` | Execute arbitrary Aseprite Lua ([API docs](https://www.aseprite.org/api/)) in batch mode. The escape hatch when no dedicated tool fits: one script can batch many operations into a single Aseprite launch. Remember to `spr:saveAs(spr.filename)` and `print()` your results. ⚠️ Runs unrestricted code on the host — only pass scripts you trust. |

## Recommended Workflow for LLMs

0. **Read the rules**: `pixel_art_guide("workflow")` (`"construction"` for anything with a camera, `"characters"` for a figure in a scene), then the guide for whatever you are about to do.
1. **Plan the palette first**: `generate_color_ramp` for each material (skin, armor, blade), or `apply_palette_preset` for a retro look.
2. **Build in layers**: background / body / equipment / effects, so parts can be animated and edited independently.
3. **Draw coarse to fine**: silhouette with `draw_rectangle_at` / `draw_ellipse_at` / `fill_area_at`, then refine with `draw_pixels_at`.
4. **Look at your work**: `readability_preview` after each pass, `inspect_pixels` (and `check_perspective` for receding edges) until nothing is left to fix, `lint_pixel_art` for the rest, `analyze_palette` to keep the palette tight. Fix and repeat.
5. **Shade with intent**: `adjust_hsl` for shadow layers, `apply_dither_gradient` for blends, `outline_cel` for readability.
6. **Animate with the cel tools**: `propagate_cels`, then `tween_cel_positions_eased` / `oscillate_cel_positions`; verify with `render_onion_skin` and `compare_frames`; export with `export_tag`.
7. **Finish rough or AI-made art**: see the [walkthrough](#walkthrough-finish-a-rough-sprite-to-match-a-finished-one): `compare_to_reference`, `propose_fixes` / `apply_fixes`, `match_to_reference`, then hand edits with the pixel-map tools.

## Docker Usage

### Quick Start

Build and run the Docker image:
```bash
docker build -t aseprite-mcp:latest .
docker run -it --rm aseprite-mcp:latest
```

Or use the provided build scripts:
- **Linux/macOS**: `chmod +x build-docker.sh && ./build-docker.sh`
- **Windows**: `.\build-docker.ps1`

### Using Docker Compose
```bash
# Production
docker-compose up aseprite-mcp

# Development mode
docker-compose --profile dev up aseprite-mcp-dev
```

See [DOCKER.md](DOCKER.md) for detailed Docker setup instructions.

### Optional: Install Aseprite via Steam

To have the container install Aseprite via SteamCMD at startup, provide Steam credentials:

```powershell
# Create a .env with STEAM_USERNAME/STEAM_PASSWORD (and optional STEAM_GUARD_CODE)
# Then
docker run --rm -i --env-file .env aseprite-mcp:latest
```

If installed, the binary will be at `/opt/steamapps/common/Aseprite/aseprite` and `ASEPRITE_PATH` will be picked up automatically.

## Local Installation

### Prerequisites
- Python 3.13+
- `uv` package manager
- Aseprite (set `ASEPRITE_PATH` in `.env` if it is not on your PATH)

### Installation:
```json
{
  "mcpServers": {
      "aseprite": {
          "command": "/opt/homebrew/bin/uv",
          "args": [
              "--directory",
              "/path/to/repo",
              "run",
              "-m",
              "aseprite_mcp"
          ]
      }
  }
}
```

### Environment

| Variable | Meaning |
|----------|---------|
| `ASEPRITE_PATH` | Aseprite executable (default: `aseprite` on the PATH). May be set in `.env` in the repo root |
| `ASEPRITE_USER_FOLDER` | Aseprite's user folder for batch runs. Normally leave it unset, see below |
| `ASEPRITE_MCP_DETECTOR` | Optional trained detector checkpoint for `propose_fixes` (off by default, see [Optional learned detector](#optional-learned-detector-off-by-default)) |

#### Private Aseprite user folder

Every server process runs Aseprite in batch mode with its own temporary user folder (`aseprite-mcp-*` in the system temp directory, removed when the server exits), not `~/.config/aseprite`. Batch runs therefore do not load the extensions you installed in Aseprite (whose start-up scripts could change files), do not overwrite the session data of an Aseprite window you have open, and two servers running at once do not interfere. Set `ASEPRITE_USER_FOLDER` to use a fixed folder instead; then it is used as it is and is shared by every run that sets it.

### Tests

`python scripts/run_tests.py [N]` runs every test file once over N parallel pytest processes (default: half the CPUs, at most 4), balanced by the durations of the last run. The tool tests need a real Aseprite (`ASEPRITE_PATH`). A plain `pytest` runs the same files one after another.
