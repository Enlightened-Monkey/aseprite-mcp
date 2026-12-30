# Characters in a scene

A figure someone else drew, or one you are finishing, goes wrong in the same ways: a face that is no longer theirs, a middle that drifts, shading that looks ringed or bruised, feet that hang in the air. Check for these, do not trust the first look.

## Key rules
- **Keep the artist's outline, pose and proportions.** Never add facial features that are not in the original (mouth, nostrils, ears). If a feature looks wrong, go back to the original pixels and restore them.
- **Middle parts sit on the axis.** A spine, a crease or a tail lies between matching landmarks: wing or shoulder roots above, legs below. Measure the midpoints and draw through them; do not guess.
- **Shade volumes, not outlines.** A few round forms, one light, 5-7 wide tones. Many equal bands look like rings; too much shade looks bruised. When a backlit figure goes dark, turn the light somewhat towards the viewer.
- Dark accents only where forms press together. A cool, slightly lighter edge on the shaded side makes a form turn away round.
- **Match the scene.** If nothing else in it has an ink outline, the figure should not have one either.
- **Parts keep their own logic**: seams run unbroken, round things stay round, hooves and shoes stay readable against the ground.
- Automatic clean-up of lone pixels eats 1-px lines (feathers, seams). Make one gentle pass, then compare with what was there.

## Order of work
| # | Step | Tool | Go on when |
|---|---|---|---|
| 1 | Keep the original: copy the file, lock the artist's layer | `set_layer` with `locked=true` | You can always go back to their pixels |
| 2 | Find the middle and the light | `view_region` | Landmarks measured, one light chosen |
| 3 | Shade the silhouette as forms | `shade_volumes` | Reads as round at game size; no warning |
| 4 | Add the artist's details, seams and accents by hand | `paint_many`, `write_pixel_map` | Seams unbroken, no new features |
| 5 | Stand the figure on the ground | `check_grounding` | `pass`, and it looks right enlarged |
| 6 | Prove only the figure changed | `compare_versions` | `pass` |

## Shading with `shade_volumes`
- Give the source layer a flat silhouette and describe it with few forms: one ellipsoid for the body, one for the head, a capsule per limb. A leg in front of a belly is `"separate": true`.
- `light` points towards the light: x right, y down, z to the viewer. `"-1,-1,1"` is from the upper left, in front.
- Read `warnings`. Bruised: raise z. Flat: lower z or give the forms more depth. Many `uncovered_px`: the forms do not follow the silhouette yet.
- The tones are cut in uneven steps: the middle one is widest (give it the local colour), the shadow side wider than the light side, the darkest and lightest are small accents.
- About 5 tones reads calm; 3-4 for small sprites. More tones give more, narrower bands.
- The result is a new layer of flat tones: a base to draw on, not a finished figure. The cool edge, texture, folds and face are yours.

## Standing
- Look at the ground with the figure hidden. Is there something to stand on under every foot? `check_grounding` reads exactly that.
- One flat cast shadow away from the light, one dark contact line under each foot, few extras.
- Dotted grass and flat slabs of earth look like noise.

## Known limits
- `shade_volumes`: forms are smooth, so it draws no texture or folds; only creases and occluders make lines and shade, and forms shade each other only across a separate part; with 3 or more tones the round ends of a separate limb never get the lightest tone (a capsule no longer than its larger radius counts as a ball and may); very large figures are refused (window area x forms, counted as at least 8, up to 32 million); a form much steeper than its neighbour gives narrow bands along the step (lower its `lift`); a narrow limb with many tones has 1-2 px bands; where a part crosses a tone it may have only a short contact line or none; one frame per call, art outside the canvas is left out.
- `check_grounding`: it cannot tell that a foot is sunk into the ground, nor whether a foot is at the right depth on a floor seen from above; a tail or hand hanging as low as the feet is read as a foot, and a belly sagging below the tops of short legs may be too (pass `feet` boxes); the proposed move is for the sole and does not check that the rest of the figure fits there.

## Tools in this MCP
`shade_volumes`, `check_grounding`, `value_study`, `check_composition`, `compare_versions`, `set_layer`, `view_region`, `paint_many`, `write_pixel_map`, `read_pixel_map`, `readability_preview`, `lint_pixel_art`.
