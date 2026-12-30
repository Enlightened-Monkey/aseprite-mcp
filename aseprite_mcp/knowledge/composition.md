# Composition (scenes, key art, loading screens)

Clean pixels do not save a picture whose subject is lost. Decide light, dark and placement first, in greys, then colour, then pixels.

## Key rules
- One picture, one subject. Someone who sees it for one second must name the subject first and the goal second.
- **Counterchange**: put a light subject on a dark mass, or a dark one on a light mass. Check every side of it, the head most of all. A mean difference of 10 L* disappears; aim for 25 or more.
- Use a wide tone range. Many finished professional scenes span 55-70 L* between their darkest and lightest big masses. Around 40 looks flat.
- Three or four big tone masses of clearly different size: big, medium, small. Equal sizes and even spacing look mechanical.
- Depth: the nearest layer is darkest and simplest, and each step back is paler, cooler and lower in contrast.
- One light source. A second glow, or a bright outline far from the subject, competes with it.
- **One horizon and one camera for the whole scene.** Check with guides (`draw_perspective_guides`; `vanishing_guides` in true perspective) in every revision, not once.
- Every platform or stop on a route has a job. The goal is far, grouped and brightest. Repeated objects vary in size, height and tilt; one strong prop beats three alike.
- **Less is calmer**: remove before you add. Paths bend and vary in width. Man-made things are slightly crooked.
- Props take the scene's light, not an outline of their own. Characters: topic `characters` (`shade_volumes`, `check_grounding`).
- **Simplify by squinting, not by redrawing.** To judge an existing picture with less detail, blur or group its own tones (`value_study`). Replacing an artist's drawing with flat geometric shapes throws away its perspective, gesture and movement, and looks like a slide.
- **Restore, do not redraw.** On someone else's art, move, crop and recolour their pixels before you paint new ones. Lock what must stay and prove it with `compare_versions`.

## 1. Order of work
| # | Step | Tool | Go on when |
|---|---|---|---|
| 1 | Study 3-10 finished pictures with the same problem, in greys | `value_study` with `references` | You can say what they do that yours does not |
| 2 | 2-4 grey layouts, big shapes only | `value_study` | The subject reads at thumbnail size |
| 3 | Place subject, goal and horizon | `check_composition` | Subject on or near a guide point, clear of the UI |
| 4 | The person picks one | | They picked it. Do not start colour before |
| 5 | Colour with the same tones | `value_study` again | The grey picture has not changed |
| 6 | Pixel clean-up | `inspect_pixels`, `lint_pixel_art` | No certain fault left |
| 6b | Figures stand and edges agree | `check_grounding`, `vanishing_guides` | `pass`, and it looks right enlarged |
| 7 | Every screen shape | `preview_crops` | Nothing important is cut or covered |

## 2. Placement
- Rule of thirds: lines at 1/3 and 2/3. Golden ratio: lines at 0.382 and 0.618. Put the subject's visual centre on a crossing and the goal on another line, diagonally across.
- Guides are a start, not a law. If a title covers the upper crossings, use the lower ones. A near miss that gives the subject room is better than an exact hit that crowds it.
- Leave more space in front of the subject (where it looks or moves) than behind it.
- Keep edges clear: an object is either well inside the frame or clearly cut. Two outlines that just touch (a tangent) glue near and far together: overlap them or separate them.

## 3. Movement
- Give the eye a path: subject, then a line (bridge, wind, cloud edge, gaze), then the goal.
- One long diagonal carries more energy than many short strokes. A climbing edge made of uneven lumps leads the eye. Even bumps stop it.
- Tilt things that could be upright (posts, trees). Lean the subject into its movement and let wings, hair and cloth trail behind.
- Check the silhouette of any part you move: two upright, equal wings read as rabbit ears.

## 4. Size and cropping
- Never scale finished pixel art by a fraction. Draw at true pixel size on a canvas larger than the game view, put the designed view in the exact centre, and let the game crop.
- For a 640x360 view, a 960x540 canvas also covers wide phones (780x360) and tablets (640x480).
- Keep the subject, the goal and the title inside the smallest view. What lies outside is a bonus, but it must still be finished art.
- Place the title or UI as an overlay from the first grey sketch on, not at the end.

## 5. Critique loop
1. Look at the picture as a stranger: what do you see first, second, third? Compare with the intent.
2. Each round has one focus: big picture, then subject and its background, then colour and light, then pixels.
3. Give at most five fixes, each with a place, what is wrong and what to do. Also list what must not change.
4. Compare the new version with the previous one side by side. If it is worse, go back. A cleaner version that lost life is worse.
5. Stop when a round only finds taste. The person decides, not the score.

Numbers from the tools show where to look. They cannot say whether a picture is good.

## Tools in this MCP
`value_study`, `check_composition`, `preview_crops`, `compare_versions`, `shade_volumes`, `check_grounding`, `vanishing_guides`, `draw_perspective_guides`, `readability_preview`, `view_region`, `inspect_pixels`, `lint_pixel_art`, `import_image_as_layer`, `create_slice`.
