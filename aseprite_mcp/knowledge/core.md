# Pixel art: core rules

1. Place every pixel deliberately: no blur, soft brushes, gradients or non-integer scaling.
2. Size from the smallest feature that must read. Fewer, bigger features beat tiny ones.
3. Construct before pixels: camera (`recognize_perspective`), round solids (`block_out`) or a box drawn along guides, carve, face shading and detail (`construction`). Silhouette first, solid fill at 1x.
4. One line width, usually 1 px. Straight lines: equal runs (1:1, 2:1, 3:1); curve runs monotonic. No L-corner doubles.
5. Small palettes: 4-8 colours at 16 px, ≤16 for a typical character.
6. HSV ramps shift hue: shadows to violet (~270°), highlights to yellow (~60°), 10-30° per step, shortest arc.
7. No #000000: tinted near-black (V 8-25, S 20-60).
8. One light source. Shade by form, never as rings along the outline (pillow shading). No banding.
9. AA sparingly: 1-2 shades, about half a step long, inside the silhouette only.
10. Separate parts with colour or value, not black inner lines. 1 px gaps between features; bands ≥2 px wide.
11. No dithering on small or animated sprites; elsewhere only between adjacent ramp colours.
12. Animation: distinct keys; arcs, easing, overlap, ≥3 frames per loop, 80-120 ms per frame.
13. Review at 1x, blurred, as silhouette, in greyscale. Not finished while `inspect_pixels` fails, or `check_perspective` where there are straight receding edges; similarity scores prove nothing.
14. Editing another sprite: `analyze_style` first, match its outline, palette, light, edges. Rough or resized input: `cleanup_sprite`.
15. Scenes: plan in greys and place the subject before pixel work (`composition`).
16. Characters: keep the artist's shapes, add no facial features, shade volumes, check the feet (`characters`).

Details: `pixel_art_guide(topic)`. Topics: workflow, composition, characters, construction, style, lineart, antialiasing, color, readability, dithering, perspective, cleanup, subpixel, animation.
