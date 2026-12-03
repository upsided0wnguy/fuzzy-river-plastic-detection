# Fuzzy system P1 (hand-designed) - yolov8n

## Membership functions

| Input | Term | Trapezoid (a, b, c, d) |
| --- | --- | --- |
| Confidence (c) | Low | (0.000, 0.000, 0.150, 0.350) |
| Confidence (c) | Medium | (0.150, 0.350, 0.450, 0.650) |
| Confidence (c) | High | (0.450, 0.650, 1.000, 1.000) |
| Glare (g) | Low | (0.000, 0.000, 0.020, 0.180) |
| Glare (g) | High | (0.020, 0.180, 1.000, 1.000) |
| Turbidity (t) | Clear | (0.000, 0.000, 0.067, 0.202) |
| Turbidity (t) | Murky | (0.067, 0.202, 1.000, 1.000) |
| Size (s) | Tiny | (0.000, 0.000, 0.397, 0.463) |
| Size (s) | Small | (0.397, 0.463, 0.496, 0.563) |
| Size (s) | Large | (0.496, 0.563, 1.000, 1.000) |
| Contrast (k) | Low | (0.000, 0.000, 0.043, 0.128) |
| Contrast (k) | High | (0.043, 0.128, 1.000, 1.000) |
| Plastic likelihood (p) | Low | (0.000, 0.000, 0.000, 0.500) |
| Plastic likelihood (p) | Medium | (0.000, 0.500, 0.500, 1.000) |
| Plastic likelihood (p) | High | (0.500, 1.000, 1.000, 1.000) |

## Rule base (14 rules)

- R1: IF Confidence is High AND Glare is Low THEN p is High  (confident detection without glare)
- R2: IF Confidence is High AND Glare is High AND Contrast is High THEN p is High  (bright object that stands out from the water)
- R3: IF Confidence is Medium AND Glare is High AND Contrast is Low THEN p is Low  (likely sun glint inside a glare field)
- R4: IF Confidence is Low AND Turbidity is Murky AND Size is Small AND Contrast is High THEN p is Medium  (faded item in muddy water)
- R5: IF Confidence is Low AND Turbidity is Clear THEN p is Low  (weak detection in clear water)
- R6: IF Size is Tiny AND Contrast is Low THEN p is Low  (likely wave crest or noise)
- R7: IF Confidence is High AND Glare is High AND Contrast is Low THEN p is Medium  (confident, but blends into a bright surface)
- R8: IF Confidence is Medium AND Glare is Low AND Contrast is High THEN p is High  (clear object without glare)
- R9: IF Confidence is Medium AND Glare is Low AND Contrast is Low THEN p is Medium  (medium score and weak contrast)
- R10: IF Confidence is Medium AND Glare is High AND Contrast is High THEN p is Medium  (bright and contrasted, medium score)
- R11: IF Confidence is Medium AND Turbidity is Murky AND Contrast is High THEN p is High  (contrasted object in muddy water)
- R12: IF Confidence is Low AND Turbidity is Murky AND Size is Large AND Contrast is High THEN p is Medium  (large contrasted object in muddy water)
- R13: IF Confidence is Low AND Turbidity is Murky AND Size is Tiny AND Contrast is High THEN p is Low  (tiny weak detection in muddy water)
- R14: IF Confidence is Low AND Turbidity is Murky AND Contrast is Low THEN p is Low  (weak, low-contrast detection in muddy water)

Inference: Mamdani, AND = min, implication = min, aggregation = max, centroid defuzzification.
