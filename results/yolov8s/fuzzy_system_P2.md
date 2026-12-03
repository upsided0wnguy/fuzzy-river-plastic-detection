# Fuzzy system P2 (data-tuned membership functions) - yolov8s

Validation F1: 0.7080 (P1) -> 0.7341 (P2).

| Input | Term | Trapezoid (a, b, c, d) |
| --- | --- | --- |
| Confidence (c) | Low | (0.000, 0.000, 0.252, 0.299) |
| Confidence (c) | Medium | (0.252, 0.299, 0.299, 0.346) |
| Confidence (c) | High | (0.299, 0.346, 1.000, 1.000) |
| Glare (g) | Low | (0.000, 0.000, 0.467, 0.535) |
| Glare (g) | High | (0.467, 0.535, 1.000, 1.000) |
| Turbidity (t) | Clear | (0.000, 0.000, 0.882, 0.916) |
| Turbidity (t) | Murky | (0.882, 0.916, 1.000, 1.000) |
| Size (s) | Tiny | (0.000, 0.000, 0.381, 0.532) |
| Size (s) | Small | (0.381, 0.532, 0.625, 0.776) |
| Size (s) | Large | (0.625, 0.776, 1.000, 1.000) |
| Contrast (k) | Low | (0.000, 0.000, 0.380, 0.570) |
| Contrast (k) | High | (0.380, 0.570, 1.000, 1.000) |
| Plastic likelihood (p) | Low | (0.000, 0.000, 0.000, 0.500) |
| Plastic likelihood (p) | Medium | (0.000, 0.500, 0.500, 1.000) |
| Plastic likelihood (p) | High | (0.500, 1.000, 1.000, 1.000) |

Rule base: unchanged from P1.
