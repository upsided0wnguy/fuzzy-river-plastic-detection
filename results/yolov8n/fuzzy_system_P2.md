# Fuzzy system P2 (data-tuned membership functions) - yolov8n

Validation F1: 0.7167 (P1) -> 0.7456 (P2).

| Input | Term | Trapezoid (a, b, c, d) |
| --- | --- | --- |
| Confidence (c) | Low | (0.000, 0.000, 0.085, 0.108) |
| Confidence (c) | Medium | (0.085, 0.108, 0.586, 0.609) |
| Confidence (c) | High | (0.586, 0.609, 1.000, 1.000) |
| Glare (g) | Low | (0.000, 0.000, 0.574, 0.718) |
| Glare (g) | High | (0.574, 0.718, 1.000, 1.000) |
| Turbidity (t) | Clear | (0.000, 0.000, 0.337, 0.532) |
| Turbidity (t) | Murky | (0.337, 0.532, 1.000, 1.000) |
| Size (s) | Tiny | (0.000, 0.000, 0.187, 0.382) |
| Size (s) | Small | (0.187, 0.382, 0.757, 0.952) |
| Size (s) | Large | (0.757, 0.952, 1.000, 1.000) |
| Contrast (k) | Low | (0.000, 0.000, 0.723, 0.790) |
| Contrast (k) | High | (0.723, 0.790, 1.000, 1.000) |
| Plastic likelihood (p) | Low | (0.000, 0.000, 0.000, 0.500) |
| Plastic likelihood (p) | Medium | (0.000, 0.500, 0.500, 1.000) |
| Plastic likelihood (p) | High | (0.500, 1.000, 1.000, 1.000) |

Rule base: unchanged from P1.
