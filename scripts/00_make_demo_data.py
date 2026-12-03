"""Step 00 (optional) - make a small synthetic river dataset to smoke-test the pipeline.

The images contain plastic-like objects (labelled) plus distractors the fuzzy layer should
learn to reject: sun-glint fields, foam, leaves and wave crests (not labelled). About a third of
the scenes use brown, murky water with faded objects.

Annotations are written as Pascal VOC XML, the LabelImg format used by FloW-Img, so this also
tests the converter in step 01.

    python scripts/00_make_demo_data.py --out data/raw/demo --n 300
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from fuzzyplastic.config import PROJECT_ROOT
from fuzzyplastic.io_utils import imwrite

OBJECT_COLOURS = [(235, 235, 235), (230, 210, 170), (120, 190, 90), (60, 60, 200), (200, 160, 60), (245, 245, 250)]


def water(rng, W, H, murky):
    base = np.array([70, 115, 150] if murky else [95, 85, 45], dtype=float) + rng.normal(0, 8, 3)
    noise = cv2.resize(rng.normal(0, 14, (6, 10)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    yy = np.arange(H, dtype=float)[:, None]
    xx = np.arange(W, dtype=float)[None, :]
    waves = 7 * np.sin(yy / rng.uniform(3, 7) + np.sin(xx / rng.uniform(25, 60)) * 2)
    img = base[None, None, :] + (noise + waves)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def glint_field(img, rng):
    H, W = img.shape[:2]
    cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.15, 0.6) * H
    rx, ry = rng.uniform(0.15, 0.3) * W, rng.uniform(0.08, 0.18) * H
    yy, xx = np.mgrid[0:H, 0:W]
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    glow = np.clip(1 - d, 0, 1)[..., None] * rng.uniform(70, 120)
    out = np.clip(img.astype(float) + glow, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(25, 70))):           # specular sparkles
        px = int(np.clip(rng.normal(cx, rx / 2), 0, W - 1))
        py = int(np.clip(rng.normal(cy, ry / 2), 0, H - 1))
        cv2.ellipse(out, (px, py), (int(rng.integers(2, 9)), int(rng.integers(1, 4))), 0, 0, 360,
                    (252, 252, 252), -1, cv2.LINE_AA)
    return out


def distractor(img, rng):
    H, W = img.shape[:2]
    kind = rng.choice(["foam", "leaf", "crest"])
    x, y = int(rng.uniform(10, W - 10)), int(rng.uniform(10, H - 10))
    if kind == "foam":
        overlay = img.copy()
        for _ in range(int(rng.integers(4, 9))):
            cv2.circle(overlay, (x + int(rng.normal(0, 6)), y + int(rng.normal(0, 4))),
                       int(rng.integers(2, 6)), (225, 230, 230), -1, cv2.LINE_AA)
        img[:] = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    elif kind == "leaf":
        colour = (40, int(rng.integers(90, 140)), 60) if rng.random() < 0.5 else (30, 70, 110)
        cv2.ellipse(img, (x, y), (int(rng.integers(5, 14)), int(rng.integers(3, 7))),
                    float(rng.uniform(0, 180)), 0, 360, colour, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x, y), (x + int(rng.integers(15, 40)), y + int(rng.integers(-3, 4))),
                 (200, 205, 205), 2, cv2.LINE_AA)


def plastic(img, rng, murky):
    """Draw a bottle/bag-like object; return its box (x1, y1, x2, y2)."""
    H, W = img.shape[:2]
    L, T = float(rng.uniform(8, 42)), float(rng.uniform(4, 14))
    cx, cy = rng.uniform(L, W - L), rng.uniform(L, H - L)
    angle = float(rng.uniform(0, 180))
    pts = cv2.boxPoints(((cx, cy), (L, T), angle)).astype(np.int32)
    colour = OBJECT_COLOURS[int(rng.integers(len(OBJECT_COLOURS)))]
    overlay = img.copy()
    cv2.fillConvexPoly(overlay, pts, colour, cv2.LINE_AA)
    cap = cv2.boxPoints(((cx + np.cos(np.radians(angle)) * L / 2, cy + np.sin(np.radians(angle)) * L / 2),
                         (max(3, T * 0.4), max(3, T * 0.6)), angle)).astype(np.int32)
    cv2.fillConvexPoly(overlay, cap, (40, 40, 160), cv2.LINE_AA)
    alpha = rng.uniform(0.45, 0.75) if murky else rng.uniform(0.85, 1.0)   # faded in murky water
    img[:] = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    allp = np.vstack([pts, cap])
    x1, y1 = allp.min(0)
    x2, y2 = allp.max(0)
    return max(0, int(x1)), max(0, int(y1)), min(W - 1, int(x2)), min(H - 1, int(y2))


def voc_xml(name, W, H, boxes):
    objs = "".join(
        f"\n  <object><name>bottle</name><difficult>0</difficult>"
        f"<bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        for x1, y1, x2, y2 in boxes)
    return (f"<annotation>\n  <filename>{name}</filename>\n  <size><width>{W}</width><height>{H}</height>"
            f"<depth>3</depth></size>{objs}\n</annotation>\n")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "raw" / "demo"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        murky = rng.random() < 0.35
        img = water(rng, args.width, args.height, murky)
        if rng.random() < 0.35:
            img = glint_field(img, rng)
        for _ in range(int(rng.integers(1, 6))):
            distractor(img, rng)
        boxes = [plastic(img, rng, murky) for _ in range(int(rng.integers(1, 5)))]
        img = cv2.GaussianBlur(img, (3, 3), 0)
        name = f"demo_{i:04d}.jpg"
        imwrite(out / "images" / name, img)
        with open(out / "annotations" / f"demo_{i:04d}.xml", "w", encoding="utf-8") as f:
            f.write(voc_xml(name, args.width, args.height, boxes))
    print(f"Wrote {args.n} synthetic images with VOC annotations to {out}")


if __name__ == "__main__":
    main()
