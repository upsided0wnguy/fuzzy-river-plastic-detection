"""The five fuzzy input features (proposal section 5.2), all scaled to [0, 1].

c  Detector confidence         YOLO score (taken as is)
g  Glare                       share of box pixels with HSV value > 0.9 and saturation < 0.15
t  Turbidity (image level)     0.7 * share of brown-yellow pixels + 0.3 * mean saturation,
                               measured on the water area (image minus detection boxes)
s  Relative size               log10(box area / image area), mapped from [-5, -1] to [0, 1]
k  Colour contrast             CIELAB distance between the box and a ring of water around it

Integral images make every per-box feature O(1). Large frames are first subsampled with
nearest-neighbour resizing to at most `max_side` pixels: every feature is a share or a mean of
pixel values, which a pixel subsample estimates without bias, and it cuts the cost about 4x for
1080p frames. Set max_side to 0 to use full resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import cv2
import numpy as np


@dataclass
class FeatureConfig:
    glare_v_min: float = 0.90
    glare_s_max: float = 0.15
    ring_scale: float = 2.0
    contrast_scale: float = 50.0
    size_log_min: float = -5.0
    size_log_max: float = -1.0
    brown_h_min: int = 8
    brown_h_max: int = 35
    brown_s_min: float = 0.15
    brown_v_min: float = 0.15
    brown_v_max: float = 0.90
    turbidity_brown_weight: float = 0.7
    max_side: int = 960

    @classmethod
    def from_cfg(cls, cfg: dict) -> "FeatureConfig":
        d = cfg.get("features", {}) or {}
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


def _colour_masks(img_bgr: np.ndarray, fc: FeatureConfig):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glare = (v >= fc.glare_v_min * 255) & (s <= fc.glare_s_max * 255)
    brown = ((h >= fc.brown_h_min) & (h <= fc.brown_h_max)
             & (s >= fc.brown_s_min * 255)
             & (v >= fc.brown_v_min * 255) & (v <= fc.brown_v_max * 255))
    return hsv, glare, brown


def _turbidity(hsv: np.ndarray, brown: np.ndarray, water: np.ndarray | None, fc: FeatureConfig) -> float:
    if water is None or water.sum() < 0.01 * water.size:
        water = np.ones(brown.shape, dtype=bool)
    brown_share = float(brown[water].mean())
    mean_sat = float(hsv[..., 1][water].mean()) / 255.0
    w = fc.turbidity_brown_weight
    return float(np.clip(w * brown_share + (1.0 - w) * mean_sat, 0.0, 1.0))


def _subsample(img_bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Nearest-neighbour subsample so the longer side is at most max_side (scale <= 1)."""
    H, W = img_bgr.shape[:2]
    if not max_side or max(H, W) <= max_side:
        return img_bgr, 1.0
    scale = max_side / max(H, W)
    small = cv2.resize(img_bgr, (max(1, round(W * scale)), max(1, round(H * scale))),
                       interpolation=cv2.INTER_NEAREST)
    return small, scale


def image_level_scores(img_bgr: np.ndarray, fc: FeatureConfig) -> tuple[float, float]:
    """(share of glare pixels in the whole image, image turbidity). Used to tag test subsets."""
    img_bgr, _ = _subsample(img_bgr, fc.max_side)
    hsv, glare, brown = _colour_masks(img_bgr, fc)
    return float(glare.mean()), _turbidity(hsv, brown, None, fc)


def _int_boxes(boxes: np.ndarray, W: int, H: int):
    x1 = np.clip(np.floor(boxes[:, 0]), 0, W - 1).astype(np.int64)
    y1 = np.clip(np.floor(boxes[:, 1]), 0, H - 1).astype(np.int64)
    x2 = np.clip(np.ceil(boxes[:, 2]), x1 + 1, W).astype(np.int64)
    y2 = np.clip(np.ceil(boxes[:, 3]), y1 + 1, H).astype(np.int64)
    return x1, y1, x2, y2


def _rect_sum(integral: np.ndarray, x1, y1, x2, y2) -> np.ndarray:
    return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]


def detection_features(img_bgr: np.ndarray, boxes_xyxy, fc: FeatureConfig) -> dict[str, np.ndarray]:
    """Compute g, t, s, k for every detection box of one image.

    Returns a dict of arrays of shape (N,) plus 't_img' (the image turbidity, a float).
    """
    H0, W0 = img_bgr.shape[:2]
    boxes_full = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    n = len(boxes_full)
    img_bgr, scale = _subsample(img_bgr, fc.max_side)
    boxes = boxes_full * scale
    H, W = img_bgr.shape[:2]
    hsv, glare, brown = _colour_masks(img_bgr, fc)

    x1, y1, x2, y2 = _int_boxes(boxes, W, H)
    water = np.ones((H, W), dtype=bool)
    for i in range(n):
        water[y1[i]:y2[i], x1[i]:x2[i]] = False
    t_img = _turbidity(hsv, brown, water, fc)
    if n == 0:
        empty = np.zeros(0, dtype=float)
        return {"g": empty, "t": empty, "s": empty, "k": empty, "t_img": t_img}

    area = ((x2 - x1) * (y2 - y1)).astype(float)

    # g: glare share inside the box
    ig = cv2.integral(glare.astype(np.uint8))
    g = _rect_sum(ig, x1, y1, x2, y2) / area

    # k: CIELAB distance between the box and the ring of water around it
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    il = cv2.integral(lab)  # (H+1, W+1, 3), float64
    inner = _rect_sum(il, x1, y1, x2, y2)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = (x2 - x1) * fc.ring_scale / 2.0, (y2 - y1) * fc.ring_scale / 2.0
    ex1 = np.clip(np.floor(cx - hw), 0, W).astype(np.int64)
    ey1 = np.clip(np.floor(cy - hh), 0, H).astype(np.int64)
    ex2 = np.clip(np.ceil(cx + hw), 0, W).astype(np.int64)
    ey2 = np.clip(np.ceil(cy + hh), 0, H).astype(np.int64)
    outer = _rect_sum(il, ex1, ey1, ex2, ey2)
    ring_area = ((ex2 - ex1) * (ey2 - ey1)).astype(float) - area
    has_ring = ring_area > 0.5
    inner_mean = inner / area[:, None]
    ring_mean = np.zeros_like(inner_mean)
    ring_mean[has_ring] = (outer[has_ring] - inner[has_ring]) / ring_area[has_ring, None]
    delta_e = np.linalg.norm(inner_mean - ring_mean, axis=1)
    delta_e[~has_ring] = 0.0
    k = np.clip(delta_e / fc.contrast_scale, 0.0, 1.0)

    # s: relative size on a log scale (from the full-resolution box)
    bw = np.clip(boxes_full[:, 2] - boxes_full[:, 0], 1.0, None)
    bh = np.clip(boxes_full[:, 3] - boxes_full[:, 1], 1.0, None)
    rel = np.log10(bw * bh / float(W0 * H0))
    s = np.clip((rel - fc.size_log_min) / (fc.size_log_max - fc.size_log_min), 0.0, 1.0)

    t = np.full(n, t_img, dtype=float)
    return {"g": g.astype(float), "t": t, "s": s.astype(float), "k": k.astype(float), "t_img": t_img}
