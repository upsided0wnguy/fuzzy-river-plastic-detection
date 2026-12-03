"""Detection metrics: precision, recall, F1, FPPI, AP@0.5 and AP@0.5:0.95 (COCO-style).

Matching follows COCO: detections are processed from highest to lowest score, and each one is
matched to the unmatched ground-truth box with the highest IoU >= the threshold. Because this
greedy matching only depends on higher-scored boxes, one pass gives precision and recall at
every possible score threshold.
"""

from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


class EvalSet:
    """Candidate detections + ground truth of a set of images, with IoUs computed once.

    det_images : image name of each detection (length N)
    det_boxes  : (N, 4) xyxy boxes
    gt         : {image name: (M, 4) boxes}
    images     : every image in the set (images without detections still count for FPPI)
    Score arrays passed to the methods below must follow the same detection order.
    """

    def __init__(self, det_images, det_boxes, gt: dict, images):
        self.images = list(images)
        self.n_images = len(self.images)
        img_idx = {name: i for i, name in enumerate(self.images)}
        det_images = np.asarray(det_images)
        det_boxes = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
        if len(det_images) and not all(n in img_idx for n in det_images):
            raise ValueError("Some detections belong to images outside this EvalSet.")
        self.n_det = len(det_images)
        self.det_img = np.array([img_idx[n] for n in det_images], dtype=np.int64)
        self.gt_count = np.array([len(gt.get(n, ())) for n in self.images], dtype=np.int64)
        self.n_gt = int(self.gt_count.sum())
        self.ious: list[list[float]] = [[] for _ in range(self.n_det)]
        self.max_iou = np.zeros(self.n_det)
        for i, name in enumerate(self.images):
            rows = np.nonzero(self.det_img == i)[0]
            g = gt.get(name)
            if len(rows) == 0 or g is None or len(g) == 0:
                continue
            iou = box_iou(det_boxes[rows], g)
            for r, d in enumerate(rows):
                self.ious[d] = iou[r].tolist()
            self.max_iou[rows] = iou.max(axis=1)

    @classmethod
    def from_frame(cls, det_df, gt: dict, images) -> "EvalSet":
        return cls(det_df["image"].to_numpy(), det_df[["x1", "y1", "x2", "y2"]].to_numpy(float), gt, images)

    # ------------------------------------------------------------------ matching
    def match(self, scores, iou_thr: float = 0.5):
        """Return (order, tp): detection indices sorted by score, and TP flags in that order."""
        scores = np.asarray(scores, dtype=float)
        order = np.argsort(-scores, kind="mergesort")
        tp = np.zeros(self.n_det, dtype=bool)
        used = [bytearray(int(c)) for c in self.gt_count]
        candidates = self.max_iou[order] >= iou_thr
        for rank in np.nonzero(candidates)[0]:
            d = order[rank]
            u = used[self.det_img[d]]
            best_j, best_v = -1, iou_thr
            for j, v in enumerate(self.ious[d]):
                if v >= best_v and not u[j]:
                    best_j, best_v = j, v
            if best_j >= 0:
                u[best_j] = 1
                tp[rank] = True
        return order, tp

    # ------------------------------------------------------------------ metrics
    def at_threshold(self, scores, tau: float, iou_thr: float = 0.5) -> dict:
        scores = np.asarray(scores, dtype=float)
        order, tp = self.match(scores, iou_thr)
        k = int(np.searchsorted(-scores[order], -tau, side="right"))  # boxes with score >= tau
        n_tp = int(tp[:k].sum())
        n_fp = k - n_tp
        precision = n_tp / k if k else 0.0
        recall = n_tp / self.n_gt if self.n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        return {"tau": float(tau), "TP": n_tp, "FP": n_fp, "FN": self.n_gt - n_tp,
                "precision": precision, "recall": recall, "F1": f1,
                "FPPI": n_fp / self.n_images if self.n_images else 0.0,
                "n_images": self.n_images, "n_gt": self.n_gt, "n_kept": k}

    def best_f1(self, scores, iou_thr: float = 0.5) -> tuple[float, float]:
        """(best F1, threshold achieving it). Ties prefer the higher threshold."""
        scores = np.asarray(scores, dtype=float)
        if self.n_det == 0 or self.n_gt == 0:
            return 0.0, 1.0
        order, tp = self.match(scores, iou_thr)
        s = scores[order]
        cut = np.nonzero(np.r_[s[1:] != s[:-1], True])[0]   # last box of each tie group
        cum_tp = np.cumsum(tp)[cut]
        n_kept = cut + 1
        precision = cum_tp / n_kept
        recall = cum_tp / self.n_gt
        f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
        i = int(np.argmax(f1))
        return float(f1[i]), float(s[cut[i]])

    def pr_curve(self, scores, iou_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(recall, precision, score) along the ranked list."""
        scores = np.asarray(scores, dtype=float)
        order, tp = self.match(scores, iou_thr)
        cum_tp = np.cumsum(tp)
        precision = cum_tp / np.arange(1, self.n_det + 1)
        recall = cum_tp / max(self.n_gt, 1)
        return recall, precision, scores[order]

    def average_precision(self, scores, iou_thr: float = 0.5) -> float:
        """COCO 101-point interpolated AP for one IoU threshold."""
        if self.n_gt == 0:
            return float("nan")
        if self.n_det == 0:
            return 0.0
        recall, precision, _ = self.pr_curve(scores, iou_thr)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        points = np.linspace(0.0, 1.0, 101)
        idx = np.searchsorted(recall, points, side="left")
        q = np.zeros_like(points)
        ok = idx < len(envelope)
        q[ok] = envelope[idx[ok]]
        return float(q.mean())

    def map50_95(self, scores) -> float:
        return float(np.mean([self.average_precision(scores, t) for t in np.linspace(0.5, 0.95, 10)]))

    def evaluate(self, scores, tau: float, iou_thr: float = 0.5) -> dict:
        res = self.at_threshold(scores, tau, iou_thr)
        res["AP50"] = self.average_precision(scores, 0.5)
        res["AP50_95"] = self.map50_95(scores)
        return res
