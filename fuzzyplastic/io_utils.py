"""Image and YOLO-label input/output helpers (Windows-safe)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def imread(path: str | Path) -> np.ndarray:
    """cv2.imread that also works with non-ASCII paths on Windows. Returns BGR uint8."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Cannot encode image: {path}")
    buf.tofile(str(path))


def image_size(path: str | Path) -> tuple[int, int]:
    """(width, height) without decoding the whole image."""
    with Image.open(path) as im:
        return im.size


def parse_yolo_lines(lines: list[str], w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLO txt lines -> (class ids (M,), boxes xyxy in pixels (M,4)).

    Polygon lines (YOLO segmentation exports) are converted to their bounding box.
    """
    classes, boxes = [], []
    for line in lines:
        vals = line.strip().split()
        if len(vals) < 5:
            continue
        cls = int(float(vals[0]))
        nums = np.array([float(v) for v in vals[1:]], dtype=float)
        if len(nums) == 4:
            xc, yc, bw, bh = nums
            x1, y1, x2, y2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
        else:  # polygon: x1 y1 x2 y2 ...
            xs, ys = nums[0::2], nums[1::2]
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        classes.append(cls)
        boxes.append([x1 * w, y1 * h, x2 * w, y2 * h])
    if not boxes:
        return np.zeros(0, dtype=int), np.zeros((0, 4), dtype=float)
    b = np.array(boxes, dtype=float)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return np.array(classes, dtype=int), b


def read_yolo_labels(path: str | Path, w: int, h: int) -> np.ndarray:
    """Boxes (M,4) xyxy in pixels; empty array if the label file is missing or empty."""
    path = Path(path)
    if not path.exists():
        return np.zeros((0, 4), dtype=float)
    with open(path, "r", encoding="utf-8") as f:
        _, boxes = parse_yolo_lines(f.readlines(), w, h)
    return boxes


def write_yolo_labels(path: str | Path, boxes_xyxy, w: int, h: int, cls: int = 0) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for x1, y1, x2, y2 in np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4):
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def load_split(dataset_dir: str | Path, split: str) -> tuple[list[str], dict[str, np.ndarray], dict[str, tuple[int, int]]]:
    """Return (image names, ground-truth boxes per image, (w, h) per image) for one split."""
    dataset_dir = Path(dataset_dir)
    images = list_images(dataset_dir / "images" / split)
    names, gt, sizes = [], {}, {}
    for p in images:
        w, h = image_size(p)
        names.append(p.name)
        sizes[p.name] = (w, h)
        gt[p.name] = read_yolo_labels(dataset_dir / "labels" / split / f"{p.stem}.txt", w, h)
    return names, gt, sizes
