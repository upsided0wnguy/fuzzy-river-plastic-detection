"""Step 03 - run each trained detector at a low threshold and compute the fuzzy features.

For every split (train, val, test) and every detector this writes
  outputs/<model>/detections_<split>.csv   one row per candidate box: image, box, conf, g, t, s, k
  outputs/<model>/images_<split>.csv       one row per image: size, number of boxes, timings (ms)

    python scripts/03_extract_detections.py
    python scripts/03_extract_detections.py --model yolov8s.pt --splits val test
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from fuzzyplastic.config import SPLITS, base_parser, load_config, model_tags, out_dir, weights_path
from fuzzyplastic.features import FeatureConfig, detection_features
from fuzzyplastic.io_utils import imread, list_images


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None, help="only this detector, e.g. yolov8n.pt")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--device", default=None, help='override detector.device, e.g. "0" or "cpu"')
    args = ap.parse_args()
    cfg = load_config(args.config)
    det = cfg["detector"]
    device = args.device if args.device is not None else det["device"]
    fc = FeatureConfig.from_cfg(cfg)

    from ultralytics import YOLO

    for tag in model_tags(cfg, args.model):
        wpath = weights_path(cfg, tag)
        if not wpath.exists():
            raise SystemExit(f"Missing {wpath}\nRun scripts/02_train_detector.py first.")
        model = YOLO(str(wpath))
        for split in args.splits:
            images = list_images(Path(cfg["paths"]["dataset"]) / "images" / split)
            if not images:
                print(f"[{tag}] no images in split '{split}', skipped")
                continue
            # warm-up so the first image's timing is not inflated by CUDA initialisation
            model.predict(imread(images[0]), conf=det["low_conf"], imgsz=det["imgsz"], device=device, verbose=False)
            det_rows, img_rows = [], []
            for path in tqdm(images, desc=f"[{tag}] {split}", unit="img"):
                img = imread(path)
                h, w = img.shape[:2]
                t0 = time.perf_counter()
                r = model.predict(img, conf=det["low_conf"], iou=det["nms_iou"], imgsz=det["imgsz"],
                                  max_det=det["max_det"], device=device, verbose=False)[0]
                t1 = time.perf_counter()
                boxes = r.boxes.xyxy.cpu().numpy().astype(float)
                conf = r.boxes.conf.cpu().numpy().astype(float)
                feats = detection_features(img, boxes, fc)
                t2 = time.perf_counter()
                for i in range(len(boxes)):
                    det_rows.append((path.name, *boxes[i].round(2), round(conf[i], 5),
                                     feats["g"][i], feats["t"][i], feats["s"][i], feats["k"][i]))
                img_rows.append((path.name, w, h, len(boxes), round(feats["t_img"], 5),
                                 (t1 - t0) * 1000, (t2 - t1) * 1000))
            d = out_dir(cfg, tag)
            det_df = pd.DataFrame(det_rows, columns=["image", "x1", "y1", "x2", "y2", "conf", "g", "t", "s", "k"])
            for col in ("g", "t", "s", "k"):
                det_df[col] = det_df[col].astype(float).round(5)
            det_df.to_csv(d / f"detections_{split}.csv", index=False)
            img_df = pd.DataFrame(img_rows, columns=["image", "width", "height", "n_det", "turbidity",
                                                     "yolo_ms", "feature_ms"])
            img_df.to_csv(d / f"images_{split}.csv", index=False)
            print(f"[{tag}] {split}: {len(images)} images, {len(det_df)} candidate boxes "
                  f"(conf >= {det['low_conf']}), YOLO {img_df.yolo_ms.mean():.1f} ms/img, "
                  f"features {img_df.feature_ms.mean():.1f} ms/img")

    print("\nNext: python scripts/04_tag_conditions.py")


if __name__ == "__main__":
    main()
