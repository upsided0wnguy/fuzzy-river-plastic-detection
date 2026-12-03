"""Step 02 - fine-tune the YOLOv8 detectors (proposal section 5.1).

Trains every model in detector.models (default YOLOv8n and YOLOv8s, COCO-pretrained), copies
best.pt to weights/<model>_best.pt and records Ultralytics' own test-set mAP for reference.

    python scripts/02_train_detector.py
    python scripts/02_train_detector.py --model yolov8n.pt --epochs 50
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fuzzyplastic.config import base_parser, dataset_yaml, load_config, model_tag, out_dir, weights_path


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None, help="train only this model, e.g. yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=None, help="override detector.epochs")
    ap.add_argument("--device", default=None, help='override detector.device, e.g. "0" or "cpu"')
    args = ap.parse_args()
    cfg = load_config(args.config)
    det = cfg["detector"]
    if args.device is not None:
        det["device"] = args.device

    from ultralytics import YOLO

    data_yaml = dataset_yaml(cfg)
    runs = Path(cfg["paths"]["runs"])
    models = [m for m in det["models"] if args.model is None or model_tag(m) == model_tag(args.model)]
    if not models:
        raise SystemExit(f"{args.model} is not listed in detector.models")

    for model_name in models:
        tag = model_tag(model_name)
        print(f"\n=== Training {model_name} ===")
        model = YOLO(model_name)
        model.train(
            data=str(data_yaml),
            imgsz=det["imgsz"],
            epochs=args.epochs or det["epochs"],
            patience=det["patience"],
            batch=det["batch"],
            workers=det["workers"],
            device=det["device"],
            project=str(runs),
            name=tag,
            exist_ok=True,
            seed=cfg["dataset"].get("seed", 42),
            plots=det.get("plots", True),
            verbose=True,
        )
        best = Path(getattr(model.trainer, "best", runs / tag / "weights" / "best.pt"))
        if not best.exists():
            best = runs / tag / "weights" / "last.pt"
        dest = weights_path(cfg, tag)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dest)
        print(f"Saved {dest}")

        # Reference numbers from Ultralytics' evaluator (conf=0.001, all detections).
        val = YOLO(str(dest)).val(data=str(data_yaml), split="test", imgsz=det["imgsz"], batch=det["batch"],
                                  device=det["device"], conf=0.001, iou=0.6, plots=False,
                                  project=str(runs), name=f"{tag}_test", exist_ok=True, verbose=False)
        ref = {"mAP50": float(val.box.map50), "mAP50_95": float(val.box.map),
               "precision": float(val.box.mp), "recall": float(val.box.mr)}
        with open(out_dir(cfg, tag) / "ultralytics_test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(ref, f, indent=2)
        print(f"Ultralytics test metrics for {tag}: {ref}")

    print("\nNext: python scripts/03_extract_detections.py")


if __name__ == "__main__":   # required on Windows: data-loader workers re-import this file
    main()
