"""Step 07 - compare B1, B2, P1 and P2 on the test set (proposal section 7).

  B1  YOLOv8, default threshold 0.25
  B2  YOLOv8, threshold tuned on val for best F1
  P1  YOLOv8 + fuzzy refinement, hand-designed membership functions (tau tuned on val)
  P2  YOLOv8 + fuzzy refinement, data-tuned membership functions (tau tuned on val)

Every method ranks the same candidate pool (conf >= detector.low_conf), so mAP differences come
only from re-scoring. Metrics: precision, recall, F1 and FPPI at the chosen threshold, AP@0.5 and
AP@0.5:0.95, on All / Normal / Glare / Turbid test images and on each site (site:<name> subsets,
litter_xsite data), plus the extra time per image.

Outputs per detector: results_test.csv, results_test.md, scores_test.csv, thresholds.json
and outputs/summary.md for all detectors.

    python scripts/07_evaluate.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from fuzzyplastic.config import base_parser, load_config, model_tags, out_dir
from fuzzyplastic.evaluation import (METHODS, fuzzy_scores, load_conditions, load_detections, load_gt,
                                     load_method_params, load_site_map, make_evalset, subset_images,
                                     subset_label, to_markdown)

SHOW = ["Method", "Threshold", "Precision", "Recall", "F1", "FPPI", "AP50", "AP50_95", "TP", "FP", "FN"]


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    iou = float(cfg["evaluation"]["iou"])
    subsets = cfg["evaluation"].get("subsets", ["All", "Normal", "Glare", "Turbid"])
    cond = load_conditions(cfg)
    if cond is None:
        print("No conditions file found: Normal/Glare/Turbid are skipped (run 04_tag_conditions.py).")
    site_of = load_site_map(cfg)
    val_images, val_gt = load_gt(cfg, "val")
    test_images, test_gt = load_gt(cfg, "test")
    summary = ["# Results summary (test set)\n"]

    for tag in model_tags(cfg, args.model):
        d = out_dir(cfg, tag)
        val = load_detections(cfg, tag, "val")
        test = load_detections(cfg, tag, "test")
        params = load_method_params(cfg, tag)
        methods = ["B1", "B2"] + [m for m in ("P1", "P2") if m in params]

        val_scores = {"B1": val["c"].to_numpy(), "B2": val["c"].to_numpy()}
        test_scores = {"B1": test["c"].to_numpy(), "B2": test["c"].to_numpy()}
        fis_ms = {}
        for m in ("P1", "P2"):
            if m in params:
                val_scores[m] = fuzzy_scores(val, params[m], cfg)
                t0 = time.perf_counter()
                test_scores[m] = fuzzy_scores(test, params[m], cfg)
                fis_ms[m] = (time.perf_counter() - t0) * 1000 / max(len(test_images), 1)

        es_val, _ = make_evalset(val, val_gt, val_images)
        taus, val_f1 = {"B1": float(cfg["evaluation"]["b1_threshold"])}, {}
        val_f1["B1"] = es_val.at_threshold(val_scores["B1"], taus["B1"], iou)["F1"]
        for m in methods[1:]:
            val_f1[m], taus[m] = es_val.best_f1(val_scores[m], iou)

        rows = []
        for subset in subsets:
            imgs = subset_images(test_images, cond, "test", subset, site_of)
            if not imgs:
                continue
            es, mask = make_evalset(test, test_gt, imgs)
            for m in methods:
                r = es.evaluate(test_scores[m][mask], taus[m], iou)
                rows.append({"Model": tag, "Subset": subset_label(subset), "Method": m, "Description": METHODS[m],
                             "Threshold": taus[m], "Precision": r["precision"], "Recall": r["recall"],
                             "F1": r["F1"], "FPPI": r["FPPI"], "AP50": r["AP50"], "AP50_95": r["AP50_95"],
                             "TP": r["TP"], "FP": r["FP"], "FN": r["FN"],
                             "Images": r["n_images"], "GT": r["n_gt"]})
        res = pd.DataFrame(rows)
        res.to_csv(d / "results_test.csv", index=False)

        # per-detection scores and keep/reject decisions, used by 09_visualize.py
        sc = test[["image", "x1", "y1", "x2", "y2", "c", "g", "t", "s", "k"]].copy()
        for m in methods:
            sc[f"score_{m}"] = test_scores[m]
            sc[f"keep_{m}"] = (test_scores[m] >= taus[m]).astype(int)
        sc.to_csv(d / "scores_test.csv", index=False)
        with open(d / "thresholds.json", "w", encoding="utf-8") as f:
            json.dump({"thresholds": taus, "val_F1": val_f1}, f, indent=2)

        img_df = pd.read_csv(d / "images_test.csv")
        timing = {"YOLO inference (ms/img)": img_df["yolo_ms"].mean(),
                  "Feature extraction (ms/img)": img_df["feature_ms"].mean()}
        for m, v in fis_ms.items():
            timing[f"Fuzzy inference {m} (ms/img)"] = v
        ref_path = d / "ultralytics_test_metrics.json"
        ref = json.load(open(ref_path, encoding="utf-8")) if ref_path.exists() else None

        md = [f"# Test results - {tag}\n",
              "Thresholds were chosen on the validation set (B1 uses the default 0.25).\n"]
        for subset in res["Subset"].unique():
            part = res[res["Subset"] == subset]
            n_img, n_gt = int(part["Images"].iloc[0]), int(part["GT"].iloc[0])
            md.append(f"\n## {subset} ({n_img} images, {n_gt} objects)\n")
            md.append(to_markdown(part[SHOW]))
            b2 = part[part["Method"] == "B2"].iloc[0]
            for m in ("P1", "P2"):
                if m in part["Method"].values:
                    p = part[part["Method"] == m].iloc[0]
                    fp_change = (f"{(p['FPPI'] - b2['FPPI']) / b2['FPPI'] * 100:+.1f}%" if b2["FPPI"] > 0
                                 else "B2 has no false positives")
                    md.append(f"\n{m} vs B2: F1 {p['F1'] - b2['F1']:+.3f}, recall {p['Recall'] - b2['Recall']:+.3f}, "
                              f"FPPI {p['FPPI'] - b2['FPPI']:+.3f} ({fp_change}), AP50 {p['AP50'] - b2['AP50']:+.3f}")
        md.append("\n## Extra cost\n")
        md += [f"- {k}: {v:.2f}" for k, v in timing.items()]
        if ref:
            md.append(f"\nReference (Ultralytics evaluator, conf=0.001): mAP50 {ref['mAP50']:.3f}, "
                      f"mAP50-95 {ref['mAP50_95']:.3f}")
        text = "\n".join(md) + "\n"
        with open(d / "results_test.md", "w", encoding="utf-8") as f:
            f.write(text)
        summary.append(text.replace("# Test results", "## Test results"))
        print(text)

    with open(out_dir(cfg) / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(summary))
    print(f"Wrote {out_dir(cfg) / 'summary.md'}\nNext: python scripts/08_ablation.py")


if __name__ == "__main__":
    main()
