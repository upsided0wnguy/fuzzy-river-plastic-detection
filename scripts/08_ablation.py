"""Step 08 - ablation study: remove one fuzzy input at a time (proposal section 7).

For each removed input (glare, turbidity, size, contrast) its clauses are deleted from every rule,
the threshold tau is re-tuned on val, and the test metrics are compared with the full system.

Writes outputs/<model>/ablation.csv and ablation.md.

    python scripts/08_ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from fuzzyplastic.config import base_parser, load_config, model_tags, out_dir
from fuzzyplastic.evaluation import (fuzzy_scores, load_conditions, load_detections, load_gt, load_method_params,
                                     make_evalset, subset_images, to_markdown)

VARIANTS = [("Full system", ()), ("without glare", ("g",)), ("without turbidity", ("t",)),
            ("without size", ("s",)), ("without contrast", ("k",))]


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    iou = float(cfg["evaluation"]["iou"])
    cond = load_conditions(cfg)
    val_images, val_gt = load_gt(cfg, "val")
    test_images, test_gt = load_gt(cfg, "test")
    subsets = [s for s in ("All", "Glare", "Turbid") if s == "All" or cond is not None]

    for tag in model_tags(cfg, args.model):
        d = out_dir(cfg, tag)
        val = load_detections(cfg, tag, "val")
        test = load_detections(cfg, tag, "test")
        es_val, _ = make_evalset(val, val_gt, val_images)
        sets = {}
        for subset in subsets:
            imgs = subset_images(test_images, cond, "test", subset)
            if imgs:
                sets[subset] = make_evalset(test, test_gt, imgs)

        rows = []
        for method, params in load_method_params(cfg, tag).items():
            for name, drop in VARIANTS:
                _, tau = es_val.best_f1(fuzzy_scores(val, params, cfg, drop), iou)
                scores = fuzzy_scores(test, params, cfg, drop)
                for subset, (es, mask) in sets.items():
                    r = es.evaluate(scores[mask], tau, iou)
                    rows.append({"Model": tag, "Method": method, "Variant": name, "Subset": subset,
                                 "Threshold": tau, "Precision": r["precision"], "Recall": r["recall"],
                                 "F1": r["F1"], "FPPI": r["FPPI"], "AP50": r["AP50"]})
        df = pd.DataFrame(rows)
        full = df[df["Variant"] == "Full system"].set_index(["Method", "Subset"])
        df["dF1"] = [r.F1 - full.loc[(r.Method, r.Subset), "F1"] for r in df.itertuples()]
        df["dFPPI"] = [r.FPPI - full.loc[(r.Method, r.Subset), "FPPI"] for r in df.itertuples()]
        df.to_csv(d / "ablation.csv", index=False)

        md = [f"# Ablation study - {tag}\n",
              "dF1 / dFPPI = change against the full system (negative dF1 or positive dFPPI means the "
              "removed input was helping).\n"]
        for (method, subset), part in df.groupby(["Method", "Subset"], sort=False):
            md.append(f"\n## {method}, {subset} test images\n")
            md.append(to_markdown(part[["Variant", "Threshold", "Precision", "Recall", "F1", "FPPI", "AP50",
                                        "dF1", "dFPPI"]]))
        text = "\n".join(md) + "\n"
        with open(d / "ablation.md", "w", encoding="utf-8") as f:
            f.write(text)
        print(text)

    print("Next: python scripts/09_visualize.py")


if __name__ == "__main__":
    main()
