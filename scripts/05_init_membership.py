"""Step 05 - build the hand-designed fuzzy system P1 (proposal sections 5.3-5.4).

Membership breakpoints come from feature histograms of the training-set detections
(33rd/66th percentiles for 3-term inputs, medians for 2-term inputs; confidence breakpoints are
fixed in the config). Writes outputs/<model>/mf_hand.json and fuzzy_system_P1.md
(membership table + rule base, ready to paste into the report).

    python scripts/05_init_membership.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fuzzyplastic.config import base_parser, load_config, model_tags, out_dir
from fuzzyplastic.evaluation import load_detections
from fuzzyplastic.fuzzy_system import RULES, describe_params, init_params_from_features, save_params


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    for tag in model_tags(cfg, args.model):
        try:
            train = load_detections(cfg, tag, "train")
        except SystemExit:
            print(f"[{tag}] no training detections found; using default breakpoints")
            train = None
        params = init_params_from_features(train, cfg)
        d = out_dir(cfg, tag)
        save_params(params, d / "mf_hand.json", meta={"method": "P1", "source": "training-set feature percentiles",
                                                       "n_train_detections": 0 if train is None else len(train)})
        rules = "\n".join(f"- {r.text()}  ({r.note})" for r in RULES)
        text = (f"# Fuzzy system P1 (hand-designed) - {tag}\n\n## Membership functions\n\n"
                f"{describe_params(params)}\n\n## Rule base ({len(RULES)} rules)\n\n{rules}\n\n"
                "Inference: Mamdani, AND = min, implication = min, aggregation = max, centroid defuzzification.\n")
        with open(d / "fuzzy_system_P1.md", "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[{tag}] wrote {d / 'mf_hand.json'}")
        print(describe_params(params))

    print("\nNext: python scripts/06_tune_membership.py")


if __name__ == "__main__":
    main()
