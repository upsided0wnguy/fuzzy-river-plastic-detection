"""Step 06 - data-tuned membership functions P2 (proposal section 5.6, optional).

Keeps the rule base fixed and tunes the 12 membership breakpoints on the validation set to
maximise F1 (at the best threshold tau). Search = random search around the hand-designed
system, then a (1+1) evolution strategy with step-size adaptation. The rules stay readable.

Writes outputs/<model>/mf_tuned.json, tuning_log.csv and fuzzy_system_P2.md.

    python scripts/06_tune_membership.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from fuzzyplastic.config import base_parser, load_config, model_tags, out_dir
from fuzzyplastic.evaluation import fuzzy_scores, load_detections, load_gt, make_evalset
from fuzzyplastic.fuzzy_system import (PARAM_BOUNDS, PARAM_KEYS, describe_params, load_params, params_to_vector,
                                       save_params, vector_to_params)


def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    tcfg = cfg.get("tuning", {}) or {}
    n_random = int(tcfg.get("random_iterations", 300))
    n_refine = int(tcfg.get("refine_iterations", 200))
    iou = float(cfg["evaluation"]["iou"])
    lo = np.array([PARAM_BOUNDS[k][0] for k in PARAM_KEYS])
    hi = np.array([PARAM_BOUNDS[k][1] for k in PARAM_KEYS])
    span = hi - lo

    for tag in model_tags(cfg, args.model):
        d = out_dir(cfg, tag)
        val = load_detections(cfg, tag, "val")
        images, gt = load_gt(cfg, "val")
        es, _ = make_evalset(val, gt, images)
        hand = load_params(d / "mf_hand.json")
        rng = np.random.default_rng(int(tcfg.get("seed", 0)))

        def evaluate(vec):
            params = vector_to_params(vec)
            f1, tau = es.best_f1(fuzzy_scores(val, params, cfg), iou)
            return f1, tau, params_to_vector(params)

        t0 = time.perf_counter()
        f1_hand, tau_hand, x0 = evaluate(params_to_vector(hand))
        best_f1, best_tau, best_x = f1_hand, tau_hand, x0
        log = [{"step": 0, "stage": "hand", "f1": f1_hand, "tau": tau_hand, "best_f1": best_f1}]
        print(f"[{tag}] val F1 of hand-designed P1: {f1_hand:.4f} (tau={tau_hand:.3f}); "
              f"{len(val)} val detections")

        # stage 1: random search (half global, half around the hand-designed system)
        for i in range(1, n_random + 1):
            x = rng.uniform(lo, hi) if i % 2 else np.clip(x0 + rng.normal(0, 0.15 * span), lo, hi)
            f1, tau, xs = evaluate(x)
            if f1 > best_f1 + 1e-9:
                best_f1, best_tau, best_x = f1, tau, xs
            log.append({"step": i, "stage": "random", "f1": f1, "tau": tau, "best_f1": best_f1})

        # stage 2: (1+1) evolution strategy, 1/5 success rule for the step size
        sigma = 0.08 * span
        for j in range(1, n_refine + 1):
            x = np.clip(best_x + rng.normal(0, sigma), lo, hi)
            f1, tau, xs = evaluate(x)
            if f1 > best_f1 + 1e-9:
                best_f1, best_tau, best_x = f1, tau, xs
                sigma = np.minimum(sigma * 1.22, 0.3 * span)
            else:
                sigma = np.maximum(sigma * 0.95, 0.005 * span)
            log.append({"step": n_random + j, "stage": "refine", "f1": f1, "tau": tau, "best_f1": best_f1})
            if j % 50 == 0:
                print(f"  refine {j}/{n_refine}: best val F1 {best_f1:.4f}")

        tuned = vector_to_params(best_x)
        save_params(tuned, d / "mf_tuned.json", meta={
            "method": "P2", "val_f1_hand": f1_hand, "val_f1_tuned": best_f1, "val_tau": best_tau,
            "random_iterations": n_random, "refine_iterations": n_refine,
            "seconds": round(time.perf_counter() - t0, 1)})
        pd.DataFrame(log).to_csv(d / "tuning_log.csv", index=False)
        with open(d / "fuzzy_system_P2.md", "w", encoding="utf-8") as f:
            f.write(f"# Fuzzy system P2 (data-tuned membership functions) - {tag}\n\n"
                    f"Validation F1: {f1_hand:.4f} (P1) -> {best_f1:.4f} (P2).\n\n{describe_params(tuned)}\n\n"
                    "Rule base: unchanged from P1.\n")
        print(f"[{tag}] val F1 {f1_hand:.4f} -> {best_f1:.4f} in {time.perf_counter() - t0:.0f} s; "
              f"wrote {d / 'mf_tuned.json'}")

    print("\nNext: python scripts/07_evaluate.py")


if __name__ == "__main__":
    main()
