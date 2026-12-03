"""Run the whole pipeline (steps 01-09) in order, stopping at the first error.

    python run_pipeline.py                         # full experiment with config.yaml
    python run_pipeline.py --src D:/data/FloW-Img  # source dataset folder for step 01
    python run_pipeline.py --from 3                # resume at step 03 (dataset and weights exist)
    python run_pipeline.py --from 5 --to 9         # only the fuzzy part, after editing rules or features
    python run_pipeline.py --config config_demo.yaml --demo   # smoke test on synthetic data
    python run_pipeline.py --device cpu            # no GPU
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    0: "00_make_demo_data.py",
    1: "01_prepare_dataset.py",
    2: "02_train_detector.py",
    3: "03_extract_detections.py",
    4: "04_tag_conditions.py",
    5: "05_init_membership.py",
    6: "06_tune_membership.py",
    7: "07_evaluate.py",
    8: "08_ablation.py",
    9: "09_visualize.py",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="end", type=int, default=9)
    ap.add_argument("--src", default=None, help="source dataset folder for step 01")
    ap.add_argument("--demo", action="store_true", help="also generate the synthetic dataset (step 00)")
    ap.add_argument("--skip-tuning", action="store_true", help="skip step 06 (P2)")
    ap.add_argument("--device", default=None, help='override detector.device for steps 02-03, e.g. "cpu"')
    args = ap.parse_args()

    config = str((ROOT / args.config) if not Path(args.config).is_absolute() else Path(args.config))
    start = 0 if args.demo and args.start <= 1 else args.start
    t_all = time.time()
    for n in range(start, args.end + 1):
        if n == 6 and args.skip_tuning:
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / STEPS[n])]
        if n == 0:
            cmd += ["--out", str(ROOT / "data" / "raw" / "demo")]
        else:
            cmd += ["--config", config]
        if n == 1:
            cmd += ["--overwrite"] + (["--src", args.src] if args.src else [])
        if n in (2, 3) and args.device is not None:
            cmd += ["--device", args.device]
        print(f"\n{'=' * 70}\nStep {n:02d}: {STEPS[n]}\n{'=' * 70}", flush=True)
        t0 = time.time()
        if subprocess.call(cmd, cwd=str(ROOT)) != 0:
            sys.exit(f"Step {n:02d} failed. Fix the error above, then resume with:  "
                     f"python run_pipeline.py --config {args.config} --from {n}")
        print(f"Step {n:02d} done in {time.time() - t0:.0f} s")
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()
