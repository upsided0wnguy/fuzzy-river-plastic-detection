"""Step 04 - tag val and test images as Normal / Glare / Turbid (proposal section 6).

Each image gets an image-level glare score (share of glare pixels) and turbidity score. Images in
the top 20% (config: conditions.*_quantile, thresholds from val + test together) are tagged.
An image can be both Glare and Turbid; Normal means neither.

Outputs
  outputs/conditions_auto.csv      automatic tags
  outputs/conditions_check/*.jpg   contact sheets of tagged test images, to check by eye

Manual check: copy conditions_auto.csv to conditions.csv, fix the is_glare / is_turbid columns
(0 or 1) where the contact sheets show a wrong tag, and save. Steps 07-09 use conditions.csv
when it exists.

    python scripts/04_tag_conditions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from fuzzyplastic.config import base_parser, load_config, out_dir
from fuzzyplastic.features import FeatureConfig, image_level_scores
from fuzzyplastic.io_utils import imread, imwrite, list_images


def contact_sheet(paths: list[Path], scores: list[float], title: str, out_path: Path,
                  cols: int = 6, tile_w: int = 256, max_tiles: int = 48) -> None:
    paths, scores = paths[:max_tiles], scores[:max_tiles]
    if not paths:
        return
    tiles = []
    for p, s in zip(paths, scores):
        img = imread(p)
        h, w = img.shape[:2]
        tile = cv2.resize(img, (tile_w, max(1, int(h * tile_w / w))))
        cv2.rectangle(tile, (0, 0), (tile_w, 20), (0, 0, 0), -1)
        cv2.putText(tile, f"{p.name[:24]}  {s:.3f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    header = np.zeros((36, sheet.shape[1], 3), np.uint8)
    cv2.putText(header, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    imwrite(out_path, np.vstack([header, sheet]))


def main():
    ap = base_parser(__doc__.splitlines()[0])
    args = ap.parse_args()
    cfg = load_config(args.config)
    fc = FeatureConfig.from_cfg(cfg)
    qg = float(cfg["conditions"]["glare_quantile"])
    qt = float(cfg["conditions"]["turbid_quantile"])

    rows = []
    for split in ("val", "test"):
        for p in tqdm(list_images(Path(cfg["paths"]["dataset"]) / "images" / split), desc=split, unit="img"):
            glare, turbidity = image_level_scores(imread(p), fc)
            rows.append({"image": p.name, "split": split, "glare_score": round(glare, 5),
                         "turbidity_score": round(turbidity, 5), "path": str(p)})
    if not rows:
        raise SystemExit("No val/test images found. Run scripts/01_prepare_dataset.py first.")
    df = pd.DataFrame(rows)
    g_thr = float(df["glare_score"].quantile(qg))
    t_thr = float(df["turbidity_score"].quantile(qt))
    df["is_glare"] = ((df["glare_score"] >= g_thr) & (df["glare_score"] > 0)).astype(int)
    df["is_turbid"] = (df["turbidity_score"] >= t_thr).astype(int)

    base = out_dir(cfg)
    df.drop(columns="path").to_csv(base / "conditions_auto.csv", index=False)

    test = df[df["split"] == "test"]
    print(f"Glare threshold {g_thr:.4f} (share of glare pixels), turbidity threshold {t_thr:.3f}")
    print(f"Test images: {len(test)} | Glare {test.is_glare.sum()} | Turbid {test.is_turbid.sum()} | "
          f"Normal {((test.is_glare == 0) & (test.is_turbid == 0)).sum()}")

    check = base / "conditions_check"
    for col, score, name in (("is_glare", "glare_score", "Glare"), ("is_turbid", "turbidity_score", "Turbid")):
        sel = test[test[col] == 1].sort_values(score, ascending=False)
        contact_sheet([Path(p) for p in sel["path"]], sel[score].tolist(),
                      f"{name} subset (test) - check these by eye", check / f"{name.lower()}_test.jpg")
        border = test[test[col] == 0].sort_values(score, ascending=False).head(12)
        contact_sheet([Path(p) for p in border["path"]], border[score].tolist(),
                      f"Not tagged {name}, highest scores - borderline cases", check / f"{name.lower()}_borderline.jpg")
    if (base / "conditions.csv").exists():
        print("Note: outputs/conditions.csv (your manual version) exists and will be used by steps 07-09.")
    print(f"Wrote {base / 'conditions_auto.csv'} and contact sheets in {check}")
    print("\nNext: python scripts/05_init_membership.py")


if __name__ == "__main__":
    main()
