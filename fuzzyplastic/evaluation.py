"""Shared helpers for steps 05-09: detections, ground truth, test subsets and method scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import out_dir
from .fuzzy_system import MamdaniFIS, load_params
from .io_utils import load_split
from .metrics import EvalSet

METHODS = {
    "B1": "YOLOv8, default threshold",
    "B2": "YOLOv8, threshold tuned on val",
    "P1": "YOLOv8 + fuzzy (hand-designed MFs)",
    "P2": "YOLOv8 + fuzzy (data-tuned MFs)",
}
SUBSETS = ("All", "Normal", "Glare", "Turbid")
CONDITION_SUBSETS = set(SUBSETS)
SITE_NAMES = {"tudgv": "TUD-GV", "oostpoort": "Oostpoort", "jakarta": "Jakarta",
              "groningen": "Groningen", "amsterdam": "Amsterdam", "hcmc": "HCMC"}


def load_detections(cfg: dict, tag: str, split: str) -> pd.DataFrame:
    path = out_dir(cfg, tag) / f"detections_{split}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}\nRun scripts/03_extract_detections.py first.")
    df = pd.read_csv(path)
    df["image"] = df["image"].astype(str)
    df["c"] = df["conf"].astype(float)       # 'c' is the fuzzy name of the confidence input
    return df.reset_index(drop=True)


_GT_CACHE: dict = {}


def load_gt(cfg: dict, split: str) -> tuple[list[str], dict[str, np.ndarray]]:
    key = (cfg["paths"]["dataset"], split)
    if key not in _GT_CACHE:
        names, gt, _ = load_split(cfg["paths"]["dataset"], split)
        if not names:
            raise SystemExit(f"No images found for split '{split}' in {cfg['paths']['dataset']}")
        _GT_CACHE[key] = (names, gt)
    return _GT_CACHE[key]


def load_conditions(cfg: dict) -> pd.DataFrame | None:
    """Manual tags (conditions.csv) take priority over automatic ones (conditions_auto.csv)."""
    base = Path(cfg["paths"]["outputs"])
    for name in ("conditions.csv", "conditions_auto.csv"):
        p = base / name
        if p.exists():
            df = pd.read_csv(p)
            df["image"] = df["image"].astype(str)
            return df
    return None


def load_site_map(cfg: dict) -> dict[str, str]:
    """{image name: site} from the dataset manifest (written by step 01 for litter_xsite data)."""
    p = Path(cfg["paths"]["dataset"]) / "manifest.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    if "site" not in df.columns:
        return {}
    return dict(zip(df["image"].astype(str), df["site"].astype(str)))


def subset_label(subset: str) -> str:
    """'site:jakarta' -> 'Jakarta'; condition subsets keep their name."""
    if subset.startswith("site:"):
        site = subset[5:]
        return SITE_NAMES.get(site, site.capitalize())
    return subset


def subset_images(images: list[str], cond: pd.DataFrame | None, split: str, subset: str,
                  site_of: dict[str, str] | None = None) -> list[str]:
    """Images of one test subset: All, Normal, Glare, Turbid, or site:<name>."""
    if subset == "All":
        return list(images)
    if subset.startswith("site:"):
        site = subset[5:]
        return [i for i in images if (site_of or {}).get(i) == site]
    if cond is None:
        return []
    c = cond[cond["split"] == split].set_index("image")
    glare = c["is_glare"].astype(int).astype(bool)
    turbid = c["is_turbid"].astype(int).astype(bool)
    if subset == "Glare":
        chosen = set(c.index[glare])
    elif subset == "Turbid":
        chosen = set(c.index[turbid])
    elif subset == "Normal":
        chosen = set(c.index[~glare & ~turbid])
    else:
        raise ValueError(f"Unknown subset {subset}")
    return [i for i in images if i in chosen]


def make_evalset(det_df: pd.DataFrame, gt: dict, images: list[str]) -> tuple[EvalSet, np.ndarray]:
    """EvalSet for some images, and the boolean mask that selects their detections."""
    mask = det_df["image"].isin(set(images)).to_numpy()
    return EvalSet.from_frame(det_df[mask], gt, images), mask


def fuzzy_scores(det_df: pd.DataFrame, params: dict, cfg: dict, drop=()) -> np.ndarray:
    fz = cfg.get("fuzzy", {}) or {}
    fis = MamdaniFIS(params, drop=drop, n_points=int(fz.get("universe_points", 101)))
    return fis.score(det_df, tie_break=float(fz.get("tie_break", 1e-3)))


def load_method_params(cfg: dict, tag: str) -> dict[str, dict]:
    """{'P1': params, 'P2': params} for whichever membership files exist."""
    d = out_dir(cfg, tag)
    out = {}
    for method, name in (("P1", "mf_hand.json"), ("P2", "mf_tuned.json")):
        if (d / name).exists():
            out[method] = load_params(d / name)
    if "P1" not in out:
        raise SystemExit(f"Missing {d / 'mf_hand.json'}\nRun scripts/05_init_membership.py first.")
    return out


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Small Markdown table writer (avoids the optional 'tabulate' dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
