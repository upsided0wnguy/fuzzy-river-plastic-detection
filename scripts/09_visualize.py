"""Step 09 - figures for the report, written to outputs/<model>/figures/.

  membership_functions.png   the five inputs and the output, P1 (solid) vs P2 (dashed)
  feature_separation.png     how each input separates true from false detections (val)
  results_by_subset.png      F1 and false positives per image, every method, every subset
  pr_curve.png               precision-recall of detector confidence vs fuzzy scores (test)
  ablation.png               change in F1 when one input is removed
  tuning_curve.png           validation F1 during membership tuning
  qualitative/*.jpg          test images where the fuzzy layer changed decisions, with the
                             rule that fired; qualitative_grid.jpg combines the best ones

Sizes follow print use: 7.2 in (page width) or 3.5 in (one column), text 7-9 pt, 300 dpi.
Colours are colour-blind safe (Okabe-Ito); titles state the measured result.

    python scripts/09_visualize.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from fuzzyplastic.config import base_parser, fig_dir, load_config, model_tags, out_dir
from fuzzyplastic.evaluation import CONDITION_SUBSETS, METHODS, load_detections, load_gt, load_method_params
from fuzzyplastic.fuzzy_system import INPUTS, OUTPUT_MF, OUTPUT_TERMS, MamdaniFIS, term_corners, trapmf
from fuzzyplastic.io_utils import imread, imwrite
from fuzzyplastic.metrics import EvalSet

# ----------------------------------------------------------------------------- style
METHOD_COLOR = {"B1": "#BBBBBB", "B2": "#555555", "P1": "#0072B2", "P2": "#CC79A7"}
METHOD_MARKER = {"B1": "o", "B2": "s", "P1": "D", "P2": "^"}
TP_COLOR, FP_COLOR = "#56B4E9", "#E69F00"            # true = blue, false = orange in every figure
SUBSET_COLOR = {"All": "#000000", "Glare": "#E69F00", "Turbid": "#8C510A", "Normal": "#999999"}
SUBSET_MARKER = {"All": "o", "Glare": "s", "Turbid": "^", "Normal": "v"}
TERM_SHADES = {2: ("#4A90C2", "#0B2E59"), 3: ("#4A90C2", "#1F5F99", "#0B2E59")}   # ordinal ramp, text-safe
PAGE_W, COLUMN_W = 7.2, 3.5


def set_style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "lines.linewidth": 1.3, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100,
    })


def _pct(new: float, old: float) -> str:
    return f"{(new - old) / old * 100:+.0f}%" if old > 0 else "n/a"


# ----------------------------------------------------------------------------- figures
def fig_membership(p1: dict, p2: dict | None = None):
    fig, axes = plt.subplots(2, 3, figsize=(PAGE_W, 4.1), sharey=True, constrained_layout=True)
    x = np.linspace(0, 1, 501)
    panels = list(INPUTS) + ["p"]
    for ax, var in zip(axes.flat, panels):
        if var == "p":
            name, terms = "Plastic likelihood p (output)", OUTPUT_TERMS
            c1, c2 = OUTPUT_MF, None
        else:
            name, terms = f"{INPUTS[var][0]} ({var})", INPUTS[var][1]
            c1 = term_corners(var, p1[var])
            c2 = term_corners(var, p2[var]) if p2 else None
        for i, (term, colour) in enumerate(zip(terms, TERM_SHADES[len(terms)])):
            ax.plot(x, trapmf(x, *c1[term]), color=colour, lw=1.5)
            if c2:
                ax.plot(x, trapmf(x, *c2[term]), color=colour, lw=1.2, ls=(0, (3, 2)))
            a, b, c, d = c1[term]
            if i == 0:
                xt, ha = 0.01, "left"
            elif i == len(terms) - 1:
                xt, ha = 0.99, "right"
            else:
                xt, ha = (b + c) / 2, "center"
            ax.text(xt, 1.08, term, ha=ha, va="bottom", fontsize=8, color=colour)
        ax.set_title(name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticks([0, 0.5, 1])
    for ax in axes[:, 0]:
        ax.set_ylabel("Membership")
    if p2:
        handles = [Line2D([], [], color="#333333", lw=1.5), Line2D([], [], color="#333333", lw=1.2, ls=(0, (3, 2)))]
        fig.legend(handles, ["P1 hand-designed", "P2 data-tuned"], loc="upper right", ncol=2,
                   bbox_to_anchor=(0.985, 1.0), borderaxespad=0.0)
    fig.suptitle("Membership functions of the five inputs and the output", x=0.0, ha="left", fontsize=9)
    return fig


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.r_[pos, neg]).rank(method="average").to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fig_features(val: pd.DataFrame, gt: dict, images: list[str], iou: float = 0.5):
    es = EvalSet.from_frame(val, gt, images)
    tp = es.max_iou >= iou
    fig, axes = plt.subplots(1, 5, figsize=(PAGE_W, 1.95), constrained_layout=True)
    bins = np.linspace(0, 1, 26)
    aucs = {}
    for ax, var in zip(axes, INPUTS):
        x = val[var].to_numpy(float)
        ax.hist(x[tp], bins, density=True, histtype="step", color=TP_COLOR, lw=1.4)
        ax.hist(x[~tp], bins, density=True, histtype="step", color=FP_COLOR, lw=1.4)
        aucs[var] = _auc(x[tp], x[~tp])
        ax.set_title(INPUTS[var][0])
        ax.text(0.98, 0.97, f"AUC {aucs[var]:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)      # headroom so the AUC note clears the bars
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Density")
    handles = [Line2D([], [], color=TP_COLOR, lw=1.4), Line2D([], [], color=FP_COLOR, lw=1.4)]
    fig.legend(handles, [f"True positive (n = {tp.sum()})", f"False positive (n = {(~tp).sum()})"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), borderaxespad=0.0)
    valid = {v: a for v, a in aucs.items() if not np.isnan(a)}
    if valid:
        best = max(valid, key=lambda v: abs(valid[v] - 0.5))
        title = f"{INPUTS[best][0]} separates true from false detections best (AUC {valid[best]:.2f}, validation set)"
    else:
        title = "Input distributions of true and false detections (validation set)"
    fig.suptitle(title, x=0.0, ha="left", fontsize=9)
    return fig, aucs


def fig_results(res: pd.DataFrame):
    """F1 (top) and false positives per image (bottom) for every method and test subset."""
    subsets = list(dict.fromkeys(res["Subset"]))
    methods = [m for m in METHODS if m in set(res["Method"])]
    fig = plt.figure(figsize=(PAGE_W, 4.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[0.14, 1, 1])
    lax = fig.add_subplot(gs[0])
    lax.axis("off")
    ax_f1 = fig.add_subplot(gs[1])
    ax_fp = fig.add_subplot(gs[2], sharex=ax_f1)
    width = min(0.17, 0.8 / max(len(methods), 1))
    first_site = next((i for i, sub in enumerate(subsets) if sub not in CONDITION_SUBSETS), None)
    for ax, metric, ylabel in ((ax_f1, "F1", "F1 score\n(higher = better)"),
                               (ax_fp, "FPPI", "False positives per image\n(lower = better)")):
        top = 0.0
        for i, subset in enumerate(subsets):
            part = res[res["Subset"] == subset].set_index("Method")
            for j, m in enumerate(methods):
                if m not in part.index:
                    continue
                v = float(part.loc[m, metric])
                xpos = i + (j - (len(methods) - 1) / 2) * width
                ax.vlines(xpos, 0, v, color=METHOD_COLOR[m], lw=1.1)
                ax.plot(xpos, v, marker=METHOD_MARKER[m], color=METHOD_COLOR[m], ms=4.5, ls="none")
                top = max(top, v)
        if first_site is not None and 0 < first_site < len(subsets):
            ax.axvline(first_site - 0.5, color="#BBBBBB", lw=0.8, ls=(0, (3, 2)))
        ax.set_ylim(0, (top or 1) * 1.12)
        ax.set_ylabel(ylabel)
    ax_fp.set_xticks(range(len(subsets)))
    ax_fp.set_xticklabels([f"{sub}\n({int(res[res.Subset == sub]['Images'].iloc[0])} img)" for sub in subsets])
    ax_fp.set_xlim(-0.5, len(subsets) - 0.5)
    ax_f1.tick_params(labelbottom=False)
    handles = [Line2D([], [], color=METHOD_COLOR[m], marker=METHOD_MARKER[m], ls="none", ms=5) for m in methods]
    lax.legend(handles, [f"{m}  {METHODS[m]}" for m in methods], loc="center", ncol=2, handletextpad=0.3,
               columnspacing=1.2)
    allp = res[res["Subset"] == subsets[0]].set_index("Method")
    if "P1" in allp.index:
        b2, p1 = allp.loc["B2"], allp.loc["P1"]
        title = (f"Fuzzy refinement (P1) vs tuned threshold (B2), {subsets[0].lower()} test images: "
                 f"F1 {p1.F1 - b2.F1:+.3f}, false positives per image {_pct(p1.FPPI, b2.FPPI)}")
    else:
        title = "Detection quality by method and test subset"
    fig.suptitle(title, x=0.0, ha="left", fontsize=9)
    return fig


def fig_pr(scores: pd.DataFrame, gt: dict, images: list[str]):
    es = EvalSet.from_frame(scores, gt, images)
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.9), constrained_layout=True)
    curves = [("B2", "score_B2", "Detector confidence")]
    curves += [(m, f"score_{m}", f"Fuzzy score {m}") for m in ("P1", "P2") if f"score_{m}" in scores]
    ap = {}
    for m, col, label in curves:
        s = scores[col].to_numpy(float)
        r, p, _ = es.pr_curve(s)
        ap[m] = es.average_precision(s)
        ax.plot(r, np.maximum.accumulate(p[::-1])[::-1], color=METHOD_COLOR[m], lw=1.5,
                label=f"{label} (AP50 {ap[m]:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.04)
    ax.legend(loc="lower left")
    if "P1" in ap:
        verb = "raises" if ap["P1"] > ap["B2"] + 5e-4 else "lowers" if ap["P1"] < ap["B2"] - 5e-4 else "keeps"
        ax.set_title(f"Fuzzy rescoring {verb} AP50\n({ap['B2']:.3f} to {ap['P1']:.3f}, all test images)")
    return fig


def fig_ablation(abl: pd.DataFrame):
    methods = list(dict.fromkeys(abl["Method"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(PAGE_W if len(methods) > 1 else COLUMN_W + 0.4, 2.7),
                             sharey=True, constrained_layout=True, squeeze=False)
    variants = [v for v in dict.fromkeys(abl["Variant"]) if v != "Full system"]
    subsets = list(dict.fromkeys(abl["Subset"]))
    width = 0.2
    for ax, method in zip(axes[0], methods):
        part = abl[(abl["Method"] == method) & (abl["Variant"] != "Full system")]
        for j, subset in enumerate(subsets):
            for i, var in enumerate(variants):
                row = part[(part["Variant"] == var) & (part["Subset"] == subset)]
                if row.empty:
                    continue
                v = float(row["dF1"].iloc[0])
                xpos = i + (j - (len(subsets) - 1) / 2) * width
                ax.vlines(xpos, 0, v, color=SUBSET_COLOR[subset], lw=1.1)
                ax.plot(xpos, v, marker=SUBSET_MARKER[subset], color=SUBSET_COLOR[subset], ms=4.5, ls="none",
                        label=subset if i == 0 else None)
        ax.axhline(0, color="#999999", lw=0.8, zorder=0)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([v.replace("without ", "no\n") for v in variants])
        ax.set_xlim(-0.5, len(variants) - 0.5)
        ax.margins(y=0.15)
        ax.set_title(f"{method}: {METHODS[method].split('(')[-1].rstrip(')')}")
    axes[0][0].set_ylabel("Change in F1 vs full system\n(below 0 = input helps)")
    axes[0][-1].legend(title="Test subset", loc="best", title_fontsize=8)
    allp = abl[(abl["Method"] == methods[0]) & (abl["Subset"] == "All") & (abl["Variant"] != "Full system")]
    if not allp.empty:
        worst = allp.loc[allp["dF1"].idxmin()]
        if worst["dF1"] < 0:
            title = (f"Removing {worst['Variant'].replace('without ', '')} costs {methods[0]} the most F1 "
                     f"({worst['dF1']:+.3f}, all test images)")
        else:
            title = f"No single input removal lowers {methods[0]}'s F1 on all test images"
        fig.suptitle(title, x=0.0, ha="left", fontsize=9)
    return fig


def fig_tuning(log: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.5), constrained_layout=True)
    ax.scatter(log["step"], log["f1"], s=4, color="#BBBBBB", lw=0, label="Candidate")
    ax.plot(log["step"], log["best_f1"], color=METHOD_COLOR["P2"], lw=1.5, label="Best so far")
    start = log.loc[log["stage"] == "refine", "step"]
    if len(start):
        x0 = start.iloc[0]
        ax.axvline(x0, color="#999999", lw=0.8, ls=(0, (3, 2)))
        for text, dx, ha in (("random search", -3, "right"), ("refinement", 3, "left")):
            ax.annotate(text, xy=(x0, 0.97), xycoords=ax.get_xaxis_transform(), xytext=(dx, 0),
                        textcoords="offset points", fontsize=7, color="#666666", va="top", ha=ha)
    ax.set_xlabel("Search step")
    ax.set_ylabel("Validation F1")
    lo = max(0.0, float(log["f1"].quantile(0.05)) - 0.02)
    hi = float(log["best_f1"].max())
    ax.set_ylim(lo, min(hi + max(0.02, 0.35 * (hi - lo)), 1.01))
    ax.legend(loc="lower right")
    ax.set_title(f"Tuning raised validation F1\nfrom {log['best_f1'].iloc[0]:.3f} to {log['best_f1'].iloc[-1]:.3f}")
    return fig


# ----------------------------------------------------------------------------- qualitative
def _bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _dashed_rect(img, p1, p2, colour, thickness=2, dash=6):
    (x1, y1), (x2, y2) = p1, p2
    for xa in range(x1, x2, dash * 2):
        cv2.line(img, (xa, y1), (min(xa + dash, x2), y1), colour, thickness)
        cv2.line(img, (xa, y2), (min(xa + dash, x2), y2), colour, thickness)
    for ya in range(y1, y2, dash * 2):
        cv2.line(img, (x1, ya), (x1, min(ya + dash, y2)), colour, thickness)
        cv2.line(img, (x2, ya), (x2, min(ya + dash, y2)), colour, thickness)


def qualitative(cfg: dict, tag: str, scores: pd.DataFrame, gt: dict, params: dict, method: str = "P1",
                n_best: int = 6, n_worst: int = 2, iou: float = 0.5) -> list[Path]:
    """Draw test images where the fuzzy layer changed the decision of the tuned-threshold baseline."""
    if f"keep_{method}" not in scores:
        return []
    out = fig_dir(cfg, tag) / "qualitative"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    images = sorted(scores["image"].unique())
    es = EvalSet.from_frame(scores, gt, images)
    df = scores.copy()
    df["tp"] = es.max_iou >= iou
    kb, kp = df["keep_B2"].astype(bool), df[f"keep_{method}"].astype(bool)
    df["removed_fp"] = kb & ~kp & ~df.tp
    df["recovered"] = ~kb & kp & df.tp
    df["lost_tp"] = kb & ~kp & df.tp
    df["added_fp"] = ~kb & kp & ~df.tp
    per = df.groupby("image")[["removed_fp", "recovered", "lost_tp", "added_fp"]].sum()
    per["gain"] = per.removed_fp + per.recovered - per.lost_tp - per.added_fp
    per = per[(per[["removed_fp", "recovered", "lost_tp", "added_fp"]].sum(axis=1)) > 0]
    picks = list(per.sort_values("gain", ascending=False).index[:n_best])
    picks += [i for i in per.sort_values("gain").index[:n_worst] if per.loc[i, "gain"] < 0 and i not in picks]
    fis = MamdaniFIS(params)
    colours = {"tp": _bgr("#0072B2"), "fp": _bgr("#D55E00"), "removed": _bgr(FP_COLOR),
               "recovered": _bgr(TP_COLOR), "lost": _bgr(TP_COLOR), "gt": (255, 255, 255)}
    legend = [("ground truth", "gt", False), ("kept, correct", "tp", False), ("kept, false alarm", "fp", False),
              ("removed false alarm", "removed", True), ("recovered object", "recovered", False),
              ("lost object", "lost", True)]
    written = []
    img_dir = Path(cfg["paths"]["dataset"]) / "images" / "test"
    for rank, name in enumerate(picks):
        img = imread(img_dir / name)
        H, W = img.shape[:2]
        th = max(1, round(W / 640))
        for x1, y1, x2, y2 in gt.get(name, np.zeros((0, 4))).astype(int):
            cv2.rectangle(img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), colours["gt"], 1)
        for r in df[df.image == name].itertuples():
            p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
            if r.removed_fp or r.lost_tp:
                kind = "removed" if r.removed_fp else "lost"
                _dashed_rect(img, p1, p2, colours[kind], th + 1)
            elif r.recovered:
                cv2.rectangle(img, p1, p2, colours["recovered"], th + 2)
                kind = "recovered"
            elif getattr(r, f"keep_{method}"):
                kind = "tp" if r.tp else "fp"
                cv2.rectangle(img, p1, p2, colours[kind], th + 1)
                continue
            else:
                continue
            fired = fis.explain(r._asdict())
            label = f"p={getattr(r, f'score_{method}'):.2f} {fired[0][0].rid if fired else ''}"
            fs = 0.45 * th
            (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            ty = p1[1] - 4 if p1[1] - tht - 6 > 0 else p2[1] + tht + 4
            cv2.rectangle(img, (p1[0], ty - tht - 3), (p1[0] + tw + 4, ty + 3), (0, 0, 0), -1)
            cv2.putText(img, label, (p1[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
        # legend strip, wrapped onto as many rows as the image width needs
        row_h, fs_leg = 24 * th, 0.42 * th
        items, x, row = [], 8, 0
        for text, key, dashed in legend:
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs_leg, 1)[0][0]
            wid = 20 * th + tw + 14 * th
            if x + wid > W - 8 and x > 8:
                x, row = 8, row + 1
            items.append((x, row, text, key, dashed))
            x += wid
        bar = np.full(((row + 1) * row_h, W, 3), 30, np.uint8)
        for x, r_i, text, key, dashed in items:
            y0, y1 = r_i * row_h + 6 * th, (r_i + 1) * row_h - 6 * th
            if dashed:
                _dashed_rect(bar, (x, y0), (x + 16 * th, y1), colours[key], th, dash=3 * th)
            else:
                cv2.rectangle(bar, (x, y0), (x + 16 * th, y1), colours[key], th + 1)
            cv2.putText(bar, text, (x + 20 * th, r_i * row_h + int(row_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs_leg, (235, 235, 235), 1, cv2.LINE_AA)
        g = per.loc[name]
        caption = (f"{name} | {method} vs B2: removed {int(g.removed_fp)} false alarm(s), added {int(g.added_fp)}, "
                   f"recovered {int(g.recovered)} object(s), lost {int(g.lost_tp)}")
        fs_cap = 0.45 * th
        while cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, fs_cap, 1)[0][0] > W - 16 and fs_cap > 0.3:
            fs_cap -= 0.02
        cap = np.full((22 * th, W, 3), 30, np.uint8)
        cv2.putText(cap, caption, (8, 16 * th), cv2.FONT_HERSHEY_SIMPLEX, fs_cap, (235, 235, 235), 1, cv2.LINE_AA)
        kind = "success" if g.gain >= 0 else "failure"
        path = out / f"{rank + 1:02d}_{kind}_{Path(name).stem}.jpg"
        imwrite(path, np.vstack([bar, img, cap]))
        written.append(path)
    if written:
        tiles = []
        for p in written[:6]:
            im = imread(p)
            tiles.append(cv2.resize(im, (640, int(im.shape[0] * 640 / im.shape[1]))))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        imwrite(fig_dir(cfg, tag) / "qualitative_grid.jpg", grid)
    return written


# ----------------------------------------------------------------------------- main
def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_style()
    iou = float(cfg["evaluation"]["iou"])
    val_images, val_gt = load_gt(cfg, "val")
    test_images, test_gt = load_gt(cfg, "test")

    for tag in model_tags(cfg, args.model):
        d, f = out_dir(cfg, tag), fig_dir(cfg, tag)
        params = load_method_params(cfg, tag)
        made = []

        fig = fig_membership(params["P1"], params.get("P2"))
        fig.savefig(f / "membership_functions.png"); plt.close(fig); made.append("membership_functions.png")

        val = load_detections(cfg, tag, "val")
        fig, aucs = fig_features(val, val_gt, val_images, iou)
        fig.savefig(f / "feature_separation.png"); plt.close(fig); made.append("feature_separation.png")
        with open(d / "feature_auc_val.json", "w", encoding="utf-8") as fh:
            json.dump(aucs, fh, indent=2)

        if (d / "results_test.csv").exists():
            fig = fig_results(pd.read_csv(d / "results_test.csv"))
            fig.savefig(f / "results_by_subset.png"); plt.close(fig); made.append("results_by_subset.png")
        if (d / "scores_test.csv").exists():
            scores = pd.read_csv(d / "scores_test.csv")
            scores["image"] = scores["image"].astype(str)
            fig = fig_pr(scores, test_gt, test_images)
            fig.savefig(f / "pr_curve.png"); plt.close(fig); made.append("pr_curve.png")
            q = qualitative(cfg, tag, scores, test_gt, params["P1"], "P1", iou=iou)
            if q:
                made.append(f"qualitative/ ({len(q)} images) + qualitative_grid.jpg")
        if (d / "ablation.csv").exists():
            fig = fig_ablation(pd.read_csv(d / "ablation.csv"))
            fig.savefig(f / "ablation.png"); plt.close(fig); made.append("ablation.png")
        if (d / "tuning_log.csv").exists():
            fig = fig_tuning(pd.read_csv(d / "tuning_log.csv"))
            fig.savefig(f / "tuning_curve.png"); plt.close(fig); made.append("tuning_curve.png")
        print(f"[{tag}] figures in {f}:\n  " + "\n  ".join(made))


if __name__ == "__main__":
    main()
