"""Step 01 - convert the source dataset to YOLO format and split it (proposal section 6).

Reads any of:
  * a litter_xsite project (data/manifests/*.json + data/splits.json): keeps that project's
    session-based train/val/test split, uses the sites in dataset.litter_sites and shrinks
    images larger than dataset.max_side pixels
  * Pascal VOC XML  (LabelImg default; FloW-Img)
  * YOLO txt        (Roboflow "YOLOv8" export, or images/ + labels/ folders)
  * COCO JSON       (Roboflow "COCO" export, most public litter datasets)
Every kept class is merged into one class ("plastic"). Images are split 70/15/15 (config),
keeping groups (e.g. frames of one video, set by dataset.group_regex) inside one split.

    python scripts/01_prepare_dataset.py                       # uses paths.raw_dataset
    python scripts/01_prepare_dataset.py --src C:/ML_Workspace/litter_xsite --overwrite
    python scripts/01_prepare_dataset.py --src D:/data/FloW-Img --overwrite
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from fuzzyplastic.config import SPLITS, base_parser, load_config
from fuzzyplastic.io_utils import IMG_EXTS, image_size, imwrite, parse_yolo_lines, write_yolo_labels

SPLIT_ALIASES = {"train": "train", "training": "train", "trainval": "train",
                 "val": "val", "valid": "val", "validation": "val",
                 "test": "test", "testing": "test"}


# ----------------------------------------------------------------------------- helpers
def find_images(src: Path) -> list[Path]:
    return sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def source_split(path: Path, src: Path) -> str | None:
    for part in path.relative_to(src).parts[:-1]:
        alias = SPLIT_ALIASES.get(part.lower())
        if alias:
            return alias
    for token in re.split(r"[_\-.]", path.stem.lower()):    # e.g. _annotations.train.json
        if token in SPLIT_ALIASES:
            return SPLIT_ALIASES[token]
    return None


def pick(cands: list[Path], near: Path) -> Path:
    """Among same-named images, prefer the one closest to the annotation file."""
    if len(cands) == 1:
        return cands[0]

    def distance(p: Path) -> int:
        a, b = p.resolve().parts, near.resolve().parts
        common = 0
        for x, y in zip(a, b):
            if x != y:
                break
            common += 1
        return (len(a) - common) + (len(b) - common)

    return min(cands, key=distance)


def record(path: Path, w: int, h: int, boxes, classes, split) -> dict:
    return {"path": path, "w": int(w), "h": int(h), "boxes": [list(map(float, b)) for b in boxes],
            "classes": [str(c) for c in classes], "src_split": split}


# ----------------------------------------------------------------------------- readers
def read_voc(src: Path, images: list[Path]) -> list[dict]:
    by_name, by_stem = defaultdict(list), defaultdict(list)
    for p in images:
        by_name[p.name].append(p)
        by_stem[p.stem].append(p)
    records, missing = [], 0
    for xp in sorted(src.rglob("*.xml")):
        try:
            root = ET.parse(xp).getroot()
        except ET.ParseError:
            continue
        if root.tag != "annotation":
            continue
        fname = (root.findtext("filename") or "").strip()
        cands = by_name.get(Path(fname).name) or by_stem.get(Path(fname).stem) or by_stem.get(xp.stem)
        if not cands:
            missing += 1
            continue
        img = pick(cands, xp)
        size = root.find("size")
        w = int(float(size.findtext("width") or 0)) if size is not None else 0
        h = int(float(size.findtext("height") or 0)) if size is not None else 0
        if w <= 0 or h <= 0:
            w, h = image_size(img)
        boxes, classes = [], []
        for obj in root.iter("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            boxes.append([float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
            classes.append((obj.findtext("name") or "object").strip())
        records.append(record(img, w, h, boxes, classes, source_split(img, src) or source_split(xp, src)))
    if missing:
        print(f"  warning: {missing} XML files had no matching image")
    return records


def read_coco(src: Path, images: list[Path], json_files: list[Path]) -> list[dict]:
    by_name = defaultdict(list)
    for p in images:
        by_name[p.name].append(p)
    records, missing = [], 0
    for jp in json_files:
        with open(jp, "r", encoding="utf-8") as f:
            d = json.load(f)
        cats = {c["id"]: c.get("name", str(c["id"])) for c in d.get("categories", [])}
        anns = defaultdict(list)
        for a in d["annotations"]:
            if not a.get("iscrowd", 0) and "bbox" in a:
                anns[a["image_id"]].append(a)
        for im in d["images"]:
            cands = by_name.get(Path(im["file_name"]).name)
            if not cands:
                missing += 1
                continue
            img = pick(cands, jp)
            w, h = im.get("width") or 0, im.get("height") or 0
            if not w or not h:
                w, h = image_size(img)
            boxes = [[x, y, x + bw, y + bh] for x, y, bw, bh in (a["bbox"] for a in anns[im["id"]])]
            classes = [cats.get(a["category_id"], str(a["category_id"])) for a in anns[im["id"]]]
            records.append(record(img, w, h, boxes, classes, source_split(img, src) or source_split(jp, src)))
    if missing:
        print(f"  warning: {missing} COCO images were not found on disk")
    return records


def yolo_class_names(src: Path) -> dict[int, str]:
    for yp in sorted(src.rglob("*.yaml")):
        try:
            with open(yp, "r", encoding="utf-8") as f:
                d = yaml.safe_load(f)
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            names = d["names"]
            return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    for name in ("classes.txt", "obj.names", "_darknet.labels"):
        for p in src.rglob(name):
            with open(p, "r", encoding="utf-8") as f:
                return {i: line.strip() for i, line in enumerate(f) if line.strip()}
    return {}


def yolo_label_for(img: Path) -> Path | None:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if cand.exists():
                return cand
    cand = img.with_suffix(".txt")
    return cand if cand.exists() else None


def read_yolo(src: Path, images: list[Path]) -> list[dict]:
    names = yolo_class_names(src)
    records, n_labels = [], 0
    for img in images:
        w, h = image_size(img)
        lbl = yolo_label_for(img)
        cls, boxes = np.zeros(0, int), np.zeros((0, 4))
        if lbl is not None:
            n_labels += 1
            with open(lbl, "r", encoding="utf-8") as f:
                cls, boxes = parse_yolo_lines(f.readlines(), w, h)
        records.append(record(img, w, h, boxes.tolist(), [names.get(int(c), str(int(c))) for c in cls],
                              source_split(img, src)))
    if n_labels == 0:
        raise SystemExit("No YOLO label files found. Is --src the right folder?")
    return records


def detect_format(src: Path) -> tuple[str, list[Path]]:
    coco = []
    for jp in src.rglob("*.json"):
        try:
            if jp.stat().st_size > 800_000_000:
                continue
            with open(jp, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and "images" in d and "annotations" in d:
                coco.append(jp)
        except Exception:
            continue
    if coco:
        return "coco", sorted(coco)
    for xp in list(src.rglob("*.xml"))[:50]:
        try:
            if ET.parse(xp).getroot().tag == "annotation":
                return "voc", []
        except ET.ParseError:
            continue
    return "yolo", []


# ----------------------------------------------------------------------------- splitting
def group_key(path: Path, regex: str | None) -> str:
    if regex:
        m = re.match(regex, path.stem)
        if m and m.groups():
            return m.group(1)
    return path.stem


def grouped_split(indices: list[int], records: list[dict], fractions: list[float], names: list[str],
                  regex: str | None, rng: random.Random) -> dict[int, str]:
    groups = defaultdict(list)
    for i in indices:
        groups[group_key(records[i]["path"], regex)].append(i)
    keys = sorted(groups)
    rng.shuffle(keys)
    total = len(indices)
    targets = np.cumsum(np.array(fractions) / sum(fractions)) * total
    out, done, s = {}, 0, 0
    for key in keys:
        while s < len(names) - 1 and done >= targets[s] - 1e-9:
            s += 1
        for i in groups[key]:
            out[i] = names[s]
        done += len(groups[key])
    return out


def assign_splits(records: list[dict], cfg: dict, use_source: bool) -> list[str]:
    ds = cfg["dataset"]
    rng = random.Random(ds.get("seed", 42))
    fr = list(ds.get("split", [0.7, 0.15, 0.15]))
    regex = ds.get("group_regex")
    idx = list(range(len(records)))
    src_splits = {r["src_split"] for r in records}
    if use_source and None not in src_splits:
        assign = {i: records[i]["src_split"] for i in idx}
        if "val" not in src_splits:            # e.g. FloW-Img: training/ + test/ only
            train_idx = [i for i in idx if assign[i] == "train"]
            assign.update(grouped_split(train_idx, records, [fr[0], fr[1]], ["train", "val"], regex, rng))
        return [assign[i] for i in idx]
    if use_source:
        print("  warning: not every image sits in a train/val/test folder; doing a fresh split instead")
    assign = grouped_split(idx, records, fr, list(SPLITS), regex, rng)
    return [assign[i] for i in idx]


# ----------------------------------------------------------------------------- litter_xsite projects
def find_litter_project(src: Path) -> Path | None:
    """The data folder of a litter_xsite project (it holds manifests/ and splits.json), else None."""
    for cand in (src, src / "data"):
        if (cand / "manifests").is_dir() and (cand / "splits.json").is_file():
            return cand
    return None


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def export_image(src: Path, dst: Path, w_man: int, h_man: int, max_side: int):
    """Copy (or shrink and re-encode) one image.

    Returns (new_w, new_h, sx, sy): the saved size and the factors that map manifest pixel
    boxes onto it, or None when the file is stored rotated relative to its annotations.
    EXIF orientation is ignored on purpose: the manifests use the raw pixel grid.
    """
    with Image.open(src) as im:
        w0, h0 = im.size
        try:
            orientation = im.getexif().get(0x0112, 1)
        except Exception:
            orientation = 1
    if (w0, h0) != (w_man, h_man) and (w0, h0) == (h_man, w_man) and w_man != h_man:
        return None
    f = min(1.0, max_side / max(w0, h0)) if max_side else 1.0
    if f >= 1.0 and orientation in (1, None) and src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copy2(src, dst)
        new_w, new_h = w0, h0
    else:
        img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise IOError(f"Cannot read image: {src}")
        if f < 1.0:
            img = cv2.resize(img, (max(1, round(w0 * f)), max(1, round(h0 * f))), interpolation=cv2.INTER_AREA)
        imwrite(dst, img, quality=95)
        new_h, new_w = img.shape[:2]
    return new_w, new_h, new_w / w_man, new_h / h_man


def import_litter_xsite(data_dir: Path, dst: Path, cfg: dict) -> None:
    """Build the YOLO dataset from a litter_xsite project's manifests and its paper splits."""
    ds = cfg["dataset"]
    sites = list(ds.get("litter_sites") or ["tudgv", "oostpoort", "jakarta"])
    max_side = int(ds.get("max_side") or 0)
    raw = data_dir / "raw"
    with open(data_dir / "splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    for s in SPLITS:
        (dst / "images" / s).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / s).mkdir(parents=True, exist_ok=True)

    print(f"Sites: {', '.join(sites)} | images larger than {max_side or 'any'} px are shrunk")
    used: set[str] = set()
    rows, missing, rotated = [], [], []
    by_name: dict[str, dict[str, Path]] = {}

    def locate(site: str, rel: str) -> Path | None:
        """The image at raw/<rel>; failing that, a file of the same name anywhere under raw/<site>."""
        exact = raw / rel
        if exact.exists():
            return exact
        if site not in by_name:
            root = raw / site
            by_name[site] = ({f.name.lower(): f for f in root.rglob("*") if f.is_file()}
                             if root.is_dir() else {})
        return by_name[site].get(Path(rel).name.lower())
    stats = {s: Counter() for s in SPLITS}
    per_site = defaultdict(Counter)
    for site in sites:
        mpath = data_dir / "manifests" / f"{site}.json"
        if not mpath.exists():
            raise SystemExit(f"Missing {mpath}\nThe repository ships these files in data/source/data/manifests; "
                             f"or remove '{site}' from dataset.litter_sites.")
        with open(mpath, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        site_split = splits.get(site, {})
        for im in tqdm(manifest["images"], desc=site, unit="img"):
            split = site_split.get(str(im["idx"]))
            if split not in SPLITS:                       # "unused" images, or sites without splits
                continue
            src = locate(site, im["path"])
            if src is None:
                missing.append(str(raw / im["path"]))
                continue
            base = safe_name(f"{site}__{Path(im['path']).stem}")
            name, n = f"{base}.jpg", 1
            while name.lower() in used:
                name, n = f"{base}_{n}.jpg", n + 1
            used.add(name.lower())
            out = export_image(src, dst / "images" / split / name, int(im["width"]), int(im["height"]), max_side)
            if out is None:
                rotated.append(str(src))
                continue
            new_w, new_h, sx, sy = out
            boxes = np.asarray(im["boxes"], dtype=float).reshape(-1, 4) * np.array([sx, sy, sx, sy])
            write_yolo_labels(dst / "labels" / split / f"{Path(name).stem}.txt", boxes, new_w, new_h, cls=0)
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            stats[split].update(images=1, boxes=len(boxes), small=int((areas < 32 * 32).sum()),
                                empty=int(len(boxes) == 0))
            per_site[site][split] += 1
            rows.append({"image": name, "split": split, "site": site, "group": im.get("group", ""),
                         "subsite": im.get("subsite", ""), "source": str(src), "n_boxes": len(boxes)})

    total = len(rows) + len(missing)
    if missing:
        print(f"  warning: {len(missing)} of {total} images not found under {raw}, e.g. {missing[0]}")
        if len(missing) > total / 2:
            raise SystemExit("Most images are missing. Download them first with:  python tools/download_data.py\n"
                             "(or point paths.raw_dataset in config.yaml at a folder that already holds data/raw).")
    if rotated:
        print(f"  warning: skipped {len(rotated)} images stored rotated relative to their boxes, e.g. {rotated[0]}")

    write_data_yaml(dst, cfg)
    with open(dst / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "split", "site", "group", "subsite", "source", "n_boxes"])
        w.writeheader()
        w.writerows(rows)
    with open(dst / "stats.json", "w", encoding="utf-8") as f:
        json.dump({"source": str(data_dir), "format": "litter_xsite", "sites": sites, "max_side": max_side,
                   "splits": {s: dict(stats[s]) for s in SPLITS},
                   "per_site": {k: dict(v) for k, v in per_site.items()},
                   "missing": len(missing), "rotated": len(rotated)}, f, indent=2)

    print("\nSplit      images   boxes   small(<32x32 px)")
    for s in SPLITS:
        st = stats[s]
        share = st["small"] / st["boxes"] if st["boxes"] else 0
        print(f"{s:<9}{st['images']:>8}{st['boxes']:>8}{share:>18.1%}")
    print("\nImages per site: " + "; ".join(
        f"{site} " + "/".join(str(per_site[site][s]) for s in SPLITS) for site in sites) + "  (train/val/test)")
    print(f"\nYOLO dataset written to {dst}\nNext: python scripts/02_train_detector.py")


def write_data_yaml(dst: Path, cfg: dict) -> None:
    data_yaml = {"path": dst.as_posix(), "train": "images/train", "val": "images/val",
                 "test": "images/test", "names": {0: cfg["dataset"].get("class_name", "plastic")}}
    with open(dst / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)


# ----------------------------------------------------------------------------- main
def main():
    ap = base_parser(__doc__.splitlines()[0])
    ap.add_argument("--src", default=None, help="source dataset folder (default: paths.raw_dataset)")
    ap.add_argument("--format", choices=["auto", "litter", "voc", "yolo", "coco"], default="auto")
    ap.add_argument("--use-source-splits", action="store_true", help="keep the dataset's own splits")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing converted dataset first")
    args = ap.parse_args()
    cfg = load_config(args.config)

    src = Path(args.src or cfg["paths"]["raw_dataset"]).resolve()
    dst = Path(cfg["paths"]["dataset"])
    if not src.exists():
        raise SystemExit(f"Source folder not found: {src}\nSet paths.raw_dataset in the config or pass --src.")
    if dst.exists() and any(dst.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{dst} already exists. Re-run with --overwrite to rebuild it.")
        shutil.rmtree(dst)

    litter = find_litter_project(src) if args.format in ("auto", "litter") else None
    if args.format == "litter" and litter is None:
        raise SystemExit("--format litter needs a litter_xsite folder (with data/manifests and data/splits.json).")
    if litter is not None:
        print(f"Found a litter_xsite project: {litter}")
        import_litter_xsite(litter, dst, cfg)
        return

    images = find_images(src)
    print(f"Found {len(images)} images under {src}")
    fmt, json_files = (args.format, []) if args.format != "auto" else detect_format(src)
    if fmt == "coco" and not json_files:
        _, json_files = detect_format(src)
    print(f"Annotation format: {fmt.upper()}")
    records = {"voc": lambda: read_voc(src, images),
               "coco": lambda: read_coco(src, images, json_files),
               "yolo": lambda: read_yolo(src, images)}[fmt]()
    if not records:
        raise SystemExit("No annotated images found.")

    class_counts = Counter(c for r in records for c in r["classes"])
    print("Source classes:", dict(class_counts.most_common()))
    keep = cfg["dataset"].get("keep_classes")
    keep = {k.lower() for k in keep} if keep else None

    use_source = args.use_source_splits or bool(cfg["dataset"].get("use_source_splits", False))
    splits = assign_splits(records, cfg, use_source)

    for s in SPLITS:
        (dst / "images" / s).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / s).mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    stats = {s: Counter() for s in SPLITS}
    manifest = []
    for r, split in zip(records, splits):
        stem, ext = r["path"].stem, r["path"].suffix.lower()
        name, n = f"{stem}{ext}", 1
        while name.lower() in used_names:
            name, n = f"{stem}_{n}{ext}", n + 1
        used_names.add(name.lower())
        shutil.copy2(r["path"], dst / "images" / split / name)
        boxes = [b for b, c in zip(r["boxes"], r["classes"]) if keep is None or c.lower() in keep]
        write_yolo_labels(dst / "labels" / split / f"{Path(name).stem}.txt", boxes, r["w"], r["h"], cls=0)
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        stats[split].update(images=1, boxes=len(boxes), small=sum(a < 32 * 32 for a in areas),
                            empty=int(len(boxes) == 0))
        manifest.append({"image": name, "split": split, "source": str(r["path"]), "n_boxes": len(boxes)})

    write_data_yaml(dst, cfg)
    with open(dst / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "split", "source", "n_boxes"])
        w.writeheader()
        w.writerows(manifest)
    summary = {s: dict(stats[s]) for s in SPLITS}
    with open(dst / "stats.json", "w", encoding="utf-8") as f:
        json.dump({"source": str(src), "format": fmt, "classes": dict(class_counts), "splits": summary}, f, indent=2)

    print("\nSplit      images   boxes   small(<32x32)   images without boxes")
    for s in SPLITS:
        st = stats[s]
        share = st["small"] / st["boxes"] if st["boxes"] else 0
        print(f"{s:<9}{st['images']:>8}{st['boxes']:>8}{share:>15.1%}{st['empty']:>16}")
    print(f"\nYOLO dataset written to {dst}\nNext: python scripts/02_train_detector.py")


if __name__ == "__main__":
    main()
