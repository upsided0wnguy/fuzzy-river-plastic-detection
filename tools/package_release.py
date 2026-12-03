"""Pack the built dataset (data/yolo) and the trained weights into files for a GitHub release.

    python tools/package_release.py --dataset C:/ML_Workspace/river_plastic_fuzzy/data/yolo ^
                                    --weights C:/ML_Workspace/river_plastic_fuzzy/weights

Writes into release/:
    dataset_yolo.zip           images and YOLO labels of all 2,589 images, with data.yaml
                               (split into dataset_yolo_part1.zip, part2, ... if larger than --max-gb)
    yolov8n_best.pt, yolov8s_best.pt   the trained detectors
    SHA256SUMS.txt             checksums of every file above

GitHub accepts release files up to 2 GiB each, so every zip is kept below --max-gb (1.9 GB).
Extracting the zip(s) into the data/ folder of the repository recreates data/yolo.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def portable_data_yaml(src: Path) -> str:
    """data.yaml without the absolute 'path': Ultralytics then uses the folder the file is in."""
    with open(src, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.pop("path", None)
    return yaml.safe_dump(data, sort_keys=False)


def pack_dataset(dataset: Path, out: Path, max_bytes: int) -> list[Path]:
    images = sorted(p for p in (dataset / "images").rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not images:
        raise SystemExit(f"No images under {dataset / 'images'}. Is --dataset the data/yolo folder?")
    groups, current, size = [], [], 0
    for img in images:
        rel = img.relative_to(dataset / "images")                    # <split>/<name>.jpg
        label = (dataset / "labels" / rel).with_suffix(".txt")
        files = [img] + ([label] if label.exists() else [])
        n = sum(f.stat().st_size for f in files)
        if current and size + n > max_bytes:
            groups.append(current)
            current, size = [], 0
        current += files
        size += n
    groups.append(current)

    zips = []
    for i, files in enumerate(groups, 1):
        name = "dataset_yolo.zip" if len(groups) == 1 else f"dataset_yolo_part{i}.zip"
        path = out / name
        print(f"  writing {name} ({len(files)} files)")
        with zipfile.ZipFile(path, "w") as z:
            if i == 1:
                if (dataset / "data.yaml").exists():
                    z.writestr("yolo/data.yaml", portable_data_yaml(dataset / "data.yaml"),
                               compress_type=zipfile.ZIP_DEFLATED)
                for extra in ("manifest.csv", "stats.json"):
                    if (dataset / extra).exists():
                        z.write(dataset / extra, f"yolo/{extra}", compress_type=zipfile.ZIP_DEFLATED)
            for f in files:
                arc = "yolo/" + f.relative_to(dataset).as_posix()
                stored = f.suffix.lower() in IMAGE_EXT                    # JPEGs do not compress further
                z.write(f, arc, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
        zips.append(path)
    return zips


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=str(ROOT / "data" / "yolo"), help="the data/yolo folder built by step 01")
    ap.add_argument("--weights", default=str(ROOT / "weights"), help="folder with <model>_best.pt files")
    ap.add_argument("--out", default=str(ROOT / "release"))
    ap.add_argument("--max-gb", type=float, default=1.9, help="largest zip size in GB (GitHub limit: 2 GiB)")
    args = ap.parse_args()

    dataset, weights, out = Path(args.dataset), Path(args.weights), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    print(f"Dataset: {dataset}")
    files = pack_dataset(dataset, out, int(args.max_gb * 1e9))
    best = sorted(weights.glob("*_best.pt"))
    if best:
        for w in best:
            shutil.copy2(w, out / w.name)
            files.append(out / w.name)
            print(f"  copied {w.name}")
    else:
        print(f"  no *_best.pt files in {weights}; the release will hold the dataset only")

    with open(out / "SHA256SUMS.txt", "w", encoding="utf-8") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.name}\n")
    print("\nRelease files:")
    for p in files + [out / "SHA256SUMS.txt"]:
        print(f"  {p.name:28s} {p.stat().st_size / 1e6:10,.1f} MB")
    print("\nUpload them as assets of a GitHub release (see docs/PUBLISHING.md, step 6).")


if __name__ == "__main__":
    main()
