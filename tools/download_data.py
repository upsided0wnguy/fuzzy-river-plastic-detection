"""Download the three source datasets from Zenodo and unpack them where step 01 expects them.

    python tools/download_data.py                         # downloads about 2.6 GB
    python tools/download_data.py --sites tudgv jakarta   # only some sites
    python tools/download_data.py --zips D:/my_downloads  # use zip files you downloaded yourself

The annotations and the exact train/val/test split used in the paper are already in this
repository (data/source/data/manifests/*.json and data/source/data/splits.json). This script only
fetches the images. They are unpacked into data/source/data/raw/<site>/, and afterwards

    python run_pipeline.py

builds the YOLO dataset (step 01) and runs the experiment.

Manual download: open the three Zenodo records below in a browser, download the listed file,
rename it as shown in brackets and put all three in one folder, then run the script with --zips:

    TUD-GV     https://doi.org/10.5281/zenodo.13730228   images.zip      [tudgv_images.zip]
    Oostpoort  https://doi.org/10.5281/zenodo.13730298   images.zip      [oostpoort_images.zip]
    Jakarta    https://doi.org/10.5281/zenodo.3817117    riverplasticdetection-3.zip   [jakarta_riverplasticdetection-3.zip]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "source" / "data"

# site, Zenodo record, file name in the record, licence of the record
SOURCES = [
    ("tudgv", "13730228", "images.zip", "CC BY 4.0"),
    ("oostpoort", "13730298", "images.zip", "CC BY 4.0"),
    ("jakarta", "3817117", "colinvanlieshout/riverplasticdetection-3.zip", "GPL-3.0 (see the repository README)"),
]
SPLITS = ("train", "val", "test")


def local_name(site: str, key: str) -> str:
    return f"{site}_{Path(key).name}"


def record_files(base: str, record: str) -> dict[str, dict]:
    """File name -> {url, md5, size} from Zenodo's API; empty if the API cannot be read."""
    try:
        with urllib.request.urlopen(f"{base}/api/records/{record}", timeout=60) as r:
            meta = json.load(r)
    except Exception as e:                                   # network, proxy, or a changed API
        print(f"  (could not read the file list of record {record}: {e}; using the standard link)")
        return {}
    files = meta.get("files") or []
    if isinstance(files, dict):
        files = files.get("entries") or []
    out = {}
    for f in files:
        key = f.get("key") or f.get("filename")
        if not key:
            continue
        links = f.get("links") or {}
        url = links.get("content") or links.get("self") or links.get("download")
        md5 = str(f.get("checksum") or "").split(":")[-1] or None
        out[key] = {"url": url, "md5": md5, "size": f.get("size")}
    return out


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int | None, md5: str | None) -> None:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        if md5 is None or md5sum(dest) == md5:
            print(f"  already downloaded: {dest.name}")
            return
    part = dest.with_name(dest.name + ".part")
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        total = size or int(r.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            done += len(block)
            pct = int(100 * done / total) if total else -1
            if pct >= 0 and pct // 5 != shown:
                shown = pct // 5
                print(f"    {pct:3d}%  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", flush=True)
    if size is not None and part.stat().st_size != size:
        raise SystemExit(f"Download of {dest.name} is incomplete ({part.stat().st_size} of {size} bytes). Run again.")
    if md5 is not None and md5sum(part) != md5:
        raise SystemExit(f"Checksum of {dest.name} does not match Zenodo's. Delete {part} and run again.")
    part.replace(dest)


def extract(zip_path: Path, target: Path) -> None:
    marker = target / ".extracted"
    if marker.exists():
        print(f"  already unpacked: {target}")
        return
    print(f"  unpacking {zip_path.name} -> {target}")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:                     # extractall drops '..' and absolute paths
        z.extractall(target)
    marker.write_text(zip_path.name, encoding="utf-8")


def check(sites: list[str]) -> bool:
    """Count how many images of the paper's split can be found for each site."""
    with open(DATA / "splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)
    ok = True
    for site in sites:
        with open(DATA / "manifests" / f"{site}.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)
        names = {p.name.lower() for p in (DATA / "raw" / site).rglob("*") if p.is_file()}
        need = [im for im in manifest["images"] if splits.get(site, {}).get(str(im["idx"])) in SPLITS]
        found = sum((DATA / "raw" / im["path"]).exists() or Path(im["path"]).name.lower() in names for im in need)
        print(f"  {site:10s} {found:5d} of {len(need)} images found")
        ok &= found >= 0.99 * len(need)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sites", nargs="+", default=[s[0] for s in SOURCES], choices=[s[0] for s in SOURCES])
    ap.add_argument("--zips", default=None, help="folder with zip files downloaded by hand (see above)")
    ap.add_argument("--keep-zips", action="store_true", help="keep the downloaded zip files after unpacking")
    ap.add_argument("--base-url", default="https://zenodo.org", help=argparse.SUPPRESS)
    args = ap.parse_args()

    downloads = DATA.parent / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    for site, record, key, licence in SOURCES:
        if site not in args.sites:
            continue
        print(f"\n{site}: Zenodo record {record} ({licence})")
        target = DATA / "raw" / site / Path(key).stem
        if (target / ".extracted").exists():
            print(f"  already unpacked: {target}")
            continue
        if args.zips:
            zip_path = Path(args.zips) / local_name(site, key)
            if not zip_path.exists():
                raise SystemExit(f"Not found: {zip_path}\nRename the downloaded file to {zip_path.name} (see the top of this script).")
        else:
            files = record_files(args.base_url, record)
            info = files.get(key) or next((v for k, v in files.items() if Path(k).name == Path(key).name), {})
            url = info.get("url") or f"{args.base_url}/records/{record}/files/{urllib.parse.quote(key)}?download=1"
            zip_path = downloads / local_name(site, key)
            download(url, zip_path, info.get("size"), info.get("md5"))
        extract(zip_path, target)
        if not args.zips and not args.keep_zips:
            zip_path.unlink()

    print("\nChecking the images against the paper's split:")
    if check(args.sites):
        print("\nDone. Next:  python run_pipeline.py")
    else:
        sys.exit("\nSome images are missing. Check the messages above, or download the zip files by hand "
                 "and use --zips (see the top of this script).")


if __name__ == "__main__":
    main()
