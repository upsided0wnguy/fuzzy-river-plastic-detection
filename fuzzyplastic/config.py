"""Configuration loading and small path helpers shared by every script."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def load_config(path: str | Path | None = None) -> dict:
    """Load a YAML config. Relative paths inside it are resolved against the project root."""
    if path is None:
        path = PROJECT_ROOT / "config.yaml"
    path = Path(path)
    if not path.is_absolute():
        path = path if path.exists() else PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path.resolve())
    for key, val in cfg.get("paths", {}).items():
        p = Path(val)
        cfg["paths"][key] = str(p if p.is_absolute() else (PROJECT_ROOT / p).resolve())
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None,
                    help="config YAML (default: config.yaml in the project folder)")
    return ap


def model_tag(model_name: str) -> str:
    """'yolov8n.pt' -> 'yolov8n' (also works for 'yolov8n.yaml')."""
    return Path(str(model_name)).stem


def model_tags(cfg: dict, only: str | None = None) -> list[str]:
    tags = [model_tag(m) for m in cfg["detector"]["models"]]
    if only:
        tags = [t for t in tags if t == model_tag(only)]
        if not tags:
            raise SystemExit(f"Model '{only}' is not listed in detector.models of the config.")
    return tags


def out_dir(cfg: dict, tag: str | None = None) -> Path:
    d = Path(cfg["paths"]["outputs"])
    if tag:
        d = d / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir(cfg: dict, tag: str | None = None) -> Path:
    d = out_dir(cfg, tag) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def weights_path(cfg: dict, tag: str) -> Path:
    return Path(cfg["paths"]["weights"]) / f"{tag}_best.pt"


def dataset_yaml(cfg: dict) -> Path:
    """Path of the dataset's data.yaml, with its 'path' entry updated if the folder was moved.

    data.yaml stores an absolute path. A dataset downloaded from the GitHub release, or copied
    to another computer, would otherwise point at the folder where it was first built.
    """
    root = Path(cfg["paths"]["dataset"])
    path = root / "data.yaml"
    if not path.exists():
        raise SystemExit(f"Missing {path}\nRun scripts/01_prepare_dataset.py first, or extract the "
                         f"dataset zip from the GitHub release into the data folder (see data/README.md).")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if Path(str(data.get("path", ""))).resolve() != root.resolve():
        data["path"] = root.resolve().as_posix()
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)
    return path
