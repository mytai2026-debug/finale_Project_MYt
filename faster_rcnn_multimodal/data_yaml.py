from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


def load_data_yaml(path: str | Path) -> Tuple[Dict[str, Any], Path]:
    """解析 Ultralytics 风格 data.yaml，返回 (dict, root Path)。"""
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid data yaml: {path}")
    root = Path(cfg.get("path", ".")).resolve()
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    return cfg, root


def resolve_split_paths(cfg: Dict[str, Any], root: Path, split: str) -> Tuple[List[Path], List[Path]]:
    """split 为 'train' 或 'val'，返回 (rgb_image_paths, label_paths)。"""
    key = "train" if split == "train" else "val"
    rel_im = cfg.get(key)
    if not rel_im:
        raise KeyError(f"data.yaml missing '{key}'")
    im_dir = root / rel_im
    if not im_dir.is_dir():
        raise FileNotFoundError(f"Image dir not found: {im_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rgb_paths = sorted(
        [p for p in im_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.as_posix(),
    )
    lb_dir = root / "labels" / split
    if not lb_dir.is_dir():
        raise FileNotFoundError(f"Label dir not found: {lb_dir}")
    labels: List[Path] = []
    images: List[Path] = []
    for imp in rgb_paths:
        lp = lb_dir / (imp.stem + ".txt")
        if not lp.is_file():
            continue
        images.append(imp)
        labels.append(lp)
    if not images:
        raise RuntimeError(f"No paired images+labels under {im_dir} / {lb_dir}")
    return images, labels


def ir_path_from_rgb(rgb_path: Path) -> Path:
    """与 ultralytics/data/base.py 一致：images -> image。"""
    s = rgb_path.as_posix()
    if "images" not in s:
        raise ValueError(f"Expected 'images' in rgb path: {rgb_path}")
    return Path(s.replace("images", "image", 1))
