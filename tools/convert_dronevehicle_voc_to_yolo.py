#!/usr/bin/env python3
"""Convert DroneVehicle VOC(XML polygon) annotations to YOLO txt labels."""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


CLASS_NAMES = ["car", "truck", "bus", "van", "freight_car"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Normalize noisy category names observed in DroneVehicle annotations.
NAME_ALIASES = {
    "car": "car",
    "truck": "truck",
    "truvk": "truck",
    "bus": "bus",
    "van": "van",
    "feright_car": "freight_car",
    "feright car": "freight_car",
    "feright": "freight_car",
}


def normalize_name(raw: str) -> str | None:
    key = raw.strip().lower()
    return NAME_ALIASES.get(key)


def polygon_to_xyxy(poly_node: ET.Element) -> tuple[float, float, float, float]:
    points = []
    for i in range(1, 5):
        x = float(poly_node.findtext(f"x{i}", default="0"))
        y = float(poly_node.findtext(f"y{i}", default="0"))
        points.append((x, y))
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def xyxy_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, width: int, height: int
) -> tuple[float, float, float, float]:
    xmin = max(0.0, min(xmin, float(width)))
    xmax = max(0.0, min(xmax, float(width)))
    ymin = max(0.0, min(ymin, float(height)))
    ymax = max(0.0, min(ymax, float(height)))
    bw = max(0.0, xmax - xmin)
    bh = max(0.0, ymax - ymin)
    cx = xmin + bw / 2.0
    cy = ymin + bh / 2.0
    return cx / width, cy / height, bw / width, bh / height


def convert_split(xml_dir: Path, out_dir: Path) -> tuple[int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_files = sorted(xml_dir.glob("*.xml"))
    converted = 0
    skipped_boxes = 0
    empty_labels = 0

    for xml_file in xml_files:
        root = ET.parse(xml_file).getroot()
        size = root.find("size")
        if size is None:
            continue
        width = int(size.findtext("width", default="0"))
        height = int(size.findtext("height", default="0"))
        if width <= 0 or height <= 0:
            continue

        rows = []
        for obj in root.findall("object"):
            raw_name = obj.findtext("name", default="")
            mapped_name = normalize_name(raw_name)
            if mapped_name is None:
                skipped_boxes += 1
                continue

            poly = obj.find("polygon")
            if poly is None:
                skipped_boxes += 1
                continue

            xmin, ymin, xmax, ymax = polygon_to_xyxy(poly)
            x, y, w, h = xyxy_to_yolo(xmin, ymin, xmax, ymax, width, height)
            if w <= 0.0 or h <= 0.0:
                skipped_boxes += 1
                continue
            cls_id = CLASS_TO_ID[mapped_name]
            rows.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

        txt_path = out_dir / f"{xml_file.stem}.txt"
        txt_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        if not rows:
            empty_labels += 1
        converted += 1

    return converted, skipped_boxes, empty_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/yolo-multimodal_main/dronevehicle"),
        help="DroneVehicle root directory.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    train_xml = root / "raw" / "train" / "trainlabel"
    val_xml = root / "raw" / "val" / "vallabel"
    train_out = root / "labels" / "train"
    val_out = root / "labels" / "val"

    if not train_xml.is_dir() or not val_xml.is_dir():
        raise FileNotFoundError("Expected XML dirs raw/train/trainlabel and raw/val/vallabel")

    t_converted, t_skipped, t_empty = convert_split(train_xml, train_out)
    v_converted, v_skipped, v_empty = convert_split(val_xml, val_out)

    print(f"train: xml={t_converted}, skipped_boxes={t_skipped}, empty_labels={t_empty}")
    print(f"val:   xml={v_converted}, skipped_boxes={v_skipped}, empty_labels={v_empty}")

    # 官方 test.zip 解压到 raw/test/ 后：raw/test/testlabel、testimg、testimgr
    test_xml = root / "raw" / "test" / "testlabel"
    test_out = root / "labels" / "test"
    if test_xml.is_dir():
        te_converted, te_skipped, te_empty = convert_split(test_xml, test_out)
        print(f"test:  xml={te_converted}, skipped_boxes={te_skipped}, empty_labels={te_empty}")

    print(f"classes: {CLASS_NAMES}")


if __name__ == "__main__":
    main()
