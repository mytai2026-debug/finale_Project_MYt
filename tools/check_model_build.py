#!/usr/bin/env python3
"""Build-check YOLO YAML configs and report pass/fail.

Usage:
  ./.venv/bin/python tools/check_model_build.py \
      improve_multimodal/yolo11/mid-p2-G1-TAE.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def check_one(cfg_path: str) -> tuple[bool, str]:
    try:
        YOLO(cfg_path)
        return True, "ok"
    except Exception as exc:  # pragma: no cover - diagnostic utility
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify YOLO YAML configs can be built.")
    parser.add_argument("configs", nargs="+", help="YAML config file paths")
    args = parser.parse_args()

    failed = False
    for raw in args.configs:
        cfg = Path(raw)
        exists = cfg.exists()
        if not exists:
            failed = True
            print(f"[FAIL] {raw} :: FileNotFound")
            continue

        ok, msg = check_one(str(cfg))
        tag = "OK" if ok else "FAIL"
        print(f"[{tag}] {raw} :: {msg}")
        failed = failed or (not ok)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
