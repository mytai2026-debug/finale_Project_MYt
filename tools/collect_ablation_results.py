#!/usr/bin/env python3
"""Collect and summarize ablation experiment results.

Reads results.csv from each experiment run and outputs a comparison table.

Usage:
  python tools/collect_ablation_results.py --project runs/ablation
  python tools/collect_ablation_results.py --project runs/ablation --output newdoc/ablation_results.md
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXPERIMENT_NAMES = ("baseline", "lwd", "lwd_sgu", "full")
METRIC_COLS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")


def get_last_metrics(csv_path: Path) -> dict[str, float] | None:
    """Read last row of results.csv for validation metrics."""
    if not csv_path.exists():
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    last = rows[-1]
    out = {}
    for col in METRIC_COLS:
        try:
            out[col] = float(last.get(col, 0) or 0)
        except (ValueError, TypeError):
            out[col] = 0.0
    out["epoch"] = int(last.get("epoch", 0))
    out["time_per_epoch"] = float(last.get("time", 0) or 0)
    return out


def get_param_count(weights_path: Path) -> int | None:
    """Get parameter count from best.pt if available."""
    if not weights_path.exists():
        return None
    try:
        import torch
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            return None
        model = ckpt.get("model")
        if model is None:
            return None
        if hasattr(model, "parameters"):
            return sum(p.numel() for p in model.parameters())
        # state dict: values are tensors
        if isinstance(model, dict):
            return sum(v.numel() for v in model.values() if isinstance(v, torch.Tensor))
        return None
    except Exception:
        return None


def collect_results(project: Path, tag: str = "") -> list[dict]:
    """Collect metrics from all experiment runs."""
    results = []
    for name in EXPERIMENT_NAMES:
        run_name = f"{name}_{tag}" if tag else name
        run_dir = project / run_name
        csv_path = run_dir / "results.csv"
        best_path = run_dir / "weights" / "best.pt"
        metrics = get_last_metrics(csv_path)
        params = get_param_count(best_path)
        results.append({
            "name": name,
            "run_dir": str(run_dir),
            "metrics": metrics,
            "params": params,
        })
    return results


def format_table(results: list[dict], project: str = "", tag: str = "") -> str:
    """Format results as markdown table."""
    lines = [
        "# 信号-视觉消融实验指标对比",
        "",
    ]
    if project or tag:
        lines.append(f"- 项目: `{project}`" + (f" (tag={tag})" if tag else ""))
        lines.append("")
    lines.extend([
        "| 实验 | mAP50 | mAP50-95 | Precision | Recall | 参数量 | 备注 |",
        "|------|-------|----------|------------|--------|--------|------|",
    ])
    for r in results:
        m = r["metrics"]
        name = r["name"]
        if m:
            m50 = f"{m.get('metrics/mAP50(B)', 0):.4f}"
            m5095 = f"{m.get('metrics/mAP50-95(B)', 0):.4f}"
            prec = f"{m.get('metrics/precision(B)', 0):.4f}"
            rec = f"{m.get('metrics/recall(B)', 0):.4f}"
            ep = m.get("epoch", "-")
        else:
            m50 = m5095 = prec = rec = "-"
            ep = "-"
        params = f"{r['params']:,}" if r["params"] is not None else "-"
        note = f"epochs={ep}" if m and ep != "-" else "未运行"
        lines.append(f"| {name} | {m50} | {m5095} | {prec} | {rec} | {params} | {note} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect ablation results into summary table.")
    parser.add_argument("--project", default="runs/ablation", help="Project directory (e.g. runs/ablation)")
    parser.add_argument("--tag", default="", help="Experiment tag suffix (e.g. tag=exp1 -> baseline_exp1)")
    parser.add_argument("--output", default="", help="Output markdown file path")
    ns = parser.parse_args()

    project = Path(ns.project)
    if not project.exists():
        print(f"Project not found: {project}")
        return 1

    results = collect_results(project, ns.tag)
    table = format_table(results, project=str(project), tag=ns.tag)
    print(table)

    if ns.output:
        out_path = Path(ns.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(table, encoding="utf-8")
        print(f"\nWritten to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
