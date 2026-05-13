#!/usr/bin/env python3
"""Read-only training monitor web page for DroneVehicle automation.

Safety guarantees:
- Reads logs and CSV files only.
- Never edits training configs or outputs.
- Never starts/stops/kills training processes.

任务状态按 ``pgrep`` 解析子进程的 ``--phase``（full / smoke / verify），避免把校验短跑误判成正式训练；manifest 仍来自磁盘；表中会过滤与编排一致的排除项（见 ``MONITOR_EXCLUDED_*``）。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "DroneVehicle"
AUTO = RUNS / "automation"
SMOKE = RUNS / "smoke"
MANIFEST = AUTO / "manifest.json"
FRCNN_MONITOR_JSON = AUTO / "frcnn_monitor_tasks.json"
FRCNN_ORCH_LOG = AUTO / "frcnn_orchestration.log"
ORCH_LOG = AUTO / "orchestration.log"
FINISHED_FULL = AUTO / "finished_full"
EARLY_STOP_PATIENCE = 30
TARGET_EPOCHS_DEFAULT = 100

FRCNN_TRAIN_NAME_TO_ID = {
    "baseline": "frcnn_dv__baseline",
    "baseline_no_coco_det": "frcnn_dv__baseline_no_coco_det",
    "baseline_seed1": "frcnn_dv__baseline_seed1",
    "baseline_seed2": "frcnn_dv__baseline_seed2",
}

# 与 ``TARGET_YOLO_TASKS`` 一致：表中不展示、计数不包含（manifest 磁盘可能仍为旧版多一行）。
MONITOR_EXCLUDED_TASK_IDS = frozenset({"train_neck_msb__neck_msb_full100"})
MONITOR_EXCLUDED_SOURCE_RELS = frozenset({"train_neck_msb/neck_msb_full100"})


def _read_last_phase_yolo() -> str:
    if not ORCH_LOG.exists():
        return "unknown"
    phase = "unknown"
    for line in ORCH_LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "SMOKE PHASE START" in line:
            phase = "smoke"
        elif "FULL PHASE START" in line:
            phase = "full"
    return phase


def _read_last_phase_frcnn() -> str:
    if not FRCNN_ORCH_LOG.exists():
        return ""
    phase = ""
    for line in FRCNN_ORCH_LOG.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "FRCNN SMOKE PHASE" in line:
            phase = "frcnn_smoke"
        elif "FRCNN FULL PHASE" in line:
            phase = "frcnn_full"
        elif "FRCNN automation ALL OK" in line:
            phase = "frcnn_done"
    return phase


def _pgrep_lines(pattern: str) -> List[str]:
    try:
        out = subprocess.run(
            ["pgrep", "-af", pattern],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return []
    if not out:
        return []
    return [x for x in out.splitlines() if x.strip()]


def _latest_metrics(results_csv: Path) -> Dict[str, str]:
    data = {
        "rows": 0,
        "epoch": "",
        "mAP50": "",
        "mAP50_95": "",
        "box_loss": "",
        "cls_loss": "",
        "dfl_loss": "",
    }
    if not results_csv.exists():
        return data
    lines = results_csv.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
    data["rows"] = max(0, len(lines) - 1)
    if data["rows"] <= 0:
        return data
    try:
        dr = list(csv.DictReader(lines))
    except csv.Error:
        return data
    if not dr:
        return data
    last = dr[-1]
    data["epoch"] = str(last.get("epoch", ""))
    data["mAP50"] = str(last.get("metrics/mAP50(B)", ""))
    data["mAP50_95"] = str(last.get("metrics/mAP50-95(B)", ""))
    data["box_loss"] = str(last.get("train/box_loss", ""))
    data["cls_loss"] = str(last.get("train/cls_loss", ""))
    data["dfl_loss"] = str(last.get("train/dfl_loss", ""))
    return data


def _task_dirs(task: Dict) -> Dict[str, Path]:
    group = Path(task["project"]).parts[-1]
    name = task["name"]
    return {
        "full": RUNS / group / name,
        "smoke": SMOKE / group / name,
    }


def _latest_task_log(task_id: str, phase: str) -> Path | None:
    logs = sorted(AUTO.glob(f"{phase}__{task_id}__*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def _extract_run_task_info(cmd: str) -> Optional[Tuple[str, str]]:
    """从 pgrep 行解析 ``--task-id`` 与 ``--phase``（仅 ``--run-task`` 子进程）。"""
    if "--run-task" not in cmd:
        return None
    parts = cmd.split()
    tid: Optional[str] = None
    ph: Optional[str] = None
    for i, p in enumerate(parts):
        if p == "--task-id" and i + 1 < len(parts):
            tid = parts[i + 1]
        if p == "--phase" and i + 1 < len(parts):
            ph = parts[i + 1]
    if tid and ph:
        return tid, ph
    return None


def _parse_frcnn_train_cmd(cmd: str) -> Optional[Tuple[str, str]]:
    """若为本仓库 DroneVehicle FRCNN 训练行，返回 (task_id, smoke|full)。"""
    if "faster_rcnn_multimodal.train" not in cmd:
        return None
    parts = cmd.split()
    name = None
    epochs: Optional[int] = None
    fraction: Optional[float] = None
    for i, p in enumerate(parts):
        if p == "--name" and i + 1 < len(parts):
            name = parts[i + 1]
        elif p == "--epochs" and i + 1 < len(parts):
            try:
                epochs = int(parts[i + 1])
            except ValueError:
                pass
        elif p == "--fraction" and i + 1 < len(parts):
            try:
                fraction = float(parts[i + 1])
            except ValueError:
                pass
    if not name:
        return None
    tid = FRCNN_TRAIN_NAME_TO_ID.get(name)
    if not tid:
        return None
    if epochs == 1 and fraction is not None and fraction < 1.0:
        return tid, "smoke"
    return tid, "full"


def _active_frcnn_by_phase() -> Dict[str, List[str]]:
    buckets: Dict[str, List[str]] = {"full": [], "smoke": []}
    for line in _pgrep_lines("faster_rcnn_multimodal.train"):
        info = _parse_frcnn_train_cmd(line)
        if not info:
            continue
        tid, ph = info
        key = "smoke" if ph == "smoke" else "full"
        if tid not in buckets[key]:
            buckets[key].append(tid)
    return buckets


def _latest_frcnn_automation_log(task_id: str, phase: str) -> Path | None:
    p = AUTO / f"frcnn_{phase}__{task_id}.log"
    return p if p.exists() else None


def _active_tasks_by_phase() -> Dict[str, List[str]]:
    run_task_lines = _pgrep_lines("run_dronevehicle_full100_automation.py --run-task")
    buckets: Dict[str, List[str]] = {"full": [], "smoke": [], "verify": []}
    for line in run_task_lines:
        info = _extract_run_task_info(line)
        if not info:
            continue
        tid, ph = info
        if ph in buckets and tid not in buckets[ph]:
            buckets[ph].append(tid)
    return buckets


def _full_finished_marker(task_id: str) -> bool:
    return (FINISHED_FULL / f"{task_id}.done").exists()


def _extract_step_progress(log_path: Path | None) -> Dict[str, str]:
    out = {"step_current": "", "step_total": "", "step_text": ""}
    if not log_path or not log_path.exists():
        return out
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    # YOLO tqdm 行通常带有 "... 533/2999 [..]"，取最后一次匹配
    for ln in reversed(lines[-300:]):
        s = re.sub(r"\x1b\[[0-9;]*m", "", ln)
        m = re.search(r"(\d+)\s*/\s*(\d+)\s*\[", s)
        if m:
            out["step_current"] = m.group(1)
            out["step_total"] = m.group(2)
            out["step_text"] = f"{m.group(1)}/{m.group(2)}"
            return out
    return out


def _filter_visible_manifest(rows: List[Dict]) -> List[Dict]:
    out = []
    for t in rows:
        tid = str(t.get("task_id", ""))
        rel = str(t.get("source_rel", ""))
        if tid in MONITOR_EXCLUDED_TASK_IDS or rel in MONITOR_EXCLUDED_SOURCE_RELS:
            continue
        out.append(t)
    return out


def _filter_visible_task_ids(ids: List[str]) -> List[str]:
    return [x for x in ids if x not in MONITOR_EXCLUDED_TASK_IDS]


def build_status() -> Dict:
    if not MANIFEST.exists():
        return {"error": f"manifest missing: {MANIFEST}"}
    manifest = _filter_visible_manifest(json.loads(MANIFEST.read_text(encoding="utf-8")))
    frcnn_extra: List[Dict] = []
    if FRCNN_MONITOR_JSON.exists():
        try:
            raw = json.loads(FRCNN_MONITOR_JSON.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                frcnn_extra = raw
        except json.JSONDecodeError:
            frcnn_extra = []
    combined = manifest + frcnn_extra

    act = _active_tasks_by_phase()
    act_f = _active_frcnn_by_phase()
    afull = _filter_visible_task_ids(act["full"]) + act_f["full"]
    asmoke = _filter_visible_task_ids(act["smoke"]) + act_f["smoke"]
    averify = _filter_visible_task_ids(act["verify"])
    active_task_ids_flat = list(dict.fromkeys(afull + asmoke + averify))

    tasks = []
    done = pending = partial = 0
    cnt_full = cnt_smoke = cnt_verify = 0

    for t in combined:
        dirs = _task_dirs(t)
        full_m = _latest_metrics(dirs["full"] / "results.csv")
        smoke_m = _latest_metrics(dirs["smoke"] / "results.csv")
        task_id = t["task_id"]
        target_ep = int(t.get("target_epochs", TARGET_EPOCHS_DEFAULT))
        finished_marker = _full_finished_marker(task_id)
        kind = str(t.get("kind", "yolo"))

        if finished_marker or full_m["rows"] >= target_ep:
            status = "done"
            done += 1
        elif task_id in afull:
            status = "full"
            cnt_full += 1
        elif task_id in asmoke:
            status = "smoke"
            cnt_smoke += 1
        elif task_id in averify:
            status = "verify"
            cnt_verify += 1
        elif full_m["rows"] > 0:
            status = "partial"
            partial += 1
        else:
            status = "pending"
            pending += 1

        latest = full_m if full_m["rows"] > 0 else smoke_m
        metric_source = "full" if full_m["rows"] > 0 else ("smoke" if smoke_m["rows"] > 0 else "-")

        if kind == "frcnn":
            if status == "smoke":
                step_log = _latest_frcnn_automation_log(task_id, "smoke")
            elif status in {"full", "done", "partial"}:
                step_log = _latest_frcnn_automation_log(task_id, "full") or _latest_frcnn_automation_log(task_id, "smoke")
            else:
                step_log = _latest_frcnn_automation_log(task_id, "smoke") or _latest_frcnn_automation_log(task_id, "full")
        else:
            if status == "verify":
                log_phase = "verify"
            elif status == "smoke":
                log_phase = "smoke"
            elif status in {"done", "full", "partial"}:
                log_phase = "full"
            else:
                log_phase = "smoke"
            step_log = _latest_task_log(task_id, log_phase)
        step = _extract_step_progress(step_log)

        tasks.append(
            {
                "task_id": task_id,
                "name": t["source_rel"],
                "kind": kind,
                "status": status,
                "target_epochs": target_ep,
                "early_stop_patience": int(t.get("early_stop_patience", EARLY_STOP_PATIENCE)),
                "finished_marker": finished_marker,
                "full_rows": full_m["rows"],
                "smoke_rows": smoke_m["rows"],
                "full_epoch": full_m["epoch"],
                "latest_epoch": latest["epoch"],
                "metric_source": metric_source,
                "step_text": step["step_text"],
                "step_current": step["step_current"],
                "step_total": step["step_total"],
                "mAP50": latest["mAP50"],
                "mAP50_95": latest["mAP50_95"],
                "box_loss": latest["box_loss"],
                "cls_loss": latest["cls_loss"],
                "dfl_loss": latest["dfl_loss"],
            }
        )

    yo = bool(_pgrep_lines("run_dronevehicle_full100_automation.py"))
    fc = bool(_pgrep_lines("run_dronevehicle_frcnn_automation.py"))
    automation_running = yo or fc
    active_total = cnt_full + cnt_smoke + cnt_verify
    phase_y = _read_last_phase_yolo()
    phase_f = _read_last_phase_frcnn()
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "phase": phase_y,
        "phase_yolo": phase_y,
        "phase_frcnn": phase_f,
        "subtitle": "DroneVehicle：YOLO（manifest）+ FRCNN（4×baseline 族，data_dronevehicle）· YOLO 表已过滤 neck_msb_full100",
        "automation_running": automation_running,
        "active_task_ids": active_task_ids_flat,
        "active_by_phase": {"full": afull, "smoke": asmoke, "verify": averify},
        "summary": {
            "total": len(tasks),
            "done": done,
            "pending": pending,
            "partial": partial,
            "active_total": active_total,
            "active_full": cnt_full,
            "active_smoke": cnt_smoke,
            "active_verify": cnt_verify,
        },
        "tasks": tasks,
    }


INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>DroneVehicle Training Monitor</title>
  <style>
    body { font-family: sans-serif; margin: 16px; }
    .cards { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
    .card { border: 1px solid #ccc; border-radius: 8px; padding: 10px 12px; min-width: 130px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border: 1px solid #ddd; padding: 6px; text-align: left; }
    th { background: #f3f3f3; }
    .full { color: #1565c0; font-weight: 600; }
    .smoke { color: #00838f; font-weight: 600; }
    .verify { color: #6a1b9a; font-weight: 600; }
    .partial { color: #ef6c00; font-weight: 600; }
    .done { color: #2e7d32; font-weight: 600; }
    .pending { color: #757575; }
    #meta { font-size: 13px; color: #444; margin-bottom: 10px; white-space: pre-wrap; }
  </style>
</head>
<body>
  <h2>DroneVehicle 训练监控（只读）</h2>
  <p id="subtitle" style="color:#555;margin-top:-8px"></p>
  <div id="meta"></div>
  <div class="cards" id="cards"></div>
  <table>
    <thead>
      <tr>
        <th>任务</th><th>类型</th><th>状态</th><th>说明</th><th>正式进度(rows)</th><th>Step</th><th>Smoke行数</th><th>指标来源</th>
        <th>mAP50</th><th>mAP50-95</th><th>box_loss</th><th>cls_loss</th><th>dfl_loss</th>
      </tr>
    </thead>
    <tbody id="rows"></tbody>
  </table>
<script>
const statusHint = {
  done: '已完成（标记或 epoch 达标）',
  pending: '未开始',
  partial: '有正式 CSV 行数但当前无子进程（可能中断/排队）',
  full: '正在进行正式训练（--phase full）',
  smoke: '冒烟阶段（--phase smoke）',
  verify: 'batch 校验短跑（--phase verify，非正式训练）',
};
async function refresh() {
  const r = await fetch('/api/status');
  const s = await r.json();
  document.getElementById('subtitle').innerText = s.subtitle || '';
  const ap = s.active_by_phase || {};
  document.getElementById('meta').innerText =
    `更新时间: ${s.generated_at}\\nYOLO 编排阶段: ${s.phase_yolo || s.phase || '-'} | FRCNN 队列阶段: ${s.phase_frcnn || '—'}\\n` +
    `编排 Python 在跑: ${s.automation_running}\\n` +
    `活跃 full: ${(ap.full||[]).join(', ') || '—'}\\n` +
    `活跃 smoke: ${(ap.smoke||[]).join(', ') || '—'}\\n` +
    `活跃 verify: ${(ap.verify||[]).join(', ') || '—'}`;
  const c = s.summary;
  document.getElementById('cards').innerHTML = `
    <div class="card">总任务: ${c.total}</div>
    <div class="card">已完成: ${c.done}</div>
    <div class="card">进行中: ${c.active_total || 0}（full ${c.active_full||0} / smoke ${c.active_smoke||0} / verify ${c.active_verify||0}）</div>
    <div class="card">未开始: ${c.pending}</div>
    <div class="card">partial: ${c.partial}</div>`;
  const rows = s.tasks.map(t => `
    <tr>
      <td>${t.name}</td>
      <td>${t.kind}</td>
      <td class="${t.status}">${t.status}</td>
      <td style="font-size:12px;color:#555">${statusHint[t.status] || ''}</td>
      <td>${t.full_rows}/${t.target_epochs}${t.finished_marker ? ' ✓' : ''} (ep=${t.full_epoch || '-'})</td>
      <td>${t.step_text || '-'}</td>
      <td>${t.smoke_rows}</td>
      <td>${t.metric_source}</td>
      <td>${t.mAP50 || '-'}</td>
      <td>${t.mAP50_95 || '-'}</td>
      <td>${t.box_loss || '-'}</td>
      <td>${t.cls_loss || '-'}</td>
      <td>${t.dfl_loss || '-'}</td>
    </tr>`).join('');
  document.getElementById('rows').innerHTML = rows;
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>"""


def _effective_path(raw_path: str) -> str:
    """解析请求路径。代理 / 嵌入式浏览器可能发绝对 URI，``self.path`` 形如 ``http://host:port/api/status``。"""
    if not raw_path:
        return "/"
    if raw_path.startswith(("http://", "https://")):
        p = urlparse(raw_path).path
        return p if p else "/"
    p = urlparse(raw_path).path
    return p if p else "/"


class Handler(BaseHTTPRequestHandler):
    def _send_index(self) -> None:
        payload = INDEX_HTML.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_status_json(self) -> None:
        payload = json.dumps(build_status(), ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_HEAD(self) -> None:
        ep = _effective_path(self.path)
        if ep in ("/", "/index.html"):
            cl = len(INDEX_HTML.encode("utf-8"))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(cl))
            self.end_headers()
            return
        if ep == "/api/status":
            cl = len(json.dumps(build_status(), ensure_ascii=False).encode("utf-8"))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(cl))
            self.end_headers()
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_GET(self) -> None:
        ep = _effective_path(self.path)
        if ep in ("/", "/index.html"):
            self._send_index()
            return
        if ep == "/api/status":
            self._send_status_json()
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def log_message(self, _fmt: str, *_args) -> None:
        return


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only training monitor server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Monitor: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
