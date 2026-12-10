#!/usr/bin/env python3
"""Zero-dependency live web dashboard for local NeuroChess training runs."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlparse

_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE_AT = 0.0
_GPU_CACHE_VAL: dict | None = None
_GPU_TTL_SECONDS = 2.0


def _parse_float(tok: str) -> float | None:
    s = tok.strip()
    if not s or s.upper() in ('[N/A]', 'N/A', 'NONE'):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_nvidia_smi_line(line: str) -> dict | None:
    """Parse one CSV line from ``nvidia-smi --format=csv,noheader,nounits``."""
    parts = [p.strip() for p in line.strip().split(',')]
    if len(parts) < 8:
        return None
    return dict(
        name=parts[0],
        util_pct=_parse_float(parts[1]),
        mem_used_mib=_parse_float(parts[2]),
        mem_total_mib=_parse_float(parts[3]),
        temp_c=_parse_float(parts[4]),
        power_w=_parse_float(parts[5]),
        power_limit_w=_parse_float(parts[6]),
        clock_mhz=_parse_float(parts[7]),
    )


def query_gpu_telemetry() -> dict | None:
    """Query local GPU telemetry via nvidia-smi with a 2-second TTL cache."""
    global _GPU_CACHE_AT, _GPU_CACHE_VAL
    now = time.time()
    with _GPU_CACHE_LOCK:
        if now - _GPU_CACHE_AT < _GPU_TTL_SECONDS:
            return _GPU_CACHE_VAL
    cmd = [
        'nvidia-smi',
        '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.gr',
        '--format=csv,noheader,nounits',
    ]
    parsed = None
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0, check=True)
        for line in res.stdout.splitlines():
            if line.strip():
                parsed = parse_nvidia_smi_line(line)
                if parsed is not None:
                    break
    except Exception:
        parsed = None
    with _GPU_CACHE_LOCK:
        _GPU_CACHE_AT = time.time()
        _GPU_CACHE_VAL = parsed
    return parsed


def _read_json_safe(path: Path) -> dict | None:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def _read_jsonl_safe(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except Exception:
        return []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            # Skip any half-flushed trailing line safely.
            continue
    return out


def _downsample_series(items: list[dict], max_points: int = 3000) -> list[dict]:
    """Preserve first point and recent tail while keeping chart payloads bounded."""
    n = len(items)
    if n <= max_points:
        return items
    tail_keep = min(500, max_points // 3)
    head_budget = max_points - tail_keep - 1
    mid = items[1:n - tail_keep]
    stride = max(1, (len(mid) + head_budget - 1) // max(1, head_budget))
    return [items[0], *mid[::stride], *items[n - tail_keep:]]


def _is_pid_alive(pid: int | None) -> bool | None:
    if not pid or pid <= 0:
        return None
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_log_tail(path: Path, max_lines: int = 80, max_bytes: int = 65536) -> list[str]:
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        read_bytes = min(size, max_bytes)
        with path.open('rb') as f:
            if size > read_bytes:
                f.seek(size - read_bytes)
            chunk = f.read().decode('utf-8', errors='replace')
        lines = chunk.splitlines()
        if size > read_bytes and lines:
            lines = lines[1:]
        return lines[-max_lines:]
    except Exception:
        return []


def build_snapshot(run_dir: Path, include_gpu: bool = True) -> dict:
    """Assemble full live training & hardware snapshot from ``run_dir``."""
    run_dir = Path(run_dir)
    status = _read_json_safe(run_dir / 'status.json') or {}
    run_info = _read_json_safe(run_dir / 'run.json') or {}
    surgery = _read_json_safe(run_dir / 'surgery-report.json')
    all_metrics = _read_jsonl_safe(run_dir / 'metrics.jsonl')
    metrics = _downsample_series(all_metrics, max_points=3000)
    validation = _read_jsonl_safe(run_dir / 'validation.jsonl')

    checkpoints = {}
    for name in ('best.pt', 'best-ema.pt', 'last.pt'):
        p = run_dir / name
        if p.exists():
            st = p.stat()
            checkpoints[name] = dict(exists=True, bytes=int(st.st_size), modified_at=float(st.st_mtime))
        else:
            checkpoints[name] = dict(exists=False, bytes=0, modified_at=None)

    pid = status.get('pid')
    return dict(
        run_dir=str(run_dir),
        server_time=time.time(),
        pid_alive=_is_pid_alive(pid),
        status=status,
        run=run_info,
        surgery=surgery,
        metrics_count=len(all_metrics),
        metrics=metrics,
        validation=validation,
        checkpoints=checkpoints,
        gpu=query_gpu_telemetry() if include_gpu else None,
        log_tail=_read_log_tail(run_dir / 'train.log', max_lines=80),
    )


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroChess · 本地训练监控</title>
<style>
  :root {
    --bg: #0b101b;
    --card: #121a2a;
    --card-alt: #162033;
    --border: #25334d;
    --text: #e5edf8;
    --muted: #8ea0bb;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a78bfa;
    --pink: #f472b6;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
  }
  .wrap { max-width: 1440px; margin: 0 auto; padding: 16px 20px 32px; }
  .topbar {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px;
    margin-bottom: 14px;
  }
  .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .brand h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--muted); display: inline-block; }
  .dot.live { background: var(--green); box-shadow: 0 0 10px var(--green); animation: pulse 1.8s infinite; }
  .dot.warn { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .dot.err { background: var(--red); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.45; } }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: #1c2942; color: var(--accent); border: 1px solid #2b3f63;
  }
  .pill.green { color: #86efac; background: rgba(34,197,94,0.12); border-color: rgba(34,197,94,0.35); }
  .pill.amber { color: #fcd34d; background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.35); }
  .pill.red { color: #fca5a5; background: rgba(239,68,68,0.12); border-color: rgba(239,68,68,0.35); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button, select {
    background: var(--card-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  .progress-wrap {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px;
    margin-bottom: 14px;
  }
  .progress-meta { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 12px; color: var(--muted); margin-bottom: 8px; }
  .progress-meta b { color: var(--text); font-family: var(--mono); }
  .bar-bg { height: 10px; background: #0c1424; border-radius: 999px; overflow: hidden; border: 1px solid #1e2c46; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #0ea5e9, #22c55e); transition: width 0.35s ease; }

  .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(180px, 1fr)); gap: 12px; margin-bottom: 14px; }
  @media (max-width: 1180px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 640px) { .kpi-grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px;
  }
  .kpi-title { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .kpi-val { font-size: 22px; font-weight: 700; font-family: var(--mono); letter-spacing: -0.4px; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 5px; font-family: var(--mono); }

  .charts-grid { display: grid; grid-template-columns: repeat(3, minmax(300px, 1fr)); gap: 12px; margin-bottom: 14px; }
  @media (max-width: 1180px) { .charts-grid { grid-template-columns: 1fr; } }
  .panel-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }
  .panel-head h2 { margin: 0; font-size: 14px; font-weight: 600; }
  .legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; user-select: none; }
  .leg-item.off { opacity: 0.35; text-decoration: line-through; }
  .swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }

  .svg-box { position: relative; width: 100%; height: 225px; }
  .svg-box svg { width: 100%; height: 100%; display: block; }
  .tip {
    position: absolute; pointer-events: none; background: rgba(11,16,27,0.94); border: 1px solid var(--accent);
    border-radius: 8px; padding: 6px 9px; font-size: 11px; font-family: var(--mono); white-space: nowrap;
    display: none; z-index: 10; box-shadow: 0 6px 20px rgba(0,0,0,0.5);
  }

  .two-col { display: grid; grid-template-columns: 1.5fr 1fr; gap: 12px; margin-bottom: 14px; }
  @media (max-width: 1080px) { .two-col { grid-template-columns: 1fr; } }
  .table-scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #1d2940; white-space: nowrap; }
  th { color: var(--muted); font-weight: 600; }
  td.num { font-family: var(--mono); text-align: right; }
  th.num { text-align: right; }
  .mini-bar { width: 76px; height: 7px; background: #0c1424; border-radius: 999px; display: inline-block; overflow: hidden; vertical-align: middle; border: 1px solid #22304a; }
  .mini-bar > i { display: block; height: 100%; background: var(--accent); }
  .kv-list { display: grid; grid-template-columns: repeat(2, minmax(140px, 1fr)); gap: 8px; font-size: 12px; }
  .kv { background: var(--card-alt); border: 1px solid #202d46; border-radius: 8px; padding: 8px 10px; }
  .kv span { display: block; color: var(--muted); font-size: 11px; }
  .kv b { font-family: var(--mono); font-size: 13px; }
  pre.log {
    margin: 0; background: #080c15; border: 1px solid #1e2a42; border-radius: 8px; padding: 10px 12px;
    font-family: var(--mono); font-size: 11.5px; line-height: 1.45; max-height: 280px; overflow-y: auto;
    color: #cbd5e1; white-space: pre-wrap; word-break: break-all;
  }
  .muted { color: var(--muted); }
  .errbox {
    margin-bottom: 12px; background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.45);
    border-radius: 10px; padding: 10px 14px; font-family: var(--mono); font-size: 12px; color: #fecaca; display: none;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <span id="dot" class="dot"></span>
      <h1>NeuroChess · 本地训练监控</h1>
      <span id="phase-pill" class="pill">连接中</span>
      <span id="pid-pill" class="pill">PID —</span>
      <span id="run-path" class="muted" style="font-family:var(--mono);font-size:12px;"></span>
    </div>
    <div class="controls">
      <span id="sync-age" class="muted" style="font-family:var(--mono);font-size:12px;">等待同步</span>
      <button id="btn-pause">暂停自动刷新</button>
      <button id="btn-refresh">立即刷新</button>
    </div>
  </div>

  <div id="err-banner" class="errbox"></div>

  <div class="progress-wrap">
    <div class="progress-meta">
      <span>步数进度：<b id="prog-steps">0 / 0</b> (<b id="prog-pct">0.0%</b>)</span>
      <span>已用时：<b id="prog-elapsed">—</b> · 预计剩余：<b id="prog-eta">—</b></span>
      <span>累计样本呈现：<b id="prog-pres">0</b></span>
    </div>
    <div class="bar-bg"><div id="prog-bar" class="bar-fill"></div></div>
  </div>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-title">训练进度 &amp; 批次</div>
      <div id="k-step" class="kpi-val">—</div>
      <div id="k-batch" class="kpi-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-title">稳态吞吐 &amp; 步耗时</div>
      <div id="k-tps" class="kpi-val">—</div>
      <div id="k-tps-sub" class="kpi-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-title">最优验证综合分 (越低越好)</div>
      <div id="k-val" class="kpi-val">—</div>
      <div id="k-val-sub" class="kpi-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-title">RTX 4060 实时硬件状态</div>
      <div id="k-gpu" class="kpi-val">—</div>
      <div id="k-gpu-sub" class="kpi-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-title">精度 · 参数 · LR / 梯度</div>
      <div id="k-cfg" class="kpi-val">—</div>
      <div id="k-cfg-sub" class="kpi-sub">—</div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="card">
      <div class="panel-head">
        <h2>训练损失曲线</h2>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button id="btn-smooth" style="padding:3px 8px;">平滑: 开</button>
          <div id="leg-train" class="legend"></div>
        </div>
      </div>
      <div id="chart-train" class="svg-box"><svg></svg><div class="tip"></div></div>
    </div>

    <div class="card">
      <div class="panel-head">
        <h2>固定验证集曲线</h2>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <select id="val-metric-sel">
            <option value="score">综合分 (raw vs EMA)</option>
            <option value="policy">各源 Policy Loss</option>
            <option value="q_mae">各源 Q MAE</option>
            <option value="policy_top1">各源 Policy Top-1</option>
            <option value="value_mae">各源 Value MAE</option>
            <option value="q_regret">各源 Q Regret</option>
          </select>
        </div>
      </div>
      <div id="leg-val" class="legend" style="margin-bottom:4px;"></div>
      <div id="chart-val" class="svg-box"><svg></svg><div class="tip"></div></div>
    </div>

    <div class="card">
      <div class="panel-head">
        <h2>吞吐 · 梯度范数 · 学习率</h2>
        <div id="leg-sys" class="legend"></div>
      </div>
      <div id="chart-sys" class="svg-box"><svg></svg><div class="tip"></div></div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="panel-head">
        <h2>多源数据暴露度 &amp; 最新固定验证指标</h2>
        <span id="val-step-tag" class="pill">未评估</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>数据源</th>
              <th class="num">训练集</th>
              <th class="num">混合权重</th>
              <th>Epoch / 上限</th>
              <th class="num">Top-1</th>
              <th class="num">Policy</th>
              <th class="num">Q MAE</th>
              <th class="num">V MAE (胜/均/负)</th>
              <th class="num">Q Regret</th>
            </tr>
          </thead>
          <tbody id="sources-body"></tbody>
        </table>
      </div>
    </div>

    <div style="display:flex;flex-direction:column;gap:12px;">
      <div id="surgery-card" class="card" style="display:none;">
        <div class="panel-head">
          <h2>架构手术留出集保真度 (Step 0)</h2>
          <span id="surgery-params" class="pill green">—</span>
        </div>
        <div id="surgery-kv" class="kv-list"></div>
      </div>

      <div class="card">
        <div class="panel-head">
          <h2>检查点产物</h2>
          <span class="muted" style="font-size:12px;">断点保存至 <code style="font-family:var(--mono)">last.pt</code></span>
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>文件</th><th class="num">大小</th><th class="num">最近写入</th></tr></thead>
            <tbody id="ckpt-body"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="panel-head">
      <h2>实时训练日志尾部 (<code style="font-family:var(--mono)">train.log</code>)</h2>
      <label style="font-size:12px;color:var(--muted);cursor:pointer;">
        <input id="chk-autoscroll" type="checkbox" checked style="vertical-align:middle;"> 自动滚动到底部
      </label>
    </div>
    <pre id="log-box" class="log">等待日志输出...</pre>
  </div>
</div>

<script>
const PHASE_MAP = {
  initializing: ['初始化与加载权重', 'pill'],
  surgery: ['架构手术与校准保真', 'pill'],
  compiling: ['首次编译 FP8 / Inductor 加速图', 'pill amber'],
  validating: ['固定验证集评估中', 'pill amber'],
  training: ['GPU 训练进行中', 'pill green'],
  saving: ['保存恢复检查点', 'pill'],
  completed: ['训练已完成', 'pill green'],
  interrupted: ['已平滑中断（可 --resume 续训）', 'pill amber'],
  failed: ['运行异常中止', 'pill red'],
};

const SOURCE_COLORS = ['#38bdf8', '#22c55e', '#f59e0b', '#a78bfa', '#f472b6', '#2dd4bf'];
const TRAIN_DEFS = [
  { key: 'total', label: 'Total', color: '#38bdf8', get: m => m.total ?? (m.losses ? m.losses.policy + 0.5*m.losses.q + m.losses.value : null) },
  { key: 'policy', label: 'Policy', color: '#22c55e', get: m => m.losses?.policy },
  { key: 'q', label: 'Q', color: '#f59e0b', get: m => m.losses?.q },
  { key: 'value', label: 'Value', color: '#a78bfa', get: m => m.losses?.value },
];
const SYS_DEFS = [
  { key: 'tps', label: 'pos/s', color: '#38bdf8', get: m => m.pos_per_sec },
  { key: 'grad', label: 'grad_norm', color: '#f472b6', get: m => m.grad_norm },
  { key: 'lr', label: 'LR×100', color: '#22c55e', get: m => m.lr_multiplier != null ? +(m.lr_multiplier * 100).toFixed(2) : null },
];

let paused = false;
let smoothOn = true;
let hiddenKeys = new Set();
let lastSnap = null;

const $ = id => document.getElementById(id);
const fmtNum = (v, d = 0) => (v == null || !isFinite(v)) ? '—' : Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
function fmtDur(sec) {
  if (sec == null || !isFinite(sec) || sec < 0) return '—';
  const s = Math.round(sec);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? `${h}h ${m}m` : (m > 0 ? `${m}m ${r}s` : `${r}s`);
}
function fmtBytes(b) {
  if (!b) return '—';
  if (b >= 1024**3) return (b / 1024**3).toFixed(2) + ' GiB';
  if (b >= 1024**2) return (b / 1024**2).toFixed(1) + ' MiB';
  return (b / 1024).toFixed(1) + ' KiB';
}
function fmtTime(ts) {
  if (!ts) return '—';
  return new Date(ts * 1000).toLocaleTimeString('zh-CN', { hour12: false });
}
function smoothArr(arr, w = 7) {
  return arr.map((v, i) => {
    if (v == null) return null;
    let sum = 0, cnt = 0;
    for (let j = Math.max(0, i - w + 1); j <= i; j++) {
      if (arr[j] != null) { sum += arr[j]; cnt++; }
    }
    return cnt ? sum / cnt : null;
  });
}

function renderLegend(el, seriesDefs) {
  el.innerHTML = '';
  for (const s of seriesDefs) {
    const item = document.createElement('span');
    item.className = 'leg-item' + (hiddenKeys.has(s.key) ? ' off' : '');
    item.innerHTML = `<i class="swatch" style="background:${s.color}"></i>${s.label}`;
    item.onclick = () => {
      if (hiddenKeys.has(s.key)) hiddenKeys.delete(s.key);
      else hiddenKeys.add(s.key);
      if (lastSnap) renderCharts(lastSnap);
    };
    el.appendChild(item);
  }
}

function drawChart(containerId, xs, seriesList, yFormatter = v => v.toFixed(3)) {
  const box = $(containerId);
  const svg = box.querySelector('svg');
  const tip = box.querySelector('.tip');
  const W = Math.max(320, box.clientWidth || 420);
  const H = 225;
  const pad = { l: 48, r: 14, t: 12, b: 24 };
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const active = seriesList.filter(s => !hiddenKeys.has(s.key) && s.values.some(v => v != null && isFinite(v)));
  if (!xs.length || !active.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="12">等待数据写入...</text>`;
    box.onmousemove = null; box.onmouseleave = null;
    return;
  }

  let minY = Infinity, maxY = -Infinity;
  for (const s of active) {
    for (const v of s.values) {
      if (v != null && isFinite(v)) { minY = Math.min(minY, v); maxY = Math.max(maxY, v); }
    }
  }
  if (minY === maxY) { minY -= 0.1; maxY += 0.1; }
  const marginY = (maxY - minY) * 0.08;
  minY -= marginY; maxY += marginY;

  const minX = xs[0], maxX = xs[xs.length - 1] === xs[0] ? xs[0] + 1 : xs[xs.length - 1];
  const sx = x => pad.l + ((x - minX) / (maxX - minX)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - minY) / (maxY - minY)) * (H - pad.t - pad.b);

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const gy = pad.t + (i / 4) * (H - pad.t - pad.b);
    const val = maxY - (i / 4) * (maxY - minY);
    html += `<line x1="${pad.l}" y1="${gy}" x2="${W - pad.r}" y2="${gy}" stroke="#1d2940" stroke-width="1"/>`;
    html += `<text x="${pad.l - 6}" y="${gy + 4}" text-anchor="end" fill="#7c90ad" font-size="10" font-family="monospace">${yFormatter(val)}</text>`;
  }
  for (let i = 0; i <= 3; i++) {
    const xVal = Math.round(minX + (i / 3) * (maxX - minX));
    const gx = pad.l + (i / 3) * (W - pad.l - pad.r);
    html += `<text x="${gx}" y="${H - 6}" text-anchor="middle" fill="#7c90ad" font-size="10" font-family="monospace">${xVal}</text>`;
  }

  for (const s of active) {
    let d = '';
    for (let i = 0; i < xs.length; i++) {
      const v = s.values[i];
      if (v == null || !isFinite(v)) continue;
      const cmd = d ? 'L' : 'M';
      d += `${cmd}${sx(xs[i]).toFixed(1)},${sy(v).toFixed(1)} `;
    }
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" stroke-dasharray="${s.dash || ''}"/>`;
    if (xs.length <= 25) {
      for (let i = 0; i < xs.length; i++) {
        const v = s.values[i];
        if (v == null || !isFinite(v)) continue;
        html += `<circle cx="${sx(xs[i]).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="2.8" fill="${s.color}"/>`;
      }
    }
  }
  html += `<line class="cross" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="#475569" stroke-dasharray="3,3" visibility="hidden"/>`;
  svg.innerHTML = html;

  const cross = svg.querySelector('.cross');
  box.onmousemove = ev => {
    const rect = box.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * W;
    let bestI = 0, bestDist = Infinity;
    for (let i = 0; i < xs.length; i++) {
      const d = Math.abs(sx(xs[i]) - mx);
      if (d < bestDist) { bestDist = d; bestI = i; }
    }
    const cx = sx(xs[bestI]);
    cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
    const lines = [`<b>step ${xs[bestI]}</b>`];
    for (const s of active) {
      const v = s.values[bestI];
      if (v != null && isFinite(v)) lines.push(`<span style="color:${s.color}">■</span> ${s.label}: ${yFormatter(v)}`);
    }
    tip.innerHTML = lines.join('<br>');
    tip.style.display = 'block';
    const leftPct = (cx / W) * rect.width;
    tip.style.left = (leftPct > rect.width * 0.62 ? leftPct - tip.offsetWidth - 12 : leftPct + 12) + 'px';
    tip.style.top = '10px';
  };
  box.onmouseleave = () => { cross.setAttribute('visibility', 'hidden'); tip.style.display = 'none'; };
}

function renderCharts(snap) {
  const ms = snap.metrics || [];
  const xs = ms.map(m => m.step);
  renderLegend($('leg-train'), TRAIN_DEFS);
  const trainSeries = TRAIN_DEFS.map(d => {
    const raw = ms.map(d.get);
    return { key: d.key, label: d.label, color: d.color, values: smoothOn && raw.length >= 6 ? smoothArr(raw, 7) : raw };
  });
  drawChart('chart-train', xs, trainSeries, v => v.toFixed(3));

  const vals = snap.validation || [];
  const vxs = vals.map(v => v.step);
  const mode = $('val-metric-sel').value;
  let valDefs = [], valSeries = [];
  if (mode === 'score') {
    valDefs = [
      { key: 'val_raw', label: '实时权重', color: '#38bdf8' },
      { key: 'val_ema', label: 'EMA 权重', color: '#22c55e' },
    ];
    valSeries = [
      { ...valDefs[0], values: vals.map(v => v.score) },
      { ...valDefs[1], values: vals.map(v => v.ema_score), dash: '5,3' },
    ];
  } else {
    const srcNames = Object.keys((snap.run?.sources) || (vals[vals.length - 1]?.sources) || {});
    valDefs = srcNames.map((n, i) => ({ key: 'vs_' + n, label: n, color: SOURCE_COLORS[i % SOURCE_COLORS.length] }));
    valSeries = srcNames.map((n, i) => ({
      ...valDefs[i],
      values: vals.map(v => {
        const val = v.sources?.[n]?.metrics?.[mode];
        return (mode === 'policy_top1' && val != null) ? val * 100 : val;
      }),
    }));
  }
  renderLegend($('leg-val'), valDefs);
  drawChart('chart-val', vxs, valSeries, v => mode === 'policy_top1' ? v.toFixed(1) + '%' : v.toFixed(3));

  renderLegend($('leg-sys'), SYS_DEFS);
  const sysSeries = SYS_DEFS.map(d => ({ key: d.key, label: d.label, color: d.color, values: ms.map(d.get) }));
  drawChart('chart-sys', xs, sysSeries, v => v >= 100 ? v.toFixed(0) : v.toFixed(2));
}

function render(snap) {
  lastSnap = snap;
  const st = snap.status || {}, run = snap.run || {}, ms = snap.metrics || [], vals = snap.validation || [];
  const lastM = ms[ms.length - 1] || {};
  const lastV = vals[vals.length - 1] || {};
  const firstV = vals[0] || {};
  const phase = st.phase || (snap.log_tail?.length ? 'initializing' : 'waiting');
  const [pLabel, pCls] = PHASE_MAP[phase] || [phase, 'pill'];

  $('phase-pill').textContent = pLabel;
  $('phase-pill').className = pCls;
  $('run-path').textContent = snap.run_dir || '';
  const dot = $('dot');
  if (phase === 'failed') dot.className = 'dot err';
  else if (phase === 'interrupted' || phase === 'compiling') dot.className = 'dot warn';
  else if (snap.pid_alive || phase === 'training' || phase === 'validating') dot.className = 'dot live';
  else dot.className = 'dot';

  const pid = st.pid;
  $('pid-pill').textContent = pid ? `PID ${pid} (${snap.pid_alive ? '运行中' : '已退出'})` : 'PID —';
  $('pid-pill').className = snap.pid_alive ? 'pill green' : 'pill';

  const errBox = $('err-banner');
  if (st.last_error && phase === 'failed') {
    errBox.style.display = 'block';
    errBox.textContent = `异常信息: ${st.last_error}`;
  } else {
    errBox.style.display = 'none';
  }

  const curStep = st.step ?? lastM.step ?? 0;
  const tgtSteps = st.target_steps ?? run.steps ?? 0;
  const pct = tgtSteps > 0 ? Math.min(100, (curStep / tgtSteps) * 100) : 0;
  $('prog-steps').textContent = `${fmtNum(curStep)} / ${fmtNum(tgtSteps)}`;
  $('prog-pct').textContent = `${pct.toFixed(1)}%`;
  $('prog-bar').style.width = `${pct.toFixed(2)}%`;
  const elapsed = st.started_at ? Math.max(0, (st.phase === 'completed' || st.phase === 'interrupted' ? (st.updated_at || snap.server_time) : snap.server_time) - st.started_at) : null;
  $('prog-elapsed').textContent = fmtDur(elapsed);
  $('prog-eta').textContent = fmtDur(st.eta_seconds);
  $('prog-pres').textContent = fmtNum(st.presentations ?? lastM.presentations ?? 0);

  $('k-step').textContent = `${fmtNum(curStep)} / ${fmtNum(tgtSteps)}`;
  $('k-batch').textContent = `有效批次 ${fmtNum(st.effective_batch ?? run.effective_batch)} (微批 ${st.microbatch ?? run.microbatch ?? '—'})`;

  const tps = st.pos_per_sec ?? lastM.pos_per_sec;
  $('k-tps').textContent = tps != null ? `${fmtNum(tps, 1)} pos/s` : '编译/预热中';
  $('k-tps-sub').textContent = `最近步 ${lastM.step_seconds != null ? lastM.step_seconds + 's' : '—'} · 数据等待 ${lastM.data_wait_seconds != null ? lastM.data_wait_seconds + 's' : '—'}`;

  const bestVal = st.best_val_score ?? lastV.score;
  const bestEma = st.best_ema_score ?? lastV.ema_score;
  const delta = (bestVal != null && firstV.score != null) ? bestVal - firstV.score : null;
  $('k-val').textContent = bestVal != null ? bestVal.toFixed(4) : '待评估';
  $('k-val-sub').textContent = `EMA: ${bestEma != null ? bestEma.toFixed(4) : '—'}${delta != null ? ` (${delta >= 0 ? '+' : ''}${delta.toFixed(4)} vs Step 0)` : ''}`;

  const g = snap.gpu;
  if (g) {
    $('k-gpu').textContent = `${g.util_pct != null ? g.util_pct.toFixed(0) + '%' : '—'} · ${(g.mem_used_mib/1024).toFixed(2)}/${(g.mem_total_mib/1024).toFixed(2)} GiB`;
    $('k-gpu-sub').textContent = `${g.temp_c != null ? g.temp_c.toFixed(1) + '°C' : '—'} · ${g.power_w != null ? g.power_w.toFixed(1) + 'W' : '—'} · ${g.clock_mhz != null ? g.clock_mhz.toFixed(0) + ' MHz' : '—'} · 峰值 ${lastM.peak_vram_gib ?? '—'}G`;
  } else {
    $('k-gpu').textContent = lastM.peak_vram_gib != null ? `峰值 ${lastM.peak_vram_gib} GiB` : '未检测到 nvidia-smi';
    $('k-gpu-sub').textContent = run.gpu || '—';
  }

  const pTotal = run.params_total ? (run.params_total / 1e6).toFixed(1) + 'M' : '—';
  $('k-cfg').textContent = `${(st.precision || run.precision || '—').toUpperCase()} · ${pTotal}`;
  $('k-cfg-sub').textContent = `FP8层 ${st.fp8_layers ?? run.fp8_layers ?? 0} · LR×${lastM.lr_multiplier ?? '—'} · grad ${lastM.grad_norm ?? '—'}`;

  renderCharts(snap);

  // Multi-source table
  const vSrc = lastV.sources || {};
  const rSrc = run.sources || {};
  const allSrcNames = Array.from(new Set([...Object.keys(rSrc), ...Object.keys(vSrc)]));
  $('val-step-tag').textContent = lastV.step != null ? `最近验证: Step ${lastV.step}` : '未完成首次验证';
  const sBody = $('sources-body');
  sBody.innerHTML = '';
  for (const name of allSrcNames) {
    const info = rSrc[name] || {};
    const ep = lastM.epochs?.[name];
    const maxEp = info.max_epochs;
    const epPct = (ep != null && maxEp) ? Math.min(100, (ep / maxEp) * 100) : 0;
    const vm = vSrc[name]?.metrics || {};
    const st3 = vSrc[name]?.value_mae_strata || {};
    const winMae = st3.winning?.mae != null ? st3.winning.mae.toFixed(3) : '—';
    const neuMae = st3.neutral?.mae != null ? st3.neutral.mae.toFixed(3) : '—';
    const losMae = st3.losing?.mae != null ? st3.losing.mae.toFixed(3) : '—';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><b>${name}</b></td>
      <td class="num">${fmtNum(info.rows)}</td>
      <td class="num">${info.weight != null ? (info.weight * 100).toFixed(1) + '%' : '—'}</td>
      <td><span class="mini-bar"><i style="width:${epPct.toFixed(1)}%"></i></span> <span style="font-family:var(--mono)">${ep != null ? ep.toFixed(3) : '0.000'}/${maxEp ?? '∞'}</span></td>
      <td class="num">${vm.policy_top1 != null ? (vm.policy_top1 * 100).toFixed(1) + '%' : '—'}</td>
      <td class="num">${vm.policy != null ? vm.policy.toFixed(4) : '—'}</td>
      <td class="num">${vm.q_mae != null ? vm.q_mae.toFixed(4) : '—'}</td>
      <td class="num">${vm.value_mae != null ? vm.value_mae.toFixed(4) : '—'} <span class="muted">(${winMae}/${neuMae}/${losMae})</span></td>
      <td class="num">${vm.q_regret != null ? vm.q_regret.toFixed(4) : '—'}</td>
    `;
    sBody.appendChild(tr);
  }

  // Surgery card
  if (snap.surgery) {
    $('surgery-card').style.display = 'block';
    const f = snap.surgery.heldout_calibration_fidelity || {};
    const nc = snap.surgery.new_config || {};
    $('surgery-params').textContent = `${(snap.surgery.params_before/1e6).toFixed(1)}M → ${(snap.surgery.params_after/1e6).toFixed(1)}M`;
    $('surgery-kv').innerHTML = `
      <div class="kv"><span>Policy KL</span><b>${f.policy_kl != null ? f.policy_kl.toFixed(4) : '—'}</b></div>
      <div class="kv"><span>Top-1 一致率</span><b>${f.top1_agree != null ? (f.top1_agree * 100).toFixed(1) + '%' : '—'}</b></div>
      <div class="kv"><span>Value MAE</span><b>${f.value_mae != null ? f.value_mae.toFixed(4) : '—'}</b></div>
      <div class="kv"><span>Q MAE</span><b>${f.q_mae != null ? f.q_mae.toFixed(4) : '—'}</b></div>
      <div class="kv"><span>FFN / Smolgen / RelBias</span><b>${nc.ffn_width || 3584} / ${nc.smolgen_channels || 0} / ${nc.use_rel_bias ? '开' : '关'}</b></div>
      <div class="kv"><span>丢弃层 / Dropout</span><b>${(snap.surgery.dropped_layers || []).join(',') || '无'} / ${nc.dropout ?? 0}</b></div>
    `;
  } else {
    $('surgery-card').style.display = 'none';
  }

  // Checkpoints
  const cBody = $('ckpt-body');
  cBody.innerHTML = '';
  for (const name of ['best.pt', 'best-ema.pt', 'last.pt']) {
    const c = snap.checkpoints?.[name] || {};
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><code style="font-family:var(--mono)">${name}</code></td><td class="num">${c.exists ? fmtBytes(c.bytes) : '未生成'}</td><td class="num">${c.exists ? fmtTime(c.modified_at) : '—'}</td>`;
    cBody.appendChild(tr);
  }

  // Log tail
  const logBox = $('log-box');
  const lines = snap.log_tail || [];
  logBox.textContent = lines.length ? lines.join('\n') : '等待日志输出...';
  if ($('chk-autoscroll').checked) logBox.scrollTop = logBox.scrollHeight;

  const updAge = st.updated_at ? Math.max(0, Math.round(snap.server_time - st.updated_at)) : null;
  $('sync-age').textContent = paused ? '已暂停刷新' : `状态 ${updAge != null ? updAge + 's 前' : '初始化'} · 共 ${snap.metrics_count || 0} 条曲线点`;
}

async function poll() {
  try {
    const r = await fetch('/api/snapshot', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const snap = await r.json();
    render(snap);
  } catch (e) {
    $('sync-age').textContent = '连接重试中: ' + e.message;
  }
}

$('btn-pause').onclick = () => {
  paused = !paused;
  $('btn-pause').textContent = paused ? '恢复自动刷新' : '暂停自动刷新';
  if (!paused) poll();
};
$('btn-refresh').onclick = poll;
$('btn-smooth').onclick = () => {
  smoothOn = !smoothOn;
  $('btn-smooth').textContent = '平滑: ' + (smoothOn ? '开' : '关');
  if (lastSnap) renderCharts(lastSnap);
};
$('val-metric-sel').onchange = () => { if (lastSnap) renderCharts(lastSnap); };
window.addEventListener('resize', () => { if (lastSnap) renderCharts(lastSnap); });

poll();
setInterval(() => { if (!paused) poll(); }, 3000);
</script>
</body>
</html>
"""


def make_handler(run_dir: Path):
    run_dir = Path(run_dir)

    class _DashboardHandler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, status: int = 200):
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                return self._send(DASHBOARD_HTML.encode('utf-8'), 'text/html; charset=utf-8')
            if path == '/api/snapshot':
                payload = json.dumps(build_snapshot(run_dir)).encode('utf-8')
                return self._send(payload, 'application/json; charset=utf-8')
            if path == '/api/health':
                payload = json.dumps(dict(ok=True, run_dir=str(run_dir))).encode('utf-8')
                return self._send(payload, 'application/json; charset=utf-8')
            return self._send(b'Not Found', 'text/plain; charset=utf-8', status=404)

        def log_message(self, format, *args):
            return  # Keep terminal clean for training output.

    return _DashboardHandler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_dashboard_server(
    run_dir: Path,
    host: str = '127.0.0.1',
    port: int = 18770,
    max_port_tries: int = 20,
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    """Start local HTTP dashboard in a background daemon thread with port fallback."""
    handler_cls = make_handler(run_dir)
    last_err: Exception | None = None
    for offset in range(max_port_tries):
        candidate = port + offset
        try:
            server = _ReusableThreadingHTTPServer((host, candidate), handler_cls)
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs=dict(poll_interval=0.25),
                name=f'neurochess-dashboard-{candidate}',
                daemon=True,
            )
            thread.start()
            return server, thread, candidate
        except OSError as exc:
            last_err = exc
            continue
    raise OSError(f'Could not bind dashboard server on {host}:{port}..{port + max_port_tries - 1}: {last_err}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path, help='Training output directory containing status.json/metrics.jsonl')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=18770)
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    server, _thread, bound_port = start_dashboard_server(args.run, host=args.host, port=args.port)
    print(f'NeuroChess local dashboard listening on http://{args.host}:{bound_port} (watching {args.run})', flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print('\nStopping dashboard server...', flush=True)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
