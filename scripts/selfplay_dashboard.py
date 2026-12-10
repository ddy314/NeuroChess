#!/usr/bin/env python3
"""Zero-dependency live web dashboard for NeuroChess self-play & joint loop runs."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlparse

from scripts.local_dashboard import (
    _ReusableThreadingHTTPServer,
    _downsample_series,
    _is_pid_alive,
    _read_json_safe,
    _read_jsonl_safe,
    _read_log_tail,
    query_gpu_telemetry,
)

_RE_SELFPLAY_PROG = re.compile(
    r'\[selfplay\]\s+games=(\d+)/(\d+)\s*\|\s*pos=(\d+)\s*\(([0-9.]+)\s*pos/s\)\s*'
    r'\|\s*sims=(\d+)\s*\(([0-9.]+)\s*sims/s\)\s*\|\s*W/D/L=(\d+)/(\d+)/(\d+)\s*\|\s*resigns=(\d+)'
)
_RE_SELFPLAY_DONE = re.compile(
    r'\[selfplay\]\s+DONE\s+games=(\d+)\s+pos=(\d+)\s+elapsed=([0-9.]+)s\s*\(([0-9.]+)\s*pos/s,\s*([0-9.]+)\s*sims/s\)'
)
_RE_RELABEL_PROG = re.compile(
    r'\[relabel_joint\]\s+written=(\d+)\s+dup=(\d+)\s+rate=([0-9.]+)\s*pos/s\s*'
    r'sf_override=([0-9.]+)%\s*full_action=([0-9.]+)%'
)
_RE_RELABEL_DONE = re.compile(
    r'\[relabel_joint\]\s+DONE\s+written=(\d+).*?in\s+([0-9.]+)s\s*\(([0-9.]+)\s*pos/s\)\s*'
    r'\|\s*sf_override=([0-9.]+)%\s*\|\s*full_action=([0-9.]+)%'
)
_RE_ROUND_HEADER = re.compile(r'===\s*Round\s+(\d+)/(\d+):\s*(.+?)\s*===')
_RAW_LINE_COUNT_CACHE: dict[Path, tuple[int, int, int]] = {}


def _count_file_lines_cached(path: Path) -> int | None:
    """Count newline-delimited records with (mtime_ns, size) caching."""
    try:
        st = path.stat()
    except OSError:
        return None
    cached = _RAW_LINE_COUNT_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    count = 0
    last_byte = b''
    try:
        with path.open('rb') as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                count += chunk.count(b'\n')
                last_byte = chunk[-1:]
    except OSError:
        return None
    if st.st_size > 0 and last_byte != b'\n':
        count += 1
    if len(_RAW_LINE_COUNT_CACHE) >= 16:
        _RAW_LINE_COUNT_CACHE.clear()
    _RAW_LINE_COUNT_CACHE[path] = (st.st_mtime_ns, st.st_size, count)
    return count


def parse_selfplay_log(lines: list[str]) -> dict:
    """Extract live self-play and relabel telemetry from ``loop.log`` tail lines."""
    sp_series: list[dict] = []
    sp_latest: dict | None = None
    relabel_latest: dict | None = None
    active_round: int | None = None
    total_rounds: int | None = None
    active_stage_label: str | None = None

    for line in lines:
        m_hdr = _RE_ROUND_HEADER.search(line)
        if m_hdr:
            active_round = int(m_hdr.group(1))
            total_rounds = int(m_hdr.group(2))
            active_stage_label = m_hdr.group(3)
            # Reset per-round self-play series when a new Stage 1 starts.
            if 'Self-Play' in active_stage_label:
                sp_series = []
                sp_latest = None
            elif 'Relabel' in active_stage_label:
                relabel_latest = None
            continue

        m_sp = _RE_SELFPLAY_PROG.search(line)
        if m_sp:
            pt = dict(
                games=int(m_sp.group(1)),
                total_games=int(m_sp.group(2)),
                positions=int(m_sp.group(3)),
                pos_per_sec=float(m_sp.group(4)),
                sims=int(m_sp.group(5)),
                sims_per_sec=float(m_sp.group(6)),
                wins_w=int(m_sp.group(7)),
                draws=int(m_sp.group(8)),
                wins_b=int(m_sp.group(9)),
                resigns=int(m_sp.group(10)),
                done=False,
            )
            sp_series.append(pt)
            sp_latest = pt
            continue

        m_sp_done = _RE_SELFPLAY_DONE.search(line)
        if m_sp_done:
            prev = sp_latest or {}
            sp_latest = {
                **prev,
                'games': int(m_sp_done.group(1)),
                'total_games': prev.get('total_games', int(m_sp_done.group(1))),
                'positions': int(m_sp_done.group(2)),
                'elapsed_sec': float(m_sp_done.group(3)),
                'pos_per_sec': float(m_sp_done.group(4)),
                'sims_per_sec': float(m_sp_done.group(5)),
                'done': True,
            }
            continue

        m_rel = _RE_RELABEL_PROG.search(line)
        if m_rel:
            relabel_latest = dict(
                written=int(m_rel.group(1)),
                dup=int(m_rel.group(2)),
                pos_per_sec=float(m_rel.group(3)),
                sf_override_pct=float(m_rel.group(4)),
                full_action_pct=float(m_rel.group(5)),
                done=False,
            )
            continue

        m_rel_done = _RE_RELABEL_DONE.search(line)
        if m_rel_done:
            prev = relabel_latest or {}
            relabel_latest = {
                **prev,
                'written': int(m_rel_done.group(1)),
                'elapsed_sec': float(m_rel_done.group(2)),
                'pos_per_sec': float(m_rel_done.group(3)),
                'sf_override_pct': float(m_rel_done.group(4)),
                'full_action_pct': float(m_rel_done.group(5)),
                'done': True,
            }

    return dict(
        active_round=active_round,
        total_rounds=total_rounds,
        active_stage_label=active_stage_label,
        selfplay_latest=sp_latest,
        selfplay_series=_downsample_series(sp_series, max_points=600),
        relabel_latest=relabel_latest,
    )


def _find_latest_raw_jsonl(raw_dir: Path) -> Path | None:
    if not raw_dir.exists():
        return None
    candidates = [
        p for p in raw_dir.iterdir()
        if p.is_file() and (p.name.endswith('.jsonl') or p.name.endswith('.jsonl.tmp'))
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _read_recent_selfplay_tail(raw_dir: Path, max_bytes: int = 196608, max_games: int = 8) -> dict:
    """Read tail of the latest raw JSONL to extract recent games and latest position."""
    target = _find_latest_raw_jsonl(raw_dir)
    if target is None:
        return dict(file=None, file_bytes=0, recent_games=[], latest_pos=None)
    try:
        st = target.stat()
        size = int(st.st_size)
        read_bytes = min(size, max_bytes)
        with target.open('rb') as f:
            if size > read_bytes:
                f.seek(size - read_bytes)
            chunk = f.read().decode('utf-8', errors='replace')
    except Exception:
        return dict(file=target.name, file_bytes=0, recent_games=[], latest_pos=None)

    lines = chunk.splitlines()
    if size > read_bytes and lines:
        lines = lines[1:]

    records: list[dict] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and 'pos_fen' in obj:
                records.append(obj)
        except json.JSONDecodeError:
            continue

    if not records:
        return dict(file=target.name, file_bytes=size, recent_games=[], latest_pos=None)

    # Group consecutive positions belonging to the same game.
    # A new game starts whenever move count does not increment by 1 or initial fen changes.
    games: list[dict] = []
    cur: list[dict] = []
    for rec in records:
        if not cur:
            cur = [rec]
            continue
        prev = cur[-1]
        prev_moves = prev.get('moves', [])
        rec_moves = rec.get('moves', [])
        same_game = (
            rec.get('fen') == prev.get('fen')
            and len(rec_moves) > len(prev_moves)
            and rec_moves[:len(prev_moves)] == prev_moves
        )
        if same_game:
            cur.append(rec)
        else:
            games.append(_summarize_game(cur))
            cur = [rec]
    if cur:
        games.append(_summarize_game(cur))

    latest = records[-1]
    top_policy = sorted(latest.get('policy', []), key=lambda x: x[1], reverse=True)[:5]
    latest_pos = dict(
        pos_fen=latest.get('pos_fen'),
        plies=len(latest.get('moves', [])),
        last_move=(latest.get('moves') or [None])[-1],
        root_v=latest.get('root_v'),
        game_z=latest.get('game_z'),
        sims=latest.get('sims'),
        mode=latest.get('mode'),
        full=latest.get('full'),
        top_policy=top_policy,
    )
    return dict(
        file=target.name,
        file_bytes=size,
        recent_games=games[-max_games:][::-1],
        latest_pos=latest_pos,
    )


def _summarize_game(recs: list[dict]) -> dict:
    last = recs[-1]
    moves = last.get('moves', [])
    # Determine White-perspective result from last record's stm & game_z.
    pos_fen = last.get('pos_fen', '')
    parts = pos_fen.split(' ')
    stm = parts[1] if len(parts) > 1 else 'w'
    gz = float(last.get('game_z', 0.0))
    white_z = gz if stm == 'w' else -gz
    if white_z > 0.5:
        result = '1-0'
    elif white_z < -0.5:
        result = '0-1'
    else:
        result = '1/2-1/2'

    avg_sims = sum(int(r.get('sims', 0)) for r in recs) / max(1, len(recs))
    full_count = sum(1 for r in recs if r.get('full'))
    return dict(
        plies=len(moves) + 1,
        positions_recorded=len(recs),
        result=result,
        last_move=moves[-1] if moves else None,
        final_root_v=last.get('root_v'),
        avg_sims=round(avg_sims, 1),
        full_pct=round(100.0 * full_count / max(1, len(recs)), 1),
        pos_fen=pos_fen,
        mode=last.get('mode'),
    )


def build_selfplay_snapshot(work_dir: Path, include_gpu: bool = True) -> dict:
    """Assemble live self-play & joint-loop snapshot from ``work_dir``."""
    work_dir = Path(work_dir)
    state = _read_json_safe(work_dir / 'loop_state.json') or {}
    log_lines = _read_log_tail(work_dir / 'loop.log', max_lines=1000, max_bytes=262144)
    parsed = parse_selfplay_log(log_lines)

    current_round = state.get('current_round') or parsed.get('active_round')
    train_status = None
    train_metrics: list[dict] = []
    current_raw_lines: int | None = None
    if current_round is not None:
        rdir = work_dir / 'train' / f'round_{int(current_round):03d}'
        if rdir.exists():
            train_status = _read_json_safe(rdir / 'status.json')
            train_metrics = _downsample_series(_read_jsonl_safe(rdir / 'metrics.jsonl'), max_points=400)
        raw_base = work_dir / 'raw' / f'round_{int(current_round):03d}.jsonl'
        raw_target = raw_base if raw_base.exists() else raw_base.with_suffix('.jsonl.tmp')
        if raw_target.exists():
            current_raw_lines = _count_file_lines_cached(raw_target)

    sp_manifest = _read_json_safe(work_dir / 'dataset' / 'selfplay_joint' / 'manifest.json')
    raw_tail = _read_recent_selfplay_tail(work_dir / 'raw')

    pid = state.get('pid')
    return dict(
        work_dir=str(work_dir),
        server_time=time.time(),
        pid_alive=_is_pid_alive(pid),
        state=state,
        parsed=parsed,
        train_status=train_status,
        train_metrics=train_metrics,
        current_raw_lines=current_raw_lines,
        selfplay_manifest=sp_manifest,
        raw_tail=raw_tail,
        gpu=query_gpu_telemetry() if include_gpu else None,
        log_tail=log_lines[-100:],
    )


SELFPLAY_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroChess · 自博弈与联合迭代监控</title>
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
    margin: 0; background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 14px; line-height: 1.45;
  }
  .wrap { max-width: 1480px; margin: 0 auto; padding: 16px 20px 32px; }
  .topbar {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px;
    margin-bottom: 14px;
  }
  .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .brand h1 { margin: 0; font-size: 18px; font-weight: 700; }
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
  .pill.purple { color: #ddd6fe; background: rgba(167,139,250,0.14); border-color: rgba(167,139,250,0.38); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button {
    background: var(--card-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px;
  }
  .progress-wrap { margin-bottom: 14px; }
  .progress-meta {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    font-size: 12px; color: var(--muted); margin-bottom: 8px;
  }
  .progress-meta b { color: var(--text); font-family: var(--mono); }
  .bar-bg { height: 10px; background: #0c1424; border-radius: 999px; overflow: hidden; border: 1px solid #1e2c46; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #0ea5e9, #22c55e); transition: width 0.35s ease; }

  .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(180px, 1fr)); gap: 12px; margin-bottom: 14px; }
  @media (max-width: 1180px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 640px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi-title { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .kpi-val { font-size: 22px; font-weight: 700; font-family: var(--mono); letter-spacing: -0.4px; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 5px; font-family: var(--mono); }

  .two-col { display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; margin-bottom: 14px; }
  .three-col { display: grid; grid-template-columns: 1.2fr 1.2fr 0.9fr; gap: 12px; margin-bottom: 14px; }
  @media (max-width: 1120px) { .two-col, .three-col { grid-template-columns: 1fr; } }

  .panel-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }
  .panel-head h2 { margin: 0; font-size: 14px; font-weight: 600; }
  .svg-box { position: relative; width: 100%; height: 220px; }
  .svg-box svg { width: 100%; height: 100%; display: block; }

  .board-wrap { display: flex; gap: 14px; align-items: flex-start; flex-wrap: wrap; }
  .board {
    display: grid; grid-template-columns: repeat(8, 28px); grid-template-rows: repeat(8, 28px);
    border: 2px solid #2b3f63; border-radius: 6px; overflow: hidden; flex-shrink: 0;
  }
  .sq {
    width: 28px; height: 28px; display: flex; align-items: center; justify-content: center;
    font-size: 19px; line-height: 1; user-select: none;
  }
  .sq.light { background: #cbd5e1; color: #0f172a; }
  .sq.dark { background: #475569; color: #f8fafc; }
  .sq.wpiece { color: #ffffff; text-shadow: 0 1px 2px rgba(0,0,0,0.85); }
  .sq.bpiece { color: #0f172a; text-shadow: 0 0 1px rgba(255,255,255,0.4); }

  .table-scroll { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #1d2940; white-space: nowrap; }
  th { color: var(--muted); font-weight: 600; }
  td.num, th.num { font-family: var(--mono); text-align: right; }
  pre.log {
    margin: 0; background: #080c15; border: 1px solid #1e2a42; border-radius: 8px; padding: 10px 12px;
    font-family: var(--mono); font-size: 11.5px; line-height: 1.45; max-height: 270px; overflow-y: auto;
    color: #cbd5e1; white-space: pre-wrap; word-break: break-all;
  }
  .muted { color: var(--muted); }
  .badge {
    display: inline-block; padding: 1px 7px; border-radius: 6px; font-size: 11px; font-family: var(--mono);
    background: #1c2942; color: var(--accent);
  }
  .badge.ok { background: rgba(34,197,94,0.15); color: #86efac; }
  .badge.run { background: rgba(245,158,11,0.15); color: #fcd34d; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <span id="dot" class="dot"></span>
      <h1>NeuroChess · 自博弈监控</h1>
      <span id="round-pill" class="pill">Round —</span>
      <span id="stage-pill" class="pill purple">等待中</span>
      <span id="pid-pill" class="pill">PID —</span>
      <span id="work-path" class="muted" style="font-family:var(--mono);font-size:12px;"></span>
    </div>
    <div class="controls">
      <span id="sync-age" class="muted" style="font-family:var(--mono);font-size:12px;">等待同步</span>
      <button id="btn-pause">暂停自动刷新</button>
      <button id="btn-refresh">立即刷新</button>
    </div>
  </div>

  <div class="card progress-wrap">
    <div class="progress-meta">
      <span id="prog-left">自博弈进度: <b>—</b></span>
      <span id="prog-right">模式: <b>—</b></span>
    </div>
    <div class="bar-bg"><div id="prog-bar" class="bar-fill"></div></div>
  </div>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-title">Self-Play 吞吐</div>
      <div id="kpi-sps" class="kpi-val">—</div>
      <div id="kpi-sps-sub" class="kpi-sub">sims/s · pos/s</div>
    </div>
    <div class="card">
      <div class="kpi-title">对局胜负 (W / D / L)</div>
      <div id="kpi-wdl" class="kpi-val">—</div>
      <div id="kpi-wdl-sub" class="kpi-sub">resigns · positions</div>
    </div>
    <div class="card">
      <div class="kpi-title">Relabel (BT4 + SF)</div>
      <div id="kpi-rel" class="kpi-val">—</div>
      <div id="kpi-rel-sub" class="kpi-sub">sf_override · full_action</div>
    </div>
    <div class="card">
      <div class="kpi-title">当前轮训练</div>
      <div id="kpi-trn" class="kpi-val">—</div>
      <div id="kpi-trn-sub" class="kpi-sub">step · loss · samples/s</div>
    </div>
    <div class="card">
      <div class="kpi-title">GPU 实时状态</div>
      <div id="kpi-gpu" class="kpi-val">—</div>
      <div id="kpi-gpu-sub" class="kpi-sub">VRAM · 温度 · 功耗</div>
    </div>
  </div>

  <div class="three-col">
    <div class="card">
      <div class="panel-head">
        <h2>Self-Play 速度曲线 (sims/s &amp; pos/s)</h2>
        <span id="sp-pts" class="muted" style="font-size:11px;font-family:var(--mono);">0 点</span>
      </div>
      <div class="svg-box"><svg id="svg-sp"></svg></div>
    </div>
    <div class="card">
      <div class="panel-head">
        <h2>当前轮训练 Loss</h2>
        <span id="trn-pts" class="muted" style="font-size:11px;font-family:var(--mono);">—</span>
      </div>
      <div class="svg-box"><svg id="svg-trn"></svg></div>
    </div>
    <div class="card">
      <div class="panel-head">
        <h2>最新采样局面</h2>
        <span id="pos-meta" class="muted" style="font-size:11px;font-family:var(--mono);">—</span>
      </div>
      <div class="board-wrap">
        <div id="board" class="board"></div>
        <div id="pos-info" style="font-size:12px;font-family:var(--mono);min-width:140px;flex:1;"></div>
      </div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="panel-head">
        <h2>轮次流水线状态</h2>
        <span id="cum-counts" class="muted" style="font-size:11px;font-family:var(--mono);"></span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Round</th>
              <th>Self-Play</th>
              <th>Relabel</th>
              <th>Train</th>
              <th>Export</th>
              <th class="num">Written</th>
              <th class="num">SF Override</th>
              <th class="num">Full Action</th>
            </tr>
          </thead>
          <tbody id="rounds-body"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="panel-head">
        <h2>最近完成对局 (Raw Tail)</h2>
        <span id="raw-file" class="muted" style="font-size:11px;font-family:var(--mono);">—</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>结果</th>
              <th class="num">步数</th>
              <th class="num">均Sims</th>
              <th class="num">Full%</th>
              <th class="num">Root V</th>
              <th>末步</th>
            </tr>
          </thead>
          <tbody id="games-body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="panel-head">
      <h2>联合循环日志 (loop.log)</h2>
      <label style="font-size:12px;color:var(--muted);cursor:pointer;">
        <input id="chk-autoscroll" type="checkbox" checked> 自动滚动到底部
      </label>
    </div>
    <pre id="log-box" class="log">等待日志输出...</pre>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let paused = false;

const PIECE_UNICODE = {
  P: '♙', N: '♘', B: '♗', R: '♖', Q: '♕', K: '♔',
  p: '♟', n: '♞', b: '♝', r: '♜', q: '♛', k: '♚'
};

function fmtNum(v, d = 1) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(d);
}
function fmtInt(v) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  return Math.round(Number(v)).toLocaleString('en-US');
}

function renderBoard(fen) {
  const el = $('board');
  el.innerHTML = '';
  const placement = (fen || '8/8/8/8/8/8/8/8').split(' ')[0];
  const ranks = placement.split('/');
  for (let r = 0; r < 8; r++) {
    const row = ranks[r] || '8';
    let file = 0;
    for (const ch of row) {
      if (ch >= '1' && ch <= '8') {
        const empty = Number(ch);
        for (let k = 0; k < empty && file < 8; k++, file++) {
          const sq = document.createElement('div');
          sq.className = 'sq ' + ((r + file) % 2 === 0 ? 'light' : 'dark');
          el.appendChild(sq);
        }
      } else if (file < 8) {
        const sq = document.createElement('div');
        const isW = ch === ch.toUpperCase();
        sq.className = 'sq ' + ((r + file) % 2 === 0 ? 'light' : 'dark') + (isW ? ' wpiece' : ' bpiece');
        sq.textContent = PIECE_UNICODE[ch] || '';
        el.appendChild(sq);
        file++;
      }
    }
  }
}

function renderLineChart(svgId, seriesList, xKey, emptyText) {
  const svg = $(svgId);
  const W = Math.max(300, svg.clientWidth || 420);
  const H = 220;
  const pad = { l: 46, r: 14, t: 14, b: 24 };
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const valid = seriesList.filter(s => s.points.length > 0);
  if (!valid.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="12">${emptyText}</text>`;
    return;
  }
  let xs = [];
  let ys = [];
  valid.forEach(s => s.points.forEach(p => { xs.push(p[xKey]); ys.push(p[s.key]); }));
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || (xMin + 1);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  if (yMax <= yMin) { yMax = yMin + 1; yMin = Math.max(0, yMin - 1); }
  const yPad = (yMax - yMin) * 0.1;
  yMin = Math.max(0, yMin - yPad);
  yMax = yMax + yPad;

  const sx = x => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - pad.t - pad.b);

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const val = yMin + (yMax - yMin) * (i / 4);
    const y = sy(val);
    html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1d2940" stroke-width="1"/>`;
    html += `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="monospace">${val >= 100 ? Math.round(val) : val.toFixed(2)}</text>`;
  }
  valid.forEach(s => {
    const d = s.points.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p[xKey]).toFixed(1)},${sy(p[s.key]).toFixed(1)}`).join(' ');
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2"/>`;
  });
  svg.innerHTML = html;
}

function render(snap) {
  const st = snap.state || {};
  const parsed = snap.parsed || {};
  const cfg = st.config || {};
  $('work-path').textContent = snap.work_dir || '';

  const stage = st.current_stage || (parsed.active_stage_label || 'idle');
  const curRound = st.current_round || parsed.active_round || '—';
  const totRounds = st.total_rounds || parsed.total_rounds || '—';
  $('round-pill').textContent = `Round ${curRound} / ${totRounds}`;
  $('stage-pill').textContent = stage;
  $('pid-pill').textContent = st.pid ? `PID ${st.pid}${snap.pid_alive ? ' (运行中)' : ' (已退出)'}` : 'PID —';
  $('dot').className = 'dot ' + (snap.pid_alive ? 'live' : (stage === 'done' ? 'warn' : 'err'));

  const sp = parsed.selfplay_latest;
  if (sp) {
    $('kpi-sps').textContent = `${fmtInt(sp.sims_per_sec)} sims/s`;
    $('kpi-sps-sub').textContent = `${fmtNum(sp.pos_per_sec, 1)} pos/s · ${fmtInt(sp.sims)} sims`;
    if (sp.wins_w != null) {
      $('kpi-wdl').textContent = `${sp.wins_w} / ${sp.draws} / ${sp.wins_b}`;
      $('kpi-wdl-sub').textContent = `resigns ${sp.resigns} · ${fmtInt(sp.positions)} pos`;
    }
  } else {
    $('kpi-sps').textContent = '—';
    $('kpi-sps-sub').textContent = 'pos/s · fast+full MCTS';
    $('kpi-wdl').textContent = '—';
    $('kpi-wdl-sub').textContent = 'resigns · avg plies';
  }

  const rel = parsed.relabel_latest;
  if (rel) {
    $('kpi-rel').textContent = `${fmtInt(rel.written)} pos`;
    $('kpi-rel-sub').textContent = `${fmtNum(rel.pos_per_sec, 1)} pos/s · SF ${fmtNum(rel.sf_override_pct, 1)}% · FA ${fmtNum(rel.full_action_pct, 1)}%`;
  } else {
    $('kpi-rel').textContent = '—';
    $('kpi-rel-sub').textContent = '等待 Relabel 数据';
  }

  const ts = snap.train_status;
  const trnMetrics = (snap.train_metrics || [])
    .map(m => ({ ...m, loss: m.total ?? m.loss }))
    .filter(m => m.loss != null);
  const totalSteps = ts ? (ts.target_steps ?? ts.total_steps ?? cfg.train_steps) : cfg.train_steps;
  const posPerSec = ts ? (ts.pos_per_sec ?? ts.samples_per_sec) : null;
  if (ts && ts.step != null) {
    const latestMetric = trnMetrics.length ? trnMetrics[trnMetrics.length - 1] : null;
    const curLoss = ts.loss ?? (latestMetric ? latestMetric.loss : null);
    $('kpi-trn').textContent = `${ts.step} / ${totalSteps ?? '—'}`;
    $('kpi-trn-sub').textContent = `loss ${fmtNum(curLoss, 3)} · ${fmtInt(posPerSec)} pos/s`;
  } else {
    $('kpi-trn').textContent = '—';
    $('kpi-trn-sub').textContent = '未在训练阶段';
  }

  if (stage === 'relabel') {
    if (rel) {
      const rawTotal = snap.current_raw_lines;
      const doneN = (rel.written || 0) + (rel.dup || 0);
      const pct = rawTotal ? Math.min(100, Math.max(0, (doneN / Math.max(1, rawTotal)) * 100)) : 0;
      $('prog-bar').style.width = (rawTotal ? pct : (rel.done ? 100 : 15)).toFixed(1) + '%';
      $('prog-left').innerHTML =
        `Relabel 标注: <b>${fmtInt(rel.written)}</b>` +
        `${rawTotal ? ' / ' + fmtInt(rawTotal) + ' (' + pct.toFixed(1) + '%)' : ''}` +
        ` · ${fmtNum(rel.pos_per_sec, 1)} pos/s · dup ${fmtInt(rel.dup || 0)}`;
    } else {
      $('prog-bar').style.width = '0%';
      $('prog-left').innerHTML = 'Relabel 标注: 启动 Lc0 BT4 + Stockfish 池...';
    }
  } else if (stage === 'train') {
    if (ts && ts.step != null) {
      const denom = Math.max(1, Number(totalSteps || 1));
      const pct = Math.min(100, Math.max(0, (ts.step / denom) * 100));
      $('prog-bar').style.width = pct.toFixed(1) + '%';
      $('prog-left').innerHTML = `训练进度: <b>${ts.step} / ${totalSteps ?? '—'}</b> (${pct.toFixed(1)}%) · ${fmtInt(posPerSec)} pos/s`;
    } else {
      $('prog-bar').style.width = '0%';
      $('prog-left').innerHTML = '训练阶段: 初始化模型与编译中...';
    }
  } else if (stage === 'export') {
    $('prog-bar').style.width = '100%';
    $('prog-left').innerHTML = 'Export 阶段: 正在构建 TensorRT INT8 引擎...';
  } else if (stage === 'gate') {
    $('prog-bar').style.width = '100%';
    $('prog-left').innerHTML = 'Elo Gate 阶段: 正在与基线对弈验证...';
  } else if (stage === 'done') {
    $('prog-bar').style.width = '100%';
    $('prog-left').innerHTML = `全部 <b>${totRounds}</b> 轮已完成`;
  } else if (sp) {
    const g = sp.games || 0, tg = sp.total_games || cfg.games_per_round || g || 1;
    const pct = Math.min(100, Math.max(0, (g / Math.max(1, tg)) * 100));
    $('prog-bar').style.width = pct.toFixed(1) + '%';
    $('prog-left').innerHTML = `Self-Play 对局: <b>${g} / ${tg}</b> (${pct.toFixed(1)}%) · 局面数 <b>${fmtInt(sp.positions)}</b>`;
  } else {
    $('prog-bar').style.width = '0%';
    $('prog-left').innerHTML = `Self-Play 对局: 0 / ${cfg.games_per_round || '—'} (等待首批对局完成...)`;
  }
  $('prog-right').innerHTML = `模式: <b>${cfg.mode || '—'}</b> · 并发 <b>${cfg.concurrency || '—'}</b> · Batch <b>${cfg.batch || '—'}</b>`;

  const gpu = snap.gpu;
  if (gpu) {
    $('kpi-gpu').textContent = `${fmtInt(gpu.util_pct)}% · ${fmtInt(gpu.temp_c)}°C`;
    $('kpi-gpu-sub').textContent = `${fmtInt(gpu.mem_used_mib)}/${fmtInt(gpu.mem_total_mib)} MiB · ${fmtNum(gpu.power_w, 0)}W`;
  } else {
    $('kpi-gpu').textContent = '—';
  }

  const spSeries = parsed.selfplay_series || [];
  $('sp-pts').textContent = `${spSeries.length} 点`;
  renderLineChart('svg-sp', [
    { key: 'sims_per_sec', color: '#38bdf8', points: spSeries },
  ], 'games', '等待 Self-Play 进度...');

  $('trn-pts').textContent = `${trnMetrics.length} 点`;
  renderLineChart('svg-trn', [
    { key: 'loss', color: '#22c55e', points: trnMetrics },
  ], 'step', '等待训练 Loss...');

  const rt = snap.raw_tail || {};
  $('raw-file').textContent = rt.file ? `${rt.file} (${fmtNum((rt.file_bytes || 0) / 1048576, 1)} MB)` : '无 Raw 文件';
  if (rt.latest_pos) {
    const lp = rt.latest_pos;
    renderBoard(lp.pos_fen);
    $('pos-meta').textContent = `ply ${lp.plies} · ${lp.sims} sims · ${lp.full ? 'FULL' : 'FAST'}`;
    const topPol = (lp.top_policy || []).map(x => `${x[0]}:${(x[1]*100).toFixed(0)}%`).join(' ');
    $('pos-info').innerHTML =
      `<div>末步: <b>${lp.last_move || '—'}</b></div>` +
      `<div>Root V: <b>${fmtNum(lp.root_v, 3)}</b></div>` +
      `<div>Game Z: <b>${fmtNum(lp.game_z, 1)}</b></div>` +
      `<div style="margin-top:6px;color:var(--muted);">Top Policy:</div>` +
      `<div style="word-break:break-word;">${topPol || '—'}</div>`;
  } else {
    renderBoard(null);
    $('pos-info').textContent = '等待对局落盘...';
  }

  const games = rt.recent_games || [];
  $('games-body').innerHTML = games.length ? games.map(g => `
    <tr>
      <td><b>${g.result}</b></td>
      <td class="num">${g.plies}</td>
      <td class="num">${fmtNum(g.avg_sims, 0)}</td>
      <td class="num">${fmtNum(g.full_pct, 0)}%</td>
      <td class="num">${fmtNum(g.final_root_v, 2)}</td>
      <td style="font-family:var(--mono);">${g.last_move || '—'}</td>
    </tr>`).join('') : '<tr><td colspan="6" class="muted">暂无完成对局</td></tr>';

  const rounds = st.rounds || {};
  const rKeys = Object.keys(rounds).sort((a, b) => Number(a) - Number(b));
  $('rounds-body').innerHTML = rKeys.length ? rKeys.map(k => {
    const r = rounds[k] || {};
    const rs = r.relabel_stats || {};
    const b = (done, active) => done ? '<span class="badge ok">完成</span>' : (active ? '<span class="badge run">进行中</span>' : '<span class="badge">待运行</span>');
    const isCur = Number(k) === Number(curRound);
    return `<tr>
      <td><b>R${k}</b></td>
      <td>${b(r.selfplay_done, isCur && stage === 'selfplay')}</td>
      <td>${b(r.relabel_done, isCur && stage === 'relabel')}</td>
      <td>${b(r.train_done, isCur && stage === 'train')}</td>
      <td>${b(r.export_done, isCur && stage === 'export')}</td>
      <td class="num">${rs.written != null ? fmtInt(rs.written) : '—'}</td>
      <td class="num">${rs.sf_override_rate != null ? fmtNum(rs.sf_override_rate * 100, 1) + '%' : '—'}</td>
      <td class="num">${rs.full_action_rate != null ? fmtNum(rs.full_action_rate * 100, 1) + '%' : '—'}</td>
    </tr>`;
  }).join('') : '<tr><td colspan="8" class="muted">等待轮次初始化...</td></tr>';

  const man = snap.selfplay_manifest;
  if (man && man.counts) {
    const winTxt = Array.isArray(man.active_rounds) && man.active_rounds.length
      ? ` · window ${man.active_rounds.length} 轮`
      : '';
    $('cum-counts').textContent = `累计 shard: train=${fmtInt(man.counts.train)} val=${fmtInt(man.counts.val)}${winTxt}`;
  }

  const logs = snap.log_tail || [];
  const logBox = $('log-box');
  logBox.textContent = logs.length ? logs.join('\n') : '等待日志输出...';
  if ($('chk-autoscroll').checked) logBox.scrollTop = logBox.scrollHeight;

  const nowStr = new Date().toLocaleTimeString('zh-CN', { hour12: false });
  $('sync-age').textContent = paused ? `已暂停 (${nowStr})` : `已同步 ${nowStr} · 每 3s`;
}

async function poll() {
  try {
    const r = await fetch('/api/snapshot', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    render(await r.json());
  } catch (e) {
    $('sync-age').textContent = '连接重试: ' + e.message;
  }
}

$('btn-pause').onclick = () => {
  paused = !paused;
  $('btn-pause').textContent = paused ? '恢复自动刷新' : '暂停自动刷新';
  if (!paused) poll();
};
$('btn-refresh').onclick = poll;
window.addEventListener('resize', poll);

poll();
setInterval(() => { if (!paused) poll(); }, 3000);
</script>
</body>
</html>
"""


def make_selfplay_handler(work_dir: Path):
    work_dir = Path(work_dir)

    class _SelfPlayDashboardHandler(BaseHTTPRequestHandler):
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
                return self._send(SELFPLAY_HTML.encode('utf-8'), 'text/html; charset=utf-8')
            if path == '/api/snapshot':
                payload = json.dumps(build_selfplay_snapshot(work_dir)).encode('utf-8')
                return self._send(payload, 'application/json; charset=utf-8')
            if path == '/api/health':
                payload = json.dumps(dict(ok=True, work_dir=str(work_dir))).encode('utf-8')
                return self._send(payload, 'application/json; charset=utf-8')
            return self._send(b'Not Found', 'text/plain; charset=utf-8', status=404)

        def log_message(self, format, *args):
            return

    return _SelfPlayDashboardHandler


def start_selfplay_dashboard_server(
    work_dir: Path,
    host: str = '127.0.0.1',
    port: int = 18771,
    max_port_tries: int = 20,
):
    """Start local self-play HTTP dashboard in a daemon thread with port fallback."""
    handler_cls = make_selfplay_handler(work_dir)
    last_err: Exception | None = None
    for offset in range(max_port_tries):
        candidate = port + offset
        try:
            server = _ReusableThreadingHTTPServer((host, candidate), handler_cls)
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs=dict(poll_interval=0.25),
                name=f'neurochess-selfplay-dashboard-{candidate}',
                daemon=True,
            )
            thread.start()
            return server, thread, candidate
        except OSError as exc:
            last_err = exc
            continue
    raise OSError(
        f'Could not bind self-play dashboard server on {host}:{port}..{port + max_port_tries - 1}: {last_err}'
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir', required=True, type=Path, help='Joint loop / self-play work directory')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=18771)
    args = p.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    server, _thread, bound_port = start_selfplay_dashboard_server(args.work_dir, host=args.host, port=args.port)
    display_host = '127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host
    print(
        f'NeuroChess self-play dashboard listening on http://{display_host}:{bound_port} '
        f'(bound {args.host}:{bound_port}, watching {args.work_dir})',
        flush=True,
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print('\nStopping self-play dashboard server...', flush=True)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
