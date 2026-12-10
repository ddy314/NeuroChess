#!/usr/bin/env python3
"""Resumable super-large-scale BT4 + Stockfish continuous distillation pipeline (v5-distill)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.dataset import read_npy_header
from scripts.local_dashboard import start_dashboard_server
from scripts.run_joint_loop import (
    DEFAULT_ANCHOR_DATA,
    DEFAULT_ENGINE,
    DEFAULT_INIT,
    DEFAULT_LC0_PLAN,
    DEFAULT_PLAN,
    DEFAULT_STOCKFISH,
    DEFAULT_SYZYGY,
    DEFAULT_TRAIN_PY,
    DEFAULT_TRT_DEPS,
    DEFAULT_TRT_PY,
    trt_env,
)

DEFAULT_WORK_DIR = ROOT / 'output/v5-distill'
DEFAULT_OPENINGS_10K = ROOT / 'data/balanced-openings-10000.fen'
DEFAULT_DUEL_OPENINGS = ROOT / 'data/balanced-openings-50.fen'

DEFAULT_DISTILL_WEIGHTS: dict[str, float] = {
    'distill_bt4_eval': 0.18,
    'distill_bt4_games': 0.06,
    'distill_bt4_puzzles': 0.06,
    'distill_bt4_lc0': 0.22,
    'distill_onpolicy': 0.10,
    'lichess_eval': 0.15,
    'lc0': 0.10,
    'lichess_games': 0.02,
    'lichess_puzzles': 0.04,
    'syzygy_local': 0.04,
    'chessbench': 0.03,
}

DEFAULT_DISTILL_MAX_EPOCHS: dict[str, float] = {
    'distill_bt4_eval': 2.0,
    'distill_bt4_games': 2.0,
    'distill_bt4_puzzles': 2.0,
    'distill_bt4_lc0': 2.0,
    'distill_onpolicy': 2.5,
    'lichess_eval': 2.0,
    'lc0': 2.0,
    'lichess_games': 3.0,
    'lichess_puzzles': 3.0,
    'syzygy_local': 4.0,
    'chessbench': 1.0,
}

DISTILL_SOURCE_NAMES = (
    'distill_bt4_eval',
    'distill_bt4_games',
    'distill_bt4_puzzles',
    'distill_bt4_lc0',
    'distill_onpolicy',
)


def _write_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    tmp.replace(path)


def _count_train_rows(source_dir: Path) -> int:
    total = 0
    for shard in sorted(source_dir.glob('train-*.npy')):
        shape, _ = read_npy_header(shard)
        total += int(shape[0])
    return total


def _ensure_symlink(dst: Path, target: Path):
    target_res = target.resolve()
    if dst.is_symlink():
        if dst.resolve() == target_res:
            return
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    dst.symlink_to(target_res, target_is_directory=True)


def stage_distill_dataset(
    dataset_dir: Path,
    anchor_data: Path | None,
    shards_root: Path,
    train_steps: int | None,
    effective_batch: int | None,
    base_weights: dict[str, float] | None = None,
    max_epochs: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Symlink pristine anchors and distilled shards, auto-capping weights to prevent exhaustion."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    weights_cfg = dict(DEFAULT_DISTILL_WEIGHTS if base_weights is None else base_weights)
    epochs_cfg = dict(DEFAULT_DISTILL_MAX_EPOCHS if max_epochs is None else max_epochs)

    available_dirs: dict[str, Path] = {}
    if anchor_data is not None and anchor_data.exists():
        for sub in sorted(anchor_data.iterdir()):
            if not sub.is_dir() or sub.name in DISTILL_SOURCE_NAMES:
                continue
            if any(sub.glob('train-*.npy')):
                available_dirs[sub.name] = sub

    distilled_present: set[str] = set()
    if shards_root is not None and shards_root.exists():
        for sub in sorted(shards_root.iterdir()):
            if not sub.is_dir():
                continue
            if any(sub.glob('train-*.npy')):
                available_dirs[sub.name] = sub
                distilled_present.add(sub.name)

    for name, src_dir in sorted(available_dirs.items()):
        _ensure_symlink(dataset_dir / name, src_dir)

    for item in dataset_dir.iterdir():
        if item.is_symlink() and item.name not in available_dirs:
            item.unlink()

    row_counts = {name: _count_train_rows(src_dir) for name, src_dir in available_dirs.items()}
    active_w = {
        name: float(w)
        for name, w in weights_cfg.items()
        if float(w) > 0.0 and row_counts.get(name, 0) > 0
    }
    if not active_w:
        raise ValueError(f'No active training sources available for staging in {dataset_dir}')

    tot_w = sum(active_w.values())
    active_w = {k: v / tot_w for k, v in active_w.items()}

    eff_epochs = {
        name: float(epochs_cfg[name])
        for name in active_w
        if name in epochs_cfg and float(epochs_cfg[name]) > 0.0
    }

    if train_steps and effective_batch and train_steps > 0 and effective_batch > 0:
        total_pres = float(train_steps) * float(effective_batch)
        caps: dict[str, float] = {}
        for name in active_w:
            ep = eff_epochs.get(name)
            if name in distilled_present and ep is not None and ep > 0.0:
                margin = float(min(64, int(effective_batch)))
                budget = max(0.0, float(row_counts[name]) * float(ep) - margin)
                caps[name] = budget / (total_pres * 1.02)

        fixed: dict[str, float] = {}
        free = dict(active_w)
        for _ in range(len(active_w) + 1):
            free_tot = sum(free.values())
            rem = max(0.0, 1.0 - sum(fixed.values()))
            if not free or free_tot <= 0.0:
                break
            scaled = {k: rem * (v / free_tot) for k, v in free.items()}
            newly_capped = [k for k, v in scaled.items() if k in caps and v > caps[k]]
            if not newly_capped:
                fixed.update(scaled)
                break
            for k in newly_capped:
                fixed[k] = max(0.001, caps[k])
                free.pop(k, None)
        else:
            fixed.update(free)

        norm_tot = sum(fixed.values())
        if norm_tot > 0.0:
            active_w = {k: v / norm_tot for k, v in fixed.items()}

    rounded = {k: round(v, 6) for k, v in active_w.items()}
    diff = round(1.0 - sum(rounded.values()), 6)
    if diff != 0.0 and rounded:
        top_k = max(rounded, key=lambda k: rounded[k])
        rounded[top_k] = round(max(0.0, rounded[top_k] + diff), 6)

    manifest = dict(
        schema=2,
        updated_at=time.time(),
        anchor_data=str(anchor_data) if anchor_data is not None else None,
        shards_root=str(shards_root),
        row_counts=row_counts,
        recommended_mixture=rounded,
        recommended_max_epochs=eff_epochs,
    )
    _write_json_atomic(dataset_dir / 'manifest.json', manifest)
    return rounded, eff_epochs


class _DistillLogger:
    """Line-buffered logger writing simultaneously to stdout, distill.log, and train/train.log."""

    def __init__(self, distill_log: Path, train_log: Path):
        distill_log.parent.mkdir(parents=True, exist_ok=True)
        train_log.parent.mkdir(parents=True, exist_ok=True)
        self.distill_file = distill_log.open('a', encoding='utf-8')
        self.train_file = train_log.open('a', encoding='utf-8')

    def log(self, msg: str):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] {msg}'
        print(line, flush=True)
        self.distill_file.write(line + '\n')
        self.distill_file.flush()
        self.train_file.write(line + '\n')
        self.train_file.flush()

    def run_cmd(self, cmd: list[str], env: dict[str, str] | None = None) -> str:
        self.log('$ ' + ' '.join(cmd))
        run_env = os.environ.copy() if env is None else dict(env)
        run_env.setdefault('PYTHONUNBUFFERED', '1')
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        lines: list[str] = []
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            self.distill_file.write(line)
            self.distill_file.flush()
            self.train_file.write(line)
            self.train_file.flush()
            lines.append(line)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'Command exited with code {rc}: {" ".join(cmd)}')
        return ''.join(lines)

    def close(self):
        self.distill_file.close()
        self.train_file.close()


def _clean_incomplete_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument('--engine', type=Path, default=DEFAULT_ENGINE)
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    p.add_argument('--init', type=Path, default=DEFAULT_INIT)
    p.add_argument('--lc0-plan', type=Path, default=DEFAULT_LC0_PLAN)
    p.add_argument('--stockfish', type=Path, default=DEFAULT_STOCKFISH)
    p.add_argument('--syzygy', type=Path, default=DEFAULT_SYZYGY)
    p.add_argument('--anchor-data', type=Path, default=DEFAULT_ANCHOR_DATA)
    p.add_argument('--openings', type=Path, default=DEFAULT_OPENINGS_10K)
    p.add_argument('--openings-count', type=int, default=10000)
    p.add_argument('--duel-openings', type=Path, default=DEFAULT_DUEL_OPENINGS)
    p.add_argument('--train-python', type=Path, default=DEFAULT_TRAIN_PY)
    p.add_argument('--trt-python', type=Path, default=DEFAULT_TRT_PY)
    p.add_argument('--trt-deps', type=Path, default=DEFAULT_TRT_DEPS)

    # Self-play & relabel
    p.add_argument('--selfplay-games', type=int, default=12000)
    p.add_argument('--concurrency', type=int, default=64)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--cache', type=int, default=262144)
    p.add_argument('--sf-workers', type=int, default=14)

    # Corpus distillation caps
    p.add_argument('--eval-max-rows', type=int, default=1500000)
    p.add_argument('--games-max-rows', type=int, default=510000)
    p.add_argument('--puzzles-max-rows', type=int, default=500000)
    p.add_argument('--lc0-max-rows', type=int, default=1500000)
    p.add_argument('--top-k-q', type=int, default=5)

    # Training schedule
    p.add_argument('--train-steps', type=int, default=6000)
    p.add_argument('--warmup', type=int, default=250)
    p.add_argument('--decay-fraction', type=float, default=0.35)
    p.add_argument('--min-lr-ratio', type=float, default=0.02)
    p.add_argument('--trunk-muon-lr', type=float, default=4.5e-5)
    p.add_argument('--qhead-muon-lr', type=float, default=9.0e-5)
    p.add_argument('--surgery-lr', type=float, default=3.5e-5)
    p.add_argument('--adam-lr', type=float, default=1.5e-5)
    p.add_argument('--ema-decay', type=float, default=0.9985)
    p.add_argument('--dropout', type=float, default=0.01)
    p.add_argument('--label-smoothing', type=float, default=0.01)
    p.add_argument('--microbatch', type=int, default=64)
    p.add_argument('--effective-batch', type=int, default=2048)
    p.add_argument('--validate-every', type=int, default=250)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--val-limit', type=int, default=2048)

    # Duel
    p.add_argument('--duel-pairs', type=int, default=50)
    p.add_argument('--duel-sims', type=int, default=512)

    # Live dashboard
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=18771)
    p.add_argument('--no-dashboard', action='store_true')
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = work_dir / 'raw'
    shards_dir = work_dir / 'shards'
    dataset_dir = work_dir / 'dataset'
    train_dir = work_dir / 'train'
    plans_dir = work_dir / 'plans'
    for d in (raw_dir, shards_dir, dataset_dir, train_dir, plans_dir):
        d.mkdir(parents=True, exist_ok=True)

    state_path = work_dir / 'distill_state.json'
    status_path = train_dir / 'status.json'
    started_at = time.time()

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
    else:
        state = dict(stages={}, current_stage='initializing', created_at=started_at)
    state['pid'] = os.getpid()
    state['updated_at'] = time.time()
    _write_json_atomic(state_path, state)

    logger = _DistillLogger(work_dir / 'distill.log', train_dir / 'train.log')
    t_env = trt_env(args.trt_deps)

    def _update_phase_status(phase: str, step: int = 0):
        existing = {}
        if status_path.exists():
            try:
                existing = json.loads(status_path.read_text(encoding='utf-8'))
            except Exception:
                existing = {}
        payload = dict(
            phase=phase,
            pid=os.getpid(),
            data_dir=str(dataset_dir),
            out_dir=str(train_dir),
            step=int(step),
            target_steps=int(args.train_steps),
            presentations=int(existing.get('presentations', 0)),
            effective_batch=int(args.effective_batch),
            microbatch=int(args.microbatch),
            precision='fp8',
            fp8_layers=int(existing.get('fp8_layers', 0)),
            compiled=True,
            started_at=float(existing.get('started_at', started_at)),
            updated_at=time.time(),
            eta_seconds=existing.get('eta_seconds'),
            pos_per_sec=existing.get('pos_per_sec'),
            best_val_score=existing.get('best_val_score'),
            best_ema_score=existing.get('best_ema_score'),
            last_error=None,
        )
        _write_json_atomic(status_path, payload)

    def _stage_done(name: str) -> bool:
        return bool(state.get('stages', {}).get(name, {}).get('done', False))

    def _mark_done(name: str, **info):
        st = state.setdefault('stages', {}).setdefault(name, {})
        st['done'] = True
        st['completed_at'] = time.time()
        st.update(info)
        state['updated_at'] = time.time()
        _write_json_atomic(state_path, state)

    dashboard_server = None
    if not args.no_dashboard:
        _update_phase_status('initializing')
        dashboard_server, _thread, bound_port = start_dashboard_server(
            train_dir, host=args.host, port=args.port
        )
        display_host = '127.0.0.1' if args.host in ('0.0.0.0', '::', '') else args.host
        logger.log(f'Live distillation dashboard listening on http://{display_host}:{bound_port} (watching {train_dir})')

    try:
        # Stage 1: Balanced 10K openings book
        if not _stage_done('openings'):
            state['current_stage'] = 'openings'
            _update_phase_status('openings')
            _write_json_atomic(state_path, state)
            n_existing = 0
            if args.openings.exists():
                n_existing = sum(
                    1 for ln in args.openings.read_text(encoding='utf-8').splitlines()
                    if ln.strip() and not ln.lstrip().startswith('#')
                )
            if n_existing < args.openings_count:
                logger.log(f'=== Stage 1: Build {args.openings_count} Balanced Openings ===')
                logger.run_cmd([
                    str(args.train_python), '-m', 'scripts.build_openings',
                    '--count', str(args.openings_count),
                    '--out', str(args.openings),
                    '--seed', '20261209',
                ])
            else:
                logger.log(f'=== Stage 1: Reusing existing openings ({n_existing} FENs at {args.openings}) ===')
            _mark_done('openings', path=str(args.openings))

        # Stage 2: Fast on-policy self-play exploration
        raw_jsonl = raw_dir / 'onpolicy.jsonl'
        if not _stage_done('selfplay'):
            state['current_stage'] = 'selfplay'
            _update_phase_status('selfplay')
            _write_json_atomic(state_path, state)
            if not raw_jsonl.exists():
                tmp_jsonl = raw_jsonl.with_suffix('.jsonl.tmp')
                if tmp_jsonl.exists():
                    tmp_jsonl.unlink()
                logger.log(f'=== Stage 2: Fast On-Policy Self-Play ({args.selfplay_games} games) ===')
                cmd = [
                    str(args.engine),
                    '--engine', str(args.plan),
                    '--out', str(tmp_jsonl),
                    '--mode', 'katago',
                    '--games', str(args.selfplay_games),
                    '--concurrency', str(args.concurrency),
                    '--batch', str(args.batch),
                    '--cache', str(args.cache),
                    '--neural-q-weight', '1.0',
                    '--fast-sims', '16',
                    '--full-sims', '32',
                    '--p-full', '0.50',
                    '--forced-k', '0.0',
                    '--dirichlet-eps', '0.15',
                    '--temp', '1.0',
                    '--temp-plies', '16',
                    '--final-temp', '0.10',
                    '--random-open-plies', '0',
                    '--max-plies', '240',
                    '--log-every', '64',
                    '--seed', '20261209',
                    '--openings', str(args.openings),
                ]
                if args.syzygy and args.syzygy.exists():
                    cmd += ['--syzygy', str(args.syzygy)]
                logger.run_cmd(cmd)
                tmp_jsonl.replace(raw_jsonl)
            _mark_done('selfplay', raw_jsonl=str(raw_jsonl))

        # Stage 3: Pure-teacher relabeling of on-policy games (BT4 + SF d15/d17, zero game_z)
        onpolicy_dir = shards_dir / 'distill_onpolicy'
        if not _stage_done('relabel_onpolicy'):
            state['current_stage'] = 'relabel_onpolicy'
            _update_phase_status('relabel_onpolicy')
            _write_json_atomic(state_path, state)
            _clean_incomplete_dir(onpolicy_dir)
            logger.log('=== Stage 3: Pure-Teacher Relabel On-Policy Games (BT4 + Stockfish d15/d17) ===')
            logger.run_cmd([
                str(args.trt_python), '-m', 'scripts.relabel_joint',
                '--input', str(raw_jsonl),
                '--out', str(onpolicy_dir),
                '--lc0-plan', str(args.lc0_plan),
                '--stockfish', str(args.stockfish),
                '--lc0-policy-weight', '1.0',
                '--lc0-value-weight', '1.0',
                '--mcts-value-weight', '0.0',
                '--game-z-weight', '0.0',
                '--mcts-q-blend', '0.0',
                '--top-k-q', str(args.top_k_q),
                '--full-action-max-legal', '0',
                '--sf-workers', str(args.sf_workers),
                '--sf-depth', '15',
                '--sf-nodes', '30000',
                '--sf-override-depth', '17',
                '--sf-override-nodes', '100000',
                '--sf-disagree-threshold', '0.25',
                '--sf-override-weight', '0.80',
                '--chunk-size', '128',
                '--pipeline-depth', '3',
                '--shard-size', '16384',
                '--no-dedup-existing',
            ], env=t_env)
            _mark_done('relabel_onpolicy', out_dir=str(onpolicy_dir), train_rows=_count_train_rows(onpolicy_dir))

        # Stage 4: Massive corpus BT4 distillation (train-only, zero val/test leakage)
        corpus_jobs = [
            ('distill_bt4_eval', 'lichess_eval', 'eval_policy', args.eval_max_rows, 20261211, False),
            ('distill_bt4_games', 'lichess_games', 'eval_policy', args.games_max_rows, 20261212, False),
            ('distill_bt4_puzzles', 'lichess_puzzles', 'eval_policy', args.puzzles_max_rows, 20261213, True),
            ('distill_bt4_lc0', 'lc0', 'lc0_q', args.lc0_max_rows, 20261214, False),
        ]
        for stage_key, src_name, mode, max_rows, seed, puzzle_mode in corpus_jobs:
            if _stage_done(stage_key):
                continue
            state['current_stage'] = stage_key
            _update_phase_status(stage_key)
            _write_json_atomic(state_path, state)
            out_sub = shards_dir / stage_key
            _clean_incomplete_dir(out_sub)
            logger.log(f'=== Stage 4 ({stage_key}): BT4 Distill {src_name} ({mode}, max_rows={max_rows}) ===')
            cmd = [
                str(args.trt_python), '-m', 'scripts.distill_bt4_shards',
                '--source', str(args.anchor_data / src_name),
                '--out', str(out_sub),
                '--mode', mode,
                '--lc0-plan', str(args.lc0_plan),
                '--max-rows', str(max_rows),
                '--shard-size', '16384',
                '--seed', str(seed),
            ]
            if puzzle_mode:
                cmd.append('--puzzle-mode')
            if mode == 'lc0_q':
                cmd += ['--top-k-q', str(args.top_k_q)]
            logger.run_cmd(cmd, env=t_env)
            _mark_done(stage_key, out_dir=str(out_sub), train_rows=_count_train_rows(out_sub))

        # Stage 5: Stage combined dataset & auto-cap distilled weights against exhaustion
        if not _stage_done('stage_dataset'):
            state['current_stage'] = 'stage_dataset'
            _update_phase_status('stage_dataset')
            _write_json_atomic(state_path, state)
            logger.log('=== Stage 5: Stage Combined Anchor + Distilled Dataset ===')
            mixture, max_epochs = stage_distill_dataset(
                dataset_dir=dataset_dir,
                anchor_data=args.anchor_data,
                shards_root=shards_dir,
                train_steps=args.train_steps,
                effective_batch=args.effective_batch,
            )
            logger.log(f'Staged mixture: {mixture}')
            _mark_done('stage_dataset', mixture=mixture, max_epochs=max_epochs)

        # Stage 6: Continuous 6000-step FP8 WSD training from v3-main
        if not _stage_done('train'):
            state['current_stage'] = 'train'
            _write_json_atomic(state_path, state)
            logger.log(f'=== Stage 6: Continuous {args.train_steps}-Step FP8 Distillation Training ===')
            cmd = [
                str(args.train_python), '-m', 'scripts.train_local',
                '--data', str(dataset_dir),
                '--out', str(train_dir),
                '--precision', 'fp8',
                '--compile',
                '--microbatch', str(args.microbatch),
                '--effective-batch', str(args.effective_batch),
                '--steps', str(args.train_steps),
                '--warmup', str(args.warmup),
                '--decay-fraction', str(args.decay_fraction),
                '--min-lr-ratio', str(args.min_lr_ratio),
                '--trunk-muon-lr', str(args.trunk_muon_lr),
                '--qhead-muon-lr', str(args.qhead_muon_lr),
                '--surgery-lr', str(args.surgery_lr),
                '--adam-lr', str(args.adam_lr),
                '--ema-decay', str(args.ema_decay),
                '--dropout', str(args.dropout),
                '--label-smoothing', str(args.label_smoothing),
                '--q-loss-weighting', 'policy',
                '--val-score-mode', 'mixture',
                '--val-ignore-puzzle-value',
                '--validate-every', str(args.validate_every),
                '--save-every', str(args.save_every),
                '--log-every', str(args.log_every),
                '--val-limit', str(args.val_limit),
                '--seed', '20261220',
            ]
            last_pt = train_dir / 'last.pt'
            if last_pt.exists():
                cmd.append('--resume')
            else:
                cmd += ['--init', str(args.init)]
            logger.run_cmd(cmd)
            _mark_done('train', best_ema=str(train_dir / 'best-ema.pt'), last=str(last_pt))

        # Stage 7: Export both best-ema and last-ema TensorRT INT8 plans
        best_plan = plans_dir / 'v5-distill-best-ema-int8.plan'
        last_plan = plans_dir / 'v5-distill-last-ema-int8.plan'
        if not _stage_done('export'):
            state['current_stage'] = 'export'
            _update_phase_status('export', step=args.train_steps)
            _write_json_atomic(state_path, state)
            logger.log('=== Stage 7: Export TensorRT INT8 Plans (best-ema + last-ema) ===')
            logger.run_cmd([
                str(args.trt_python), '-m', 'neurochess.export',
                '--model', str(train_dir / 'best-ema.pt'),
                '--out', str(plans_dir),
                '--name', 'v5-distill-best-ema-int8',
                '--max-batch', str(max(64, int(args.batch))),
                '--opt-batch', str(int(args.batch)),
            ], env=t_env)
            logger.run_cmd([
                str(args.trt_python), '-m', 'neurochess.export',
                '--model', str(train_dir / 'last.pt'),
                '--ema',
                '--out', str(plans_dir),
                '--name', 'v5-distill-last-ema-int8',
                '--max-batch', str(max(64, int(args.batch))),
                '--opt-batch', str(int(args.batch)),
            ], env=t_env)
            _mark_done('export', best_plan=str(best_plan), last_plan=str(last_plan))

        # Stage 8: 100-game paired duel vs v3-main
        if not _stage_done('duel'):
            state['current_stage'] = 'duel'
            _update_phase_status('duel', step=args.train_steps)
            _write_json_atomic(state_path, state)
            pgn_out = work_dir / 'duel-v5-vs-v3.pgn'
            logger.log(f'=== Stage 8: Paired Match vs v3-main ({args.duel_pairs * 2} games @ {args.duel_sims} sims) ===')
            duel_cmd = [
                str(args.train_python), '-m', 'scripts.duel',
                '--cand', str(best_plan),
                '--base', str(args.plan),
                '--openings', str(args.duel_openings),
                '--max-pairs', str(args.duel_pairs),
                '--simulations', str(args.duel_sims),
                '--batch', str(args.batch),
                '--pgn-out', str(pgn_out),
            ]
            if args.syzygy and args.syzygy.exists():
                duel_cmd += ['--syzygy', str(args.syzygy)]
            duel_out = logger.run_cmd(duel_cmd)
            m = re.search(r'Final:.*?\|\s*(\d+W-\d+D-\d+L)\s*\|\s*([0-9.]+)%\s*\|\s*Elo\s*([+\-0-9.inf]+)', duel_out)
            duel_summary = (
                dict(wdl=m.group(1), score_pct=float(m.group(2)), elo=m.group(3), pgn=str(pgn_out))
                if m else dict(pgn=str(pgn_out))
            )
            _mark_done('duel', **duel_summary)

        state['current_stage'] = 'done'
        state['updated_at'] = time.time()
        _write_json_atomic(state_path, state)
        _update_phase_status('completed', step=args.train_steps)
        logger.log(f'v5-distill pipeline completed cleanly! Best plan: {best_plan}')
    finally:
        if dashboard_server is not None:
            dashboard_server.shutdown()
            dashboard_server.server_close()
        logger.close()


if __name__ == '__main__':
    main()
