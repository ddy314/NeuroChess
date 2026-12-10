#!/usr/bin/env python3
"""Resumable unattended zero-quota self-play -> Lc0 BT4/Stockfish relabel -> train -> TRT export loop."""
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
from scripts.selfplay_dashboard import start_selfplay_dashboard_server

DEFAULT_ENGINE = ROOT / 'engine/build/neurochess_selfplay'
DEFAULT_PLAN = ROOT / 'models/neurochess-v3-main-best-ema-int8.plan'
DEFAULT_INIT = ROOT / 'output/run-v3-main/best-ema.pt'
DEFAULT_LC0_PLAN = ROOT / 'local/lc0/bt4-5000000-fp16.plan'
DEFAULT_STOCKFISH = ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2'
DEFAULT_OPENINGS = (
    ROOT / 'data/balanced-openings-2000.fen'
    if (ROOT / 'data/balanced-openings-2000.fen').exists()
    else ROOT / 'data/balanced-openings-50.fen'
)
DEFAULT_GATE_OPENINGS = ROOT / 'data/balanced-openings-50.fen'
DEFAULT_SYZYGY = ROOT / 'data/syzygy-3-5'
DEFAULT_ANCHOR_DATA = ROOT / 'data/fresh-v3-colab'

DEFAULT_TRAIN_PY = ROOT / '.venv/bin/python'
DEFAULT_TRT_PY = Path('/home/xia/code/ml_frontier/.venv/bin/python')
DEFAULT_TRT_DEPS = ROOT / 'output/puct-10x-20261031/trt-deps'


def _write_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def trt_env(trt_deps: Path = DEFAULT_TRT_DEPS) -> dict[str, str]:
    """Build environment dict enabling TensorRT 11.4 + NeuroChess + python-chess imports."""
    env = os.environ.copy()
    parts = [
        str(trt_deps),
        str(ROOT),
        str(ROOT / '.venv/lib/python3.12/site-packages'),
    ]
    existing = env.get('PYTHONPATH', '')
    if existing:
        for item in existing.split(':'):
            if item and item not in parts:
                parts.append(item)
    env['PYTHONPATH'] = ':'.join(parts)
    env['PYTHONUNBUFFERED'] = '1'
    return env


def stage_training_dataset(
    dataset_dir: Path,
    anchor_data: Path | None,
    selfplay_weight: float = 0.30,
    selfplay_max_epochs: float = 3.0,
    window_round_dirs: Sequence[Path] | None = None,
    train_steps: int | None = None,
    effective_batch: int | None = None,
    auto_cap_selfplay_weight: bool = True,
    last_run_provenance: dict | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Stage symlinked anchor sources alongside ``selfplay_joint`` and write ``manifest.json``."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    sp_dir = dataset_dir / 'selfplay_joint'
    sp_dir.mkdir(parents=True, exist_ok=True)

    if window_round_dirs is not None:
        for item in sp_dir.iterdir():
            if item.is_symlink() and item.name.startswith(('train-', 'val-', 'test-')) and item.suffix == '.npy':
                item.unlink()
        counts: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
        for r_idx, r_dir in enumerate(window_round_dirs):
            r_dir = Path(r_dir)
            if not r_dir.exists():
                continue
            for split in ('train', 'val', 'test'):
                for j, shard in enumerate(sorted(r_dir.glob(f'{split}-*.npy'))):
                    shape, _ = read_npy_header(shard)
                    counts[split] += int(shape[0])
                    dst = sp_dir / f'{split}-w{r_idx:03d}-{j:04d}.npy'
                    dst.symlink_to(shard.resolve())
        _write_json_atomic(
            sp_dir / 'manifest.json',
            dict(
                schema=2,
                counts=counts,
                active_rounds=[Path(d).name for d in window_round_dirs],
                provenance={'last_run': last_run_provenance or {}},
            ),
        )

    sp_w = float(selfplay_weight)
    if not (0.0 < sp_w <= 1.0):
        raise ValueError(f'selfplay_weight must be in (0, 1], got {selfplay_weight}')

    anchor_sources: list[str] = []
    anchor_mix: dict[str, float] = {}
    anchor_max_ep: dict[str, float] = {}

    if anchor_data is not None and anchor_data.exists():
        manifest_path = anchor_data / 'manifest.json'
        if manifest_path.exists():
            am = json.loads(manifest_path.read_text())
            anchor_mix = {str(k): float(v) for k, v in am.get('recommended_mixture', {}).items()}
            anchor_max_ep = {str(k): float(v) for k, v in am.get('recommended_max_epochs', {}).items()}

        for sub in sorted(anchor_data.iterdir()):
            if not sub.is_dir() or sub.name == 'selfplay_joint':
                continue
            if not any(sub.glob('train-*.npy')):
                continue
            dst = dataset_dir / sub.name
            if dst.is_symlink() and dst.resolve() != sub.resolve():
                dst.unlink()
            if not dst.exists():
                dst.symlink_to(sub.resolve(), target_is_directory=True)
            anchor_sources.append(sub.name)

    # Remove stale symlinks to vanished anchor sources.
    for item in dataset_dir.iterdir():
        if item.name != 'selfplay_joint' and item.is_symlink() and item.name not in anchor_sources:
            item.unlink()

    if (
        auto_cap_selfplay_weight
        and train_steps
        and effective_batch
        and anchor_sources
        and sp_w < 1.0
        and float(selfplay_max_epochs) > 0.0
    ):
        n_sp_train = sum(int(read_npy_header(p)[0][0]) for p in sorted(sp_dir.glob('train-*.npy')))
        if n_sp_train > 0:
            margin = float(min(64, int(effective_batch)))
            budget_rows = max(0.0, n_sp_train * float(selfplay_max_epochs) - margin) * 0.98
            max_safe_w = budget_rows / float(train_steps * effective_batch)
            if sp_w > max_safe_w:
                sp_w = max(0.005, min(sp_w, max_safe_w))

    mixture: dict[str, float] = {}
    max_epochs: dict[str, float] = {'selfplay_joint': float(selfplay_max_epochs)}
    if anchor_sources and sp_w < 1.0:
        filtered = {k: anchor_mix[k] for k in anchor_sources if k in anchor_mix and anchor_mix[k] > 0.0}
        if not filtered:
            filtered = {k: 1.0 for k in anchor_sources}
        tot = sum(filtered.values())
        rem = 1.0 - sp_w
        mixture['selfplay_joint'] = round(sp_w, 6)
        for k, v in filtered.items():
            mixture[k] = round(rem * (v / tot), 6)
            if k in anchor_max_ep:
                max_epochs[k] = float(anchor_max_ep[k])
    else:
        mixture['selfplay_joint'] = 1.0

    manifest = dict(
        schema=2,
        updated_at=time.time(),
        anchor_data=str(anchor_data) if anchor_data is not None else None,
        recommended_mixture=mixture,
        recommended_max_epochs=max_epochs,
    )
    _write_json_atomic(dataset_dir / 'manifest.json', manifest)
    return mixture, max_epochs


class _LoopLogger:
    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = log_path.open('a', encoding='utf-8')

    def log(self, msg: str):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] {msg}'
        print(line, flush=True)
        self.log_file.write(line + '\n')
        self.log_file.flush()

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
            self.log_file.write(line)
            self.log_file.flush()
            lines.append(line)
        self.log_file.flush()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'Command exited with code {rc}: {" ".join(cmd)}')
        return ''.join(lines)

    def close(self):
        self.log_file.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir', required=True, type=Path, help='Run directory holding state, raw jsonl, shards, train, plans')
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--data-only', action='store_true', help='Only generate self-play + relabel shards (no training/export)')

    # Initial model / plan / external tools
    p.add_argument('--engine', type=Path, default=DEFAULT_ENGINE)
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN, help='Initial NeuroChess TRT .plan for round 1 self-play')
    p.add_argument('--init', type=Path, default=DEFAULT_INIT, help='Initial PyTorch checkpoint for round 1 training')
    p.add_argument('--init-ema', action='store_true', help='Pass --init-ema when loading --init (use only for last.pt)')
    p.add_argument('--prefer-last-ema', action='store_true', help='Export/continue from last.pt EMA rather than best-ema.pt')

    p.add_argument('--lc0-plan', type=Path, default=DEFAULT_LC0_PLAN)
    p.add_argument('--stockfish', type=Path, default=DEFAULT_STOCKFISH)
    p.add_argument('--openings', type=Path, default=DEFAULT_OPENINGS)
    p.add_argument('--syzygy', type=Path, default=DEFAULT_SYZYGY)
    p.add_argument('--train-python', type=Path, default=DEFAULT_TRAIN_PY)
    p.add_argument('--trt-python', type=Path, default=DEFAULT_TRT_PY)
    p.add_argument('--trt-deps', type=Path, default=DEFAULT_TRT_DEPS)

    # Self-play options
    p.add_argument('--mode', choices=('katago', 'gumbel'), default='katago')
    p.add_argument('--games-per-round', type=int, default=768)
    p.add_argument('--concurrency', type=int, default=64)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--cache', type=int, default=262144)
    p.add_argument('--fast-sims', type=int, default=32)
    p.add_argument('--full-sims', type=int, default=384)
    p.add_argument('--full-sims-step', type=int, default=0, help='Per-round increment added to --full-sims')
    p.add_argument('--full-sims-max', type=int, default=0, help='Cap for progressive --full-sims (0 = uncapped)')
    p.add_argument('--p-full', type=float, default=0.30)
    p.add_argument('--forced-k', type=float, default=2.0)
    p.add_argument('--gumbel-sims', type=int, default=48)
    p.add_argument('--gumbel-k', type=int, default=16)
    p.add_argument('--neural-q-weight', type=float, default=1.0)
    p.add_argument('--random-open-plies', type=int, default=0)
    p.add_argument('--max-plies', type=int, default=240)
    p.add_argument('--selfplay-log-every', type=int, default=8,
                   help='Self-play progress log interval in completed games')
    p.add_argument('--seed', type=int, default=20261206)

    # Relabel options
    p.add_argument('--top-k-q', type=int, default=12)
    p.add_argument('--full-action-max-legal', type=int, default=24)
    p.add_argument('--sf-workers', type=int, default=14)
    p.add_argument('--sf-depth', type=int, default=16)
    p.add_argument('--sf-nodes', type=int, default=40000)
    p.add_argument('--sf-override-depth', type=int, default=0)
    p.add_argument('--sf-override-nodes', type=int, default=150000)
    p.add_argument('--sf-disagree-threshold', type=float, default=0.25)
    p.add_argument('--relabel-chunk-size', type=int, default=128)
    p.add_argument('--relabel-shard-size', type=int, default=4096)
    p.add_argument('--relabel-pipeline-depth', type=int, default=3)
    p.add_argument('--exclude-keys', type=Path, default=None)

    # Training & anchor mixture options
    p.add_argument('--anchor-data', type=Path, default=DEFAULT_ANCHOR_DATA,
                   help='Anchor dataset root symlinked into mixture (pass nonexistent path to disable)')
    p.add_argument('--no-anchor', action='store_true', help='Train purely on selfplay_joint without anchor sources')
    p.add_argument('--window-rounds', type=int, default=5,
                   help='Keep only the latest K relabeled rounds in selfplay_joint (0 = keep all)')
    p.add_argument('--selfplay-weight', type=float, default=0.30)
    p.add_argument('--selfplay-max-epochs', type=float, default=3.0)
    p.add_argument('--no-auto-cap-weight', action='store_true',
                   help='Disable automatic selfplay_weight cap that prevents mid-run exhaustion')
    p.add_argument('--train-steps', type=int, default=500)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--decay-fraction', type=float, default=0.40)
    p.add_argument('--min-lr-ratio', type=float, default=0.05)
    p.add_argument('--precision', choices=('fp8', 'bf16', 'fp16'), default='fp8')
    p.add_argument('--microbatch', type=int, default=64)
    p.add_argument('--effective-batch', type=int, default=2048)
    p.add_argument('--trunk-muon-lr', type=float, default=2.5e-5)
    p.add_argument('--qhead-muon-lr', type=float, default=6.0e-5)
    p.add_argument('--surgery-lr', type=float, default=1.5e-5)
    p.add_argument('--adam-lr', type=float, default=1.0e-5)
    p.add_argument('--ema-decay', type=float, default=0.992)
    p.add_argument('--label-smoothing', type=float, default=0.02)
    p.add_argument('--validate-every', type=int, default=250)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--train-log-every', type=int, default=5,
                   help='Training metrics/log interval in optimizer steps')
    p.add_argument('--val-limit', type=int, default=2048)
    p.add_argument(
        '--val-score-mode',
        choices=('equal', 'mixture'),
        default='mixture',
        help='Validation aggregation mode passed to train_local (default: mixture)',
    )
    p.add_argument('--compile', dest='use_compile', action='store_true', default=True)
    p.add_argument('--no-compile', dest='use_compile', action='store_false')

    # Optional Elo gating
    p.add_argument('--gate-pairs', type=int, default=0,
                   help='If > 0, run a paired duel vs current_plan before promoting the new plan')
    p.add_argument('--gate-sims', type=int, default=512)
    p.add_argument('--gate-min-score', type=float, default=0.48)
    p.add_argument('--gate-openings', type=Path, default=DEFAULT_GATE_OPENINGS,
                   help='Independent opening book for Stage 5 Elo gate (falls back to --openings if missing or too small)')

    # Live dashboard options
    p.add_argument('--host', default='127.0.0.1', help='Self-play dashboard bind host')
    p.add_argument('--port', type=int, default=18771, help='Preferred self-play dashboard port')
    p.add_argument('--no-dashboard', action='store_true', help='Disable live HTTP self-play dashboard')
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / 'loop_state.json'
    logger = _LoopLogger(work_dir / 'loop.log')
    dashboard_server = None

    try:
        if not args.no_dashboard:
            try:
                dashboard_server, _dash_thread, bound_port = start_selfplay_dashboard_server(
                    work_dir, host=args.host, port=args.port
                )
                display_host = '127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host
                logger.log(
                    f'Self-play dashboard listening on http://{display_host}:{bound_port} '
                    f'(bound {args.host}:{bound_port})'
                )
            except Exception as exc:
                logger.log(f'Warning: failed to start self-play dashboard: {exc}')

        if state_path.exists():
            state = json.loads(state_path.read_text())
            logger.log(f'Resuming joint loop in {work_dir} from {state_path}')
        else:
            if not args.engine.exists():
                raise FileNotFoundError(f'Self-play binary not found: {args.engine}')
            if not args.plan.exists():
                raise FileNotFoundError(f'Initial TRT plan not found: {args.plan}')
            if not args.lc0_plan.exists():
                raise FileNotFoundError(f'Lc0 BT4 plan not found: {args.lc0_plan}')
            if args.sf_workers > 0 and not args.stockfish.exists():
                raise FileNotFoundError(f'Stockfish binary not found: {args.stockfish}')
            if not args.data_only and not args.init.exists():
                raise FileNotFoundError(f'Initial PyTorch checkpoint not found: {args.init}')
            state = dict(
                current_plan=str(args.plan.resolve()),
                current_ckpt=str(args.init.resolve()),
                current_ckpt_use_ema=bool(args.init_ema),
                rounds={},
            )
            logger.log(f'Initialized joint loop in {work_dir} (mode={args.mode}, data_only={args.data_only})')

        state['pid'] = os.getpid()
        state['total_rounds'] = int(args.rounds)
        state['updated_at'] = time.time()
        state['config'] = dict(
            mode=args.mode,
            games_per_round=int(args.games_per_round),
            concurrency=int(args.concurrency),
            batch=int(args.batch),
            cache=int(args.cache),
            fast_sims=int(args.fast_sims),
            full_sims=int(args.full_sims),
            full_sims_step=int(args.full_sims_step),
            full_sims_max=int(args.full_sims_max),
            gumbel_sims=int(args.gumbel_sims),
            sf_depth=int(args.sf_depth),
            sf_nodes=int(args.sf_nodes),
            window_rounds=int(args.window_rounds),
            trunk_muon_lr=float(args.trunk_muon_lr),
            qhead_muon_lr=float(args.qhead_muon_lr),
            surgery_lr=float(args.surgery_lr),
            adam_lr=float(args.adam_lr),
            decay_fraction=float(args.decay_fraction),
            min_lr_ratio=float(args.min_lr_ratio),
            ema_decay=float(args.ema_decay),
            val_limit=int(args.val_limit),
            val_score_mode=str(args.val_score_mode),
            train_steps=int(args.train_steps),
        )
        _write_json_atomic(state_path, state)

        t_env = trt_env(args.trt_deps)
        dataset_dir = work_dir / 'dataset'
        sp_out_dir = dataset_dir / 'selfplay_joint'
        anchor_path = None if args.no_anchor else args.anchor_data

        for r in range(1, args.rounds + 1):
            rk = str(r)
            rs = state['rounds'].setdefault(rk, dict(
                selfplay_done=False,
                relabel_done=False,
                train_done=False,
                export_done=False,
            ))

            raw_jsonl = work_dir / 'raw' / f'round_{r:03d}.jsonl'
            raw_jsonl.parent.mkdir(parents=True, exist_ok=True)
            rs['raw_jsonl'] = str(raw_jsonl)
            round_full_sims = int(args.full_sims) + (r - 1) * int(args.full_sims_step)
            if int(args.full_sims_max) > 0:
                round_full_sims = min(round_full_sims, int(args.full_sims_max))

            # 1. Batched MCTS Self-Play
            if not rs.get('selfplay_done'):
                state['current_round'] = r
                state['current_stage'] = 'selfplay'
                state['updated_at'] = time.time()
                _write_json_atomic(state_path, state)
                raw_tmp = raw_jsonl.with_suffix('.jsonl.tmp')
                if raw_tmp.exists():
                    raw_tmp.unlink()
                cmd = [
                    str(args.engine),
                    '--engine', str(state['current_plan']),
                    '--out', str(raw_tmp),
                    '--mode', args.mode,
                    '--games', str(args.games_per_round),
                    '--concurrency', str(args.concurrency),
                    '--batch', str(args.batch),
                    '--cache', str(args.cache),
                    '--neural-q-weight', str(args.neural_q_weight),
                    '--random-open-plies', str(args.random_open_plies),
                    '--max-plies', str(args.max_plies),
                    '--log-every', str(args.selfplay_log_every),
                    '--seed', str(args.seed + r * 1009),
                ]
                if args.openings and args.openings.exists():
                    cmd += ['--openings', str(args.openings)]
                if args.syzygy and args.syzygy.exists():
                    cmd += ['--syzygy', str(args.syzygy)]
                if args.mode == 'katago':
                    cmd += [
                        '--fast-sims', str(args.fast_sims),
                        '--full-sims', str(round_full_sims),
                        '--p-full', str(args.p_full),
                        '--forced-k', str(args.forced_k),
                    ]
                else:
                    cmd += [
                        '--gumbel-sims', str(args.gumbel_sims),
                        '--gumbel-k', str(args.gumbel_k),
                    ]
                logger.log(f'=== Round {r}/{args.rounds}: Stage 1 Self-Play ({args.mode}, full_sims={round_full_sims}) ===')
                logger.run_cmd(cmd)
                raw_tmp.replace(raw_jsonl)
                rs['selfplay_done'] = True
                _write_json_atomic(state_path, state)

            # 2. Hybrid Lc0 BT4 + Stockfish Relabeling
            round_shard_dir = work_dir / 'shards' / f'round_{r:03d}'
            if not rs.get('relabel_done'):
                state['current_round'] = r
                state['current_stage'] = 'relabel'
                state['updated_at'] = time.time()
                _write_json_atomic(state_path, state)
                if round_shard_dir.exists():
                    shutil.rmtree(round_shard_dir)
                prior_dedup_dirs: list[Path] = []
                for prev_r in range(1, r):
                    prev_sd = state['rounds'].get(str(prev_r), {}).get('shard_dir')
                    if prev_sd and Path(prev_sd).exists():
                        prior_dedup_dirs.append(Path(prev_sd))
                if sp_out_dir.exists() and any(
                    not p.is_symlink() for p in sp_out_dir.glob('*.npy')
                ):
                    prior_dedup_dirs.append(sp_out_dir)

                cmd = [
                    str(args.trt_python), '-m', 'scripts.relabel_joint',
                    '--input', str(raw_jsonl),
                    '--out', str(round_shard_dir),
                    '--lc0-plan', str(args.lc0_plan),
                    '--stockfish', str(args.stockfish),
                    '--sf-workers', str(args.sf_workers),
                    '--sf-depth', str(args.sf_depth),
                    '--sf-nodes', str(args.sf_nodes),
                    '--sf-override-depth', str(args.sf_override_depth),
                    '--sf-override-nodes', str(args.sf_override_nodes),
                    '--sf-disagree-threshold', str(args.sf_disagree_threshold),
                    '--top-k-q', str(args.top_k_q),
                    '--full-action-max-legal', str(args.full_action_max_legal),
                    '--chunk-size', str(args.relabel_chunk_size),
                    '--pipeline-depth', str(args.relabel_pipeline_depth),
                    '--shard-size', str(args.relabel_shard_size),
                ]
                if args.exclude_keys is not None and args.exclude_keys.exists():
                    cmd += ['--exclude-keys', str(args.exclude_keys)]
                if prior_dedup_dirs:
                    cmd += ['--extra-dedup-dir', *[str(p) for p in prior_dedup_dirs]]
                logger.log(f'=== Round {r}/{args.rounds}: Stage 2 Hybrid BT4+SF Relabel ===')
                logger.run_cmd(cmd, env=t_env)
                mpath = round_shard_dir / 'manifest.json'
                if mpath.exists():
                    mdata = json.loads(mpath.read_text())
                    rs['relabel_stats'] = mdata.get('provenance', {}).get('last_run', {})
                    rs['round_counts'] = mdata.get('counts', {})
                rs['shard_dir'] = str(round_shard_dir)
                rs['relabel_done'] = True
                _write_json_atomic(state_path, state)
            elif not rs.get('shard_dir') and round_shard_dir.exists():
                rs['shard_dir'] = str(round_shard_dir)

            if args.data_only:
                logger.log(f'=== Round {r}/{args.rounds}: data-only complete ===')
                continue

            # 3. Training
            round_train_dir = work_dir / 'train' / f'round_{r:03d}'
            if not rs.get('train_done'):
                state['current_round'] = r
                state['current_stage'] = 'train'
                state['updated_at'] = time.time()
                _write_json_atomic(state_path, state)
                round_shard_dirs = [
                    Path(state['rounds'][str(k)]['shard_dir'])
                    for k in range(1, r + 1)
                    if state['rounds'].get(str(k), {}).get('shard_dir')
                    and Path(state['rounds'][str(k)]['shard_dir']).exists()
                ]
                window_dirs: list[Path] | None = None
                if round_shard_dirs:
                    window_dirs = round_shard_dirs[-args.window_rounds:] if args.window_rounds > 0 else round_shard_dirs
                mix, max_ep = stage_training_dataset(
                    dataset_dir,
                    anchor_path,
                    selfplay_weight=args.selfplay_weight,
                    selfplay_max_epochs=args.selfplay_max_epochs,
                    window_round_dirs=window_dirs,
                    train_steps=args.train_steps,
                    effective_batch=args.effective_batch,
                    auto_cap_selfplay_weight=not args.no_auto_cap_weight,
                    last_run_provenance=rs.get('relabel_stats'),
                )
                if mix.get('selfplay_joint', 0.0) < args.selfplay_weight - 1e-4:
                    logger.log(
                        f'Auto-capped selfplay_weight from {args.selfplay_weight:.3f} to {mix["selfplay_joint"]:.3f} '
                        f'to prevent exhaustion across {args.train_steps} steps'
                    )
                logger.log(
                    f'Staged dataset mixture (window={len(window_dirs) if window_dirs else "legacy"} rounds): '
                    f'{mix} | max_epochs: {max_ep}'
                )
                status_file = round_train_dir / 'status.json'
                last_pt = round_train_dir / 'last.pt'
                can_resume = False
                if last_pt.exists() and status_file.exists():
                    try:
                        st = json.loads(status_file.read_text())
                        can_resume = 0 < int(st.get('step', 0)) < args.train_steps
                    except Exception:
                        can_resume = False

                cmd = [
                    str(args.train_python), '-m', 'scripts.train_local',
                    '--data', str(dataset_dir),
                    '--out', str(round_train_dir),
                    '--precision', args.precision,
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
                    '--label-smoothing', str(args.label_smoothing),
                    '--validate-every', str(args.validate_every),
                    '--save-every', str(args.save_every),
                    '--log-every', str(args.train_log_every),
                    '--val-limit', str(args.val_limit),
                    '--val-score-mode', str(args.val_score_mode),
                    '--seed', str(args.seed + r * 31),
                ]
                if not args.use_compile:
                    cmd.append('--no-compile')
                if can_resume:
                    cmd.append('--resume')
                else:
                    cmd += ['--init', str(state['current_ckpt'])]
                    if state.get('current_ckpt_use_ema'):
                        cmd.append('--init-ema')

                logger.log(f'=== Round {r}/{args.rounds}: Stage 3 Train ({args.train_steps} steps) ===')
                t_train_env = os.environ.copy()
                t_train_env['PYTHONUNBUFFERED'] = '1'
                logger.run_cmd(cmd, env=t_train_env)

                best_ema = round_train_dir / 'best-ema.pt'
                if best_ema.exists() and not args.prefer_last_ema:
                    next_ckpt, next_use_ema = best_ema, False
                elif last_pt.exists():
                    next_ckpt, next_use_ema = last_pt, True
                else:
                    raise FileNotFoundError(f'Training finished without best-ema.pt or last.pt in {round_train_dir}')

                rs['ckpt'] = str(next_ckpt.resolve())
                rs['ckpt_use_ema'] = next_use_ema
                rs['train_done'] = True
                _write_json_atomic(state_path, state)

            # 4. TensorRT INT8 EMA Export
            if not rs.get('export_done'):
                state['current_round'] = r
                state['current_stage'] = 'export'
                state['updated_at'] = time.time()
                _write_json_atomic(state_path, state)
                plans_dir = work_dir / 'plans'
                plans_dir.mkdir(parents=True, exist_ok=True)
                stem = f'round_{r:03d}-ema-int8'
                cmd = [
                    str(args.trt_python), '-m', 'neurochess.export',
                    '--model', str(rs['ckpt']),
                    '--out', str(plans_dir),
                    '--name', stem,
                    '--max-batch', str(max(64, int(args.batch))),
                    '--opt-batch', str(int(args.batch)),
                ]
                if rs.get('ckpt_use_ema'):
                    cmd.append('--ema')
                logger.log(f'=== Round {r}/{args.rounds}: Stage 4 Export TensorRT INT8 ===')
                logger.run_cmd(cmd, env=t_env)
                next_plan = plans_dir / f'{stem}.plan'
                if not next_plan.exists():
                    raise FileNotFoundError(f'Export failed to produce {next_plan}')
                rs['plan'] = str(next_plan.resolve())

                promote = True
                if args.gate_pairs > 0:
                    state['current_stage'] = 'gate'
                    state['updated_at'] = time.time()
                    _write_json_atomic(state_path, state)
                    duel_cmd = [
                        str(args.train_python), '-m', 'scripts.duel',
                        '--cand', str(next_plan),
                        '--base', str(state['current_plan']),
                        '--max-pairs', str(args.gate_pairs),
                        '--simulations', str(args.gate_sims),
                        '--batch', str(args.batch),
                    ]
                    gate_openings = None
                    if args.gate_openings and args.gate_openings.exists():
                        n_gate = sum(
                            1
                            for ln in args.gate_openings.read_text(encoding='utf-8').splitlines()
                            if ln.strip() and not ln.lstrip().startswith('#')
                        )
                        if n_gate >= int(args.gate_pairs):
                            gate_openings = args.gate_openings
                    if gate_openings is None and args.openings and args.openings.exists():
                        gate_openings = args.openings
                    if gate_openings is not None:
                        duel_cmd += ['--openings', str(gate_openings)]
                    if args.syzygy and args.syzygy.exists():
                        duel_cmd += ['--syzygy', str(args.syzygy)]
                    logger.log(f'=== Round {r}/{args.rounds}: Stage 5 Elo Gate ({args.gate_pairs} pairs @ {args.gate_sims} sims) ===')
                    duel_out = logger.run_cmd(duel_cmd)
                    m_score = re.search(r'Final:.*?\|\s*([0-9.]+)%', duel_out)
                    gate_score = float(m_score.group(1)) / 100.0 if m_score else 0.0
                    promote = gate_score >= float(args.gate_min_score)
                    rs['gate'] = dict(
                        score=gate_score,
                        min_score=float(args.gate_min_score),
                        pairs=int(args.gate_pairs),
                        sims=int(args.gate_sims),
                        accepted=promote,
                        base_plan=str(state['current_plan']),
                    )
                    if not promote:
                        logger.log(
                            f'Elo Gate REJECTED round_{r:03d} ({gate_score * 100:.1f}% < '
                            f'{args.gate_min_score * 100:.1f}%); retaining {state["current_plan"]}'
                        )

                rs['export_done'] = True
                if promote:
                    state['current_plan'] = rs['plan']
                    state['current_ckpt'] = rs['ckpt']
                    state['current_ckpt_use_ema'] = bool(rs['ckpt_use_ema'])
                _write_json_atomic(state_path, state)

        state['current_stage'] = 'done'
        state['updated_at'] = time.time()
        _write_json_atomic(state_path, state)
        logger.log(f'All {args.rounds} round(s) finished cleanly. Final plan={state["current_plan"]}')
    finally:
        if dashboard_server is not None:
            dashboard_server.shutdown()
            dashboard_server.server_close()
        logger.close()


if __name__ == '__main__':
    main()
