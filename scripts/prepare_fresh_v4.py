#!/usr/bin/env python3
"""Build zero-overlap ``data/fresh-v4`` dataset with Kovax BT4 distillation and fresh single-pass corpora."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.records import DTYPE, read_npy_header
from scripts.build_iron_gate import (
    DEFAULT_CALIBRATION,
    collect_exclusion_keys_array,
    verify_zero_overlap,
)
from scripts.convert_kovax import DEFAULT_CORPORA, DEFAULT_TEACHER, convert_kovax_dataset

V4_DEFAULT_QUOTAS: dict[str, int] = {
    'kovax_bt4': 12_000_000,
    'lichess_eval': 10_000_000,
    'lichess_games': 2_000_000,
    'chessbench': 2_000_000,
    'syzygy_local': 600_000,
    'lichess_puzzles': 600_000,
}

V4_DEFAULT_MIXTURE: dict[str, float] = {
    'kovax_bt4': 0.40,
    'lichess_eval': 0.36,
    'lichess_games': 0.08,
    'chessbench': 0.07,
    'syzygy_local': 0.055,
    'lichess_puzzles': 0.035,
}

V4_OPTIONAL_MIXTURE: dict[str, float] = {
    'lc0': 0.12,
}

V4_DEFAULT_MAX_EPOCHS: dict[str, float] = {
    'kovax_bt4': 1.0,
    'lichess_eval': 1.0,
    'lichess_games': 1.0,
    'chessbench': 1.0,
    'syzygy_local': 1.5,
    'lichess_puzzles': 1.0,
    'lc0': 1.0,
}


def _count_train_rows(source_dir: Path) -> int:
    total = 0
    for shard in sorted(source_dir.glob('train-*.npy')):
        shape, dtype = read_npy_header(shard)
        if dtype == DTYPE and len(shape) == 1:
            total += int(shape[0])
    return total


def _symlink_reused_source(src_dir: Path, dst_dir: Path) -> None:
    src_resolved = src_dir.resolve()
    if not src_resolved.exists() or not any(src_resolved.glob('train-*.npy')):
        raise FileNotFoundError(f'Reused source directory has no train-*.npy shards: {src_dir}')
    if dst_dir.is_symlink():
        if dst_dir.resolve() == src_resolved:
            return
        dst_dir.unlink()
    elif dst_dir.exists():
        if any(dst_dir.iterdir()):
            raise FileExistsError(f'Cannot symlink reused source {src_dir}; non-empty dir exists at {dst_dir}')
        dst_dir.rmdir()
    dst_dir.symlink_to(src_resolved)


def build_v4_manifest(
    out_dir: Path,
    *,
    available_sources: Sequence[str],
    puzzle_cap: float = 0.04,
    source_train_counts: dict[str, int] | None = None,
    planned_presentations: int | None = None,
) -> dict:
    """Build single-pass ``manifest.json`` enforcing ``lichess_puzzles <= puzzle_cap``."""
    base_weights = {**V4_OPTIONAL_MIXTURE, **V4_DEFAULT_MIXTURE}
    active = [s for s in available_sources if base_weights.get(s, 0.0) > 0]
    if not active:
        raise ValueError('No active V4 sources present for manifest')
    weights = {s: float(base_weights[s]) for s in active}
    tot = sum(weights.values())
    weights = {s: w / tot for s, w in weights.items()}

    caps: dict[str, float | None] = {s: (puzzle_cap if s == 'lichess_puzzles' else None) for s in active}
    if source_train_counts is not None and planned_presentations and planned_presentations > 0:
        for s in active:
            n_rows = source_train_counts.get(s)
            if n_rows is not None and n_rows > 0:
                max_ep = V4_DEFAULT_MAX_EPOCHS.get(s, 1.0)
                cap_ep = 0.98 * (float(n_rows) * float(max_ep)) / float(planned_presentations)
                caps[s] = min(caps[s], cap_ep) if caps[s] is not None else cap_ep

    for _ in range(16):
        excess = 0.0
        for k in list(weights):
            cap = caps.get(k)
            if cap is not None and weights[k] > cap:
                excess += weights[k] - cap
                weights[k] = cap
        if excess <= 1e-12:
            break
        free = {k: weights[k] for k in weights if caps.get(k) is None or weights[k] < caps[k] - 1e-12}
        if not free:
            break
        free_tot = sum(free.values())
        if free_tot <= 0.0:
            each = excess / len(free)
            for k in free:
                weights[k] += each
        else:
            for k, w in free.items():
                weights[k] += excess * (w / free_tot)

    w_sum = sum(weights.values())
    if w_sum > 0.0 and abs(w_sum - 1.0) > 1e-9:
        weights = {k: v / w_sum for k, v in weights.items()}

    if 'lichess_puzzles' in weights and weights['lichess_puzzles'] > puzzle_cap:
        excess = weights['lichess_puzzles'] - puzzle_cap
        weights['lichess_puzzles'] = puzzle_cap
        other_tot = sum(v for k, v in weights.items() if k != 'lichess_puzzles')
        if other_tot > 0:
            for k in list(weights):
                if k != 'lichess_puzzles':
                    weights[k] += excess * (weights[k] / other_tot)

    norm_w = {k: round(v, 6) for k, v in weights.items()}
    diff = round(1.0 - sum(norm_w.values()), 6)
    if diff != 0.0:
        non_puzzle = [k for k in norm_w if k != 'lichess_puzzles']
        candidates = [
            k for k in non_puzzle
            if diff < 0 or caps.get(k) is None or (norm_w[k] + diff) <= caps[k]
        ] or non_puzzle or list(norm_w)
        top_k = max(candidates, key=lambda k: norm_w[k])
        norm_w[top_k] = round(norm_w[top_k] + diff, 6)

    manifest = dict(
        schema=2,
        preset='fresh-v4',
        recommended_mixture=norm_w,
        recommended_max_epochs={s: V4_DEFAULT_MAX_EPOCHS[s] for s in norm_w},
        puzzle_cap=float(puzzle_cap),
    )
    if source_train_counts:
        manifest['train_rows'] = {s: int(source_train_counts[s]) for s in norm_w if s in source_train_counts}
    (Path(out_dir) / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def write_consolidated_exclusions(
    out_bin: Path,
    *,
    iron_gate_keys: Path | None,
    exclude_files: Sequence[Path],
    exclude_dirs: Sequence[Path],
    calibration_fen: Path | None,
) -> int:
    """Merge all prior/evaluation canonical keys into a single 16-byte-aligned binary file."""
    ex_files = list(exclude_files)
    if iron_gate_keys is not None and iron_gate_keys.exists():
        ex_files.append(iron_gate_keys)
    keys = collect_exclusion_keys_array(
        exclude_keys=ex_files,
        exclude_dirs=exclude_dirs,
        calibration_fen=calibration_fen,
    )
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_bin.with_suffix('.bin.tmp')
    if len(keys):
        with tmp.open('wb') as fh:
            keys.tofile(fh)
    else:
        tmp.write_bytes(b'')
    tmp.replace(out_bin)
    return int(len(keys))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'data/fresh-v4')
    p.add_argument('--iron-gate-keys', type=Path, default=ROOT / 'data/iron-gate-v4/exclude-keys.bin')
    p.add_argument('--allow-no-gate', action='store_true', help='Allow running without Iron Gate exclusion file')
    p.add_argument('--exclude-files', nargs='*', type=Path, default=[ROOT / 'data/fresh-v2-exclude-keys.bin'])
    p.add_argument('--exclude-dirs', nargs='*', type=Path, default=[ROOT / 'data/fresh-v2', ROOT / 'data/fresh-v3-colab'])
    p.add_argument('--exclude-bin-out', type=Path, default=ROOT / 'data/fresh-v4-exclude-keys.bin')

    p.add_argument('--quota-kovax', type=int, default=V4_DEFAULT_QUOTAS['kovax_bt4'])
    p.add_argument('--quota-lichess-eval', type=int, default=V4_DEFAULT_QUOTAS['lichess_eval'])
    p.add_argument('--quota-lichess-games', type=int, default=V4_DEFAULT_QUOTAS['lichess_games'])
    p.add_argument('--quota-chessbench', type=int, default=V4_DEFAULT_QUOTAS['chessbench'])
    p.add_argument('--quota-syzygy', type=int, default=V4_DEFAULT_QUOTAS['syzygy_local'])
    p.add_argument('--quota-lichess-puzzles', type=int, default=V4_DEFAULT_QUOTAS['lichess_puzzles'])

    p.add_argument('--kovax-teacher', default=DEFAULT_TEACHER)
    p.add_argument('--kovax-corpora', default=','.join(DEFAULT_CORPORA))
    p.add_argument('--kovax-local-dir', type=Path, default=None)
    p.add_argument('--lichess-eval-file', default=None)
    p.add_argument('--lichess-eval-skip', type=int, default=20_000_000)
    p.add_argument('--pgn-file', default=None)
    p.add_argument('--lichess-games-month', default=None, metavar='YYYY-MM',
                   help='Stream a recent monthly dump from game 0 (prefix only) instead of skipping deep into one month')
    p.add_argument('--index-cache', type=Path, default=ROOT / 'data/fresh-v4-dedup-index',
                   help='Persistent sorted dedup index; restarts only read newly added shards')
    p.add_argument('--lichess-games-skip', type=int, default=12_000_000)
    p.add_argument('--puzzle-file', default=None)
    p.add_argument('--chessbench-start-shard', type=int, default=120)
    p.add_argument('--syzygy-dir', type=Path, default=ROOT / 'data/syzygy-3-5')
    p.add_argument('--syzygy-seed', type=int, default=20261240)
    p.add_argument('--stockfish', type=Path, default=ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--sf-workers', type=int, default=12)
    p.add_argument('--keep-raw', action='store_true')
    p.add_argument(
        '--reuse-from',
        type=Path,
        default=None,
        help='Optional prior dataset dir (e.g. data/fresh-v3-colab) to symlink instead of re-downloading',
    )
    p.add_argument(
        '--reuse-sources',
        default='lichess_eval,lichess_games,chessbench,syzygy_local,lichess_puzzles',
        help='Comma-separated source subdirs to symlink from --reuse-from',
    )
    p.add_argument('--target-steps', type=int, default=10_000, help='Planned steps for capacity-aware manifest weights')
    p.add_argument('--effective-batch', type=int, default=2048, help='Planned batch size for capacity-aware manifest weights')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    if not args.allow_no_gate and not args.iron_gate_keys.exists():
        raise FileNotFoundError(
            f'Iron Gate exclusion keys not found at {args.iron_gate_keys}. '
            'Run scripts.build_iron_gate first, or pass --allow-no-gate explicitly.'
        )

    reused_sources: list[str] = []
    if args.reuse_from is not None:
        if not args.reuse_from.exists():
            raise FileNotFoundError(f'--reuse-from directory not found: {args.reuse_from}')
        reused_sources = [s.strip() for s in args.reuse_sources.split(',') if s.strip()]

    local_sources = []
    for name, q in (
        ('syzygy_local', args.quota_syzygy),
        ('lichess_eval', args.quota_lichess_eval),
        ('lichess_games', args.quota_lichess_games),
        ('lichess_puzzles', args.quota_lichess_puzzles),
        ('chessbench', args.quota_chessbench),
    ):
        if q > 0 and name not in reused_sources:
            local_sources.append(name)

    gate_keys = args.iron_gate_keys if args.iron_gate_keys.exists() else None
    if args.dry_run:
        plan = dict(
            out=str(args.out),
            iron_gate_keys=str(gate_keys) if gate_keys else None,
            reuse_from=str(args.reuse_from) if args.reuse_from else None,
            reuse_sources=reused_sources,
            local_sources=local_sources,
            quotas=dict(
                kovax_bt4=args.quota_kovax,
                lichess_eval=0 if 'lichess_eval' in reused_sources else args.quota_lichess_eval,
                lichess_games=0 if 'lichess_games' in reused_sources else args.quota_lichess_games,
                chessbench=0 if 'chessbench' in reused_sources else args.quota_chessbench,
                syzygy_local=0 if 'syzygy_local' in reused_sources else args.quota_syzygy,
                lichess_puzzles=0 if 'lichess_puzzles' in reused_sources else args.quota_lichess_puzzles,
            ),
            offsets=dict(
                lichess_eval_skip=args.lichess_eval_skip,
                lichess_games_skip=args.lichess_games_skip,
                chessbench_start_shard=args.chessbench_start_shard,
                syzygy_seed=args.syzygy_seed,
            ),
            planned_presentations=int(args.target_steps * args.effective_batch),
            recommended_mixture=V4_DEFAULT_MIXTURE,
            recommended_max_epochs=V4_DEFAULT_MAX_EPOCHS,
        )
        print(json.dumps(plan, indent=2), flush=True)
        return

    exclude_dirs = list(args.exclude_dirs)
    if args.reuse_from is not None:
        resolved_ex = {p.resolve() for p in exclude_dirs if p.exists()}
        if args.reuse_from.resolve() not in resolved_ex:
            exclude_dirs.append(args.reuse_from)

    n_ex = write_consolidated_exclusions(
        args.exclude_bin_out,
        iron_gate_keys=gate_keys,
        exclude_files=args.exclude_files,
        exclude_dirs=exclude_dirs,
        calibration_fen=DEFAULT_CALIBRATION,
    )
    print(f'[fresh-v4] Consolidated {n_ex:,} exclusion keys -> {args.exclude_bin_out}', flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.quota_kovax > 0:
        print(f'=== [fresh-v4] Converting Kovax BT4 ({args.quota_kovax:,} target) ===', flush=True)
        convert_kovax_dataset(
            args.out / 'kovax_bt4',
            quota=args.quota_kovax,
            corpora=[c.strip() for c in args.kovax_corpora.split(',') if c.strip()],
            teacher=args.kovax_teacher,
            local_dir=args.kovax_local_dir,
            exclude_keys=[args.exclude_bin_out],
            workers=args.workers,
            verify_bit_exact=True,
        )

    for src in reused_sources:
        _symlink_reused_source(args.reuse_from / src, args.out / src)
        print(f'[fresh-v4] Symlinked reused source: {args.out / src} -> {(args.reuse_from / src).resolve()}', flush=True)

    if local_sources:
        cmd = [
            sys.executable, '-m', 'scripts.prepare_local_data',
            '--out', str(args.out),
            '--sources', ','.join(local_sources),
            '--quota-syzygy', str(args.quota_syzygy),
            '--quota-lichess-eval', str(args.quota_lichess_eval),
            '--quota-lichess-games', str(args.quota_lichess_games),
            '--quota-lichess-puzzles', str(args.quota_lichess_puzzles),
            '--quota-chessbench', str(args.quota_chessbench),
            '--lichess-eval-skip', str(args.lichess_eval_skip),
            '--lichess-games-skip', str(args.lichess_games_skip),
            '--chessbench-start-shard', str(args.chessbench_start_shard),
            '--syzygy-dir', str(args.syzygy_dir),
            '--stockfish', str(args.stockfish),
            '--workers', str(args.workers),
            '--sf-workers', str(args.sf_workers),
            '--exclude-keys', str(args.exclude_bin_out),
            '--seed', str(args.syzygy_seed),
        ]
        if args.lichess_eval_file:
            cmd += ['--lichess-eval-file', args.lichess_eval_file]
        if args.pgn_file:
            cmd += ['--pgn-file', args.pgn_file]
        if args.lichess_games_month:
            cmd += ['--lichess-games-month', args.lichess_games_month]
        if args.index_cache:
            cmd += ['--index-cache', str(args.index_cache)]
        if args.puzzle_file:
            cmd += ['--puzzle-file', args.puzzle_file]
        if args.keep_raw:
            cmd.append('--keep-raw')
        subprocess.run(cmd, cwd=str(ROOT), check=True)

    available = [d.name for d in sorted(args.out.iterdir()) if d.is_dir() and any(d.glob('train-*.npy'))]
    train_counts = {s: _count_train_rows(args.out / s) for s in available}
    planned_pres = (
        int(args.target_steps * args.effective_batch)
        if (args.reuse_from is not None and args.target_steps > 0)
        else None
    )
    manifest = build_v4_manifest(
        args.out,
        available_sources=available,
        puzzle_cap=0.04,
        source_train_counts=train_counts if planned_pres is not None else None,
        planned_presentations=planned_pres,
    )
    print(f'[fresh-v4] Wrote manifest: {json.dumps(manifest)}', flush=True)

    if gate_keys is not None:
        audit = verify_zero_overlap(gate_keys, [args.out])
        print(f'[fresh-v4] Iron Gate overlap audit: {json.dumps(audit)}', flush=True)
        if audit['overlaps'] > 0:
            raise RuntimeError(f'FATAL: found {audit["overlaps"]} Iron Gate overlapping keys in {args.out}')


if __name__ == '__main__':
    main()
