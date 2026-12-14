#!/usr/bin/env python3
"""Finalize local lichess_puzzles split, fix manifests, audit keys, and build V4 manifest."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.dataset import DTYPE, read_npy_header
from scripts.build_iron_gate import verify_zero_overlap
from scripts.prepare_fresh_v4 import build_v4_manifest

SHARD_SIZE = 16384
V4_NEW = ROOT / 'data' / 'fresh-v4-new'
LOCAL_PUZZLES = ROOT / 'data' / 'fresh-v4-local-puzzles' / 'lichess_puzzles'


def count_splits(source_dir: Path) -> dict[str, int]:
    counts = {'train': 0, 'val': 0, 'test': 0}
    for split in counts:
        for shard in sorted(source_dir.glob(f'{split}-*.npy')):
            shape, dtype = read_npy_header(shard)
            if dtype == DTYPE and len(shape) == 1:
                counts[split] += int(shape[0])
    return counts


def finalize_puzzles(src_dir: Path, dst_dir: Path) -> dict[str, int]:
    """Copy local puzzle train shards and carve out 1% val + 1% test."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if (dst_dir / 'manifest.json').exists() and any(dst_dir.glob('val-*.npy')):
        print(f'[merge] lichess_puzzles already finalized at {dst_dir}', flush=True)
        return count_splits(dst_dir)

    shards = sorted(src_dir.glob('train-*.npy'))
    if not shards:
        raise FileNotFoundError(f'No train-*.npy shards in {src_dir}')

    # Copy shards 0..-2 directly; split the last shard into train tail + val + test
    # 37 shards = 606,208 rows. Last shard has 16,384 rows -> ~6,062 val, ~6,062 test, ~4,260 train tail.
    for s in shards[:-1]:
        target = dst_dir / s.name
        if not target.exists() or target.stat().st_size != s.stat().st_size:
            target.write_bytes(s.read_bytes())

    last_arr = np.load(shards[-1])
    n_total = sum(int(read_npy_header(s)[0][0]) for s in shards)
    n_val = max(1, int(round(n_total * 0.01)))
    n_test = max(1, int(round(n_total * 0.01)))
    assert len(last_arr) > n_val + n_test, f'Last shard too small ({len(last_arr)}) for val+test ({n_val + n_test})'

    n_train_tail = len(last_arr) - n_val - n_test
    np.save(dst_dir / shards[-1].name, last_arr[:n_train_tail])
    np.save(dst_dir / 'val-000000.npy', last_arr[n_train_tail:n_train_tail + n_val])
    np.save(dst_dir / 'test-000000.npy', last_arr[n_train_tail + n_val:])

    counts = count_splits(dst_dir)
    manifest = {
        'schema': 2,
        'counts': counts,
        'row_bytes': int(DTYPE.itemsize),
        'provenance': {
            'source': 'lichess_puzzles',
            'stockfish': True,
            'sf_nodes': 50000,
            'sf_multipv': 4,
        },
    }
    (dst_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'[merge] Finalized lichess_puzzles: {counts}', flush=True)
    return counts


def refresh_games_manifest(games_dir: Path) -> dict[str, int]:
    counts = count_splits(games_dir)
    mpath = games_dir / 'manifest.json'
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {'schema': 2, 'row_bytes': int(DTYPE.itemsize), 'provenance': {'source': 'lichess_games'}}
    manifest['counts'] = counts
    mpath.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'[merge] Refreshed lichess_games manifest: {counts}', flush=True)
    return counts


def audit_internal_duplicates(root_dir: Path, sources: list[str]) -> dict[str, int]:
    """Check 128-bit key uniqueness within and across all sources."""
    all_keys: list[np.ndarray] = []
    total_rows = 0
    for src in sources:
        sdir = root_dir / src
        for shard in sorted(sdir.glob('*.npy')):
            arr = np.load(shard, mmap_mode='r')
            total_rows += len(arr)
            # View 16-byte key as (uint64, uint64)
            k = np.ascontiguousarray(arr['key']).view(np.dtype([('hi', '<u8'), ('lo', '<u8')])).reshape(-1)
            all_keys.append(k)
    merged = np.concatenate(all_keys)
    merged.sort(order=['hi', 'lo'])
    dups = int(np.sum((merged[1:] == merged[:-1])))
    print(f'[audit] Internal uniqueness check: total_rows={total_rows:,}, duplicate_keys={dups:,}', flush=True)
    return {'total_rows': total_rows, 'duplicate_keys': dups}


def main() -> None:
    # 1. Symlink local kovax_bt4
    kovax_src = ROOT / 'data' / 'fresh-v4' / 'kovax_bt4'
    kovax_dst = V4_NEW / 'kovax_bt4'
    if not kovax_dst.exists():
        kovax_dst.symlink_to(kovax_src.resolve())
        print(f'[merge] Symlinked {kovax_dst} -> {kovax_src.resolve()}', flush=True)

    # 2. Finalize lichess_puzzles
    finalize_puzzles(LOCAL_PUZZLES, V4_NEW / 'lichess_puzzles')

    # 3. Refresh lichess_games manifest to include all 124 shards
    refresh_games_manifest(V4_NEW / 'lichess_games')

    # 4. Print per-source counts
    sources = ['kovax_bt4', 'lichess_eval', 'lichess_games', 'chessbench', 'syzygy_local', 'lichess_puzzles']
    train_counts: dict[str, int] = {}
    for src in sources:
        sdir = V4_NEW / src
        if not sdir.exists():
            raise FileNotFoundError(f'Missing source directory: {sdir}')
        c = count_splits(sdir)
        train_counts[src] = c['train']
        print(f'[merge] {src}: {c} (total={sum(c.values()):,})', flush=True)

    # 5. Build top-level V4 manifest
    manifest = build_v4_manifest(
        V4_NEW,
        available_sources=sources,
        puzzle_cap=0.04,
        source_train_counts=train_counts,
        planned_presentations=None,
    )
    print(f'[merge] Wrote top-level manifest: {json.dumps(manifest, indent=2)}', flush=True)

    # 6. Audit internal duplicates & Iron Gate / prior exclusions
    dup_stats = audit_internal_duplicates(V4_NEW, sources)
    gate_keys = ROOT / 'data' / 'iron-gate-v4' / 'exclude_keys.bin'
    if gate_keys.exists():
        gate_audit = verify_zero_overlap(gate_keys, [V4_NEW])
        print(f'[audit] Iron Gate overlap: {json.dumps(gate_audit)}', flush=True)
        if gate_audit['overlaps'] > 0:
            raise RuntimeError(f'FATAL: {gate_audit["overlaps"]} Iron Gate overlaps!')

    prior_keys = ROOT / 'data' / 'colab-exclusions' / 'all-prior-keys.bin'
    if prior_keys.exists():
        prior_audit = verify_zero_overlap(prior_keys, [V4_NEW])
        print(f'[audit] Prior v2/v3/eval overlap: {json.dumps(prior_audit)}', flush=True)

    print('[merge] ALL DONE!', flush=True)


if __name__ == '__main__':
    main()
