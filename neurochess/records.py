"""Training record schema and shard writer for CPU data preparation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format

from .encoding import MAX_MOVES, encode, legal_ids, position_key

FLAG_POLICY_SET = 1
FLAG_FULL_ACTION = 2

DTYPE = np.dtype([
    ('tokens', 'u1', (64,)),
    ('meta', '<f4', (12,)),
    ('moves', '<i2', (MAX_MOVES,)),
    ('policy', '<f2', (MAX_MOVES,)),
    ('q', '<f2', (MAX_MOVES,)),
    ('qmask', '?', (MAX_MOVES,)),
    ('value', '<f4', (3,)),
    ('value_weight', '<f4'),
    ('key', 'u1', (16,)),
    ('flags', 'u1'),
])

def empty_record(board) -> tuple[np.ndarray, list]:
    """Allocate one history-masked training row and return ``(row, legal_moves)``."""
    row = np.zeros((), dtype=DTYPE)
    row['tokens'], row['meta'] = encode(board)
    row['meta'][[5, 6, 7, 10]] = 0.0  # history-free normalization
    moves, ids = legal_ids(board)
    if not moves:
        raise ValueError('Terminal positions have no legal moves')
    row['moves'] = -1
    row['moves'][:len(ids)] = ids
    row['key'] = np.frombuffer(position_key(board), dtype=np.uint8)
    row['flags'] = 0
    return row, moves


class ShardWriter:
    """Write ``train-*.npy``, ``val-*.npy``, ``test-*.npy`` fixed-width shards."""

    def __init__(self, root: str | Path, shard_size: int = 16384):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.buffers: dict[str, list[np.ndarray]] = {'train': [], 'val': [], 'test': []}
        self.counts: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
        self.shards: dict[str, int] = {
            split: sum(not path.name.endswith('.tmp.npy') for path in self.root.glob(f'{split}-*.npy'))
            for split in ('train', 'val', 'test')
        }

    def add(self, split: str, row: np.ndarray):
        self.buffers[split].append(row)
        self.counts[split] += 1
        if len(self.buffers[split]) >= self.shard_size:
            self.flush(split)

    def flush(self, split: str):
        buf = self.buffers[split]
        if not buf:
            return
        arr = np.asarray(buf, dtype=DTYPE)
        out = self.root / f'{split}-{self.shards[split]:06d}.npy'
        tmp = self.root / f'{split}-{self.shards[split]:06d}.tmp.npy'
        np.save(tmp, arr, allow_pickle=False)
        tmp.replace(out)
        self.shards[split] += 1
        buf.clear()

    def close(self, provenance: dict | None = None) -> dict:
        for split in ('train', 'val', 'test'):
            self.flush(split)
        manifest = dict(
            schema=2,
            counts=dict(self.counts),
            row_bytes=DTYPE.itemsize,
            provenance=provenance or {},
        )
        (self.root / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        return manifest


def read_npy_header(path: Path) -> tuple[tuple[int, ...], np.dtype]:
    """Read (.npy shape, dtype) without keeping an open file descriptor or mmap."""
    with path.open('rb') as f:
        ver = npy_format.read_magic(f)
        if ver == (1, 0):
            shape, _, dtype = npy_format.read_array_header_1_0(f)
        elif ver == (2, 0):
            shape, _, dtype = npy_format.read_array_header_2_0(f)
        else:
            shape, _, dtype = npy_format._read_array_header(f, ver)
    return shape, dtype


