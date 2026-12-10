"""Fixed-width sharded dataset, no-replacement epoch sampler, and joint P/Q/V loss."""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format
import torch
from torch.nn import functional as F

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

HEADS = ('policy', 'q', 'value')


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
            split: len(list(self.root.glob(f'{split}-*.npy')))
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


class EpochSourcePool:
    """No-replacement epoch-shuffled shard reader with resumable cursor & epoch cap."""

    def __init__(self, path: str | Path, seed: int, max_epochs: float | None = None):
        self.path = Path(path)
        self.max_epochs = max_epochs
        self.files = sorted(self.path.glob('train-*.npy'))
        if not self.files:
            raise ValueError(f'No train-*.npy shards found in {self.path}')
        self.shard_lengths: list[int] = []
        for p in self.files:
            shape, dtype = read_npy_header(p)
            if dtype != DTYPE or len(shape) != 1:
                raise ValueError(f'Incompatible shard dtype in {p}')
            self.shard_lengths.append(int(shape[0]))
        self.total = sum(self.shard_lengths)
        if self.total == 0:
            raise ValueError(f'Empty train shards in {self.path}')
        self._cur_shard_idx: int | None = None
        self._cur_array: np.ndarray | None = None
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        self.presentations = 0
        self.shard_order: list[int] = []
        self.shard_pos = 0
        self.row_order: np.ndarray | None = None
        self.row_pos = 0
        self._start_new_epoch(initial=True)

    def close(self):
        if self._cur_array is not None:
            mm = getattr(self._cur_array, '_mmap', None)
            if mm is not None:
                mm.close()
            self._cur_array = None
        self._cur_shard_idx = None

    def _open_shard(self, shard_idx: int) -> np.ndarray:
        if self._cur_shard_idx == shard_idx and self._cur_array is not None:
            return self._cur_array
        self.close()
        self._cur_array = np.load(self.files[shard_idx], mmap_mode='r', allow_pickle=False)
        self._cur_shard_idx = shard_idx
        return self._cur_array

    def _start_new_epoch(self, initial: bool = False):
        if not initial:
            self.epoch += 1
        self.shard_order = self.rng.permutation(len(self.files)).tolist()
        self.shard_pos = 0
        self._load_current_shard()

    def _load_current_shard(self):
        shard_idx = self.shard_order[self.shard_pos]
        self._open_shard(shard_idx)
        self.row_order = self.rng.permutation(self.shard_lengths[shard_idx])
        self.row_pos = 0

    @property
    def epoch_progress(self) -> float:
        return self.presentations / max(self.total, 1)

    @property
    def exhausted(self) -> bool:
        return self.max_epochs is not None and self.epoch_progress >= self.max_epochs

    def sample(self, n: int) -> np.ndarray:
        """Draw ``n`` positions sequentially from shuffled epoch order (no replacement within epoch)."""
        chunks = []
        remaining = n
        while remaining > 0:
            if self.row_pos >= len(self.row_order):
                self.shard_pos += 1
                if self.shard_pos >= len(self.shard_order):
                    self._start_new_epoch()
                else:
                    self._load_current_shard()
            arr = self._open_shard(self.shard_order[self.shard_pos])
            take = min(remaining, len(self.row_order) - self.row_pos)
            idx = self.row_order[self.row_pos:self.row_pos + take]
            chunks.append(np.array(arr[idx], copy=True))
            self.row_pos += take
            remaining -= take
        self.presentations += n
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    def state(self) -> dict:
        return dict(
            files=[str(p.name) for p in self.files],
            total=self.total,
            epoch=self.epoch,
            presentations=self.presentations,
            shard_order=list(self.shard_order),
            shard_pos=self.shard_pos,
            row_order=self.row_order.tolist() if self.row_order is not None else [],
            row_pos=self.row_pos,
            rng=self.rng.bit_generator.state,
        )

    def restore(self, s: dict):
        if [p.name for p in self.files] != s['files'] or self.total != s['total']:
            raise ValueError(f'Dataset files changed for {self.path}, cannot exact-resume')
        self.epoch = int(s['epoch'])
        self.presentations = int(s['presentations'])
        self.shard_order = list(s['shard_order'])
        self.shard_pos = int(s['shard_pos'])
        self.row_order = np.asarray(s['row_order'], dtype=np.int64)
        self.row_pos = int(s['row_pos'])
        self.rng.bit_generator.state = s['rng']
        self.close()
        if 0 <= self.shard_pos < len(self.shard_order):
            self._open_shard(self.shard_order[self.shard_pos])


def numpy_batch(rows: np.ndarray, source_name: str = '') -> dict[str, np.ndarray]:
    """Slice padded move columns to max legal moves in this microbatch."""
    n = len(rows)
    legal = rows['moves'] >= 0
    valid_count = legal.sum(-1)
    max_legal = max(1, int(valid_count.max()))
    width = next(k for k in (1, 8, 16, 32, 64, 128, 256) if k >= max_legal)
    pol = rows['policy'][:, :width].astype(np.float32)
    q = rows['q'][:, :width].astype(np.float32)
    qmask = rows['qmask'][:, :width].astype(bool)
    moves = rows['moves'][:, :width].astype(np.int32)
    flags = rows['flags']
    policy_set = (flags & FLAG_POLICY_SET) != 0
    full_action = ((flags & FLAG_FULL_ACTION) != 0) | (qmask.sum(-1) == valid_count)

    pw = (pol.sum(-1) > 0).astype(np.float32)
    # Syzygy positions where every legal move is optimal have zero policy gradient.
    optimal_count = (pol > 0).sum(-1)
    pw = np.where(policy_set & (optimal_count >= valid_count), 0.0, pw).astype(np.float32)
    qw = qmask.any(-1).astype(np.float32)
    if source_name == 'chessbench':
        qw *= 0.5
    vw = rows['value_weight'].astype(np.float32)
    return dict(
        tokens=rows['tokens'].astype(np.uint8),
        meta=rows['meta'].astype(np.float32),
        moves=moves,
        policy=pol,
        q=q,
        qmask=qmask,
        value=rows['value'].astype(np.float32),
        policy_weight=pw,
        q_weight=qw,
        value_weight=vw,
        policy_set=policy_set,
        full_action=full_action,
    )


class MultiSourceMixture:
    """Credit-balanced mixture across multiple no-replacement ``EpochSourcePool`` instances."""

    def __init__(
        self,
        data_root: str | Path,
        weights: dict[str, float],
        max_epochs: dict[str, float | None] | None = None,
        microbatch: int = 64,
        effective_batch: int = 2048,
        seed: int = 42,
        pin_memory: bool = True,
    ):
        if effective_batch % microbatch != 0:
            raise ValueError('effective_batch must be a multiple of microbatch')
        self.root = Path(data_root)
        self.micro = microbatch
        self.blocks = effective_batch // microbatch
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.base_weights = {k: float(v) for k, v in weights.items() if v > 0 and (self.root / k).exists()}
        if not self.base_weights:
            raise ValueError(f'No active sources found under {self.root} matching {list(weights)}')
        max_epochs = max_epochs or {}
        self.pools: dict[str, EpochSourcePool] = {}
        for i, name in enumerate(sorted(self.base_weights)):
            try:
                self.pools[name] = EpochSourcePool(self.root / name, seed + i * 17, max_epochs.get(name))
            except ValueError:
                self.base_weights.pop(name, None)
        if not self.pools:
            raise ValueError(f'All configured source directories under {self.root} have 0 training rows')
        self.credits = {n: 0.0 for n in self.pools}
        self.rng = np.random.default_rng(seed + 9999)

    def _effective_weights(self) -> dict[str, float]:
        active = {n: self.base_weights[n] for n, pool in self.pools.items() if not pool.exhausted}
        if not active:
            # All pools exceeded cap: ignore caps to avoid halting training abruptly.
            active = dict(self.base_weights)
        tot = sum(active.values())
        return {n: w / tot for n, w in active.items()}

    def make_update(self) -> dict:
        weights = self._effective_weights()
        counts = {n: 0 for n in weights}
        for n, w in weights.items():
            self.credits[n] += w * self.blocks
        for _ in range(self.blocks):
            chosen = max(weights, key=lambda n: self.credits[n])
            counts[chosen] += 1
            self.credits[chosen] -= 1.0

        blocks = []
        den = {h: 0.0 for h in HEADS}
        head_counts = {h: 0 for h in HEADS}
        q_actions = 0
        for name, nb in counts.items():
            if nb <= 0:
                continue
            rows = self.pools[name].sample(nb * self.micro)
            for i in range(nb):
                sub = numpy_batch(rows[i * self.micro:(i + 1) * self.micro], name)
                for h in HEADS:
                    den[h] += float(sub[h + '_weight'].sum())
                    head_counts[h] += int((sub[h + '_weight'] > 0).sum())
                q_actions += int(sub['qmask'].sum())
                tensors = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sub.items()}
                if self.pin_memory:
                    tensors = {k: v.pin_memory() for k, v in tensors.items()}
                blocks.append(dict(source=name, batch=tensors))
        self.rng.shuffle(blocks)
        return dict(
            blocks=blocks,
            denominators=den,
            head_counts=head_counts,
            q_actions=q_actions,
            source_counts={n: nb * self.micro for n, nb in counts.items()},
            source_fractions=weights,
        )

    def state(self) -> dict:
        return dict(
            pools={n: p.state() for n, p in self.pools.items()},
            credits=dict(self.credits),
            rng=self.rng.bit_generator.state,
        )

    def restore(self, s: dict):
        for n, p in self.pools.items():
            if n in s['pools']:
                p.restore(s['pools'][n])
        self.credits = dict(s['credits'])
        self.rng.bit_generator.state = s['rng']

    def close(self):
        for pool in self.pools.values():
            pool.close()


class ThreadedPrefetcher:
    """Overlap CPU batch assembly with GPU forward/backward without extra CUDA init."""

    def __init__(self, mixture: MultiSourceMixture):
        self.mixture = mixture
        self.pool = cf.ThreadPoolExecutor(max_workers=1)

    def submit(self):
        return self.pool.submit(self.mixture.make_update)

    def shutdown(self, wait: bool = True):
        self.pool.shutdown(wait=wait)


def histogram_target(target: torch.Tensor, bins: int = 128, sigma_bins: float = 0.75) -> torch.Tensor:
    edges = torch.linspace(-1.0, 1.0, bins + 1, device=target.device)
    z = (edges - target.float()[..., None]) / (math.sqrt(2.0) * sigma_bins * 2.0 / bins)
    cdf = 0.5 * (1.0 + torch.erf(z))
    mass = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)


def joint_terms(out: dict[str, torch.Tensor], b: dict[str, torch.Tensor],
                label_smoothing: float = 0.0, q_weighting: str = 'uniform') -> dict[str, torch.Tensor]:
    if q_weighting not in ('uniform', 'policy'):
        raise ValueError(f'Unsupported q_weighting: {q_weighting!r}')

    legal = b['moves'] >= 0
    qm = b['qmask'].bool() & legal
    q = b['q'].float()
    raw_policy = b['policy'].float()
    policy = raw_policy / raw_policy.sum(-1, keepdim=True).clamp_min(1e-12)

    target = histogram_target(q, out['logits'].shape[-1])
    ce = -(target * out['logits'].log_softmax(-1)).sum(-1)
    if q_weighting == 'policy':
        qm_f = qm.float()
        q_cnt = qm_f.sum(-1, keepdim=True).clamp_min(1.0)
        uniform_q = qm_f / q_cnt
        has_pol = raw_policy.sum(-1, keepdim=True) > 1e-8
        p_on_q = policy * qm_f
        p_q_sum = p_on_q.sum(-1, keepdim=True)
        use_pol = has_pol & (p_q_sum > 1e-8)
        pol_q = torch.where(use_pol, p_on_q / p_q_sum.clamp_min(1e-8), uniform_q)
        w_q = 0.5 * pol_q + 0.5 * uniform_q
        w_q = (w_q * qm_f) / (w_q * qm_f).sum(-1, keepdim=True).clamp_min(1e-8)
        qce = (ce * w_q).sum(-1)
        scalar = ((out['scalar'] - q).square() * w_q).sum(-1)
        legacy = ((out['legacy_q'] - q).square() * w_q).sum(-1)
    else:
        qce = (ce * qm).sum(-1) / qm.sum(-1).clamp_min(1)
        scalar = ((out['scalar'] - q).square() * qm).sum(-1) / qm.sum(-1).clamp_min(1)
        legacy = ((out['legacy_q'] - q).square() * qm).sum(-1) / qm.sum(-1).clamp_min(1)

    pairs = qm[:, :, None] & qm[:, None, :] & ((q[:, :, None] - q[:, None, :]) >= 0.05)
    rank = F.softplus(-(out['rank'][:, :, None] - out['rank'][:, None, :]))
    qrank = F.softplus(-5.0 * (out['q'][:, :, None] - out['q'][:, None, :]))
    ranking = ((rank + qrank) * pairs).sum((-1, -2)) / pairs.sum((-1, -2)).clamp_min(1)
    qloss = qce + 0.2 * ranking + 0.05 * scalar + 0.1 * legacy

    if label_smoothing > 0.0:
        n_legal = legal.sum(-1, keepdim=True).clamp_min(1).float()
        uniform_legal = legal.float() / n_legal
        policy_target = (1.0 - label_smoothing) * policy + label_smoothing * uniform_legal
    else:
        policy_target = policy

    lp = out['policy'].log_softmax(-1)
    ordinary = -(policy_target * lp).sum(-1)
    optimal = policy > 0
    setloss = torch.logsumexp(out['policy'], dim=-1) - torch.logsumexp(
        out['policy'].masked_fill(~optimal, -1e9), dim=-1
    )
    ploss = torch.where(b['policy_set'], setloss, ordinary)

    val_target = b['value'].float()
    if label_smoothing > 0.0:
        val_target = (1.0 - label_smoothing) * val_target + (label_smoothing / 3.0)
    vloss = -(val_target * out['value'].log_softmax(-1)).sum(-1)

    qchoice = out['q'].masked_fill(~legal, -float('inf')).argmax(-1)
    qbest = q.masked_fill(~qm, -float('inf')).max(-1).values
    regret = qbest - q.gather(1, qchoice[:, None]).squeeze(1)
    full = (qm.sum(-1) == legal.sum(-1)) & b['full_action']
    regret = torch.where(full, regret, torch.zeros_like(regret))

    return dict(
        q_regret=regret,
        full_q=full.float(),
        policy=ploss,
        q=qloss,
        value=vloss,
        q_ce=qce,
        q_rank=ranking,
        q_mae=((out['q'] - q).abs() * qm).sum(-1) / qm.sum(-1).clamp_min(1),
        policy_top1=torch.where(
            b['policy_set'],
            optimal.gather(1, out['policy'].argmax(-1, keepdim=True)).squeeze(1),
            (out['policy'].argmax(-1) == policy.argmax(-1)),
        ).float(),
        value_mae=(
            out['value'].softmax(-1)[:, 0] - out['value'].softmax(-1)[:, 2]
            - (b['value'][:, 0] - b['value'][:, 2])
        ).abs(),
    )


def weighted_loss(
    terms: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
    denominators: dict[str, float],
    head_weights: tuple[float, float, float] = (1.0, 0.5, 1.0),
) -> torch.Tensor:
    total = terms['policy'].sum() * 0.0
    for name, weight in zip(HEADS, head_weights):
        total = total + weight * (terms[name] * b[name + '_weight']).sum() / max(float(denominators[name]), 1.0)
    return total
