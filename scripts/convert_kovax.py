#!/usr/bin/env python3
"""High-speed bit-verified converter from ``NightWinkle/lc0-kovax-distill`` Parquet pairs to NeuroChess shards."""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import time
import urllib.request
from typing import Sequence

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.records import DTYPE, ShardWriter, empty_record, read_npy_header
from neurochess.lc0_decode import _PIECE_TYPES, LC0_MOVE_TO_IDX
from neurochess.lc0_teacher import lc0_move_index
from scripts.build_iron_gate import (
    KEY_DTYPE,
    _iter_npy_shards,
    collect_exclusion_keys_array,
    unique_sorted_keys,
)
from scripts.prepare_local_data import _download_file

HF_DATASET = 'NightWinkle/lc0-kovax-distill'
DEFAULT_TEACHER = 'bt4-it332-fp16'
DEFAULT_CORPORA = ('cleanvisits-bt4tf13g-v7op1', 'k2hybrid-bt4tf13g-v7op1')
ALLOWED_VARIANTS = frozenset({0, 2})  # 0=standard, 2=standard opening-book/armageddon (rejects 1=Chess960)

BASE_REQUIRED_COLS = [
    'variant',
    'planes',
    'castling_us_ooo',
    'castling_us_oo',
    'castling_them_ooo',
    'castling_them_oo',
    'side_to_move_or_enpassant',
    'rule50_count',
    'invariance_info',
    'best_q',
    'best_d',
    'played_q',
    'visits',
    'played_idx',
    'best_idx',
    'legal_moves',
    'policy',
]
BASE_OPTIONAL_COLS = ['tgt_played_child_q']
TEACHER_COLS = ['logits', 'wdl_w', 'wdl_d', 'wdl_l', 'orig_q', 'next_q']


def _hf_fetch_json(url: str) -> tuple[list[dict], str | None]:
    req = urllib.request.Request(url, headers={'User-Agent': 'curl/8.5.0'})
    with urllib.request.urlopen(req, timeout=30) as resp:
        link = resp.headers.get('Link')
        next_url = None
        if link:
            m = re.search(r'<([^>]+)>;\s*rel="next"', link)
            if m:
                next_url = m.group(1)
        return json.loads(resp.read().decode('utf-8')), next_url


def _hf_list_tree(repo_id: str, path_in_repo: str) -> list[dict]:
    url: str | None = (
        f'https://huggingface.co/api/datasets/{repo_id}/tree/main/{path_in_repo}?recursive=true'
    )
    items: list[dict] = []
    while url:
        page, url = _hf_fetch_json(url)
        items.extend(page)
    return items


def discover_remote_kovax_pairs(
    corpora: Sequence[str] = DEFAULT_CORPORA,
    teacher: str = DEFAULT_TEACHER,
    splits: Sequence[str] = ('train',),
) -> list[dict]:
    """Discover aligned ``(data, teacher)`` parquet URL pairs via public HuggingFace tree API."""
    split_set = set(splits)
    pairs: list[dict] = []
    for corpus in corpora:
        top = _hf_list_tree(HF_DATASET, f'data/{corpus}')
        for entry in top:
            if entry.get('type') != 'file':
                continue
            p = entry['path']
            if not p.endswith('.parquet'):
                continue
            prefix = f'data/{corpus}/'
            if not p.startswith(prefix):
                continue
            rel = p[len(prefix):]
            top_dir = rel.split('/', 1)[0]
            inferred_split = 'validation' if top_dir == 'validation' else ('test' if top_dir == 'test' else 'train')
            if inferred_split not in split_set:
                continue
            t_path = f'teacher/{teacher}/{corpus}/{rel}'
            pairs.append(dict(
                corpus=corpus,
                rel=rel,
                split=inferred_split,
                size=int(entry.get('size', 0)),
                base_url=f'https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{p}',
                teacher_url=f'https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{t_path}',
            ))
    return pairs


def discover_local_kovax_pairs(
    local_dir: Path,
    corpora: Sequence[str] = DEFAULT_CORPORA,
    teacher: str = DEFAULT_TEACHER,
    splits: Sequence[str] = ('train',),
) -> list[dict]:
    """Discover aligned ``(data, teacher)`` parquet paths inside a local directory."""
    local_dir = Path(local_dir)
    split_set = set(splits)
    pairs: list[dict] = []
    data_root = local_dir / 'data'
    if not data_root.exists():
        return pairs
    for corpus in corpora:
        c_dir = data_root / corpus
        if not c_dir.exists():
            continue
        for b_path in sorted(c_dir.rglob('*.parquet')):
            rel = b_path.relative_to(c_dir).as_posix()
            top_dir = rel.split('/', 1)[0]
            inferred_split = 'validation' if top_dir == 'validation' else ('test' if top_dir == 'test' else 'train')
            if inferred_split not in split_set:
                continue
            t_path = local_dir / 'teacher' / teacher / corpus / rel
            if t_path.exists():
                pairs.append(dict(
                    corpus=corpus,
                    rel=rel,
                    split=inferred_split,
                    size=b_path.stat().st_size,
                    base_path=str(b_path),
                    teacher_path=str(t_path),
                ))
    return pairs


def decode_kovax_row(
    *,
    variant: int,
    planes_bytes: bytes,
    castling_us_ooo: int,
    castling_us_oo: int,
    castling_them_ooo: int,
    castling_them_oo: int,
    stm_ep: int,
    rule50: int,
    invariance_info: int,
    best_q: float,
    best_d: float,
    played_q: float,
    visits: int,
    played_idx: int,
    best_idx: int,
    legal_moves: Sequence[int],
    mcts_policy: Sequence[float],
    teacher_logits: Sequence[float] | None,
    wdl_w: float | None,
    wdl_d: float | None,
    wdl_l: float | None,
    next_q: float | None = None,
    tgt_played_child_q: float | None = None,
    min_visits: int = 100,
    allowed_variants: frozenset[int] = ALLOWED_VARIANTS,
    teacher_policy_weight: float = 0.70,
    disagree_policy_weight: float = 0.25,
    teacher_value_weight: float = 0.50,
    disagree_threshold: float = 0.20,
    min_mass: float = 0.90,
) -> tuple[np.ndarray | None, str]:
    """Decode one aligned Kovax base+teacher row into a NeuroChess ``DTYPE`` record.

    Returns ``(row, 'ok')`` on success or ``(None, rejection_reason)`` otherwise.
    """
    if int(variant) not in allowed_variants:
        return None, 'variant'
    if (int(invariance_info) & 0x47) != 0:
        return None, 'invariance'
    if int(stm_ep) not in (0, 1):
        return None, 'stm_ep'
    if int(visits) < min_visits:
        return None, 'visits'
    if len(planes_bytes) != 832:
        return None, 'planes_len'
    if teacher_logits is None or wdl_w is None or wdl_d is None or wdl_l is None:
        return None, 'null_teacher'
    if len(teacher_logits) != len(legal_moves) or len(mcts_policy) != len(legal_moves):
        return None, 'len_mismatch'
    if not (math.isfinite(best_q) and math.isfinite(best_d)) or abs(best_q) > 1.01 or not (0.0 <= best_d <= 1.01):
        return None, 'bad_mcts_q'
    if not (math.isfinite(wdl_w) and math.isfinite(wdl_d) and math.isfinite(wdl_l)):
        return None, 'nonfinite_teacher'

    planes = struct.unpack('<104Q', planes_bytes)
    turn = chess.WHITE if int(stm_ep) == 0 else chess.BLACK
    flip = 0 if turn == chess.WHITE else 56
    board = chess.Board(None)
    board.turn = turn
    for pt_idx, pt in enumerate(_PIECE_TYPES):
        us_bb = planes[pt_idx]
        while us_bb:
            lsb = (us_bb & -us_bb).bit_length() - 1
            us_bb &= us_bb - 1
            board.set_piece_at((lsb ^ 7) ^ flip, chess.Piece(pt, turn))
        th_bb = planes[6 + pt_idx]
        while th_bb:
            lsb = (th_bb & -th_bb).bit_length() - 1
            th_bb &= th_bb - 1
            board.set_piece_at((lsb ^ 7) ^ flip, chess.Piece(pt, not turn))

    cr = 0
    if turn == chess.WHITE:
        if castling_us_oo: cr |= chess.BB_H1
        if castling_us_ooo: cr |= chess.BB_A1
        if castling_them_oo: cr |= chess.BB_H8
        if castling_them_ooo: cr |= chess.BB_A8
    else:
        if castling_us_oo: cr |= chess.BB_H8
        if castling_us_ooo: cr |= chess.BB_A8
        if castling_them_oo: cr |= chess.BB_H1
        if castling_them_ooo: cr |= chess.BB_A1
    board.castling_rights = cr
    board.halfmove_clock = int(min(int(rule50), 150))
    board.fullmove_number = 1

    # Strict standard chess castling verification (never leak FRC castling).
    if (cr & (chess.BB_H1 | chess.BB_A1)) and board.king(chess.WHITE) != chess.E1:
        return None, 'frc_castling'
    if (cr & (chess.BB_H8 | chess.BB_A8)) and board.king(chess.BLACK) != chess.E8:
        return None, 'frc_castling'
    if (cr & chess.BB_H1) and board.piece_at(chess.H1) != chess.Piece(chess.ROOK, chess.WHITE):
        return None, 'frc_castling'
    if (cr & chess.BB_A1) and board.piece_at(chess.A1) != chess.Piece(chess.ROOK, chess.WHITE):
        return None, 'frc_castling'
    if (cr & chess.BB_H8) and board.piece_at(chess.H8) != chess.Piece(chess.ROOK, chess.BLACK):
        return None, 'frc_castling'
    if (cr & chess.BB_A8) and board.piece_at(chess.A8) != chess.Piece(chess.ROOK, chess.BLACK):
        return None, 'frc_castling'

    cur_th_p, prev_th_p = planes[6], planes[19]
    if prev_th_p and cur_th_p != prev_th_p:
        diff_from = (prev_th_p & ~cur_th_p) & 0x00FF000000000000
        diff_to = (cur_th_p & ~prev_th_p) & 0x000000FF00000000
        if diff_from and diff_to and diff_from.bit_count() == 1 and diff_to.bit_count() == 1:
            f_bit = diff_from.bit_length() - 1
            t_bit = diff_to.bit_length() - 1
            if f_bit - t_bit == 16:
                board.ep_square = ((t_bit + 8) ^ 7) ^ flip
                if not board.has_legal_en_passant():
                    board.ep_square = None

    if not board.is_valid() or board.is_game_over(claim_draw=False):
        return None, 'invalid_board'

    row, legal = empty_record(board)
    n_legal = len(legal)
    if n_legal < 2:
        return None, 'few_moves'

    # Strict 1-to-1 bijection between board.legal_moves and Kovax legal_moves!
    if len(legal_moves) != n_legal:
        return None, 'legal_mismatch'
    lc0_to_pos: dict[int, int] = {}
    for pos_i, l_idx in enumerate(legal_moves):
        lc0_to_pos[int(l_idx)] = pos_i
    if len(lc0_to_pos) != n_legal:
        return None, 'legal_mismatch'

    t_logits_arr = np.asarray(teacher_logits, dtype=np.float64)
    if not np.isfinite(t_logits_arr).all():
        return None, 'nonfinite_teacher'

    lc0_to_slot: dict[int, int] = {}
    aligned_t_logits = np.empty(n_legal, dtype=np.float64)
    aligned_mcts_p = np.zeros(n_legal, dtype=np.float64)

    for slot, mv in enumerate(legal):
        l_idx = lc0_move_index(board, mv)
        if l_idx is None:
            return None, 'legal_mismatch'
        pos_i = lc0_to_pos.get(l_idx)
        if pos_i is None:
            return None, 'legal_mismatch'
        lc0_to_slot[l_idx] = slot
        aligned_t_logits[slot] = float(t_logits_arr[pos_i])
        mp_val = float(mcts_policy[pos_i])
        if math.isfinite(mp_val) and mp_val > 0.0:
            aligned_mcts_p[slot] = mp_val

    mcts_mass = float(aligned_mcts_p.sum())
    if mcts_mass < min_mass or mcts_mass <= 0.0:
        return None, 'policy_mass'
    aligned_mcts_p /= mcts_mass

    mx = float(aligned_t_logits.max())
    ex = np.exp(np.clip(aligned_t_logits - mx, -80.0, 0.0))
    ex_sum = float(ex.sum())
    if ex_sum <= 0.0:
        return None, 'nonfinite_teacher'
    aligned_t_p = ex / ex_sum

    bq = float(np.clip(best_q, -1.0, 1.0))
    bd = float(np.clip(best_d, 0.0, 1.0))
    mw = max(0.0, min(1.0, 0.5 * (1.0 + bq - bd)))
    ml = max(0.0, min(1.0, 0.5 * (1.0 - bq - bd)))
    mcts_wdl = np.array([mw, bd, ml], dtype=np.float64)
    m_ws = float(mcts_wdl.sum())
    if m_ws <= 0.0:
        return None, 'wdl_sum'
    mcts_wdl /= m_ws

    t_wdl = np.clip(np.array([wdl_w, wdl_d, wdl_l], dtype=np.float64), 0.0, None)
    t_ws = float(t_wdl.sum())
    if t_ws <= 0.0:
        return None, 'nonfinite_teacher'
    t_wdl /= t_ws

    t_v = float(t_wdl[0] - t_wdl[2])
    agreed = abs(t_v - bq) <= float(disagree_threshold)
    w_p = float(np.clip(teacher_policy_weight if agreed else disagree_policy_weight, 0.0, 1.0))
    w_v = float(np.clip(teacher_value_weight if agreed else 0.0, 0.0, 1.0))

    blended_p = np.clip(w_p * aligned_t_p + (1.0 - w_p) * aligned_mcts_p, 0.0, None)
    bp_sum = float(blended_p.sum())
    blended_p = (blended_p / bp_sum) if bp_sum > 0.0 else aligned_t_p
    row['policy'][:n_legal] = blended_p.astype(np.float16)

    blended_wdl = np.clip(w_v * t_wdl + (1.0 - w_v) * mcts_wdl, 0.0, None)
    bw_sum = float(blended_wdl.sum())
    blended_wdl = (blended_wdl / bw_sum) if bw_sum > 0.0 else mcts_wdl
    row['value'] = blended_wdl.astype(np.float32)
    row['value_weight'] = 1.0

    best_slot = lc0_to_slot.get(int(best_idx))
    if best_slot is None:
        best_slot = int(aligned_mcts_p.argmax())
    row['q'][best_slot] = bq
    row['qmask'][best_slot] = True

    if int(played_idx) != int(best_idx):
        pslot = lc0_to_slot.get(int(played_idx))
        if pslot is not None:
            cand_q: float | None = None
            if math.isfinite(played_q) and abs(played_q) <= 1.01:
                cand_q = float(np.clip(played_q, -1.0, 1.0))
                if next_q is not None and math.isfinite(next_q) and abs(next_q) <= 1.01:
                    nq = float(np.clip(next_q, -1.0, 1.0))
                    if abs(nq - cand_q) <= 0.35:
                        cand_q = 0.70 * cand_q + 0.30 * nq
            elif tgt_played_child_q is not None and math.isfinite(tgt_played_child_q) and abs(tgt_played_child_q) <= 1.01:
                cand_q = float(np.clip(tgt_played_child_q, -1.0, 1.0))
            if cand_q is not None:
                row['q'][pslot] = cand_q
                row['qmask'][pslot] = True

    return row, 'ok'


class _SeenView:
    """Set-like facade (``in`` / ``len``) over a :class:`CompactKeyRegistry`."""

    def __init__(self, reg: 'CompactKeyRegistry'):
        self._reg = reg

    def __contains__(self, key: bytes) -> bool:
        reg = self._reg
        if key in reg._recent:
            return True
        hi_v, lo_v = struct.unpack('>QQ', key)
        return reg._contains_sorted_scalar(hi_v, lo_v)

    def __len__(self) -> int:
        return len(self._reg._hi) + len(self._reg._recent)


class CompactKeyRegistry:
    """Memory-compact global canonical-board deduplicator (~16 B/key vs ~150 B Python set)."""

    def __init__(
        self,
        out_dir: Path,
        exclude_paths: Sequence[Path] | None = None,
        merge_threshold: int = 500_000,
        index_cache: Path | None = None,
    ):
        self.merge_threshold = int(merge_threshold)
        self.existing_counts: dict[str, dict[str, int]] = {}
        self.resumed_keys = 0
        self._recent: set[bytes] = set()

        resume_shards: list[Path] = []
        if out_dir.exists():
            for src_dir in sorted(out_dir.iterdir()):
                if not src_dir.is_dir() or src_dir.name.startswith('_'):
                    continue
                counts = {'train': 0, 'val': 0, 'test': 0}
                for shard in sorted(src_dir.glob('*.npy')):
                    if shard.name.endswith('.tmp.npy'):
                        continue
                    split = shard.name.split('-')[0]
                    if split not in counts:
                        continue
                    shape, dtype = read_npy_header(shard)
                    if dtype != DTYPE:
                        continue
                    counts[split] += int(shape[0])
                    self.resumed_keys += int(shape[0])
                    resume_shards.append(shard)
                self.existing_counts[src_dir.name] = counts

        all_inputs = [Path(p) for p in (exclude_paths or ()) if Path(p).exists()] + resume_shards
        if index_cache is None:
            sorted_keys = collect_exclusion_keys_array(
                exclude_keys=list(exclude_paths or ()) + resume_shards,
                calibration_fen=None,
            )
        else:
            sorted_keys = self._load_or_extend_cache(Path(index_cache), all_inputs)
        self._set_sorted(sorted_keys)
        self.seeded_exclusions = max(0, len(self._hi) - self.resumed_keys)

    @staticmethod
    def _input_signature(paths: Sequence[Path]) -> dict[str, int]:
        return {str(Path(p).resolve()): int(Path(p).stat().st_size) for p in paths}

    @staticmethod
    def _load_or_extend_cache(cache: Path, inputs: Sequence[Path]) -> np.ndarray:
        """Persistent sorted-key index so restarts only read *new* shards.

        ``<cache>.keys`` holds the sorted unique 16-byte keys; ``<cache>.json`` lists the
        input files (path -> size) already folded in. Inputs not listed (or whose size
        changed) are read and merged, then the cache is rewritten atomically. Keys from
        inputs that have since vanished stay in the index (strictly more exclusion, never less).
        """
        keys_path = cache.with_name(cache.name + '.keys')
        meta_path = cache.with_name(cache.name + '.json')
        sig = CompactKeyRegistry._input_signature(inputs)
        covered: dict[str, int] = {}
        base = np.empty(0, dtype=KEY_DTYPE)
        if keys_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                n_keys = int(meta['n_keys'])
                if keys_path.stat().st_size == n_keys * KEY_DTYPE.itemsize:
                    base = (
                        np.memmap(keys_path, dtype=KEY_DTYPE, mode='r', shape=(n_keys,))
                        if n_keys else base
                    )
                    covered = {str(k): int(v) for k, v in meta['inputs'].items()}
            except (OSError, ValueError, KeyError):
                base = np.empty(0, dtype=KEY_DTYPE)
                covered = {}
        delta = [Path(p) for p, sz in sig.items() if covered.get(p) != sz]
        if not delta and (len(base) or not sig):
            return base
        new_keys = collect_exclusion_keys_array(exclude_keys=delta, calibration_fen=None)
        merged = (
            unique_sorted_keys(np.concatenate([np.asarray(base), new_keys], dtype=KEY_DTYPE))
            if len(base) else unique_sorted_keys(new_keys)
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp_keys = keys_path.with_name(keys_path.name + '.tmp')
        with tmp_keys.open('wb') as fh:
            np.ascontiguousarray(merged).tofile(fh)
        tmp_meta = meta_path.with_name(meta_path.name + '.tmp')
        tmp_meta.write_text(
            json.dumps(dict(n_keys=int(len(merged)), inputs={**covered, **sig})), encoding='utf-8'
        )
        tmp_keys.replace(keys_path)
        tmp_meta.replace(meta_path)
        return merged

    @property
    def seen(self) -> '_SeenView':
        return _SeenView(self)

    def _set_sorted(self, arr: np.ndarray) -> None:
        if len(arr) == 0:
            self._hi = np.empty(0, dtype=np.uint64)
            self._lo = np.empty(0, dtype=np.uint64)
            self._has_hi_ties = False
            return
        self._hi = np.asarray(arr['hi'], dtype=np.uint64)
        self._lo = np.asarray(arr['lo'], dtype=np.uint64)
        self._has_hi_ties = len(self._hi) > 1 and bool(np.any(self._hi[:-1] == self._hi[1:]))

    def _contains_sorted_scalar(self, hi_v: int, lo_v: int) -> bool:
        n = len(self._hi)
        if n == 0:
            return False
        # Cast to np.uint64: passing a Python int makes NumPy cast self._hi to float64 (~230 ms & precision loss).
        idx = int(np.searchsorted(self._hi, np.uint64(hi_v), side='left'))
        if not self._has_hi_ties:
            return idx < n and int(self._hi[idx]) == hi_v and int(self._lo[idx]) == lo_v
        while idx < n and int(self._hi[idx]) == hi_v:
            if int(self._lo[idx]) == lo_v:
                return True
            idx += 1
        return False

    def _flush_recent(self) -> None:
        if not self._recent:
            return
        recent_arr = np.frombuffer(b''.join(self._recent), dtype=KEY_DTYPE).copy()
        self._recent.clear()
        if len(self._hi):
            cur = np.empty(len(self._hi), dtype=KEY_DTYPE)
            cur['hi'] = self._hi
            cur['lo'] = self._lo
            merged = unique_sorted_keys(np.concatenate([cur, recent_arr], dtype=KEY_DTYPE))
        else:
            merged = unique_sorted_keys(recent_arr)
        self._set_sorted(merged)

    def try_add(self, key_bytes: bytes) -> bool:
        if key_bytes in self._recent:
            return False
        hi_v, lo_v = struct.unpack('>QQ', key_bytes)
        if self._contains_sorted_scalar(hi_v, lo_v):
            return False
        self._recent.add(key_bytes)
        if len(self._recent) >= self.merge_threshold:
            self._flush_recent()
        return True

    def filter_new_rows(
        self,
        chunk: np.ndarray,
        max_keep: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Filter out previously seen keys (vectorized against ``_hi``/``_lo`` + ``_recent``).

        Returns ``(kept_rows_copy, deduped_count)``.
        """
        n = len(chunk)
        if n == 0 or (max_keep is not None and max_keep <= 0):
            return np.empty(0, dtype=DTYPE), 0

        raw_keys = np.ascontiguousarray(chunk['key']).tobytes()
        n_s = len(self._hi)
        if n_s:
            q = np.frombuffer(raw_keys, dtype=KEY_DTYPE)
            q_hi = np.asarray(q['hi'], dtype=np.uint64)
            q_lo = np.asarray(q['lo'], dtype=np.uint64)
            idx = np.searchsorted(self._hi, q_hi, side='left')
            if not self._has_hi_ties:
                clipped = np.minimum(idx, n_s - 1)
                hit = (idx < n_s) & (self._hi[clipped] == q_hi) & (self._lo[clipped] == q_lo)
                mask = ~hit
            else:
                right = np.searchsorted(self._hi, q_hi, side='right')
                mask = np.ones(n, dtype=bool)
                for j in np.flatnonzero(right > idx).tolist():
                    lo_v = q_lo[j]
                    if np.any(self._lo[idx[j]:right[j]] == lo_v):
                        mask[j] = False
        else:
            mask = np.ones(n, dtype=bool)

        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) == 0:
            return np.empty(0, dtype=DTYPE), n

        kept_idx: list[int] = []
        recent = self._recent
        mv = memoryview(raw_keys)
        last_inspected = 0
        for i in cand_idx.tolist():
            off = i * 16
            kb = bytes(mv[off:off + 16])
            if kb in recent:
                continue
            recent.add(kb)
            kept_idx.append(i)
            last_inspected = i + 1
            if max_keep is not None and len(kept_idx) >= max_keep:
                break
        else:
            last_inspected = n

        n_deduped = last_inspected - len(kept_idx)
        if len(recent) >= self.merge_threshold:
            self._flush_recent()
        if not kept_idx:
            return np.empty(0, dtype=DTYPE), n_deduped
        return np.array(chunk[kept_idx], copy=True), n_deduped


def _iter_aligned_table_pairs(
    pf_base,
    pf_teacher,
    read_base_cols: list[str],
    teacher_cols: list[str],
    batch_size: int = 32768,
):
    """Yield row-aligned ``(base_batch, teacher_batch)`` slices even if row-group sizes differ."""
    n_base = int(pf_base.metadata.num_rows)
    n_teach = int(pf_teacher.metadata.num_rows)
    if n_base != n_teach:
        raise ValueError(f'Row count mismatch between base ({n_base}) and teacher ({n_teach})')
    if n_base == 0:
        return

    same_rgs = (
        pf_base.num_row_groups == pf_teacher.num_row_groups
        and all(
            pf_base.metadata.row_group(i).num_rows == pf_teacher.metadata.row_group(i).num_rows
            for i in range(pf_base.num_row_groups)
        )
    )
    if same_rgs:
        for rg in range(pf_base.num_row_groups):
            tb = pf_base.read_row_group(rg, columns=read_base_cols, use_threads=False)
            tt = pf_teacher.read_row_group(rg, columns=teacher_cols, use_threads=False)
            if len(tb) > 65536:
                for off in range(0, len(tb), 65536):
                    yield tb.slice(off, 65536), tt.slice(off, 65536)
            else:
                yield tb, tt
            del tb, tt
        return

    b_iter = pf_base.iter_batches(batch_size=batch_size, columns=read_base_cols, use_threads=False)
    t_iter = pf_teacher.iter_batches(batch_size=batch_size, columns=teacher_cols, use_threads=False)
    b_cur = None
    t_cur = None
    while True:
        if b_cur is None or len(b_cur) == 0:
            b_cur = next(b_iter, None)
        if t_cur is None or len(t_cur) == 0:
            t_cur = next(t_iter, None)
        if b_cur is None and t_cur is None:
            break
        if b_cur is None or t_cur is None:
            raise ValueError('Unexpected premature EOF while aligning Parquet batches')
        take = min(len(b_cur), len(t_cur))
        yield b_cur.slice(0, take), t_cur.slice(0, take)
        b_cur = b_cur.slice(take) if take < len(b_cur) else None
        t_cur = t_cur.slice(take) if take < len(t_cur) else None


def _process_parquet_pair_worker(args: tuple) -> tuple[str, int, dict[str, int]]:
    """Convert one aligned ``(base_parquet, teacher_parquet)`` pair to a binary spool file."""
    (
        base_path,
        teacher_path,
        spool_path,
        min_visits,
        allowed_variants,
        teacher_policy_weight,
        disagree_policy_weight,
        teacher_value_weight,
        disagree_threshold,
        min_mass,
        sample_rate,
        seed,
    ) = args
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    pf_base = pq.ParquetFile(base_path)
    pf_teacher = pq.ParquetFile(teacher_path)
    avail_base = set(pf_base.schema_arrow.names)
    read_base_cols = list(BASE_REQUIRED_COLS) + [c for c in BASE_OPTIONAL_COLS if c in avail_base]
    has_child_q = 'tgt_played_child_q' in avail_base

    rng = random.Random(seed)
    stats: Counter = Counter()
    total_decoded = 0
    spool_out = Path(spool_path)
    spool_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        with spool_out.open('wb') as fh:
            for tb, tt in _iter_aligned_table_pairs(pf_base, pf_teacher, read_base_cols, TEACHER_COLS):
                d_base = tb.to_pydict()
                d_teach = tt.to_pydict()
                n = len(tb)
                stats['scanned'] += n
                buf = np.empty(n, dtype=DTYPE)
                w = 0

                variants = d_base['variant']
                planes_col = d_base['planes']
                c_u_ooo = d_base['castling_us_ooo']
                c_u_oo = d_base['castling_us_oo']
                c_t_ooo = d_base['castling_them_ooo']
                c_t_oo = d_base['castling_them_oo']
                stm_col = d_base['side_to_move_or_enpassant']
                r50_col = d_base['rule50_count']
                inv_col = d_base['invariance_info']
                bq_col = d_base['best_q']
                bd_col = d_base['best_d']
                pq_col = d_base['played_q']
                vis_col = d_base['visits']
                pi_col = d_base['played_idx']
                bi_col = d_base['best_idx']
                lm_col = d_base['legal_moves']
                mp_col = d_base['policy']
                tcq_col = d_base['tgt_played_child_q'] if has_child_q else None

                tl_col = d_teach['logits']
                tw_col = d_teach['wdl_w']
                td_col = d_teach['wdl_d']
                tl_l_col = d_teach['wdl_l']
                tnq_col = d_teach['next_q']

                for i in range(n):
                    if sample_rate < 1.0 and rng.random() > sample_rate:
                        stats['subsampled_skip'] += 1
                        continue
                    row, status = decode_kovax_row(
                        variant=variants[i],
                        planes_bytes=planes_col[i],
                        castling_us_ooo=c_u_ooo[i],
                        castling_us_oo=c_u_oo[i],
                        castling_them_ooo=c_t_ooo[i],
                        castling_them_oo=c_t_oo[i],
                        stm_ep=stm_col[i],
                        rule50=r50_col[i],
                        invariance_info=inv_col[i],
                        best_q=bq_col[i],
                        best_d=bd_col[i],
                        played_q=pq_col[i],
                        visits=vis_col[i],
                        played_idx=pi_col[i],
                        best_idx=bi_col[i],
                        legal_moves=lm_col[i],
                        mcts_policy=mp_col[i],
                        teacher_logits=tl_col[i],
                        wdl_w=tw_col[i],
                        wdl_d=td_col[i],
                        wdl_l=tl_l_col[i],
                        next_q=tnq_col[i],
                        tgt_played_child_q=(tcq_col[i] if tcq_col is not None else None),
                        min_visits=min_visits,
                        allowed_variants=allowed_variants,
                        teacher_policy_weight=teacher_policy_weight,
                        disagree_policy_weight=disagree_policy_weight,
                        teacher_value_weight=teacher_value_weight,
                        disagree_threshold=disagree_threshold,
                        min_mass=min_mass,
                    )
                    if row is None:
                        stats[f'rej_{status}'] += 1
                        continue
                    buf[w] = row
                    w += 1
                    stats['decoded'] += 1

                if w > 0:
                    buf[:w].tofile(fh)
                    total_decoded += w
                del buf, tb, tt, d_base, d_teach
    except BaseException:
        spool_out.unlink(missing_ok=True)
        raise

    return str(spool_out), total_decoded, dict(stats)


def convert_kovax_dataset(
    out_dir: Path,
    *,
    quota: int = 12_000_000,
    corpora: Sequence[str] = DEFAULT_CORPORA,
    teacher: str = DEFAULT_TEACHER,
    splits: Sequence[str] = ('train',),
    local_dir: Path | None = None,
    exclude_keys: Sequence[Path] = (),
    exclude_dirs: Sequence[Path] = (),
    min_visits: int = 100,
    allowed_variants: frozenset[int] = ALLOWED_VARIANTS,
    teacher_policy_weight: float = 0.70,
    disagree_policy_weight: float = 0.25,
    teacher_value_weight: float = 0.50,
    disagree_threshold: float = 0.20,
    min_mass: float = 0.90,
    sample_rate: float = 1.0,
    workers: int = 8,
    shard_size: int = 16384,
    keep_raw_dir: Path | None = None,
    shuffle_files: bool = True,
    seed: int = 20261215,
    verify_bit_exact: bool = False,
) -> dict:
    """Convert Kovax Parquet pairs into globally deduped NeuroChess ``DTYPE`` shards."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_ex_paths: list[Path] = [Path(p) for p in exclude_keys if Path(p).exists()]
    for d in exclude_dirs:
        raw_ex_paths.extend(_iter_npy_shards(Path(d)))

    registry = CompactKeyRegistry(out_dir.parent, raw_ex_paths)
    existing = registry.existing_counts.get(out_dir.name, {'train': 0, 'val': 0, 'test': 0})

    done_file = out_dir / 'converted_files.json'
    done_rels: set[str] = set(json.loads(done_file.read_text())) if done_file.exists() else set()

    if local_dir is not None:
        pairs = discover_local_kovax_pairs(local_dir, corpora=corpora, teacher=teacher, splits=splits)
    else:
        pairs = discover_remote_kovax_pairs(corpora=corpora, teacher=teacher, splits=splits)

    if shuffle_files:
        rng = random.Random(seed)
        rng.shuffle(pairs)

    already = sum(existing.values())
    if already >= quota:
        return dict(existing=already, added=0, total=already)

    writer = ShardWriter(out_dir, shard_size=shard_size)
    stats: Counter = Counter(existing)
    stats['existing'] = already
    added = 0
    tmp_dl_dir = keep_raw_dir or (out_dir / '_tmp_parquet')
    tmp_dl_dir.mkdir(parents=True, exist_ok=True)
    tmp_spool_dir = out_dir / '_tmp_spool'
    if tmp_spool_dir.exists():
        shutil.rmtree(tmp_spool_dir, ignore_errors=True)
    tmp_spool_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _prepare_pair_files(pair: dict) -> tuple[str, str, bool]:
        if 'base_path' in pair:
            return pair['base_path'], pair['teacher_path'], False
        safe = f'{pair["corpus"]}__{pair["rel"].replace("/", "__")}'
        b_dst = tmp_dl_dir / f'base__{safe}'
        t_dst = tmp_dl_dir / f'teacher__{safe}'
        _download_file(pair['base_url'], b_dst)
        _download_file(pair['teacher_url'], t_dst)
        return str(b_dst), str(t_dst), (keep_raw_dir is None)

    max_inflight_proc = max(1, min(workers, 8))
    dl_limit = max(3, min(max_inflight_proc, 4))
    completed_cleanly = False

    try:
        with cf.ProcessPoolExecutor(
            max_workers=max_inflight_proc,
            mp_context=mp.get_context('spawn'),
        ) as pool, cf.ThreadPoolExecutor(max_workers=min(3, dl_limit)) as dl_pool:
            dl_futures: list[tuple[dict, cf.Future]] = []
            proc_futures: list[tuple[dict, str, str, str, bool, cf.Future]] = []
            pair_iter = iter([p for p in pairs if f'{p["corpus"]}/{p["rel"]}' not in done_rels])

            def _enqueue_downloads(limit: int = dl_limit):
                while len(dl_futures) < limit:
                    try:
                        p = next(pair_iter)
                    except StopIteration:
                        break
                    dl_futures.append((p, dl_pool.submit(_prepare_pair_files, p)))

            def _drain_one_proc():
                nonlocal added
                p, bp, tp, spool_p, should_unlink, fut = proc_futures.pop(0)
                try:
                    spool_out, n_decoded, st = fut.result()
                    spool_p = spool_out
                    for k, v in st.items():
                        stats[k] += v
                    if verify_bit_exact and st.get('rej_legal_mismatch', 0) > 0:
                        raise RuntimeError(
                            f'Bit verification failed on {p["corpus"]}/{p["rel"]}: '
                            f'legal_mismatch={st["rej_legal_mismatch"]}'
                        )
                    if n_decoded > 0:
                        mm = np.memmap(spool_p, dtype=DTYPE, mode='r', shape=(n_decoded,))
                        try:
                            chunk_sz = 65_536
                            for off in range(0, n_decoded, chunk_sz):
                                rem = quota - (already + added)
                                if rem <= 0:
                                    break
                                kept, n_deduped = registry.filter_new_rows(
                                    mm[off:off + chunk_sz],
                                    max_keep=rem,
                                )
                                stats['deduped'] += n_deduped
                                if len(kept) == 0:
                                    continue
                                buckets = np.frombuffer(
                                    np.ascontiguousarray(kept['key'][:, :8]).tobytes(),
                                    dtype='<u8',
                                ) % 100
                                for i in range(len(kept)):
                                    bkt = int(buckets[i])
                                    split = 'val' if bkt == 0 else ('test' if bkt == 1 else 'train')
                                    writer.add(split, kept[i].copy())
                                    stats[split] += 1
                                added += len(kept)
                        finally:
                            mm_obj = getattr(mm, '_mmap', None)
                            del mm
                            if mm_obj is not None:
                                mm_obj.close()

                    done_rels.add(f'{p["corpus"]}/{p["rel"]}')
                    done_file.write_text(json.dumps(sorted(done_rels)))
                    el = max(1e-3, time.perf_counter() - t0)
                    print(
                        f'  [kovax] {already + added:,}/{quota:,} ({added / el:.0f} pos/s) '
                        f'| file={p["corpus"]}/{p["rel"]} decoded={st.get("decoded", 0):,} '
                        f'mismatch={stats.get("rej_legal_mismatch", 0)}',
                        flush=True,
                    )
                finally:
                    Path(spool_p).unlink(missing_ok=True)
                    if should_unlink:
                        Path(bp).unlink(missing_ok=True)
                        Path(tp).unlink(missing_ok=True)

            _enqueue_downloads()
            file_idx = 0
            while (dl_futures or proc_futures) and already + added < quota:
                if dl_futures and len(proc_futures) < max_inflight_proc:
                    p, dl_fut = dl_futures.pop(0)
                    bp, tp, should_unlink = dl_fut.result()
                    _enqueue_downloads()
                    spool_path = str(tmp_spool_dir / f'pair-{file_idx:05d}.bin')
                    w_args = (
                        bp,
                        tp,
                        spool_path,
                        min_visits,
                        allowed_variants,
                        teacher_policy_weight,
                        disagree_policy_weight,
                        teacher_value_weight,
                        disagree_threshold,
                        min_mass,
                        sample_rate,
                        seed + file_idx * 97,
                    )
                    file_idx += 1
                    proc_futures.append(
                        (p, bp, tp, spool_path, should_unlink, pool.submit(_process_parquet_pair_worker, w_args))
                    )
                elif proc_futures:
                    _drain_one_proc()
            while proc_futures and already + added < quota:
                _drain_one_proc()
            for _, bp, tp, spool_p, should_unlink, fut in proc_futures:
                fut.cancel()
                Path(spool_p).unlink(missing_ok=True)
                if should_unlink:
                    Path(bp).unlink(missing_ok=True)
                    Path(tp).unlink(missing_ok=True)
            completed_cleanly = True
    finally:
        if tmp_spool_dir.exists():
            shutil.rmtree(tmp_spool_dir, ignore_errors=True)
        if keep_raw_dir is None and tmp_dl_dir.exists():
            if completed_cleanly or not any(tmp_dl_dir.iterdir()):
                shutil.rmtree(tmp_dl_dir, ignore_errors=True)
        writer.close(provenance=dict(
            source='kovax_bt4',
            dataset=HF_DATASET,
            teacher=teacher,
            corpora=list(corpora),
            allowed_variants=sorted(allowed_variants),
            min_visits=min_visits,
            teacher_policy_weight=teacher_policy_weight,
            teacher_value_weight=teacher_value_weight,
            stats=dict(stats),
        ))

    stats['added'] = added
    stats['total'] = already + added
    return dict(stats)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='Output shard directory (e.g. data/fresh-v4/kovax_bt4)')
    p.add_argument('--quota', type=int, default=12_000_000)
    p.add_argument('--teacher', default=DEFAULT_TEACHER)
    p.add_argument('--corpora', default=','.join(DEFAULT_CORPORA))
    p.add_argument('--splits', default='train', help='Comma-separated remote/local splits (default: train)')
    p.add_argument('--local-dir', type=Path, default=None, help='Optional local Kovax directory instead of HF download')
    p.add_argument('--exclude-keys', nargs='*', type=Path, default=[])
    p.add_argument('--exclude-dirs', nargs='*', type=Path, default=[])
    p.add_argument('--min-visits', type=int, default=100)
    p.add_argument('--teacher-policy-weight', type=float, default=0.70)
    p.add_argument('--disagree-policy-weight', type=float, default=0.25)
    p.add_argument('--teacher-value-weight', type=float, default=0.50)
    p.add_argument('--disagree-threshold', type=float, default=0.20)
    p.add_argument('--sample-rate', type=float, default=1.0)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--shard-size', type=int, default=16384)
    p.add_argument('--keep-raw-dir', type=Path, default=None)
    p.add_argument('--no-shuffle', action='store_true')
    p.add_argument('--seed', type=int, default=20261215)
    p.add_argument('--verify-bit-exact', action='store_true', help='Fail immediately on any legal-move mismatch')
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    corpora = [c.strip() for c in args.corpora.split(',') if c.strip()]
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    rep = convert_kovax_dataset(
        args.out,
        quota=args.quota,
        corpora=corpora,
        teacher=args.teacher,
        splits=splits,
        local_dir=args.local_dir,
        exclude_keys=args.exclude_keys,
        exclude_dirs=args.exclude_dirs,
        min_visits=args.min_visits,
        teacher_policy_weight=args.teacher_policy_weight,
        disagree_policy_weight=args.disagree_policy_weight,
        teacher_value_weight=args.teacher_value_weight,
        disagree_threshold=args.disagree_threshold,
        sample_rate=args.sample_rate,
        workers=args.workers,
        shard_size=args.shard_size,
        keep_raw_dir=args.keep_raw_dir,
        shuffle_files=not args.no_shuffle,
        seed=args.seed,
        verify_bit_exact=args.verify_bit_exact,
    )
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
    main()
