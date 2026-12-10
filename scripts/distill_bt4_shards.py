#!/usr/bin/env python3
"""High-throughput vectorized Lc0 BT4 shard distiller (train-only, zero val/test leakage).

Two distillation modes over existing ``train-*.npy`` shards:
  - ``eval_policy``: Distill BT4's positional policy onto Stockfish-evaluated datasets
    (``lichess_eval``, ``lichess_games``, ``lichess_puzzles``) while preserving
    Stockfish Q/WDL and guarding against tactical blunders.
  - ``lc0_q``: Distill BT4's policy, WDL (when consistent), and batched 1-ply Q values
    for the top-K candidate moves onto sparse ``lc0`` shards while anchoring
    existing MCTS Q targets.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.dataset import FLAG_FULL_ACTION, ShardWriter, read_npy_header
from neurochess.encoding import PROMOTIONS
from neurochess.lc0_decode import LC0_MOVE_TO_IDX
from neurochess.lc0_teacher import _encode_child_from_suffix, _encode_child_suffix_91
from scripts.build_openings import decode_board_from_row

DEFAULT_LC0_PLAN = ROOT / 'local/lc0/bt4-5000000-fp16.plan'

_KING_E1_STM_ID_OO = ((4 * 64 + 6) * 5) + 0   # e1g1 -> 1310
_KING_E1_STM_ID_OOO = ((4 * 64 + 2) * 5) + 0  # e1c1 -> 1290
_LC0_IDX_E1H1 = LC0_MOVE_TO_IDX['e1h1']
_LC0_IDX_E1A1 = LC0_MOVE_TO_IDX['e1a1']


def build_move_id_to_lc0_lut() -> np.ndarray:
    """Build a 20,480-entry lookup table mapping NeuroChess ``move_id`` to Lc0's 1,858-way index."""
    lut = np.full(64 * 64 * 5, -1, dtype=np.int32)
    promo_suffix = ('', '', 'b', 'r', 'q')
    for from_sq in range(64):
        f_name = chess.square_name(from_sq)
        for to_sq in range(64):
            t_name = chess.square_name(to_sq)
            base_uci = f_name + t_name
            base_mid = (from_sq * 64 + to_sq) * 5
            for p_idx in range(5):
                idx = LC0_MOVE_TO_IDX.get(base_uci + promo_suffix[p_idx], -1)
                lut[base_mid + p_idx] = idx
    return lut


def encode_rows_to_lc0_planes(tokens: np.ndarray, meta: np.ndarray) -> np.ndarray:
    """Vectorized encoding of ``DTYPE`` ``(tokens, meta)`` batches to Lc0 ``(B, 112, 8, 8)`` planes.

    Bit-exact with ``encode_lc0_classic_112([decode_board_from_row(tokens[i], meta[i])])``.
    """
    b = int(tokens.shape[0])
    planes = np.zeros((b, 112, 8, 8), dtype=np.float32)
    if b == 0:
        return planes

    tok = tokens.reshape(b, 8, 8)
    frame = np.zeros((b, 13, 8, 8), dtype=np.float32)
    for piece_tok in range(1, 13):
        frame[:, piece_tok - 1] = (tok == piece_tok)

    for offset in range(8):
        planes[:, offset * 13:(offset + 1) * 13] = frame

    # encoding.py meta[0..3] = [k_us, q_us, k_them, q_them], whereas Lc0 planes 104..107 = [q_us, k_us, q_them, k_them].
    planes[:, 104] = (meta[:, 1] > 0.5)[:, None, None]
    planes[:, 105] = (meta[:, 0] > 0.5)[:, None, None]
    planes[:, 106] = (meta[:, 3] > 0.5)[:, None, None]
    planes[:, 107] = (meta[:, 2] > 0.5)[:, None, None]
    planes[:, 108] = (meta[:, 9] < 0.5)[:, None, None]
    # planes[:, 109] stays 0.0 (matching decode_board_from_row halfmove_clock=0); 110 stays 0.0.
    planes[:, 111] = 1.0
    return planes


def extract_row_bt4_policy(
    row_tokens: np.ndarray,
    row_moves: np.ndarray,
    bt4_pol_vec: np.ndarray,
    lut: np.ndarray,
    is_probabilities: bool = False,
) -> tuple[np.ndarray, int]:
    """Extract normalized BT4 move probabilities aligned to ``row_moves[:n]``."""
    n = int((row_moves >= 0).sum())
    if n <= 0:
        return np.zeros((0,), dtype=np.float64), 0

    mids = row_moves[:n].astype(np.int64, copy=False)
    lc0_idxs = lut[mids].copy()
    if int(row_tokens[4]) == 6:
        # STM king on e1: e1g1/e1c1 legal move IDs in standard chess are castling -> Lc0 e1h1/e1a1.
        lc0_idxs[mids == _KING_E1_STM_ID_OO] = _LC0_IDX_E1H1
        lc0_idxs[mids == _KING_E1_STM_ID_OOO] = _LC0_IDX_E1A1

    valid = lc0_idxs >= 0
    safe_idx = np.where(valid, lc0_idxs, 0)
    raw = bt4_pol_vec[safe_idx].astype(np.float64)

    if is_probabilities:
        probs = np.where(valid, np.clip(raw, 0.0, None), 0.0)
        s = float(probs.sum())
        if s > 0.0:
            probs /= s
        else:
            probs = np.full(n, 1.0 / n, dtype=np.float64)
        return probs, n

    scores = np.where(valid, raw, -1e9)
    mx = float(scores.max())
    ex = np.exp(np.clip(scores - mx, -80.0, 0.0))
    ex_sum = float(ex.sum())
    probs = (ex / ex_sum) if ex_sum > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)
    return probs, n


def fuse_eval_policy_row(
    row: np.ndarray,
    bt4_p: np.ndarray,
    bt4_wdl: np.ndarray,
    *,
    puzzle_mode: bool = False,
    disagree_threshold: float = 0.20,
    agree_bt4_weight: float = 0.70,
    disagree_bt4_weight: float = 0.15,
    puzzle_bt4_weight: float = 0.50,
    q_drop_guard: float = 0.08,
) -> tuple[np.ndarray, bool]:
    """Blend BT4 positional policy onto an eval/game/puzzle row while preserving SF Q and WDL."""
    out = row.copy()
    n = int((row['moves'] >= 0).sum())
    if n <= 0:
        return out, True

    orig_p = np.clip(row['policy'][:n].astype(np.float64), 0.0, None)
    ps = float(orig_p.sum())
    orig_p = (orig_p / ps) if ps > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    bp = np.clip(np.asarray(bt4_p[:n], dtype=np.float64), 0.0, None)
    bs = float(bp.sum())
    bp = (bp / bs) if bs > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    bwdl = np.clip(np.asarray(bt4_wdl, dtype=np.float64), 0.0, None)
    bws = float(bwdl.sum())
    bwdl = (bwdl / bws) if bws > 0.0 else np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)

    sf_v = float(row['value'][0] - row['value'][2])
    bt_v = float(bwdl[0] - bwdl[2])
    sf_best = int(orig_p.argmax())
    bt_best = int(bp.argmax())

    if puzzle_mode:
        agreed = (bt_best == sf_best)
        w = float(puzzle_bt4_weight) if agreed else 0.0
    else:
        tactically_safe = (
            (not bool(row['qmask'][bt_best]))
            or (not bool(row['qmask'][sf_best]))
            or (float(row['q'][bt_best]) >= float(row['q'][sf_best]) - float(q_drop_guard))
        )
        agreed = (abs(bt_v - sf_v) <= float(disagree_threshold)) and tactically_safe
        w = float(agree_bt4_weight if agreed else disagree_bt4_weight)

    w = float(np.clip(w, 0.0, 1.0))
    new_p = np.clip(w * bp + (1.0 - w) * orig_p, 0.0, None)
    ns = float(new_p.sum())
    new_p = (new_p / ns) if ns > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    out['policy'] = np.float16(0.0)
    out['policy'][:n] = new_p.astype(np.float16)
    return out, bool(agreed)


def fuse_lc0_q_row(
    row: np.ndarray,
    bt4_p: np.ndarray,
    bt4_wdl: np.ndarray,
    bt4_q_slots: dict[int, float],
    *,
    disagree_threshold: float = 0.20,
    agree_bt4_policy_weight: float = 0.65,
    disagree_bt4_policy_weight: float = 0.25,
    orig_q_anchor_weight: float = 0.70,
    agree_bt4_value_weight: float = 0.50,
) -> tuple[np.ndarray, bool]:
    """Upgrade an ``lc0`` row with BT4 policy, gated WDL, and anchored 1-ply Q values."""
    out = row.copy()
    n = int((row['moves'] >= 0).sum())
    if n <= 0:
        return out, True

    orig_p = np.clip(row['policy'][:n].astype(np.float64), 0.0, None)
    ps = float(orig_p.sum())
    orig_p = (orig_p / ps) if ps > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    bp = np.clip(np.asarray(bt4_p[:n], dtype=np.float64), 0.0, None)
    bs = float(bp.sum())
    bp = (bp / bs) if bs > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    orig_wdl = np.clip(row['value'].astype(np.float64), 0.0, None)
    ows = float(orig_wdl.sum())
    orig_wdl = (orig_wdl / ows) if ows > 0.0 else np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)

    bwdl = np.clip(np.asarray(bt4_wdl, dtype=np.float64), 0.0, None)
    bws = float(bwdl.sum())
    bwdl = (bwdl / bws) if bws > 0.0 else np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)

    agreed = abs(float(bwdl[0] - bwdl[2]) - float(orig_wdl[0] - orig_wdl[2])) <= float(disagree_threshold)
    w_p = float(np.clip(agree_bt4_policy_weight if agreed else disagree_bt4_policy_weight, 0.0, 1.0))
    new_p = np.clip(w_p * bp + (1.0 - w_p) * orig_p, 0.0, None)
    ns = float(new_p.sum())
    new_p = (new_p / ns) if ns > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)
    out['policy'] = np.float16(0.0)
    out['policy'][:n] = new_p.astype(np.float16)

    if agreed:
        w_v = float(np.clip(agree_bt4_value_weight, 0.0, 1.0))
        new_wdl = np.clip(w_v * bwdl + (1.0 - w_v) * orig_wdl, 0.0, None)
        vs = float(new_wdl.sum())
        new_wdl = (new_wdl / vs) if vs > 0.0 else orig_wdl
    else:
        new_wdl = orig_wdl
    out['value'] = new_wdl.astype(np.float32)

    new_q = row['q'][:n].astype(np.float64).copy()
    new_qm = row['qmask'][:n].astype(bool).copy()
    anchor_w = float(np.clip(orig_q_anchor_weight, 0.0, 1.0))
    for slot, bq in bt4_q_slots.items():
        if not (0 <= slot < n):
            continue
        bq_c = float(np.clip(bq, -1.0, 1.0))
        if new_qm[slot]:
            new_q[slot] = anchor_w * float(new_q[slot]) + (1.0 - anchor_w) * bq_c
        else:
            new_q[slot] = bq_c
            new_qm[slot] = True

    new_q = np.clip(new_q, -1.0, 1.0)
    out['q'] = np.float16(0.0)
    out['q'][:n] = np.where(new_qm, new_q, 0.0).astype(np.float16)
    out['qmask'] = False
    out['qmask'][:n] = new_qm

    flags = int(row['flags']) & ~FLAG_FULL_ACTION
    if new_qm.all():
        flags |= FLAG_FULL_ACTION
    out['flags'] = np.uint8(flags)
    return out, bool(agreed)


def _compute_shard_quotas(lengths: Sequence[int], max_rows: int) -> list[int]:
    total = sum(lengths)
    if max_rows <= 0 or max_rows >= total:
        return list(lengths)
    exact = [max_rows * float(L) / float(total) for L in lengths]
    quotas = [min(L, int(e)) for L, e in zip(lengths, exact)]
    rem = max_rows - sum(quotas)
    if rem > 0:
        order = sorted(range(len(lengths)), key=lambda i: -(exact[i] - int(exact[i])))
        for i in order:
            if rem <= 0:
                break
            if quotas[i] < lengths[i]:
                quotas[i] += 1
                rem -= 1
    return quotas


def _iter_sampled_train_chunks(
    source_dir: Path,
    max_rows: int,
    chunk_size: int,
    seed: int,
):
    """Yield fixed-size sampled chunks exclusively from ``train-*.npy`` shards (never touching val/test)."""
    shards = sorted(source_dir.glob('train-*.npy'))
    if not shards:
        raise FileNotFoundError(f'No train-*.npy shards found in {source_dir}')
    lengths = [int(read_npy_header(p)[0][0]) for p in shards]
    quotas = _compute_shard_quotas(lengths, max_rows)
    rng = np.random.default_rng(seed)

    buf: np.ndarray | None = None
    for shard_path, length, quota in zip(shards, lengths, quotas):
        if quota <= 0:
            continue
        arr = np.load(shard_path, mmap_mode='r', allow_pickle=False)
        try:
            if quota >= length:
                picks = np.arange(length, dtype=np.int64)
            else:
                picks = np.sort(rng.choice(length, size=quota, replace=False))
            for start in range(0, len(picks), max(chunk_size, 4096)):
                piece = np.array(arr[picks[start:start + max(chunk_size, 4096)]], copy=True)
                buf = piece if buf is None else np.concatenate([buf, piece], axis=0)
                while buf is not None and len(buf) >= chunk_size:
                    yield buf[:chunk_size]
                    buf = buf[chunk_size:] if len(buf) > chunk_size else None
        finally:
            mm = getattr(arr, '_mmap', None)
            if mm is not None:
                mm.close()
    if buf is not None and len(buf) > 0:
        yield buf


def _prepare_lc0_q_chunk_children(
    rows: np.ndarray,
    bt4_probs_list: list[np.ndarray],
    top_k_q: int,
) -> tuple[list[dict[int, float]], list[np.ndarray], list[tuple[int, int]]]:
    """Decode boards and build 1-ply child planes for top-K BT4 moves on CPU."""
    q_slots_list: list[dict[int, float]] = [{} for _ in range(len(rows))]
    child_planes: list[np.ndarray] = []
    child_targets: list[tuple[int, int]] = []

    for i in range(len(rows)):
        row = rows[i]
        bp = bt4_probs_list[i]
        n = len(bp)
        if n <= 0:
            continue
        board = decode_board_from_row(row['tokens'], row['meta'])
        if board is None:
            continue
        flip = 0 if board.turn == chess.WHITE else 56
        order = np.argsort(-bp)
        cand_slots = [int(s) for s in order[:max(1, top_k_q)]]
        suffix = _encode_child_suffix_91([(board, False)], not board.turn)

        for slot in cand_slots:
            mid = int(row['moves'][slot])
            if mid < 0:
                continue
            f_sq = (mid // 320) ^ flip
            t_sq = ((mid // 5) % 64) ^ flip
            promo = PROMOTIONS[mid % 5]
            mv = chess.Move(f_sq, t_sq, promotion=promo)
            child = board.copy(stack=False)
            child.push(mv)
            if child.is_checkmate():
                q_slots_list[i][slot] = 1.0
                continue
            if child.is_stalemate() or child.is_insufficient_material():
                q_slots_list[i][slot] = 0.0
                continue
            child_planes.append(_encode_child_from_suffix(child, False, suffix))
            child_targets.append((i, slot))

    return q_slots_list, child_planes, child_targets


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Input dataset directory (train-*.npy only)')
    p.add_argument('--out', type=Path, required=True, help='Output distilled shard directory')
    p.add_argument('--mode', choices=('eval_policy', 'lc0_q'), required=True)
    p.add_argument('--lc0-plan', type=Path, default=DEFAULT_LC0_PLAN)
    p.add_argument('--max-rows', type=int, default=0, help='Stratified sample cap across train shards (0 = all)')
    p.add_argument('--chunk-size', type=int, default=128)
    p.add_argument('--shard-size', type=int, default=16384)
    p.add_argument('--seed', type=int, default=20261210)
    p.add_argument('--puzzle-mode', action='store_true', help='Require BT4 top-1 == SF top-1 before blending (eval_policy)')
    p.add_argument('--top-k-q', type=int, default=5, help='Top-K BT4 moves for 1-ply Q expansion (lc0_q)')
    p.add_argument('--disagree-threshold', type=float, default=0.20)
    p.add_argument('--agree-bt4-weight', type=float, default=0.70)
    p.add_argument('--disagree-bt4-weight', type=float, default=0.15)
    p.add_argument('--puzzle-bt4-weight', type=float, default=0.50)
    p.add_argument('--q-drop-guard', type=float, default=0.08)
    p.add_argument('--agree-bt4-policy-weight', type=float, default=0.65)
    p.add_argument('--disagree-bt4-policy-weight', type=float, default=0.25)
    p.add_argument('--orig-q-anchor-weight', type=float, default=0.70)
    p.add_argument('--agree-bt4-value-weight', type=float, default=0.50)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    if not args.lc0_plan.exists():
        raise FileNotFoundError(f'Lc0 TensorRT plan not found: {args.lc0_plan}')

    from neurochess.lc0_teacher import Lc0TensorRTTeacher

    lut = build_move_id_to_lc0_lut()
    teacher = Lc0TensorRTTeacher(args.lc0_plan)
    writer = ShardWriter(args.out, shard_size=args.shard_size)

    written = 0
    agreed_count = 0
    sum_q_covered = 0
    sum_n_legal = 0
    last_logged = 0
    t0 = time.perf_counter()

    def _log_progress(force: bool = False):
        nonlocal last_logged
        if not force and written - last_logged < 16384:
            return
        last_logged = written
        el = max(1e-3, time.perf_counter() - t0)
        ag = 100.0 * agreed_count / max(1, written)
        qc = 100.0 * sum_q_covered / max(1, sum_n_legal)
        print(
            f'[distill_bt4:{args.mode}] written={written} rate={written / el:.1f} pos/s '
            f'agreed={ag:.1f}% q_cov={qc:.1f}%',
            flush=True,
        )

    try:
        if args.mode == 'eval_policy':
            macro_size = max(256, args.chunk_size * 2)
            for chunk in _iter_sampled_train_chunks(args.source, args.max_rows, macro_size, args.seed):
                planes = encode_rows_to_lc0_planes(chunk['tokens'], chunk['meta'])
                pol_vecs, wdl_vecs, _ = teacher.evaluate_planes(planes)
                for i in range(len(chunk)):
                    row = chunk[i]
                    bp, n = extract_row_bt4_policy(
                        row['tokens'], row['moves'], pol_vecs[i], lut, teacher.policy_is_probs
                    )
                    out_row, agreed = fuse_eval_policy_row(
                        row,
                        bp,
                        wdl_vecs[i],
                        puzzle_mode=args.puzzle_mode,
                        disagree_threshold=args.disagree_threshold,
                        agree_bt4_weight=args.agree_bt4_weight,
                        disagree_bt4_weight=args.disagree_bt4_weight,
                        puzzle_bt4_weight=args.puzzle_bt4_weight,
                        q_drop_guard=args.q_drop_guard,
                    )
                    writer.add('train', out_row)
                    written += 1
                    if agreed:
                        agreed_count += 1
                    sum_q_covered += int(out_row['qmask'][:n].sum())
                    sum_n_legal += n
                _log_progress()
        else:
            macro_chunk = max(1, int(args.chunk_size)) * 4
            with ThreadPoolExecutor(max_workers=2) as pool:
                for macro_rows in _iter_sampled_train_chunks(args.source, args.max_rows, macro_chunk, args.seed):
                    planes = encode_rows_to_lc0_planes(macro_rows['tokens'], macro_rows['meta'])
                    pass1_pol, pass1_wdl, _ = teacher.evaluate_planes(planes)

                    sub_chunks: list[tuple[np.ndarray, np.ndarray, list[np.ndarray]]] = []
                    for s in range(0, len(macro_rows), args.chunk_size):
                        sub_rows = macro_rows[s:s + args.chunk_size]
                        sub_wdl = pass1_wdl[s:s + args.chunk_size]
                        sub_bp = [
                            extract_row_bt4_policy(
                                sub_rows[i]['tokens'],
                                sub_rows[i]['moves'],
                                pass1_pol[s + i],
                                lut,
                                teacher.policy_is_probs,
                            )[0]
                            for i in range(len(sub_rows))
                        ]
                        sub_chunks.append((sub_rows, sub_wdl, sub_bp))

                    prep_futs: list[Future] = [
                        pool.submit(_prepare_lc0_q_chunk_children, sub_chunks[0][0], sub_chunks[0][2], args.top_k_q)
                    ] if sub_chunks else []

                    for j, (sub_rows, sub_wdl, sub_bp) in enumerate(sub_chunks):
                        q_slots_list, child_planes, child_targets = prep_futs[j].result()
                        if j + 1 < len(sub_chunks):
                            prep_futs.append(
                                pool.submit(
                                    _prepare_lc0_q_chunk_children,
                                    sub_chunks[j + 1][0],
                                    sub_chunks[j + 1][2],
                                    args.top_k_q,
                                )
                            )
                        if child_planes:
                            c_arr = np.stack(child_planes, axis=0)
                            _, child_wdl, _ = teacher.evaluate_planes(c_arr)
                            for c_idx, (pos_idx, slot) in enumerate(child_targets):
                                wc, _dc, lc = child_wdl[c_idx]
                                q_slots_list[pos_idx][slot] = float(np.clip(lc - wc, -1.0, 1.0))

                        for i in range(len(sub_rows)):
                            row = sub_rows[i]
                            n = len(sub_bp[i])
                            out_row, agreed = fuse_lc0_q_row(
                                row,
                                sub_bp[i],
                                sub_wdl[i],
                                q_slots_list[i],
                                disagree_threshold=args.disagree_threshold,
                                agree_bt4_policy_weight=args.agree_bt4_policy_weight,
                                disagree_bt4_policy_weight=args.disagree_bt4_policy_weight,
                                orig_q_anchor_weight=args.orig_q_anchor_weight,
                                agree_bt4_value_weight=args.agree_bt4_value_weight,
                            )
                            writer.add('train', out_row)
                            written += 1
                            if agreed:
                                agreed_count += 1
                            sum_q_covered += int(out_row['qmask'][:n].sum())
                            sum_n_legal += n
                        _log_progress()
    finally:
        teacher.close()

    elapsed = max(1e-3, time.perf_counter() - t0)
    provenance = dict(
        mode=args.mode,
        source=str(args.source),
        lc0_plan=str(args.lc0_plan),
        puzzle_mode=bool(args.puzzle_mode),
        top_k_q=int(args.top_k_q),
        written=written,
        agreed_rate=(agreed_count / written) if written > 0 else 0.0,
        avg_q_coverage=(sum_q_covered / max(1, sum_n_legal)),
        elapsed_sec=round(elapsed, 3),
        pos_per_sec=round(written / elapsed, 2),
        seed=int(args.seed),
    )
    writer.close(provenance=provenance)
    _log_progress(force=True)
    print(
        f'[distill_bt4:{args.mode}] DONE written={written} in {elapsed:.2f}s '
        f'({provenance["pos_per_sec"]} pos/s) -> {args.out}',
        flush=True,
    )


if __name__ == '__main__':
    main()
