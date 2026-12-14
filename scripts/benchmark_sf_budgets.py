#!/usr/bin/env python3
"""Controlled Stockfish labeling budget, calibration, co-blindness, and difficulty-router audit.

Samples unseen out-of-sample validation positions from ``data/v4-stage3/*/val-000000.npy``,
evaluates NeuroChess V4 Stage 3 + Lc0 BT4 + 5 clean-hash Stockfish node budgets
(plus exact ref-regret probes for any predicted move outside ref top-4), and
computes Pareto frontier, calibration drift, co-blind rates, and 5-fold CV router
performance.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import multiprocessing as mp
import multiprocessing.util as mp_util
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Sequence

import chess
import chess.engine
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.encoding import move_id, position_key
from neurochess.model import load_model
from neurochess.records import DTYPE
from neurochess.targets import score_targets
from scripts.eval_iron_gate import (
    _softmax_1d,
    compute_q_prior_logits,
    run_pytorch_model,
)

DEFAULT_DATA_DIR = ROOT / 'data/v4-stage3'
DEFAULT_V4_CKPT = ROOT / 'output/run-v4-medium-stage3/best-ema.pt'
DEFAULT_LC0_PLAN = ROOT / 'local/lc0/bt4-5000000-fp16.plan'
DEFAULT_STOCKFISH = ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2'
DEFAULT_ML_FRONTIER_PY = Path('/home/xia/code/ml_frontier/.venv/bin/python')
DEFAULT_TRT_DEPS = ROOT / 'output/puct-10x-20261031/trt-deps'

DEFAULT_COUNTS = {
    'lichess_games': 800,
    'lichess_eval': 600,
    'kovax_bt4': 500,
    'lichess_puzzles': 500,
}

SF_CONFIGS: list[tuple[str, int, int]] = [
    ('sf_20k_mp1', 20_000, 1),
    ('sf_20k_mp4', 20_000, 4),
    ('sf_60k_mp1', 60_000, 1),
    ('sf_120k_mp4', 120_000, 4),
    ('sf_ref_400k_mp4', 400_000, 4),
]

# Worker global state
_WORKER_SF: chess.engine.SimpleEngine | None = None


def _shutdown_worker_sf() -> None:
    global _WORKER_SF
    if _WORKER_SF is not None:
        try:
            _WORKER_SF.quit()
        except Exception:
            try:
                _WORKER_SF.close()
            except Exception:
                pass
        _WORKER_SF = None


def _init_worker_sf(sf_path: str) -> None:
    global _WORKER_SF
    _WORKER_SF = chess.engine.SimpleEngine.popen_uci(sf_path)
    _WORKER_SF.configure({'Threads': 1, 'Hash': 32})
    mp_util.Finalize(None, _shutdown_worker_sf, exitpriority=16)


def row_to_board(row: np.ndarray) -> chess.Board:
    """Reconstruct canonical ``chess.Board`` from a ``neurochess.records.DTYPE`` row."""
    tokens = row['tokens']
    meta = row['meta']
    white_to_move = bool(meta[9] > 0.5)
    flip = 0 if white_to_move else 56

    board = chess.Board.empty()
    board.turn = chess.WHITE if white_to_move else chess.BLACK
    for idx in range(64):
        tok = int(tokens[idx])
        if tok == 0:
            continue
        sq = idx ^ flip
        if tok <= 6:
            board.set_piece_at(sq, chess.Piece(tok, board.turn))
        else:
            board.set_piece_at(sq, chess.Piece(tok - 6, not board.turn))

    c_stm_k, c_stm_q, c_opp_k, c_opp_q = (bool(meta[i] > 0.5) for i in range(4))
    wk, wq, bk, bq = (
        (c_stm_k, c_stm_q, c_opp_k, c_opp_q)
        if white_to_move
        else (c_opp_k, c_opp_q, c_stm_k, c_stm_q)
    )
    mask = 0
    if wk:
        mask |= chess.BB_H1
    if wq:
        mask |= chess.BB_A1
    if bk:
        mask |= chess.BB_H8
    if bq:
        mask |= chess.BB_A8
    board.castling_rights = mask

    if meta[11] > 0.5:
        ep_enc = int(round(float(meta[4]) * 63.0))
        if 0 <= ep_enc < 64:
            board.ep_square = ep_enc ^ flip
    board.halfmove_clock = 0
    board.fullmove_number = 1
    return board


def sample_positions(
    data_dir: Path,
    counts: dict[str, int],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Sample stratified out-of-sample positions from ``val-000000.npy`` per source."""
    rng = random.Random(seed)
    chosen_rows: list[np.ndarray] = []
    chosen_meta: list[dict[str, Any]] = []

    for src, target_n in counts.items():
        if target_n <= 0:
            continue
        val_path = data_dir / src / 'val-000000.npy'
        if not val_path.exists():
            raise FileNotFoundError(f'Validation shard not found: {val_path}')
        arr = np.load(val_path, allow_pickle=False)
        if arr.dtype != DTYPE:
            raise ValueError(f'Unexpected dtype in {val_path}: {arr.dtype}')

        indices = list(range(len(arr)))
        rng.shuffle(indices)

        picked = 0
        for idx in indices:
            if picked >= target_n:
                break
            row = arr[idx]
            try:
                board = row_to_board(row)
                if not board.is_valid() or board.is_game_over(claim_draw=False):
                    continue
                if position_key(board) != bytes(row['key']):
                    continue
                legal_moves = list(board.legal_moves)
                if len(legal_moves) < 2:
                    continue
                n_row_moves = int((row['moves'] >= 0).sum())
                if n_row_moves != len(legal_moves):
                    continue
                id_to_uci = {move_id(mv, board.turn): mv.uci() for mv in legal_moves}
                slot_ucis = [id_to_uci[int(mid)] for mid in row['moves'][:n_row_moves]]
            except Exception:
                continue

            chosen_rows.append(row.copy())
            chosen_meta.append(
                dict(
                    index=len(chosen_meta),
                    source=src,
                    val_row_index=int(idx),
                    fen=board.fen(),
                    legal_count=len(slot_ucis),
                    piece_count=int(board.occupied.bit_count()),
                    in_check=bool(board.is_check()),
                    slot_ucis=slot_ucis,
                )
            )
            picked += 1

        if picked < target_n:
            raise RuntimeError(f'Source {src} only supplied {picked}/{target_n} valid positions')

    rows_arr = np.asarray(chosen_rows, dtype=DTYPE)
    return rows_arr, chosen_meta


def _extract_nn_features(
    pol_logits: np.ndarray,
    wdl_logits: np.ndarray,
    sample_meta: list[dict[str, Any]],
    q_preds: np.ndarray | None = None,
    prefix: str = 'v4',
) -> list[dict[str, Any]]:
    feats: list[dict[str, Any]] = []
    legal_counts = np.asarray([m['legal_count'] for m in sample_meta], dtype=np.int32)
    q_prior_logits = (
        compute_q_prior_logits(pol_logits, q_preds, legal_counts, beta=2.0)
        if q_preds is not None
        else None
    )

    for i, meta in enumerate(sample_meta):
        n = int(meta['legal_count'])
        slot_ucis = meta['slot_ucis']
        probs = _softmax_1d(pol_logits[i, :n])
        order = np.argsort(-probs, kind='stable')
        top1_idx = int(order[0])
        top1_prob = float(probs[top1_idx])
        top2_prob = float(probs[int(order[1])]) if n >= 2 else 0.0
        entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())

        wdl = _softmax_1d(wdl_logits[i])
        val = float(wdl[0] - wdl[2])

        rec: dict[str, Any] = {
            f'{prefix}_top1_uci': slot_ucis[top1_idx],
            f'{prefix}_top1_prob': top1_prob,
            f'{prefix}_top12_prob_gap': float(top1_prob - top2_prob),
            f'{prefix}_entropy': entropy,
            f'{prefix}_wdl': [float(wdl[0]), float(wdl[1]), float(wdl[2])],
            f'{prefix}_v': val,
        }
        if q_prior_logits is not None and q_preds is not None:
            qp_top1_idx = int(np.argmax(q_prior_logits[i, :n]))
            rec[f'{prefix}_q_prior_top1_uci'] = slot_ucis[qp_top1_idx]
            qv = np.clip(np.sort(q_preds[i, :n].astype(np.float64))[::-1], -1.0, 1.0)
            rec[f'{prefix}_q_top12_gap'] = float(qv[0] - qv[1]) if n >= 2 else 0.0
        feats.append(rec)
    return feats


def run_v4_predictions(
    sample_rows: np.ndarray,
    v4_ckpt: Path,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run NeuroChess V4 Stage 3 PyTorch inference and measure batch-32 GPU latency."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(v4_ckpt, device=device)
    model.eval()

    # Measure realistic batch-32 inference latency on GPU (not timed with disk I/O)
    ms_per_pos = 0.0
    if device == 'cuda' and len(sample_rows) > 0:
        if len(sample_rows) >= 32:
            chunk = sample_rows[:32]
        else:
            reps = (32 + len(sample_rows) - 1) // len(sample_rows)
            chunk = np.tile(sample_rows, reps)[:32]
        tok = torch.from_numpy(np.ascontiguousarray(chunk['tokens'])).cuda()
        met = torch.from_numpy(np.ascontiguousarray(chunk['meta'])).cuda()
        mvs = torch.from_numpy(np.ascontiguousarray(chunk['moves'].astype(np.int32))).cuda()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(5):
                model(tok, met, mvs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                model(tok, met, mvs)
            torch.cuda.synchronize()
            ms_per_pos = ((time.perf_counter() - t0) / 30.0) * 1000.0 / 32.0

    pol_logits, q_preds, wdl_logits = run_pytorch_model(
        model,
        sample_rows,
        batch_size=64,
        device=device,
        precision='bf16',
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    np.save(out_dir / 'v4_pol_logits.npy', pol_logits.astype(np.float32), allow_pickle=False)
    np.save(out_dir / 'v4_q_preds.npy', q_preds.astype(np.float32), allow_pickle=False)
    np.save(out_dir / 'v4_wdl_logits.npy', wdl_logits.astype(np.float32), allow_pickle=False)
    return pol_logits, q_preds, wdl_logits, float(ms_per_pos)


def run_lc0_bt4_subprocess(
    sample_rows_path: Path,
    lc0_plan: Path,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Lc0 BT4 TensorRT evaluation inside ml_frontier's Python environment."""
    pol_out = out_dir / 'bt4_pol_logits.npy'
    wdl_out = out_dir / 'bt4_wdl_logits.npy'
    timing_out = out_dir / 'bt4_timing.json'

    child_code = """
import json, sys, time
from pathlib import Path
sys.path.append('.venv/lib/python3.12/site-packages')
import numpy as np
import torch
from neurochess.lc0_teacher import Lc0TensorRTTeacher
from scripts.distill_bt4_shards import build_move_id_to_lc0_lut, encode_rows_to_lc0_planes, extract_row_bt4_policy

rows = np.load(sys.argv[1], allow_pickle=False)
teacher = Lc0TensorRTTeacher(Path(sys.argv[2]))
lut = build_move_id_to_lc0_lut()
n_pos = len(rows)
pol_logits = np.full((n_pos, 256), -1e9, dtype=np.float32)
wdl_logits = np.zeros((n_pos, 3), dtype=np.float32)
ms_per_pos = 0.0
try:
    if n_pos > 0:
        b32_rows = rows[:32] if n_pos >= 32 else np.tile(rows, (32 + n_pos - 1) // n_pos)[:32]
        sample_planes = encode_rows_to_lc0_planes(b32_rows['tokens'], b32_rows['meta'])
        for _ in range(5):
            teacher.evaluate_planes(sample_planes)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            teacher.evaluate_planes(sample_planes)
        torch.cuda.synchronize()
        ms_per_pos = ((time.perf_counter() - t0) / 30.0) * 1000.0 / 32.0

    for start in range(0, n_pos, 128):
        chunk = rows[start:start + 128]
        planes = encode_rows_to_lc0_planes(chunk['tokens'], chunk['meta'])
        p_vecs, w_vecs, _ = teacher.evaluate_planes(planes)
        for i in range(len(chunk)):
            r = chunk[i]
            probs, n_legal = extract_row_bt4_policy(r['tokens'], r['moves'], p_vecs[i], lut, teacher.policy_is_probs)
            if n_legal > 0:
                pol_logits[start + i, :n_legal] = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)
            wdl_logits[start + i] = np.log(np.clip(w_vecs[i], 1e-8, 1.0)).astype(np.float32)
finally:
    teacher.close()
np.save(sys.argv[3], pol_logits, allow_pickle=False)
np.save(sys.argv[4], wdl_logits, allow_pickle=False)
Path(sys.argv[5]).write_text(json.dumps({'ms_per_pos_b32': ms_per_pos}), encoding='utf-8')
"""
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{DEFAULT_TRT_DEPS}:{ROOT}'
    subprocess.run(
        [
            str(DEFAULT_ML_FRONTIER_PY),
            '-c',
            child_code,
            str(sample_rows_path),
            str(lc0_plan),
            str(pol_out),
            str(wdl_out),
            str(timing_out),
        ],
        cwd=str(ROOT),
        env=env,
        check=True,
    )
    pol_logits = np.load(pol_out, allow_pickle=False)
    wdl_logits = np.load(wdl_out, allow_pickle=False)
    timing = json.loads(timing_out.read_text(encoding='utf-8'))
    return pol_logits, wdl_logits, float(timing['ms_per_pos_b32'])


def _parse_info_pv(info: dict[str, Any], board: chess.Board) -> dict[str, Any] | None:
    pv = info.get('pv')
    score = info.get('score')
    if not pv or score is None:
        return None
    wscore = score.white()
    if wscore.is_mate():
        mate = wscore.mate()
        if mate is None or mate == 0:
            return None
        pv_dict = {'mate': int(mate)}
    else:
        cp = wscore.score()
        if cp is None:
            return None
        pv_dict = {'cp': int(cp)}
    rank, q, wdl = score_targets(pv_dict, board.turn)
    return dict(
        uci=pv[0].uci(),
        rank=float(rank),
        q=float(q),
        wdl=[float(wdl[0]), float(wdl[1]), float(wdl[2])],
        depth=int(info.get('depth', 0)),
        seldepth=int(info.get('seldepth', info.get('depth', 0))),
        nodes=int(info.get('nodes', 0)),
    )


def run_sf_trace(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    nodes: int,
    multipv: int,
) -> dict[str, Any]:
    """Run one clean-hash Stockfish search and capture final PVs + per-depth PV1 trace."""
    engine.configure({'Clear Hash': None})
    eff_mpv = max(1, min(int(multipv), board.legal_moves.count()))
    pv1_by_depth: dict[int, tuple[str, float, float, int, int]] = {}

    t0 = time.perf_counter()
    with engine.analysis(board, chess.engine.Limit(nodes=int(nodes)), multipv=eff_mpv) as analysis:
        for info in analysis:
            if (
                info.get('multipv', 1) == 1
                and 'depth' in info
                and 'pv' in info
                and 'score' in info
                and not info.get('upperbound')
                and not info.get('lowerbound')
            ):
                parsed = _parse_info_pv(info, board)
                if parsed is not None:
                    d = int(info['depth'])
                    pv1_by_depth[d] = (
                        parsed['uci'],
                        parsed['q'],
                        parsed['rank'],
                        parsed['seldepth'],
                        parsed['nodes'],
                    )
        final_infos = list(analysis.multipv)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pvs: list[dict[str, Any]] = []
    seen_ucis: set[str] = set()
    for info in final_infos:
        parsed = _parse_info_pv(info, board)
        if parsed is None or parsed['uci'] in seen_ucis:
            continue
        seen_ucis.add(parsed['uci'])
        pvs.append(parsed)

    depths = sorted(pv1_by_depth)
    if not pvs and depths:
        max_d = depths[-1]
        u, q, rank, sd, nd = pv1_by_depth[max_d]
        pvs.append(dict(uci=u, rank=rank, q=q, wdl=[], depth=max_d, seldepth=sd, nodes=nd))

    final_depth = int(pvs[0]['depth']) if pvs and pvs[0]['depth'] > 0 else (depths[-1] if depths else 0)
    final_seldepth = int(pvs[0]['seldepth']) if pvs and pvs[0]['seldepth'] > 0 else (
        pv1_by_depth[depths[-1]][3] if depths else final_depth
    )
    final_nodes = int(pvs[0]['nodes']) if pvs and pvs[0]['nodes'] > 0 else (
        pv1_by_depth[depths[-1]][4] if depths else int(nodes)
    )

    d4 = [d for d in depths if d >= 4]
    if len(d4) < 2:
        d4 = depths
    flips_all = sum(1 for a, b in zip(d4, d4[1:]) if pv1_by_depth[a][0] != pv1_by_depth[b][0])

    last3 = depths[-3:] if len(depths) >= 3 else depths
    flip_last3 = int(len({pv1_by_depth[d][0] for d in last3}) > 1) if len(last3) >= 2 else 0
    q_last3 = [pv1_by_depth[d][1] for d in last3]
    jump_last3 = float(max(q_last3) - min(q_last3)) if len(q_last3) >= 2 else 0.0
    top1_top2_q_gap = float(pvs[0]['q'] - pvs[1]['q']) if len(pvs) >= 2 else None

    return dict(
        pvs=pvs,
        final_depth=final_depth,
        final_seldepth=final_seldepth,
        seldepth_gap=max(0, final_seldepth - final_depth),
        final_nodes=final_nodes,
        elapsed_ms=float(elapsed_ms),
        bestmove_flips_all=int(flips_all),
        bestmove_flip_last3=int(flip_last3),
        score_jump_last3_q=float(jump_last3),
        top1_top2_q_gap=top1_top2_q_gap,
        depths_recorded=len(depths),
    )


def _probe_child_move_q(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    move_uci: str,
    nodes: int = 100_000,
) -> float:
    """Evaluate a move outside ref top-4 by probing the child position at 100k nodes."""
    child = board.copy(stack=False)
    child.push(child.parse_uci(move_uci))
    if child.is_checkmate():
        return 1.0
    if child.is_stalemate() or child.is_insufficient_material() or child.can_claim_fifty_moves():
        return 0.0
    engine.configure({'Clear Hash': None})
    info = engine.analyse(child, chess.engine.Limit(nodes=nodes), multipv=1)
    if isinstance(info, list):
        info = info[0]
    parsed = _parse_info_pv(info, child)
    if parsed is None:
        return 0.0
    # Child score is from child.turn's perspective (opponent), so parent STM Q is negated.
    return float(-parsed['q'])


def _process_position_task(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, item = task
    if _WORKER_SF is None:
        raise RuntimeError('Worker Stockfish engine is not initialized')
    board = chess.Board(item['fen'])
    sf_results: dict[str, Any] = {}
    for cfg_name, nodes, mpv in SF_CONFIGS:
        sf_results[cfg_name] = run_sf_trace(_WORKER_SF, board, nodes=nodes, multipv=mpv)

    ref_pvs = sf_results['sf_ref_400k_mp4']['pvs']
    ref_top4_set = {pv['uci'] for pv in ref_pvs}

    probe_candidates: set[str] = {
        item['v4_top1_uci'],
        item['v4_q_prior_top1_uci'],
        item['bt4_top1_uci'],
    }
    for cfg_name in ('sf_20k_mp1', 'sf_20k_mp4', 'sf_60k_mp1', 'sf_120k_mp4'):
        pvs = sf_results[cfg_name]['pvs']
        if pvs:
            probe_candidates.add(pvs[0]['uci'])

    extra_ref_q: dict[str, float] = {}
    for uci in sorted(probe_candidates):
        if uci and uci not in ref_top4_set:
            extra_ref_q[uci] = _probe_child_move_q(_WORKER_SF, board, uci, nodes=100_000)

    return dict(
        index=idx,
        source=item['source'],
        fen=item['fen'],
        legal_count=item['legal_count'],
        piece_count=item['piece_count'],
        in_check=item['in_check'],
        v4_top1_uci=item['v4_top1_uci'],
        v4_q_prior_top1_uci=item['v4_q_prior_top1_uci'],
        v4_top1_prob=item['v4_top1_prob'],
        v4_top12_prob_gap=item['v4_top12_prob_gap'],
        v4_entropy=item['v4_entropy'],
        v4_v=item['v4_v'],
        v4_q_top12_gap=item['v4_q_top12_gap'],
        bt4_top1_uci=item['bt4_top1_uci'],
        bt4_top1_prob=item['bt4_top1_prob'],
        bt4_top12_prob_gap=item['bt4_top12_prob_gap'],
        bt4_entropy=item['bt4_entropy'],
        bt4_v=item['bt4_v'],
        sf=sf_results,
        extra_ref_q=extra_ref_q,
    )


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-sum (Mann-Whitney U) AUROC handling ties without external dependencies."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def fit_logistic_cv_scores(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    l2: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """5-fold out-of-fold L2-regularized logistic regression probabilities (pure NumPy)."""
    n, d = X.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y > 0.5)
    neg_idx = np.flatnonzero(y <= 0.5)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds = np.zeros(n, dtype=np.int32)
    for k, idx in enumerate(pos_idx):
        folds[idx] = k % n_folds
    for k, idx in enumerate(neg_idx):
        folds[idx] = k % n_folds

    oof = np.zeros(n, dtype=np.float64)
    for fold in range(n_folds):
        tr = folds != fold
        va = folds == fold
        X_tr = X[tr]
        y_tr = y[tr].astype(np.float64)
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Z_tr = (X_tr - mu) / sd
        Z_va = (X[va] - mu) / sd

        w = np.zeros(d, dtype=np.float64)
        b = math.log(max(1e-6, y_tr.mean()) / max(1e-6, 1.0 - y_tr.mean())) if 0 < y_tr.mean() < 1 else 0.0
        for _ in range(30):
            z = np.clip(Z_tr @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y_tr
            grad_w = (Z_tr.T @ err) / len(y_tr) + (l2 / len(y_tr)) * w
            grad_b = float(err.mean())
            wt = p * (1.0 - p) + 1e-6
            H_ww = (Z_tr.T * wt) @ Z_tr / len(y_tr) + (l2 / len(y_tr)) * np.eye(d)
            H_wb = ((Z_tr.T * wt).sum(axis=1)) / len(y_tr)
            H_bb = float(wt.mean())
            H = np.zeros((d + 1, d + 1), dtype=np.float64)
            H[:d, :d] = H_ww
            H[:d, d] = H_wb
            H[d, :d] = H_wb
            H[d, d] = H_bb
            g = np.concatenate([grad_w, [grad_b]])
            try:
                step = np.linalg.solve(H + 1e-6 * np.eye(d + 1), g)
            except np.linalg.LinAlgError:
                break
            w -= step[:d]
            b -= float(step[d])
            if np.max(np.abs(step)) < 1e-6:
                break

        z_va = np.clip(Z_va @ w + b, -30.0, 30.0)
        oof[va] = 1.0 / (1.0 + np.exp(-z_va))
    return oof


def _policy_from_pvs(
    pvs: list[dict[str, Any]],
    slot_ucis: list[str],
    temperature_cp: float = 100.0,
) -> np.ndarray:
    n = len(slot_ucis)
    uci_to_idx = {u: i for i, u in enumerate(slot_ucis)}
    idxs, ranks = [], []
    for pv in pvs:
        idx = uci_to_idx.get(pv['uci'])
        if idx is not None and idx not in idxs:
            idxs.append(idx)
            ranks.append(float(pv['rank']))
    pol = np.zeros(n, dtype=np.float64)
    if idxs:
        r = np.asarray(ranks, dtype=np.float64)
        sub = np.exp(np.maximum(-80.0, (r - r.max()) / temperature_cp))
        pol[idxs] = sub / sub.sum()
    elif n > 0:
        pol[:] = 1.0 / n
    return pol


def _kl_smoothed(ref_p: np.ndarray, pred_p: np.ndarray, floor: float = 1e-4) -> float:
    p = np.clip(pred_p.astype(np.float64), floor, None)
    p /= p.sum()
    r = np.clip(ref_p.astype(np.float64), 0.0, None)
    rs = float(r.sum())
    if rs <= 0.0:
        return 0.0
    r /= rs
    mask = r > 0.0
    return float(max(0.0, (r[mask] * np.log(r[mask] / p[mask])).sum()))


def _summarize_model_records(recs: list[dict[str, Any]], is_multipv_like: bool) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {}
    ms_vals = [r['ms'] for r in recs if r.get('ms') is not None]
    mean_ms = float(sum(ms_vals) / len(ms_vals)) if ms_vals else None
    depths = [r['depth'] for r in recs if r.get('depth') is not None]
    q_maes = [r['q_mae'] for r in recs if r.get('q_mae') is not None]
    q_covs = [r['q_cov'] for r in recs if r.get('q_cov') is not None]
    kls = [r['kl'] for r in recs if r.get('kl') is not None]

    out: dict[str, Any] = dict(
        positions=n,
        ms_per_pos=round(mean_ms, 2) if mean_ms is not None else None,
        est_pos_s_64c=round(64_000.0 / mean_ms, 1) if (mean_ms and mean_ms > 0 and recs[0].get('is_cpu_sf')) else None,
        avg_depth=round(sum(depths) / len(depths), 2) if depths else None,
        top1_exact_pct=round(100.0 * sum(r['top1_exact'] for r in recs) / n, 2),
        top1_tie01_pct=round(100.0 * sum(r['regret'] <= 0.01 for r in recs) / n, 2),
        mean_regret=round(sum(r['regret'] for r in recs) / n, 5),
        blunder_10_pct=round(100.0 * sum(r['regret'] >= 0.10 for r in recs) / n, 2),
        blunder_15_pct=round(100.0 * sum(r['regret'] >= 0.15 for r in recs) / n, 2),
        val_mae=round(sum(r['abs_dv'] for r in recs) / n, 5),
        val_err_15_pct=round(100.0 * sum(r['abs_dv'] >= 0.15 for r in recs) / n, 2),
        val_err_25_pct=round(100.0 * sum(r['abs_dv'] >= 0.25 for r in recs) / n, 2),
        mean_abs_v=round(sum(abs(r['pred_v']) for r in recs) / n, 4),
        mean_signed_dv=round(sum(r['signed_dv'] for r in recs) / n, 5),
        policy_kl_vs_ref=round(sum(kls) / len(kls), 4) if kls else None,
    )
    if is_multipv_like and q_maes:
        out['q_mae_on_ref_top4'] = round(sum(q_maes) / len(q_maes), 5)
        out['ref_top4_cov_pct'] = round(100.0 * sum(q_covs) / len(q_covs), 2)
    else:
        out['q_mae_on_ref_top4'] = None
        out['ref_top4_cov_pct'] = None
    return out


def analyze_results(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Compute Frontier, Calibration, Co-Blind, and Router tables from raw artifacts."""
    meta_list = json.loads((out_dir / 'sample_meta.json').read_text(encoding='utf-8'))
    raw_lines = [
        json.loads(line)
        for line in (out_dir / 'raw_results.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    raw_lines.sort(key=lambda r: r['index'])
    if len(raw_lines) != len(meta_list):
        raise RuntimeError(f'Mismatch: {len(raw_lines)} raw rows vs {len(meta_list)} meta rows')

    v4_pol_logits = np.load(out_dir / 'v4_pol_logits.npy', allow_pickle=False)
    v4_wdl_logits = np.load(out_dir / 'v4_wdl_logits.npy', allow_pickle=False)
    bt4_pol_logits = np.load(out_dir / 'bt4_pol_logits.npy', allow_pickle=False)
    bt4_wdl_logits = np.load(out_dir / 'bt4_wdl_logits.npy', allow_pickle=False)
    timing_path = out_dir / 'nn_timing.json'
    nn_timing = json.loads(timing_path.read_text(encoding='utf-8')) if timing_path.exists() else {}

    n_pos = len(raw_lines)
    model_names = [
        'v4_stage3_policy',
        'v4_stage3_q_prior',
        'lc0_bt4',
        'sf_20k_mp4',
        'sf_20k_mp1',
        'sf_60k_mp1',
        'sf_60k_mp1_20k_mp4_hybrid',
        'sf_120k_mp4',
        'sf_ref_400k_mp4',
    ]
    multipv_models = {'sf_20k_mp4', 'sf_60k_mp1_20k_mp4_hybrid', 'sf_120k_mp4', 'sf_ref_400k_mp4'}

    model_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_src_recs: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    # Per-position arrays stored for co-blind and router benchmarks
    pos_data: list[dict[str, Any]] = []

    for i, (rec, meta) in enumerate(zip(raw_lines, meta_list)):
        n_legal = int(meta['legal_count'])
        slot_ucis = meta['slot_ucis']
        uci_to_slot = {u: s for s, u in enumerate(slot_ucis)}

        ref_sf = rec['sf']['sf_ref_400k_mp4']
        ref_pvs = ref_sf['pvs']
        ref_best_uci = ref_pvs[0]['uci']
        ref_best_q = float(ref_pvs[0]['q'])
        ref_v = ref_best_q
        ref_q_map = {pv['uci']: float(pv['q']) for pv in ref_pvs}
        ref_q_map.update({k: float(v) for k, v in rec['extra_ref_q'].items()})
        ref_policy = _policy_from_pvs(ref_pvs, slot_ucis)
        ref_top4_ucis = [pv['uci'] for pv in ref_pvs]

        v4_probs = _softmax_1d(v4_pol_logits[i, :n_legal])
        bt4_probs = _softmax_1d(bt4_pol_logits[i, :n_legal])

        def _regret(uci: str) -> float:
            q_m = ref_q_map.get(uci)
            if q_m is None:
                return 0.0
            return float(max(0.0, ref_best_q - q_m))

        # Hybrid 60k MP1 + 20k MP4 PVs
        sf60 = rec['sf']['sf_60k_mp1']
        sf20m4 = rec['sf']['sf_20k_mp4']
        hyb_pvs = [dict(sf60['pvs'][0])]
        hyb_seen = {hyb_pvs[0]['uci']}
        for pv in sf20m4['pvs']:
            if pv['uci'] not in hyb_seen:
                hyb_seen.add(pv['uci'])
                hyb_pvs.append(dict(pv))

        entries: list[tuple[str, str, float, float | None, float | None, bool, list[dict[str, Any]] | None, np.ndarray | None]] = [
            ('v4_stage3_policy', rec['v4_top1_uci'], rec['v4_v'], nn_timing.get('v4_ms_per_pos_b32'), None, False, None, v4_probs),
            ('v4_stage3_q_prior', rec['v4_q_prior_top1_uci'], rec['v4_v'], nn_timing.get('v4_ms_per_pos_b32'), None, False, None, v4_probs),
            ('lc0_bt4', rec['bt4_top1_uci'], rec['bt4_v'], nn_timing.get('bt4_ms_per_pos_b32'), None, False, None, bt4_probs),
        ]
        for sf_name in ('sf_20k_mp4', 'sf_20k_mp1', 'sf_60k_mp1', 'sf_120k_mp4', 'sf_ref_400k_mp4'):
            sf_obj = rec['sf'][sf_name]
            entries.append((
                sf_name,
                sf_obj['pvs'][0]['uci'],
                float(sf_obj['pvs'][0]['q']),
                float(sf_obj['elapsed_ms']),
                float(sf_obj['final_depth']),
                True,
                sf_obj['pvs'],
                _policy_from_pvs(sf_obj['pvs'], slot_ucis),
            ))
        entries.append((
            'sf_60k_mp1_20k_mp4_hybrid',
            hyb_pvs[0]['uci'],
            float(hyb_pvs[0]['q']),
            float(sf60['elapsed_ms'] + sf20m4['elapsed_ms']),
            float(sf60['final_depth']),
            True,
            hyb_pvs,
            _policy_from_pvs(hyb_pvs, slot_ucis),
        ))

        per_m: dict[str, dict[str, Any]] = {}
        for mname, top1_uci, pred_v, ms, depth, is_cpu_sf, pvs, pred_pol in entries:
            reg = _regret(top1_uci)
            dv = float(pred_v - ref_v)
            q_mae = None
            q_cov = None
            if mname in multipv_models and pvs is not None:
                pred_q_map = {pv['uci']: float(pv['q']) for pv in pvs}
                diffs = [abs(pred_q_map[u] - ref_q_map[u]) for u in ref_top4_ucis if u in pred_q_map]
                if diffs:
                    q_mae = float(sum(diffs) / len(diffs))
                    q_cov = float(len(diffs) / len(ref_top4_ucis))
            kl = _kl_smoothed(ref_policy, pred_pol) if pred_pol is not None else None
            r = dict(
                ms=ms,
                depth=depth,
                is_cpu_sf=is_cpu_sf,
                top1_exact=float(top1_uci == ref_best_uci),
                regret=reg,
                pred_v=float(pred_v),
                abs_dv=abs(dv),
                signed_dv=dv,
                q_mae=q_mae,
                q_cov=q_cov,
                kl=kl,
            )
            model_recs[mname].append(r)
            by_src_recs[rec['source']][mname].append(r)
            per_m[mname] = r

        def _prob_of(probs: np.ndarray, uci: str) -> float:
            s_idx = uci_to_slot.get(uci)
            return float(probs[s_idx]) if s_idx is not None else 1e-6

        pos_data.append(dict(
            source=rec['source'],
            in_check=float(rec['in_check']),
            ref_v=ref_v,
            v4_top1=rec['v4_top1_uci'],
            v4_v=float(rec['v4_v']),
            v4_entropy=float(rec['v4_entropy']),
            v4_prob_sf20m4=_prob_of(v4_probs, rec['sf']['sf_20k_mp4']['pvs'][0]['uci']),
            v4_prob_sf20m1=_prob_of(v4_probs, rec['sf']['sf_20k_mp1']['pvs'][0]['uci']),
            bt4_top1=rec['bt4_top1_uci'],
            bt4_v=float(rec['bt4_v']),
            bt4_entropy=float(rec['bt4_entropy']),
            bt4_prob_sf20m4=_prob_of(bt4_probs, rec['sf']['sf_20k_mp4']['pvs'][0]['uci']),
            bt4_prob_sf20m1=_prob_of(bt4_probs, rec['sf']['sf_20k_mp1']['pvs'][0]['uci']),
            sf_20k_mp4=dict(
                top1=rec['sf']['sf_20k_mp4']['pvs'][0]['uci'],
                v=float(rec['sf']['sf_20k_mp4']['pvs'][0]['q']),
                regret=per_m['sf_20k_mp4']['regret'],
                abs_dv=per_m['sf_20k_mp4']['abs_dv'],
                ms=per_m['sf_20k_mp4']['ms'],
                flip_last3=float(rec['sf']['sf_20k_mp4']['bestmove_flip_last3']),
                flips_all=float(rec['sf']['sf_20k_mp4']['bestmove_flips_all']),
                jump_last3=float(rec['sf']['sf_20k_mp4']['score_jump_last3_q']),
                seldepth_gap=float(rec['sf']['sf_20k_mp4']['seldepth_gap']),
                top12_gap=rec['sf']['sf_20k_mp4']['top1_top2_q_gap'],
            ),
            sf_20k_mp1=dict(
                top1=rec['sf']['sf_20k_mp1']['pvs'][0]['uci'],
                v=float(rec['sf']['sf_20k_mp1']['pvs'][0]['q']),
                regret=per_m['sf_20k_mp1']['regret'],
                abs_dv=per_m['sf_20k_mp1']['abs_dv'],
                ms=per_m['sf_20k_mp1']['ms'],
                flip_last3=float(rec['sf']['sf_20k_mp1']['bestmove_flip_last3']),
                flips_all=float(rec['sf']['sf_20k_mp1']['bestmove_flips_all']),
                jump_last3=float(rec['sf']['sf_20k_mp1']['score_jump_last3_q']),
                seldepth_gap=float(rec['sf']['sf_20k_mp1']['seldepth_gap']),
                top12_gap=None,
            ),
            sf_ref_ms=per_m['sf_ref_400k_mp4']['ms'],
        ))

    frontier = {
        mname: _summarize_model_records(model_recs[mname], mname in multipv_models)
        for mname in model_names
    }
    frontier_by_source = {
        src: {
            mname: _summarize_model_records(by_src_recs[src][mname], mname in multipv_models)
            for mname in model_names
        }
        for src in sorted(by_src_recs)
    }

    # Table 2: Co-blind analysis
    co_blind: dict[str, Any] = {}
    for base_name in ('sf_20k_mp4', 'sf_20k_mp1'):
        base_items = [p[base_name] for p in pos_data]
        hard_std = [b['regret'] >= 0.10 or b['abs_dv'] >= 0.15 for b in base_items]
        hard_sev = [b['regret'] >= 0.15 or b['abs_dv'] >= 0.25 for b in base_items]
        move_err = [b['regret'] >= 0.10 for b in base_items]
        val_err = [b['abs_dv'] >= 0.15 for b in base_items]

        def _coblind_block(mask: list[bool], nn_prefix: str) -> dict[str, Any]:
            idxs = [k for k, flag in enumerate(mask) if flag]
            if not idxs:
                return {'count': 0}
            agree_val = sum(abs(pos_data[k][f'{nn_prefix}_v'] - base_items[k]['v']) <= 0.25 for k in idxs)
            agree_move = sum(pos_data[k][f'{nn_prefix}_top1'] == base_items[k]['top1'] for k in idxs)
            agree_both = sum(
                (abs(pos_data[k][f'{nn_prefix}_v'] - base_items[k]['v']) <= 0.25)
                and (pos_data[k][f'{nn_prefix}_top1'] == base_items[k]['top1'])
                for k in idxs
            )
            return dict(
                count=len(idxs),
                pct_of_all=round(100.0 * len(idxs) / n_pos, 2),
                agree_val_25_pct=round(100.0 * agree_val / len(idxs), 2),
                agree_move_pct=round(100.0 * agree_move / len(idxs), 2),
                agree_both_pct=round(100.0 * agree_both / len(idxs), 2),
            )

        def _fp_mismatch_block(nn_prefix: str) -> dict[str, Any]:
            flagged = [k for k in range(n_pos) if abs(pos_data[k][f'{nn_prefix}_v'] - base_items[k]['v']) > 0.25]
            if not flagged:
                return {'flagged_count': 0}
            sf_already_right = sum(base_items[k]['regret'] < 0.05 and base_items[k]['abs_dv'] < 0.10 for k in flagged)
            nn_still_off_ref = sum(abs(pos_data[k][f'{nn_prefix}_v'] - pos_data[k]['ref_v']) > 0.25 for k in flagged)
            return dict(
                flagged_count=len(flagged),
                flagged_pct=round(100.0 * len(flagged) / n_pos, 2),
                sf20k_already_accurate_pct=round(100.0 * sf_already_right / len(flagged), 2),
                nn_still_differs_from_400k_pct=round(100.0 * nn_still_off_ref / len(flagged), 2),
            )

        co_blind[base_name] = dict(
            hard_std_rate_pct=round(100.0 * sum(hard_std) / n_pos, 2),
            hard_sev_rate_pct=round(100.0 * sum(hard_sev) / n_pos, 2),
            v4=dict(
                on_hard_std=_coblind_block(hard_std, 'v4'),
                on_hard_sev=_coblind_block(hard_sev, 'v4'),
                on_move_err=_coblind_block(move_err, 'v4'),
                on_val_err=_coblind_block(val_err, 'v4'),
                false_positive_when_val_diff_gt_25=_fp_mismatch_block('v4'),
            ),
            bt4=dict(
                on_hard_std=_coblind_block(hard_std, 'bt4'),
                on_hard_sev=_coblind_block(hard_sev, 'bt4'),
                on_move_err=_coblind_block(move_err, 'bt4'),
                on_val_err=_coblind_block(val_err, 'bt4'),
                false_positive_when_val_diff_gt_25=_fp_mismatch_block('bt4'),
            ),
        )

    # Table 3: Difficulty router benchmark
    routers_report: dict[str, Any] = {}
    ms_400k_mean = float(frontier['sf_ref_400k_mp4']['ms_per_pos'])
    for base_name in ('sf_20k_mp4', 'sf_20k_mp1'):
        prob_key = 'v4_prob_sf20m4' if base_name == 'sf_20k_mp4' else 'v4_prob_sf20m1'
        bt4_prob_key = 'bt4_prob_sf20m4' if base_name == 'sf_20k_mp4' else 'bt4_prob_sf20m1'

        regrets = np.asarray([p[base_name]['regret'] for p in pos_data], dtype=np.float64)
        abs_dvs = np.asarray([p[base_name]['abs_dv'] for p in pos_data], dtype=np.float64)
        base_ms = float(frontier[base_name]['ms_per_pos'])

        y_std = (regrets >= 0.10) | (abs_dvs >= 0.15)
        y_sev = (regrets >= 0.15) | (abs_dvs >= 0.25)

        v4_vdiff = np.asarray([abs(p['v4_v'] - p[base_name]['v']) for p in pos_data], dtype=np.float64)
        bt4_vdiff = np.asarray([abs(p['bt4_v'] - p[base_name]['v']) for p in pos_data], dtype=np.float64)
        v4_mdiff = np.asarray([float(p['v4_top1'] != p[base_name]['top1']) for p in pos_data], dtype=np.float64)
        bt4_mdiff = np.asarray([float(p['bt4_top1'] != p[base_name]['top1']) for p in pos_data], dtype=np.float64)
        v4_nll = np.asarray([-math.log(max(p[prob_key], 1e-6)) for p in pos_data], dtype=np.float64)
        bt4_nll = np.asarray([-math.log(max(p[bt4_prob_key], 1e-6)) for p in pos_data], dtype=np.float64)
        v4_ent = np.asarray([p['v4_entropy'] for p in pos_data], dtype=np.float64)
        bt4_ent = np.asarray([p['bt4_entropy'] for p in pos_data], dtype=np.float64)

        flip_last3 = np.asarray([p[base_name]['flip_last3'] for p in pos_data], dtype=np.float64)
        flips_all = np.asarray([p[base_name]['flips_all'] for p in pos_data], dtype=np.float64)
        jump_last3 = np.asarray([p[base_name]['jump_last3'] for p in pos_data], dtype=np.float64)
        sd_gap = np.asarray([p[base_name]['seldepth_gap'] for p in pos_data], dtype=np.float64)
        in_chk = np.asarray([p['in_check'] for p in pos_data], dtype=np.float64)

        sf_cols = [flip_last3, flips_all, jump_last3, sd_gap, in_chk]
        if base_name == 'sf_20k_mp4':
            inv_qgap = np.asarray([
                -math.log(max(0.0, float(p[base_name]['top12_gap'])) + 0.01)
                if p[base_name]['top12_gap'] is not None else 0.0
                for p in pos_data
            ], dtype=np.float64)
            sf_cols.append(inv_qgap)

        X_v4_mv = np.column_stack([v4_vdiff, v4_mdiff, v4_nll, v4_ent])
        X_bt4_mv = np.column_stack([bt4_vdiff, bt4_mdiff, bt4_nll, bt4_ent])
        X_sf = np.column_stack(sf_cols)
        X_comb = np.column_stack([X_bt4_mv, X_sf])

        y_std_f = y_std.astype(np.float64)
        scores_map: dict[str, np.ndarray | None] = {
            'R0_random': None,
            'R1_v4_val_diff': v4_vdiff,
            'R2_bt4_val_diff': bt4_vdiff,
            'R3_v4_move_and_val': fit_logistic_cv_scores(X_v4_mv, y_std_f, seed=seed),
            'R4_bt4_move_and_val': fit_logistic_cv_scores(X_bt4_mv, y_std_f, seed=seed),
            'R5_sf_instability_only': fit_logistic_cv_scores(X_sf, y_std_f, seed=seed),
            'R6_combined_bt4_plus_sf': fit_logistic_cv_scores(X_comb, y_std_f, seed=seed),
        }

        base_std_rate = float(y_std.mean())
        base_sev_rate = float(y_sev.mean())
        base_b10 = float((regrets >= 0.10).mean())
        base_b15 = float((regrets >= 0.15).mean())
        base_vmae = float(abs_dvs.mean())

        router_entries: dict[str, Any] = {}
        for rname, scores in scores_map.items():
            if scores is None:
                auroc_std, auroc_sev = 0.5, 0.5
            else:
                auroc_std = compute_auroc(y_std, scores)
                auroc_sev = compute_auroc(y_sev, scores)

            slices: dict[str, Any] = {}
            for frac in (0.10, 0.20, 0.30, 0.50):
                key = f'{int(round(frac * 100))}%'
                k_esc = max(1, min(n_pos - 1, int(round(frac * n_pos))))
                actual_frac = k_esc / n_pos
                if scores is None:
                    slices[key] = dict(
                        escalate_pct=round(100.0 * actual_frac, 2),
                        recall_hard_std_pct=round(100.0 * actual_frac, 2),
                        recall_hard_sev_pct=round(100.0 * actual_frac, 2),
                        fn_rate_in_easy_pct=round(100.0 * base_std_rate, 2),
                        fp_wasted_rate_pct=round(100.0 * (1.0 - base_std_rate), 2),
                        sf_ms_per_pos=round(base_ms + actual_frac * ms_400k_mean, 2),
                        resulting_blunder_10_pct=round(100.0 * (1.0 - actual_frac) * base_b10, 2),
                        resulting_blunder_15_pct=round(100.0 * (1.0 - actual_frac) * base_b15, 2),
                        resulting_val_mae=round((1.0 - actual_frac) * base_vmae, 5),
                    )
                    continue

                # Deterministic tie-breaking via index jitter-free argsort
                order = np.argsort(-scores, kind='mergesort')
                esc_mask = np.zeros(n_pos, dtype=bool)
                esc_mask[order[:k_esc]] = True
                easy_mask = ~esc_mask

                rec_std = float((y_std & esc_mask).sum() / max(1, y_std.sum()))
                rec_sev = float((y_sev & esc_mask).sum() / max(1, y_sev.sum()))
                fn_easy = float(y_std[easy_mask].mean()) if easy_mask.any() else 0.0
                fp_waste = float((~y_std[esc_mask]).mean()) if esc_mask.any() else 0.0
                res_b10 = float((regrets[easy_mask] >= 0.10).sum() / n_pos)
                res_b15 = float((regrets[easy_mask] >= 0.15).sum() / n_pos)
                res_vmae = float(abs_dvs[easy_mask].sum() / n_pos)

                slices[key] = dict(
                    escalate_pct=round(100.0 * actual_frac, 2),
                    recall_hard_std_pct=round(100.0 * rec_std, 2),
                    recall_hard_sev_pct=round(100.0 * rec_sev, 2),
                    fn_rate_in_easy_pct=round(100.0 * fn_easy, 2),
                    fp_wasted_rate_pct=round(100.0 * fp_waste, 2),
                    sf_ms_per_pos=round(base_ms + actual_frac * ms_400k_mean, 2),
                    resulting_blunder_10_pct=round(100.0 * res_b10, 2),
                    resulting_blunder_15_pct=round(100.0 * res_b15, 2),
                    resulting_val_mae=round(res_vmae, 5),
                )

            router_entries[rname] = dict(
                auroc_hard_std=round(auroc_std, 4),
                auroc_hard_sev=round(auroc_sev, 4),
                budgets=slices,
            )

        routers_report[base_name] = dict(
            base_hard_std_pct=round(100.0 * base_std_rate, 2),
            base_hard_sev_pct=round(100.0 * base_sev_rate, 2),
            base_ms_per_pos=round(base_ms, 2),
            ref_400k_ms_per_pos=round(ms_400k_mean, 2),
            routers=router_entries,
        )

    report = dict(
        total_positions=n_pos,
        source_counts={src: len(by_src_recs[src]['sf_ref_400k_mp4']) for src in sorted(by_src_recs)},
        nn_timing=nn_timing,
        frontier=frontier,
        frontier_by_source=frontier_by_source,
        co_blind=co_blind,
        routers=routers_report,
    )
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    _print_summary(report)
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print(f'\n=== Stockfish Budget Audit ({report["total_positions"]} positions) ===')
    print('Counts:', report['source_counts'])
    print('\n--- Table 1: Speed vs Accuracy Frontier ---')
    hdr = (
        f'{"Model / Budget":26s} | {"ms/pos":>7s} | {"64c pos/s":>9s} | {"depth":>5s} | '
        f'{"top1%":>6s} | {"tie01%":>6s} | {"blund10%":>8s} | {"blund15%":>8s} | '
        f'{"valMAE":>7s} | {"|v|":>6s} | {"qMAE":>7s}'
    )
    print(hdr)
    print('-' * len(hdr))
    for name, m in report['frontier'].items():
        ms = f'{m["ms_per_pos"]:7.2f}' if m['ms_per_pos'] is not None else '    N/A'
        pps = f'{m["est_pos_s_64c"]:9.1f}' if m['est_pos_s_64c'] is not None else '      N/A'
        dep = f'{m["avg_depth"]:5.1f}' if m['avg_depth'] is not None else '  N/A'
        qm = f'{m["q_mae_on_ref_top4"]:7.4f}' if m['q_mae_on_ref_top4'] is not None else '    N/A'
        print(
            f'{name:26s} | {ms} | {pps} | {dep} | '
            f'{m["top1_exact_pct"]:6.2f} | {m["top1_tie01_pct"]:6.2f} | '
            f'{m["blunder_10_pct"]:8.2f} | {m["blunder_15_pct"]:8.2f} | '
            f'{m["val_mae"]:7.4f} | {m["mean_abs_v"]:6.3f} | {qm}'
        )

    print('\n--- Table 2: Co-Blind Analysis (Base: sf_20k_mp4) ---')
    cb = report['co_blind']['sf_20k_mp4']
    print(f'Base hard_std={cb["hard_std_rate_pct"]}% | hard_sev={cb["hard_sev_rate_pct"]}%')
    for nn in ('v4', 'bt4'):
        hs = cb[nn]['on_hard_std']
        fp = cb[nn]['false_positive_when_val_diff_gt_25']
        print(
            f'  [{nn.upper()}] on hard_std ({hs["count"]}): '
            f'agree_val<=0.25={hs.get("agree_val_25_pct")}% | '
            f'agree_top1={hs.get("agree_move_pct")}% | '
            f'agree_both={hs.get("agree_both_pct")}%'
        )
        print(
            f'  [{nn.upper()}] when |v_nn - v_20k| > 0.25 ({fp["flagged_count"]} / {fp.get("flagged_pct")}%): '
            f'sf20k_already_ok={fp.get("sf20k_already_accurate_pct")}% | '
            f'nn_still_diff_ref={fp.get("nn_still_differs_from_400k_pct")}%'
        )

    print('\n--- Table 3: Difficulty Routers (Base: sf_20k_mp4 -> 400k_mp4) ---')
    rblock = report['routers']['sf_20k_mp4']
    rhdr = (
        f'{"Router":24s} | {"AUC_std":>7s} | {"AUC_sev":>7s} | '
        f'{"@20% Rec":>8s} | {"@20% FNeasy":>11s} | {"@20% FPwaste":>12s} | '
        f'{"@20% ms":>7s} | {"@20% b10%":>9s}'
    )
    print(rhdr)
    print('-' * len(rhdr))
    for rname, rdata in rblock['routers'].items():
        b20 = rdata['budgets']['20%']
        print(
            f'{rname:24s} | {rdata["auroc_hard_std"]:7.4f} | {rdata["auroc_hard_sev"]:7.4f} | '
            f'{b20["recall_hard_std_pct"]:7.2f}% | {b20["fn_rate_in_easy_pct"]:10.2f}% | '
            f'{b20["fp_wasted_rate_pct"]:11.2f}% | {b20["sf_ms_per_pos"]:7.1f} | '
            f'{b20["resulting_blunder_10_pct"]:8.2f}%'
        )


def _parse_counts(raw: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in raw.split(','):
        part = part.strip()
        if not part:
            continue
        k, v = part.split('=', 1)
        out[k.strip()] = int(v.strip())
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', type=Path, default=ROOT / 'output/sf-budget-audit')
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument('--v4-ckpt', type=Path, default=DEFAULT_V4_CKPT)
    p.add_argument('--lc0-plan', type=Path, default=DEFAULT_LC0_PLAN)
    p.add_argument('--stockfish', type=Path, default=DEFAULT_STOCKFISH)
    p.add_argument('--workers', type=int, default=18)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument(
        '--counts',
        default=','.join(f'{k}={v}' for k, v in DEFAULT_COUNTS.items()),
        help='Comma-separated source=count pairs',
    )
    p.add_argument('--smoke', action='store_true', help='Quick 24-position smoke run (6 per source)')
    p.add_argument('--analyze-only', action='store_true', help='Recompute report.json from saved artifacts')
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        analyze_results(out_dir, seed=args.seed)
        return

    counts = {k: 6 for k in DEFAULT_COUNTS} if args.smoke else _parse_counts(args.counts)
    print(f'[1/4] Sampling out-of-sample positions: {counts}', flush=True)
    sample_rows, sample_meta = sample_positions(args.data_dir, counts, seed=args.seed)
    rows_path = out_dir / 'sample_rows.npy'
    meta_path = out_dir / 'sample_meta.json'
    np.save(rows_path, sample_rows, allow_pickle=False)
    meta_path.write_text(json.dumps(sample_meta, indent=2), encoding='utf-8')
    print(f'      Sampled {len(sample_rows)} valid positions -> {rows_path}', flush=True)

    print('[2/4] Running neural frontends (NeuroChess V4 Stage 3 + Lc0 BT4)...', flush=True)
    v4_pol, v4_q, v4_wdl, v4_ms = run_v4_predictions(sample_rows, args.v4_ckpt, out_dir)
    bt4_pol, bt4_wdl, bt4_ms = run_lc0_bt4_subprocess(rows_path, args.lc0_plan, out_dir)
    (out_dir / 'nn_timing.json').write_text(
        json.dumps(dict(v4_ms_per_pos_b32=round(v4_ms, 4), bt4_ms_per_pos_b32=round(bt4_ms, 4)), indent=2),
        encoding='utf-8',
    )
    print(f'      GPU batch-32 latency: V4={v4_ms:.3f} ms/pos | BT4={bt4_ms:.3f} ms/pos', flush=True)

    v4_feats = _extract_nn_features(v4_pol, v4_wdl, sample_meta, q_preds=v4_q, prefix='v4')
    bt4_feats = _extract_nn_features(bt4_pol, bt4_wdl, sample_meta, q_preds=None, prefix='bt4')
    tasks = []
    for i, m in enumerate(sample_meta):
        merged = dict(m)
        merged.update(v4_feats[i])
        merged.update(bt4_feats[i])
        tasks.append((i, merged))

    print(f'[3/4] Running clean-hash Stockfish sweep ({len(tasks)} pos x 5 budgets, workers={args.workers})...', flush=True)
    raw_path = out_dir / 'raw_results.jsonl'
    raw_tmp = out_dir / 'raw_results.jsonl.tmp'
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with raw_tmp.open('w', encoding='utf-8') as fh:
        with mp.Pool(
            processes=max(1, int(args.workers)),
            initializer=_init_worker_sf,
            initargs=(str(args.stockfish),),
        ) as pool:
            for done_idx, res in enumerate(pool.imap(_process_position_task, tasks, chunksize=4), start=1):
                results.append(res)
                fh.write(json.dumps(res) + '\n')
                if done_idx % 200 == 0 or done_idx == len(tasks):
                    fh.flush()
                    el = max(1e-3, time.perf_counter() - t0)
                    rate = done_idx / el
                    eta = (len(tasks) - done_idx) / max(1e-6, rate)
                    print(
                        f'      [{done_idx}/{len(tasks)}] {rate:.2f} pos/s | elapsed={el:.1f}s | eta={eta:.1f}s',
                        flush=True,
                    )
    raw_tmp.replace(raw_path)

    print('[4/4] Analyzing results & writing report...', flush=True)
    analyze_results(out_dir, seed=args.seed)


if __name__ == '__main__':
    main()
