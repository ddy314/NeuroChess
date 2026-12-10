#!/usr/bin/env python3
"""Extract a diverse, Stockfish-balanced opening book from training shards."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.encoding import position_key

DEFAULT_SOURCE = ROOT / 'data/fresh-v3-colab/lichess_eval'
DEFAULT_OUT = ROOT / 'data/balanced-openings-2000.fen'


def decode_board_from_row(tokens: np.ndarray, meta: np.ndarray) -> chess.Board | None:
    """Reconstruct a ``chess.Board`` from encoded ``(tokens[64], meta[12])`` arrays."""
    stm_white = bool(float(meta[9]) > 0.5)
    flip = 0 if stm_white else 56

    board = chess.Board.empty()
    board.turn = chess.WHITE if stm_white else chess.BLACK

    for sq_stm in range(64):
        tok = int(tokens[sq_stm])
        if tok <= 0:
            continue
        if tok > 12:
            return None
        piece_type = tok if tok <= 6 else tok - 6
        color = stm_white if tok <= 6 else (not stm_white)
        board.set_piece_at(sq_stm ^ flip, chess.Piece(piece_type, color))

    k_us = bool(float(meta[0]) > 0.5)
    q_us = bool(float(meta[1]) > 0.5)
    k_them = bool(float(meta[2]) > 0.5)
    q_them = bool(float(meta[3]) > 0.5)
    if stm_white:
        wk, wq, bk, bq = k_us, q_us, k_them, q_them
    else:
        bk, bq, wk, wq = k_us, q_us, k_them, q_them

    castling_str = ''.join(ch for flag, ch in ((wk, 'K'), (wq, 'Q'), (bk, 'k'), (bq, 'q')) if flag) or '-'
    board.set_castling_fen(castling_str)

    board.halfmove_clock = 0
    board.fullmove_number = 10
    board.ep_square = None

    if float(meta[11]) > 0.5 and float(meta[4]) >= 0.0:
        ep_sq = int(round(float(meta[4]) * 63.0)) ^ flip
        if 0 <= ep_sq < 64:
            board.ep_square = ep_sq
            if not board.has_legal_en_passant():
                board.ep_square = None

    return board


def extract_balanced_openings(
    source_dir: Path,
    count: int = 2000,
    min_pieces: int = 28,
    max_pieces: int = 31,
    max_abs_value: float = 0.10,
    min_legal_moves: int = 20,
    seed: int = 20261207,
) -> list[str]:
    """Scan ``train-*.npy`` shards for Stockfish-balanced opening FENs verified by ``position_key``."""
    shards = sorted(source_dir.glob('train-*.npy'))
    if not shards:
        raise FileNotFoundError(f'No train-*.npy shards found in {source_dir}')

    candidates_by_key: dict[bytes, str] = {}
    for shard in shards:
        arr = np.load(shard, mmap_mode='r', allow_pickle=False)
        try:
            tokens = arr['tokens']
            meta = arr['meta']
            value = arr['value']
            keys = arr['key']

            n_pieces = (tokens > 0).sum(-1)
            v_scalar = np.abs(value[:, 0] - value[:, 2])
            both_castle = ((meta[:, 0] > 0.5) | (meta[:, 1] > 0.5)) & ((meta[:, 2] > 0.5) | (meta[:, 3] > 0.5))
            not_in_check = meta[:, 8] < 0.5
            mask = (
                (n_pieces >= min_pieces)
                & (n_pieces <= max_pieces)
                & (v_scalar <= max_abs_value)
                & both_castle
                & not_in_check
            )
            idxs = np.flatnonzero(mask)
            for idx in idxs:
                row_key = bytes(keys[idx])
                if row_key in candidates_by_key:
                    continue
                board = decode_board_from_row(tokens[idx], meta[idx])
                if board is None or not board.is_valid() or board.is_game_over():
                    continue
                if position_key(board) != row_key:
                    continue
                if board.legal_moves.count() < min_legal_moves:
                    continue
                candidates_by_key[row_key] = board.fen()
        finally:
            mm = getattr(arr, '_mmap', None)
            if mm is not None:
                mm.close()

        if len(candidates_by_key) >= count * 4:
            break

    if len(candidates_by_key) < count:
        raise RuntimeError(
            f'Found only {len(candidates_by_key)} valid balanced openings in {source_dir}, need {count}'
        )

    rng = np.random.default_rng(seed)
    all_fens = [candidates_by_key[k] for k in sorted(candidates_by_key)]
    picks = rng.choice(len(all_fens), size=count, replace=False)
    return [all_fens[int(i)] for i in picks]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE, help='Directory with train-*.npy shards')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT, help='Output .fen file path')
    p.add_argument('--count', type=int, default=2000)
    p.add_argument('--min-pieces', type=int, default=28)
    p.add_argument('--max-pieces', type=int, default=31)
    p.add_argument('--max-abs-value', type=float, default=0.10)
    p.add_argument('--min-legal-moves', type=int, default=20)
    p.add_argument('--seed', type=int, default=20261207)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    fens = extract_balanced_openings(
        args.source,
        count=args.count,
        min_pieces=args.min_pieces,
        max_pieces=args.max_pieces,
        max_abs_value=args.max_abs_value,
        min_legal_moves=args.min_legal_moves,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + '.tmp')
    tmp.write_text('\n'.join(fens) + '\n', encoding='utf-8')
    tmp.replace(args.out)
    print(f'Wrote {len(fens)} unique verified balanced opening FENs to {args.out}', flush=True)


if __name__ == '__main__':
    main()
