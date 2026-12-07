#!/usr/bin/env python3
"""Run a paired-opening UCI match between two NeuroChess TensorRT plans."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE = ROOT / 'engine/build/neurochess'
DEFAULT_OPENINGS = ROOT / 'output/duel-old-new-openings-20261106/openings.fen'


def load_openings(path: Path | None, max_pairs: int | None) -> list[str]:
    if path is None or not path.exists():
        fens = [chess.STARTING_FEN]
    else:
        fens = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith('#')]
    return fens[:max_pairs] if max_pairs else fens


def is_match_over(board: chess.Board) -> bool:
    return board.is_game_over(claim_draw=False) or board.is_repetition(3) or board.is_fifty_moves()


def match_result(board: chess.Board) -> str:
    return board.result(claim_draw=False) if board.is_checkmate() else '1/2-1/2'


def build_engine_cmd(
    engine_bin: Path,
    plan_path: Path,
    simulations: int,
    batch: int,
    cache: int,
    syzygy: Path | None,
    q_prior_beta: float = 2.0,
    neural_q_weight: float | None = None,
    cpuct: float | None = None,
    fpu: float | None = None,
    flush_draws: bool = True,
) -> list[str]:
    cmd = [
        str(engine_bin),
        '--uci',
        '--engine', str(plan_path),
        '--history-free',
        '--batch', str(batch),
        '--q-prior-beta', str(q_prior_beta),
        '--cache', str(cache),
        '--time', '-1',
        '--simulations', str(simulations),
    ]
    if neural_q_weight is not None:
        cmd += ['--neural-q-weight', str(neural_q_weight)]
    if cpuct is not None:
        cmd += ['--cpuct', str(cpuct)]
    if fpu is not None:
        cmd += ['--fpu', str(fpu)]
    if flush_draws:
        cmd.append('--flush-draws')
    if syzygy is not None and syzygy.exists():
        cmd += ['--root-probe', '--syzygy', str(syzygy)]
    return cmd


def elo_diff(score: float) -> str:
    if score <= 0.0:
        return '-inf'
    if score >= 1.0:
        return '+inf'
    return f'{-400.0 * math.log10(1.0 / score - 1.0):+.1f}'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cand', type=Path, required=True, help='Candidate .plan path')
    p.add_argument('--base', type=Path, required=True, help='Baseline .plan path')
    p.add_argument('--engine', type=Path, default=DEFAULT_ENGINE, help='Path to neurochess UCI binary')
    p.add_argument('--openings', type=Path, default=DEFAULT_OPENINGS, help='FEN file of opening roots')
    p.add_argument('--max-pairs', type=int, default=None, help='Limit number of opening pairs')
    p.add_argument('--simulations', type=int, default=2048, help='Simulations per move')
    p.add_argument('--movetime', type=float, default=None, help='Optional seconds per move (overrides --simulations limit)')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--cache', type=int, default=32768)
    p.add_argument('--syzygy', type=Path, default=ROOT / 'data/syzygy-3-5')
    p.add_argument('--max-plies', type=int, default=350)
    p.add_argument('--q-prior-beta', type=float, default=2.0)
    p.add_argument('--cand-q-prior-beta', type=float, default=None)
    p.add_argument('--neural-q-weight', type=float, default=None)
    p.add_argument('--cand-neural-q-weight', type=float, default=None)
    p.add_argument('--cpuct', type=float, default=None)
    p.add_argument('--cand-cpuct', type=float, default=None)
    p.add_argument('--fpu', type=float, default=None)
    p.add_argument('--cand-fpu', type=float, default=None)
    p.add_argument('--flush-draws', dest='flush_draws', action='store_true', default=True)
    p.add_argument('--no-flush-draws', dest='flush_draws', action='store_false')
    p.add_argument('--pgn-out', type=Path, default=None, help='Optional output PGN file')
    args = p.parse_args()

    syzygy = args.syzygy if args.syzygy and args.syzygy.exists() else None
    fens = load_openings(args.openings, args.max_pairs)
    limit = chess.engine.Limit(time=args.movetime) if args.movetime is not None else chess.engine.Limit(nodes=args.simulations)

    cand_cmd = build_engine_cmd(
        args.engine, args.cand, args.simulations, args.batch, args.cache, syzygy,
        q_prior_beta=args.q_prior_beta if args.cand_q_prior_beta is None else args.cand_q_prior_beta,
        neural_q_weight=args.neural_q_weight if args.cand_neural_q_weight is None else args.cand_neural_q_weight,
        cpuct=args.cpuct if args.cand_cpuct is None else args.cand_cpuct,
        fpu=args.fpu if args.cand_fpu is None else args.cand_fpu,
        flush_draws=args.flush_draws,
    )
    base_cmd = build_engine_cmd(
        args.engine, args.base, args.simulations, args.batch, args.cache, syzygy,
        q_prior_beta=args.q_prior_beta,
        neural_q_weight=args.neural_q_weight,
        cpuct=args.cpuct,
        fpu=args.fpu,
        flush_draws=args.flush_draws,
    )

    cand_eng = chess.engine.SimpleEngine.popen_uci(cand_cmd, timeout=120)
    base_eng = chess.engine.SimpleEngine.popen_uci(base_cmd, timeout=120)

    wins = draws = losses = 0
    pgn_file = args.pgn_out.open('w') if args.pgn_out else None
    if args.pgn_out:
        args.pgn_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        total_games = len(fens) * 2
        game_idx = 0
        for pair_idx, fen in enumerate(fens, 1):
            for cand_white in (True, False):
                game_idx += 1
                board = chess.Board(fen)
                game_tag = object()
                node = None
                pgn_game = chess.pgn.Game() if pgn_file else None
                if pgn_game is not None:
                    pgn_game.setup(board)
                    pgn_game.headers['Event'] = f'NeuroChess Duel (pair {pair_idx})'
                    pgn_game.headers['White'] = args.cand.stem if cand_white else args.base.stem
                    pgn_game.headers['Black'] = args.base.stem if cand_white else args.cand.stem
                    node = pgn_game

                while not is_match_over(board) and board.ply() < args.max_plies:
                    is_cand_turn = (board.turn == chess.WHITE) == cand_white
                    eng = cand_eng if is_cand_turn else base_eng
                    res = eng.play(board, limit, game=game_tag)
                    board.push(res.move)
                    if node is not None:
                        node = node.add_variation(res.move)

                result = match_result(board)
                if result == '1-0':
                    cand_pts = 1.0 if cand_white else 0.0
                elif result == '0-1':
                    cand_pts = 0.0 if cand_white else 1.0
                else:
                    cand_pts = 0.5

                if cand_pts == 1.0:
                    wins += 1
                elif cand_pts == 0.0:
                    losses += 1
                else:
                    draws += 1

                if pgn_game is not None and pgn_file is not None:
                    pgn_game.headers['Result'] = result
                    print(pgn_game, file=pgn_file, end='\n\n', flush=True)

                total = wins + draws + losses
                score = (wins + 0.5 * draws) / total
                color = 'W' if cand_white else 'B'
                print(
                    f'[{game_idx}/{total_games}] pair={pair_idx} cand={color} result={result} '
                    f'| W/D/L={wins}/{draws}/{losses} ({score * 100:.1f}%, Elo {elo_diff(score)})',
                    flush=True,
                )
    finally:
        cand_eng.quit()
        base_eng.quit()
        if pgn_file is not None:
            pgn_file.close()

    total = wins + draws + losses
    score = (wins + 0.5 * draws) / total
    print(f'\nFinal: {args.cand.name} vs {args.base.name} | {wins}W-{draws}D-{losses}L | {score * 100:.1f}% | Elo {elo_diff(score)}')


if __name__ == '__main__':
    main()
