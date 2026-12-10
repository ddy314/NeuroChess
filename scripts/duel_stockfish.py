#!/usr/bin/env python3
"""Run a resumable color-paired NeuroChess vs. Stockfish match."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE = ROOT / 'engine/build/neurochess'
DEFAULT_PLAN = ROOT / 'models/neurochess-v3-main-best-ema-int8.plan'
DEFAULT_STOCKFISH = ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2'
DEFAULT_OPENINGS = ROOT / 'data/balanced-openings-50.fen'
DEFAULT_SYZYGY = ROOT / 'data/syzygy-3-5'


def load_openings(path: Path, max_pairs: int) -> list[str]:
    fens = [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.lstrip().startswith('#')
    ]
    if len(fens) < max_pairs:
        raise ValueError(f'{path} has only {len(fens)} openings, need {max_pairs}')
    return fens[:max_pairs]


def is_match_over(board: chess.Board) -> bool:
    return board.is_game_over(claim_draw=False) or board.is_repetition(3) or board.is_fifty_moves()


def match_result(board: chess.Board) -> str:
    return board.result(claim_draw=False) if board.is_checkmate() else '1/2-1/2'


def elo_diff(score: float) -> float | str:
    if score <= 0.0:
        return '-inf'
    if score >= 1.0:
        return '+inf'
    return -400.0 * math.log10(1.0 / score - 1.0)


def build_nc_cmd(
    engine_bin: Path,
    plan_path: Path,
    simulations: int,
    batch: int,
    cache: int,
    syzygy: Path | None,
    q_prior_beta: float,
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
        '--flush-draws',
    ]
    if syzygy is not None and syzygy.exists():
        cmd += ['--root-probe', '--syzygy', str(syzygy)]
    return cmd


def read_records(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    records: dict[int, dict] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records[int(rec['game'])] = rec
    return records


def summarize(records: dict[int, dict], total_games: int) -> dict:
    wins = sum(rec['nc_score'] == 1.0 for rec in records.values())
    draws = sum(rec['nc_score'] == 0.5 for rec in records.values())
    losses = sum(rec['nc_score'] == 0.0 for rec in records.values())
    played = wins + draws + losses
    score = (wins + 0.5 * draws) / played if played else 0.5
    return dict(
        games=played,
        total_games=total_games,
        wins=wins,
        draws=draws,
        losses=losses,
        score=score,
        score_pct=100.0 * score,
        elo=elo_diff(score),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    p.add_argument('--engine', type=Path, default=DEFAULT_ENGINE)
    p.add_argument('--stockfish', type=Path, default=DEFAULT_STOCKFISH)
    p.add_argument('--openings', type=Path, default=DEFAULT_OPENINGS)
    p.add_argument('--syzygy', type=Path, default=DEFAULT_SYZYGY)
    p.add_argument('--out-dir', type=Path, default=ROOT / 'output/v3-stockfish-matrix')
    p.add_argument('--simulations', type=int, required=True)
    p.add_argument('--sf-nodes', type=int, required=True)
    p.add_argument('--pairs', type=int, default=32)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--cache', type=int, default=32768)
    p.add_argument('--q-prior-beta', type=float, default=2.0)
    p.add_argument('--max-plies', type=int, default=350)
    args = p.parse_args()

    if args.simulations < 1 or args.sf_nodes < 1 or args.pairs < 1:
        p.error('simulations, sf-nodes, and pairs must be positive')

    for path in (args.plan, args.engine, args.stockfish, args.openings):
        if not path.exists():
            raise FileNotFoundError(path)

    syzygy = args.syzygy if args.syzygy and args.syzygy.exists() else None
    fens = load_openings(args.openings, args.pairs)
    total_games = len(fens) * 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'nc{args.simulations}-sf{args.sf_nodes}'
    records_path = args.out_dir / f'{stem}.jsonl'
    pgn_path = args.out_dir / f'{stem}.pgn'
    summary_path = args.out_dir / f'{stem}.json'
    records = read_records(records_path)

    nc_cmd = build_nc_cmd(
        args.engine, args.plan, args.simulations, args.batch, args.cache,
        syzygy, args.q_prior_beta,
    )

    print(
        f'=== NC {args.simulations} sims vs Stockfish {args.sf_nodes} nodes | '
        f'{args.pairs} pairs / {total_games} games | resume={len(records)}/{total_games} ===',
        flush=True,
    )

    nc_eng = chess.engine.SimpleEngine.popen_uci(nc_cmd, timeout=120)
    sf_eng = chess.engine.SimpleEngine.popen_uci([str(args.stockfish)], timeout=120)
    try:
        sf_eng.configure({
            'Threads': 1,
            'Hash': 64,
            'Skill Level': 20,
            'UCI_LimitStrength': False,
        })
        nc_limit = chess.engine.Limit(nodes=args.simulations)
        sf_limit = chess.engine.Limit(nodes=args.sf_nodes)

        with records_path.open('a', encoding='utf-8') as records_file, pgn_path.open('a', encoding='utf-8') as pgn_file:
            for pair_idx, fen in enumerate(fens, 1):
                for nc_white in (True, False):
                    game_idx = (pair_idx - 1) * 2 + (1 if nc_white else 2)
                    if game_idx in records:
                        continue

                    board = chess.Board(fen)
                    game_tag = object()
                    pgn_game = chess.pgn.Game()
                    pgn_game.setup(board)
                    pgn_game.headers['Event'] = f'NeuroChess vs Stockfish 18 (pair {pair_idx})'
                    pgn_game.headers['White'] = 'NeuroChess' if nc_white else 'Stockfish 18'
                    pgn_game.headers['Black'] = 'Stockfish 18' if nc_white else 'NeuroChess'
                    node = pgn_game

                    while not is_match_over(board) and board.ply() < args.max_plies:
                        is_nc_turn = (board.turn == chess.WHITE) == nc_white
                        eng = nc_eng if is_nc_turn else sf_eng
                        limit = nc_limit if is_nc_turn else sf_limit
                        result = eng.play(board, limit, game=game_tag)
                        board.push(result.move)
                        node = node.add_variation(result.move)

                    result = match_result(board)
                    if result == '1-0':
                        nc_score = 1.0 if nc_white else 0.0
                    elif result == '0-1':
                        nc_score = 0.0 if nc_white else 1.0
                    else:
                        nc_score = 0.5

                    rec = dict(
                        game=game_idx,
                        pair=pair_idx,
                        nc_white=nc_white,
                        result=result,
                        nc_score=nc_score,
                        plies=board.ply(),
                        fen=fen,
                    )
                    records_file.write(json.dumps(rec) + '\n')
                    records_file.flush()
                    records[game_idx] = rec

                    pgn_game.headers['Result'] = result
                    print(pgn_game, file=pgn_file, end='\n\n', flush=True)

                    summary = summarize(records, total_games)
                    color = 'W' if nc_white else 'B'
                    print(
                        f'[{game_idx}/{total_games}] pair={pair_idx} nc={color} result={result} '
                        f'| W/D/L={summary["wins"]}/{summary["draws"]}/{summary["losses"]} '
                        f'({summary["score_pct"]:.1f}%, Elo {summary["elo"]})',
                        flush=True,
                    )
                    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    finally:
        nc_eng.quit()
        sf_eng.quit()

    summary = summarize(records, total_games)
    summary.update(
        simulations=args.simulations,
        sf_nodes=args.sf_nodes,
        pairs=args.pairs,
        plan=str(args.plan),
        stockfish=str(args.stockfish),
        openings=str(args.openings),
    )
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(
        f'Final: NC {args.simulations} vs SF {args.sf_nodes} | '
        f'{summary["wins"]}W-{summary["draws"]}D-{summary["losses"]}L | '
        f'{summary["score_pct"]:.1f}% | Elo {summary["elo"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
