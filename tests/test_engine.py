"""End-to-end UCI test; runs only when the engine and a TensorRT plan are available.

    NEUROCHESS_ENGINE=engine/build/neurochess NEUROCHESS_PLAN=models/neurochess-13750-int8.plan pytest
"""
import json
import os
from pathlib import Path

import chess
import chess.engine
import pytest

ENGINE = Path(os.environ.get('NEUROCHESS_ENGINE', 'engine/build/neurochess'))
PLAN = Path(os.environ.get('NEUROCHESS_PLAN', 'models/neurochess-13750-int8.plan'))

pytestmark = pytest.mark.skipif(not (ENGINE.is_file() and PLAN.is_file()),
                                reason='native engine or TensorRT plan not available')


def player(*extra):
    return chess.engine.SimpleEngine.popen_uci(
        [str(ENGINE), '--engine', str(PLAN), '--uci', '--history-free', '--batch', '16',
         '--q-prior-beta', '2', '--cache', '32768', '--time', '-1', '--simulations', '8192', *extra], timeout=120)


@pytest.fixture(scope='module')
def engine():
    process = player()
    yield process
    process.quit()


def test_plays_legal_moves(engine):
    board = chess.Board()
    for _ in range(6):
        move = engine.play(board, chess.engine.Limit(nodes=256)).move
        assert move in board.legal_moves
        board.push(move)


def test_finds_mate_in_one(engine):
    board = chess.Board('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1')
    assert engine.play(board, chess.engine.Limit(nodes=1024)).move == chess.Move.from_uci('d1d8')


@pytest.fixture(scope='module')
def probing_engine():
    with player('--root-probe', '--flush-draws') as process:
        yield process


def search(process, board, nodes):
    result = process.play(board, chess.engine.Limit(nodes=nodes), info=chess.engine.INFO_ALL)
    return result.move, json.loads(result.info['string'].removeprefix('telemetry '))


def test_quiet_mate_in_two_and_reused_reply(probing_engine):
    board = chess.Board('6R1/3k4/4R3/3PK3/8/8/8/8 w - - 1 65')
    move, data = search(probing_engine, board, 1)
    assert data['decision'] == 'proof' and data['network_inputs'] == 0
    assert data['native']['roots'][0]['proven_value'] == 1
    board.push(move)
    for defense in list(board.legal_moves):
        board.push(defense)
        reply, _ = search(probing_engine, board, 1)
        board.push(reply)
        assert board.is_checkmate()
        board.pop()
        board.pop()


def test_only_legal_move_uses_no_network(probing_engine):
    board = chess.Board('7k/8/5K2/8/8/8/8/7R b - - 0 1')
    move, data = search(probing_engine, board, 8192)
    assert [move] == list(board.legal_moves)
    assert data['decision'] == 'forced_move' and data['network_inputs'] == 0


def test_mate_probe_respects_draw_claim(probing_engine):
    board = chess.Board('8/4Q3/8/8/8/8/1K6/3k4 w - - 98 1')
    move, data = search(probing_engine, board, 1)
    assert move in board.legal_moves
    assert data['native']['roots'][0]['proven_value'] == 0


def test_checking_mate_in_three(probing_engine):
    board = chess.Board('8/pp3rk1/2p4p/8/3q4/1P5P/P1P3P1/5N1K b - - 0 35')
    move, data = search(probing_engine, board, 1)
    assert move.uci() == 'f7f1'
    assert data['decision'] == 'checking_mate' and data['network_inputs'] == 0


def test_pending_evaluations_survive_drawn_underpromotions():
    board = chess.Board('K7/1P6/8/5k2/8/8/8/8 w - - 0 1')
    with player('--flush-draws') as process:
        move, data = search(process, board, 8192)
        assert move.uci() in {'b7b8q', 'b7b8r', 'a8b8', 'a8a7'}
        assert data['network_inputs'] > 5


def test_tablebase_underpromotion_and_missing_material():
    tables = os.environ.get('NEUROCHESS_TEST_SYZYGY')
    if not tables:
        pytest.skip('set NEUROCHESS_TEST_SYZYGY to a directory with KPvK WDL and DTZ tables')
    with player('--syzygy', tables) as process:
        board = chess.Board('8/5P1k/8/7K/8/8/8/8 w - - 0 1')
        move, data = search(process, board, 8192)
        assert move == chess.Move.from_uci('f7f8r')
        assert data['decision'] == 'tablebase' and data['network_inputs'] == 0
        move, data = search(process, chess.Board(), 32)
        assert move in chess.Board().legal_moves
        assert data['decision'] == 'search' and data['network_inputs'] > 0


def test_winning_side_not_aborted_by_unused_threefold_move(probing_engine):
    fen = 'r2qr1k1/pp3ppp/2p5/5R2/2PPp3/1P2P3/P2Q2PP/2B3K1 w - - 1 19'
    moves = [
        'c1b2', 'd8d7', 'd2f2', 'f7f6', 'h2h3', 'a8d8', 'b2c3', 'b7b6', 'f5f4', 'h7h6',
        'a2a4', 'a7a6', 'f2g3', 'g8h7', 'a4a5', 'b6b5', 'd4d5', 'c6d5', 'c3f6', 'g7f6',
        'f4f6', 'd7g7', 'g3f4', 'e8f8', 'f6f8', 'd8f8', 'f4d6', 'd5c4', 'b3c4', 'b5c4',
        'd6c5', 'c4c3', 'c5c4', 'g7e5', 'h3h4', 'h6h5', 'c4e2', 'e5c5', 'g1h2', 'c3c2',
        'e2d2', 'c2c1q', 'd2d7', 'h7g6', 'd7e6', 'g6h7', 'e6d7', 'h7g6', 'd7e6', 'f8f6',
        'e6d7',
    ]
    board = chess.Board(fen)
    for uci in moves:
        board.push_uci(uci)
    assert not board.is_repetition(3) and board.can_claim_threefold_repetition()
    move, data = search(probing_engine, board, 128)
    assert move in board.legal_moves
    assert move.uci() != 'f6f8'
    assert data['native']['roots'][0]['proven_value'] != 0


def test_neural_q_modes_and_search_flags():
    for extra in (
        ('--neural-q-weight', '0', '--cpuct', '1.5', '--fpu', '0.2'),
        ('--neural-q-weight', '1.5', '--root-width', '8', '--widening', '1.5'),
    ):
        with player(*extra) as process:
            move, data = search(process, chess.Board(), 128)
            assert move in chess.Board().legal_moves and data['network_inputs'] > 0
            mate_board = chess.Board('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1')
            assert process.play(mate_board, chess.engine.Limit(nodes=512)).move == chess.Move.from_uci('d1d8')
