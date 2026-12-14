"""Unit tests for the compiled C++ BT6 feeder and mistake-book compact shard output."""
from __future__ import annotations

import subprocess
from pathlib import Path
import shutil

import chess
import numpy as np
import pytest

from neurochess.encoding import PROMOTIONS
from neurochess.lc0_teacher import board_history_from_uci, encode_lc0_classic_112
from neurochess.records import DTYPE, empty_record
from scripts.bt6_mistake_book import NativeFeeder, StreamingPackPublisher, parse_source_spec

ROOT = Path(__file__).resolve().parents[1]
CPP_SRC = ROOT / 'native/bt6_feeder/bt6_feeder.cpp'


@pytest.fixture(scope='module')
def compiled_feeder_lib(tmp_path_factory) -> Path:
    if shutil.which('g++') is None:
        pytest.skip('g++ not available')
    out = tmp_path_factory.mktemp('bt6_feeder') / 'libbt6_feeder.so'
    subprocess.run(
        [
            'g++', '-O2', '-std=c++20', '-shared', '-fPIC',
            f'-I{ROOT / "engine/third_party/chess-library"}',
            f'-I{ROOT / "engine/src"}',
            str(CPP_SRC), '-o', str(out),
        ],
        check=True,
    )
    return out


def test_feeder_bit_exact_fens_and_pgn_history(compiled_feeder_lib: Path, tmp_path: Path):
    fens = [
        'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2',
        'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 5 20',
        '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 12 40',
    ]
    fen_file = tmp_path / 'sample.fen'
    fen_file.write_text('\n'.join(fens) + '\n', encoding='utf-8')

    feeder = NativeFeeder(compiled_feeder_lib, seed=123)
    try:
        assert feeder.open_source('fen', str(fen_file))
        n = len(fens)
        toks = np.zeros((n, 64), dtype=np.uint8)
        meta = np.zeros((n, 12), dtype=np.float32)
        mvs = np.full((n, 256), -1, dtype=np.int16)
        nleg = np.zeros(n, dtype=np.int16)
        keys = np.zeros((n, 16), dtype=np.uint8)
        planes = np.zeros((n, 112, 8, 8), dtype=np.float32)
        info = np.zeros((n, 4), dtype=np.int32)

        got = feeder.next_batch_into(0, n, toks, meta, mvs, nleg, keys, planes, info)
        assert got == n
        for i, fen in enumerate(fens):
            board = chess.Board(fen)
            row, legal = empty_record(board)
            assert np.array_equal(toks[i], row['tokens'])
            assert np.allclose(meta[i], row['meta'], atol=1e-6)
            assert int(nleg[i]) == len(legal)
            assert set(mvs[i, :nleg[i]].tolist()) == set(row['moves'][:len(legal)].tolist())
            assert np.array_equal(keys[i], row['key'])
            assert np.max(np.abs(planes[i] - encode_lc0_classic_112([board]))) == 0.0

        # Verify PGN real 8-ply history + 1-ply child expansion
        pgn_file = tmp_path / 'sample.pgn'
        pgn_file.write_text(
            '[Event "Rated Blitz"]\n[WhiteElo "2300"]\n[BlackElo "2350"]\n'
            '[TimeControl "300+0"]\n[Variant "Standard"]\n\n'
            '1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0\n',
            encoding='utf-8',
        )
        assert feeder.open_source('pgn', str(pgn_file), min_elo=2000, min_ply=10, stride=1)
        m = 16
        toks2 = np.zeros((m, 64), dtype=np.uint8)
        meta2 = np.zeros((m, 12), dtype=np.float32)
        mvs2 = np.full((m, 256), -1, dtype=np.int16)
        nleg2 = np.zeros(m, dtype=np.int16)
        keys2 = np.zeros((m, 16), dtype=np.uint8)
        planes2 = np.zeros((m, 112, 8, 8), dtype=np.float32)
        info2 = np.zeros((m, 4), dtype=np.int32)
        got2 = feeder.next_batch_into(1, m, toks2, meta2, mvs2, nleg2, keys2, planes2, info2)
        assert got2 == 4

        sans = ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Ba4', 'Nf6', 'O-O', 'Be7', 'Re1', 'b5', 'Bb3', 'd6']
        b = chess.Board()
        ucis = []
        for s in sans:
            mv = b.parse_san(s)
            ucis.append(mv.uci())
            b.push(mv)

        ply0 = int(info2[0, 1])
        hist0 = board_history_from_uci(chess.STARTING_FEN, ucis[:ply0], max_len=8)
        assert np.max(np.abs(planes2[0] - encode_lc0_classic_112(hist0))) == 0.0

        req_ci = np.array([0, 0], dtype=np.int32)
        req_sl = np.array([0, 1], dtype=np.int16)
        cpl = np.zeros((2, 112, 8, 8), dtype=np.float32)
        nn_idx = np.zeros(2, dtype=np.int32)
        tq = np.zeros(2, dtype=np.float32)
        isterm = np.zeros(2, dtype=np.uint8)
        nn_c = feeder.expand_children(1, req_ci, req_sl, cpl, nn_idx, tq, isterm)
        assert nn_c == 2
        b0 = hist0[-1][0]
        flip0 = 0 if b0.turn == chess.WHITE else 56
        for k in range(2):
            mid = int(mvs2[0, k])
            mv = chess.Move((mid // 320) ^ flip0, ((mid // 5) % 64) ^ flip0, promotion=PROMOTIONS[mid % 5])
            chist = board_history_from_uci(chess.STARTING_FEN, ucis[:ply0] + [mv.uci()], max_len=8)
            assert np.max(np.abs(cpl[k] - encode_lc0_classic_112(chist))) == 0.0
    finally:
        feeder.close()


def test_publisher_roundtrip_and_resume_keys(tmp_path: Path):
    assert parse_source_spec('pgn:/tmp/a.pgn.zst@4') == ('pgn', '/tmp/a.pgn.zst', 4.0)
    assert parse_source_spec('puzzle:/tmp/p.csv.zst') == ('puzzle', '/tmp/p.csv.zst', 1.0)

    fens = [
        'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
        'rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
        'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3',
    ]
    rows = np.zeros(len(fens), dtype=DTYPE)
    for i, fen in enumerate(fens):
        r, legal = empty_record(chess.Board(fen))
        r['policy'][:len(legal)] = np.float16(1.0 / len(legal))
        r['value'] = np.array([0.4, 0.3, 0.3], dtype=np.float32)
        r['value_weight'] = np.float32(1.0)
        rows[i] = r

    pub = StreamingPackPublisher(tmp_path / 'out', source_name='bt6_mistakes', pack_rows=2, zstd_level=3)
    pub.add_rows(rows)
    counts = pub.close()
    assert sum(counts.values()) == len(fens)

    pub2 = StreamingPackPublisher(tmp_path / 'out', source_name='bt6_mistakes', pack_rows=2, zstd_level=3, resume=True)
    loaded_keys = pub2.load_existing_keys()
    pub2.close()
    expected_keys = {rows['key'][i].tobytes() for i in range(len(fens))}
    assert loaded_keys == expected_keys
