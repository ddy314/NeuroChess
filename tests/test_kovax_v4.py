from __future__ import annotations

import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from neurochess.dataset import DTYPE, read_npy_header
from neurochess.encoding import position_key, split_for_key
from neurochess.lc0_decode import LC0_MOVE_TO_IDX
from neurochess.lc0_teacher import lc0_move_index
from scripts.convert_kovax import CompactKeyRegistry, convert_kovax_dataset, decode_kovax_row


def _board_to_planes64(board: chess.Board, prev_board: chess.Board | None = None) -> bytes:
    """Pack current board (+ optional previous board for EP) into Lc0 832-byte 104x uint64 planes."""
    planes = [0] * 104
    turn = board.turn
    flip = 0 if turn == chess.WHITE else 56
    for sq, piece in board.piece_map().items():
        bit = (sq ^ flip) ^ 7
        pt_idx = piece.piece_type - 1
        p_idx = pt_idx + (0 if piece.color == turn else 6)
        planes[p_idx] |= 1 << bit
    if prev_board is not None:
        # Encode plane 19 = opponent pawns in previous frame (same bit order!)
        for sq, piece in prev_board.piece_map().items():
            if piece.piece_type == chess.PAWN and piece.color != turn:
                bit = (sq ^ flip) ^ 7
                planes[19] |= 1 << bit
    return struct.pack('<104Q', *planes)


def _make_kovax_args(
    board: chess.Board,
    *,
    variant: int = 0,
    inv: int = 32,
    prev_board: chess.Board | None = None,
    visits: int = 400,
    corrupt_legal: bool = False,
    frc_castling: bool = False,
    null_teacher: bool = False,
    best_q: float = 0.20,
    played_q: float = 0.10,
    next_q: float = 0.15,
):
    legal = list(board.legal_moves)
    legal_idxs = [lc0_move_index(board, mv) for mv in legal]
    assert all(x is not None for x in legal_idxs)
    if corrupt_legal and legal_idxs:
        legal_idxs[0] = (legal_idxs[0] + 1) % 1858

    mcts_policy = [0.0] * len(legal)
    mcts_policy[0] = 0.7
    if len(legal) > 1:
        mcts_policy[1] = 0.3

    t_logits = None if null_teacher else [2.0 if i == 0 else 0.0 for i in range(len(legal))]
    turn = board.turn
    if frc_castling:
        cu_ooo = cu_oo = ct_ooo = ct_oo = 1
    elif turn == chess.WHITE:
        cu_oo = int(board.has_kingside_castling_rights(chess.WHITE))
        cu_ooo = int(board.has_queenside_castling_rights(chess.WHITE))
        ct_oo = int(board.has_kingside_castling_rights(chess.BLACK))
        ct_ooo = int(board.has_queenside_castling_rights(chess.BLACK))
    else:
        cu_oo = int(board.has_kingside_castling_rights(chess.BLACK))
        cu_ooo = int(board.has_queenside_castling_rights(chess.BLACK))
        ct_oo = int(board.has_kingside_castling_rights(chess.WHITE))
        ct_ooo = int(board.has_queenside_castling_rights(chess.WHITE))

    best_idx = legal_idxs[0]
    played_idx = legal_idxs[1] if len(legal_idxs) > 1 else legal_idxs[0]
    bd = 0.50
    w = 0.5 * (1.0 + best_q - bd)
    l = 0.5 * (1.0 - best_q - bd)

    return dict(
        variant=variant,
        planes_bytes=_board_to_planes64(board, prev_board=prev_board),
        castling_us_ooo=cu_ooo,
        castling_us_oo=cu_oo,
        castling_them_ooo=ct_ooo,
        castling_them_oo=ct_oo,
        stm_ep=(0 if turn == chess.WHITE else 1),
        rule50=board.halfmove_clock,
        invariance_info=inv,
        best_q=best_q,
        best_d=bd,
        played_q=played_q,
        visits=visits,
        played_idx=played_idx,
        best_idx=best_idx,
        legal_moves=legal_idxs,
        mcts_policy=mcts_policy,
        teacher_logits=t_logits,
        wdl_w=(None if null_teacher else w),
        wdl_d=(None if null_teacher else bd),
        wdl_l=(None if null_teacher else l),
        next_q=next_q,
    )


def test_decode_kovax_bit_exact_boards_castling_ep_and_promotions():
    # 1. White & Black castling (e1h1/e1a1 mapping) + variant 0 and 2
    b_cast = chess.Board('r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1')
    row, st = decode_kovax_row(**_make_kovax_args(b_cast, variant=2, inv=8))
    assert st == 'ok' and row is not None
    assert row['key'].tobytes() == position_key(b_cast)

    # 2. En passant reconstruction from plane 6 vs plane 19
    b_pre = chess.Board('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1')
    b_ep = chess.Board('rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2')
    b_pre_ep = chess.Board('rnbqkbnr/pppppppp/8/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1')
    row_ep, st_ep = decode_kovax_row(**_make_kovax_args(b_ep, prev_board=b_pre_ep))
    assert st_ep == 'ok' and row_ep is not None
    assert row_ep['key'].tobytes() == position_key(b_ep)

    # 3. Black underpromotions & queen promotion (4-char knight slot)
    b_promo = chess.Board('4k3/8/8/8/8/8/p7/3QK3 b - - 0 1')
    row_pr, st_pr = decode_kovax_row(**_make_kovax_args(b_promo, best_q=0.80, played_q=0.40, next_q=0.50))
    assert st_pr == 'ok' and row_pr is not None
    assert row_pr['key'].tobytes() == position_key(b_promo)
    assert int(row_pr['qmask'].sum()) == 2
    # Played Q stays positive in STM perspective (NOT negated!)
    assert float(row_pr['q'][1]) > 0.35


def test_decode_kovax_rejects_frc_bad_invariance_null_and_mismatch():
    b_std = chess.Board()
    assert decode_kovax_row(**_make_kovax_args(b_std, variant=1))[1] == 'variant'
    assert decode_kovax_row(**_make_kovax_args(b_std, inv=0x40))[1] == 'invariance'
    assert decode_kovax_row(**_make_kovax_args(b_std, inv=0x01))[1] == 'invariance'
    assert decode_kovax_row(**_make_kovax_args(b_std, null_teacher=True))[1] == 'null_teacher'
    assert decode_kovax_row(**_make_kovax_args(b_std, corrupt_legal=True))[1] == 'legal_mismatch'

    b_frc = chess.Board('qrkbbnrn/pppppppp/8/8/8/8/PPPPPPPP/BRNKNBQR w - - 0 1')
    assert decode_kovax_row(**_make_kovax_args(b_frc, variant=0, frc_castling=True))[1] == 'frc_castling'


def test_convert_kovax_local_parquet_e2e_and_exclusion(tmp_path):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    corpus = 'cleanvisits-bt4tf13g-v7op1'
    teacher = 'bt4-it332-fp16'
    base_dir = tmp_path / 'raw/data' / corpus / '202607'
    teach_dir = tmp_path / 'raw/teacher' / teacher / corpus / '202607'
    base_dir.mkdir(parents=True)
    teach_dir.mkdir(parents=True)

    boards = [
        chess.Board(),
        chess.Board('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'),
        chess.Board('r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 9'),
        chess.Board('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'),  # will be excluded
    ]
    rows_b = []
    rows_t = []
    for idx, brd in enumerate(boards):
        kw = _make_kovax_args(brd, variant=2 if idx == 2 else 0)
        rows_b.append(dict(
            variant=kw['variant'],
            planes=kw['planes_bytes'],
            castling_us_ooo=kw['castling_us_ooo'],
            castling_us_oo=kw['castling_us_oo'],
            castling_them_ooo=kw['castling_them_ooo'],
            castling_them_oo=kw['castling_them_oo'],
            side_to_move_or_enpassant=kw['stm_ep'],
            rule50_count=kw['rule50'],
            invariance_info=kw['invariance_info'],
            best_q=kw['best_q'],
            best_d=kw['best_d'],
            played_q=kw['played_q'],
            visits=kw['visits'],
            played_idx=kw['played_idx'],
            best_idx=kw['best_idx'],
            legal_moves=kw['legal_moves'],
            policy=kw['mcts_policy'],
            tgt_played_child_q=kw['played_q'],
        ))
        rows_t.append(dict(
            logits=kw['teacher_logits'],
            wdl_w=kw['wdl_w'],
            wdl_d=kw['wdl_d'],
            wdl_l=kw['wdl_l'],
            orig_q=kw['wdl_w'] - kw['wdl_l'],
            next_q=kw['next_q'],
        ))

    pq.write_table(pa.Table.from_pylist(rows_b), base_dir / 'part-00000.parquet')
    pq.write_table(pa.Table.from_pylist(rows_t), teach_dir / 'part-00000.parquet')

    excl_bin = tmp_path / 'exclude.bin'
    excl_bin.write_bytes(position_key(boards[-1]))

    out_dir = tmp_path / 'out' / 'kovax_bt4'
    rep = convert_kovax_dataset(
        out_dir,
        quota=100,
        corpora=(corpus,),
        teacher=teacher,
        local_dir=tmp_path / 'raw',
        exclude_keys=[excl_bin],
        workers=1,
        verify_bit_exact=True,
    )
    assert rep['added'] == 3
    assert rep['deduped'] == 1
    assert rep.get('rej_legal_mismatch', 0) == 0
    assert (out_dir / 'manifest.json').exists()
    # Verify vectorized split routing matches canonical split_for_key()
    for shard in sorted(out_dir.glob('*.npy')):
        split = shard.name.split('-')[0]
        arr = np.load(shard, allow_pickle=False)
        for row in arr:
            assert split_for_key(row['key'].tobytes()) == split


def test_kovax_mismatched_row_groups_and_compact_registry(tmp_path):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    corpus = 'cleanvisits-bt4tf13g-v7op1'
    teacher = 'bt4-it332-fp16'
    base_dir = tmp_path / 'raw/data' / corpus / '202607'
    teach_dir = tmp_path / 'raw/teacher' / teacher / corpus / '202607'
    base_dir.mkdir(parents=True)
    teach_dir.mkdir(parents=True)

    boards = [
        chess.Board(),
        chess.Board('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'),
        chess.Board('r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 9'),
        chess.Board('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'),
    ]
    rows_b, rows_t = [], []
    for brd in boards:
        kw = _make_kovax_args(brd)
        rows_b.append(dict(
            variant=kw['variant'],
            planes=kw['planes_bytes'],
            castling_us_ooo=kw['castling_us_ooo'],
            castling_us_oo=kw['castling_us_oo'],
            castling_them_ooo=kw['castling_them_ooo'],
            castling_them_oo=kw['castling_them_oo'],
            side_to_move_or_enpassant=kw['stm_ep'],
            rule50_count=kw['rule50'],
            invariance_info=kw['invariance_info'],
            best_q=kw['best_q'],
            best_d=kw['best_d'],
            played_q=kw['played_q'],
            visits=kw['visits'],
            played_idx=kw['played_idx'],
            best_idx=kw['best_idx'],
            legal_moves=kw['legal_moves'],
            policy=kw['mcts_policy'],
        ))
        rows_t.append(dict(
            logits=kw['teacher_logits'],
            wdl_w=kw['wdl_w'],
            wdl_d=kw['wdl_d'],
            wdl_l=kw['wdl_l'],
            orig_q=kw['wdl_w'] - kw['wdl_l'],
            next_q=kw['next_q'],
        ))

    # Deliberately write incompatible row-group layouts (1 vs 3 rows per RG)
    pq.write_table(pa.Table.from_pylist(rows_b), base_dir / 'part-00000.parquet', row_group_size=1)
    pq.write_table(pa.Table.from_pylist(rows_t), teach_dir / 'part-00000.parquet', row_group_size=3)

    excl_bin = tmp_path / 'exclude.bin'
    excl_bin.write_bytes(position_key(boards[-1]))
    reg = CompactKeyRegistry(tmp_path / 'reg_root', [excl_bin], merge_threshold=2)
    assert not reg.try_add(position_key(boards[-1]))
    assert reg.try_add(position_key(boards[0]))
    assert not reg.try_add(position_key(boards[0]))
    assert reg.try_add(position_key(boards[1]))  # triggers auto-merge into _sorted
    assert not reg.try_add(position_key(boards[0]))

    # Check chunk filtering & max_keep
    chunk = np.zeros(4, dtype=DTYPE)
    for i, brd in enumerate(boards):
        chunk[i]['key'] = np.frombuffer(position_key(brd), dtype=np.uint8)
    kept, ded = reg.filter_new_rows(chunk, max_keep=1)
    assert len(kept) == 1
    assert bytes(kept[0]['key'].tobytes()) == position_key(boards[2])
    assert ded >= 2

    # Explicitly verify hi-64 tie handling in CompactKeyRegistry
    hi_tie_bin = tmp_path / 'hi_tie.bin'
    k_tie_1 = b'\x00\x00\x00\x00\x00\x00\x00\x01' + b'\x00\x00\x00\x00\x00\x00\x00\x02'
    k_tie_2 = b'\x00\x00\x00\x00\x00\x00\x00\x01' + b'\x00\x00\x00\x00\x00\x00\x00\x09'
    k_tie_3 = b'\x00\x00\x00\x00\x00\x00\x00\x01' + b'\x00\x00\x00\x00\x00\x00\x00\x05'
    hi_tie_bin.write_bytes(k_tie_2 + k_tie_1 + k_tie_2)  # unsorted with duplicate
    reg_tie = CompactKeyRegistry(tmp_path / 'reg_tie', [hi_tie_bin], merge_threshold=4)
    assert reg_tie._has_hi_ties
    assert not reg_tie.try_add(k_tie_1)
    assert not reg_tie.try_add(k_tie_2)
    assert reg_tie.try_add(k_tie_3)
    tie_chunk = np.zeros(3, dtype=DTYPE)
    tie_chunk[0]['key'] = np.frombuffer(k_tie_1, dtype=np.uint8)
    tie_chunk[1]['key'] = np.frombuffer(k_tie_2, dtype=np.uint8)
    k_new = b'\x00\x00\x00\x00\x00\x00\x00\x01' + b'\x00\x00\x00\x00\x00\x00\x00\x07'
    tie_chunk[2]['key'] = np.frombuffer(k_new, dtype=np.uint8)
    kept_tie, ded_tie = reg_tie.filter_new_rows(tie_chunk)
    assert len(kept_tie) == 1 and ded_tie == 2
    assert bytes(kept_tie[0]['key'].tobytes()) == k_new

    out_dir = tmp_path / 'out' / 'kovax_bt4'
    rep = convert_kovax_dataset(
        out_dir,
        quota=100,
        corpora=(corpus,),
        teacher=teacher,
        local_dir=tmp_path / 'raw',
        exclude_keys=[excl_bin],
        workers=2,
        verify_bit_exact=True,
    )
    assert rep['added'] == 3
    assert rep['deduped'] == 1
    assert rep.get('rej_legal_mismatch', 0) == 0


def test_compact_registry_index_cache_is_incremental(tmp_path):
    import json as _json

    cache = tmp_path / 'idx'
    k1 = b'\x00' * 8 + b'\x00' * 7 + b'\x01'
    k2 = b'\x00' * 8 + b'\x00' * 7 + b'\x02'
    k3 = b'\x00' * 8 + b'\x00' * 7 + b'\x03'
    a = tmp_path / 'a.bin'
    a.write_bytes(k2 + k1)
    reg = CompactKeyRegistry(tmp_path / 'root', [a], index_cache=cache)
    assert not reg.try_add(k1) and not reg.try_add(k2)
    meta = _json.loads((tmp_path / 'idx.json').read_text())
    assert meta['n_keys'] == 2 and len(meta['inputs']) == 1

    # Second start: unchanged input is NOT re-read (corrupt-proof: delete the source bytes' content size stays).
    reg2 = CompactKeyRegistry(tmp_path / 'root', [a], index_cache=cache)
    assert not reg2.try_add(k1) and reg2.try_add(k3)
    assert k1 in reg2.seen and len(reg2.seen) == 3

    # A new input file is merged incrementally and persisted.
    b = tmp_path / 'b.bin'
    b.write_bytes(k3)
    reg3 = CompactKeyRegistry(tmp_path / 'root', [a, b], index_cache=cache)
    assert not reg3.try_add(k3)
    assert _json.loads((tmp_path / 'idx.json').read_text())['n_keys'] == 3


def test_games_cursor_roundtrip_and_month_url(tmp_path):
    from scripts.prepare_local_data import (
        lichess_games_month_url,
        read_games_cursor,
        write_games_cursor,
    )

    d = tmp_path / 'lichess_games'
    assert read_games_cursor(d, 'src-a') == 0
    write_games_cursor(d, 'src-a', 123_456)
    assert read_games_cursor(d, 'src-a') == 123_456
    assert read_games_cursor(d, 'src-b') == 0  # different month/source never inherits a cursor
    assert lichess_games_month_url('2026-08').endswith('lichess_db_standard_rated_2026-08.pgn.zst')
    import pytest

    with pytest.raises(ValueError):
        lichess_games_month_url('2026-13')


def test_compact_registry_high_bit_uint64_precision(tmp_path):
    """Keys differing only in low bits above 2^53 must never collide via float64 promotion."""
    import struct as _st

    k1 = _st.pack('>QQ', (1 << 60) + 1, 7)
    k2 = _st.pack('>QQ', (1 << 60) + 2, 7)
    p = tmp_path / 'hi60.bin'
    p.write_bytes(k1)
    reg = CompactKeyRegistry(tmp_path / 'r', [p])
    assert not reg.try_add(k1)
    assert reg.try_add(k2)
    assert k1 in reg.seen and k2 in reg.seen
