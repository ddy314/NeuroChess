from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from neurochess.dataset import DTYPE, ShardWriter, empty_record
from neurochess.encoding import position_key
from scripts.build_iron_gate import (
    DEFAULT_STOCKFISH,
    build_iron_gate,
    classify_bucket,
    collect_exclusion_keys_array,
    verify_zero_overlap,
)
from scripts.eval_iron_gate import evaluate_predictions_on_gate, load_iron_gate
from scripts.prepare_fresh_v4 import build_v4_manifest, main as fresh_v4_main
from tests.test_kovax_v4 import _make_kovax_args


def test_bucket_classifier_and_overlap_check(tmp_path):
    rem = dict(middlegame=2, endgame_6_14=2, tactical=2, post_opening=2)
    assert classify_bucket(20, 30, 0.1, 0.35, False, rem, 0, 0, 2) == 'tactical'
    assert classify_bucket(10, 15, 0.0, 0.05, False, rem, 0, 0, 2) == 'endgame_6_14'
    assert classify_bucket(30, 25, 0.05, 0.05, False, rem, 0, 0, 2) == 'post_opening'
    assert classify_bucket(22, 30, 0.1, 0.05, False, rem, 0, 0, 2) == 'middlegame'

    b1 = chess.Board()
    b2 = chess.Board('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1')
    gate_keys = tmp_path / 'gate_keys.bin'
    gate_keys.write_bytes(position_key(b1))

    ds_dir = tmp_path / 'ds'
    w = ShardWriter(ds_dir / 'src_a', shard_size=8)
    r2, _ = empty_record(b2)
    w.add('train', r2)
    w.close()
    rep_clean = verify_zero_overlap(gate_keys, [ds_dir])
    assert rep_clean['overlaps'] == 0

    r1, _ = empty_record(b1)
    w2 = ShardWriter(ds_dir / 'src_b', shard_size=8)
    w2.add('train', r1)
    w2.close()
    rep_dirty = verify_zero_overlap(gate_keys, [ds_dir])
    assert rep_dirty['overlaps'] == 1


def test_eval_iron_gate_metrics_perfect_vs_blunder():
    b = chess.Board()
    row, legal = empty_record(b)
    n = len(legal)
    row['policy'][:n] = np.float16(0.0)
    row['policy'][0] = np.float16(0.8)
    row['policy'][1] = np.float16(0.2)
    row['q'][:n] = np.float16(0.0)
    row['q'][0] = np.float16(0.40)
    row['q'][1] = np.float16(0.10)
    row['q'][2] = np.float16(-0.40)
    row['qmask'][:3] = True
    row['value'] = np.array([0.55, 0.30, 0.15], dtype=np.float32)
    row['value_weight'] = 1.0

    rows = np.asarray([row], dtype=DTYPE)
    meta = [dict(index=0, bucket='tactical', piece_count=32)]

    # Perfect predictions
    p_good = np.full((1, 256), -1e9, dtype=np.float32)
    p_good[0, 0] = 5.0
    p_good[0, 1] = 3.0
    q_good = np.zeros((1, 256), dtype=np.float32)
    q_good[0, 0] = 0.40
    q_good[0, 1] = 0.10
    q_good[0, 2] = -0.40
    wdl_good = np.log(np.array([[0.55, 0.30, 0.15]], dtype=np.float32))
    rep_good = evaluate_predictions_on_gate(rows, meta, p_good, q_good, wdl_good)
    assert rep_good['overall']['policy_top1'] == 1.0
    assert rep_good['overall']['policy_regret'] == pytest.approx(0.0, abs=1e-4)
    assert rep_good['overall']['q_prior_regret'] == pytest.approx(0.0, abs=1e-4)
    assert rep_good['overall']['blunder_rate_15'] == 0.0
    assert rep_good['overall']['q_pair_acc'] == 1.0

    # Blunder prediction (picks move 2 with q=-0.40)
    p_bad = np.full((1, 256), -1e9, dtype=np.float32)
    p_bad[0, 2] = 6.0
    rep_bad = evaluate_predictions_on_gate(rows, meta, p_bad, None, wdl_good)
    assert rep_bad['overall']['policy_top1'] == 0.0
    assert rep_bad['overall']['policy_regret'] == pytest.approx(0.80, abs=1e-3)
    assert rep_bad['overall']['blunder_rate_15'] == 1.0
    assert rep_bad['overall']['q_prior_regret'] is None


@pytest.mark.skipif(not DEFAULT_STOCKFISH.exists(), reason='Local Stockfish binary required')
def test_build_iron_gate_mini_with_stockfish_and_fresh_v4_guards(tmp_path):
    fens = [
        # Post-opening (>=27 pieces)
        'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
        'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3',
        # Endgame (6..14 pieces)
        '4k3/5pp1/7p/8/8/5N2/5PPP/4R1K1 w - - 0 35',
        '6k1/5p2/6p1/8/3R4/8/5PP1/6K1 b - - 0 40',
        # Tactical (clear winning capture / check)
        'r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4',
        'r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3',
        # Middlegame (15..26 pieces, balanced material)
        'r2q1rk1/pp3ppp/2n1pn2/3p4/3P4/2P1PN2/PP3PPP/R2Q1RK1 w - - 0 12',
        '2rq1rk1/pp3ppp/2n1p3/3p4/3P4/2P1PN2/PP1Q1PPP/2R2RK1 w - - 0 14',
    ]
    fen_file = tmp_path / 'cands.fen'
    fen_file.write_text('\n'.join(fens) + '\n')

    gate_dir = tmp_path / 'gate'
    manifest = build_iron_gate(
        gate_dir,
        fen_files=[fen_file],
        stockfish=DEFAULT_STOCKFISH,
        sf_workers=2,
        sf_nodes=10_000,
        sf_multipv=5,
        buckets=dict(middlegame=1, endgame_6_14=1, tactical=1, post_opening=1),
        exclude_keys=[],
        exclude_dirs=[],
        calibration_fen=None,
    )
    assert manifest['total'] == 4
    rows, meta = load_iron_gate(gate_dir)
    assert len(rows) == 4 and len(meta) == 4
    assert (gate_dir / 'exclude-keys.bin').stat().st_size == 4 * 16

    # prepare_fresh_v4 requires --iron-gate-keys unless --allow-no-gate
    with pytest.raises(FileNotFoundError):
        fresh_v4_main(['--out', str(tmp_path / 'fv4'), '--iron-gate-keys', str(tmp_path / 'missing.bin'), '--dry-run'])

    # build_v4_manifest enforces lichess_puzzles <= 0.04
    m_dir = tmp_path / 'm'
    m_dir.mkdir()
    m_out = build_v4_manifest(
        m_dir,
        available_sources=['kovax_bt4', 'lichess_eval', 'lichess_games', 'chessbench', 'syzygy_local', 'lichess_puzzles'],
        puzzle_cap=0.04,
    )
    assert m_out['recommended_mixture']['lichess_puzzles'] <= 0.04
    assert m_out['recommended_max_epochs']['kovax_bt4'] == 1.0


def test_verify_zero_overlap_follows_symlinks_and_reuse_from(tmp_path):
    b_gate = chess.Board()
    b_eval = chess.Board('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1')
    b_lc0 = chess.Board('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1')
    b_kovax = chess.Board('r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 9')

    gate_keys = tmp_path / 'gate.bin'
    gate_keys.write_bytes(position_key(b_gate))

    # Clean symlinked dataset audit
    reuse_root = tmp_path / 'reuse_src'
    w_ev = ShardWriter(reuse_root / 'lichess_eval', shard_size=8)
    r_ev, _ = empty_record(b_eval)
    w_ev.add('train', r_ev)
    w_ev.close()

    w_lc0 = ShardWriter(reuse_root / 'lc0', shard_size=8)
    r_lc0, _ = empty_record(b_lc0)
    w_lc0.add('train', r_lc0)
    w_lc0.close()

    ds_link_test = tmp_path / 'ds_link_test'
    ds_link_test.mkdir()
    (ds_link_test / 'lichess_eval').symlink_to(reuse_root / 'lichess_eval')
    clean_audit = verify_zero_overlap(gate_keys, [ds_link_test])
    assert clean_audit['total_rows'] == 1
    assert clean_audit['overlaps'] == 0
    assert 'ds_link_test/lichess_eval' in clean_audit['per_source']

    # Compact array collector also traverses symlinks
    arr_ex = collect_exclusion_keys_array(exclude_dirs=[ds_link_test], calibration_fen=None)
    assert len(arr_ex) == 1

    # End-to-end prepare_fresh_v4 --reuse-from with local Kovax
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    corpus = 'cleanvisits-bt4tf13g-v7op1'
    teacher = 'bt4-it332-fp16'
    base_dir = tmp_path / 'raw_kovax/data' / corpus / '202607'
    teach_dir = tmp_path / 'raw_kovax/teacher' / teacher / corpus / '202607'
    base_dir.mkdir(parents=True)
    teach_dir.mkdir(parents=True)

    rows_b, rows_t = [], []
    for brd in (b_lc0, b_kovax):  # b_lc0 should be deduped via excluded reuse_root/lc0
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
    pq.write_table(pa.Table.from_pylist(rows_b), base_dir / 'part-00000.parquet')
    pq.write_table(pa.Table.from_pylist(rows_t), teach_dir / 'part-00000.parquet')

    out_v4 = tmp_path / 'fresh_v4_out'
    ex_bin = tmp_path / 'ex.bin'
    fresh_v4_main([
        '--out', str(out_v4),
        '--iron-gate-keys', str(gate_keys),
        '--exclude-files',
        '--exclude-dirs',
        '--exclude-bin-out', str(ex_bin),
        '--reuse-from', str(reuse_root),
        '--reuse-sources', 'lichess_eval',
        '--kovax-local-dir', str(tmp_path / 'raw_kovax'),
        '--kovax-corpora', corpus,
        '--quota-kovax', '10',
        '--quota-lichess-eval', '0',
        '--quota-lichess-games', '0',
        '--quota-lichess-puzzles', '0',
        '--quota-chessbench', '0',
        '--quota-syzygy', '0',
        '--target-steps', '10',
        '--effective-batch', '2',
        '--workers', '1',
    ])

    assert (out_v4 / 'lichess_eval').is_symlink()
    assert not (out_v4 / 'lc0').exists()
    manifest = json.loads((out_v4 / 'manifest.json').read_text())
    assert set(manifest['recommended_mixture']) == {'kovax_bt4', 'lichess_eval'}
    assert sum(manifest['recommended_mixture'].values()) == pytest.approx(1.0, abs=1e-5)
    assert manifest['train_rows']['kovax_bt4'] + manifest['train_rows']['lichess_eval'] <= 2

    # Dirty symlinked shard detection
    w_bad = ShardWriter(reuse_root / 'lichess_eval', shard_size=8)
    r_bad, _ = empty_record(b_gate)
    w_bad.add('train', r_bad)
    w_bad.close()
    dirty_audit = verify_zero_overlap(gate_keys, [out_v4])
    assert dirty_audit['overlaps'] == 1
