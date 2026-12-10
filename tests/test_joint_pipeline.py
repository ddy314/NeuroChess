"""Tests for the Route-2 local self-play, Lc0 BT4 + Stockfish relabel, and loop pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import pytest
import torch

from neurochess.dataset import (
    DTYPE,
    FLAG_FULL_ACTION,
    EpochSourcePool,
    MultiSourceMixture,
    ShardWriter,
    empty_record,
    joint_terms,
    numpy_batch,
)
from neurochess.fp8_linear import FP8Linear
from neurochess.model import ModelConfig, NeuroChessModel, QHeadConfig, load_model
from neurochess.lc0_decode import LC0_MOVE_TO_IDX
from neurochess.lc0_teacher import (
    _encode_child_from_suffix,
    _encode_child_suffix_91,
    board_history_from_uci,
    encode_lc0_classic_112,
    lc0_move_index,
)
from scripts.relabel_joint import build_joint_row, iter_input_records, load_exclude_keys, wdl_from_scalar
from scripts.run_joint_loop import DEFAULT_TRT_DEPS, DEFAULT_TRT_PY, stage_training_dataset, trt_env


def test_encode_lc0_classic_112_history_and_symmetry():
    # 1) Single-board FEN repeats oldest frame across slots 0..7 with rep2=False for slots 1..7.
    b = chess.Board()
    planes = encode_lc0_classic_112([b])
    assert planes.shape == (112, 8, 8) and planes.dtype == np.float32
    for offset in range(1, 8):
        np.testing.assert_array_equal(planes[offset * 13:offset * 13 + 12], planes[:12])
        assert planes[offset * 13 + 12].sum() == 0.0
    # Castling planes (104..107), turn=White -> plane 108 == 0, raw halfmove=0 -> 109 == 0, plane 111 == 1
    assert np.all(planes[104:108] == 1.0)
    assert np.all(planes[108] == 0.0)
    assert np.all(planes[109] == 0.0)
    assert np.all(planes[111] == 1.0)

    # 2) Color-flip rank symmetry (same legal symmetric middlegame from White vs Black POV)
    sym_w = chess.Board('r1bq1rk1/ppp1bppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 17 8')
    sym_b = chess.Board('r1bq1rk1/ppp2ppp/2np1n2/2b1p3/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 b - - 17 8')
    pw = encode_lc0_classic_112([sym_w])
    pb = encode_lc0_classic_112([sym_b])
    np.testing.assert_array_equal(pw[:108], pb[:108])
    assert np.all(pw[108] == 0.0) and np.all(pb[108] == 1.0)
    assert float(pw[109, 0, 0]) == 17.0 and float(pb[109, 0, 0]) == 17.0

    # 3) Multi-ply history + repetition plane via board_history_from_uci
    hist = board_history_from_uci(
        chess.STARTING_FEN,
        ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1', 'f6g8'],
        max_len=8,
    )
    assert len(hist) == 8
    assert hist[-1][1] is True  # starting position repeated (actually 3rd occurrence)
    ph = encode_lc0_classic_112(hist)
    assert np.all(ph[12] == 1.0)


def test_lc0_move_index_castling_and_promotions():
    # White & Black castling map to king->rook squares in Lc0's 1,858-way index
    bw = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
    idx_w_oo = lc0_move_index(bw, chess.Move.from_uci('e1g1'))
    idx_w_ooo = lc0_move_index(bw, chess.Move.from_uci('e1c1'))
    assert idx_w_oo == LC0_MOVE_TO_IDX['e1h1']
    assert idx_w_ooo == LC0_MOVE_TO_IDX['e1a1']

    bb = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1')
    assert lc0_move_index(bb, chess.Move.from_uci('e8g8')) == idx_w_oo
    assert lc0_move_index(bb, chess.Move.from_uci('e8c8')) == idx_w_ooo

    # Promotions: Q/R/B distinct suffixes, N uses base move string
    pw = chess.Board('7k/4P3/8/8/8/8/8/6K1 w - - 0 1')
    pb = chess.Board('6k1/8/8/8/8/8/4p3/7K b - - 0 1')
    for promo in ('q', 'r', 'b', 'n'):
        iw = lc0_move_index(pw, chess.Move.from_uci(f'e7e8{promo}'))
        ib = lc0_move_index(pb, chess.Move.from_uci(f'e2e1{promo}'))
        assert iw is not None and iw == ib
    idxs_w = {lc0_move_index(pw, chess.Move.from_uci(f'e7e8{p}')) for p in ('q', 'r', 'b', 'n')}
    assert len(idxs_w) == 4


def test_relabel_joint_build_row_and_dataset_compat(tmp_path):
    # wdl_from_scalar exact invariant: w + d + l == 1, w - l == v
    for v in (-1.0, -0.4, 0.0, 0.35, 1.0):
        w, d, l = wdl_from_scalar(v, draw_anchor=0.6)
        assert w >= 0.0 and d >= 0.0 and l >= 0.0
        assert abs((w + d + l) - 1.0) < 1e-5
        assert abs((w - l) - v) < 1e-5

    writer = ShardWriter(tmp_path / 'selfplay_joint', shard_size=64)
    b = chess.Board('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1')
    legal = list(b.legal_moves)
    assert len(legal) > 0

    # 1) Non-overridden full Q coverage -> expect FLAG_FULL_ACTION and all qmask True.
    q_lc0_poisoned = np.linspace(0.5, -0.2, len(legal), dtype=np.float32)
    q_lc0_poisoned[3] = 0.99  # stale tactically-blind Lc0 Q on a non-PV move
    lc0_res_full = dict(
        board=b,
        legal_moves=legal,
        policy=np.full(len(legal), 1.0 / len(legal), dtype=np.float32),
        wdl=np.array([0.8, 0.15, 0.05], dtype=np.float32),
        q=q_lc0_poisoned,
        qmask=np.ones(len(legal), dtype=bool),
    )
    sp_rec = dict(
        has_selfplay=True,
        sp_policy={legal[0].uci(): 0.9, legal[1].uci(): 0.1},
        sp_q={legal[0].uci(): (0.9, 20), legal[1].uci(): (0.1, 1)},  # visits=1 ignored
        root_v=0.85,
        game_z=1.0,
    )
    row_full, st_full = build_joint_row(b, lc0_res_full, sp_rec=sp_rec, sf_override_pvs=None)
    assert row_full.dtype == DTYPE
    assert st_full['full_action'] is True and st_full['overridden'] is False
    assert (int(row_full['flags']) & FLAG_FULL_ACTION) != 0
    n = len(legal)
    assert abs(float(row_full['policy'][:n].sum()) - 1.0) < 1e-2
    assert abs(float(row_full['value'].sum()) - 1.0) < 1e-5
    assert bool(row_full['qmask'][:n].all())

    # 2) Stockfish override must clear stale unverified Lc0 Q entries so legal[3] cannot outrank SF best.
    sf_override = [
        (legal[2].uci(), 300.0, 0.95, np.array([0.97, 0.03, 0.0], dtype=np.float32)),
        (legal[0].uci(), 50.0, 0.25, np.array([0.45, 0.35, 0.20], dtype=np.float32)),
    ]
    row, st = build_joint_row(b, lc0_res_full, sp_rec=sp_rec, sf_override_pvs=sf_override)
    assert row.dtype == DTYPE
    assert st['overridden'] is True
    assert st['full_action'] is False
    assert (int(row['flags']) & FLAG_FULL_ACTION) == 0
    assert st['q_covered'] == 2
    assert bool(row['qmask'][2]) and bool(row['qmask'][0])
    assert not bool(row['qmask'][3])
    assert abs(float(row['policy'][:n].sum()) - 1.0) < 1e-2
    assert abs(float(row['value'].sum()) - 1.0) < 1e-5

    # Add enough distinct train rows to verify ShardWriter -> EpochSourcePool -> joint_terms
    cur = chess.Board()
    opening_ucis = ('e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'f8c5', 'c2c3', 'g8f6', 'd2d3', 'd7d6', 'e1g1', 'e8g8')
    for mv_uci in opening_ucis:
        l_moves = list(cur.legal_moves)
        lr = dict(
            board=cur.copy(stack=False),
            legal_moves=l_moves,
            policy=np.full(len(l_moves), 1.0 / len(l_moves), dtype=np.float32),
            wdl=np.array([0.25, 0.50, 0.25], dtype=np.float32),
            q=np.zeros(len(l_moves), dtype=np.float32),
            qmask=np.ones(len(l_moves), dtype=bool),
        )
        r, _ = build_joint_row(cur, lr)
        writer.add('train', r)
        cur.push_uci(mv_uci)
    writer.close()

    # Dedup registry loads keys from existing shards
    keys = load_exclude_keys(existing_dir=tmp_path / 'selfplay_joint')
    assert len(keys) == len(opening_ucis)

    pool = EpochSourcePool(tmp_path / 'selfplay_joint', seed=1)
    drawn = pool.sample(min(4, pool.total))
    pool.close()
    np_b = numpy_batch(drawn)
    batch = {k: torch.as_tensor(np.ascontiguousarray(v)) for k, v in np_b.items()}
    model = NeuroChessModel(
        ModelConfig(width=32, layers=2, heads=4, head_width=16, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()
    out = model.forward_train(batch['tokens'], batch['meta'], batch['moves'])
    terms = joint_terms(out, batch, label_smoothing=0.02)
    for k in ('policy', 'q', 'value'):
        assert torch.isfinite(terms[k]).all()


def test_train_local_init_ema_and_model_load(tmp_path):
    model = NeuroChessModel(
        ModelConfig(width=32, layers=2, heads=4, head_width=16, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()
    ckpt = model.checkpoint()
    lean_path = tmp_path / 'best-ema.pt'
    torch.save(ckpt, lean_path)
    with pytest.raises(ValueError, match='EMA'):
        load_model(lean_path, 'cpu', use_ema=True)

    # Create mock last.pt with modified EMA weights
    ema_sd = {k: (v.clone() + 0.25 if v.is_floating_point() else v.clone()) for k, v in ckpt['model'].items()}
    last_path = tmp_path / 'last.pt'
    torch.save({**ckpt, 'ema': ema_sd}, last_path)

    m_raw = load_model(last_path, 'cpu', use_ema=False)
    m_ema = load_model(last_path, 'cpu', use_ema=True)
    p_name = next(n for n, p in m_raw.named_parameters() if p.is_floating_point())
    assert torch.allclose(
        dict(m_ema.named_parameters())[p_name],
        dict(m_raw.named_parameters())[p_name] + 0.25,
        atol=1e-6,
    )

    # Confirm scripts/train_local.py exposes --init-ema
    help_out = subprocess.check_output(
        [sys.executable, '-m', 'scripts.train_local', '--help'],
        cwd=str(ROOT),
        text=True,
    )
    assert '--init-ema' in help_out


def test_run_joint_loop_staging_and_state(tmp_path):
    anchor = tmp_path / 'anchor'
    for src in ('lichess_eval', 'lc0'):
        (anchor / src).mkdir(parents=True)
        w = ShardWriter(anchor / src, shard_size=8)
        row, _ = empty_record(chess.Board())
        row['policy'][0] = 1.0
        row['value'] = [0.2, 0.6, 0.2]
        row['value_weight'] = 1.0
        w.add('train', row)
        w.close()
    (anchor / 'manifest.json').write_text(json.dumps({
        'recommended_mixture': {'lichess_eval': 0.6, 'lc0': 0.4},
        'recommended_max_epochs': {'lichess_eval': 2.0, 'lc0': 2.0},
    }))

    ds = tmp_path / 'staged'
    mix, max_ep = stage_training_dataset(ds, anchor, selfplay_weight=0.4, selfplay_max_epochs=4.0)
    assert abs(mix['selfplay_joint'] - 0.4) < 1e-6
    assert abs(sum(mix.values()) - 1.0) < 1e-5
    assert max_ep['selfplay_joint'] == 4.0 and max_ep['lc0'] == 2.0
    assert (ds / 'lichess_eval').is_symlink() and (ds / 'lc0').is_symlink()
    assert (ds / 'manifest.json').exists()


def test_selfplay_binary_katago_and_gumbel_smoke(tmp_path):
    sp_bin = ROOT / 'engine/build/neurochess_selfplay'
    plan = Path(os.environ.get('NEUROCHESS_PLAN', str(ROOT / 'models/neurochess-v3-main-last-ema-int8.plan')))
    assert sp_bin.is_file(), f'Missing binary: {sp_bin}'
    assert plan.is_file(), f'Missing plan: {plan}'

    for mode, extra in [
        ('katago', ['--fast-sims', '8', '--full-sims', '16', '--p-full', '0.5', '--forced-k', '2.0']),
        ('gumbel', ['--gumbel-sims', '8', '--gumbel-k', '4']),
    ]:
        out_jsonl = tmp_path / f'{mode}.jsonl'
        cmd = [
            str(sp_bin),
            '--engine', str(plan),
            '--out', str(out_jsonl),
            '--mode', mode,
            '--games', '2',
            '--concurrency', '2',
            '--batch', '2',
            '--max-plies', '32',
            '--seed', '123',
            *extra,
        ]
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        lines = [ln.strip() for ln in out_jsonl.read_text().splitlines() if ln.strip()]
        assert len(lines) > 0, f'No output positions for mode={mode}'
        for ln in lines:
            rec = json.loads(ln)
            b = chess.Board(rec['fen'])
            for uci in rec['moves']:
                b.push_uci(uci)
            assert b.fen() == rec['pos_fen']
            legal_ucis = {m.uci() for m in b.legal_moves}
            pol_sum = sum(p for _u, p in rec['policy'])
            assert abs(pol_sum - 1.0) < 1e-3
            for u, _p in rec['policy']:
                assert u in legal_ucis
            for u, qv, vis in rec['q']:
                assert u in legal_ucis and -1.0 <= qv <= 1.0 and vis >= 0
            assert rec['game_z'] in (-1, 0, 1, -1.0, 0.0, 1.0)


def test_lc0_bt4_trt_live_sanity():
    lc0_plan = ROOT / 'local/lc0/bt4-5000000-fp16.plan'
    assert lc0_plan.is_file(), f'Missing Lc0 plan: {lc0_plan}'
    assert DEFAULT_TRT_PY.is_file(), f'Missing TRT python: {DEFAULT_TRT_PY}'
    code = """
import chess
from neurochess.lc0_teacher import Lc0TensorRTTeacher, extract_legal_policy
t = Lc0TensorRTTeacher(%r)
boards = [
    chess.Board('6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1'),
    chess.Board('3q2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1'),
    chess.Board('4k3/8/8/8/8/8/4Q3/4K3 w - - 98 60'),
]
pol, wdl, _ = t.evaluate_batch([[b] for b in boards])
t.close()
l0, p0, _ = extract_legal_policy(boards[0], pol[0], t.policy_is_probs)
l1, p1, _ = extract_legal_policy(boards[1], pol[1], t.policy_is_probs)
top0 = l0[int(p0.argmax())].uci()
top1 = l1[int(p1.argmax())].uci()
assert top0 == 'd1d8' and wdl[0][0] > 0.99, (top0, wdl[0])
assert top1 == 'd8d1' and wdl[1][0] > 0.99, (top1, wdl[1])
assert wdl[2][1] > 0.95, wdl[2]
print('OK', top0, top1, wdl[2].tolist())
""" % str(lc0_plan)
    res = subprocess.run(
        [str(DEFAULT_TRT_PY), '-c', code],
        cwd=str(ROOT),
        env=trt_env(DEFAULT_TRT_DEPS),
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'OK' in res.stdout


def test_selfplay_dashboard_snapshot_and_server(tmp_path):
    import urllib.request
    from scripts.selfplay_dashboard import (
        build_selfplay_snapshot,
        parse_selfplay_log,
        start_selfplay_dashboard_server,
    )

    work = tmp_path / 'joint-run'
    (work / 'raw').mkdir(parents=True)
    (work / 'train' / 'round_001').mkdir(parents=True)
    (work / 'loop_state.json').write_text(json.dumps({
        'pid': os.getpid(),
        'total_rounds': 4,
        'current_round': 1,
        'current_stage': 'selfplay',
        'config': {'mode': 'katago', 'games_per_round': 64, 'concurrency': 32, 'batch': 32},
        'rounds': {'1': {'selfplay_done': False, 'relabel_done': False, 'train_done': False, 'export_done': False}},
    }))
    (work / 'loop.log').write_text(
        '[2026-12-07 10:00:00] === Round 1/4: Stage 1 Self-Play (katago) ===\n'
        '[selfplay] games=8/64 | pos=420 (210.5 pos/s) | sims=24000 (12000.0 sims/s) | W/D/L=3/4/1 | resigns=2\n'
        '[selfplay] games=16/64 | pos=850 (220.0 pos/s) | sims=48000 (12500.0 sims/s) | W/D/L=6/7/3 | resigns=4\n'
    )
    (work / 'raw' / 'round_001.jsonl.tmp').write_text(
        json.dumps({
            'fen': chess.STARTING_FEN,
            'moves': ['e2e4'],
            'pos_fen': 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
            'policy': [['e7e5', 0.6], ['c7c5', 0.4]],
            'q': [['e7e5', 0.05, 24]],
            'root_v': 0.04,
            'game_z': -1.0,
            'sims': 48,
            'mode': 'katago',
            'full': True,
        }) + '\n' +
        json.dumps({
            'fen': chess.STARTING_FEN,
            'moves': ['e2e4', 'e7e5'],
            'pos_fen': 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
            'policy': [['g1f3', 0.8], ['f1c4', 0.2]],
            'q': [['g1f3', 0.1, 32]],
            'root_v': 0.12,
            'game_z': 1.0,
            'sims': 48,
            'mode': 'katago',
            'full': False,
        }) + '\n'
    )

    parsed = parse_selfplay_log((work / 'loop.log').read_text().splitlines())
    assert parsed['active_round'] == 1
    assert parsed['total_rounds'] == 4
    assert len(parsed['selfplay_series']) == 2
    assert parsed['selfplay_latest']['games'] == 16
    assert parsed['selfplay_latest']['sims_per_sec'] == 12500.0

    snap = build_selfplay_snapshot(work, include_gpu=False)
    assert snap['pid_alive'] is True
    assert snap['raw_tail']['file'] == 'round_001.jsonl.tmp'
    assert len(snap['raw_tail']['recent_games']) == 1
    assert snap['raw_tail']['recent_games'][0]['result'] == '1-0'
    assert snap['raw_tail']['latest_pos']['last_move'] == 'e7e5'

    srv, _t, port = start_selfplay_dashboard_server(work, host='127.0.0.1', port=18970, max_port_tries=10)
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/snapshot', timeout=3) as resp:
            body = json.loads(resp.read().decode('utf-8'))
            assert body['state']['current_round'] == 1
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=3) as resp:
            html = resp.read().decode('utf-8')
            assert 'NeuroChess · 自博弈监控' in html
    finally:
        srv.shutdown()
        srv.server_close()


def test_lc0_child_suffix_bit_exact():
    h1_w = [chess.Board()]
    h1_b_board = chess.Board()
    h1_b_board.push_uci('e2e4')
    h1_b = [(h1_b_board, True)]
    h3 = board_history_from_uci(chess.STARTING_FEN, ['e2e4', 'e7e5'], max_len=8)
    h8 = board_history_from_uci(
        chess.STARTING_FEN,
        ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1', 'f6g8', 'e2e4'],
        max_len=8,
    )
    for hist in (h1_w, h1_b, h3, h8):
        last = hist[-1]
        parent = last[0] if isinstance(last, tuple) else last
        suffix = _encode_child_suffix_91(hist, not parent.turn)
        for occ_rep2 in (False, True):
            for mv in list(parent.legal_moves)[:4]:
                child = parent.copy(stack=False)
                child.push(mv)
                fast = _encode_child_from_suffix(child, occ_rep2, suffix, rule50_scale=1.0, classic_turn_plane=True)
                ref = encode_lc0_classic_112(list(hist[-7:]) + [(child, occ_rep2)], rule50_scale=1.0, classic_turn_plane=True)
                np.testing.assert_array_equal(fast, ref)


def test_incremental_history_replay_matches_full(tmp_path):
    alt_fen = 'r1bqk2r/pp1pppbp/2n2np1/6B1/2P1P3/2NQ4/PP3PPP/R3KBNR b KQkq - 0 10'
    g1_moves = ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'e2e4', 'e7e5', 'd2d4', 'e5d4']
    g2_moves = ['e8g8', 'e1c1', 'd7d6']

    raw_recs = []
    b1 = chess.Board()
    for i, uci in enumerate(g1_moves):
        b1.push_uci(uci)
        raw_recs.append({
            'fen': chess.STARTING_FEN,
            'moves': g1_moves[:i + 1],
            'pos_fen': b1.fen(),
            'policy': [[list(b1.legal_moves)[0].uci(), 1.0]],
            'q': [],
            'root_v': 0.0,
            'game_z': 0.0,
            'full': (i % 2 == 0),
        })
    b2 = chess.Board(alt_fen)
    for i, uci in enumerate(g2_moves):
        b2.push_uci(uci)
        raw_recs.append({
            'fen': alt_fen,
            'moves': g2_moves[:i + 1],
            'pos_fen': b2.fen(),
            'policy': [[list(b2.legal_moves)[0].uci(), 1.0]],
            'q': [],
            'root_v': 0.1,
            'game_z': 1.0,
            'full': True,
        })

    jsonl_path = tmp_path / 'games.jsonl'
    jsonl_path.write_text('\n'.join(json.dumps(r) for r in raw_recs) + '\n', encoding='utf-8')

    for only_full in (False, True):
        got = list(iter_input_records([jsonl_path], only_full=only_full))
        expected = [r for r in raw_recs if not only_full or r['full']]
        assert len(got) == len(expected)
        for rec, exp in zip(got, expected):
            assert rec['board'].fen() == exp['pos_fen']
            ref_hist = board_history_from_uci(exp['fen'], exp['moves'], max_len=8)
            np.testing.assert_array_equal(
                encode_lc0_classic_112(rec['history']),
                encode_lc0_classic_112(ref_hist),
            )


def test_run_joint_loop_sliding_window_and_anti_exhaustion(tmp_path):
    anchor = tmp_path / 'anchor'
    (anchor / 'lichess_eval').mkdir(parents=True)
    wa = ShardWriter(anchor / 'lichess_eval', shard_size=64)
    b = chess.Board()
    for i in range(64):
        nb = b.copy(stack=False)
        mvs = list(nb.legal_moves)
        if i < len(mvs):
            nb.push(mvs[i % len(mvs)])
        else:
            nb.push(mvs[0])
            nb.push(list(nb.legal_moves)[i % len(list(nb.legal_moves))])
        row, _ = empty_record(nb)
        row['policy'][0] = 1.0
        row['value'] = [0.3, 0.4, 0.3]
        row['value_weight'] = 1.0
        wa.add('train', row)
    wa.close()
    (anchor / 'manifest.json').write_text(json.dumps({
        'recommended_mixture': {'lichess_eval': 1.0},
        'recommended_max_epochs': {'lichess_eval': 100.0},
    }))

    shards_root = tmp_path / 'shards'
    round_dirs = []
    seen_pos = set()
    queue = [chess.Board()]
    distinct_boards = []
    while len(distinct_boards) < 80 and queue:
        nb = queue.pop(0)
        k = nb.board_fen() + (' w' if nb.turn else ' b')
        if k in seen_pos or nb.is_game_over():
            continue
        seen_pos.add(k)
        distinct_boards.append(nb)
        for mv in list(nb.legal_moves)[:4]:
            cb = nb.copy(stack=False)
            cb.push(mv)
            queue.append(cb)

    idx = 0
    for r in range(1, 4):
        rdir = shards_root / f'round_{r:03d}'
        wr = ShardWriter(rdir, shard_size=16)
        for _ in range(24):
            row, _ = empty_record(distinct_boards[idx])
            idx += 1
            row['policy'][0] = 1.0
            row['value'] = [0.25, 0.5, 0.25]
            row['value_weight'] = 1.0
            wr.add('train', row)
        row_v, _ = empty_record(distinct_boards[idx])
        idx += 1
        row_v['policy'][0] = 1.0
        row_v['value'] = [0.25, 0.5, 0.25]
        row_v['value_weight'] = 1.0
        wr.add('val', row_v)
        wr.close()
        round_dirs.append(rdir)

    ds = tmp_path / 'dataset'
    mix, max_ep = stage_training_dataset(
        ds,
        anchor,
        selfplay_weight=0.50,
        selfplay_max_epochs=2.0,
        window_round_dirs=round_dirs[-2:],
        train_steps=40,
        effective_batch=32,
        auto_cap_selfplay_weight=True,
        last_run_provenance={'written': 24},
    )
    sp_dir = ds / 'selfplay_joint'
    sp_train_files = sorted(sp_dir.glob('train-*.npy'))
    assert len(sp_train_files) == 4
    assert all(p.is_symlink() and 'round_001' not in str(p.resolve()) for p in sp_train_files)
    sp_manifest = json.loads((sp_dir / 'manifest.json').read_text())
    assert sp_manifest['active_rounds'] == ['round_002', 'round_003']
    assert sp_manifest['counts']['train'] == 48
    assert mix['selfplay_joint'] < 0.08

    mixture = MultiSourceMixture(ds, mix, max_epochs=max_ep, microbatch=8, effective_batch=32, seed=42, pin_memory=False)
    try:
        for _ in range(40):
            mixture.make_update()
        assert not mixture.pools['selfplay_joint'].exhausted
    finally:
        mixture.close()


def test_fp8_linear_compiled_backward_matches_bf16():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip('FP8 requires Ada/Hopper CUDA GPU (SM >= 8.9)')

    torch.manual_seed(0)
    ref = torch.nn.Linear(32, 48, bias=True, device='cuda', dtype=torch.bfloat16)
    fp8 = FP8Linear(torch.nn.Linear(32, 48, bias=True, device='cuda', dtype=torch.bfloat16))
    with torch.no_grad():
        fp8.weight.copy_(ref.weight)
        fp8.bias.copy_(ref.bias)

    x_ref = torch.randn(16, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    y_fp8 = fp8(x_fp8)
    assert torch.isfinite(y_fp8).all()
    assert torch.allclose(y_fp8, y_ref, atol=0.35, rtol=0.15)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_fp8.backward(g)
    for tensor in (x_fp8.grad, fp8.weight.grad, fp8.bias.grad):
        assert tensor is not None and torch.isfinite(tensor).all()
    assert torch.allclose(x_fp8.grad, x_ref.grad, atol=0.5, rtol=0.2)
    assert torch.allclose(fp8.weight.grad, ref.weight.grad, atol=0.5, rtol=0.2)
    assert torch.allclose(fp8.bias.grad, ref.bias.grad, atol=1e-2, rtol=1e-2)

    # Compiled regression check on the exact Transformer FFN shape (896 -> 2688, batch 64x64)
    for w_dtype in (torch.bfloat16, torch.float32):
        fp8_ff = FP8Linear(torch.nn.Linear(896, 2688, bias=True, device='cuda', dtype=w_dtype))
        compiled_ff = torch.compile(fp8_ff, fullgraph=False, dynamic=False)
        xc = torch.randn(64, 64, 896, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            yc = compiled_ff(xc)
            loss = yc.square().mean()
        loss.backward()
        for tensor in (yc, xc.grad, fp8_ff.weight.grad, fp8_ff.bias.grad):
            assert tensor is not None and torch.isfinite(tensor).all()


def test_loop_logger_flushes_each_line_live(tmp_path):
    from scripts.run_joint_loop import _LoopLogger

    log_path = tmp_path / 'loop.log'
    logger = _LoopLogger(log_path)
    child_code = (
        "from pathlib import Path\n"
        "import sys, time\n"
        f"p = Path({str(log_path)!r})\n"
        "print('LIVE_MARKER_12345', flush=True)\n"
        "deadline = time.monotonic() + 3.0\n"
        "while time.monotonic() < deadline:\n"
        "    if p.exists() and 'LIVE_MARKER_12345' in p.read_text(encoding='utf-8'):\n"
        "        sys.exit(0)\n"
        "    time.sleep(0.02)\n"
        "sys.exit(2)\n"
    )
    try:
        out = logger.run_cmd([sys.executable, '-c', child_code])
        assert 'LIVE_MARKER_12345' in out
    finally:
        logger.close()


def test_selfplay_dashboard_groups_sparse_katago_games_and_counts_raw(tmp_path):
    from scripts.selfplay_dashboard import _read_recent_selfplay_tail, build_selfplay_snapshot

    work = tmp_path / 'joint-run'
    (work / 'raw').mkdir(parents=True)
    sparse_records = [
        {
            'fen': chess.STARTING_FEN,
            'moves': ['e2e4'],
            'pos_fen': 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
            'policy': [['e7e5', 0.7], ['c7c5', 0.3]],
            'root_v': 0.02,
            'game_z': -1.0,
            'sims': 384,
            'mode': 'katago',
            'full': True,
        },
        {
            'fen': chess.STARTING_FEN,
            'moves': ['e2e4', 'e7e5', 'g1f3', 'b8c6'],
            'pos_fen': 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3',
            'policy': [['f1b5', 0.6], ['f1c4', 0.4]],
            'root_v': 0.05,
            'game_z': 1.0,
            'sims': 384,
            'mode': 'katago',
            'full': True,
        },
        {
            'fen': chess.STARTING_FEN,
            'moves': ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6'],
            'pos_fen': 'r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4',
            'policy': [['b5a4', 0.8], ['b5c6', 0.2]],
            'root_v': 0.08,
            'game_z': 1.0,
            'sims': 384,
            'mode': 'katago',
            'full': True,
        },
        {
            'fen': chess.STARTING_FEN,
            'moves': ['d2d4', 'd7d5'],
            'pos_fen': 'rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2',
            'policy': [['c2c4', 0.7], ['g1f3', 0.3]],
            'root_v': 0.01,
            'game_z': 0.0,
            'sims': 384,
            'mode': 'katago',
            'full': True,
        },
        {
            'fen': chess.STARTING_FEN,
            'moves': ['d2d4', 'd7d5', 'c2c4', 'e7e6'],
            'pos_fen': 'rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3',
            'policy': [['b1c3', 0.5], ['g1f3', 0.5]],
            'root_v': 0.02,
            'game_z': 0.0,
            'sims': 384,
            'mode': 'katago',
            'full': True,
        },
    ]
    raw_file = work / 'raw' / 'round_001.jsonl'
    raw_file.write_text('\n'.join(json.dumps(r) for r in sparse_records) + '\n', encoding='utf-8')
    (work / 'loop_state.json').write_text(json.dumps({
        'pid': os.getpid(),
        'total_rounds': 4,
        'current_round': 1,
        'current_stage': 'relabel',
        'config': {'mode': 'katago', 'games_per_round': 64, 'concurrency': 32, 'batch': 32},
        'rounds': {'1': {'selfplay_done': True, 'relabel_done': False, 'train_done': False, 'export_done': False}},
    }))
    (work / 'loop.log').write_text(
        '[2026-12-07 10:00:00] === Round 1/4: Stage 2 Hybrid BT4+SF Relabel ===\n'
        '[relabel_joint] written=3 dup=0 rate=65.0 pos/s sf_override=5.0% full_action=20.0%\n'
    )

    rt = _read_recent_selfplay_tail(work / 'raw')
    assert len(rt['recent_games']) == 2
    assert rt['recent_games'][0]['positions_recorded'] == 2
    assert rt['recent_games'][1]['positions_recorded'] == 3

    snap = build_selfplay_snapshot(work, include_gpu=False)
    assert snap['current_raw_lines'] == 5
    assert snap['parsed']['relabel_latest']['written'] == 3


def test_compute_val_score_equal_vs_mixture():
    from scripts.train_local import compute_val_score

    report = {
        'selfplay_joint': {'metrics': {'policy': 1.8, 'q': 3.0, 'value': 0.6}},
        'lichess_eval': {'metrics': {'policy': 1.8, 'q': 2.2, 'value': 0.3}},
        'syzygy_local': {'metrics': {'policy': 0.0, 'q': 0.8, 'value': 0.0}},
        'chessbench': {'metrics': {'policy': None, 'q': 1.5, 'value': None}},
    }
    expected_equal = (3.9 + 3.2 + 0.4) / 3.0
    assert compute_val_score(report, None, mode='equal') == pytest.approx(expected_equal)

    weights = {'selfplay_joint': 0.30, 'lichess_eval': 0.60, 'syzygy_local': 0.10, 'chessbench': 0.50}
    expected_mix = 0.30 * 3.9 + 0.60 * 3.2 + 0.10 * 0.4
    assert compute_val_score(report, weights, mode='mixture') == pytest.approx(expected_mix)

    zero_weights = {'selfplay_joint': 0.0, 'lichess_eval': 0.0, 'syzygy_local': 0.0, 'chessbench': 0.50}
    assert compute_val_score(report, zero_weights, mode='mixture') == pytest.approx(expected_equal)


def test_run_joint_loop_refined_finetune_defaults():
    from scripts.run_joint_loop import DEFAULT_GATE_OPENINGS, parse_args

    args = parse_args(['--work-dir', 'output/tmp'])
    assert args.val_score_mode == 'mixture'
    assert args.val_limit == 2048
    assert args.trunk_muon_lr == 2.5e-5
    assert args.qhead_muon_lr == 6.0e-5
    assert args.surgery_lr == 1.5e-5
    assert args.adam_lr == 1.0e-5
    assert args.decay_fraction == 0.40
    assert args.min_lr_ratio == 0.05
    assert args.ema_decay == 0.992
    assert args.gate_openings == DEFAULT_GATE_OPENINGS
