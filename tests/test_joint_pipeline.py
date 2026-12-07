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
    ShardWriter,
    empty_record,
    joint_terms,
    numpy_batch,
)
from neurochess.model import ModelConfig, NeuroChessModel, QHeadConfig, load_model
from neurochess.lc0_decode import LC0_MOVE_TO_IDX
from neurochess.lc0_teacher import board_history_from_uci, encode_lc0_classic_112, lc0_move_index
from scripts.relabel_joint import build_joint_row, load_exclude_keys, wdl_from_scalar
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

    # Mock Lc0 output with full Q coverage -> expect FLAG_FULL_ACTION
    lc0_res_full = dict(
        board=b,
        legal_moves=legal,
        policy=np.full(len(legal), 1.0 / len(legal), dtype=np.float32),
        wdl=np.array([0.8, 0.15, 0.05], dtype=np.float32),
        q=np.linspace(0.5, -0.2, len(legal), dtype=np.float32),
        qmask=np.ones(len(legal), dtype=bool),
    )
    sp_rec = dict(
        has_selfplay=True,
        sp_policy={legal[0].uci(): 0.9, legal[1].uci(): 0.1},
        sp_q={legal[0].uci(): (0.9, 20), legal[1].uci(): (0.1, 1)},  # visits=1 ignored
        root_v=0.85,
        game_z=1.0,
    )
    sf_override = [
        (legal[2].uci(), 300.0, 0.95, np.array([0.97, 0.03, 0.0], dtype=np.float32)),
        (legal[0].uci(), 50.0, 0.25, np.array([0.45, 0.35, 0.20], dtype=np.float32)),
    ]
    row, st = build_joint_row(b, lc0_res_full, sp_rec=sp_rec, sf_override_pvs=sf_override)
    assert row.dtype == DTYPE
    assert st['full_action'] is True and st['overridden'] is True
    assert (int(row['flags']) & FLAG_FULL_ACTION) != 0
    n = len(legal)
    assert abs(float(row['policy'][:n].sum()) - 1.0) < 1e-2
    assert abs(float(row['value'].sum()) - 1.0) < 1e-5
    assert bool(row['qmask'][:n].all())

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
