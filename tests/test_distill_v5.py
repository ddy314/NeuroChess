"""Tests for the v5-distill pipeline: policy-weighted Q-loss, vectorized BT4 distillation, and staging."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import pytest
import torch

from neurochess.dataset import DTYPE, FLAG_FULL_ACTION, ShardWriter, empty_record, joint_terms
from neurochess.lc0_teacher import encode_lc0_classic_112, lc0_move_index
from scripts.build_openings import decode_board_from_row
from scripts.distill_bt4_shards import (
    build_move_id_to_lc0_lut,
    encode_rows_to_lc0_planes,
    extract_row_bt4_policy,
    fuse_eval_policy_row,
    fuse_lc0_q_row,
)
from scripts.relabel_joint import build_joint_row
from scripts.run_distill_v5 import stage_distill_dataset
from scripts.train_local import compute_val_score


def test_joint_terms_policy_q_weighting_concentrates_gradient_and_handles_zero_policy():
    torch.manual_seed(0)
    B, M, BINS = 2, 6, 128
    moves = torch.full((B, M), -1, dtype=torch.long)
    moves[:, :4] = torch.arange(4)
    q = torch.zeros((B, M), dtype=torch.float32)
    q[0, :4] = torch.tensor([0.5, 0.2, -0.4, -0.8])
    q[1, :4] = torch.tensor([0.3, 0.1, -0.2, -0.5])
    qmask = torch.zeros((B, M), dtype=torch.bool)
    qmask[:, :4] = True

    policy = torch.zeros((B, M), dtype=torch.float32)
    policy[0, :4] = torch.tensor([0.90, 0.08, 0.01, 0.01])
    # Row 1 mimics chessbench (zero policy -> must fall back smoothly to uniform over qmask)

    value = torch.tensor([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]], dtype=torch.float32)

    def _make_out(req_grad: bool):
        logits = torch.zeros((B, M, BINS), requires_grad=req_grad)
        q_pred = torch.zeros((B, M), requires_grad=req_grad)
        scalar = torch.zeros((B, M), requires_grad=req_grad)
        legacy_q = torch.zeros((B, M), requires_grad=req_grad)
        rank = torch.zeros((B, M), requires_grad=req_grad)
        pol = torch.zeros((B, M), requires_grad=req_grad)
        val = torch.zeros((B, 3), requires_grad=req_grad)
        return dict(
            logits=logits, q=q_pred, scalar=scalar, legacy_q=legacy_q,
            rank=rank, policy=pol, value=val,
        )

    batch = dict(
        moves=moves,
        q=q,
        qmask=qmask,
        policy=policy,
        value=value,
        policy_set=torch.tensor([False, False]),
        full_action=torch.tensor([False, False]),
    )

    out_u = _make_out(req_grad=True)
    terms_u = joint_terms(out_u, batch, label_smoothing=0.0, q_weighting='uniform')
    out_u['scalar'].retain_grad()
    terms_u['q'].sum().backward()
    g_u = out_u['scalar'].grad.detach().clone()

    out_p = _make_out(req_grad=True)
    terms_p = joint_terms(out_p, batch, label_smoothing=0.0, q_weighting='policy')
    out_p['scalar'].retain_grad()
    terms_p['q'].sum().backward()
    g_p = out_p['scalar'].grad.detach().clone()

    # Identical unweighted q_mae for apples-to-apples validation tracking.
    torch.testing.assert_close(terms_p['q_mae'], terms_u['q_mae'])
    # Row 0: top-policy move 0 gets much larger weight than uniform, tail move 3 gets less.
    assert abs(float(g_p[0, 0])) > abs(float(g_u[0, 0])) * 1.5
    assert abs(float(g_p[0, 3])) < abs(float(g_u[0, 3])) * 0.6
    # Row 1 (zero policy): falls back cleanly to uniform weights -> identical gradient and finite.
    assert torch.isfinite(terms_p['q']).all()
    torch.testing.assert_close(g_p[1], g_u[1])

    with pytest.raises(ValueError):
        joint_terms(_make_out(False), batch, q_weighting='bad_mode')


def test_compute_val_score_ignore_puzzle_value_and_compat():
    report = {
        'lichess_eval': {'metrics': {'policy': 1.8, 'q': 2.2, 'value': 0.4}},
        'lichess_puzzles': {'metrics': {'policy': 1.4, 'q': 2.0, 'value': 0.9}},
    }
    weights = {'lichess_eval': 0.75, 'lichess_puzzles': 0.25}
    # Default backward-compatible scoring includes puzzle value (1.4 + 0.5*2.0 + 0.9 = 3.3).
    assert compute_val_score(report, weights, mode='mixture') == pytest.approx(0.75 * 3.3 + 0.25 * 3.3)

    # With ignore_value_sources=('lichess_puzzles',), puzzle value spike (0.9 vs 0.1) does not change score.
    s1 = compute_val_score(report, weights, mode='mixture', ignore_value_sources=('lichess_puzzles',))
    report_spike = {
        'lichess_eval': {'metrics': {'policy': 1.8, 'q': 2.2, 'value': 0.4}},
        'lichess_puzzles': {'metrics': {'policy': 1.4, 'q': 2.0, 'value': 2.5}},
    }
    s2 = compute_val_score(report_spike, weights, mode='mixture', ignore_value_sources=('lichess_puzzles',))
    assert s1 == pytest.approx(0.75 * 3.3 + 0.25 * (1.4 + 0.5 * 2.0))
    assert s1 == pytest.approx(s2)


def test_build_joint_row_pure_teacher_zero_selfplay_leakage():
    board = chess.Board()
    legal = list(board.legal_moves)
    n = len(legal)
    pol = np.zeros(n, dtype=np.float32)
    pol[0] = 0.7
    pol[1] = 0.3
    q_arr = np.zeros(n, dtype=np.float32)
    qm = np.zeros(n, dtype=bool)
    q_arr[0] = 0.20
    qm[0] = True
    lc0_res = dict(
        board=board,
        legal_moves=legal,
        policy=pol,
        wdl=np.array([0.40, 0.45, 0.15], dtype=np.float32),
        q=q_arr,
        qmask=qm,
    )
    sp_rec = dict(
        has_selfplay=True,
        sp_policy={legal[2].uci(): 0.9, legal[3].uci(): 0.1},
        sp_q={legal[2].uci(): (-0.95, 50), legal[0].uci(): (-0.80, 50)},
        root_v=-0.75,
        game_z=-1.0,
    )
    row, _ = build_joint_row(
        board,
        lc0_res,
        sp_rec=sp_rec,
        sf_override_pvs=None,
        lc0_policy_weight=1.0,
        lc0_value_weight=1.0,
        mcts_value_weight=0.0,
        game_z_weight=0.0,
        mcts_q_blend=0.0,
    )
    # Selfplay policy/value/game_z/Q must NOT leak into unmasked slots or teacher values.
    assert float(row['policy'][2]) == 0.0
    assert bool(row['qmask'][0]) is True and float(row['q'][0]) == pytest.approx(0.20, abs=1e-3)
    assert bool(row['qmask'][2]) is False and float(row['q'][2]) == 0.0
    np.testing.assert_allclose(row['value'], np.array([0.40, 0.45, 0.15], dtype=np.float32), atol=1e-5)


def test_vectorized_lc0_encoder_and_lut_bit_exact_with_teacher():
    lut = build_move_id_to_lc0_lut()
    edge_fens = [
        chess.STARTING_FEN,
        # White castling both sides + en passant
        'r3k2r/pppq1ppp/2np1n2/2b1pP2/2B1P3/2NP1N2/PPPQ2PP/R3K2R w KQkq e6 0 9',
        # Black castling both sides + en passant
        'r3k2r/pppq1ppp/2np1n2/2b1p3/2B1Pp2/2NP1N2/PPPQ2PP/R3K2R b KQkq e3 0 9',
        # White all 4 promotions
        '3qk3/4P3/8/8/8/8/8/4K3 w - - 0 40',
        # Black all 4 promotions
        '4k3/8/8/8/8/8/4p3/3QK3 b - - 0 40',
    ]

    rows_list = []
    for fen in edge_fens:
        b = chess.Board(fen)
        r, _ = empty_record(b)
        rows_list.append(r)

    # Also pull real rows from fresh-v3-colab if present on disk.
    for src in ('lichess_eval', 'lc0', 'lichess_puzzles'):
        shard = ROOT / 'data/fresh-v3-colab' / src / 'train-000000.npy'
        if shard.exists():
            arr = np.load(shard, mmap_mode='r')[:12]
            for i in range(len(arr)):
                rows_list.append(arr[i])

    batch_arr = np.asarray(rows_list, dtype=DTYPE)
    vec_planes = encode_rows_to_lc0_planes(batch_arr['tokens'], batch_arr['meta'])

    rng = np.random.default_rng(7)
    fake_pol_logits = rng.normal(size=1858).astype(np.float32)

    for i in range(len(batch_arr)):
        r = batch_arr[i]
        b = decode_board_from_row(r['tokens'], r['meta'])
        assert b is not None
        ref_planes = encode_lc0_classic_112([b])
        np.testing.assert_array_equal(vec_planes[i], ref_planes)

        n = int((r['moves'] >= 0).sum())
        vec_probs, got_n = extract_row_bt4_policy(r['tokens'], r['moves'], fake_pol_logits, lut, is_probabilities=False)
        assert got_n == n

        # Compare move-by-move against lc0_move_index using exact move decoding
        legal_ref = list(b.legal_moves)
        assert len(legal_ref) == n
        ref_scores = np.empty(n, dtype=np.float64)
        for slot, mv in enumerate(legal_ref):
            li = lc0_move_index(b, mv)
            ref_scores[slot] = float(fake_pol_logits[li]) if li is not None else -1e9
        mx = float(ref_scores.max())
        ex = np.exp(np.clip(ref_scores - mx, -80.0, 0.0))
        ref_probs = ex / ex.sum()
        np.testing.assert_allclose(vec_probs, ref_probs, rtol=1e-6, atol=1e-7)


def test_fuse_eval_policy_row_modes_and_guards():
    b = chess.Board()
    row, legal = empty_record(b)
    n = len(legal)
    row['policy'][:n] = np.float16(0.0)
    row['policy'][0] = np.float16(0.8)
    row['policy'][1] = np.float16(0.2)
    row['q'][:n] = np.float16(0.0)
    row['q'][0] = np.float16(0.30)
    row['q'][1] = np.float16(0.26)
    row['q'][2] = np.float16(-0.50)  # tactical blunder
    row['qmask'][:3] = True
    row['value'] = np.array([0.45, 0.40, 0.15], dtype=np.float32)  # sf_v = +0.30

    bt4_p = np.zeros(n, dtype=np.float64)
    bt4_p[1] = 0.90
    bt4_p[0] = 0.10
    bt4_wdl_agree = np.array([0.40, 0.45, 0.15], dtype=np.float64)  # bt_v = +0.25 (diff 0.05 <= 0.20)
    out_ag, agreed = fuse_eval_policy_row(row, bt4_p, bt4_wdl_agree)
    assert agreed is True
    # 0.70 * bt4_p[1] + 0.30 * orig_p[1] = 0.70*0.9 + 0.30*0.2 = 0.69
    assert float(out_ag['policy'][1]) == pytest.approx(0.69, abs=2e-3)
    # Stockfish Q and WDL must remain untouched.
    np.testing.assert_array_equal(out_ag['q'][:n], row['q'][:n])
    np.testing.assert_array_equal(out_ag['value'], row['value'])

    # Q-drop guard blocks BT4 blunder move 2 even if value agrees.
    bt4_p_blunder = np.zeros(n, dtype=np.float64)
    bt4_p_blunder[2] = 0.90
    bt4_p_blunder[0] = 0.10
    out_guard, agreed_guard = fuse_eval_policy_row(row, bt4_p_blunder, bt4_wdl_agree)
    assert agreed_guard is False
    # Disagreed -> low weight 0.15 -> move 0 remains dominant (0.15*0.1 + 0.85*0.8 = 0.695)
    assert float(out_guard['policy'][0]) == pytest.approx(0.695, abs=2e-3)

    # Puzzle mode: blend only if BT4 top-1 == SF top-1.
    out_puz_diff, ag_diff = fuse_eval_policy_row(row, bt4_p, bt4_wdl_agree, puzzle_mode=True)
    assert ag_diff is False
    assert float(out_puz_diff['policy'][0]) == pytest.approx(0.80, abs=2e-3)
    bt4_p_same = np.zeros(n, dtype=np.float64)
    bt4_p_same[0] = 0.90
    bt4_p_same[1] = 0.10
    out_puz_same, ag_same = fuse_eval_policy_row(row, bt4_p_same, bt4_wdl_agree, puzzle_mode=True)
    assert ag_same is True
    assert float(out_puz_same['policy'][0]) == pytest.approx(0.85, abs=2e-3)


def test_fuse_lc0_q_row_anchors_mcts_and_adds_top_k_q():
    b = chess.Board()
    row, legal = empty_record(b)
    n = len(legal)
    row['policy'][:n] = np.float16(0.0)
    row['policy'][0] = np.float16(0.6)
    row['policy'][1] = np.float16(0.4)
    row['q'][:n] = np.float16(0.0)
    row['q'][0] = np.float16(0.40)  # original MCTS Q
    row['qmask'][0] = True
    row['value'] = np.array([0.45, 0.40, 0.15], dtype=np.float32)  # orig_v = +0.30

    bt4_p = np.zeros(n, dtype=np.float64)
    bt4_p[0] = 0.5
    bt4_p[1] = 0.3
    bt4_p[2] = 0.2
    bt4_wdl = np.array([0.40, 0.45, 0.15], dtype=np.float64)  # bt_v = +0.25 -> agrees
    bt4_q = {0: 0.20, 1: 0.15, 2: -0.10}

    out, agreed = fuse_lc0_q_row(row, bt4_p, bt4_wdl, bt4_q)
    assert agreed is True
    # Slot 0 anchored: 0.70 * 0.40 + 0.30 * 0.20 = 0.34
    assert float(out['q'][0]) == pytest.approx(0.34, abs=2e-3)
    # Previously unmasked slots 1 & 2 get BT4 1-ply Q
    assert bool(out['qmask'][1]) is True and float(out['q'][1]) == pytest.approx(0.15, abs=2e-3)
    assert bool(out['qmask'][2]) is True and float(out['q'][2]) == pytest.approx(-0.10, abs=2e-3)
    assert (int(out['flags']) & FLAG_FULL_ACTION) == 0


def test_stage_distill_dataset_auto_caps_small_distilled_source(tmp_path: Path):
    anchor_dir = tmp_path / 'anchors'
    shards_dir = tmp_path / 'shards'
    dataset_dir = tmp_path / 'dataset'

    b = chess.Board()
    row, _ = empty_record(b)

    def _write_dummy(root: Path, count: int):
        w = ShardWriter(root, shard_size=1024)
        for _ in range(count):
            w.add('train', row.copy())
        w.close()

    _write_dummy(anchor_dir / 'lichess_eval', 200)
    _write_dummy(anchor_dir / 'lc0', 200)
    _write_dummy(shards_dir / 'distill_bt4_eval', 200)
    _write_dummy(shards_dir / 'distill_onpolicy', 20)  # tiny distilled source -> must be auto-capped!

    base_w = {
        'distill_bt4_eval': 0.30,
        'distill_onpolicy': 0.30,
        'lichess_eval': 0.20,
        'lc0': 0.20,
    }
    caps = {
        'distill_bt4_eval': 2.0,
        'distill_onpolicy': 2.0,  # budget = 20 * 2.0 = 40 rows
        'lichess_eval': 5.0,
        'lc0': 5.0,
    }
    mix, _ = stage_distill_dataset(
        dataset_dir=dataset_dir,
        anchor_data=anchor_dir,
        shards_root=shards_dir,
        train_steps=10,
        effective_batch=64,  # total_pres = 640 -> max safe weight for onpolicy ~ 40 / (640 * 1.02) ~ 0.061
        base_weights=base_w,
        max_epochs=caps,
    )
    assert sum(mix.values()) == pytest.approx(1.0, abs=1e-5)
    assert mix['distill_onpolicy'] < 0.07
    assert mix['distill_bt4_eval'] > 0.30
    assert (dataset_dir / 'manifest.json').exists()
