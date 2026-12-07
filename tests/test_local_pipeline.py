from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import torch

from neurochess.dataset import DTYPE, EpochSourcePool, ShardWriter, empty_record, joint_terms, numpy_batch
from neurochess.encoding import encode_inputs, position_key, split_for_key
from neurochess.lc0_decode import LC0_MOVE_TO_IDX, V6_RECORD_SIZE, decode_v6_record, encode_v6_record
from neurochess.model import ModelConfig, NeuroChessModel, QHeadConfig, load_model
from neurochess.muon import make_local_optimizers
from neurochess.surgery import apply_surgery
from scripts.duel import is_match_over, match_result
from scripts.local_dashboard import build_snapshot, parse_nvidia_smi_line, start_dashboard_server
from scripts.prepare_local_data import GlobalKeyRegistry, SYZYGY_MATERIALS
from scripts.train_local import apply_dropout_override


def _tiny_base():
    torch.manual_seed(0)
    return NeuroChessModel(
        ModelConfig(width=32, layers=3, heads=4, head_width=16, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()


def test_zero_init_smolgen_and_rel_bias_exact_identity_and_step1_grad(tmp_path):
    base = _tiny_base()
    upgraded, report = apply_surgery(
        base,
        ffn_width=None,
        add_rel_bias=True,
        smolgen_channels=8,
        drop_layers=None,
        device='cpu',
    )
    assert report['heldout_calibration_fidelity']['policy_kl'] < 1e-6
    assert report['heldout_calibration_fidelity']['top1_agree'] == 1.0
    assert report['heldout_calibration_fidelity']['value_mae'] < 1e-6
    assert report['heldout_calibration_fidelity']['q_mae'] < 1e-6

    # Save & strict reload via neurochess.model.load_model
    ckpt_path = tmp_path / 'upgraded.pt'
    torch.save(upgraded.checkpoint(), ckpt_path)
    reloaded = load_model(ckpt_path, 'cpu')

    row = encode_inputs(chess.Board())
    batch = [torch.as_tensor(np.stack([x, x])) for x in row[:3]]
    with torch.inference_mode():
        for a, b in zip(base(*batch), reloaded(*batch)):
            assert torch.allclose(a, b, atol=1e-6)

    # Confirm newly grafted modules receive non-zero gradients on Step 1 (fc2/rel_bias) and Step 2 (smolgen_weight)
    upgraded.train()
    opt = torch.optim.SGD(upgraded.parameters(), lr=0.1)
    opt.zero_grad()
    out = upgraded.forward_train(*batch)
    loss = out['policy'].sum() + out['value'].sum() + out['logits'].sum()
    loss.backward()
    assert upgraded.blocks[0].rel_bias.grad is not None
    assert upgraded.blocks[0].rel_bias.grad.abs().max().item() > 0
    assert upgraded.blocks[0].smolgen.fc2.weight.grad.abs().max().item() > 0
    opt.step()
    opt.zero_grad()
    out2 = upgraded.forward_train(*batch)
    (out2['policy'].sum() + out2['value'].sum() + out2['logits'].sum()).backward()
    assert upgraded.smolgen_weight.grad.abs().max().item() > 0


def test_surgery_prune_and_drop_layer_roundtrip(tmp_path):
    base = _tiny_base()
    upgraded, report = apply_surgery(
        base,
        ffn_width=96,
        add_rel_bias=True,
        smolgen_channels=4,
        drop_layers=[1],
        dropout=0.05,
        device='cpu',
    )
    assert len(upgraded.blocks) == 2
    assert report['dropped_layers'] == [1]
    assert all(b.ff[0].out_features == 96 for b in upgraded.blocks)
    ckpt = tmp_path / 'pruned_dropped.pt'
    torch.save(upgraded.checkpoint(), ckpt)
    reloaded = load_model(ckpt, 'cpu')
    muon, adam, counts = make_local_optimizers(reloaded, fused_adam=False)
    assert muon is not None and adam is not None
    assert counts['muon_surgery'] > 0 and counts['adam_surgery_decay'] > 0


def test_released_checkpoint_strict_load_unchanged():
    model_path = Path('models/neurochess-13750.pt')
    if not model_path.exists():
        return
    m = load_model(model_path, 'cpu')
    assert len(m.blocks) == 16 and m.config.width == 896


def test_lc0_v6_decode_white_black_and_promotions():
    # 1. White to move starting position
    b_w = chess.Board()
    probs = np.zeros(1858, dtype=np.float32)
    e2e4_idx = LC0_MOVE_TO_IDX['e2e4']
    d2d4_idx = LC0_MOVE_TO_IDX['d2d4']
    probs[e2e4_idx] = 0.75
    probs[d2d4_idx] = 0.25
    planes = [0] * 104
    planes[0] = 0x000000000000FF00  # us P
    planes[1] = 0x0000000000000042  # us N
    planes[2] = 0x0000000000000024  # us B
    planes[3] = 0x0000000000000081  # us R
    planes[4] = 0x0000000000000010  # us Q
    planes[5] = 0x0000000000000008  # us K
    planes[6] = 0x00FF000000000000  # them P
    planes[7] = 0x4200000000000000  # them N
    planes[8] = 0x2400000000000000  # them B
    planes[9] = 0x8100000000000000  # them R
    planes[10] = 0x1000000000000000  # them Q
    planes[11] = 0x0800000000000000  # them K
    rec = encode_v6_record(
        6, 1, probs, tuple(planes),
        (1, 1, 1, 1, 0, 0, 0, 0),
        best_q=0.12, best_d=0.60, played_q=0.08,
        visits=400, played_idx=d2d4_idx, best_idx=e2e4_idx,
    )
    assert len(rec) == V6_RECORD_SIZE
    row = decode_v6_record(rec, min_visits=100)
    assert row is not None
    assert row['key'].tobytes() == position_key(b_w)
    assert int(row['qmask'].sum()) == 2
    assert abs(float(row['policy'].sum()) - 1.0) < 1e-2

    # 2. Black to move with underpromotion + queen promotion (black pawn on a2 -> a1q/a1n)
    b_b = chess.Board('4k3/8/8/8/8/8/p7/4K3 b - - 0 1')
    probs_b = np.zeros(1858, dtype=np.float32)
    q_idx = LC0_MOVE_TO_IDX['a7a8q']
    n_idx = LC0_MOVE_TO_IDX['a7a8']  # knight underpromotion in Lc0 uses 4-char slot!
    probs_b[q_idx] = 0.8
    probs_b[n_idx] = 0.2
    planes_b = [0] * 104
    planes_b[0] = 0x0080000000000000  # black pawn on a2 -> mirrored rank 7 bit 7 (0x80)
    planes_b[5] = 0x0000000000000008  # black king on e8 -> mirrored e1 (bit 3 = 0x08)
    planes_b[11] = 0x0800000000000000  # white king on e1 -> mirrored e8
    rec_b = encode_v6_record(
        6, 1, probs_b, tuple(planes_b),
        (0, 0, 0, 0, 1, 0, 0, 0),
        best_q=0.95, best_d=0.04, played_q=0.50,
        visits=300, played_idx=n_idx, best_idx=q_idx,
    )
    row_b = decode_v6_record(rec_b, min_visits=100)
    assert row_b is not None
    assert row_b['key'].tobytes() == position_key(b_b)
    assert int(row_b['qmask'].sum()) == 2


def test_global_dedup_and_no_replacement_epoch_pool(tmp_path):
    writer = ShardWriter(tmp_path / 'src_a', shard_size=8)
    b = chess.Board()
    keys = []
    for i in range(25):
        b.push(list(b.legal_moves)[0])
        if b.is_game_over():
            break
        row, legal = empty_record(b)
        row['policy'][0] = 1.0
        row['q'][0] = 0.1
        row['qmask'][0] = True
        row['value'] = [0.4, 0.3, 0.3]
        row['value_weight'] = 1.0
        writer.add('train', row)
        keys.append(row['key'].tobytes())
    writer.close()

    # GlobalKeyRegistry resumes keys from shards and rejects duplicates
    reg = GlobalKeyRegistry(tmp_path)
    assert reg.resumed_keys == len(set(keys))
    for k in keys:
        assert not reg.try_add(k)
    # Deterministic split never flips
    assert len({split_for_key(keys[0]) for _ in range(5)}) == 1

    # EpochSourcePool visits every row without replacement before wrapping epoch
    pool = EpochSourcePool(tmp_path / 'src_a', seed=7, max_epochs=1.5)
    drawn1 = pool.sample(pool.total)
    assert len({r['key'].tobytes() for r in drawn1}) == len(set(keys))
    assert abs(pool.epoch_progress - 1.0) < 1e-6
    assert not pool.exhausted
    pool.sample(pool.total)
    assert pool.exhausted

    # Joint loss with legal-move label smoothing stays finite
    model = _tiny_base()
    np_b = numpy_batch(drawn1[:4])
    batch = {k: torch.as_tensor(np.ascontiguousarray(v)) for k, v in np_b.items()}
    out = model.forward_train(batch['tokens'], batch['meta'], batch['moves'])
    terms = joint_terms(out, batch, label_smoothing=0.05)
    assert torch.isfinite(terms['policy']).all() and torch.isfinite(terms['q']).all() and torch.isfinite(terms['value']).all()


def test_syzygy_materials_piece_counts():
    for pieces, materials in SYZYGY_MATERIALS.items():
        assert materials, f'No materials for {pieces} pieces'
        for m in materials:
            white, black = m.split('v')
            assert 'K' in white and 'K' in black
            assert len(white) + len(black) == pieces, f'{m} does not match {pieces} pieces'


def test_dashboard_telemetry_snapshot_and_http_server(tmp_path):
    import json
    import os
    import urllib.request

    # 1. nvidia-smi CSV parser handles float temp & [N/A] power limit
    parsed = parse_nvidia_smi_line('NVIDIA GeForce RTX 4060 Laptop GPU, 0, 29, 8188, 41.28, 3.14, [N/A], 210')
    assert parsed is not None
    assert parsed['name'] == 'NVIDIA GeForce RTX 4060 Laptop GPU'
    assert parsed['mem_used_mib'] == 29.0 and parsed['mem_total_mib'] == 8188.0
    assert abs(parsed['temp_c'] - 41.28) < 1e-6
    assert abs(parsed['power_w'] - 3.14) < 1e-6
    assert parsed['power_limit_w'] is None
    assert parsed['clock_mhz'] == 210.0
    assert parse_nvidia_smi_line('malformed,line') is None

    # 2. Synthetic run directory snapshot (including malformed trailing jsonl line tolerance)
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    (run_dir / 'status.json').write_text(json.dumps(dict(
        phase='training',
        pid=os.getpid(),
        step=2,
        target_steps=10,
        presentations=256,
        effective_batch=128,
        microbatch=64,
        precision='fp8',
        fp8_layers=64,
        compiled=True,
        pos_per_sec=195.0,
        eta_seconds=5.2,
        best_val_score=2.95,
        best_ema_score=2.91,
        updated_at=1000.0,
    )))
    (run_dir / 'run.json').write_text(json.dumps(dict(
        gpu='NVIDIA GeForce RTX 4060 Laptop GPU',
        precision='fp8',
        fp8_layers=64,
        microbatch=64,
        effective_batch=128,
        steps=10,
        params_total=155549959,
        sources={'lc0': {'rows': 1000, 'weight': 0.5, 'max_epochs': 2.0}},
    )))
    (run_dir / 'surgery-report.json').write_text(json.dumps(dict(
        params_before=155691271,
        params_after=155549959,
        dropped_layers=[],
        new_config={'ffn_width': 2688, 'smolgen_channels': 32, 'use_rel_bias': True, 'dropout': 0.03},
        heldout_calibration_fidelity={'policy_kl': 0.012, 'top1_agree': 0.91, 'value_mae': 0.02, 'q_mae': 0.019},
    )))
    (run_dir / 'metrics.jsonl').write_text(
        json.dumps(dict(step=1, presentations=128, pos_per_sec=20.0, step_seconds=6.4, data_wait_seconds=0.0,
                        lr_multiplier=0.1, grad_norm=2.5, total=3.0, losses={'policy': 1.8, 'q': 0.8, 'value': 0.8},
                        epochs={'lc0': 0.1}, peak_vram_gib=3.5)) + '\n'
        + json.dumps(dict(step=2, presentations=256, pos_per_sec=195.0, step_seconds=0.65, data_wait_seconds=0.0,
                          lr_multiplier=0.2, grad_norm=2.1, total=2.8, losses={'policy': 1.7, 'q': 0.7, 'value': 0.75},
                          epochs={'lc0': 0.2}, peak_vram_gib=4.18)) + '\n'
        + '{"step": 3, "partial_truncated": '  # truncated trailing line must be ignored cleanly
    )
    (run_dir / 'validation.jsonl').write_text(json.dumps(dict(
        step=0, score=3.05, ema_score=3.04, sources={'lc0': {'rows': 10, 'metrics': {'policy': 1.9, 'q': 0.7, 'value': 0.8, 'q_mae': 0.1, 'policy_top1': 0.5, 'value_mae': 0.2, 'q_regret': 0.05}}},
    )) + '\n')
    (run_dir / 'best.pt').write_bytes(b'1234')
    (run_dir / 'last.pt').write_bytes(b'123456')
    (run_dir / 'train.log').write_text('line1\nline2\nline3\n')

    snap = build_snapshot(run_dir, include_gpu=False)
    assert snap['pid_alive'] is True
    assert snap['metrics_count'] == 2
    assert len(snap['metrics']) == 2
    assert snap['checkpoints']['best.pt']['exists'] and snap['checkpoints']['best.pt']['bytes'] == 4
    assert snap['checkpoints']['best-ema.pt']['exists'] is False
    assert snap['log_tail'] == ['line1', 'line2', 'line3']

    # 3. Live HTTP server endpoints + port fallback collision check
    srv1, _t1, p1 = start_dashboard_server(run_dir, host='127.0.0.1', port=18950, max_port_tries=10)
    srv2, _t2, p2 = start_dashboard_server(run_dir, host='127.0.0.1', port=p1, max_port_tries=10)
    try:
        assert p2 > p1
        with urllib.request.urlopen(f'http://127.0.0.1:{p1}/api/health', timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read().decode())['ok'] is True
        with urllib.request.urlopen(f'http://127.0.0.1:{p1}/api/snapshot', timeout=5) as r:
            assert r.status == 200
            body = json.loads(r.read().decode())
            assert body['status']['phase'] == 'training'
            assert body['metrics_count'] == 2
        with urllib.request.urlopen(f'http://127.0.0.1:{p1}/', timeout=5) as r:
            assert r.status == 200
            html = r.read().decode('utf-8')
            assert 'NeuroChess' in html and '/api/snapshot' in html
    finally:
        srv2.shutdown()
        srv2.server_close()
        srv1.shutdown()
        srv1.server_close()


def test_dropout_override_disables_checkpoint_dropout(tmp_path):
    model = NeuroChessModel(
        ModelConfig(width=32, layers=2, heads=4, head_width=16, history_free=True, dropout=0.03),
        QHeadConfig(width=16, bins=16),
    ).eval()
    assert all(blk.drop is not None and abs(blk.drop.p - 0.03) < 1e-6 for blk in model.blocks)
    ckpt = tmp_path / 'drop003.pt'
    torch.save(model.checkpoint(), ckpt)

    reloaded = load_model(ckpt, 'cpu')
    apply_dropout_override(reloaded, None)
    assert abs(reloaded.config.dropout - 0.03) < 1e-6
    assert all(blk.drop is not None for blk in reloaded.blocks)

    apply_dropout_override(reloaded, 0.0)
    assert reloaded.config.dropout == 0.0
    assert all(blk.drop is None for blk in reloaded.blocks)

    apply_dropout_override(reloaded, 0.05)
    assert abs(reloaded.config.dropout - 0.05) < 1e-6
    assert all(blk.drop is not None and abs(blk.drop.p - 0.05) < 1e-6 for blk in reloaded.blocks)


def test_epoch_pool_single_fd_and_exact_resume(tmp_path):
    writer = ShardWriter(tmp_path / 'src_b', shard_size=2)
    seen_keys = set()
    queue = [chess.Board()]
    while len(seen_keys) < 24 and queue:
        b = queue.pop(0)
        k = position_key(b)
        if k not in seen_keys and not b.is_game_over():
            seen_keys.add(k)
            row, _ = empty_record(b)
            row['policy'][0] = 1.0
            row['q'][0] = 0.25
            row['qmask'][0] = True
            row['value'] = [0.5, 0.3, 0.2]
            row['value_weight'] = 1.0
            writer.add('train', row)
            for mv in list(b.legal_moves)[:4]:
                nb = b.copy(stack=False)
                nb.push(mv)
                queue.append(nb)
    writer.close()
    assert len(seen_keys) == 24
    assert len(list((tmp_path / 'src_b').glob('train-*.npy'))) == 12

    pool = EpochSourcePool(tmp_path / 'src_b', seed=123, max_epochs=2.0)
    first_pass = pool.sample(24)
    assert len({r['key'].tobytes() for r in first_pass}) == 24
    assert abs(pool.epoch_progress - 1.0) < 1e-6

    # Mid-epoch exact resume check across shard boundaries
    _ = pool.sample(5)
    saved = pool.state()
    tail_a = [r['key'].tobytes() for r in pool.sample(19)]
    pool.close()
    assert pool._cur_array is None and pool._cur_shard_idx is None

    pool_resumed = EpochSourcePool(tmp_path / 'src_b', seed=999, max_epochs=2.0)
    pool_resumed.restore(saved)
    tail_b = [r['key'].tobytes() for r in pool_resumed.sample(19)]
    assert tail_a == tail_b
    pool_resumed.close()


def test_duel_match_adjudication_rules():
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
    assert board.can_claim_threefold_repetition() and not board.is_repetition(3)
    assert is_match_over(board) is False
    assert match_result(board) == '1/2-1/2'

    board.push_uci('f6f8')
    assert board.is_repetition(3)
    assert is_match_over(board) is True
    assert match_result(board) == '1/2-1/2'

    mate_board = chess.Board('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1')
    mate_board.push_uci('d1d8')
    assert is_match_over(mate_board) is True
    assert match_result(mate_board) == '1-0'
