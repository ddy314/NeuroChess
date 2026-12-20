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

from neurochess import (
    LoopedModelConfig,
    LoopedNeuroChessModel,
    ModelConfig,
    NeuroChessModel,
    QHeadConfig,
    V4_PRESETS,
    get_v4_preset,
    load_model,
)
from neurochess.dataset import DTYPE, ShardWriter, empty_record
from neurochess.distill import (
    HiddenProjectors,
    TeacherExtractor,
    anneal_weight,
    stage_hidden_loss,
    teacher_output_distill_terms,
)
from neurochess.encoding import encode_inputs
from neurochess.fp8_linear import FP8Linear, convert_blocks_to_fp8
from neurochess.looped_init import init_looped_from_teacher
from neurochess.muon import make_local_optimizers, partition_parameters
from scripts.train_v4 import main as train_v4_main, wsd_lr_multiplier_v4


def _batch_from_fens(fens: list[str], device: str = 'cpu'):
    rows = [encode_inputs(chess.Board(f)) for f in fens]
    return tuple(torch.as_tensor(np.stack([r[i] for r in rows]), device=device) for i in range(3))


def test_v4_presets_param_counts_and_forward_masking():
    fens = [
        chess.STARTING_FEN,
        'r3k2r/pppq1ppp/2np1n2/2b1pP2/2B1P3/2NP1N2/PPPQ2PP/R3K2R w KQkq e6 0 9',
    ]
    batch = _batch_from_fens(fens)
    n0 = chess.Board(fens[0]).legal_moves.count()

    counts = {}
    for name in ('large_looped', 'medium', 'small', 'tiny'):
        cfg, q_cfg = get_v4_preset(name)
        m = LoopedNeuroChessModel(cfg, q_cfg).eval()
        counts[name] = m.param_summary()['total_params']
        with torch.inference_mode():
            pol, q, wdl = m(*batch)
        assert pol.shape == q.shape == (2, 256)
        assert wdl.shape == (2, 3)
        assert (pol[0, n0:] <= -1e8).all()
        assert (q[0, n0:] == 0).all()
        assert torch.isfinite(pol).all() and torch.isfinite(q).all() and torch.isfinite(wdl).all()

    assert counts['large_looped'] > counts['medium'] > counts['small'] > counts['tiny']
    assert 20_000_000 < counts['medium'] < 35_000_000
    assert 5_000_000 < counts['small'] < 15_000_000
    assert 1_500_000 < counts['tiny'] < 5_000_000


@pytest.mark.parametrize('ffn_type', ['gelu', 'swiglu'])
@pytest.mark.parametrize('extra_mode', ['last_lora', 'shared_only'])
@pytest.mark.parametrize("scale_start", [0, 2])
def test_unroll_for_export_exact_equivalence_and_variants(ffn_type, extra_mode, scale_start):
    torch.manual_seed(7)
    cfg = LoopedModelConfig(
        preset='custom',
        width=32,
        heads=4,
        ffn_width=64,
        ffn_type=ffn_type,
        prelude_layers=1,
        core_layers=2,
        coda_layers=1,
        default_loops=3,
        max_lora_loops=3,
        lora_rank=8,
        lora_alpha=8.0,
        smolgen_channels=8,
        smolgen_hidden=16,
        smolgen_factors=16,
        inject_mode='gated_add',
        use_loop_emb=True,
        qk_norm=(ffn_type == 'swiglu'),
        extra_loop_mode=extra_mode,
        extra_res_scale_start=scale_start,
        head_width=16,
    )
    model = LoopedNeuroChessModel(cfg, QHeadConfig(width=16, bins=16)).eval()
    # Non-zero gates/embeddings/lora_B so every branch is exercised
    with torch.no_grad():
        model.inject_gate.normal_(0.0, 0.2)
        model.loop_emb.normal_(0.0, 0.1)
        for blk in model.core:
            blk.qkv.lora_B.normal_(0.0, 0.05)
            blk.out.lora_B.normal_(0.0, 0.05)

    batch = _batch_from_fens([
        chess.STARTING_FEN,
        '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1',
    ])
    for k in (1, 2, 3, 5):
        unrolled = model.unroll_for_export(num_loops=k)
        with torch.inference_mode():
            ref = model(*batch, num_loops=k)
            got = unrolled(*batch)
        for a, b in zip(ref, got):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_adaptive_evaluation_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    cfg = LoopedModelConfig(
        preset='custom', width=32, heads=4, ffn_width=64,
        prelude_layers=1, core_layers=2, coda_layers=1,
        default_loops=3, max_lora_loops=3, lora_rank=8,
        smolgen_channels=8, smolgen_hidden=16, smolgen_factors=16,
        head_width=16,
    )
    model = LoopedNeuroChessModel(cfg, QHeadConfig(width=16, bins=16)).eval()
    batch = _batch_from_fens([chess.STARTING_FEN, '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'])

    pol, q, wdl, loops_used = model.evaluate_adaptive(*batch, min_loops=1, max_loops=5, kl_threshold=10.0)
    assert pol.shape == q.shape == (2, 256)
    assert wdl.shape == (2, 3)
    assert loops_used.shape == (2,)
    assert (loops_used >= 2).all() and (loops_used <= 5).all()

    ckpt_path = tmp_path / 'v4.pt'
    ckpt = model.checkpoint()
    ckpt['ema'] = {k: v.clone() for k, v in model.named_parameters()}
    torch.save(ckpt, ckpt_path)
    loaded = load_model(ckpt_path, 'cpu', use_ema=True)
    assert isinstance(loaded, LoopedNeuroChessModel)
    with torch.inference_mode():
        for a, b in zip(model(*batch), loaded(*batch)):
            assert torch.equal(a, b)


def test_relaxed_recursive_svd_init_and_pca_compression():
    torch.manual_seed(11)
    teacher = NeuroChessModel(
        ModelConfig(width=32, layers=6, heads=4, head_width=16, ffn_width=64,
                    use_rel_bias=True, smolgen_channels=8, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()

    # 1. Exact full-rank SVD recovery when core blocks have matching biases (e.g. attention+norm differences)
    teacher_eq_bias = NeuroChessModel(
        ModelConfig(width=32, layers=6, heads=4, head_width=16, ffn_width=64,
                    use_rel_bias=True, smolgen_channels=8, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()
    with torch.no_grad():
        for idx in (1, 2, 3, 4):
            teacher_eq_bias.blocks[idx].ff[0].bias.copy_(teacher_eq_bias.blocks[1].ff[0].bias)
            teacher_eq_bias.blocks[idx].ff[2].bias.copy_(teacher_eq_bias.blocks[1].ff[2].bias)
            teacher_eq_bias.blocks[idx].smolgen.load_state_dict(teacher_eq_bias.blocks[1].smolgen.state_dict())

    cfg_full = LoopedModelConfig(
        preset='custom', width=32, heads=4, ffn_width=64,
        prelude_layers=1, core_layers=1, coda_layers=1,
        default_loops=4, max_lora_loops=4, lora_rank=64, lora_alpha=64.0,
        smolgen_channels=8, smolgen_hidden=256, smolgen_factors=256, head_width=16,
    )
    student_full, rep_full, basis_full = init_looped_from_teacher(
        teacher_eq_bias, cfg_full, QHeadConfig(width=16, bins=16), device='cpu', calibration_limit=32
    )
    assert rep_full['mean_svd_reconstruction_error'] < 1e-5
    assert rep_full['heldout_calibration_fidelity']['policy_kl'] < 1e-5
    assert torch.allclose(basis_full, torch.eye(32), atol=1e-5)

    # 2. Monotonic fidelity improvement as LoRA rank increases on arbitrary teacher
    kls = []
    for r in (0, 8, 32):
        cfg_r = LoopedModelConfig(
            preset='custom', width=32, heads=4, ffn_width=64,
            prelude_layers=1, core_layers=1, coda_layers=1,
            default_loops=4, max_lora_loops=4, lora_rank=r, lora_alpha=max(1.0, float(r)),
            smolgen_channels=8, smolgen_hidden=256, smolgen_factors=256, head_width=16,
        )
        _, rep_r, _ = init_looped_from_teacher(
            teacher, cfg_r, QHeadConfig(width=16, bins=16), device='cpu', calibration_limit=32
        )
        kls.append(rep_r['heldout_calibration_fidelity']['policy_kl'])
    assert kls[2] <= kls[1] <= kls[0]

    # 3. Width-compressed PCA + SVD init + Step-1 gradient check on gates and smolgen.fc2
    cfg_small = LoopedModelConfig(
        preset='custom', width=16, heads=2, ffn_width=32,
        prelude_layers=1, core_layers=1, coda_layers=1,
        default_loops=4, max_lora_loops=4, lora_rank=8, lora_alpha=8.0,
        smolgen_channels=4, smolgen_hidden=16, smolgen_factors=16, head_width=8,
    )
    student_sm, rep_sm, basis_sm = init_looped_from_teacher(
        teacher, cfg_small, QHeadConfig(width=8, bins=16), device='cpu', calibration_limit=32
    )
    assert basis_sm.shape == (32, 16)
    torch.testing.assert_close(basis_sm.T @ basis_sm, torch.eye(16), atol=1e-4, rtol=1e-4)
    assert 0.0 < rep_sm['pca_explained_variance'] <= 1.0 + 1e-5

    student_sm.train()
    batch = _batch_from_fens([chess.STARTING_FEN, '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'])
    out = student_sm.forward_train(*batch)
    (out['policy'].sum() + out['value'].sum() + out['logits'].sum()).backward()
    assert student_sm.inject_gate.grad is not None and student_sm.inject_gate.grad.abs().max() > 0
    assert student_sm.loop_emb.grad is not None and student_sm.loop_emb.grad.abs().max() > 0
    assert student_sm.core[0].smolgen.fc2.weight.grad.abs().max() > 0


def test_muon_partitioning_and_distillation_losses():
    torch.manual_seed(3)
    teacher = NeuroChessModel(
        ModelConfig(width=32, layers=6, heads=4, head_width=16, ffn_width=64, smolgen_channels=8, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()
    cfg = LoopedModelConfig(
        preset='custom', width=16, heads=2, ffn_width=32,
        prelude_layers=1, core_layers=1, coda_layers=1,
        default_loops=4, max_lora_loops=4, lora_rank=8, lora_alpha=8.0,
        smolgen_channels=4, smolgen_hidden=16, smolgen_factors=16, head_width=8,
    )
    student, _, basis = init_looped_from_teacher(
        teacher, cfg, QHeadConfig(width=8, bins=16), device='cpu', calibration_limit=16
    )
    projectors = HiddenProjectors(32, 16, num_stages=4, include_final=True, init_pca_basis=basis)
    parts = partition_parameters(student, extra_modules=[projectors])

    muon_names = {n for k in ('muon_trunk', 'muon_qhead', 'muon_surgery') for n, _ in parts[k]}
    lora_names = {n for k in ('adam_lora_decay', 'adam_lora_nodecay') for n, _ in parts[k]}
    assert any('core.0.qkv.base.weight' == n for n in muon_names)
    assert not any('.lora_A' in n or '.lora_B' in n or 'inject_' in n or 'loop_emb' in n or 'smolgen.fc2' in n for n in muon_names)
    assert any('.lora_A' in n for n in lora_names)
    assert any('.lora_B' in n for n in lora_names)
    assert 'inject_gate' in lora_names and 'loop_emb' in lora_names
    assert any(n.startswith('extra.0.') for n in lora_names)

    muon, adam, _ = make_local_optimizers(student, fused_adam=False, extra_modules=[projectors])
    assert muon is not None and adam is not None

    extractor = TeacherExtractor(teacher, stage_layers=[1, 2, 3, 4], coda_layer=5)
    batch = _batch_from_fens([chess.STARTING_FEN, '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'])
    t_out = extractor.extract(*batch)
    s_out = student.forward_train(*batch, return_loop_states=True)
    h_loss = stage_hidden_loss(
        s_out['loop_states'],
        t_out['stage_hiddens'],
        projectors,
        student_final_hidden=s_out['final_hidden'],
        teacher_final_hidden=t_out['final_hidden'],
    )
    d_terms = teacher_output_distill_terms(s_out, t_out, batch[2] >= 0)
    tot = h_loss + d_terms['policy_kl'].mean() + d_terms['value_kl'].mean() + d_terms['q_distill'].mean()
    tot.backward()
    assert torch.isfinite(tot)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in projectors.parameters())

    assert anneal_weight(1.0, 0, 100, 0.5) == 1.0
    assert anneal_weight(1.0, 50, 100, 0.5) == 0.0
    assert wsd_lr_multiplier_v4(0, 100, 10, 0.2, 0.01, 'cosine') == pytest.approx(0.1)
    assert wsd_lr_multiplier_v4(99, 100, 10, 0.2, 0.01, 'cosine') < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for FP8/train_v4 smoke test')
def test_fp8_conversion_and_train_v4_dual_track_smoke(tmp_path):
    # Verify convert_blocks_to_fp8 preserves LoRA in high precision while converting base linear
    cfg = LoopedModelConfig(
        preset='custom', width=32, heads=4, ffn_width=64,
        prelude_layers=1, core_layers=1, coda_layers=1,
        default_loops=2, max_lora_loops=3, lora_rank=16, lora_alpha=16.0,
        smolgen_channels=16, smolgen_hidden=32, smolgen_factors=32, head_width=16,
    )
    m = LoopedNeuroChessModel(cfg, QHeadConfig(width=16, bins=16)).cuda()
    n_rep = convert_blocks_to_fp8(m)
    assert n_rep == 12  # 3 blocks * (qkv, out, ff0, ff2)
    assert isinstance(m.core[0].qkv.base, FP8Linear)
    assert m.core[0].qkv.lora_A.dtype == torch.float32

    # Tiny synthetic dataset + Iron Gate + Teacher for end-to-end train_v4 smoke
    data_dir = tmp_path / 'data'
    w = ShardWriter(data_dir / 'kovax_bt4', shard_size=16)
    b = chess.Board()
    for _ in range(16):
        row, legal = empty_record(b)
        row['policy'][:len(legal)] = np.float16(1.0 / len(legal))
        row['q'][0] = np.float16(0.1)
        row['qmask'][0] = True
        row['value'] = np.array([0.4, 0.4, 0.2], np.float32)
        row['value_weight'] = 1.0
        w.add('train', row.copy())
        w.add('val', row.copy())
        b.push(legal[0])
        if b.is_game_over():
            b = chess.Board()
    w.close()

    gate_dir = tmp_path / 'gate'
    gate_dir.mkdir()
    np.save(gate_dir / 'gate.npy', np.load(data_dir / 'kovax_bt4/val-000000.npy')[:4])

    teacher = NeuroChessModel(
        ModelConfig(width=32, layers=6, heads=4, head_width=16, ffn_width=64, smolgen_channels=16, history_free=True),
        QHeadConfig(width=16, bins=16),
    ).eval()
    t_path = tmp_path / 'teacher.pt'
    torch.save(teacher.checkpoint(), t_path)

    run1 = tmp_path / 'run_phase1'
    train_v4_main([
        '--data', str(data_dir),
        '--out', str(run1),
        '--preset', 'tiny',
        '--width', '32', '--heads', '4', '--ffn-width', '64',
        '--prelude-layers', '1', '--core-layers', '1', '--coda-layers', '1',
        '--loops', '2', '--loop-min', '2', '--loop-max', '3', '--lora-rank', '16',
        '--head-width', '16', '--q-width', '16', '--q-bins', '16', '--dropout', '0.0',
        '--init-from-teacher', str(t_path),
        '--teacher-ckpt', str(t_path),
        '--precision', 'fp8', '--no-compile',
        '--tbptt-steps', '1', '--grad-checkpoint',
        '--microbatch', '4', '--effective-batch', '8',
        '--steps', '4', '--warmup', '1', '--decay-fraction', '0.5',
        '--validate-every', '2', '--save-every', '2', '--log-every', '1',
        '--mixture', 'kovax_bt4=1.0',
        '--iron-gate', str(gate_dir), '--select-by', 'iron_gate',
    ])
    for fname in ('pre-decay.pt', 'pre-decay-ema.pt', 'final-ema.pt', 'best.pt', 'best-ema.pt', 'last.pt', 'validation.jsonl'):
        assert (run1 / fname).exists(), f'Missing {fname}'

    # Verify branching from pre-decay.pt into Phase 2 without teacher
    run2 = tmp_path / 'run_phase2'
    train_v4_main([
        '--data', str(data_dir),
        '--out', str(run2),
        '--resume-from', str(run1 / 'pre-decay.pt'),
        '--init-ema',
        '--precision', 'bf16', '--no-compile',
        '--microbatch', '4', '--effective-batch', '8',
        '--steps', '2', '--warmup', '0', '--decay-fraction', '0.5',
        '--validate-every', '2', '--save-every', '2', '--log-every', '1',
        '--mixture', 'kovax_bt4=1.0',
    ])
    assert (run2 / 'final-ema.pt').exists()
    reloaded = load_model(run2 / 'final-ema.pt', 'cpu')
    assert isinstance(reloaded, LoopedNeuroChessModel)
