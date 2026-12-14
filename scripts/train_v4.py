#!/usr/bin/env python3
"""V4 Looped Transformer trainer: Relaxed Recursive init, stage distillation, dual-track WSD, and Iron Gate."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import signal
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.dataset import (
    MultiSourceMixture,
    ThreadedPrefetcher,
    joint_terms,
    weighted_loss,
)
from neurochess.distill import (
    HiddenProjectors,
    TeacherExtractor,
    anneal_weight,
    stage_hidden_loss,
    teacher_output_distill_terms,
)
from neurochess.fp8_linear import convert_blocks_to_fp8
from neurochess.looped_init import compute_teacher_layer_map, init_looped_from_teacher
from neurochess.looped_model import (
    V4_PRESETS,
    LoopedModelConfig,
    LoopedNeuroChessModel,
    get_v4_preset,
)
from neurochess.model import QHeadConfig, load_model
from neurochess.muon import make_local_optimizers
from scripts.eval_iron_gate import evaluate_predictions_on_gate, load_iron_gate, run_pytorch_model
from scripts.train_local import (
    _parse_kv,
    _write_json_atomic,
    atomic_torch_save,
    choose_validation_rows,
    compute_val_score,
    evaluate_source,
)


def wsd_decay_start(total_steps: int, warmup: int, decay_fraction: float) -> int:
    decay_steps = max(1, int(round(total_steps * decay_fraction)))
    return max(warmup, total_steps - decay_steps)


def wsd_lr_multiplier_v4(
    step: int,
    total_steps: int,
    warmup: int,
    decay_fraction: float,
    min_lr_ratio: float = 0.01,
    decay_shape: str = 'cosine',
) -> float:
    """Warmup-Stable-Decay schedule with configurable cosine or linear annealing."""
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    decay_start = wsd_decay_start(total_steps, warmup, decay_fraction)
    if step < decay_start:
        return 1.0
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    if decay_shape == 'cosine':
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if decay_shape == 'linear':
        return 1.0 - (1.0 - float(min_lr_ratio)) * progress
    raise ValueError(f'Unsupported decay_shape: {decay_shape!r}')


def apply_dropout_override_v4(model: LoopedNeuroChessModel, dropout: float | None):
    if dropout is None:
        return
    if dropout < 0.0:
        raise ValueError(f'dropout must be >= 0, got {dropout}')
    model.config.dropout = float(dropout)
    for container in (model.prelude, model.core, model.coda):
        for blk in container:
            blk.drop = torch.nn.Dropout(dropout) if dropout > 0 else None


def _export_lean_v4(model: LoopedNeuroChessModel, override_weights: dict[str, torch.Tensor] | None = None) -> dict:
    ckpt = model.checkpoint()
    if override_weights is not None:
        sd = {k: v.clone() for k, v in ckpt['model'].items()}
        for k, v in override_weights.items():
            if k in sd:
                sd[k] = v.to(dtype=sd[k].dtype, device='cpu')
        ckpt['model'] = sd
    else:
        ckpt['model'] = {k: v.detach().cpu() for k, v in ckpt['model'].items()}
    return ckpt


def _update_ema(ema_state: dict[str, torch.Tensor], model: LoopedNeuroChessModel, decay: float):
    with torch.no_grad():
        bufs: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            bufs.append(ema_state[name])
            vals.append(param.detach().float())
        if bufs:
            torch._foreach_lerp_(bufs, vals, 1.0 - decay)


class _CompiledLoopedTrainEncoder:
    """Compile fixed-microbatch training calls to ``encode_squares`` while keeping eval eager."""

    def __init__(self, model: LoopedNeuroChessModel, microbatch: int, fullgraph: bool = False):
        self.model = model
        self.eager = model.encode_squares
        self.microbatch = microbatch
        self.compiled = None
        self.error: str | None = None
        try:
            self.compiled = torch.compile(self.eager, fullgraph=fullgraph, dynamic=False)
        except Exception as exc:
            self.error = repr(exc)
            print(f'[warn] torch.compile fell back to eager: {self.error}', flush=True)

    def __call__(self, tokens: torch.Tensor, meta: torch.Tensor, **kwargs):
        if (
            self.compiled is not None
            and self.model.training
            and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and tokens.shape[0] == self.microbatch
        ):
            try:
                return self.compiled(tokens, meta, **kwargs)
            except Exception as exc:
                if not type(exc).__module__.startswith(('torch._dynamo', 'torch._inductor')):
                    raise
                self.error = repr(exc)
                print(f'[warn] torch.compile fell back to eager: {self.error}', flush=True)
                self.compiled = None
        return self.eager(tokens, meta, **kwargs)


def _check_single_pass_budget(
    mixture: MultiSourceMixture,
    total_steps: int,
    effective_batch: int,
    strict: bool,
):
    total_pres = float(total_steps) * float(effective_batch)
    over: list[str] = []
    for name, pool in mixture.pools.items():
        w = mixture.base_weights[name]
        planned_ep = (total_pres * w) / max(1, pool.total)
        if pool.max_epochs is not None and planned_ep > float(pool.max_epochs) * 1.02:
            over.append(f'{name}: planned {planned_ep:.2f} epochs > cap {pool.max_epochs:.2f}')
    if over:
        msg = 'Single-pass epoch budget warning: ' + '; '.join(over)
        if strict:
            raise ValueError(msg)
        print(f'[warn] {msg}', flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path, help='Dataset directory with manifest.json and shards')
    p.add_argument('--out', required=True, type=Path, help='Output run directory')

    # Architecture & presets
    p.add_argument('--preset', choices=sorted(V4_PRESETS), default='medium')
    p.add_argument('--width', type=int, default=None)
    p.add_argument('--heads', type=int, default=None)
    p.add_argument('--ffn-width', type=int, default=None)
    p.add_argument('--ffn-type', choices=('gelu', 'swiglu'), default=None)
    p.add_argument('--prelude-layers', type=int, default=None)
    p.add_argument('--core-layers', type=int, default=None)
    p.add_argument('--coda-layers', type=int, default=None)
    p.add_argument('--loops', type=int, default=None, help='Default recurrent loops K')
    p.add_argument('--lora-rank', type=int, default=None)
    p.add_argument('--inject-mode', choices=('none', 'gated_add', 'linear_add'), default=None)
    p.add_argument('--qk-norm', action='store_true', default=None)
    p.add_argument('--head-width', type=int, default=None)
    p.add_argument('--q-width', type=int, default=None)
    p.add_argument('--q-bins', type=int, default=None)
    p.add_argument('--dropout', type=float, default=None)

    # Initialization / resume / branching
    p.add_argument('--init-from-teacher', type=Path, default=None, help='Convert V3 teacher into V4 student')
    p.add_argument('--init', type=Path, default=None, help='Initialize from an existing V4 .pt checkpoint')
    p.add_argument('--init-ema', action='store_true', help='Load EMA weights when initializing/branching')
    p.add_argument('--scratch', action='store_true', help='Randomly initialize V4 student')
    p.add_argument('--resume', action='store_true', help='Resume in-place from <out>/last.pt')
    p.add_argument('--resume-from', type=Path, default=None, help='Branch a new run from pre-decay.pt / checkpoint')
    p.add_argument('--keep-opt-state', action='store_true', help='Carry Muon/Adam state when using --resume-from')

    # Teacher distillation (Phase 1 v3-main -> Phase 2 BT4/BT6)
    p.add_argument('--teacher-ckpt', type=Path, default=None, help='Optional teacher .pt for online hidden+KL distillation')
    p.add_argument('--hidden-weight', type=float, default=0.50)
    p.add_argument('--hidden-decay-until', type=float, default=0.65)
    p.add_argument('--teacher-policy-kl', type=float, default=0.25)
    p.add_argument('--teacher-value-kl', type=float, default=0.15)
    p.add_argument('--teacher-q-weight', type=float, default=0.25)
    p.add_argument('--teacher-temp', type=float, default=1.0)
    p.add_argument('--teacher-kl-decay-until', type=float, default=0.75)

    # Looped compute options
    p.add_argument('--loop-min', type=int, default=None, help='Random training loop min (default: fixed --loops)')
    p.add_argument('--loop-max', type=int, default=None, help='Random training loop max (default: fixed --loops)')
    p.add_argument('--tbptt-steps', type=int, default=0, help='Truncated BPTT tail loop count (0 = full BPTT)')
    p.add_argument('--grad-checkpoint', action='store_true', help='Enable activation checkpointing across core loops')

    # Precision & batching
    p.add_argument('--precision', choices=('fp8', 'bf16', 'fp16'), default=None)
    p.add_argument('--compile', dest='use_compile', action='store_true', default=True)
    p.add_argument('--no-compile', dest='use_compile', action='store_false')
    p.add_argument('--microbatch', type=int, default=64)
    p.add_argument('--effective-batch', type=int, default=2048)

    # Optimization & Dual-track WSD
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--decay-fraction', type=float, default=0.25)
    p.add_argument('--decay-shape', choices=('cosine', 'linear'), default='cosine')
    p.add_argument('--min-lr-ratio', type=float, default=0.01)
    p.add_argument('--trunk-muon-lr', type=float, default=2.0e-4)
    p.add_argument('--qhead-muon-lr', type=float, default=3.0e-4)
    p.add_argument('--lora-lr', type=float, default=2.0e-4)
    p.add_argument('--surgery-lr', type=float, default=2.0e-4)
    p.add_argument('--adam-lr', type=float, default=6.0e-5)
    p.add_argument('--muon-wd', type=float, default=0.02)
    p.add_argument('--adam-wd', type=float, default=0.01)
    p.add_argument('--label-smoothing', type=float, default=0.01)
    p.add_argument('--ema-decay', type=float, default=0.999)

    # Mixture & Validation & Iron Gate
    p.add_argument('--mixture', help='Override source weights')
    p.add_argument('--max-epochs', help='Override per-source epoch caps')
    p.add_argument('--strict-single-pass', action='store_true', help='Fail if step budget exceeds max_epochs')
    p.add_argument('--q-loss-weighting', choices=('uniform', 'policy'), default='policy')
    p.add_argument('--val-score-mode', choices=('equal', 'mixture'), default='mixture')
    p.add_argument('--val-ignore-puzzle-value', action='store_true', default=True)
    p.add_argument('--validate-every', type=int, default=250)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--val-limit', type=int, default=2048)
    p.add_argument('--iron-gate', type=Path, default=None, help='Optional Iron Gate dir or gate.npy for eval')
    p.add_argument('--select-by', choices=('val', 'iron_gate'), default='val')
    p.add_argument('--seed', type=int, default=20261225)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for scripts.train_v4')

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, '_dynamo'):
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)

    cap = torch.cuda.get_device_capability(0)
    if args.precision is None:
        args.precision = 'fp8' if cap >= (8, 9) else ('bf16' if cap >= (8, 0) else 'fp16')
    if args.precision == 'fp8' and cap < (8, 9):
        raise ValueError(f'FP8 requires Ada/Hopper SM >= 8.9, got {cap}')
    amp_dtype = torch.bfloat16 if args.precision in ('fp8', 'bf16') else torch.float16

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / 'status.json'
    started_at = time.time()

    step = 0
    presentations = 0
    fp8_count = 0
    best_val_score = float('inf')
    best_ema_score = float('inf')
    pre_decay_saved = False
    steady_pos_per_sec: float | None = None
    eta_seconds: float | None = None
    last_error: str | None = None
    current_phase = 'initializing'

    def _update_status(phase: str | None = None, **extra):
        nonlocal current_phase
        if phase is not None:
            current_phase = phase
        payload = dict(
            phase=current_phase,
            pid=os.getpid(),
            data_dir=str(args.data),
            out_dir=str(out_dir),
            step=int(step),
            target_steps=int(args.steps),
            presentations=int(presentations),
            effective_batch=int(args.effective_batch),
            microbatch=int(args.microbatch),
            precision=args.precision,
            fp8_layers=int(fp8_count),
            compiled=bool(args.use_compile),
            started_at=started_at,
            updated_at=time.time(),
            eta_seconds=eta_seconds,
            pos_per_sec=steady_pos_per_sec,
            best_val_score=None if math.isinf(best_val_score) else round(best_val_score, 6),
            best_ema_score=None if math.isinf(best_ema_score) else round(best_ema_score, 6),
            last_error=last_error,
        )
        payload.update(extra)
        _write_json_atomic(status_path, payload)

    _update_status('initializing')

    try:
        manifest_path = args.data / 'manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        mix_weights = _parse_kv(args.mixture) or manifest.get('recommended_mixture') or {
            'kovax_bt4': 0.40,
            'lichess_eval': 0.36,
            'lichess_games': 0.08,
            'chessbench': 0.07,
            'syzygy_local': 0.055,
            'lichess_puzzles': 0.035,
        }
        epoch_caps = dict(manifest.get('recommended_max_epochs', {}))
        epoch_caps.update(_parse_kv(args.max_epochs))

        mixture = MultiSourceMixture(
            args.data,
            mix_weights,
            max_epochs=epoch_caps,
            microbatch=args.microbatch,
            effective_batch=args.effective_batch,
            seed=args.seed,
        )
        _check_single_pass_budget(mixture, args.steps, args.effective_batch, args.strict_single_pass)

        last_path = out_dir / 'last.pt'
        resume_ckpt = None
        branch_ckpt = None
        pca_basis: torch.Tensor | None = None
        init_report = None

        overrides = dict(
            width=args.width,
            heads=args.heads,
            ffn_width=args.ffn_width,
            ffn_type=args.ffn_type,
            prelude_layers=args.prelude_layers,
            core_layers=args.core_layers,
            coda_layers=args.coda_layers,
            default_loops=args.loops,
            lora_rank=args.lora_rank,
            inject_mode=args.inject_mode,
            qk_norm=args.qk_norm,
            head_width=args.head_width,
            q_width=args.q_width,
            q_bins=args.q_bins,
            dropout=args.dropout,
        )
        cfg, q_cfg = get_v4_preset(args.preset, **overrides)
        if args.loop_max is not None and args.loop_max > cfg.max_lora_loops:
            cfg.max_lora_loops = int(args.loop_max)

        if args.resume:
            if not last_path.exists():
                raise FileNotFoundError(f'--resume requested but {last_path} does not exist')
            resume_ckpt = torch.load(last_path, map_location='cpu', weights_only=False)
            model = LoopedNeuroChessModel(
                LoopedModelConfig(**resume_ckpt['model_config']),
                QHeadConfig(**resume_ckpt['q_config']),
            ).cuda()
            model.load_state_dict(resume_ckpt['model'], strict=True)
            pca_basis = resume_ckpt.get('pca_basis')
        elif args.resume_from is not None:
            branch_ckpt = torch.load(args.resume_from, map_location='cpu', weights_only=False)
            model = LoopedNeuroChessModel(
                LoopedModelConfig(**branch_ckpt['model_config']),
                QHeadConfig(**branch_ckpt['q_config']),
            ).cuda()
            weights = dict(branch_ckpt['model'])
            if args.init_ema and isinstance(branch_ckpt.get('ema'), dict) and branch_ckpt['ema']:
                weights.update(branch_ckpt['ema'])
            model.load_state_dict(weights, strict=True)
            pca_basis = branch_ckpt.get('pca_basis')
        elif args.init is not None:
            model = load_model(args.init, device='cuda', use_ema=args.init_ema)
            if not isinstance(model, LoopedNeuroChessModel):
                raise TypeError(f'--init expects a V4 LoopedNeuroChessModel; use --init-from-teacher for V3 checkpoints')
        elif args.init_from_teacher is not None:
            _update_status('initializing_from_teacher')
            t_init_model = load_model(args.init_from_teacher, device='cuda', use_ema=args.init_ema)
            model, init_report, pca_basis = init_looped_from_teacher(t_init_model, cfg, q_cfg, device='cuda')
            _write_json_atomic(out_dir / 'init-report.json', init_report)
            torch.save(pca_basis.cpu(), out_dir / 'pca-basis.pt')
            print(f'Teacher SVD/PCA init report: {json.dumps(init_report["heldout_calibration_fidelity"])}', flush=True)
            del t_init_model
        elif args.scratch:
            model = LoopedNeuroChessModel(cfg, q_cfg).cuda()
        else:
            raise ValueError('Specify one of --init-from-teacher, --init, --resume, --resume-from, or --scratch')

        apply_dropout_override_v4(model, args.dropout)

        # Optional frozen teacher for online Phase-1 stage-aligned + KL distillation
        extractor: TeacherExtractor | None = None
        projectors: HiddenProjectors | None = None
        if args.teacher_ckpt is not None:
            teacher_model = load_model(args.teacher_ckpt, device='cuda', use_ema=False)
            if isinstance(teacher_model, LoopedNeuroChessModel):
                stage_layers = list(range(teacher_model.config.default_loops))
                coda_layer = teacher_model.config.default_loops - 1
            else:
                lmap = compute_teacher_layer_map(len(teacher_model.blocks), model.config)
                stage_layers = lmap['stage_teacher_layers']
                coda_layer = lmap['coda_teacher_layer']
            extractor = TeacherExtractor(teacher_model, stage_layers=stage_layers, coda_layer=coda_layer)
            if pca_basis is None and (out_dir / 'pca-basis.pt').exists():
                pca_basis = torch.load(out_dir / 'pca-basis.pt', map_location='cpu', weights_only=True)
            projectors = HiddenProjectors(
                d_teacher=extractor.width,
                d_student=model.config.width,
                num_stages=len(stage_layers),
                include_final=True,
                init_pca_basis=pca_basis,
            ).cuda()
            if resume_ckpt is not None and resume_ckpt.get('projectors') is not None:
                projectors.load_state_dict(resume_ckpt['projectors'])
            elif branch_ckpt is not None and branch_ckpt.get('projectors') is not None:
                projectors.load_state_dict(branch_ckpt['projectors'])

        if args.precision == 'fp8':
            fp8_count = convert_blocks_to_fp8(model)

        extra_mods = [projectors] if projectors is not None else ()
        muon, adam, opt_counts = make_local_optimizers(
            model,
            trunk_muon_lr=args.trunk_muon_lr,
            qhead_muon_lr=args.qhead_muon_lr,
            surgery_lr=args.surgery_lr,
            lora_lr=args.lora_lr,
            adam_lr=args.adam_lr,
            muon_wd=args.muon_wd,
            adam_wd=args.adam_wd,
            fused_adam=True,
            ns_dtype=torch.bfloat16 if cap >= (8, 0) else torch.float16,
            extra_modules=extra_mods,
        )
        optimizers = [opt for opt in (muon, adam) if opt is not None]
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.0, enabled=(args.precision == 'fp16'))

        ema_state: dict[str, torch.Tensor] | None = None
        if args.ema_decay > 0.0:
            ema_state = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

        pending = None
        if resume_ckpt is not None:
            if muon is not None and resume_ckpt.get('muon') is not None:
                muon.load_state_dict(resume_ckpt['muon'])
            if adam is not None and resume_ckpt.get('adam') is not None:
                adam.load_state_dict(resume_ckpt['adam'])
            if scaler.is_enabled() and resume_ckpt.get('scaler'):
                scaler.load_state_dict(resume_ckpt['scaler'])
            mixture.restore(resume_ckpt['mixture'])
            pending = resume_ckpt.get('pending')
            step = int(resume_ckpt['step'])
            presentations = int(resume_ckpt['presentations'])
            best_val_score = float(resume_ckpt.get('best_val_score', float('inf')))
            best_ema_score = float(resume_ckpt.get('best_ema_score', float('inf')))
            pre_decay_saved = bool(resume_ckpt.get('pre_decay_saved', False))
            if ema_state is not None and resume_ckpt.get('ema'):
                for k, v in resume_ckpt['ema'].items():
                    if k in ema_state:
                        ema_state[k] = v.to(device='cuda', dtype=torch.float32)
            torch.set_rng_state(resume_ckpt['torch_rng'])
            if resume_ckpt.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all(resume_ckpt['cuda_rng'])
            del resume_ckpt
        elif branch_ckpt is not None:
            if args.keep_opt_state:
                if muon is not None and branch_ckpt.get('muon') is not None:
                    muon.load_state_dict(branch_ckpt['muon'])
                if adam is not None and branch_ckpt.get('adam') is not None:
                    adam.load_state_dict(branch_ckpt['adam'])
            if args.init_ema and ema_state is not None and branch_ckpt.get('ema'):
                for k, v in branch_ckpt['ema'].items():
                    if k in ema_state:
                        ema_state[k] = v.to(device='cuda', dtype=torch.float32)
            del branch_ckpt

        if args.use_compile:
            fullgraph = (args.precision != 'fp8') and (not args.grad_checkpoint)
            model.encode_squares = _CompiledLoopedTrainEncoder(model, args.microbatch, fullgraph=fullgraph)

        val_sets = {
            src: rows
            for src in sorted(mixture.pools)
            if (rows := choose_validation_rows(args.data, src, args.val_limit)) is not None
        }
        iron_gate_data = load_iron_gate(args.iron_gate) if args.iron_gate is not None else None
        if args.select_by == 'iron_gate' and iron_gate_data is None:
            raise ValueError('--select-by iron_gate requires --iron-gate <path>')

        decay_start = wsd_decay_start(args.steps, args.warmup, args.decay_fraction)
        loop_min = model.config.default_loops if args.loop_min is None else int(args.loop_min)
        loop_max = model.config.default_loops if args.loop_max is None else int(args.loop_max)
        if loop_min < 1 or loop_max < loop_min:
            raise ValueError(f'Invalid loop range: {loop_min}..{loop_max}')
        loop_rng = random.Random(args.seed + 777)

        run_info = dict(
            architecture=model.architecture,
            gpu=torch.cuda.get_device_name(0),
            capability=list(cap),
            precision=args.precision,
            fp8_layers=fp8_count,
            compiled=args.use_compile,
            microbatch=args.microbatch,
            effective_batch=args.effective_batch,
            steps=args.steps,
            decay_start=decay_start,
            decay_shape=args.decay_shape,
            loop_range=[loop_min, loop_max],
            tbptt_steps=args.tbptt_steps,
            grad_checkpoint=bool(args.grad_checkpoint),
            teacher_distill=str(args.teacher_ckpt) if args.teacher_ckpt else None,
            param_summary=model.param_summary(),
            optimizer_groups=opt_counts,
            sources={
                n: dict(rows=pool.total, weight=mixture.base_weights[n], max_epochs=pool.max_epochs)
                for n, pool in mixture.pools.items()
            },
            model_config=asdict(model.config),
            q_config=asdict(model.q_head.config),
        )
        _write_json_atomic(out_dir / 'run.json', run_info)
        print(json.dumps(run_info, indent=2), flush=True)

        ignore_val_sources = ('lichess_puzzles',) if args.val_ignore_puzzle_value else ()

        def _make_resume_payload(next_batch) -> dict:
            return dict(
                architecture=model.architecture,
                model_config=asdict(model.config),
                q_config=asdict(model.q_head.config),
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                muon=muon.state_dict() if muon is not None else None,
                adam=adam.state_dict() if adam is not None else None,
                scaler=scaler.state_dict() if scaler.is_enabled() else None,
                ema={k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None,
                projectors=projectors.state_dict() if projectors is not None else None,
                pca_basis=pca_basis.cpu() if pca_basis is not None else None,
                mixture=mixture.state(),
                pending=next_batch,
                step=step,
                presentations=presentations,
                best_val_score=best_val_score,
                best_ema_score=best_ema_score,
                pre_decay_saved=pre_decay_saved,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
            )

        def _eval_gate_if_present() -> dict | None:
            if iron_gate_data is None:
                return None
            g_rows, g_meta = iron_gate_data
            pol, q_p, wdl_p = run_pytorch_model(
                model, g_rows, batch_size=args.microbatch,
                num_loops=model.config.default_loops, device='cuda',
                precision='bf16' if amp_dtype == torch.bfloat16 else 'fp32',
            )
            return evaluate_predictions_on_gate(g_rows, g_meta, pol, q_p, wdl_p)

        def _run_validation(cur_step: int):
            nonlocal best_val_score, best_ema_score
            if not val_sets and iron_gate_data is None:
                return
            prev_phase = current_phase
            _update_status('validating')

            report = {}
            for src, rows in val_sets.items():
                report[src] = evaluate_source(model, rows, src, args.microbatch, amp_dtype)
            val_score = compute_val_score(
                report, mixture.base_weights, mode=args.val_score_mode, ignore_value_sources=ignore_val_sources
            ) if report else float('inf')
            gate_rep = _eval_gate_if_present()
            sel_score = gate_rep['overall']['composite_score'] if (args.select_by == 'iron_gate' and gate_rep) else val_score

            rec = dict(
                step=cur_step,
                score=val_score,
                selection_score=sel_score,
                selection_mode=args.select_by,
                sources=report,
                iron_gate=gate_rep,
                at=time.time(),
            )
            if sel_score < best_val_score:
                best_val_score = sel_score
                atomic_torch_save(_export_lean_v4(model), out_dir / 'best.pt')
                rec['new_best'] = True

            ema_val_score = None
            if ema_state is not None:
                saved_params = {n: p.detach().clone() for n, p in model.named_parameters() if n in ema_state}
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in ema_state:
                            p.copy_(ema_state[n].to(p.dtype))
                ema_report = {}
                for src, rows in val_sets.items():
                    ema_report[src] = evaluate_source(model, rows, src, args.microbatch, amp_dtype)
                ema_val_score = compute_val_score(
                    ema_report, mixture.base_weights, mode=args.val_score_mode, ignore_value_sources=ignore_val_sources
                ) if ema_report else float('inf')
                ema_gate_rep = _eval_gate_if_present()
                ema_sel_score = (
                    ema_gate_rep['overall']['composite_score']
                    if (args.select_by == 'iron_gate' and ema_gate_rep)
                    else ema_val_score
                )
                rec['ema_score'] = ema_val_score
                rec['ema_selection_score'] = ema_sel_score
                rec['ema_sources'] = ema_report
                rec['ema_iron_gate'] = ema_gate_rep
                if ema_sel_score < best_ema_score:
                    best_ema_score = ema_sel_score
                    atomic_torch_save(_export_lean_v4(model), out_dir / 'best-ema.pt')
                    rec['new_best_ema'] = True
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in saved_params:
                            p.copy_(saved_params[n])
                del saved_params

            with (out_dir / 'validation.jsonl').open('a') as f:
                f.write(json.dumps(rec) + '\n')
            if ema_val_score is not None:
                print(
                    f'[val step={cur_step}] score={sel_score:.4f} best={best_val_score:.4f} '
                    f'| ema={ema_sel_score:.4f} best_ema={best_ema_score:.4f} ({args.select_by})',
                    flush=True,
                )
            else:
                print(f'[val step={cur_step}] score={sel_score:.4f} best={best_val_score:.4f}', flush=True)
            _update_status(prev_phase)

        def _save_resume(next_batch):
            prev_phase = current_phase
            _update_status('saving')
            atomic_torch_save(_make_resume_payload(next_batch), last_path)
            _update_status(prev_phase)

        if step == 0 and not args.resume:
            _run_validation(0)

        prefetcher = ThreadedPrefetcher(mixture)
        if pending is None:
            pending = mixture.make_update()
        future = None

        stop_requested = False
        orig_sigint = signal.getsignal(signal.SIGINT)
        orig_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_signal(signum, _frame):
            nonlocal stop_requested
            if not stop_requested:
                stop_requested = True
                print(f'\n[signal {signum}] Graceful stop requested — saving last.pt after current step...', flush=True)
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        recent_step_secs: deque[float] = deque(maxlen=25)
        session_steps = 0

        try:
            while step < args.steps and not stop_requested:
                # Dual-track pre-decay breakpoint right before entering WSD annealing
                if not pre_decay_saved and step >= decay_start:
                    if pending is None and future is not None:
                        pending = future.result()
                        future = None
                    atomic_torch_save(_make_resume_payload(pending), out_dir / 'pre-decay.pt')
                    atomic_torch_save(_export_lean_v4(model, ema_state), out_dir / 'pre-decay-ema.pt')
                    pre_decay_saved = True
                    print(f'[dual-track] Saved pre-decay.pt & pre-decay-ema.pt at step={step}', flush=True)

                _update_status('compiling' if (args.use_compile and session_steps == 0) else 'training')
                t_wait = time.perf_counter()
                current = pending if pending is not None else future.result()
                wait_s = time.perf_counter() - t_wait
                pending = None
                future = prefetcher.submit()

                cur_loops = (
                    model.config.default_loops
                    if loop_min == loop_max
                    else loop_rng.randint(loop_min, loop_max)
                )

                t_step = time.perf_counter()
                model.train()
                if projectors is not None:
                    projectors.train()
                lr_mult = wsd_lr_multiplier_v4(
                    step, args.steps, args.warmup, args.decay_fraction, args.min_lr_ratio, args.decay_shape
                )
                for opt in optimizers:
                    for g in opt.param_groups:
                        g['lr'] = g['base_lr'] * lr_mult
                    opt.zero_grad(set_to_none=True)

                w_hid = anneal_weight(args.hidden_weight, step, args.steps, args.hidden_decay_until) if extractor else 0.0
                w_pol = anneal_weight(args.teacher_policy_kl, step, args.steps, args.teacher_kl_decay_until) if extractor else 0.0
                w_val = anneal_weight(args.teacher_value_kl, step, args.steps, args.teacher_kl_decay_until) if extractor else 0.0
                w_q = anneal_weight(args.teacher_q_weight, step, args.steps, args.teacher_kl_decay_until) if extractor else 0.0
                need_teacher = extractor is not None and (w_hid > 0.0 or w_pol > 0.0 or w_val > 0.0 or w_q > 0.0)

                losses_acc = torch.zeros(4, device='cuda')  # P, Q, V, Distill
                for blk in current['blocks']:
                    b = {k: v.to('cuda', non_blocking=True) for k, v in blk['batch'].items()}
                    t_out = extractor.extract(b['tokens'], b['meta'], b['moves']) if need_teacher else None

                    with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                        out = model.forward_train(
                            b['tokens'],
                            b['meta'],
                            b['moves'],
                            num_loops=cur_loops,
                            return_loop_states=(need_teacher and w_hid > 0.0),
                            tbptt_steps=args.tbptt_steps,
                            grad_checkpoint=args.grad_checkpoint,
                        )
                        terms = joint_terms(
                            out, b, label_smoothing=args.label_smoothing, q_weighting=args.q_loss_weighting
                        )
                        loss = weighted_loss(terms, b, current['denominators'])
                        d_loss = loss * 0.0
                        if t_out is not None:
                            if w_pol > 0.0 or w_val > 0.0 or w_q > 0.0:
                                d_terms = teacher_output_distill_terms(
                                    out, t_out, b['moves'] >= 0, temp=args.teacher_temp
                                )
                                kl_sum = (w_pol * d_terms['policy_kl'] + w_val * d_terms['value_kl'] + w_q * d_terms['q_distill']).sum()
                                d_loss = d_loss + kl_sum / float(args.effective_batch)
                            if w_hid > 0.0 and projectors is not None and 'loop_states' in out:
                                match_loops = (cur_loops == model.config.default_loops)
                                hid_l = stage_hidden_loss(
                                    out['loop_states'] if match_loops else (),
                                    t_out['stage_hiddens'] if match_loops else (),
                                    projectors,
                                    student_final_hidden=out['final_hidden'],
                                    teacher_final_hidden=t_out['final_hidden'],
                                )
                                d_loss = d_loss + w_hid * (len(b['tokens']) / float(args.effective_batch)) * hid_l
                        loss = loss + d_loss

                    scaler.scale(loss).backward()
                    losses_acc.add_(torch.stack([
                        (terms['policy'].detach() * b['policy_weight']).sum() / max(current['denominators']['policy'], 1.0),
                        (terms['q'].detach() * b['q_weight']).sum() / max(current['denominators']['q'], 1.0),
                        (terms['value'].detach() * b['value_weight']).sum() / max(current['denominators']['value'], 1.0),
                        d_loss.detach(),
                    ]))

                if not torch.isfinite(losses_acc).all():
                    raise FloatingPointError(f'Non-finite loss at step {step}')

                for opt in optimizers:
                    scaler.unscale_(opt)
                all_params = list(model.parameters()) + (list(projectors.parameters()) if projectors is not None else [])
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
                for opt in optimizers:
                    scaler.step(opt)
                if scaler.is_enabled():
                    scaler.update()

                if ema_state is not None:
                    _update_ema(ema_state, model, args.ema_decay)

                step += 1
                session_steps += 1
                presentations += args.effective_batch
                torch.cuda.synchronize()
                step_s = time.perf_counter() - t_step

                if not (args.use_compile and session_steps == 1):
                    recent_step_secs.append(step_s)
                if recent_step_secs:
                    med_dt = statistics.median(recent_step_secs)
                    steady_pos_per_sec = round(args.effective_batch / max(med_dt, 1e-6), 1)
                    eta_seconds = round(med_dt * max(0, args.steps - step), 1)
                else:
                    steady_pos_per_sec = round(args.effective_batch / max(step_s, 1e-6), 1)

                if step <= 5 or step % args.log_every == 0 or step == args.steps or stop_requested:
                    l_pol, l_q, l_val, l_dist = losses_acc.cpu().tolist()
                    rec = dict(
                        step=step,
                        presentations=presentations,
                        at=time.time(),
                        loops=cur_loops,
                        pos_per_sec=round(args.effective_batch / max(step_s, 1e-6), 1),
                        step_seconds=round(step_s, 3),
                        data_wait_seconds=round(wait_s, 3),
                        lr_multiplier=round(lr_mult, 4),
                        grad_norm=round(grad_norm, 4),
                        total=round(l_pol + 0.5 * l_q + l_val + l_dist, 4),
                        losses=dict(policy=round(l_pol, 4), q=round(l_q, 4), value=round(l_val, 4), distill=round(l_dist, 4)),
                        epochs={n: round(pool.epoch_progress, 3) for n, pool in mixture.pools.items()},
                        peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    )
                    with (out_dir / 'metrics.jsonl').open('a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print(
                        f'step {step:5d}/{args.steps} (K={cur_loops}) | {rec["pos_per_sec"]:6.1f} pos/s | '
                        f'P={l_pol:.4f} Q={l_q:.4f} V={l_val:.4f} D={l_dist:.4f} | g={grad_norm:.2f} | '
                        f'vram={rec["peak_vram_gib"]:.2f}G',
                        flush=True,
                    )

                if step % args.validate_every == 0 or step == args.steps:
                    _run_validation(step)

                if stop_requested or step % args.save_every == 0 or step == args.steps:
                    if pending is None and future is not None:
                        pending = future.result()
                        future = None
                    _save_resume(pending)

                if stop_requested:
                    _update_status('interrupted')
                    return
                _update_status('training')
        finally:
            signal.signal(signal.SIGINT, orig_sigint)
            signal.signal(signal.SIGTERM, orig_sigterm)
            prefetcher.shutdown(wait=True)
            mixture.close()

        atomic_torch_save(_export_lean_v4(model, ema_state), out_dir / 'final-ema.pt')
        if not (out_dir / 'best.pt').exists():
            atomic_torch_save(_export_lean_v4(model), out_dir / 'best.pt')
        if not (out_dir / 'best-ema.pt').exists():
            atomic_torch_save(_export_lean_v4(model, ema_state), out_dir / 'best-ema.pt')
        eta_seconds = 0.0
        _update_status('completed')
        print(f'V4 training finished at step {step}. Checkpoints under {out_dir}', flush=True)
    except KeyboardInterrupt:
        last_error = 'KeyboardInterrupt'
        _update_status('interrupted')
        raise
    except BaseException as exc:
        last_error = repr(exc)
        _update_status('failed')
        raise


if __name__ == '__main__':
    main()
