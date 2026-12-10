#!/usr/bin/env python3
"""Local RTX 4060 / CUDA training script with FP8, Muon, WSD schedule, EMA, and surgery.

Examples:
    # 1) Pure 155.7M continuation in Tensorwise FP8 (E4M3 fwd / E5M2 bwd) + compile
    python -m scripts.train_local --data data/fresh-v2 --out output/run-v1-fp8 \
        --init models/neurochess-13750.pt --precision fp8 --compile

    # 2) Recommended surgery run: prune FFN to 2688 + zero-init Smolgen & 2D RelBias
    python -m scripts.train_local --data data/fresh-v2 --out output/run-v2-surgery \
        --init models/neurochess-13750.pt --precision fp8 --compile \
        --surgery-ffn 2688 --surgery-smolgen 32 --surgery-rel-bias --dropout 0.03
"""
from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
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
    DTYPE,
    MultiSourceMixture,
    ThreadedPrefetcher,
    joint_terms,
    numpy_batch,
    read_npy_header,
    weighted_loss,
)
from neurochess.fp8_linear import convert_blocks_to_fp8
from neurochess.model import ModelConfig, NeuroChessModel, QHeadConfig, load_model
from neurochess.muon import make_local_optimizers
from neurochess.surgery import apply_surgery


def _parse_kv(spec: str | None) -> dict[str, float]:
    if not spec:
        return {}
    out: dict[str, float] = {}
    for item in spec.split(','):
        item = item.strip()
        if not item:
            continue
        k, v = item.split('=', 1)
        out[k.strip()] = float(v.strip())
    return out


def _parse_layers(spec: str | None) -> list[int]:
    if not spec:
        return []
    out: list[int] = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def wsd_lr_multiplier(step: int, total_steps: int, warmup: int, decay_fraction: float,
                      min_lr_ratio: float = 0.0) -> float:
    """Warmup-Stable-Decay learning rate schedule."""
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    decay_steps = max(1, int(round(total_steps * decay_fraction)))
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    return 1.0 - (1.0 - min_lr_ratio) * progress


def compute_val_score(
    report: dict[str, dict],
    weights: dict[str, float] | None = None,
    mode: str = 'equal',
    ignore_value_sources: Iterable[str] = (),
) -> float:
    """Aggregate per-source validation scores (`policy + 0.5*q + value`).

    - ``equal``: unweighted mean across all eligible sources.
    - ``mixture``: weighted mean using ``weights`` (normalized over eligible sources),
      falling back to ``equal`` if no eligible source has a positive weight.
    - ``ignore_value_sources``: exclude ``value`` from the score for listed sources
      (e.g. ``('lichess_puzzles',)`` where one-hot WDL spikes add selection noise).
    """
    ignore_val = set(ignore_value_sources or ())
    eligible: list[tuple[str, float]] = []
    for src, res in report.items():
        m = res.get('metrics', {})
        if m.get('policy') is None:
            continue
        if src in ignore_val:
            eligible.append((src, float(m['policy']) + 0.5 * float(m.get('q') or 0.0)))
        elif m.get('value') is not None:
            eligible.append((src, float(m['policy']) + 0.5 * float(m.get('q') or 0.0) + float(m['value'])))
    if not eligible:
        return float('inf')
    if mode == 'mixture' and weights:
        w_sum = 0.0
        v_sum = 0.0
        for src, sc in eligible:
            w = float(weights.get(src, 0.0))
            if w > 0.0:
                w_sum += w
                v_sum += w * sc
        if w_sum > 0.0:
            return v_sum / w_sum
    return sum(sc for _, sc in eligible) / len(eligible)


def atomic_torch_save(payload: dict, path: Path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _write_json_atomic(path: Path, payload: dict):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def choose_validation_rows(data_dir: Path, source: str, limit: int, seed: int = 20261204) -> np.ndarray | None:
    files = sorted((data_dir / source).glob('val-*.npy'))
    if not files:
        return None
    lengths = [int(read_npy_header(p)[0][0]) for p in files]
    total = sum(lengths)
    if total == 0:
        return None
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(total, min(limit, total), replace=False))
    ends = np.cumsum(lengths)
    parts = []
    for i, p in enumerate(files):
        lo = 0 if i == 0 else int(ends[i - 1])
        sub = picks[(picks >= lo) & (picks < int(ends[i]))] - lo
        if len(sub):
            arr = np.load(p, mmap_mode='r', allow_pickle=False)
            try:
                parts.append(np.array(arr[sub], copy=True))
            finally:
                mm = getattr(arr, '_mmap', None)
                if mm is not None:
                    mm.close()
    return np.concatenate(parts) if parts else None


@torch.inference_mode()
def evaluate_source(model: NeuroChessModel, rows: np.ndarray, source: str,
                    microbatch: int, amp_dtype: torch.dtype) -> dict:
    model.eval()
    keys = ('policy', 'q', 'value', 'q_mae', 'policy_top1', 'value_mae', 'q_regret')
    totals = {k: 0.0 for k in keys}
    den = {k: 0.0 for k in keys}
    strata = {s: [0.0, 0] for s in ('winning', 'neutral', 'losing')}

    for start in range(0, len(rows), microbatch):
        sub_np = numpy_batch(rows[start:start + microbatch], source)
        b = {k: torch.from_numpy(np.ascontiguousarray(v)).to('cuda', non_blocking=True) for k, v in sub_np.items()}
        with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            out = model.forward_train(b['tokens'], b['meta'], b['moves'])
            terms = joint_terms(out, b, label_smoothing=0.0)
        for metric in keys:
            head = 'q' if metric in ('q', 'q_mae') else 'policy' if metric in ('policy', 'policy_top1') else 'value'
            w = b[head + '_weight'] if metric != 'q_regret' else terms['full_q']
            totals[metric] += float((terms[metric] * w).sum().item())
            den[metric] += float(w.sum().item())
        target_val = b['value'][:, 0] - b['value'][:, 2]
        for sname, mask in (('winning', target_val > 0.2), ('neutral', target_val.abs() <= 0.2), ('losing', target_val < -0.2)):
            vw = b['value_weight'] * mask
            strata[sname][0] += float((terms['value_mae'] * vw).sum().item())
            strata[sname][1] += int((vw > 0).sum().item())

    metrics = {k: (totals[k] / den[k] if den[k] > 0 else None) for k in keys}
    return dict(
        rows=len(rows),
        metrics=metrics,
        effective_counts=den,
        value_mae_strata={k: dict(mae=(v[0] / v[1] if v[1] > 0 else None), rows=v[1]) for k, v in strata.items()},
    )


class _CompiledTrainEncoder:
    """Compile only fixed-microbatch grad-enabled training passes; keep eval/tails eager."""

    def __init__(self, model: NeuroChessModel, microbatch: int, fullgraph: bool = False):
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

    def __call__(self, tokens: torch.Tensor, meta: torch.Tensor):
        if (
            self.compiled is not None
            and self.model.training
            and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and tokens.shape[0] == self.microbatch
        ):
            try:
                return self.compiled(tokens, meta)
            except Exception as exc:
                if not type(exc).__module__.startswith(('torch._dynamo', 'torch._inductor')):
                    raise
                self.error = repr(exc)
                print(f'[warn] torch.compile fell back to eager: {self.error}', flush=True)
                self.compiled = None
        return self.eager(tokens, meta)


def _update_ema(ema_state: dict[str, torch.Tensor], model: NeuroChessModel, decay: float):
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


def _export_lean_checkpoint(model: NeuroChessModel, override_weights: dict[str, torch.Tensor] | None = None) -> dict:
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


def apply_dropout_override(model: NeuroChessModel, dropout: float | None):
    """Override residual dropout inside Transformer blocks when explicitly specified."""
    if dropout is None:
        return
    if dropout < 0.0:
        raise ValueError(f'dropout must be >= 0, got {dropout}')
    model.config.dropout = float(dropout)
    for blk in model.blocks:
        blk.drop = torch.nn.Dropout(dropout) if dropout > 0 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, type=Path, help='Dataset directory created by prepare_local_data.py')
    p.add_argument('--out', required=True, type=Path, help='Output checkpoint & metrics directory')
    p.add_argument('--init', type=Path, default=ROOT / 'models/neurochess-13750.pt',
                   help='Initial checkpoint (.pt); ignored when --resume or --scratch is set')
    p.add_argument('--init-ema', action='store_true',
                   help='Load EMA weights from --init (e.g. when warm-starting from last.pt)')
    p.add_argument('--scratch', action='store_true', help='Initialize random weights instead of --init')
    p.add_argument('--resume', action='store_true', help='Resume from <out>/last.pt')

    # Surgery options
    p.add_argument('--surgery-ffn', type=int, default=0, help='Prune FFN width (e.g. 2688) via ridge fit')
    p.add_argument('--surgery-smolgen', type=int, default=0, help='Graft zero-init Smolgen with C channels (e.g. 32)')
    p.add_argument('--surgery-rel-bias', action='store_true', help='Graft zero-init 2D attention bias per head')
    p.add_argument('--surgery-drop-layers', help='Comma-separated 0-indexed layers to drop (e.g. 9,11)')
    p.add_argument('--dropout', type=float, default=None,
                   help='Override residual dropout inside Transformer blocks (default: keep checkpoint value, or 0.0 for --scratch)')
    p.add_argument('--freeze-layers', help='Comma/range 0-indexed blocks to freeze (e.g. 0-7)')

    # Hardware & precision
    p.add_argument('--precision', choices=('fp8', 'bf16', 'fp16'), default=None)
    p.add_argument('--compile', dest='use_compile', action='store_true', default=True)
    p.add_argument('--no-compile', dest='use_compile', action='store_false')
    p.add_argument('--microbatch', type=int, default=64)
    p.add_argument('--effective-batch', type=int, default=2048)

    # Optimization & schedule
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--decay-fraction', type=float, default=0.20)
    p.add_argument('--min-lr-ratio', type=float, default=0.0)
    p.add_argument('--trunk-muon-lr', type=float, default=1.5e-4)
    p.add_argument('--qhead-muon-lr', type=float, default=3.0e-4)
    p.add_argument('--surgery-lr', type=float, default=3.0e-4)
    p.add_argument('--adam-lr', type=float, default=5.0e-5)
    p.add_argument('--muon-wd', type=float, default=0.02)
    p.add_argument('--adam-wd', type=float, default=0.01)
    p.add_argument('--label-smoothing', type=float, default=0.02)
    p.add_argument('--ema-decay', type=float, default=0.999)

    # Mixture & logging
    p.add_argument('--mixture', help='Override source weights, e.g. lichess_eval=0.5,lc0=0.3,syzygy_local=0.2')
    p.add_argument('--max-epochs', help='Override per-source epoch caps, e.g. syzygy_local=4,lichess_eval=2')
    p.add_argument('--validate-every', type=int, default=250)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--val-limit', type=int, default=2048)
    p.add_argument(
        '--val-score-mode',
        choices=('equal', 'mixture'),
        default='equal',
        help='How to aggregate per-source validation losses for best/best-ema selection',
    )
    p.add_argument(
        '--q-loss-weighting',
        choices=('uniform', 'policy'),
        default='uniform',
        help='Per-move Q-loss weighting during training (uniform or 0.5*policy+0.5*uniform)',
    )
    p.add_argument(
        '--val-ignore-puzzle-value',
        action='store_true',
        default=False,
        help='Ignore lichess_puzzles WDL value loss in validation checkpoint selection',
    )
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is not available in the active Python environment. '
            'Install CUDA PyTorch in .venv or activate a CUDA venv before training.'
        )

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True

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
        # Resolve dataset mixture & epoch caps
        manifest_path = args.data / 'manifest.json'
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        mix_weights = _parse_kv(args.mixture) or manifest.get('recommended_mixture') or {
            'lichess_eval': 0.42,
            'lc0': 0.30,
            'lichess_games': 0.12,
            'lichess_puzzles': 0.08,
            'syzygy_local': 0.08,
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

        last_path = out_dir / 'last.pt'
        resume_ckpt = None
        surgery_report = None

        if args.resume:
            if not last_path.exists():
                raise FileNotFoundError(f'--resume requested but {last_path} does not exist')
            resume_ckpt = torch.load(last_path, map_location='cpu', weights_only=False)
            model = NeuroChessModel(ModelConfig(**resume_ckpt['model_config']), QHeadConfig(**resume_ckpt['q_config'])).cuda()
            model.load_state_dict(resume_ckpt['model'], strict=True)
        elif args.scratch:
            cfg = ModelConfig(
                ffn_width=args.surgery_ffn,
                use_rel_bias=args.surgery_rel_bias,
                smolgen_channels=args.surgery_smolgen,
                dropout=args.dropout if args.dropout is not None else 0.0,
                history_free=True,
            )
            model = NeuroChessModel(cfg, QHeadConfig()).cuda()
        else:
            base = load_model(args.init, device='cuda', use_ema=args.init_ema)
            drop_layers = _parse_layers(args.surgery_drop_layers)
            if args.surgery_ffn or args.surgery_smolgen or args.surgery_rel_bias or drop_layers:
                _update_status('surgery')
                model, surgery_report = apply_surgery(
                    base,
                    ffn_width=args.surgery_ffn or None,
                    add_rel_bias=args.surgery_rel_bias,
                    smolgen_channels=args.surgery_smolgen,
                    drop_layers=drop_layers,
                    dropout=args.dropout if args.dropout is not None else base.config.dropout,
                    device='cuda',
                )
                _write_json_atomic(out_dir / 'surgery-report.json', surgery_report)
                print(f'Surgery applied: {json.dumps(surgery_report["heldout_calibration_fidelity"])}', flush=True)
                del base
            else:
                model = base

        apply_dropout_override(model, args.dropout)

        freeze_ids = set(_parse_layers(args.freeze_layers))
        if freeze_ids:
            for i, blk in enumerate(model.blocks):
                if i in freeze_ids:
                    blk.requires_grad_(False)

        if args.precision == 'fp8':
            fp8_count = convert_blocks_to_fp8(model)

        muon, adam, opt_counts = make_local_optimizers(
            model,
            trunk_muon_lr=args.trunk_muon_lr,
            qhead_muon_lr=args.qhead_muon_lr,
            surgery_lr=args.surgery_lr,
            adam_lr=args.adam_lr,
            muon_wd=args.muon_wd,
            adam_wd=args.adam_wd,
            fused_adam=True,
            ns_dtype=torch.bfloat16 if cap >= (8, 0) else torch.float16,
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
            if ema_state is not None and resume_ckpt.get('ema'):
                for k, v in resume_ckpt['ema'].items():
                    if k in ema_state:
                        ema_state[k] = v.to(device='cuda', dtype=torch.float32)
            torch.set_rng_state(resume_ckpt['torch_rng'])
            if resume_ckpt.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all(resume_ckpt['cuda_rng'])
            del resume_ckpt

        if args.use_compile:
            fullgraph = args.precision != 'fp8'
            model.encode_squares = _CompiledTrainEncoder(model, args.microbatch, fullgraph=fullgraph)

        val_sets = {
            src: rows
            for src in sorted(mixture.pools)
            if (rows := choose_validation_rows(args.data, src, args.val_limit)) is not None
        }

        run_info = dict(
            gpu=torch.cuda.get_device_name(0),
            capability=list(cap),
            precision=args.precision,
            fp8_layers=fp8_count,
            compiled=args.use_compile,
            microbatch=args.microbatch,
            effective_batch=args.effective_batch,
            steps=args.steps,
            params_total=sum(p.numel() for p in model.parameters()),
            params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            optimizer_groups=opt_counts,
            sources={n: dict(rows=pool.total, weight=mixture.base_weights[n], max_epochs=pool.max_epochs)
                     for n, pool in mixture.pools.items()},
            q_loss_weighting=args.q_loss_weighting,
            val_ignore_puzzle_value=bool(args.val_ignore_puzzle_value),
            model_config=asdict(model.config),
        )
        _write_json_atomic(out_dir / 'run.json', run_info)
        print(json.dumps(run_info, indent=2), flush=True)

        ignore_val_sources = ('lichess_puzzles',) if args.val_ignore_puzzle_value else ()

        def _run_validation(cur_step: int):
            nonlocal best_val_score, best_ema_score
            if not val_sets:
                return
            prev_phase = current_phase
            _update_status('validating')
            report = {}
            for src, rows in val_sets.items():
                res = evaluate_source(model, rows, src, args.microbatch, amp_dtype)
                report[src] = res
            mean_score = compute_val_score(
                report,
                mixture.base_weights,
                mode=args.val_score_mode,
                ignore_value_sources=ignore_val_sources,
            )
            rec = dict(step=cur_step, score=mean_score, score_mode=args.val_score_mode, sources=report, at=time.time())
            if mean_score < best_val_score:
                best_val_score = mean_score
                atomic_torch_save(_export_lean_checkpoint(model), out_dir / 'best.pt')
                rec['new_best'] = True

            ema_mean = None
            if ema_state is not None:
                saved_params = {n: p.detach().clone() for n, p in model.named_parameters() if n in ema_state}
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in ema_state:
                            p.copy_(ema_state[n].to(p.dtype))
                ema_report = {}
                for src, rows in val_sets.items():
                    res = evaluate_source(model, rows, src, args.microbatch, amp_dtype)
                    ema_report[src] = res
                ema_mean = compute_val_score(
                    ema_report,
                    mixture.base_weights,
                    mode=args.val_score_mode,
                    ignore_value_sources=ignore_val_sources,
                )
                rec['ema_score'] = ema_mean
                rec['ema_sources'] = ema_report
                if ema_mean < best_ema_score:
                    best_ema_score = ema_mean
                    atomic_torch_save(_export_lean_checkpoint(model), out_dir / 'best-ema.pt')
                    rec['new_best_ema'] = True
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in saved_params:
                            p.copy_(saved_params[n])
                del saved_params

            with (out_dir / 'validation.jsonl').open('a') as f:
                f.write(json.dumps(rec) + '\n')
            if ema_mean is not None:
                print(
                    f'[val step={cur_step}] score={mean_score:.4f} best={best_val_score:.4f} '
                    f'| ema={ema_mean:.4f} best_ema={best_ema_score:.4f} ({args.val_score_mode})',
                    flush=True,
                )
            else:
                print(f'[val step={cur_step}] score={mean_score:.4f} best={best_val_score:.4f}', flush=True)
            _update_status(prev_phase)

        def _save_resume(next_batch):
            prev_phase = current_phase
            _update_status('saving')
            payload = dict(
                architecture=model.architecture,
                model_config=asdict(model.config),
                q_config=asdict(model.q_head.config),
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                muon=muon.state_dict() if muon is not None else None,
                adam=adam.state_dict() if adam is not None else None,
                scaler=scaler.state_dict() if scaler.is_enabled() else None,
                ema={k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None,
                mixture=mixture.state(),
                pending=next_batch,
                step=step,
                presentations=presentations,
                best_val_score=best_val_score,
                best_ema_score=best_ema_score,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
            )
            atomic_torch_save(payload, last_path)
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
                print(
                    f'\n[signal {signum}] Graceful stop requested — finishing current step and saving last.pt...',
                    flush=True,
                )
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        recent_step_secs: deque[float] = deque(maxlen=25)
        session_steps = 0

        try:
            while step < args.steps and not stop_requested:
                _update_status('compiling' if (args.use_compile and session_steps == 0) else 'training')
                t_wait = time.perf_counter()
                current = pending if pending is not None else future.result()
                wait_s = time.perf_counter() - t_wait
                pending = None
                future = prefetcher.submit()

                t_step = time.perf_counter()
                model.train()
                lr_mult = wsd_lr_multiplier(step, args.steps, args.warmup, args.decay_fraction, args.min_lr_ratio)
                for opt in optimizers:
                    for g in opt.param_groups:
                        g['lr'] = g['base_lr'] * lr_mult

                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)

                losses_acc = torch.zeros(3, device='cuda')
                for blk in current['blocks']:
                    b = {k: v.to('cuda', non_blocking=True) for k, v in blk['batch'].items()}
                    with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                        out = model.forward_train(b['tokens'], b['meta'], b['moves'])
                        terms = joint_terms(
                            out,
                            b,
                            label_smoothing=args.label_smoothing,
                            q_weighting=args.q_loss_weighting,
                        )
                        loss = weighted_loss(terms, b, current['denominators'])
                    scaler.scale(loss).backward()
                    losses_acc.add_(torch.stack([
                        (terms[h].detach() * b[h + '_weight']).sum() / max(current['denominators'][h], 1.0)
                        for h in ('policy', 'q', 'value')
                    ]))

                if not torch.isfinite(losses_acc).all():
                    raise FloatingPointError(f'Non-finite loss at step {step}')

                for opt in optimizers:
                    scaler.unscale_(opt)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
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
                    l_pol, l_q, l_val = losses_acc.cpu().tolist()
                    rec = dict(
                        step=step,
                        presentations=presentations,
                        at=time.time(),
                        pos_per_sec=round(args.effective_batch / max(step_s, 1e-6), 1),
                        step_seconds=round(step_s, 3),
                        data_wait_seconds=round(wait_s, 3),
                        lr_multiplier=round(lr_mult, 4),
                        grad_norm=round(grad_norm, 4),
                        total=round(l_pol + 0.5 * l_q + l_val, 4),
                        losses=dict(policy=round(l_pol, 4), q=round(l_q, 4), value=round(l_val, 4)),
                        epochs={n: round(pool.epoch_progress, 3) for n, pool in mixture.pools.items()},
                        peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    )
                    with (out_dir / 'metrics.jsonl').open('a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print(
                        f'step {step:5d}/{args.steps} | {rec["pos_per_sec"]:6.1f} pos/s | '
                        f'P={l_pol:.4f} Q={l_q:.4f} V={l_val:.4f} | g={grad_norm:.2f} | '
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
                    print(
                        f'[signal] Saved resumable checkpoint at step {step}. '
                        f'Resume with: .venv/bin/python -m scripts.train_local --data {args.data} --out {args.out} --resume',
                        flush=True,
                    )
                    return
                _update_status('training')
        finally:
            signal.signal(signal.SIGINT, orig_sigint)
            signal.signal(signal.SIGTERM, orig_sigterm)
            prefetcher.shutdown(wait=True)
            mixture.close()

        # Guarantee best.pt exists even if no validation split was present
        if not (out_dir / 'best.pt').exists():
            atomic_torch_save(_export_lean_checkpoint(model), out_dir / 'best.pt')
        eta_seconds = 0.0
        _update_status('completed')
        print(f'Training finished at step {step}. Checkpoints under {out_dir}', flush=True)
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
