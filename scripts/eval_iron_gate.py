#!/usr/bin/env python3
"""Evaluate PyTorch checkpoints, TensorRT plans, and Lc0 BT4 on the Iron Gate benchmark."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Callable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.dataset import DTYPE
from neurochess.model import load_model


def load_iron_gate(gate_path: Path) -> tuple[np.ndarray, list[dict]]:
    """Load ``gate.npy`` and optional ``gate_meta.jsonl`` from a gate directory or file."""
    p = Path(gate_path)
    npy_path = (p / 'gate.npy') if p.is_dir() else p
    meta_path = (p / 'gate_meta.jsonl') if p.is_dir() else p.with_name('gate_meta.jsonl')
    if not npy_path.exists():
        raise FileNotFoundError(f'Iron Gate array not found: {npy_path}')
    rows = np.load(npy_path, allow_pickle=False)
    if rows.dtype != DTYPE:
        raise ValueError(f'Expected DTYPE in {npy_path}, got {rows.dtype}')
    if meta_path.exists():
        meta = [json.loads(line) for line in meta_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    else:
        meta = [
            dict(index=i, bucket='all', piece_count=int((rows[i]['tokens'] > 0).sum()))
            for i in range(len(rows))
        ]
    return rows, meta


def compute_q_prior_logits(
    policy_logits: np.ndarray,
    q_vals: np.ndarray,
    legal_counts: np.ndarray,
    beta: float = 2.0,
) -> np.ndarray:
    """Compute MCTS root Q-guided priors ``p_logit + beta * (Q - E_p[Q])``."""
    fused = np.full_like(policy_logits, -1e9, dtype=np.float32)
    for i in range(len(policy_logits)):
        n = int(legal_counts[i])
        if n <= 0:
            continue
        logits = policy_logits[i, :n].astype(np.float64)
        mx = float(logits.max())
        ex = np.exp(np.clip(logits - mx, -80.0, 0.0))
        probs = ex / max(1e-12, float(ex.sum()))
        qv = np.clip(q_vals[i, :n].astype(np.float64), -1.0, 1.0)
        mean_q = float((probs * qv).sum())
        fused[i, :n] = (logits + float(beta) * (qv - mean_q)).astype(np.float32)
    return fused


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    mx = float(logits.max())
    ex = np.exp(np.clip(logits.astype(np.float64) - mx, -80.0, 0.0))
    s = float(ex.sum())
    return ex / s if s > 0.0 else np.full_like(logits, 1.0 / len(logits), dtype=np.float64)


def _aggregate_records(recs: list[dict]) -> dict:
    if not recs:
        return {}
    out: dict[str, float | int | None] = {'positions': len(recs)}
    for key in (
        'policy_top1',
        'policy_top3',
        'policy_ce',
        'policy_kl',
        'in_top5_rate',
        'policy_regret',
        'blunder_rate_15',
        'q_prior_regret',
        'q_prior_blunder_rate_15',
        'q_mae',
        'q_pair_acc',
        'value_mae',
        'value_brier',
    ):
        vals = [r[key] for r in recs if r.get(key) is not None]
        out[key] = float(sum(vals) / len(vals)) if vals else None
    pr = out['policy_regret'] or 0.0
    qr = out['q_prior_regret'] if out['q_prior_regret'] is not None else pr
    vm = out['value_mae'] or 0.0
    qm = out['q_mae'] or 0.0
    out['composite_score'] = float(pr + 0.5 * qr + 0.5 * vm + 0.5 * qm)
    return out


def evaluate_predictions_on_gate(
    gate_rows: np.ndarray,
    gate_meta: list[dict],
    policy_logits: np.ndarray,
    q_preds: np.ndarray | None,
    wdl_logits: np.ndarray,
    q_prior_beta: float = 2.0,
) -> dict:
    """Score model predictions against Stockfish MultiPV=5 targets overall and per bucket."""
    n_pos = len(gate_rows)
    legal_counts = (gate_rows['moves'] >= 0).sum(-1)
    fused_logits = (
        compute_q_prior_logits(policy_logits, q_preds, legal_counts, beta=q_prior_beta)
        if q_preds is not None
        else None
    )

    all_recs: list[dict] = []
    by_bucket: dict[str, list[dict]] = defaultdict(list)

    for i in range(n_pos):
        row = gate_rows[i]
        n = int(legal_counts[i])
        bucket = str(gate_meta[i].get('bucket', 'all')) if i < len(gate_meta) else 'all'

        sf_pol = np.clip(row['policy'][:n].astype(np.float64), 0.0, None)
        sf_pol_sum = float(sf_pol.sum())
        if sf_pol_sum > 0.0:
            sf_pol /= sf_pol_sum
        else:
            sf_pol = np.full(n, 1.0 / max(1, n), dtype=np.float64)

        qm = row['qmask'][:n].astype(bool)
        sf_q = row['q'][:n].astype(np.float64)
        best_q = float(sf_q[qm].max()) if qm.any() else 0.0
        min_q = float(sf_q[qm].min()) if qm.any() else -1.0
        fallback_q = max(-1.0, min_q - 0.05)

        p_logits = policy_logits[i, :n].astype(np.float64)
        p_probs = _softmax_1d(p_logits)
        top1_move = int(np.argmax(p_logits))
        top3_moves = set(int(x) for x in np.argsort(-p_logits)[:min(3, n)])
        best_sf_moves = set(int(x) for x in np.flatnonzero(qm & (sf_q >= best_q - 1e-4)))
        if not best_sf_moves:
            best_sf_moves = {int(np.argmax(sf_pol))}

        pol_ce = float(-(sf_pol * np.log(np.clip(p_probs, 1e-12, 1.0))).sum())
        sf_ent = float(-(sf_pol * np.log(np.clip(sf_pol, 1e-12, 1.0))).sum())
        pol_kl = max(0.0, pol_ce - sf_ent)
        in_top5 = bool(qm[top1_move]) if qm.any() else True
        pred_sf_q = float(sf_q[top1_move]) if qm[top1_move] else fallback_q
        pol_regret = max(0.0, best_q - pred_sf_q) if qm.any() else 0.0

        qp_regret: float | None = None
        qp_blunder: float | None = None
        if fused_logits is not None:
            qp_top1 = int(np.argmax(fused_logits[i, :n]))
            qp_sf_q = float(sf_q[qp_top1]) if qm[qp_top1] else fallback_q
            qp_regret = max(0.0, best_q - qp_sf_q) if qm.any() else 0.0
            qp_blunder = float(qp_regret >= 0.15)

        q_mae: float | None = None
        q_pair_acc: float | None = None
        if q_preds is not None and qm.any():
            qp = np.clip(q_preds[i, :n].astype(np.float64), -1.0, 1.0)
            q_mae = float(np.abs(qp[qm] - sf_q[qm]).mean())
            ann_slots = np.flatnonzero(qm)
            pairs_ok = 0
            pairs_tot = 0
            for a_idx in range(len(ann_slots)):
                sa = int(ann_slots[a_idx])
                for b_idx in range(a_idx + 1, len(ann_slots)):
                    sb = int(ann_slots[b_idx])
                    diff = float(sf_q[sa] - sf_q[sb])
                    if abs(diff) < 0.05:
                        continue
                    pairs_tot += 1
                    if (diff > 0 and qp[sa] > qp[sb]) or (diff < 0 and qp[sb] > qp[sa]):
                        pairs_ok += 1
            if pairs_tot > 0:
                q_pair_acc = float(pairs_ok / pairs_tot)

        sf_wdl = row['value'].astype(np.float64)
        pred_wdl = _softmax_1d(wdl_logits[i].astype(np.float64))
        val_mae = float(abs((pred_wdl[0] - pred_wdl[2]) - (sf_wdl[0] - sf_wdl[2])))
        val_brier = float(((pred_wdl - sf_wdl) ** 2).sum())

        rec = dict(
            policy_top1=float(top1_move in best_sf_moves),
            policy_top3=float(bool(best_sf_moves & top3_moves)),
            policy_ce=pol_ce,
            policy_kl=pol_kl,
            in_top5_rate=float(in_top5),
            policy_regret=pol_regret,
            blunder_rate_15=float(pol_regret >= 0.15),
            q_prior_regret=qp_regret,
            q_prior_blunder_rate_15=qp_blunder,
            q_mae=q_mae,
            q_pair_acc=q_pair_acc,
            value_mae=val_mae,
            value_brier=val_brier,
        )
        all_recs.append(rec)
        by_bucket[bucket].append(rec)

    return dict(
        overall=_aggregate_records(all_recs),
        buckets={b: _aggregate_records(recs) for b, recs in sorted(by_bucket.items())},
    )


@torch.inference_mode()
def run_pytorch_model(
    model: torch.nn.Module,
    gate_rows: np.ndarray,
    *,
    batch_size: int = 64,
    num_loops: int | None = None,
    device: str = 'cuda',
    precision: str = 'bf16',
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = torch.device(device)
    model = model.to(dev).eval()
    amp_dtype = torch.bfloat16 if (precision == 'bf16' and dev.type == 'cuda') else torch.float32
    pol_parts, q_parts, wdl_parts = [], [], []
    is_looped = hasattr(model, 'unroll_for_export')

    for start in range(0, len(gate_rows), batch_size):
        chunk = gate_rows[start:start + batch_size]
        toks = torch.from_numpy(np.ascontiguousarray(chunk['tokens'])).to(dev)
        metas = torch.from_numpy(np.ascontiguousarray(chunk['meta'])).to(dev)
        mvs = torch.from_numpy(np.ascontiguousarray(chunk['moves'].astype(np.int32))).to(dev)
        ctx = torch.autocast('cuda', dtype=amp_dtype) if (dev.type == 'cuda' and amp_dtype != torch.float32) else torch.autocast('cpu', enabled=False)
        with ctx:
            if is_looped and num_loops is not None:
                p, q, w = model(toks, metas, mvs, num_loops=int(num_loops))
            else:
                p, q, w = model(toks, metas, mvs)
        pol_parts.append(p.float().cpu().numpy())
        q_parts.append(q.float().cpu().numpy())
        wdl_parts.append(w.float().cpu().numpy())

    return np.concatenate(pol_parts, 0), np.concatenate(q_parts, 0), np.concatenate(wdl_parts, 0)


class _TrtRunner:
    """Lightweight TensorRT runner for NeuroChess `.plan` files."""

    def __init__(self, plan_path: Path):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(plan_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Failed to deserialize TensorRT plan: {plan_path}')
        self.context = self.engine.create_execution_context()
        profile_shape = self.engine.get_tensor_profile_shape('tokens', 0)
        self.max_batch = int(profile_shape[2][0])
        self._tok = torch.empty((self.max_batch, 64), dtype=torch.int32, device='cuda')
        self._meta = torch.empty((self.max_batch, 12), dtype=torch.float32, device='cuda')
        self._moves = torch.empty((self.max_batch, 256), dtype=torch.int32, device='cuda')
        self._pol = torch.empty((self.max_batch, 256), dtype=torch.float32, device='cuda')
        self._q = torch.empty((self.max_batch, 256), dtype=torch.float32, device='cuda')
        self._wdl = torch.empty((self.max_batch, 3), dtype=torch.float32, device='cuda')

    def run_batch(self, tokens_i32: torch.Tensor, meta_f32: torch.Tensor, moves_i32: torch.Tensor):
        bs = int(tokens_i32.shape[0])
        self._tok[:bs].copy_(tokens_i32)
        self._meta[:bs].copy_(meta_f32)
        self._moves[:bs].copy_(moves_i32)
        self.context.set_input_shape('tokens', (bs, 64))
        self.context.set_input_shape('meta', (bs, 12))
        self.context.set_input_shape('moves', (bs, 256))
        self.context.set_tensor_address('tokens', self._tok[:bs].data_ptr())
        self.context.set_tensor_address('meta', self._meta[:bs].data_ptr())
        self.context.set_tensor_address('moves', self._moves[:bs].data_ptr())
        self.context.set_tensor_address('policy', self._pol[:bs].data_ptr())
        self.context.set_tensor_address('q', self._q[:bs].data_ptr())
        self.context.set_tensor_address('wdl_logits', self._wdl[:bs].data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if not self.context.execute_async_v3(stream):
            raise RuntimeError('TensorRT execute_async_v3 failed')
        return self._pol[:bs], self._q[:bs], self._wdl[:bs]

    def close(self):
        self.context = None
        self.engine = None
        self.runtime = None
        torch.cuda.empty_cache()


def run_trt_plan(plan_path: Path, gate_rows: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    runner = _TrtRunner(plan_path)
    eff_bs = min(batch_size, runner.max_batch)
    pol_parts, q_parts, wdl_parts = [], [], []
    try:
        for start in range(0, len(gate_rows), eff_bs):
            chunk = gate_rows[start:start + eff_bs]
            tok = torch.from_numpy(np.ascontiguousarray(chunk['tokens'].astype(np.int32))).cuda()
            meta = torch.from_numpy(np.ascontiguousarray(chunk['meta'].astype(np.float32))).cuda()
            mvs = torch.from_numpy(np.ascontiguousarray(chunk['moves'].astype(np.int32))).cuda()
            p, q, w = runner.run_batch(tok, meta, mvs)
            torch.cuda.synchronize()
            pol_parts.append(p.cpu().numpy().copy())
            q_parts.append(q.cpu().numpy().copy())
            wdl_parts.append(w.cpu().numpy().copy())
    finally:
        runner.close()
    return np.concatenate(pol_parts, 0), np.concatenate(q_parts, 0), np.concatenate(wdl_parts, 0)


def run_lc0_bt4_plan(lc0_plan_path: Path, gate_rows: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, None, np.ndarray]:
    from neurochess.lc0_teacher import Lc0TensorRTTeacher
    from scripts.distill_bt4_shards import build_move_id_to_lc0_lut, encode_rows_to_lc0_planes, extract_row_bt4_policy

    teacher = Lc0TensorRTTeacher(lc0_plan_path)
    lut = build_move_id_to_lc0_lut()
    n_pos = len(gate_rows)
    pol_logits = np.full((n_pos, 256), -1e9, dtype=np.float32)
    wdl_logits = np.zeros((n_pos, 3), dtype=np.float32)
    try:
        for start in range(0, n_pos, batch_size):
            chunk = gate_rows[start:start + batch_size]
            planes = encode_rows_to_lc0_planes(chunk['tokens'], chunk['meta'])
            p_vecs, w_vecs, _ = teacher.evaluate_planes(planes)
            for i in range(len(chunk)):
                row = chunk[i]
                probs, n_legal = extract_row_bt4_policy(
                    row['tokens'], row['moves'], p_vecs[i], lut, teacher.policy_is_probs
                )
                if n_legal > 0:
                    pol_logits[start + i, :n_legal] = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)
                wdl_logits[start + i] = np.log(np.clip(w_vecs[i], 1e-8, 1.0)).astype(np.float32)
    finally:
        teacher.close()
    return pol_logits, None, wdl_logits


def benchmark_throughput(
    step_fn: Callable[[int], None],
    batch_sizes: Sequence[int] = (1, 16, 32),
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, dict[str, float]]:
    """Measure GPU inference latency (median, P95 ms) and throughput (pos/s) per batch size."""
    results: dict[str, dict[str, float]] = {}
    for bs in batch_sizes:
        for _ in range(warmup):
            step_fn(bs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dts: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            step_fn(bs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dts.append((time.perf_counter() - t0) * 1000.0)
        med_ms = statistics.median(dts)
        p95_ms = float(np.percentile(dts, 95))
        pos_s = float(bs / (med_ms / 1000.0))
        results[str(bs)] = dict(
            batch=int(bs),
            median_ms=round(med_ms, 3),
            p95_ms=round(p95_ms, 3),
            pos_per_sec=round(pos_s, 1),
        )
    return results


def _print_report(label: str, metrics: dict, bench: dict | None = None):
    ov = metrics['overall']
    print(f'\n=== Iron Gate Report: {label} ({ov["positions"]} pos) ===')
    print(
        f'  composite={ov["composite_score"]:.4f} | top1={ov["policy_top1"]*100:.2f}% '
        f'top3={ov["policy_top3"]*100:.2f}% in_top5={ov["in_top5_rate"]*100:.2f}% | '
        f'pol_regret={ov["policy_regret"]:.4f} blunder15={ov["blunder_rate_15"]*100:.2f}%'
    )
    qp_str = f'{ov["q_prior_regret"]:.4f}' if ov['q_prior_regret'] is not None else 'N/A'
    qm_str = f'{ov["q_mae"]:.4f}' if ov['q_mae'] is not None else 'N/A'
    qa_str = f'{ov["q_pair_acc"]*100:.2f}%' if ov['q_pair_acc'] is not None else 'N/A'
    print(
        f'  q_prior_regret={qp_str} | q_mae={qm_str} q_pair_acc={qa_str} | '
        f'val_mae={ov["value_mae"]:.4f} val_brier={ov["value_brier"]:.4f}'
    )
    for b_name, b_m in metrics['buckets'].items():
        qp_b = f'{b_m["q_prior_regret"]:.4f}' if b_m['q_prior_regret'] is not None else '  N/A '
        print(
            f'  [{b_name:<12} n={b_m["positions"]:3d}] top1={b_m["policy_top1"]*100:5.1f}% '
            f'pol_regret={b_m["policy_regret"]:.4f} qp_regret={qp_b} '
            f'val_mae={b_m["value_mae"]:.4f}'
        )
    if bench:
        b_str = ', '.join(
            f'bs={v["batch"]}: {v["pos_per_sec"]:.1f} pos/s (med={v["median_ms"]:.2f}ms)'
            for v in bench.values()
        )
        print(f'  Throughput: {b_str}')


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate', type=Path, required=True, help='Iron Gate directory or gate.npy path')
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument('--model', type=Path, help='PyTorch checkpoint (.pt)')
    grp.add_argument('--plan', type=Path, help='NeuroChess TensorRT .plan')
    grp.add_argument('--lc0-plan', type=Path, help='Lc0 BT4 TensorRT .plan')
    p.add_argument('--ema', action='store_true')
    p.add_argument('--loops', default=None, help='Comma-separated loop counts for V4 PyTorch sweep (e.g. 1,2,4,8)')
    p.add_argument('--precision', choices=('bf16', 'fp32'), default='bf16')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--q-prior-beta', type=float, default=2.0)
    p.add_argument('--bench-batches', default='1,16,32', help='Comma-separated batch sizes (empty to skip)')
    p.add_argument('--bench-iters', type=int, default=40)
    p.add_argument('--out-json', type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    gate_rows, gate_meta = load_iron_gate(args.gate)
    bench_batches = [int(x) for x in args.bench_batches.split(',') if x.strip()] if args.bench_batches else []
    payload: dict = {'gate': str(args.gate), 'results': {}}

    if args.model is not None:
        model = load_model(args.model, 'cuda' if torch.cuda.is_available() else 'cpu', use_ema=args.ema)
        loop_list: list[int | None] = (
            [int(x) for x in args.loops.split(',') if x.strip()]
            if (args.loops and hasattr(model, 'unroll_for_export'))
            else [None]
        )
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        for k in loop_list:
            tag = args.model.name if k is None else f'{args.model.name}@loops={k}'
            pol, q, wdl = run_pytorch_model(
                model, gate_rows, batch_size=args.batch_size, num_loops=k, device=dev, precision=args.precision
            )
            metrics = evaluate_predictions_on_gate(gate_rows, gate_meta, pol, q, wdl, q_prior_beta=args.q_prior_beta)
            bench = None
            if bench_batches and dev == 'cuda':
                amp_dtype = torch.bfloat16 if args.precision == 'bf16' else torch.float32
                is_looped = hasattr(model, 'unroll_for_export')
                max_b = max(bench_batches)
                tok_b = torch.from_numpy(np.ascontiguousarray(gate_rows[:max_b]['tokens'])).cuda()
                meta_b = torch.from_numpy(np.ascontiguousarray(gate_rows[:max_b]['meta'])).cuda()
                mv_b = torch.from_numpy(np.ascontiguousarray(gate_rows[:max_b]['moves'].astype(np.int32))).cuda()

                @torch.inference_mode()
                def _step(bs: int):
                    t_s = tok_b[:bs] if bs <= len(tok_b) else tok_b[:1].expand(bs, -1)
                    m_s = meta_b[:bs] if bs <= len(meta_b) else meta_b[:1].expand(bs, -1)
                    v_s = mv_b[:bs] if bs <= len(mv_b) else mv_b[:1].expand(bs, -1)
                    with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                        if is_looped and k is not None:
                            model(t_s, m_s, v_s, num_loops=k)
                        else:
                            model(t_s, m_s, v_s)

                bench = benchmark_throughput(_step, bench_batches, iters=args.bench_iters)
            payload['results'][tag] = dict(metrics=metrics, throughput=bench)
            _print_report(tag, metrics, bench)

    elif args.plan is not None:
        pol, q, wdl = run_trt_plan(args.plan, gate_rows, batch_size=args.batch_size)
        metrics = evaluate_predictions_on_gate(gate_rows, gate_meta, pol, q, wdl, q_prior_beta=args.q_prior_beta)
        bench = None
        if bench_batches:
            runner = _TrtRunner(args.plan)
            valid_bs = [b for b in bench_batches if b <= runner.max_batch]
            try:
                tok_b = torch.from_numpy(np.ascontiguousarray(gate_rows[:runner.max_batch]['tokens'].astype(np.int32))).cuda()
                meta_b = torch.from_numpy(np.ascontiguousarray(gate_rows[:runner.max_batch]['meta'].astype(np.float32))).cuda()
                mv_b = torch.from_numpy(np.ascontiguousarray(gate_rows[:runner.max_batch]['moves'].astype(np.int32))).cuda()

                def _trt_step(bs: int):
                    t_s = tok_b[:bs] if bs <= len(tok_b) else tok_b[:1].expand(bs, -1).contiguous()
                    m_s = meta_b[:bs] if bs <= len(meta_b) else meta_b[:1].expand(bs, -1).contiguous()
                    v_s = mv_b[:bs] if bs <= len(mv_b) else mv_b[:1].expand(bs, -1).contiguous()
                    runner.run_batch(t_s, m_s, v_s)

                bench = benchmark_throughput(_trt_step, valid_bs, iters=args.bench_iters)
            finally:
                runner.close()
        payload['results'][args.plan.name] = dict(metrics=metrics, throughput=bench)
        _print_report(args.plan.name, metrics, bench)

    elif args.lc0_plan is not None:
        pol, q, wdl = run_lc0_bt4_plan(args.lc0_plan, gate_rows, batch_size=max(64, args.batch_size))
        metrics = evaluate_predictions_on_gate(gate_rows, gate_meta, pol, q, wdl, q_prior_beta=args.q_prior_beta)
        bench = None
        if bench_batches:
            from neurochess.lc0_teacher import Lc0TensorRTTeacher
            from scripts.distill_bt4_shards import encode_rows_to_lc0_planes

            teacher = Lc0TensorRTTeacher(args.lc0_plan)
            try:
                max_b = min(teacher.max_batch, max(bench_batches))
                planes_all = encode_rows_to_lc0_planes(gate_rows[:max_b]['tokens'], gate_rows[:max_b]['meta'])
                valid_bs = [b for b in bench_batches if b <= teacher.max_batch]

                def _lc0_step(bs: int):
                    pl = planes_all[:bs] if bs <= len(planes_all) else np.repeat(planes_all[:1], bs, axis=0)
                    teacher.evaluate_planes(pl)

                bench = benchmark_throughput(_lc0_step, valid_bs, iters=args.bench_iters)
            finally:
                teacher.close()
        payload['results'][args.lc0_plan.name] = dict(metrics=metrics, throughput=bench)
        _print_report(args.lc0_plan.name, metrics, bench)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
