"""Weight-preserving architecture surgery for NeuroChessModel.

Supports:
1. Structured FFN width pruning with ridge-regression output compensation.
2. Dropping redundant middle Transformer layers (0-indexed).
3. Zero-initialized grafting of 2D relative position attention bias and
   Lc0-style dynamic Smolgen bias (exact identity at Step 0, non-zero
   gradients starting on Step 1).
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np
import torch
from torch import nn

from .encoding import encode_inputs
from .ffn_pruning import prune_ffn
from .model import ModelConfig, NeuroChessModel

DEFAULT_CALIBRATION = Path(__file__).with_name('calibration.fen')


def _load_calibration_tensors(path: Path, device: torch.device, limit: int = 512):
    fens = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()][:limit]
    rows = [encode_inputs(chess.Board(fen)) for fen in fens]
    tokens = np.stack([r[0] for r in rows])
    meta = np.stack([r[1] for r in rows])
    moves = np.stack([r[2] for r in rows])
    return tokens, meta, moves


@torch.inference_mode()
def measure_fidelity(reference: NeuroChessModel, candidate: NeuroChessModel,
                     tokens_np: np.ndarray, meta_np: np.ndarray, moves_np: np.ndarray,
                     device: torch.device, batch_size: int = 64) -> dict:
    """Measure output divergence between parent and surgically modified model."""
    reference.eval()
    candidate.eval()
    toks = torch.as_tensor(tokens_np, device=device)
    metas = torch.as_tensor(meta_np, device=device)
    mvs = torch.as_tensor(moves_np, device=device)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def _run(m):
        ps, qs, vs = [], [], []
        ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
        with ctx:
            for start in range(0, len(toks), batch_size):
                p, q, v = m(toks[start:start + batch_size], metas[start:start + batch_size],
                            mvs[start:start + batch_size])
                ps.append(p.float())
                qs.append(q.float())
                vs.append(v.float())
        return torch.cat(ps), torch.cat(qs), torch.cat(vs)

    p0, q0, v0 = _run(reference)
    p1, q1, v1 = _run(candidate)
    prob0 = p0.softmax(-1)
    prob1 = p1.softmax(-1)
    wdl0 = v0.softmax(-1)
    wdl1 = v1.softmax(-1)
    val0 = wdl0[:, 0] - wdl0[:, 2]
    val1 = wdl1[:, 0] - wdl1[:, 2]
    legal = mvs >= 0

    kl = (prob0 * (prob0.clamp_min(1e-12).log() - prob1.clamp_min(1e-12).log())).sum(-1).mean().item()
    top1_agree = (p0.argmax(-1) == p1.argmax(-1)).float().mean().item()
    value_mae = (val0 - val1).abs().mean().item()
    q_mae = ((q0 - q1).abs() * legal).sum().item() / max(int(legal.sum().item()), 1)
    return dict(
        positions=len(toks),
        policy_kl=float(kl),
        top1_agree=float(top1_agree),
        value_mae=float(value_mae),
        q_mae=float(q_mae),
    )


def apply_surgery(
    model: NeuroChessModel,
    *,
    ffn_width: int | None = None,
    add_rel_bias: bool = False,
    smolgen_channels: int = 0,
    drop_layers: list[int] | tuple[int, ...] | None = None,
    dropout: float = 0.0,
    calibration_path: str | Path | None = None,
    device: torch.device | str = 'cuda',
) -> tuple[NeuroChessModel, dict]:
    """Transform an existing NeuroChessModel while preserving trained knowledge."""
    dev = torch.device(device)
    cal_path = Path(calibration_path) if calibration_path else DEFAULT_CALIBRATION
    tok_np, meta_np, mv_np = _load_calibration_tensors(cal_path, dev, limit=512)
    fit_batch = (tok_np[:256], meta_np[:256], mv_np[:256])
    eval_slice = slice(256, len(tok_np)) if len(tok_np) > 256 else slice(0, len(tok_np))

    parent = model.to(dev).eval()
    work = copy.deepcopy(parent).to(dev).eval()
    params_before = sum(p.numel() for p in parent.parameters())

    cur_ffn = work.blocks[0].ff[0].out_features
    if ffn_width is not None and ffn_width > 0:
        if ffn_width < cur_ffn:
            prune_ffn(work, fit_batch, dev, ffn_width)
        elif ffn_width > cur_ffn:
            raise ValueError(f'Cannot expand FFN width from {cur_ffn} to {ffn_width} via pruning')
    else:
        ffn_width = work.config.ffn_width

    drop_set = sorted(set(drop_layers or ()))
    if any(i < 0 or i >= len(work.blocks) for i in drop_set):
        raise ValueError(f'drop_layers indices out of range for {len(work.blocks)} layers: {drop_set}')
    kept_indices = [i for i in range(len(work.blocks)) if i not in drop_set]
    if not kept_indices:
        raise ValueError('Cannot drop all Transformer layers')
    if drop_set:
        work.blocks = nn.ModuleList([work.blocks[i] for i in kept_indices])

    new_cfg = ModelConfig(
        width=work.config.width,
        layers=len(kept_indices),
        heads=work.config.heads,
        head_width=work.config.head_width,
        history_free=work.config.history_free,
        ffn_width=int(ffn_width) if ffn_width else 0,
        use_rel_bias=bool(work.config.use_rel_bias or add_rel_bias),
        smolgen_channels=int(smolgen_channels or work.config.smolgen_channels),
        dropout=float(dropout),
    )

    upgraded = NeuroChessModel(new_cfg, work.q_head.config).to(dev)
    missing, unexpected = upgraded.load_state_dict(work.state_dict(), strict=False)
    if unexpected:
        raise RuntimeError(f'Unexpected state_dict keys during surgery: {unexpected}')
    allowed_new = ('rel_bias', 'smolgen.', 'smolgen_weight')
    disallowed = [k for k in missing if not (k == 'smolgen_weight' or any(tok in k for tok in allowed_new))]
    if disallowed:
        raise RuntimeError(f'Missing non-surgery weights after transfer: {disallowed}')

    fidelity = measure_fidelity(
        parent,
        upgraded,
        tok_np[eval_slice],
        meta_np[eval_slice],
        mv_np[eval_slice],
        dev,
    )
    params_after = sum(p.numel() for p in upgraded.parameters())
    report = dict(
        parent_config=asdict(parent.config),
        new_config=asdict(new_cfg),
        dropped_layers=drop_set,
        params_before=params_before,
        params_after=params_after,
        newly_grafted_keys=missing,
        heldout_calibration_fidelity=fidelity,
    )
    del work
    return upgraded, report
