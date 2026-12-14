"""Relaxed Recursive Transformer initialization from a pretrained V3/V4 teacher.

Converts a deep non-recursive Transformer (e.g., 16-layer V3) into a compact
Prelude–Recurrent Core (with per-loop SVD LoRA)–Coda looped student, supporting
both same-width conversion (ICLR 2025, arXiv:2410.20672) and width-compressed
conversion via activation-covariance PCA subspace projection.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np
import torch
from torch import nn

from .encoding import encode_inputs
from .looped_model import (
    LoopedModelConfig,
    LoopedNeuroChessModel,
    LoopLoRALinear,
    RecurrentBlock,
)
from .model import NeuroChessModel, QHeadConfig
from .surgery import DEFAULT_CALIBRATION, measure_fidelity


def _spaced_indices(start: int, end_inclusive: int, count: int) -> list[int]:
    if count <= 0:
        return []
    if count == 1:
        return [int(end_inclusive)]
    return [
        int(round(start + i * (end_inclusive - start) / float(count - 1)))
        for i in range(count)
    ]


def compute_teacher_layer_map(teacher_layers: int, config: LoopedModelConfig) -> dict:
    """Map teacher layer indices to student ``prelude``, ``core`` (per loop), and ``coda``."""
    p = config.prelude_layers
    c = config.core_layers
    k = config.default_loops
    d = config.coda_layers

    if teacher_layers == 16 and k == 4:
        if (p, c, d) == (2, 3, 2):
            core_map = [[2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]]
            return dict(
                prelude_map=[0, 1],
                core_map=core_map,
                coda_map=[14, 15],
                stage_teacher_layers=[grp[-1] for grp in core_map],
                coda_teacher_layer=15,
            )
        if (p, c, d) == (1, 3, 1):
            core_map = [[2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]]
            return dict(
                prelude_map=[0],
                core_map=core_map,
                coda_map=[15],
                stage_teacher_layers=[grp[-1] for grp in core_map],
                coda_teacher_layer=15,
            )
        if (p, c, d) == (1, 2, 1):
            core_map = [[2, 3], [5, 6], [9, 10], [12, 13]]
            return dict(
                prelude_map=[0],
                core_map=core_map,
                coda_map=[15],
                stage_teacher_layers=[grp[-1] for grp in core_map],
                coda_teacher_layer=15,
            )

    prelude_map = [min(i, teacher_layers - 1) for i in range(p)]
    coda_start = max(0, teacher_layers - d)
    coda_map = [min(teacher_layers - 1, coda_start + i) for i in range(d)]
    mid_lo = min(p, max(0, coda_start - 1))
    mid_hi = max(mid_lo, coda_start - 1)
    flat_core = _spaced_indices(mid_lo, mid_hi, k * c)
    core_map = [flat_core[t * c:(t + 1) * c] for t in range(k)]
    return dict(
        prelude_map=prelude_map,
        core_map=core_map,
        coda_map=coda_map,
        stage_teacher_layers=[grp[-1] for grp in core_map],
        coda_teacher_layer=teacher_layers - 1,
    )


def _load_cal_tensors(path: Path, limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fens = [line.strip() for line in path.read_text().splitlines() if line.strip()][:limit]
    rows = [encode_inputs(chess.Board(fen)) for fen in fens]
    return (
        np.stack([r[0] for r in rows]),
        np.stack([r[1] for r in rows]),
        np.stack([r[2] for r in rows]),
    )


@torch.inference_mode()
def compute_teacher_pca_basis(
    teacher: NeuroChessModel,
    tokens_np: np.ndarray,
    meta_np: np.ndarray,
    target_width: int,
    device: torch.device,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, float]:
    """Compute orthonormal PCA projection ``P`` of shape ``(d_teacher, target_width)``.

    Uses the uncentered second-moment covariance across all intermediate residual states so
    ``x_student = x_teacher @ P`` preserves residual norms without shifting origins.
    """
    d_t = teacher.config.width
    if target_width > d_t:
        raise ValueError(f'Student width ({target_width}) exceeds teacher width ({d_t})')
    if target_width == d_t:
        return torch.eye(d_t, dtype=torch.float32, device=device), 1.0

    teacher.eval()
    cov = torch.zeros((d_t, d_t), dtype=torch.float64, device=device)
    total_tokens = 0
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, len(tokens_np), chunk_size):
        toks = torch.as_tensor(tokens_np[start:start + chunk_size], device=device)
        metas = torch.as_tensor(meta_np[start:start + chunk_size], device=device)
        ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
        with ctx:
            m = metas * teacher.history_mask if teacher.config.history_free else metas
            x = teacher.piece(toks.long()) + teacher.rank(teacher.squares // 8) + teacher.file(teacher.squares % 8)
            x = x + teacher.meta(m.float()).unsqueeze(1)
            blocks = teacher.blocks
            for blk in blocks:
                x = blk(x, teacher.smolgen_weight) if teacher.smolgen_weight is not None else blk(x)
                xf = x.reshape(-1, d_t).to(torch.float64)
                cov.add_(xf.T @ xf)
                total_tokens += xf.shape[0]

    cov /= max(1, total_tokens)
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals_desc = evals[idx].clamp_min(0.0)
    basis = evecs[:, idx[:target_width]].to(torch.float32)
    explained = float(evals_desc[:target_width].sum() / evals_desc.sum().clamp_min(1e-12))
    return basis, explained


@torch.no_grad()
def decompose_shared_and_lora(
    weights: list[torch.Tensor],
    rank: int,
    alpha: float,
    share_init: str = 'mean',
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Decompose ``K`` matrices into ``W_base + (alpha/r) * B_t @ A_t`` via truncated SVD."""
    if not weights:
        raise ValueError('weights must be non-empty')
    stacked = torch.stack([w.detach().float() for w in weights], dim=0)
    k, out_dim, in_dim = stacked.shape

    if share_init == 'mean':
        w_base = stacked.mean(dim=0)
    elif share_init == 'first':
        w_base = stacked[0].clone()
    elif share_init == 'middle':
        w_base = stacked[k // 2].clone()
    else:
        raise ValueError(f'Unsupported share_init: {share_init!r}')

    if rank <= 0:
        errs = [
            float((stacked[t] - w_base).norm() / stacked[t].norm().clamp_min(1e-12))
            for t in range(k)
        ]
        return (
            w_base,
            torch.zeros((k, 0, in_dim), dtype=torch.float32, device=w_base.device),
            torch.zeros((k, out_dim, 0), dtype=torch.float32, device=w_base.device),
            sum(errs) / len(errs),
        )

    scale = float(alpha) / float(rank)
    lora_a = torch.zeros((k, rank, in_dim), dtype=torch.float32, device=w_base.device)
    lora_b = torch.zeros((k, out_dim, rank), dtype=torch.float32, device=w_base.device)
    errs: list[float] = []

    for t in range(k):
        dw = stacked[t] - w_base
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        r_eff = min(rank, int(s.numel()))
        root = torch.sqrt((s[:r_eff] / scale).clamp_min(0.0))
        b_t = u[:, :r_eff] * root[None, :]
        a_t = root[:, None] * vh[:r_eff, :]
        lora_b[t, :, :r_eff] = b_t
        lora_a[t, :r_eff, :] = a_t
        recon = w_base + scale * (lora_b[t] @ lora_a[t])
        errs.append(float((stacked[t] - recon).norm() / stacked[t].norm().clamp_min(1e-12)))

    return w_base, lora_a, lora_b, sum(errs) / len(errs)


def _project_layernorm(src: nn.LayerNorm, dst: nn.LayerNorm, basis: torch.Tensor):
    if basis.shape[0] == basis.shape[1]:
        dst.weight.copy_(src.weight.detach())
        dst.bias.copy_(src.bias.detach())
        return
    p_f = basis.float()
    gamma = src.weight.detach().float()
    beta = src.bias.detach().float()
    g_s = (p_f.square() * gamma[:, None]).sum(0)
    b_s = p_f.T @ beta
    dst.weight.copy_(g_s.to(dst.weight.dtype))
    dst.bias.copy_(b_s.to(dst.bias.dtype))


def _select_head_and_dim_indices(
    t_blocks: list[nn.Module],
    heads_s: int,
    head_dim_s: int,
    heads_t: int,
    head_dim_t: int,
    basis: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Select aligned attention heads and per-head channel indices using mean energy across blocks."""
    d_t = basis.shape[0]
    p_f = basis.float()
    if heads_s == heads_t and head_dim_s == head_dim_t and d_t == basis.shape[1]:
        h_idx = torch.arange(heads_s, device=basis.device)
        return h_idx, [torch.arange(head_dim_s, device=basis.device) for _ in range(heads_s)]

    head_energy = torch.zeros(heads_t, dtype=torch.float32, device=basis.device)
    chan_energy = torch.zeros((heads_t, head_dim_t), dtype=torch.float32, device=basis.device)
    for blk in t_blocks:
        w_out = blk.out.weight.detach().float().view(d_t, heads_t, head_dim_t)
        w_out_p = torch.einsum('sd,dhc->shc', p_f.T, w_out)
        w_qkv = blk.qkv.weight.detach().float().view(3, heads_t, head_dim_t, d_t)
        w_qkv_p = torch.einsum('thcd,ds->thcs', w_qkv, p_f)
        ce = w_out_p.norm(dim=0) * w_qkv_p.norm(dim=(0, 3))
        chan_energy += ce
        head_energy += ce.sum(dim=-1)

    if heads_s <= heads_t:
        sel_heads = torch.argsort(head_energy, descending=True)[:heads_s].sort().values
    else:
        sel_heads = torch.arange(heads_s, device=basis.device) % heads_t

    per_head_dims: list[torch.Tensor] = []
    for h in sel_heads.tolist():
        if head_dim_s == head_dim_t:
            per_head_dims.append(torch.arange(head_dim_t, device=basis.device))
        elif head_dim_s < head_dim_t:
            per_head_dims.append(torch.argsort(chan_energy[h], descending=True)[:head_dim_s].sort().values)
        else:
            per_head_dims.append(torch.arange(head_dim_s, device=basis.device) % head_dim_t)
    return sel_heads, per_head_dims


def _extract_projected_attn(
    t_blk: nn.Module,
    basis: torch.Tensor,
    sel_heads: torch.Tensor,
    per_head_dims: list[torch.Tensor],
    heads_t: int,
    head_dim_t: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    d_t = basis.shape[0]
    p_f = basis.float()
    w_qkv = t_blk.qkv.weight.detach().float().view(3, heads_t, head_dim_t, d_t)
    w_out = t_blk.out.weight.detach().float().view(d_t, heads_t, head_dim_t)

    q_chunks, k_chunks, v_chunks, o_chunks = [], [], [], []
    for h, d_idx in zip(sel_heads.tolist(), per_head_dims):
        q_h = w_qkv[0, h, d_idx] @ p_f
        k_h = w_qkv[1, h, d_idx] @ p_f
        v_h = w_qkv[2, h, d_idx] @ p_f
        o_h = p_f.T @ w_out[:, h, d_idx]
        q_chunks.append(q_h)
        k_chunks.append(k_h)
        v_chunks.append(v_h)
        o_chunks.append(o_h)

    qkv_s = torch.cat([torch.cat(q_chunks, dim=0), torch.cat(k_chunks, dim=0), torch.cat(v_chunks, dim=0)], dim=0)
    out_s = torch.cat(o_chunks, dim=1)
    rb = getattr(t_blk, 'rel_bias', None)
    rb_s = rb.detach().float()[:, sel_heads] if rb is not None else None
    return qkv_s, out_s, rb_s


def _select_ffn_indices(t_blocks: list[nn.Module], ffn_s: int, basis: torch.Tensor) -> torch.Tensor:
    ffn_t = t_blocks[0].ff[0].out_features
    if ffn_s == ffn_t and basis.shape[0] == basis.shape[1]:
        return torch.arange(ffn_t, device=basis.device)
    p_f = basis.float()
    energy = torch.zeros(ffn_t, dtype=torch.float32, device=basis.device)
    for blk in t_blocks:
        w1 = blk.ff[0].weight.detach().float() @ p_f
        b1 = blk.ff[0].bias.detach().float()
        w2 = p_f.T @ blk.ff[2].weight.detach().float()
        energy += w2.norm(dim=0) * (w1.norm(dim=1) + b1.abs())
    if ffn_s <= ffn_t:
        return torch.argsort(energy, descending=True)[:ffn_s].sort().values
    return torch.arange(ffn_s, device=basis.device) % ffn_t


def _extract_projected_ffn(
    t_blk: nn.Module,
    basis: torch.Tensor,
    ffn_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p_f = basis.float()
    w1 = t_blk.ff[0].weight.detach().float()[ffn_idx] @ p_f
    b1 = t_blk.ff[0].bias.detach().float()[ffn_idx]
    w2 = p_f.T @ t_blk.ff[2].weight.detach().float()[:, ffn_idx]
    b2 = p_f.T @ t_blk.ff[2].bias.detach().float()
    return w1, b1, w2, b2


def _assign_linear_or_lora(
    mod: nn.Module,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor] | None,
    rank: int,
    alpha: float,
    share_init: str,
) -> float:
    if isinstance(mod, LoopLoRALinear):
        w_base, la, lb, err = decompose_shared_and_lora(weights, rank=rank, alpha=alpha, share_init=share_init)
        mod.base.weight.copy_(w_base.to(mod.base.weight.dtype))
        if mod.base.bias is not None and biases is not None:
            mod.base.bias.copy_(torch.stack([b.float() for b in biases]).mean(0).to(mod.base.bias.dtype))
        if mod.lora_A is not None and mod.lora_B is not None:
            slots = min(mod.num_slots, la.shape[0])
            mod.lora_A[:slots].copy_(la[:slots].to(mod.lora_A.dtype))
            mod.lora_B[:slots].copy_(lb[:slots].to(mod.lora_B.dtype))
        return err
    assert isinstance(mod, nn.Linear)
    w_mean = torch.stack([w.float() for w in weights]).mean(0)
    mod.weight.copy_(w_mean.to(mod.weight.dtype))
    if mod.bias is not None and biases is not None:
        mod.bias.copy_(torch.stack([b.float() for b in biases]).mean(0).to(mod.bias.dtype))
    return 0.0


def _copy_smolgen(
    t_blocks: list[nn.Module],
    dst_block: RecurrentBlock,
    basis: torch.Tensor,
    sel_heads: torch.Tensor,
    same_smol_shape: bool,
):
    if dst_block.smolgen is None or any(getattr(b, 'smolgen', None) is None for b in t_blocks):
        return
    p_f = basis.float()
    ch_s = dst_block.smolgen.compress.out_features
    comp_w = torch.stack([b.smolgen.compress.weight.detach().float()[:ch_s] @ p_f for b in t_blocks]).mean(0)
    dst_block.smolgen.compress.weight.copy_(comp_w.to(dst_block.smolgen.compress.weight.dtype))

    if same_smol_shape:
        fc1_w = torch.stack([b.smolgen.fc1.weight.detach().float() for b in t_blocks]).mean(0)
        fc1_b = torch.stack([b.smolgen.fc1.bias.detach().float() for b in t_blocks]).mean(0)
        n1_w = torch.stack([b.smolgen.norm1.weight.detach().float() for b in t_blocks]).mean(0)
        n1_b = torch.stack([b.smolgen.norm1.bias.detach().float() for b in t_blocks]).mean(0)
        dst_block.smolgen.fc1.weight.copy_(fc1_w.to(dst_block.smolgen.fc1.weight.dtype))
        dst_block.smolgen.fc1.bias.copy_(fc1_b.to(dst_block.smolgen.fc1.bias.dtype))
        dst_block.smolgen.norm1.weight.copy_(n1_w.to(dst_block.smolgen.norm1.weight.dtype))
        dst_block.smolgen.norm1.bias.copy_(n1_b.to(dst_block.smolgen.norm1.bias.dtype))

        factors = dst_block.smolgen.factors
        heads_t = t_blocks[0].heads
        fc2_ws = []
        fc2_bs = []
        for b in t_blocks:
            w = b.smolgen.fc2.weight.detach().float().view(heads_t, factors, -1)[sel_heads]
            bias = b.smolgen.fc2.bias.detach().float().view(heads_t, factors)[sel_heads]
            fc2_ws.append(w.reshape(len(sel_heads) * factors, -1))
            fc2_bs.append(bias.reshape(-1))
        dst_block.smolgen.fc2.weight.copy_(torch.stack(fc2_ws).mean(0).to(dst_block.smolgen.fc2.weight.dtype))
        dst_block.smolgen.fc2.bias.copy_(torch.stack(fc2_bs).mean(0).to(dst_block.smolgen.fc2.bias.dtype))
    # When compressed, keep smolgen.fc2 zero-initialized so Step-0 bias is 0 and Step-1 receives gradients.


@torch.no_grad()
def init_looped_from_teacher(
    teacher: NeuroChessModel,
    config: LoopedModelConfig,
    q_config: QHeadConfig | None = None,
    *,
    calibration_path: str | Path | None = None,
    device: torch.device | str = 'cuda',
    share_init: str = 'mean',
    calibration_limit: int = 256,
) -> tuple[LoopedNeuroChessModel, dict, torch.Tensor]:
    """Initialize a ``LoopedNeuroChessModel`` from a trained V3 ``NeuroChessModel``.

    Performs PCA subspace projection when ``config.width < teacher.config.width`` and
    Relaxed Recursive SVD decomposition across the ``K = config.default_loops`` core loops.
    """
    dev = torch.device(device)
    teacher = teacher.to(dev).eval()
    cal_path = Path(calibration_path) if calibration_path else DEFAULT_CALIBRATION
    tok_np, meta_np, mv_np = _load_cal_tensors(cal_path, limit=calibration_limit)
    half = max(1, len(tok_np) // 2)
    fit_tok, fit_meta = tok_np[:half], meta_np[:half]
    eval_sl = slice(half, len(tok_np)) if len(tok_np) > 1 else slice(0, len(tok_np))

    basis, pca_explained = compute_teacher_pca_basis(teacher, fit_tok, fit_meta, config.width, dev)
    p_f = basis.float()
    layer_map = compute_teacher_layer_map(len(teacher.blocks), config)

    student = LoopedNeuroChessModel(config, q_config).to(dev)
    d_t, d_s = teacher.config.width, config.width
    heads_t = teacher.config.heads
    hd_t = d_t // heads_t
    hd_s = d_s // config.heads

    # 1. Input embeddings
    student.piece.weight.copy_((teacher.piece.weight.detach().float() @ p_f).to(student.piece.weight.dtype))
    student.rank.weight.copy_((teacher.rank.weight.detach().float() @ p_f).to(student.rank.weight.dtype))
    student.file.weight.copy_((teacher.file.weight.detach().float() @ p_f).to(student.file.weight.dtype))
    student.meta.weight.copy_((p_f.T @ teacher.meta.weight.detach().float()).to(student.meta.weight.dtype))
    student.meta.bias.copy_((p_f.T @ teacher.meta.bias.detach().float()).to(student.meta.bias.dtype))

    # 2. Smolgen global spatial basis
    same_smol = (
        teacher.smolgen_weight is not None
        and student.smolgen_weight is not None
        and teacher.smolgen_weight.shape == student.smolgen_weight.shape
        and teacher.blocks[0].smolgen is not None
        and teacher.blocks[0].smolgen.compress.out_features == config.smolgen_channels
        and teacher.blocks[0].smolgen.fc1.out_features == config.smolgen_hidden
    )
    if teacher.smolgen_weight is not None and student.smolgen_weight is not None:
        if same_smol:
            student.smolgen_weight.copy_(teacher.smolgen_weight.detach())
        else:
            u_sw, s_sw, vh_sw = torch.linalg.svd(teacher.smolgen_weight.detach().float(), full_matrices=False)
            f_s = min(config.smolgen_factors, s_sw.numel())
            sw = torch.zeros_like(student.smolgen_weight, dtype=torch.float32)
            sw[:f_s] = (u_sw[:f_s, :f_s] @ torch.diag(s_sw[:f_s]) @ vh_sw[:f_s])
            student.smolgen_weight.copy_(sw.to(student.smolgen_weight.dtype))

    # 3. Prelude blocks (1-to-1 copy/projection)
    for dst_idx, src_idx in enumerate(layer_map['prelude_map']):
        t_blk = teacher.blocks[src_idx]
        s_blk = student.prelude[dst_idx]
        _project_layernorm(t_blk.norm1, s_blk.norm1, p_f)
        _project_layernorm(t_blk.norm2, s_blk.norm2, p_f)
        sel_h, hd_idxs = _select_head_and_dim_indices([t_blk], config.heads, hd_s, heads_t, hd_t, p_f)
        qkv_w, out_w, rb_w = _extract_projected_attn(t_blk, p_f, sel_h, hd_idxs, heads_t, hd_t)
        s_blk.qkv.weight.copy_(qkv_w.to(s_blk.qkv.weight.dtype))
        s_blk.out.weight.copy_(out_w.to(s_blk.out.weight.dtype))
        if s_blk.rel_bias is not None and rb_w is not None:
            s_blk.rel_bias.copy_(rb_w.to(s_blk.rel_bias.dtype))
        _copy_smolgen([t_blk], s_blk, p_f, sel_h, same_smol)

        ffn_idx = _select_ffn_indices([t_blk], config.ffn_width, p_f)
        w1, b1, w2, b2 = _extract_projected_ffn(t_blk, p_f, ffn_idx)
        if config.ffn_type == 'gelu':
            s_blk.ff[0].weight.copy_(w1.to(s_blk.ff[0].weight.dtype))
            s_blk.ff[0].bias.copy_(b1.to(s_blk.ff[0].bias.dtype))
            s_blk.ff[2].weight.copy_(w2.to(s_blk.ff[2].weight.dtype))
            s_blk.ff[2].bias.copy_(b2.to(s_blk.ff[2].bias.dtype))
        else:
            s_blk.ff_gate.weight.copy_(w1.to(s_blk.ff_gate.weight.dtype))
            s_blk.ff_gate.bias.copy_(b1.to(s_blk.ff_gate.bias.dtype))
            s_blk.ff_up.weight.copy_(w1.to(s_blk.ff_up.weight.dtype))
            s_blk.ff_up.bias.copy_(b1.to(s_blk.ff_up.bias.dtype))
            s_blk.ff_down.weight.copy_(w2.to(s_blk.ff_down.weight.dtype))
            s_blk.ff_down.bias.copy_(b2.to(s_blk.ff_down.bias.dtype))

    # 4. Recurrent Core blocks (shared base + per-loop SVD LoRA + per-loop norms/rel_bias)
    recon_errors: dict[str, float] = {}
    for l_idx in range(config.core_layers):
        t_indices = [layer_map['core_map'][t][l_idx] for t in range(config.default_loops)]
        t_group = [teacher.blocks[i] for i in t_indices]
        s_blk = student.core[l_idx]

        # Norms
        for t in range(len(s_blk.norm1) if isinstance(s_blk.norm1, nn.ModuleList) else 0):
            t_blk = t_group[min(t, len(t_group) - 1)]
            _project_layernorm(t_blk.norm1, s_blk.norm1[t], p_f)
            _project_layernorm(t_blk.norm2, s_blk.norm2[t], p_f)
        if isinstance(s_blk.norm1, nn.LayerNorm):
            _project_layernorm(t_group[0].norm1, s_blk.norm1, p_f)
            _project_layernorm(t_group[0].norm2, s_blk.norm2, p_f)

        # Attention + rel_bias across loops
        sel_h, hd_idxs = _select_head_and_dim_indices(t_group, config.heads, hd_s, heads_t, hd_t, p_f)
        qkvs, outs, rbs = [], [], []
        for t_blk in t_group:
            qw, ow, rbw = _extract_projected_attn(t_blk, p_f, sel_h, hd_idxs, heads_t, hd_t)
            qkvs.append(qw)
            outs.append(ow)
            if rbw is not None:
                rbs.append(rbw)

        recon_errors[f'core.{l_idx}.qkv'] = _assign_linear_or_lora(
            s_blk.qkv, qkvs, None, config.lora_rank, config.lora_alpha, share_init
        )
        recon_errors[f'core.{l_idx}.out'] = _assign_linear_or_lora(
            s_blk.out, outs, None, config.lora_rank, config.lora_alpha, share_init
        )
        if s_blk.rel_bias is not None and rbs:
            if s_blk.rel_bias.ndim == 5:
                for t in range(s_blk.rel_bias.shape[0]):
                    src_rb = rbs[min(t, len(rbs) - 1)]
                    s_blk.rel_bias[t].copy_(src_rb.to(s_blk.rel_bias.dtype))
            else:
                s_blk.rel_bias.copy_(torch.stack(rbs).mean(0).to(s_blk.rel_bias.dtype))
        _copy_smolgen(t_group, s_blk, p_f, sel_h, same_smol)

        # FFN across loops (aligned neuron selection!)
        ffn_idx = _select_ffn_indices(t_group, config.ffn_width, p_f)
        w1s, b1s, w2s, b2s = [], [], [], []
        for t_blk in t_group:
            w1, b1, w2, b2 = _extract_projected_ffn(t_blk, p_f, ffn_idx)
            w1s.append(w1)
            b1s.append(b1)
            w2s.append(w2)
            b2s.append(b2)
        if config.ffn_type == 'gelu':
            recon_errors[f'core.{l_idx}.ff0'] = _assign_linear_or_lora(
                s_blk.ff[0], w1s, b1s, config.lora_rank, config.lora_alpha, share_init
            )
            recon_errors[f'core.{l_idx}.ff2'] = _assign_linear_or_lora(
                s_blk.ff[2], w2s, b2s, config.lora_rank, config.lora_alpha, share_init
            )
        else:
            recon_errors[f'core.{l_idx}.ff_gate'] = _assign_linear_or_lora(
                s_blk.ff_gate, w1s, b1s, config.lora_rank, config.lora_alpha, share_init
            )
            recon_errors[f'core.{l_idx}.ff_up'] = _assign_linear_or_lora(
                s_blk.ff_up, w1s, b1s, config.lora_rank, config.lora_alpha, share_init
            )
            recon_errors[f'core.{l_idx}.ff_down'] = _assign_linear_or_lora(
                s_blk.ff_down, w2s, b2s, config.lora_rank, config.lora_alpha, share_init
            )

    # 5. Coda blocks (1-to-1 copy/projection)
    for dst_idx, src_idx in enumerate(layer_map['coda_map']):
        t_blk = teacher.blocks[src_idx]
        s_blk = student.coda[dst_idx]
        _project_layernorm(t_blk.norm1, s_blk.norm1, p_f)
        _project_layernorm(t_blk.norm2, s_blk.norm2, p_f)
        sel_h, hd_idxs = _select_head_and_dim_indices([t_blk], config.heads, hd_s, heads_t, hd_t, p_f)
        qkv_w, out_w, rb_w = _extract_projected_attn(t_blk, p_f, sel_h, hd_idxs, heads_t, hd_t)
        s_blk.qkv.weight.copy_(qkv_w.to(s_blk.qkv.weight.dtype))
        s_blk.out.weight.copy_(out_w.to(s_blk.out.weight.dtype))
        if s_blk.rel_bias is not None and rb_w is not None:
            s_blk.rel_bias.copy_(rb_w.to(s_blk.rel_bias.dtype))
        _copy_smolgen([t_blk], s_blk, p_f, sel_h, same_smol)

        ffn_idx = _select_ffn_indices([t_blk], config.ffn_width, p_f)
        w1, b1, w2, b2 = _extract_projected_ffn(t_blk, p_f, ffn_idx)
        if config.ffn_type == 'gelu':
            s_blk.ff[0].weight.copy_(w1.to(s_blk.ff[0].weight.dtype))
            s_blk.ff[0].bias.copy_(b1.to(s_blk.ff[0].bias.dtype))
            s_blk.ff[2].weight.copy_(w2.to(s_blk.ff[2].weight.dtype))
            s_blk.ff[2].bias.copy_(b2.to(s_blk.ff[2].bias.dtype))
        else:
            s_blk.ff_gate.weight.copy_(w1.to(s_blk.ff_gate.weight.dtype))
            s_blk.ff_gate.bias.copy_(b1.to(s_blk.ff_gate.bias.dtype))
            s_blk.ff_up.weight.copy_(w1.to(s_blk.ff_up.weight.dtype))
            s_blk.ff_up.bias.copy_(b1.to(s_blk.ff_up.bias.dtype))
            s_blk.ff_down.weight.copy_(w2.to(s_blk.ff_down.weight.dtype))
            s_blk.ff_down.bias.copy_(b2.to(s_blk.ff_down.bias.dtype))

    # 6. Final norm + Policy / Value / Q heads
    _project_layernorm(teacher.norm, student.norm, p_f)

    hw_t = teacher.config.head_width
    hw_s = config.head_width
    if hw_s == hw_t and d_s == d_t:
        hw_idx = torch.arange(hw_t, device=dev)
        v_idx = torch.arange(hw_t, device=dev)
    else:
        src_p = teacher.source.weight.detach().float() @ p_f
        dst_p = teacher.destination.weight.detach().float() @ p_f
        act_w = teacher.action[1].weight.detach().float()
        hw_energy = act_w.abs().sum(0) * (
            src_p.norm(dim=1) + dst_p.norm(dim=1) + teacher.promotion.weight.detach().float().norm(dim=0)
        )
        hw_idx = torch.argsort(hw_energy, descending=True)[:hw_s].sort().values if hw_s <= hw_t else (
            torch.arange(hw_s, device=dev) % hw_t
        )
        val0_p = teacher.value[0].weight.detach().float() @ p_f
        val2_w = teacher.value[2].weight.detach().float()
        v_energy = val2_w.abs().sum(0) * val0_p.norm(dim=1)
        v_idx = torch.argsort(v_energy, descending=True)[:hw_s].sort().values if hw_s <= hw_t else (
            torch.arange(hw_s, device=dev) % hw_t
        )

    student.source.weight.copy_((teacher.source.weight.detach().float()[hw_idx] @ p_f).to(student.source.weight.dtype))
    student.source.bias.copy_(teacher.source.bias.detach()[hw_idx])
    student.destination.weight.copy_((teacher.destination.weight.detach().float()[hw_idx] @ p_f).to(student.destination.weight.dtype))
    student.destination.bias.copy_(teacher.destination.bias.detach()[hw_idx])
    student.promotion.weight.copy_(teacher.promotion.weight.detach()[:, hw_idx])
    student.action[1].weight.copy_(teacher.action[1].weight.detach()[:, hw_idx])
    student.action[1].bias.copy_(teacher.action[1].bias.detach())

    student.value[0].weight.copy_((teacher.value[0].weight.detach().float()[v_idx] @ p_f).to(student.value[0].weight.dtype))
    student.value[0].bias.copy_(teacher.value[0].bias.detach()[v_idx])
    student.value[2].weight.copy_(teacher.value[2].weight.detach()[:, v_idx])
    student.value[2].bias.copy_(teacher.value[2].bias.detach())

    # Q-head transfer
    tq = teacher.q_head
    sq = student.q_head
    qd_t = tq.config.width
    qd_s = sq.config.width
    if qd_s == qd_t and sq.config.bins == tq.config.bins:
        q_idx = torch.arange(qd_t, device=dev)
    else:
        q_src_p = tq.source.weight.detach().float() @ p_f
        q_dst_p = tq.destination.weight.detach().float() @ p_f
        q_energy = q_src_p.norm(dim=1) + q_dst_p.norm(dim=1) + tq.key.weight.detach().float().norm(dim=1)
        q_idx = torch.argsort(q_energy, descending=True)[:qd_s].sort().values if qd_s <= qd_t else (
            torch.arange(qd_s, device=dev) % qd_t
        )

    sq.source.weight.copy_((tq.source.weight.detach().float()[q_idx] @ p_f).to(sq.source.weight.dtype))
    sq.source.bias.copy_(tq.source.bias.detach()[q_idx])
    sq.destination.weight.copy_((tq.destination.weight.detach().float()[q_idx] @ p_f).to(sq.destination.weight.dtype))
    sq.destination.bias.copy_(tq.destination.bias.detach()[q_idx])
    sq.promotion.weight.copy_(tq.promotion.weight.detach()[:, q_idx])
    sq.global_context.weight.copy_((tq.global_context.weight.detach().float()[q_idx] @ p_f).to(sq.global_context.weight.dtype))
    sq.global_context.bias.copy_(tq.global_context.bias.detach()[q_idx])
    sq.key.weight.copy_((tq.key.weight.detach().float()[q_idx] @ p_f).to(sq.key.weight.dtype))
    sq.value.weight.copy_((tq.value.weight.detach().float()[q_idx] @ p_f).to(sq.value.weight.dtype))
    sq.query_norm.weight.copy_(tq.query_norm.weight.detach()[q_idx])
    sq.query_norm.bias.copy_(tq.query_norm.bias.detach()[q_idx])

    if qd_s == qd_t and sq.config.bins == tq.config.bins:
        sq.refine.load_state_dict(tq.refine.state_dict())
        sq.histogram.load_state_dict(tq.histogram.state_dict())
        sq.rank.load_state_dict(tq.rank.state_dict())
        sq.scalar.load_state_dict(tq.scalar.state_dict())
    else:
        cat_idx = torch.cat([q_idx, qd_t + q_idx])
        r1_w = tq.refine[1].weight.detach()[:, cat_idx]
        r_hidden_energy = (
            tq.refine[3].weight.detach().float().abs().sum(0)
            * r1_w.float().norm(dim=1)
        )
        r_hid_idx = torch.argsort(r_hidden_energy, descending=True)[:2 * qd_s].sort().values if 2 * qd_s <= r1_w.shape[0] else (
            torch.arange(2 * qd_s, device=dev) % r1_w.shape[0]
        )
        sq.refine[0].weight.copy_(tq.refine[0].weight.detach()[cat_idx])
        sq.refine[0].bias.copy_(tq.refine[0].bias.detach()[cat_idx])
        sq.refine[1].weight.copy_(r1_w[r_hid_idx])
        sq.refine[1].bias.copy_(tq.refine[1].bias.detach()[r_hid_idx])
        sq.refine[3].weight.copy_(tq.refine[3].weight.detach()[q_idx][:, r_hid_idx])
        sq.refine[3].bias.copy_(tq.refine[3].bias.detach()[q_idx])
        if sq.config.bins == tq.config.bins:
            sq.histogram.weight.copy_(tq.histogram.weight.detach()[:, q_idx])
            sq.histogram.bias.copy_(tq.histogram.bias.detach())
        sq.rank.weight.copy_(tq.rank.weight.detach()[:, q_idx])
        sq.rank.bias.copy_(tq.rank.bias.detach())
        sq.scalar.weight.copy_(tq.scalar.weight.detach()[:, q_idx])
        sq.scalar.bias.copy_(tq.scalar.bias.detach())

    fidelity = measure_fidelity(
        teacher,
        student.eval(),
        tok_np[eval_sl],
        meta_np[eval_sl],
        mv_np[eval_sl],
        dev,
    )
    report = dict(
        teacher_config=asdict(teacher.config),
        student_config=asdict(config),
        layer_map=layer_map,
        share_init=share_init,
        pca_explained_variance=pca_explained,
        svd_reconstruction_error=recon_errors,
        mean_svd_reconstruction_error=sum(recon_errors.values()) / max(1, len(recon_errors)),
        heldout_calibration_fidelity=fidelity,
        param_summary=student.param_summary(),
    )
    return student, report, basis
