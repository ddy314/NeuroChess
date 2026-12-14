"""Stage-aligned hidden-state + Policy/Q/WDL teacher distillation utilities for V4."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .looped_model import LoopedNeuroChessModel
from .model import NeuroChessModel


class TeacherExtractor:
    """Frozen single-pass teacher wrapper capturing intermediate residual states and head outputs."""

    def __init__(
        self,
        teacher: NeuroChessModel | LoopedNeuroChessModel,
        stage_layers: Sequence[int] = (4, 7, 10, 13),
        coda_layer: int = 15,
    ):
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.stage_layers = [int(i) for i in stage_layers]
        self.coda_layer = int(coda_layer)
        self.is_looped = isinstance(self.teacher, LoopedNeuroChessModel)
        self.width = int(self.teacher.config.width)

    @torch.no_grad()
    def extract(self, tokens: torch.Tensor, meta: torch.Tensor, moves: torch.Tensor) -> dict:
        t = self.teacher
        if self.is_looped:
            out = t.forward_train(tokens, meta, moves, return_loop_states=True)
            return dict(
                stage_hiddens=list(out['loop_states']),
                final_hidden=out['final_hidden'],
                policy=out['policy'],
                value=out['value'],
                q=out['q'],
                logits=out['logits'],
            )

        m = meta * t.history_mask if t.config.history_free else meta
        x = t.piece(tokens.long()) + t.rank(t.squares // 8) + t.file(t.squares % 8)
        x = x + t.meta(m.float()).unsqueeze(1)

        capture_set = set(self.stage_layers)
        captured: dict[int, torch.Tensor] = {}
        final_hidden = x
        for i, blk in enumerate(t.blocks):
            x = blk(x, t.smolgen_weight) if t.smolgen_weight is not None else blk(x)
            if i in capture_set:
                captured[i] = x
            if i == self.coda_layer:
                final_hidden = x

        normed = t.norm(x)
        heads = t.heads_from_squares(normed, moves)
        return dict(
            stage_hiddens=[captured[i] for i in self.stage_layers if i in captured],
            final_hidden=final_hidden,
            policy=heads['policy'],
            value=heads['value'],
            q=heads['q'],
            logits=heads['logits'],
        )


class HiddenProjectors(nn.Module):
    """Per-stage linear projections ``d_teacher -> d_student`` initialized from PCA basis."""

    def __init__(
        self,
        d_teacher: int,
        d_student: int,
        num_stages: int,
        include_final: bool = True,
        init_pca_basis: torch.Tensor | None = None,
    ):
        super().__init__()
        self.d_teacher = int(d_teacher)
        self.d_student = int(d_student)
        self.num_stages = int(num_stages)
        self.include_final = bool(include_final)
        total = self.num_stages + (1 if self.include_final else 0)
        self.projs = nn.ModuleList([
            nn.Linear(self.d_teacher, self.d_student, bias=False)
            for _ in range(total)
        ])
        self._init_weights(init_pca_basis)

    @torch.no_grad()
    def _init_weights(self, init_pca_basis: torch.Tensor | None):
        if init_pca_basis is not None:
            if init_pca_basis.shape != (self.d_teacher, self.d_student):
                raise ValueError(
                    f'Expected init_pca_basis shape {(self.d_teacher, self.d_student)}, '
                    f'got {tuple(init_pca_basis.shape)}'
                )
            w_init = init_pca_basis.detach().float().T.contiguous()
            for proj in self.projs:
                proj.weight.copy_(w_init.to(proj.weight.dtype))
        elif self.d_teacher == self.d_student:
            eye = torch.eye(self.d_student, dtype=torch.float32)
            for proj in self.projs:
                proj.weight.copy_(eye.to(proj.weight.dtype))


def stage_hidden_loss(
    student_loop_states: Sequence[torch.Tensor],
    teacher_stage_hiddens: Sequence[torch.Tensor],
    projectors: HiddenProjectors,
    *,
    student_final_hidden: torch.Tensor | None = None,
    teacher_final_hidden: torch.Tensor | None = None,
    cosine_weight: float = 0.25,
) -> torch.Tensor:
    """Scale-safe LayerNormed MSE + cosine distance across aligned loop stages and coda output."""
    pairs: list[tuple[torch.Tensor, torch.Tensor, nn.Linear]] = []
    n_stages = min(len(student_loop_states), len(teacher_stage_hiddens), projectors.num_stages)
    for t in range(n_stages):
        pairs.append((student_loop_states[t], teacher_stage_hiddens[t], projectors.projs[t]))
    if (
        projectors.include_final
        and student_final_hidden is not None
        and teacher_final_hidden is not None
        and len(projectors.projs) > projectors.num_stages
    ):
        pairs.append((student_final_hidden, teacher_final_hidden, projectors.projs[projectors.num_stages]))

    if not pairs:
        return torch.zeros((), device=student_loop_states[0].device if student_loop_states else 'cpu')

    total = pairs[0][0].sum() * 0.0
    d_s = pairs[0][0].shape[-1]
    for hs, ht, proj in pairs:
        ht_p = proj(ht.to(proj.weight.dtype))
        hs_n = F.layer_norm(hs.float(), (d_s,))
        ht_n = F.layer_norm(ht_p.float(), (d_s,))
        mse = F.mse_loss(hs_n, ht_n)
        cos = 1.0 - F.cosine_similarity(hs_n, ht_n, dim=-1).mean()
        total = total + mse + float(cosine_weight) * cos
    return total / float(len(pairs))


def teacher_output_distill_terms(
    student_out: dict[str, torch.Tensor],
    teacher_out: dict[str, torch.Tensor],
    legal_mask: torch.Tensor,
    temp: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Per-position legal-masked Policy KL, Value KL, and dense all-move Q distillation losses."""
    t_eff = max(1e-4, float(temp))
    s_pol = (student_out['policy'].float() / t_eff).masked_fill(~legal_mask, -1e9)
    t_pol = (teacher_out['policy'].float() / t_eff).masked_fill(~legal_mask, -1e9)
    p_t = t_pol.softmax(-1)
    lp_s = s_pol.log_softmax(-1)
    lp_t = p_t.clamp_min(1e-8).log()
    policy_kl = (t_eff * t_eff) * (p_t * (lp_t - lp_s)).sum(-1)

    v_t = teacher_out['value'].float().softmax(-1)
    lv_s = student_out['value'].float().log_softmax(-1)
    lv_t = v_t.clamp_min(1e-8).log()
    value_kl = (v_t * (lv_t - lv_s)).sum(-1)

    legal_f = legal_mask.float()
    legal_cnt = legal_f.sum(-1).clamp_min(1.0)
    q_huber = (F.smooth_l1_loss(student_out['q'].float(), teacher_out['q'].float(), reduction='none', beta=0.1) * legal_f).sum(-1) / legal_cnt
    if student_out['logits'].shape[-1] == teacher_out['logits'].shape[-1]:
        tq_p = teacher_out['logits'].float().softmax(-1)
        sq_lp = student_out['logits'].float().log_softmax(-1)
        q_kl = (tq_p * (tq_p.clamp_min(1e-8).log() - sq_lp)).sum(-1)
        q_kl_mean = (q_kl * legal_f).sum(-1) / legal_cnt
        q_distill = 0.5 * q_kl_mean + q_huber
    else:
        q_distill = q_huber

    return dict(
        policy_kl=policy_kl,
        value_kl=value_kl,
        q_distill=q_distill,
    )


def anneal_weight(base_weight: float, step: int, total_steps: int, decay_until: float) -> float:
    """Hold ``base_weight`` for ``0.5 * decay_until``, then cosine-anneal to ``0.0`` at ``decay_until``."""
    if base_weight <= 0.0 or decay_until <= 0.0:
        return 0.0
    frac = float(step) / float(max(1, total_steps))
    if frac >= decay_until:
        return 0.0
    hold = 0.5 * decay_until
    if frac <= hold:
        return float(base_weight)
    t = (frac - hold) / max(1e-8, decay_until - hold)
    return float(base_weight) * 0.5 * (1.0 + math.cos(math.pi * t))
