"""Batched Muon + companion AdamW optimizer for local NeuroChess training."""
from __future__ import annotations

from collections import defaultdict
import math

import torch
from torch import nn


def orthogonalize_batch(g: torch.Tensor, steps: int = 5, dtype: torch.dtype | None = None) -> torch.Tensor:
    if g.ndim != 3:
        raise ValueError('Expected 3D batched matrix tensor')
    if dtype is None:
        if g.is_cuda and torch.cuda.get_device_capability(g.device)[0] >= 8:
            dtype = torch.bfloat16
        elif g.is_cuda:
            dtype = torch.float16
        else:
            dtype = torch.float32
    x = (g.float() / g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).to(dtype)
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.mT
    for _ in range(steps):
        a = torch.bmm(x, x.mT)
        b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, b, x, beta=3.4445)
    return x.mT if transpose else x


class BatchedMuon(torch.optim.Optimizer):
    """Single-GPU Muon optimizer that batches equal-shaped 2D hidden matrices."""

    def __init__(self, params, lr: float = 2e-4, weight_decay: float = 0.02,
                 momentum: float = 0.95, ns_steps: int = 5, ns_dtype: torch.dtype | None = None):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))
        self.ns_dtype = ns_dtype
        for group in self.param_groups:
            group.setdefault('base_lr', group['lr'])
            if any(p.ndim != 2 for p in group['params']):
                raise ValueError('BatchedMuon requires 2D hidden matrices')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            buckets = defaultdict(list)
            for p in group['params']:
                if p.grad is not None:
                    buckets[tuple(p.shape)].append(p)
            for shape, params in buckets.items():
                grads = [p.grad for p in params]
                buffers = []
                for p in params:
                    state = self.state[p]
                    if 'momentum' not in state:
                        state['momentum'] = torch.zeros_like(p)
                    buffers.append(state['momentum'])
                torch._foreach_mul_(buffers, group['momentum'])
                torch._foreach_add_(buffers, grads)
                updates = torch._foreach_add(grads, buffers, alpha=group['momentum'])
                packed = torch.stack(updates)
                del updates
                ortho = orthogonalize_batch(packed, group['ns_steps'], self.ns_dtype)
                del packed
                scale = 0.2 * math.sqrt(max(shape))
                if group['weight_decay']:
                    torch._foreach_mul_(params, 1.0 - group['lr'] * group['weight_decay'])
                torch._foreach_add_(params, list(ortho.unbind(0)), alpha=-group['lr'] * scale)
        return loss


def partition_parameters(
    model: nn.Module,
    extra_modules: list[nn.Module] | tuple[nn.Module, ...] = (),
) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Split trainable parameters into Muon hidden matrices and AdamW auxiliary groups."""
    embeddings = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            embeddings.add(name + '.weight')
    output_matrices = {
        'action.1.weight',
        'value.2.weight',
        'q_head.histogram.weight',
        'q_head.rank.weight',
        'q_head.scalar.weight',
        'smolgen_weight',
    }
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {
        'muon_trunk': [],
        'muon_qhead': [],
        'muon_surgery': [],
        'adam_decay': [],
        'adam_nodecay': [],
        'adam_surgery_decay': [],
        'adam_surgery_nodecay': [],
        'adam_lora_decay': [],
        'adam_lora_nodecay': [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_lora_or_loop = (
            '.lora_A' in name
            or '.lora_B' in name
            or name.startswith(('inject_gate', 'inject_proj', 'inject_norm', 'loop_emb'))
        )
        if is_lora_or_loop:
            decay = (param.ndim >= 2) and ('norm' not in name) and ('gate' not in name) and ('loop_emb' not in name) and not name.endswith('.bias')
            key = 'adam_lora_decay' if decay else 'adam_lora_nodecay'
            groups[key].append((name, param))
            continue

        is_surgery = ('smolgen' in name) or ('rel_bias' in name)
        # Keep zero-initialized smolgen.fc2 in AdamW for smooth wakeup from 0.
        use_muon = (
            param.ndim == 2
            and name not in embeddings
            and name not in output_matrices
            and not name.endswith('.smolgen.fc2.weight')
        )
        if use_muon:
            if is_surgery:
                groups['muon_surgery'].append((name, param))
            elif name.startswith('q_head.'):
                groups['muon_qhead'].append((name, param))
            else:
                groups['muon_trunk'].append((name, param))
        else:
            decay = param.ndim >= 2 and 'rel_bias' not in name
            if is_surgery:
                key = 'adam_surgery_decay' if decay else 'adam_surgery_nodecay'
            else:
                key = 'adam_decay' if decay else 'adam_nodecay'
            groups[key].append((name, param))

    for mod_idx, mod in enumerate(extra_modules or ()):
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
            full_name = f'extra.{mod_idx}.{name}'
            decay = param.ndim >= 2 and not name.endswith('.bias') and 'norm' not in name
            key = 'adam_lora_decay' if decay else 'adam_lora_nodecay'
            groups[key].append((full_name, param))
    return groups


def make_local_optimizers(
    model: nn.Module,
    *,
    trunk_muon_lr: float = 1.5e-4,
    qhead_muon_lr: float = 3e-4,
    surgery_lr: float = 3e-4,
    lora_lr: float | None = None,
    adam_lr: float = 5e-5,
    muon_wd: float = 0.02,
    adam_wd: float = 0.01,
    fused_adam: bool = True,
    ns_dtype: torch.dtype | None = None,
    extra_modules: list[nn.Module] | tuple[nn.Module, ...] = (),
):
    parts = partition_parameters(model, extra_modules=extra_modules)
    eff_lora_lr = surgery_lr if lora_lr is None else lora_lr
    muon_groups = []
    for key, lr in (
        ('muon_trunk', trunk_muon_lr),
        ('muon_qhead', qhead_muon_lr),
        ('muon_surgery', surgery_lr),
    ):
        if parts[key]:
            muon_groups.append(dict(params=[p for _, p in parts[key]], lr=lr, base_lr=lr, weight_decay=muon_wd))

    adam_groups = []
    for key, lr, wd in (
        ('adam_decay', adam_lr, adam_wd),
        ('adam_nodecay', adam_lr, 0.0),
        ('adam_surgery_decay', surgery_lr, adam_wd),
        ('adam_surgery_nodecay', surgery_lr, 0.0),
        ('adam_lora_decay', eff_lora_lr, adam_wd),
        ('adam_lora_nodecay', eff_lora_lr, 0.0),
    ):
        if parts[key]:
            adam_groups.append(dict(params=[p for _, p in parts[key]], lr=lr, base_lr=lr, weight_decay=wd))

    muon = BatchedMuon(muon_groups, lr=trunk_muon_lr, weight_decay=muon_wd, ns_dtype=ns_dtype) if muon_groups else None
    use_fused = bool(fused_adam and next(model.parameters()).is_cuda)
    adam = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused) if adam_groups else None
    counts = {k: len(v) for k, v in parts.items()}
    return muon, adam, counts
