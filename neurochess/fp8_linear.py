"""Tensorwise mixed-precision FP8 Linear layer for Ada Lovelace (SM 8.9) training.

Uses E4M3 for forward activations/weights and E5M2 for backward output gradients
via ``torch._scaled_mm``. Strictly tensorwise scaling (rowwise scaling falls back
to a slower kernel path on AD107). Falls back to ``F.linear`` when shapes are not
16-byte aligned or inputs are on CPU.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0


def _quantize_fp8(tensor: torch.Tensor, fp8_dtype: torch.dtype, max_val: float):
    scale = tensor.abs().amax().float().clamp_min(1e-12) / max_val
    q = (tensor.float() / scale).clamp(-max_val, max_val).to(fp8_dtype)
    return q, scale


class _FP8MixedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None):
        orig_shape = x.shape
        x2 = x.reshape(-1, x.shape[-1])
        x_q, sx = _quantize_fp8(x2, torch.float8_e4m3fn, FP8_E4M3_MAX)
        w_q, sw = _quantize_fp8(w, torch.float8_e4m3fn, FP8_E4M3_MAX)
        y = torch._scaled_mm(x_q, w_q.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
        if b is not None:
            y = y + b.to(torch.bfloat16)
        ctx.save_for_backward(x2.to(torch.bfloat16), w.to(torch.bfloat16))
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        ctx.b_dtype = b.dtype if b is not None else None
        return y.reshape(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w = ctx.saved_tensors
        go2 = grad_out.reshape(-1, grad_out.shape[-1])
        go_q, sg = _quantize_fp8(go2, torch.float8_e5m2, FP8_E5M2_MAX)
        wt_q, sw = _quantize_fp8(w.t().contiguous(), torch.float8_e4m3fn, FP8_E4M3_MAX)
        dx = torch._scaled_mm(go_q, wt_q.t(), scale_a=sg, scale_b=sw, out_dtype=ctx.x_dtype)

        got_q, sg2 = _quantize_fp8(go2.t().contiguous(), torch.float8_e5m2, FP8_E5M2_MAX)
        xt_q, sx = _quantize_fp8(x2.t().contiguous(), torch.float8_e4m3fn, FP8_E4M3_MAX)
        dw_dtype = ctx.w_dtype if ctx.w_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.bfloat16
        dw = torch._scaled_mm(got_q, xt_q.t(), scale_a=sg2, scale_b=sx, out_dtype=dw_dtype)
        db = go2.float().sum(0).to(ctx.b_dtype) if ctx.b_dtype is not None else None
        return dx.reshape(*grad_out.shape[:-1], x2.shape[-1]), dw, db


class FP8Linear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` preserving identical Parameter attribute names."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.numel() > 0
            and (x.numel() // x.shape[-1]) % 16 == 0
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
        ):
            return _FP8MixedFn.apply(x, self.weight, self.bias)
        return F.linear(x, self.weight, self.bias)


def _maybe_wrap_fp8(mod: nn.Module) -> tuple[nn.Module, int]:
    """Convert an ``nn.Linear`` (or ``LoopLoRALinear.base``) to ``FP8Linear`` when 16-aligned."""
    if isinstance(mod, nn.Linear):
        if mod.in_features % 16 == 0 and mod.out_features % 16 == 0:
            return FP8Linear(mod), 1
        return mod, 0
    if hasattr(mod, 'base') and isinstance(mod.base, nn.Linear):
        base = mod.base
        if base.in_features % 16 == 0 and base.out_features % 16 == 0:
            mod.base = FP8Linear(base)
            return mod, 1
    return mod, 0


def convert_blocks_to_fp8(model: nn.Module) -> int:
    """Replace Transformer block ``qkv``, ``out``, and FFN base projections with ``FP8Linear``.

    Supports both V3 ``model.blocks`` and V4 ``prelude`` / ``core`` / ``coda`` blocks.
    For ``LoopLoRALinear`` layers, only the shared ``.base`` projection is converted
    to FP8 while per-loop LoRA adapters remain in high precision.
    """
    replaced = 0
    containers = []
    if hasattr(model, 'blocks'):
        containers.append(model.blocks)
    for attr in ('prelude', 'core', 'coda'):
        if hasattr(model, attr):
            containers.append(getattr(model, attr))

    for blocks in containers:
        for block in blocks:
            for attr in ('qkv', 'out', 'ff_gate', 'ff_up', 'ff_down'):
                if hasattr(block, attr) and getattr(block, attr) is not None:
                    new_mod, cnt = _maybe_wrap_fp8(getattr(block, attr))
                    if cnt:
                        setattr(block, attr, new_mod)
                        replaced += cnt
            ff = getattr(block, 'ff', None)
            if ff is not None:
                for idx in (0, 2):
                    if idx < len(ff):
                        new_mod, cnt = _maybe_wrap_fp8(ff[idx])
                        if cnt:
                            ff[idx] = new_mod
                            replaced += cnt
    return replaced
