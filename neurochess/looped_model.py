"""NeuroChess V4: Prelude–Recurrent Core (Layer-wise LoRA + Input Injection)–Coda Looped Transformer.

Implements depth-wise weight sharing inspired by Relaxed Recursive Transformers
(ICLR 2025, arXiv:2410.20672), separating parameter footprint from effective
computational depth across four model tiers (`large_looped`, `medium`, `small`, `tiny`).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .model import ActionValueHead, QHeadConfig


@dataclass
class LoopedModelConfig:
    preset: str = 'medium'
    width: int = 512
    heads: int = 8
    ffn_width: int = 1536
    ffn_type: str = 'gelu'  # 'gelu' | 'swiglu'
    prelude_layers: int = 2
    core_layers: int = 3
    coda_layers: int = 2
    default_loops: int = 4
    max_lora_loops: int = 4
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_on_attn: bool = True
    lora_on_ffn: bool = True
    per_loop_norm: bool = True
    per_loop_rel_bias: bool = True
    use_rel_bias: bool = True
    smolgen_channels: int = 24
    smolgen_hidden: int = 192
    smolgen_factors: int = 192
    inject_mode: str = 'gated_add'  # 'none' | 'gated_add' | 'linear_add'
    use_loop_emb: bool = True
    qk_norm: bool = False
    extra_loop_mode: str = 'last_lora'  # 'last_lora' | 'shared_only'
    extra_res_scale_start: int = 0
    extra_res_scale_init: float = 0.25
    head_width: int = 192
    history_free: bool = True
    dropout: float = 0.0


def _validate_config(cfg: LoopedModelConfig) -> LoopedModelConfig:
    if cfg.width <= 0 or cfg.heads <= 0 or cfg.width % cfg.heads != 0:
        raise ValueError(f'width ({cfg.width}) must be positive and divisible by heads ({cfg.heads})')
    if cfg.ffn_width <= 0:
        raise ValueError(f'ffn_width must be positive, got {cfg.ffn_width}')
    if cfg.ffn_type not in ('gelu', 'swiglu'):
        raise ValueError(f'Unsupported ffn_type: {cfg.ffn_type!r}')
    if cfg.prelude_layers < 0 or cfg.core_layers <= 0 or cfg.coda_layers < 0:
        raise ValueError('core_layers must be > 0 and prelude/coda >= 0')
    if cfg.default_loops < 1 or cfg.max_lora_loops < 1:
        raise ValueError('default_loops and max_lora_loops must be >= 1')
    if cfg.inject_mode not in ('none', 'gated_add', 'linear_add'):
        raise ValueError(f'Unsupported inject_mode: {cfg.inject_mode!r}')
    if cfg.extra_loop_mode not in ('last_lora', 'shared_only'):
        raise ValueError(f'Unsupported extra_loop_mode: {cfg.extra_loop_mode!r}')
    if cfg.extra_res_scale_start < 0:
        raise ValueError(f'extra_res_scale_start must be >= 0, got {cfg.extra_res_scale_start}')
    return cfg


V4_PRESETS: dict[str, tuple[LoopedModelConfig, QHeadConfig]] = {
    'large_looped': (
        LoopedModelConfig(
            preset='large_looped',
            width=896,
            heads=14,
            ffn_width=2688,
            ffn_type='gelu',
            prelude_layers=2,
            core_layers=3,
            coda_layers=2,
            default_loops=4,
            max_lora_loops=4,
            lora_rank=64,
            lora_alpha=64.0,
            smolgen_channels=32,
            smolgen_hidden=256,
            smolgen_factors=256,
            head_width=256,
        ),
        QHeadConfig(width=128, bins=128, sigma_bins=0.75),
    ),
    'medium': (
        LoopedModelConfig(
            preset='medium',
            width=512,
            heads=8,
            ffn_width=1536,
            ffn_type='gelu',
            prelude_layers=2,
            core_layers=3,
            coda_layers=2,
            default_loops=4,
            max_lora_loops=4,
            lora_rank=32,
            lora_alpha=32.0,
            smolgen_channels=24,
            smolgen_hidden=192,
            smolgen_factors=192,
            head_width=192,
        ),
        QHeadConfig(width=96, bins=128, sigma_bins=0.75),
    ),
    'small': (
        LoopedModelConfig(
            preset='small',
            width=384,
            heads=6,
            ffn_width=1152,
            ffn_type='gelu',
            prelude_layers=1,
            core_layers=3,
            coda_layers=1,
            default_loops=4,
            max_lora_loops=4,
            lora_rank=24,
            lora_alpha=24.0,
            smolgen_channels=16,
            smolgen_hidden=128,
            smolgen_factors=128,
            head_width=128,
        ),
        QHeadConfig(width=64, bins=128, sigma_bins=0.75),
    ),
    'tiny': (
        LoopedModelConfig(
            preset='tiny',
            width=256,
            heads=8,
            ffn_width=768,
            ffn_type='gelu',
            prelude_layers=1,
            core_layers=2,
            coda_layers=1,
            default_loops=4,
            max_lora_loops=4,
            lora_rank=16,
            lora_alpha=16.0,
            smolgen_channels=16,
            smolgen_hidden=64,
            smolgen_factors=64,
            head_width=96,
        ),
        QHeadConfig(width=64, bins=128, sigma_bins=0.75),
    ),
}


def get_v4_preset(name: str, **overrides) -> tuple[LoopedModelConfig, QHeadConfig]:
    """Return deep-copied ``(LoopedModelConfig, QHeadConfig)`` for a V4 preset with optional overrides."""
    if name not in V4_PRESETS:
        raise ValueError(f'Unknown V4 preset {name!r}; expected one of {sorted(V4_PRESETS)}')
    base_cfg, base_q = V4_PRESETS[name]
    cfg_dict = asdict(base_cfg)
    q_dict = asdict(base_q)
    for k, v in overrides.items():
        if v is None:
            continue
        if k.startswith('q_'):
            q_key = k[2:]
            if q_key in q_dict:
                q_dict[q_key] = v
                continue
        if k in cfg_dict:
            cfg_dict[k] = v
        else:
            raise ValueError(f'Unknown LoopedModelConfig override key: {k!r}')
    cfg = _validate_config(LoopedModelConfig(**cfg_dict))
    return cfg, QHeadConfig(**q_dict)


class RMSNorm(nn.Module):
    """Lightweight RMS normalization for optional Q/K stability."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return normed * self.weight.to(x.dtype)


class V4Smolgen(nn.Module):
    """Dynamic board-conditioned attention bias (zero-initialized output projection)."""

    def __init__(self, width: int, heads: int, channels: int = 24, hidden: int = 192, factors: int = 192):
        super().__init__()
        self.heads = heads
        self.factors = factors
        self.compress = nn.Linear(width, channels, bias=False)
        self.fc1 = nn.Linear(64 * channels, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, heads * factors)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, smolgen_weight: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        hidden = self.norm1(F.silu(self.fc1(self.compress(x).reshape(b, -1))))
        factors = self.fc2(hidden).view(b, self.heads, self.factors)
        return (factors @ smolgen_weight.to(factors.dtype)).view(b, self.heads, 64, 64)


class LoopLoRALinear(nn.Module):
    """Shared linear weight with per-loop rank-r LoRA adapters (`W_t = W_base + (alpha/r) * B_t @ A_t`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_slots: int,
        rank: int,
        alpha: float,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_slots = int(num_slots)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.base = nn.Linear(in_features, out_features, bias=bias)
        if self.rank > 0 and self.num_slots > 0:
            self.lora_A = nn.Parameter(torch.empty(self.num_slots, self.rank, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.num_slots, self.out_features, self.rank))
            for slot in range(self.num_slots):
                nn.init.kaiming_uniform_(self.lora_A[slot], a=math.sqrt(5))
        else:
            self.register_parameter('lora_A', None)
            self.register_parameter('lora_B', None)

    def resolve_slot(self, loop_idx: int | None, extra_mode: str = 'last_lora') -> int | None:
        if self.lora_A is None or self.lora_B is None or self.rank <= 0 or loop_idx is None:
            return None
        if loop_idx < self.num_slots:
            return int(loop_idx)
        if extra_mode == 'last_lora':
            return self.num_slots - 1
        return None

    def forward(self, x: torch.Tensor, loop_idx: int | None = None, extra_mode: str = 'last_lora') -> torch.Tensor:
        y = self.base(x)
        slot = self.resolve_slot(loop_idx, extra_mode)
        if slot is not None:
            scale = self.alpha / float(self.rank)
            a = self.lora_A[slot].to(x.dtype)
            b = self.lora_B[slot].to(x.dtype)
            y = y + scale * F.linear(F.linear(x, a), b)
        return y

    @torch.no_grad()
    def merge_to_linear(self, loop_idx: int | None = None, extra_mode: str = 'last_lora') -> nn.Linear:
        """Fold the loop-specific LoRA adapter into a standalone ``nn.Linear`` for TensorRT export."""
        has_bias = self.base.bias is not None
        out_lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        w = self.base.weight.detach().float()
        slot = self.resolve_slot(loop_idx, extra_mode)
        if slot is not None:
            scale = self.alpha / float(self.rank)
            w = w + scale * (self.lora_B[slot].detach().float() @ self.lora_A[slot].detach().float())
        out_lin.weight.copy_(w.to(self.base.weight.dtype))
        if has_bias:
            out_lin.bias.copy_(self.base.bias.detach())
        return out_lin


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    use_lora: bool,
    num_slots: int,
    rank: int,
    alpha: float,
    bias: bool = True,
) -> nn.Module:
    if use_lora and rank > 0 and num_slots > 0:
        return LoopLoRALinear(in_features, out_features, num_slots, rank, alpha, bias=bias)
    return nn.Linear(in_features, out_features, bias=bias)


def _call_linear(mod: nn.Module, x: torch.Tensor, loop_idx: int | None, extra_mode: str) -> torch.Tensor:
    if isinstance(mod, LoopLoRALinear):
        return mod(x, loop_idx=loop_idx, extra_mode=extra_mode)
    return mod(x)


def _to_static_linear(mod: nn.Module, loop_idx: int | None, extra_mode: str) -> nn.Linear:
    if isinstance(mod, LoopLoRALinear):
        return mod.merge_to_linear(loop_idx=loop_idx, extra_mode=extra_mode)
    assert isinstance(mod, nn.Linear)
    out = nn.Linear(
        mod.in_features,
        mod.out_features,
        bias=mod.bias is not None,
        device=mod.weight.device,
        dtype=mod.weight.dtype,
    )
    with torch.no_grad():
        out.weight.copy_(mod.weight.detach())
        if mod.bias is not None:
            out.bias.copy_(mod.bias.detach())
    return out


class StaticV4Block(nn.Module):
    """Unrolled static Transformer block exported to ONNX/TensorRT (no Python loop branches)."""

    def __init__(
        self,
        *,
        heads: int,
        ffn_type: str,
        norm1: nn.LayerNorm,
        qkv: nn.Linear,
        out: nn.Linear,
        norm2: nn.LayerNorm,
        rel_bias: nn.Parameter | None,
        smolgen: V4Smolgen | None,
        q_norm: RMSNorm | None,
        k_norm: RMSNorm | None,
        ff: nn.Sequential | None = None,
        ff_gate: nn.Linear | None = None,
        ff_up: nn.Linear | None = None,
        ff_down: nn.Linear | None = None,
    ):
        super().__init__()
        self.heads = heads
        self.ffn_type = ffn_type
        self.norm1 = norm1
        self.qkv = qkv
        self.out = out
        self.norm2 = norm2
        self.rel_bias = rel_bias
        self.smolgen = smolgen
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.ff = ff
        self.ff_gate = ff_gate
        self.ff_up = ff_up
        self.ff_down = ff_down

    def forward(self, x: torch.Tensor, smolgen_weight: torch.Tensor | None = None) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = None
        if self.rel_bias is not None:
            bias = self.rel_bias.to(q.dtype)
        if self.smolgen is not None and smolgen_weight is not None:
            smol = self.smolgen(h, smolgen_weight).to(q.dtype)
            bias = smol if bias is None else bias + smol
        attn_out = self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, s, d))
        x = x + attn_out
        h2 = self.norm2(x)
        if self.ffn_type == 'swiglu':
            assert self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None
            ff_out = self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        else:
            assert self.ff is not None
            ff_out = self.ff(h2)
        return x + ff_out


class RecurrentBlock(nn.Module):
    """Pre-norm Transformer block supporting loop-specific LoRA, norms, and rel_bias."""

    def __init__(self, c: LoopedModelConfig, is_recurrent: bool):
        super().__init__()
        self.heads = c.heads
        self.is_recurrent = bool(is_recurrent)
        self.ffn_type = c.ffn_type
        self.extra_loop_mode = c.extra_loop_mode
        self.extra_res_scale_start = int(c.extra_res_scale_start) if is_recurrent else 0
        num_slots = c.max_lora_loops if is_recurrent else 0
        attn_lora = is_recurrent and c.lora_on_attn
        ffn_lora = is_recurrent and c.lora_on_ffn

        if is_recurrent and self.extra_res_scale_start > 0:
            self.extra_res_scale = nn.Parameter(torch.full((2, c.width), float(c.extra_res_scale_init)))
        else:
            self.register_parameter('extra_res_scale', None)

        if is_recurrent and c.per_loop_norm:
            self.norm1 = nn.ModuleList([nn.LayerNorm(c.width) for _ in range(num_slots)])
            self.norm2 = nn.ModuleList([nn.LayerNorm(c.width) for _ in range(num_slots)])
        else:
            self.norm1 = nn.LayerNorm(c.width)
            self.norm2 = nn.LayerNorm(c.width)

        self.qkv = _make_linear(
            c.width, c.width * 3,
            use_lora=attn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=False,
        )
        self.out = _make_linear(
            c.width, c.width,
            use_lora=attn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=False,
        )

        head_dim = c.width // c.heads
        self.q_norm = RMSNorm(head_dim) if c.qk_norm else None
        self.k_norm = RMSNorm(head_dim) if c.qk_norm else None

        if c.use_rel_bias:
            if is_recurrent and c.per_loop_rel_bias:
                self.rel_bias = nn.Parameter(torch.zeros(num_slots, 1, c.heads, 64, 64))
            else:
                self.rel_bias = nn.Parameter(torch.zeros(1, c.heads, 64, 64))
        else:
            self.rel_bias = None

        self.smolgen = (
            V4Smolgen(c.width, c.heads, c.smolgen_channels, c.smolgen_hidden, c.smolgen_factors)
            if c.smolgen_channels > 0
            else None
        )
        self.drop = nn.Dropout(c.dropout) if c.dropout > 0 else None

        if c.ffn_type == 'swiglu':
            self.ff_gate = _make_linear(
                c.width, c.ffn_width,
                use_lora=ffn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=True,
            )
            self.ff_up = _make_linear(
                c.width, c.ffn_width,
                use_lora=ffn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=True,
            )
            self.ff_down = _make_linear(
                c.ffn_width, c.width,
                use_lora=ffn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=True,
            )
            self.ff = None
        else:
            self.ff = nn.ModuleList([
                _make_linear(
                    c.width, c.ffn_width,
                    use_lora=ffn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=True,
                ),
                nn.GELU(approximate='tanh'),
                _make_linear(
                    c.ffn_width, c.width,
                    use_lora=ffn_lora, num_slots=num_slots, rank=c.lora_rank, alpha=c.lora_alpha, bias=True,
                ),
            ])
            self.ff_gate = None
            self.ff_up = None
            self.ff_down = None

    def _get_norm(self, norm_mod: nn.Module, loop_idx: int | None) -> nn.LayerNorm:
        if isinstance(norm_mod, nn.ModuleList):
            slot = 0 if loop_idx is None else min(loop_idx, len(norm_mod) - 1)
            return norm_mod[slot]
        assert isinstance(norm_mod, nn.LayerNorm)
        return norm_mod

    def _get_rel_bias(self, loop_idx: int | None) -> torch.Tensor | None:
        if self.rel_bias is None:
            return None
        if self.rel_bias.ndim == 5:
            slot = 0 if loop_idx is None else min(loop_idx, self.rel_bias.shape[0] - 1)
            return self.rel_bias[slot]
        return self.rel_bias

    def forward(
        self,
        x: torch.Tensor,
        smolgen_weight: torch.Tensor | None = None,
        loop_idx: int | None = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        extra = self.extra_loop_mode
        h = self._get_norm(self.norm1, loop_idx)(x)
        qkv_out = _call_linear(self.qkv, h, loop_idx, extra)
        q, k, v = qkv_out.view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = self._get_rel_bias(loop_idx)
        if bias is not None:
            bias = bias.to(q.dtype)
        if self.smolgen is not None and smolgen_weight is not None:
            smol = self.smolgen(h, smolgen_weight).to(q.dtype)
            bias = smol if bias is None else bias + smol
        attn_raw = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, s, d)
        attn_out = _call_linear(self.out, attn_raw, loop_idx, extra)
        if self.extra_res_scale is not None and loop_idx is not None and loop_idx >= self.extra_res_scale_start:
            attn_out = attn_out * self.extra_res_scale[0].to(attn_out.dtype)
        if self.drop is not None:
            attn_out = self.drop(attn_out)
        x = x + attn_out

        h2 = self._get_norm(self.norm2, loop_idx)(x)
        if self.ffn_type == 'swiglu':
            assert self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None
            g = _call_linear(self.ff_gate, h2, loop_idx, extra)
            u = _call_linear(self.ff_up, h2, loop_idx, extra)
            ff_out = _call_linear(self.ff_down, F.silu(g) * u, loop_idx, extra)
        else:
            assert self.ff is not None
            ff_h = self.ff[1](_call_linear(self.ff[0], h2, loop_idx, extra))
            ff_out = _call_linear(self.ff[2], ff_h, loop_idx, extra)
        if self.extra_res_scale is not None and loop_idx is not None and loop_idx >= self.extra_res_scale_start:
            ff_out = ff_out * self.extra_res_scale[1].to(ff_out.dtype)
        if self.drop is not None:
            ff_out = self.drop(ff_out)
        return x + ff_out

    @torch.no_grad()
    def unroll_step(self, loop_idx: int | None) -> StaticV4Block:
        """Produce a static block with merged LoRA weights for ONNX/TensorRT export."""
        extra = self.extra_loop_mode

        def _copy_norm(src: nn.LayerNorm) -> nn.LayerNorm:
            dst = nn.LayerNorm(src.normalized_shape, eps=src.eps, device=src.weight.device, dtype=src.weight.dtype)
            dst.weight.copy_(src.weight.detach())
            dst.bias.copy_(src.bias.detach())
            return dst

        def _fold_res_scale(lin: nn.Linear, scale_vec: torch.Tensor) -> None:
            s = scale_vec.detach().float()
            lin.weight.copy_((lin.weight.detach().float() * s[:, None]).to(lin.weight.dtype))
            if lin.bias is not None:
                lin.bias.copy_((lin.bias.detach().float() * s).to(lin.bias.dtype))

        use_extra_scale = (
            self.extra_res_scale is not None
            and loop_idx is not None
            and loop_idx >= self.extra_res_scale_start
        )

        n1 = _copy_norm(self._get_norm(self.norm1, loop_idx))
        n2 = _copy_norm(self._get_norm(self.norm2, loop_idx))
        qkv = _to_static_linear(self.qkv, loop_idx, extra)
        out = _to_static_linear(self.out, loop_idx, extra)
        if use_extra_scale:
            _fold_res_scale(out, self.extra_res_scale[0])

        rb_src = self._get_rel_bias(loop_idx)
        rb = nn.Parameter(rb_src.detach().clone()) if rb_src is not None else None
        smol = copy.deepcopy(self.smolgen) if self.smolgen is not None else None
        qn = copy.deepcopy(self.q_norm) if self.q_norm is not None else None
        kn = copy.deepcopy(self.k_norm) if self.k_norm is not None else None

        if self.ffn_type == 'swiglu':
            assert self.ff_gate is not None and self.ff_up is not None and self.ff_down is not None
            ff_down = _to_static_linear(self.ff_down, loop_idx, extra)
            if use_extra_scale:
                _fold_res_scale(ff_down, self.extra_res_scale[1])
            return StaticV4Block(
                heads=self.heads, ffn_type='swiglu',
                norm1=n1, qkv=qkv, out=out, norm2=n2,
                rel_bias=rb, smolgen=smol, q_norm=qn, k_norm=kn,
                ff_gate=_to_static_linear(self.ff_gate, loop_idx, extra),
                ff_up=_to_static_linear(self.ff_up, loop_idx, extra),
                ff_down=ff_down,
            )
        assert self.ff is not None
        ff_out_lin = _to_static_linear(self.ff[2], loop_idx, extra)
        if use_extra_scale:
            _fold_res_scale(ff_out_lin, self.extra_res_scale[1])
        ff_seq = nn.Sequential(
            _to_static_linear(self.ff[0], loop_idx, extra),
            nn.GELU(approximate='tanh'),
            ff_out_lin,
        )
        return StaticV4Block(
            heads=self.heads, ffn_type='gelu',
            norm1=n1, qkv=qkv, out=out, norm2=n2,
            rel_bias=rb, smolgen=smol, q_norm=qn, k_norm=kn,
            ff=ff_seq,
        )


class UnrolledLoopedExportModel(nn.Module):
    """Static unrolled representation of ``LoopedNeuroChessModel`` for TensorRT ONNX export."""

    def __init__(
        self,
        *,
        num_loops: int,
        prelude_len: int,
        core_len: int,
        inject_mode: str,
        use_loop_emb: bool,
        extra_loop_mode: str,
        max_lora_loops: int,
        history_free: bool,
        head_width: int,
        piece: nn.Embedding,
        rank: nn.Embedding,
        file: nn.Embedding,
        meta: nn.Linear,
        blocks: nn.ModuleList,
        smolgen_weight: nn.Parameter | None,
        inject_norm: nn.LayerNorm | None,
        inject_proj: nn.Linear | None,
        inject_gates: list[torch.Tensor] | None,
        loop_embs: list[torch.Tensor] | None,
        norm: nn.LayerNorm,
        source: nn.Linear,
        destination: nn.Linear,
        promotion: nn.Embedding,
        action: nn.Sequential,
        value: nn.Sequential,
        q_head: ActionValueHead,
        history_mask: torch.Tensor,
        squares: torch.Tensor,
    ):
        super().__init__()
        self.num_loops = int(num_loops)
        self.prelude_len = int(prelude_len)
        self.core_len = int(core_len)
        self.inject_mode = inject_mode
        self.use_loop_emb = use_loop_emb
        self.extra_loop_mode = extra_loop_mode
        self.max_lora_loops = max_lora_loops
        self.history_free = history_free
        self.head_width = head_width

        self.piece = piece
        self.rank = rank
        self.file = file
        self.meta = meta
        self.blocks = blocks
        self.smolgen_weight = smolgen_weight
        self.inject_norm = inject_norm
        self.inject_proj = inject_proj
        if inject_gates is not None:
            for t, g in enumerate(inject_gates):
                self.register_buffer(f'inject_gate_{t}', g)
        if loop_embs is not None:
            for t, e in enumerate(loop_embs):
                self.register_buffer(f'loop_emb_{t}', e)
        self.norm = norm
        self.source = source
        self.destination = destination
        self.promotion = promotion
        self.action = action
        self.value = value
        self.q_head = q_head
        self.register_buffer('history_mask', history_mask, persistent=False)
        self.register_buffer('squares', squares, persistent=False)

    def encode_squares(self, tokens: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        if self.history_free:
            meta = meta * self.history_mask
        x = self.piece(tokens.long()) + self.rank(self.squares // 8) + self.file(self.squares % 8)
        x = x + self.meta(meta.float()).unsqueeze(1)

        idx = 0
        for _ in range(self.prelude_len):
            blk = self.blocks[idx]
            x = blk(x, self.smolgen_weight) if self.smolgen_weight is not None else blk(x)
            idx += 1

        e_norm = self.inject_norm(x) if self.inject_norm is not None else None
        for t in range(self.num_loops):
            if self.inject_mode == 'gated_add':
                gate = getattr(self, f'inject_gate_{t}')
                assert e_norm is not None
                x = x + gate.to(x.dtype) * e_norm.to(x.dtype)
            elif self.inject_mode == 'linear_add':
                assert self.inject_proj is not None and e_norm is not None
                x = x + self.inject_proj(e_norm.to(x.dtype))
            if self.use_loop_emb:
                emb = getattr(self, f'loop_emb_{t}')
                x = x + emb.to(x.dtype)
            for _ in range(self.core_len):
                blk = self.blocks[idx]
                x = blk(x, self.smolgen_weight) if self.smolgen_weight is not None else blk(x)
                idx += 1

        while idx < len(self.blocks):
            blk = self.blocks[idx]
            x = blk(x, self.smolgen_weight) if self.smolgen_weight is not None else blk(x)
            idx += 1

        return self.norm(x)

    def forward(self, tokens: torch.Tensor, meta: torch.Tensor, moves: torch.Tensor):
        x = self.encode_squares(tokens, meta)
        ids = moves.long().clamp_min(0)
        src, dst, promo = ids // 320, (ids // 5) % 64, ids % 5
        d = self.head_width
        a = self.source(x).gather(1, src[..., None].expand(-1, -1, d))
        b = self.destination(x).gather(1, dst[..., None].expand(-1, -1, d))
        policy = self.action(a + b + a * b / math.sqrt(d) + self.promotion(promo))[..., 0]
        policy = policy.float().masked_fill(moves < 0, -1e9)
        return policy, self.q_head(x, moves), self.value(x.mean(1)).float()


class LoopedNeuroChessModel(nn.Module):
    """Prelude–Recurrent Core (with per-loop LoRA + input injection)–Coda square Transformer."""

    architecture = 'looped_transformer_v4'

    def __init__(self, config: LoopedModelConfig | None = None, q_config: QHeadConfig | None = None):
        super().__init__()
        self.config = c = _validate_config(config or copy.deepcopy(V4_PRESETS['medium'][0]))
        if q_config is None:
            preset_q = V4_PRESETS[c.preset][1] if c.preset in V4_PRESETS else QHeadConfig(width=min(128, max(64, c.width // 4)))
            q_config = copy.deepcopy(preset_q)

        self.piece = nn.Embedding(13, c.width)
        self.rank = nn.Embedding(8, c.width)
        self.file = nn.Embedding(8, c.width)
        self.meta = nn.Linear(12, c.width)

        self.prelude = nn.ModuleList([RecurrentBlock(c, is_recurrent=False) for _ in range(c.prelude_layers)])
        self.core = nn.ModuleList([RecurrentBlock(c, is_recurrent=True) for _ in range(c.core_layers)])
        self.coda = nn.ModuleList([RecurrentBlock(c, is_recurrent=False) for _ in range(c.coda_layers)])

        self.smolgen_weight = (
            nn.Parameter(torch.randn(c.smolgen_factors, 64 * 64) / math.sqrt(c.smolgen_factors))
            if c.smolgen_channels > 0
            else None
        )

        if c.inject_mode != 'none':
            self.inject_norm = nn.LayerNorm(c.width)
            if c.inject_mode == 'gated_add':
                self.inject_gate = nn.Parameter(torch.zeros(c.max_lora_loops, 1, 1, c.width))
                self.inject_proj = None
            else:
                self.inject_gate = None
                self.inject_proj = nn.Linear(c.width, c.width, bias=False)
                nn.init.zeros_(self.inject_proj.weight)
        else:
            self.inject_norm = None
            self.inject_gate = None
            self.inject_proj = None

        self.loop_emb = (
            nn.Parameter(torch.zeros(c.max_lora_loops, 1, 1, c.width))
            if c.use_loop_emb
            else None
        )

        self.norm = nn.LayerNorm(c.width)
        self.source = nn.Linear(c.width, c.head_width)
        self.destination = nn.Linear(c.width, c.head_width)
        self.promotion = nn.Embedding(5, c.head_width)
        self.action = nn.Sequential(nn.GELU(), nn.Linear(c.head_width, 2))
        self.value = nn.Sequential(nn.Linear(c.width, c.head_width), nn.GELU(), nn.Linear(c.head_width, 3))
        self.q_head = ActionValueHead(c.width, q_config)

        self.register_buffer(
            'history_mask',
            torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer('squares', torch.arange(64), persistent=False)

    def effective_layers(self, num_loops: int | None = None) -> int:
        k = self.config.default_loops if num_loops is None else int(num_loops)
        return self.config.prelude_layers + k * self.config.core_layers + self.config.coda_layers

    def param_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        lora = sum(
            p.numel() for n, p in self.named_parameters()
            if '.lora_A' in n or '.lora_B' in n or 'inject_' in n or 'loop_emb' in n
        )
        return dict(
            total_params=total,
            shared_backbone_and_heads=total - lora,
            loop_adapters_and_gates=lora,
            effective_layers_default=self.effective_layers(),
        )

    def _run_prelude(self, tokens: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.config.history_free:
            meta = meta * self.history_mask
        x = self.piece(tokens.long()) + self.rank(self.squares // 8) + self.file(self.squares % 8)
        x = x + self.meta(meta.float()).unsqueeze(1)
        for blk in self.prelude:
            x = blk(x, self.smolgen_weight)
        e_norm = self.inject_norm(x) if self.inject_norm is not None else None
        return x, e_norm

    def _apply_loop_step(
        self,
        x: torch.Tensor,
        e_norm: torch.Tensor | None,
        loop_idx: int,
        grad_checkpoint: bool = False,
    ) -> torch.Tensor:
        slot = min(loop_idx, self.config.max_lora_loops - 1)
        if self.config.inject_mode == 'gated_add' and self.inject_gate is not None and e_norm is not None:
            x = x + self.inject_gate[slot].to(x.dtype) * e_norm.to(x.dtype)
        elif self.config.inject_mode == 'linear_add' and self.inject_proj is not None and e_norm is not None:
            x = x + self.inject_proj(e_norm.to(x.dtype))
        if self.loop_emb is not None:
            x = x + self.loop_emb[slot].to(x.dtype)

        use_ckpt = bool(grad_checkpoint and self.training and torch.is_grad_enabled())
        if use_ckpt:
            def _core_fn(hidden: torch.Tensor) -> torch.Tensor:
                out = hidden
                for blk in self.core:
                    out = blk(out, self.smolgen_weight, loop_idx=loop_idx)
                return out

            return grad_ckpt(_core_fn, x, use_reentrant=False)

        for blk in self.core:
            x = blk(x, self.smolgen_weight, loop_idx=loop_idx)
        return x

    def _run_coda(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for blk in self.coda:
            x = blk(x, self.smolgen_weight)
        return self.norm(x), x

    def encode_squares(
        self,
        tokens: torch.Tensor,
        meta: torch.Tensor,
        num_loops: int | None = None,
        return_loop_states: bool = False,
        tbptt_steps: int = 0,
        grad_checkpoint: bool = False,
    ):
        k = self.config.default_loops if num_loops is None else int(num_loops)
        if k < 1:
            raise ValueError(f'num_loops must be >= 1, got {k}')

        x, e_norm = self._run_prelude(tokens, meta)
        loop_states: list[torch.Tensor] = []

        for t in range(k):
            if tbptt_steps > 0 and t < k - tbptt_steps:
                x = x.detach()
                if e_norm is not None:
                    e_norm = e_norm.detach()
            x = self._apply_loop_step(x, e_norm, loop_idx=t, grad_checkpoint=grad_checkpoint)
            if return_loop_states:
                loop_states.append(x)

        normed, pre_norm_coda = self._run_coda(x)
        if return_loop_states:
            return normed, loop_states, pre_norm_coda
        return normed

    def heads_from_squares(self, x: torch.Tensor, moves: torch.Tensor) -> dict[str, torch.Tensor]:
        ids = moves.long().clamp_min(0)
        src, dst, promo = ids // 320, (ids // 5) % 64, ids % 5
        d = self.config.head_width
        a = self.source(x).gather(1, src[..., None].expand(-1, -1, d))
        b = self.destination(x).gather(1, dst[..., None].expand(-1, -1, d))
        policy, legacy_q = self.action(a + b + a * b / math.sqrt(d) + self.promotion(promo)).unbind(-1)
        return dict(
            policy=policy.float().masked_fill(moves < 0, -1e9),
            legacy_q=legacy_q.float().tanh(),
            value=self.value(x.mean(1)).float(),
            **self.q_head.forward_dict(x, moves),
        )

    def _policy_from_squares(self, x: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        ids = moves.long().clamp_min(0)
        src, dst, promo = ids // 320, (ids // 5) % 64, ids % 5
        d = self.config.head_width
        a = self.source(x).gather(1, src[..., None].expand(-1, -1, d))
        b = self.destination(x).gather(1, dst[..., None].expand(-1, -1, d))
        policy = self.action(a + b + a * b / math.sqrt(d) + self.promotion(promo))[..., 0]
        return policy.float().masked_fill(moves < 0, -1e9)

    def forward_train(
        self,
        tokens: torch.Tensor,
        meta: torch.Tensor,
        moves: torch.Tensor,
        num_loops: int | None = None,
        return_loop_states: bool = False,
        tbptt_steps: int = 0,
        grad_checkpoint: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if return_loop_states:
            normed, loop_states, pre_norm_coda = self.encode_squares(
                tokens,
                meta,
                num_loops=num_loops,
                return_loop_states=True,
                tbptt_steps=tbptt_steps,
                grad_checkpoint=grad_checkpoint,
            )
            out = self.heads_from_squares(normed, moves)
            out['loop_states'] = loop_states
            out['final_hidden'] = pre_norm_coda
            return out
        normed = self.encode_squares(
            tokens,
            meta,
            num_loops=num_loops,
            return_loop_states=False,
            tbptt_steps=tbptt_steps,
            grad_checkpoint=grad_checkpoint,
        )
        return self.heads_from_squares(normed, moves)

    def forward(
        self,
        tokens: torch.Tensor,
        meta: torch.Tensor,
        moves: torch.Tensor,
        num_loops: int | None = None,
    ):
        x = self.encode_squares(tokens, meta, num_loops=num_loops)
        policy = self._policy_from_squares(x, moves)
        return policy, self.q_head(x, moves), self.value(x.mean(1)).float()

    @torch.inference_mode()
    def evaluate_adaptive(
        self,
        tokens: torch.Tensor,
        meta: torch.Tensor,
        moves: torch.Tensor,
        min_loops: int = 1,
        max_loops: int = 8,
        kl_threshold: float = 0.01,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Adaptive test-time compute: exit early per board once policy distribution converges."""
        if min_loops < 1 or max_loops < min_loops:
            raise ValueError(f'Invalid adaptive loop range: min={min_loops}, max={max_loops}')

        b = tokens.shape[0]
        device = tokens.device
        m_width = moves.shape[1]

        out_policy = torch.full((b, m_width), -1e9, dtype=torch.float32, device=device)
        out_q = torch.zeros((b, m_width), dtype=torch.float32, device=device)
        out_wdl = torch.zeros((b, 3), dtype=torch.float32, device=device)
        loops_used = torch.full((b,), max_loops, dtype=torch.int64, device=device)

        x, e_norm = self._run_prelude(tokens, meta)
        active = torch.arange(b, device=device)
        prev_probs: torch.Tensor | None = None

        for t in range(max_loops):
            x = self._apply_loop_step(x, e_norm, loop_idx=t, grad_checkpoint=False)
            loop_num = t + 1
            if loop_num < min_loops:
                continue

            normed, _ = self._run_coda(x)
            act_moves = moves[active]
            pol = self._policy_from_squares(normed, act_moves)
            probs = pol.softmax(-1)

            if loop_num == max_loops:
                q_val = self.q_head(normed, act_moves)
                wdl_val = self.value(normed.mean(1)).float()
                out_policy[active] = pol
                out_q[active] = q_val
                out_wdl[active] = wdl_val
                loops_used[active] = loop_num
                break

            if prev_probs is not None:
                kl = (probs * (probs.clamp_min(1e-8).log() - prev_probs.clamp_min(1e-8).log())).sum(-1)
                done_mask = kl < kl_threshold
                if done_mask.any():
                    done_idx = active[done_mask]
                    done_normed = normed[done_mask]
                    done_moves = act_moves[done_mask]
                    out_policy[done_idx] = pol[done_mask]
                    out_q[done_idx] = self.q_head(done_normed, done_moves)
                    out_wdl[done_idx] = self.value(done_normed.mean(1)).float()
                    loops_used[done_idx] = loop_num

                keep_mask = ~done_mask
                if not keep_mask.any():
                    break
                active = active[keep_mask]
                x = x[keep_mask]
                if e_norm is not None:
                    e_norm = e_norm[keep_mask]
                prev_probs = probs[keep_mask]
            else:
                prev_probs = probs

        return out_policy, out_q, out_wdl, loops_used

    @torch.no_grad()
    def unroll_for_export(self, num_loops: int | None = None) -> UnrolledLoopedExportModel:
        """Unroll ``num_loops`` into a static sequential module with LoRA weights folded into base matrices."""
        k = self.config.default_loops if num_loops is None else int(num_loops)
        if k < 1:
            raise ValueError(f'num_loops must be >= 1, got {k}')

        static_blocks: list[nn.Module] = []
        for blk in self.prelude:
            static_blocks.append(blk.unroll_step(None))
        for t in range(k):
            for blk in self.core:
                static_blocks.append(blk.unroll_step(t))
        for blk in self.coda:
            static_blocks.append(blk.unroll_step(None))

        inject_gates: list[torch.Tensor] | None = None
        if self.config.inject_mode == 'gated_add' and self.inject_gate is not None:
            inject_gates = [
                self.inject_gate[min(t, self.config.max_lora_loops - 1)].detach().clone()
                for t in range(k)
            ]

        loop_embs: list[torch.Tensor] | None = None
        if self.config.use_loop_emb and self.loop_emb is not None:
            loop_embs = [
                self.loop_emb[min(t, self.config.max_lora_loops - 1)].detach().clone()
                for t in range(k)
            ]

        return UnrolledLoopedExportModel(
            num_loops=k,
            prelude_len=len(self.prelude),
            core_len=len(self.core),
            inject_mode=self.config.inject_mode,
            use_loop_emb=self.config.use_loop_emb,
            extra_loop_mode=self.config.extra_loop_mode,
            max_lora_loops=self.config.max_lora_loops,
            history_free=self.config.history_free,
            head_width=self.config.head_width,
            piece=copy.deepcopy(self.piece),
            rank=copy.deepcopy(self.rank),
            file=copy.deepcopy(self.file),
            meta=copy.deepcopy(self.meta),
            blocks=nn.ModuleList(static_blocks),
            smolgen_weight=nn.Parameter(self.smolgen_weight.detach().clone()) if self.smolgen_weight is not None else None,
            inject_norm=copy.deepcopy(self.inject_norm) if self.inject_norm is not None else None,
            inject_proj=copy.deepcopy(self.inject_proj) if self.inject_proj is not None else None,
            inject_gates=inject_gates,
            loop_embs=loop_embs,
            norm=copy.deepcopy(self.norm),
            source=copy.deepcopy(self.source),
            destination=copy.deepcopy(self.destination),
            promotion=copy.deepcopy(self.promotion),
            action=copy.deepcopy(self.action),
            value=copy.deepcopy(self.value),
            q_head=copy.deepcopy(self.q_head),
            history_mask=self.history_mask.detach().clone(),
            squares=self.squares.detach().clone(),
        ).eval()

    def checkpoint(self) -> dict:
        return dict(
            architecture=self.architecture,
            model_config=asdict(self.config),
            q_config=asdict(self.q_head.config),
            model=self.state_dict(),
        )
