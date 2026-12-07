"""Calibration-only structured FFN compression for experimental TensorRT exports."""
from __future__ import annotations

import torch
from torch import nn


def _fit_channels(block, hidden, width):
    # Approximate the dropped neurons' contribution to the FFN output using
    # the retained activations. Centering also gives the output bias correction.
    activations = hidden.float()
    mean = activations.mean(0)
    activations -= mean
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        covariance = activations.T @ activations / len(activations)
    finally:
        torch.set_float32_matmul_precision(precision)
    first, last = block.ff[0], block.ff[2]
    weight = last.weight.float()
    energy = (covariance.diag() + mean.square()) * weight.square().sum(0)
    order = energy.argsort(descending=True)
    kept = order[:width].sort().values
    dropped = order[width:].sort().values
    gram = covariance[kept][:, kept].contiguous()
    gram.diagonal().add_(gram.diag().mean().clamp_min(1e-12) * .01)
    coefficients = torch.linalg.solve(gram, covariance[kept][:, dropped])
    correction = weight[:, dropped] @ coefficients.T
    bias = last.bias.float() + weight[:, dropped] @ mean[dropped] - correction @ mean[kept]

    new_first = nn.Linear(first.in_features, width, device=weight.device, dtype=first.weight.dtype)
    new_last = nn.Linear(width, last.out_features, device=weight.device, dtype=last.weight.dtype)
    new_first.weight.copy_(first.weight[kept])
    new_first.bias.copy_(first.bias[kept])
    new_last.weight.copy_(weight[:, kept] + correction)
    new_last.bias.copy_(bias)
    block.ff[0], block.ff[2] = new_first, new_last


@torch.inference_mode()
def prune_ffn(model, batch, device, width):
    """Fit each FFN on the original network's first 256 calibration boards."""
    hidden_width = model.blocks[0].ff[0].out_features
    if not 0 < width < hidden_width:
        raise ValueError(f'FFN width must be between 1 and {hidden_width - 1}')
    tokens, meta = (torch.as_tensor(x[:256], device=device) for x in batch[:2])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        if model.config.history_free:
            meta = meta * model.history_mask
        x = model.piece(tokens.long()) + model.rank(model.squares // 8) + model.file(model.squares % 8)
        x = x + model.meta(meta.float()).unsqueeze(1)
    for block in model.blocks:
        features = []

        def collect(_module, inputs):
            features.append(inputs[0].flatten(0, 1))

        hook = block.ff[2].register_forward_pre_hook(collect)
        try:
            with torch.autocast(device.type, dtype=torch.bfloat16):
                # Advance with the original block before fitting its replacement.
                x = torch.cat([block(chunk) for chunk in x.split(32)])
        finally:
            hook.remove()
        _fit_channels(block, torch.cat(features), width)
