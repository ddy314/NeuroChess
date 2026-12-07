"""Export a NeuroChess checkpoint to a TensorRT INT8 engine for the native UCI engine.

    python -m neurochess.export --model neurochess-13750.pt --out models/

The 64 Transformer matmuls are quantized to INT8 with SmoothQuant (alpha = 0.5,
per-channel activation maxima from 1024 calibration positions); embeddings,
LayerNorms and the output heads stay in BF16/FP32. TensorRT engines are tied to
the GPU architecture and TensorRT version, so build the engine on the machine
that will run it.

Requires the ``export`` extra: ``pip install -e '.[export]'`` plus a TensorRT
Python wheel matching the TensorRT SDK used to compile the engine.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import chess
import numpy as np
import torch
from torch import nn

from .encoding import encode_inputs
from .model import load_model

CALIBRATION = Path(__file__).with_name('calibration.fen')
INPUTS = ['tokens', 'meta', 'moves']
OUTPUTS = ['policy', 'q', 'wdl_logits']
MATMUL = re.compile(r'/blocks\.(\d+)/(qkv|out|ff/ff\.[02])/MatMul')
SMOLGEN_OP = re.compile(r'/blocks\.(\d+)/smolgen/(?:(compress|fc1|fc2)/)?(MatMul|Gemm)')


def calibration_batch(path=CALIBRATION, limit=1024):
    rows = [encode_inputs(chess.Board(line.strip())) for line in open(path) if line.strip()][:limit]
    return tuple(np.stack([row[i] for row in rows]) for i in range(3))


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


def activation_maxima(model, batch, device, chunk=64, quantize_smolgen=True):
    """Per-input-channel |x| maxima of Transformer (and optional Smolgen) linear layers."""
    amax, hooks = {}, []
    for name, layer in model.named_modules():
        if not (name.startswith('blocks.') and isinstance(layer, nn.Linear)):
            continue
        is_smol = '.smolgen.' in name
        if is_smol and not quantize_smolgen:
            continue

        def pre_hook(module, inputs, name=name):
            x = inputs[0].detach().to(torch.bfloat16).float().reshape(-1, inputs[0].shape[-1])
            value = x.abs().amax(0)
            amax[name] = torch.maximum(amax[name], value) if name in amax else value

        hooks.append(layer.register_forward_pre_hook(pre_hook))
        if is_smol and name.endswith('.smolgen.fc2'):
            proj_name = name[:-len('.fc2')] + '.matmul'

            def post_hook(module, inputs, output, name=proj_name):
                x = output.detach().to(torch.bfloat16).float().reshape(-1, 256)
                value = x.abs().amax(0)
                amax[name] = torch.maximum(amax[name], value) if name in amax else value

            hooks.append(layer.register_forward_hook(post_hook))
    with torch.inference_mode(), autocast(device):
        for start in range(0, len(batch[0]), chunk):
            model(*(torch.as_tensor(x[start:start + chunk], device=device) for x in batch))
    for hook in hooks:
        hook.remove()
    return {name: value.cpu().numpy() for name, value in amax.items()}


def _match_quant_layer(node, quantize_smolgen: bool) -> str | None:
    match = MATMUL.fullmatch(node.name)
    if match is not None:
        return f'blocks.{match[1]}.' + match[2].replace('ff/', '')
    if quantize_smolgen:
        sm = SMOLGEN_OP.fullmatch(node.name)
        if sm is not None:
            sub = sm[2] or 'matmul'
            return f'blocks.{sm[1]}.smolgen.{sub}'
    return None


def quantize_onnx(path, amax, quant='int8', quantize_smolgen=True):
    """Insert SmoothQuant INT8 or native Ada FP8 Q/DQ pairs around Transformer matmuls."""
    import ml_dtypes
    import onnx
    from onnx import helper, numpy_helper

    if quant not in ('int8', 'fp8'):
        raise ValueError(f'Unsupported quant mode: {quant}')

    graph = onnx.load(path)
    graph.opset_import[0].version = 21
    weights = {w.name: w for w in graph.graph.initializer}
    identity_src = {
        n.output[0]: n.input[0]
        for n in graph.graph.node
        if n.op_type == 'Identity' and len(n.input) == 1 and len(n.output) == 1
    }

    def resolve_weight(name: str):
        seen = set()
        cur = name
        while cur not in weights and cur in identity_src and cur not in seen:
            seen.add(cur)
            cur = identity_src[cur]
        return weights.get(cur)

    nodes, changed = [], []
    for node in graph.graph.node:
        layer = _match_quant_layer(node, quantize_smolgen)
        weight = resolve_weight(node.input[1]) if (layer is not None and len(node.input) >= 2) else None
        if layer is None or weight is None or layer not in amax:
            nodes.append(node)
            continue

        values = numpy_helper.to_array(weight).astype(np.float32)
        activation = amax[layer]
        trans_b = (node.op_type == 'Gemm') and any(a.name == 'transB' and a.i == 1 for a in node.attribute)
        base = node.name.replace('/', '_')
        keys = ['w', 'ascale', 'wscale', 'az', 'wz', 'aq', 'adq', 'wq', 'wdq']
        if quant == 'int8':
            keys += ['smooth', 'div']
        n = {key: f'{base}_{key}' for key in keys}

        if quant == 'int8':
            w_in_max = np.abs(values).max(0 if trans_b else 1)
            smooth = np.sqrt(np.maximum(activation, 1e-6) / np.maximum(w_in_max, 1e-6))
            scaled = values * (smooth[None, :] if trans_b else smooth[:, None])
            w_out_max = np.abs(scaled).max(1 if trans_b else 0).clip(1e-6)
            w_axis = 0 if trans_b else 1
            n_out = values.shape[0 if trans_b else 1]
            constants = dict(
                w=scaled.astype(ml_dtypes.bfloat16),
                smooth=smooth.astype(ml_dtypes.bfloat16),
                ascale=np.array(max(float(np.max(activation / smooth)), 1e-6) / 127.0, dtype=ml_dtypes.bfloat16),
                wscale=(w_out_max / 127.0).astype(ml_dtypes.bfloat16),
                az=np.array(0, np.int8),
                wz=np.zeros(n_out, np.int8),
            )
            act_in = n['div']
            pre_nodes = [helper.make_node('Div', [node.input[0], n['smooth']], [n['div']])]
        else:
            w_out_max = np.abs(values).max(1 if trans_b else 0).clip(1e-6)
            w_axis = 0 if trans_b else 1
            n_out = values.shape[0 if trans_b else 1]
            constants = dict(
                w=values.astype(ml_dtypes.bfloat16),
                ascale=np.array(max(float(np.max(activation)), 1e-6) / 448.0, dtype=ml_dtypes.bfloat16),
                wscale=(w_out_max / 448.0).astype(ml_dtypes.bfloat16),
                az=np.array(0, dtype=ml_dtypes.float8_e4m3fn),
                wz=np.zeros(n_out, dtype=ml_dtypes.float8_e4m3fn),
            )
            act_in = node.input[0]
            pre_nodes = []

        for key, value in constants.items():
            graph.graph.initializer.append(numpy_helper.from_array(value, n[key]))
        nodes += pre_nodes + [
            helper.make_node('QuantizeLinear', [act_in, n['ascale'], n['az']], [n['aq']]),
            helper.make_node('DequantizeLinear', [n['aq'], n['ascale'], n['az']], [n['adq']]),
            helper.make_node('QuantizeLinear', [n['w'], n['wscale'], n['wz']], [n['wq']], axis=w_axis),
            helper.make_node('DequantizeLinear', [n['wq'], n['wscale'], n['wz']], [n['wdq']], axis=w_axis),
        ]
        node.input[0], node.input[1] = n['adq'], n['wdq']
        nodes.append(node)
        changed.append(layer)

    if set(changed) != set(amax):
        raise RuntimeError(f'Exported quantized layers ({len(set(changed))}) do not match calibrated ({len(amax)})')

    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    used_inputs = {inp for nd in graph.graph.node for inp in nd.input} | {o.name for o in graph.graph.output}
    kept_inits = [init for init in graph.graph.initializer if init.name in used_inputs]
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(kept_inits)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    return changed


def build_engine(onnx_path, plan_path, max_batch, opt_batch=None):
    import tensorrt as trt

    opt_b = max(1, min(max_batch, opt_batch if opt_batch is not None else min(16, max_batch)))
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    for name, width in [('tokens', 64), ('meta', 12), ('moves', 256)]:
        profile.set_shape(name, (1, width), (opt_b, width), (max_batch, width))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT build failed')
    Path(plan_path).write_bytes(bytes(plan))
    return trt.__version__


def main():
    parser = argparse.ArgumentParser(description='Build a TensorRT INT8/FP8 engine from a NeuroChess checkpoint.')
    parser.add_argument('--model', required=True, help='path to the .pt checkpoint')
    parser.add_argument('--out', default='models', help='output directory')
    parser.add_argument('--name', help='output filename stem')
    parser.add_argument('--ffn-width', type=int, help='experimental retained FFN neurons per layer (full width 3584)')
    parser.add_argument('--quant', choices=('int8', 'fp8'), default='int8', help='quantization format (default: int8)')
    parser.add_argument('--quantize-smolgen', dest='quantize_smolgen', action='store_true', default=True,
                        help='quantize Smolgen linear and projection layers (default)')
    parser.add_argument('--no-quantize-smolgen', dest='quantize_smolgen', action='store_false',
                        help='keep Smolgen layers in BF16')
    parser.add_argument('--max-batch', type=int, default=64)
    parser.add_argument('--opt-batch', type=int, default=None,
                        help='preferred optimization profile batch size (default: min(16, max_batch))')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='device used for calibration and ONNX export')
    parser.add_argument('--keep-onnx', action='store_true')
    parser.add_argument('--ema', action='store_true',
                        help='load EMA weights from a training checkpoint (e.g. last.pt)')
    args = parser.parse_args()

    if args.max_batch < 1:
        parser.error('--max-batch must be positive')
    if args.opt_batch is not None and args.opt_batch < 1:
        parser.error('--opt-batch must be positive')
    if args.name is None:
        args.name = f'neurochess-13750-{args.quant}'
        if args.ffn_width is not None:
            args.name += f'-ffn{args.ffn_width}'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path, plan_path = out / f'{args.name}.onnx', out / f'{args.name}.plan'
    device = torch.device(args.device)
    start = time.perf_counter()

    model = load_model(args.model, device, use_ema=args.ema)
    for layer in model.modules():  # same BF16 weights autocast would use
        if isinstance(layer, nn.Linear):
            layer.to(dtype=torch.bfloat16)
    calibration = calibration_batch()
    if args.ffn_width is not None:
        from .ffn_pruning import prune_ffn
        prune_ffn(model, calibration, device, args.ffn_width)
    amax = activation_maxima(model, calibration, device, quantize_smolgen=args.quantize_smolgen)
    print(f'calibrated {len(amax)} layers in {time.perf_counter() - start:.1f}s', flush=True)

    dummy = (torch.zeros((8, 64), dtype=torch.int32, device=device), torch.zeros((8, 12), device=device),
             torch.zeros((8, 256), dtype=torch.int32, device=device))
    with torch.inference_mode(), autocast(device):
        torch.onnx.export(model, dummy, str(onnx_path), input_names=INPUTS, output_names=OUTPUTS,
                          dynamic_axes={name: {0: 'batch'} for name in INPUTS + OUTPUTS},
                          opset_version=18, dynamo=False)
    del model, dummy
    if device.type == 'cuda':
        torch.cuda.empty_cache()  # Give TensorRT access to the calibration workspace.
    changed = quantize_onnx(onnx_path, amax, quant=args.quant, quantize_smolgen=args.quantize_smolgen)
    print(f'quantized {len(changed)} matmuls ({args.quant}); building TensorRT engine...', flush=True)
    version = build_engine(onnx_path, plan_path, args.max_batch, opt_batch=args.opt_batch)
    if not args.keep_onnx:
        for path in out.glob(f'{args.name}.onnx*'):
            path.unlink()
    print(f'wrote {plan_path} ({time.perf_counter() - start:.1f}s)')


if __name__ == '__main__':
    main()
