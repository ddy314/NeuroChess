#!/usr/bin/env python3
"""Calibrate and build an Ada Lovelace (SM 8.9+) FP8 TensorRT engine from Lc0 BT6 ONNX.

Quantizes large Transformer MatMul/Gemm layers to FP8 E4M3FN using per-tensor
activation maxima calibrated on ``neurochess/calibration.fen`` (zero Iron Gate
overlap) and per-channel weight scales, while keeping embeddings, LayerNorms,
attention QK/SV softmax, and Policy/WDL/MLH heads in FP16 (with FP32 I/O).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import chess
import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.lc0_teacher import encode_lc0_classic_112
from scripts.build_lc0_trt import inspect_onnx


def load_calibration_planes(fen_path: Path, limit: int = 128) -> np.ndarray:
    boards = []
    for line in fen_path.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        boards.append(chess.Board(s))
        if len(boards) >= limit:
            break
    return np.stack([encode_lc0_classic_112([b]) for b in boards], axis=0).astype(np.float32)


def find_quantizable_nodes(
    model: onnx.ModelProto,
    min_dim: int = 512,
    head_hops: int = 4,
) -> list[tuple[onnx.NodeProto, str, bool]]:
    """Return ``(node, weight_init_name, trans_b)`` for large backbone MatMul/Gemm layers."""
    g = model.graph
    inits = {w.name: list(w.dims) for w in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}

    # Protect final output heads (within head_hops of any graph output) in FP16
    protected: set[str] = set()
    frontier = [o.name for o in g.output]
    for _ in range(head_hops):
        nxt = []
        for tname in frontier:
            nd = by_out.get(tname)
            if nd is None or nd.name in protected:
                continue
            protected.add(nd.name)
            nxt.extend(nd.input)
        frontier = nxt

    targets: list[tuple[onnx.NodeProto, str, bool]] = []
    for nd in g.node:
        if nd.op_type not in ('MatMul', 'Gemm') or nd.name in protected:
            continue
        if len(nd.input) < 2 or nd.input[1] not in inits:
            continue
        dims = inits[nd.input[1]]
        if len(dims) != 2 or dims[0] < min_dim or dims[1] < min_dim:
            continue
        trans_b = (nd.op_type == 'Gemm') and any(a.name == 'transB' and a.i == 1 for a in nd.attribute)
        targets.append((nd, nd.input[1], trans_b))
    return targets


def calibrate_activation_maxima(
    src_onnx: Path,
    act_tensor_names: list[str],
    planes: np.ndarray,
    batch_size: int = 16,
) -> dict[str, float]:
    """Capture scalar abs-max per activation tensor using ONNX Runtime."""
    import onnxruntime as ort

    unique_names = sorted(set(act_tensor_names))
    model = onnx.load(str(src_onnx), load_external_data=True)
    existing_outs = {o.name for o in model.graph.output}
    for tname in unique_names:
        if tname not in existing_outs:
            model.graph.output.append(helper.make_tensor_value_info(tname, TensorProto.FLOAT, None))

    cal_onnx = src_onnx.with_suffix('.cal.tmp.onnx')
    onnx.save(model, str(cal_onnx))
    del model

    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        avail = ort.get_available_providers()
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in avail else ['CPUExecutionProvider']
        print(f'  [cal] ORT providers={providers}, tensors={len(unique_names)}, pos={len(planes)}', flush=True)
        sess = ort.InferenceSession(str(cal_onnx), sess_options=opts, providers=providers)
        inp_name = sess.get_inputs()[0].name
        amax = {tname: 1e-6 for tname in unique_names}

        t0 = time.perf_counter()
        for start in range(0, len(planes), batch_size):
            batch = planes[start:start + batch_size]
            outs = sess.run(unique_names, {inp_name: batch})
            for tname, val in zip(unique_names, outs):
                m = float(np.max(np.abs(val)))
                if np.isfinite(m) and m > amax[tname]:
                    amax[tname] = m
        print(f'  [cal] Done in {time.perf_counter() - t0:.1f}s (max_act={max(amax.values()):.3f})', flush=True)
        return amax
    finally:
        cal_onnx.unlink(missing_ok=True)


def build_fp8_onnx(
    src_onnx: Path,
    dst_onnx: Path,
    amax: dict[str, float],
    min_dim: int = 512,
    head_hops: int = 4,
    headroom: float = 1.15,
) -> int:
    """Convert BT6 ONNX to strongly-typed FP16 with FP8 E4M3FN Q/DQ around large backbone GEMMs."""
    model = onnx.load(str(src_onnx), load_external_data=True)
    model.opset_import[0].version = 21
    g = model.graph

    targets = find_quantizable_nodes(model, min_dim=min_dim, head_hops=head_hops)
    target_map = {nd.name: (w_name, trans_b) for nd, w_name, trans_b in targets}
    weight_arrays = {
        w.name: numpy_helper.to_array(w).astype(np.float32)
        for w in g.initializer
        if w.name in {w_name for _, w_name, _ in targets}
    }

    # Cast all FP32 initializers to FP16
    new_inits = []
    for w in g.initializer:
        if w.data_type == TensorProto.FLOAT:
            arr16 = np.clip(numpy_helper.to_array(w), -65500.0, 65500.0).astype(np.float16)
            new_inits.append(numpy_helper.from_array(arr16, w.name))
        else:
            new_inits.append(w)
    del g.initializer[:]
    g.initializer.extend(new_inits)

    in_map = {inp.name: f'{inp.name}__cast' for inp in g.input if inp.type.tensor_type.elem_type == TensorProto.FLOAT}
    out_names = {out.name for out in g.output if out.type.tensor_type.elem_type == TensorProto.FLOAT}
    out_map = {name: f'{name}__lowp' for name in out_names}

    # Rewrite float-emitting ops to FP16 and insert FP8 Q/DQ around target GEMMs
    pre_nodes = [
        helper.make_node('Cast', [o], [c], to=TensorProto.FLOAT16, name=f'cast_in_{i}')
        for i, (o, c) in enumerate(in_map.items())
    ]
    post_nodes = [
        helper.make_node('Cast', [l], [o], to=TensorProto.FLOAT, name=f'cast_out_{i}')
        for i, (o, l) in enumerate(out_map.items())
    ]

    new_nodes = list(pre_nodes)
    quantized_count = 0
    for idx, node in enumerate(g.node):
        orig_in0 = node.input[0] if len(node.input) >= 1 else ''
        if node.op_type == 'ConstantOfShape':
            if not node.attribute:
                node.attribute.append(helper.make_attribute('value', numpy_helper.from_array(np.array([0.0], dtype=np.float16))))
            else:
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                        arr = np.clip(numpy_helper.to_array(attr.t), -65500.0, 65500.0).astype(np.float16)
                        attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))
        elif node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                    arr = np.clip(numpy_helper.to_array(attr.t), -65500.0, 65500.0).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))
                elif attr.name == 'value_float':
                    v = np.array(attr.f, dtype=np.float16)
                    attr.CopyFrom(helper.make_attribute('value', numpy_helper.from_array(v)))
        elif node.op_type == 'Cast':
            for attr in node.attribute:
                if attr.name == 'to' and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16
        else:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                    arr = np.clip(numpy_helper.to_array(attr.t), -65500.0, 65500.0).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))
                elif attr.name == 'dtype' and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16

        for i, name in enumerate(node.input):
            if name in in_map:
                node.input[i] = in_map[name]
            elif name in out_map:
                node.input[i] = out_map[name]
        for i, name in enumerate(node.output):
            if name in out_map:
                node.output[i] = out_map[name]

        if node.name in target_map and orig_in0 in amax:
            w_name, trans_b = target_map[node.name]
            w_arr = weight_arrays[w_name]
            w_axis = 0 if trans_b else 1
            n_out = w_arr.shape[0 if trans_b else 1]
            w_out_max = np.abs(w_arr).max(1 if trans_b else 0).clip(1e-6)
            act_max = max(float(amax[orig_in0]) * headroom, 1e-6)

            base = f'fp8_{idx}'
            ascale_name = f'{base}_ascale'
            wscale_name = f'{base}_wscale'
            az_name = f'{base}_az'
            wz_name = f'{base}_wz'
            aq_name, adq_name = f'{base}_aq', f'{base}_adq'
            wq_name, wdq_name = f'{base}_wq', f'{base}_wdq'

            # FP16 scale clamped to avoid subnormal underflow in fp16
            ascale = np.array(max(act_max / 448.0, 1e-5), dtype=np.float16)
            wscale = np.maximum(w_out_max / 448.0, 1e-5).astype(np.float16)
            az = np.array(0, dtype=ml_dtypes.float8_e4m3fn)
            wz = np.zeros(n_out, dtype=ml_dtypes.float8_e4m3fn)

            g.initializer.extend([
                numpy_helper.from_array(ascale, ascale_name),
                numpy_helper.from_array(wscale, wscale_name),
                numpy_helper.from_array(az, az_name),
                numpy_helper.from_array(wz, wz_name),
            ])
            new_nodes.extend([
                helper.make_node('QuantizeLinear', [node.input[0], ascale_name, az_name], [aq_name], name=f'{base}_qa'),
                helper.make_node('DequantizeLinear', [aq_name, ascale_name, az_name], [adq_name], name=f'{base}_dqa'),
                helper.make_node('QuantizeLinear', [node.input[1], wscale_name, wz_name], [wq_name], axis=w_axis, name=f'{base}_qw'),
                helper.make_node('DequantizeLinear', [wq_name, wscale_name, wz_name], [wdq_name], axis=w_axis, name=f'{base}_dqw'),
            ])
            node.input[0] = adq_name
            node.input[1] = wdq_name
            quantized_count += 1

        new_nodes.append(node)

    new_nodes.extend(post_nodes)
    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]
    onnx.save(model, str(dst_onnx))
    return quantized_count


def main() -> None:
    import tensorrt as trt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cal-fens', type=Path, default=ROOT / 'neurochess/calibration.fen')
    p.add_argument('--cal-limit', type=int, default=96)
    p.add_argument('--min-dim', type=int, default=512)
    p.add_argument('--head-hops', type=int, default=4)
    p.add_argument('--headroom', type=float, default=1.15)
    p.add_argument('--min-batch', type=int, default=1)
    p.add_argument('--opt-batch', type=int, default=64)
    p.add_argument('--max-batch', type=int, default=128)
    p.add_argument('--workspace-mb', type=int, default=8192)
    args = p.parse_args()

    t0 = time.perf_counter()
    meta = inspect_onnx(args.onnx)
    m_meta = onnx.load(str(args.onnx), load_external_data=False)
    targets = find_quantizable_nodes(m_meta, min_dim=args.min_dim, head_hops=args.head_hops)
    act_names = [nd.input[0] for nd, _, _ in targets]
    print(f'Found {len(targets)} quantizable backbone GEMM/MatMul nodes (min_dim={args.min_dim})', flush=True)
    del m_meta

    planes = load_calibration_planes(args.cal_fens, limit=args.cal_limit)
    amax = calibrate_activation_maxima(args.onnx, act_names, planes, batch_size=16)

    tmp_onnx = args.out.with_suffix('.fp8.tmp.onnx')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    q_cnt = build_fp8_onnx(
        args.onnx, tmp_onnx, amax,
        min_dim=args.min_dim, head_hops=args.head_hops, headroom=args.headroom,
    )
    print(f'Inserted FP8 E4M3FN Q/DQ on {q_cnt} GEMM/MatMul nodes; building TensorRT engine...', flush=True)

    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(tmp_onnx)):
            errs = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f'TRT ONNX parse failed:\n{errs}')

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_mb) << 20)
        config.builder_optimization_level = 3
        profile = builder.create_optimization_profile()
        for idx in range(network.num_inputs):
            t = network.get_input(idx)
            shape = list(t.shape)
            profile.set_shape(t.name, (args.min_batch, *shape[1:]), (args.opt_batch, *shape[1:]), (args.max_batch, *shape[1:]))
        config.add_optimization_profile(profile)

        t1 = time.perf_counter()
        plan_bytes = builder.build_serialized_network(network, config)
        if plan_bytes is None:
            raise RuntimeError('TRT FP8 build failed')
        args.out.write_bytes(bytes(plan_bytes))
    finally:
        tmp_onnx.unlink(missing_ok=True)

    meta.update(
        plan_path=str(args.out),
        precision='fp8',
        quantized_gemms=q_cnt,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
        tensorrt_version=trt.__version__,
    )
    args.out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(
        f'Built {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t1:.1f}s '
        f'(total {time.perf_counter() - t0:.1f}s)',
        flush=True,
    )


if __name__ == '__main__':
    main()
