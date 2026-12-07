#!/usr/bin/env python3
"""Build a strongly-typed TensorRT engine (FP16/BF16/FP32) and manifest from an Lc0 ONNX file."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def inspect_onnx(onnx_path: Path) -> dict:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    by_out = {o: n for n in model.graph.node for o in n.output}

    inputs = []
    for inp in model.graph.input:
        dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
        inputs.append(dict(name=inp.name, dims=dims, elem_type=inp.type.tensor_type.elem_type))

    outputs = []
    for out in model.graph.output:
        dims = [d.dim_param or d.dim_value for d in out.type.tensor_type.shape.dim]
        producer = by_out.get(out.name)
        op_type = producer.op_type if producer is not None else 'Unknown'
        outputs.append(dict(
            name=out.name,
            dims=dims,
            elem_type=out.type.tensor_type.elem_type,
            op_type=op_type,
            is_probabilities=(op_type == 'Softmax'),
        ))

    return dict(
        onnx_path=str(onnx_path),
        inputs=inputs,
        outputs=outputs,
        policy_name=next((o['name'] for o in outputs if 'policy' in o['name'].lower()), outputs[0]['name']),
        wdl_name=next((o['name'] for o in outputs if 'wdl' in o['name'].lower() or 'value' in o['name'].lower()), None),
        mlh_name=next((o['name'] for o in outputs if 'mlh' in o['name'].lower()), None),
    )


def cast_onnx_precision(src_onnx: Path, dst_onnx: Path, precision: str) -> None:
    """Convert an FP32 ONNX graph to strongly-typed FP16 or BF16 while keeping FP32 I/O."""
    import ml_dtypes
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if precision not in ('fp16', 'bf16'):
        raise ValueError(f'Unsupported cast precision: {precision}')
    target_proto = TensorProto.FLOAT16 if precision == 'fp16' else TensorProto.BFLOAT16
    target_np = np.float16 if precision == 'fp16' else ml_dtypes.bfloat16

    model = onnx.load(str(src_onnx), load_external_data=True)
    graph = model.graph

    new_inits = []
    for w in graph.initializer:
        if w.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(w).astype(target_np)
            new_inits.append(numpy_helper.from_array(arr, w.name))
        else:
            new_inits.append(w)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    in_map = {inp.name: f'{inp.name}__cast' for inp in graph.input if inp.type.tensor_type.elem_type == TensorProto.FLOAT}
    out_names = {out.name for out in graph.output if out.type.tensor_type.elem_type == TensorProto.FLOAT}
    out_map = {name: f'{name}__lowp' for name in out_names}

    for node in graph.node:
        if node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t).astype(target_np)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))
        for i, name in enumerate(node.input):
            if name in in_map:
                node.input[i] = in_map[name]
            elif name in out_map:
                node.input[i] = out_map[name]
        for i, name in enumerate(node.output):
            if name in out_map:
                node.output[i] = out_map[name]

    pre_nodes = [
        helper.make_node('Cast', inputs=[orig], outputs=[casted], to=target_proto, name=f'cast_in_{idx}')
        for idx, (orig, casted) in enumerate(in_map.items())
    ]
    post_nodes = [
        helper.make_node('Cast', inputs=[lowp], outputs=[orig], to=TensorProto.FLOAT, name=f'cast_out_{idx}')
        for idx, (orig, lowp) in enumerate(out_map.items())
    ]

    orig_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(pre_nodes + orig_nodes + post_nodes)
    del graph.value_info[:]
    onnx.save(model, str(dst_onnx))


def build_trt_plan(
    onnx_path: Path,
    plan_path: Path,
    meta: dict,
    min_batch: int = 1,
    opt_batch: int = 64,
    max_batch: int = 128,
    precision: str = 'fp16',
    workspace_mb: int = 2048,
) -> dict:
    import tensorrt as trt

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    parse_onnx = onnx_path
    tmp_onnx: Path | None = None
    if precision in ('fp16', 'bf16'):
        tmp_onnx = plan_path.with_suffix(f'.{precision}.tmp.onnx')
        cast_onnx_precision(onnx_path, tmp_onnx, precision)
        parse_onnx = tmp_onnx

    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(parse_onnx)):
            errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f'ONNX parse failed for {parse_onnx}:\n{errors}')

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) << 20)
        if precision == 'fp32':
            config.clear_flag(trt.BuilderFlag.TF32)

        profile = builder.create_optimization_profile()
        for idx in range(network.num_inputs):
            tensor = network.get_input(idx)
            shape = list(tensor.shape)
            if shape[0] == -1:
                min_s = (min_batch, *shape[1:])
                opt_s = (opt_batch, *shape[1:])
                max_s = (max_batch, *shape[1:])
                profile.set_shape(tensor.name, min_s, opt_s, max_s)
        config.add_optimization_profile(profile)

        plan_bytes = builder.build_serialized_network(network, config)
        if plan_bytes is None:
            raise RuntimeError(f'TensorRT build failed for {parse_onnx}')

        plan_path.write_bytes(bytes(plan_bytes))
    finally:
        if tmp_onnx is not None and tmp_onnx.exists():
            tmp_onnx.unlink()

    meta['plan_path'] = str(plan_path)
    meta['precision'] = precision
    meta['min_batch'] = min_batch
    meta['opt_batch'] = opt_batch
    meta['max_batch'] = max_batch
    meta['tensorrt_version'] = trt.__version__
    meta_path = plan_path.with_suffix('.meta.json')
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onnx', type=Path, required=True, help='Input Lc0 .onnx path')
    p.add_argument('--out', type=Path, default=None, help='Output .plan path')
    p.add_argument('--min-batch', type=int, default=1)
    p.add_argument('--opt-batch', type=int, default=64)
    p.add_argument('--max-batch', type=int, default=128)
    p.add_argument('--precision', choices=('fp16', 'bf16', 'fp32'), default='fp16')
    p.add_argument('--workspace-mb', type=int, default=2048)
    args = p.parse_args()

    out = args.out or args.onnx.with_name(f'{args.onnx.stem}-{args.precision}.plan')
    t0 = time.perf_counter()
    meta = inspect_onnx(args.onnx)
    print(f'Inspected {args.onnx}: inputs={meta["inputs"]} outputs={meta["outputs"]}', flush=True)
    meta = build_trt_plan(
        args.onnx, out, meta,
        min_batch=args.min_batch, opt_batch=args.opt_batch, max_batch=args.max_batch,
        precision=args.precision, workspace_mb=args.workspace_mb,
    )
    print(f'Wrote {out} + {out.with_suffix(".meta.json")} in {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
