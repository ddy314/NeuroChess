#!/usr/bin/env python3
"""High-throughput GPU Mistake-Book (错题本) active distillation with Lc0 BT6 on NVIDIA L4.

Architecture:
  1. Multi-source compiled C++ feeder (``libbt6_feeder.so``) streams high-Elo PGNs
     (preserving real 8-ply move history + repetitions), tactical Lichess Puzzles,
     and/or Lichess Eval FENs with O(1) key dedup and strict eval-set exclusion.
  2. Double-buffered CPU producer prepares the next macro-batch while the L4 GPU runs:
     - Pass 1a: Student (latest V4 ``best-ema.pt`` FP8 TRT) takes the exam.
     - Pass 1b: Teacher (Lc0 BT6 TRT) grades the exam (root Policy + WDL).
     - Vectorized GPU grader scores every position (Policy KL, blunder probability gap,
       Q-prior blunder gap, WDL value error, Q-root error) and selects the Mistake Book.
     - Pass 2: C++ expands 1-ply children (BT6 dynamic top-K UNION Student's chosen
       moves + exact checkmate/draw terminal checks), and BT6 TRT labels exact 1-ply Q.
  3. Background packer compresses completed shards into ``neurochess-shards-v1``
     ``.ncs.zst`` packs and publishes atomically to Google Drive (or local directory)
     with live ``catalog.json`` and ``status.json``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.encoding import split_for_key
from neurochess.lc0_decode import LC0_MOVE_TO_IDX
from neurochess.records import DTYPE, FLAG_FULL_ACTION
from scripts.data_shards import CATALOG, FORMAT, decode as ncs_decode, encode as ncs_encode
from scripts.distill_bt4_shards import build_move_id_to_lc0_lut

_KING_E1_STM_ID_OO = ((4 * 64 + 6) * 5) + 0
_KING_E1_STM_ID_OOO = ((4 * 64 + 2) * 5) + 0
_LC0_IDX_E1H1 = LC0_MOVE_TO_IDX['e1h1']
_LC0_IDX_E1A1 = LC0_MOVE_TO_IDX['e1a1']

SOURCE_TYPE_MAP = {'pgn': 0, 'puzzle': 1, 'eval': 2, 'fen': 3}


# ---------------------------------------------------------------------------
# C++ Feeder ctypes wrapper
# ---------------------------------------------------------------------------
class NativeFeeder:
    """Thin zero-copy wrapper around ``libbt6_feeder.so``."""

    def __init__(self, lib_path: Path, seed: int = 20261214):
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.feeder_create.argtypes = [ctypes.c_uint64]
        self._lib.feeder_create.restype = ctypes.c_void_p
        self._lib.feeder_destroy.argtypes = [ctypes.c_void_p]
        self._lib.feeder_load_exclude_keys_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.feeder_load_exclude_keys_file.restype = ctypes.c_size_t
        self._lib.feeder_load_exclude_fens_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.feeder_load_exclude_fens_file.restype = ctypes.c_size_t
        self._lib.feeder_open_source.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        self._lib.feeder_open_source.restype = ctypes.c_int
        self._lib.feeder_next_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.feeder_next_batch.restype = ctypes.c_int
        self._lib.feeder_expand_children.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._lib.feeder_expand_children.restype = ctypes.c_int
        self._lib.feeder_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._handle = self._lib.feeder_create(seed)

    def close(self) -> None:
        if self._handle:
            self._lib.feeder_destroy(self._handle)
            self._handle = None

    def load_exclude_keys(self, path: Path) -> int:
        return int(self._lib.feeder_load_exclude_keys_file(self._handle, str(path).encode('utf-8')))

    def load_exclude_fens(self, path: Path) -> int:
        return int(self._lib.feeder_load_exclude_fens_file(self._handle, str(path).encode('utf-8')))

    def open_source(
        self,
        source_type: str,
        path_or_cmd: str,
        *,
        min_elo: int = 2000,
        min_ply: int = 10,
        max_ply: int = 160,
        stride: int = 3,
        min_time_sec: int = 180,
        min_puzzle_rating: int = 1400,
        sample_puzzle_ply2: bool = True,
        rule50_scale: float = 1.0,
    ) -> bool:
        st = SOURCE_TYPE_MAP[source_type]
        ok = self._lib.feeder_open_source(
            self._handle,
            st,
            path_or_cmd.encode('utf-8'),
            int(min_elo),
            int(min_ply),
            int(max_ply),
            int(stride),
            int(min_time_sec),
            int(min_puzzle_rating),
            1 if sample_puzzle_ply2 else 0,
            float(rule50_scale),
        )
        return ok == 1

    def next_batch_into(
        self,
        batch_slot: int,
        max_count: int,
        tokens: np.ndarray,
        meta: np.ndarray,
        moves: np.ndarray,
        n_legal: np.ndarray,
        keys: np.ndarray,
        planes: np.ndarray,
        info: np.ndarray,
    ) -> int:
        return int(
            self._lib.feeder_next_batch(
                self._handle,
                int(batch_slot),
                int(max_count),
                tokens.ctypes.data,
                meta.ctypes.data,
                moves.ctypes.data,
                n_legal.ctypes.data,
                keys.ctypes.data,
                planes.ctypes.data,
                info.ctypes.data,
            )
        )

    def expand_children(
        self,
        batch_slot: int,
        req_cand_idx: np.ndarray,
        req_move_slot: np.ndarray,
        out_planes: np.ndarray,
        out_nn_req_idx: np.ndarray,
        out_term_q: np.ndarray,
        out_is_term: np.ndarray,
    ) -> int:
        n = len(req_cand_idx)
        if n == 0:
            return 0
        return int(
            self._lib.feeder_expand_children(
                self._handle,
                int(batch_slot),
                n,
                req_cand_idx.ctypes.data,
                req_move_slot.ctypes.data,
                out_planes.ctypes.data,
                out_nn_req_idx.ctypes.data,
                out_term_q.ctypes.data,
                out_is_term.ctypes.data,
            )
        )

    def stats(self) -> dict[str, int]:
        arr = np.zeros(6, dtype=np.uint64)
        self._lib.feeder_get_stats(self._handle, arr.ctypes.data)
        return dict(
            items_read=int(arr[0]),
            items_accepted=int(arr[1]),
            candidates_raw=int(arr[2]),
            dedup_skipped=int(arr[3]),
            emitted=int(arr[4]),
            keyset_size=int(arr[5]),
        )


# ---------------------------------------------------------------------------
# Fast zero-sync-overhead TensorRT Runners (GPU-resident outputs!)
# ---------------------------------------------------------------------------
class StudentTrtRunner:
    """High-throughput TensorRT FP8/INT8 runner for NeuroChess V4 student."""

    def __init__(self, plan_path: Path, batch_size: int = 64):
        import tensorrt as trt

        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(Path(plan_path).read_bytes())
        if self._engine is None:
            raise RuntimeError(f'Failed to deserialize student plan: {plan_path}')
        self._ctx = self._engine.create_execution_context()
        prof = self._engine.get_tensor_profile_shape('tokens', 0)
        self.max_batch = int(prof[2][0])
        self.batch_size = min(int(batch_size), self.max_batch)

        self._tok = torch.empty((self.max_batch, 64), dtype=torch.int32, device='cuda')
        self._meta = torch.empty((self.max_batch, 12), dtype=torch.float32, device='cuda')
        self._moves = torch.empty((self.max_batch, 256), dtype=torch.int32, device='cuda')
        self._pol = torch.empty((self.max_batch, 256), dtype=torch.float32, device='cuda')
        self._q = torch.empty((self.max_batch, 256), dtype=torch.float32, device='cuda')
        self._wdl = torch.empty((self.max_batch, 3), dtype=torch.float32, device='cuda')

    def eval_gpu(
        self,
        tokens_gpu: torch.Tensor,
        meta_gpu: torch.Tensor,
        moves_gpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run batched student inference keeping all inputs & outputs on GPU."""
        n = int(tokens_gpu.shape[0])
        out_pol = torch.empty((n, 256), dtype=torch.float32, device='cuda')
        out_q = torch.empty((n, 256), dtype=torch.float32, device='cuda')
        out_wdl = torch.empty((n, 3), dtype=torch.float32, device='cuda')
        stream = torch.cuda.current_stream().cuda_stream

        bs_max = self.batch_size
        for start in range(0, n, bs_max):
            bs = min(bs_max, n - start)
            self._tok[:bs].copy_(tokens_gpu[start:start + bs])
            self._meta[:bs].copy_(meta_gpu[start:start + bs])
            self._moves[:bs].copy_(moves_gpu[start:start + bs])
            self._ctx.set_input_shape('tokens', (bs, 64))
            self._ctx.set_input_shape('meta', (bs, 12))
            self._ctx.set_input_shape('moves', (bs, 256))
            self._ctx.set_tensor_address('tokens', self._tok[:bs].data_ptr())
            self._ctx.set_tensor_address('meta', self._meta[:bs].data_ptr())
            self._ctx.set_tensor_address('moves', self._moves[:bs].data_ptr())
            self._ctx.set_tensor_address('policy', self._pol[:bs].data_ptr())
            self._ctx.set_tensor_address('q', self._q[:bs].data_ptr())
            self._ctx.set_tensor_address('wdl_logits', self._wdl[:bs].data_ptr())
            if not self._ctx.execute_async_v3(stream):
                raise RuntimeError('Student TRT execute_async_v3 failed')
            out_pol[start:start + bs].copy_(self._pol[:bs])
            out_q[start:start + bs].copy_(self._q[:bs])
            out_wdl[start:start + bs].copy_(self._wdl[:bs])
        return out_pol, out_q, out_wdl

    def close(self) -> None:
        self._ctx = None
        self._engine = None
        self._runtime = None


class Bt6TrtRunner:
    """High-throughput TensorRT runner for Lc0 BT6 with GPU-resident outputs & pinned H2D."""

    def __init__(self, plan_path: Path, batch_size: int | None = None):
        import tensorrt as trt

        self.plan_path = Path(plan_path)
        meta_path = self.plan_path.with_suffix('.meta.json')
        self.meta = json.loads(meta_path.read_text(encoding='utf-8'))
        self.input_name: str = self.meta['inputs'][0]['name']
        self.input_dims = list(self.meta['inputs'][0]['dims'])
        self.policy_name: str = self.meta['policy_name']
        self.wdl_name: str = self.meta['wdl_name']
        self.max_batch: int = int(self.meta['max_batch'])
        self.opt_batch: int = int(self.meta.get('opt_batch', self.max_batch))
        self.batch_size: int = min(int(batch_size or self.opt_batch), self.max_batch)

        out_meta = {o['name']: o for o in self.meta['outputs']}
        self.policy_is_probs: bool = bool(out_meta[self.policy_name].get('is_probabilities', False))
        self.wdl_is_probs: bool = bool(out_meta[self.wdl_name].get('is_probabilities', True))

        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.plan_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f'Failed to deserialize BT6 plan: {self.plan_path}')
        self._ctx = self._engine.create_execution_context()

        in_tail = tuple(int(d) for d in self.input_dims[1:])
        self._in_gpu = torch.empty((self.max_batch, *in_tail), dtype=torch.float32, device='cuda')
        self._in_pins = [
            torch.empty((self.max_batch, *in_tail), dtype=torch.float32, pin_memory=True),
            torch.empty((self.max_batch, *in_tail), dtype=torch.float32, pin_memory=True),
        ]
        self._h2d_events = [torch.cuda.Event(), torch.cuda.Event()]
        self._out_gpu = {}
        for o in self.meta['outputs']:
            shape = tuple([self.max_batch] + [int(d) for d in o['dims'][1:]])
            self._out_gpu[o['name']] = torch.empty(shape, dtype=torch.float32, device='cuda')

    def eval_planes_gpu(
        self,
        planes_np: np.ndarray,
        *,
        need_policy: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Evaluate ``(N, 112, 8, 8)`` planes and return GPU tensors ``(pol_1858, wdl_probs)``."""
        n = int(planes_np.shape[0])
        if n == 0:
            pol_empty = torch.empty((0, 1858), dtype=torch.float32, device='cuda') if need_policy else None
            return pol_empty, torch.empty((0, 3), dtype=torch.float32, device='cuda')

        out_pol = torch.empty((n, 1858), dtype=torch.float32, device='cuda') if need_policy else None
        out_wdl = torch.empty((n, 3), dtype=torch.float32, device='cuda')
        stream = torch.cuda.current_stream().cuda_stream
        bs_max = self.batch_size

        for chunk_idx, start in enumerate(range(0, n, bs_max)):
            bs = min(bs_max, n - start)
            pslot = chunk_idx & 1
            if chunk_idx >= 2:
                # Only wait for H2D DMA on this ping-pong slot, NOT the TRT compute kernel!
                self._h2d_events[pslot].synchronize()
            pin = self._in_pins[pslot][:bs]
            pin.numpy()[:] = planes_np[start:start + bs]
            self._in_gpu[:bs].copy_(pin, non_blocking=True)
            self._h2d_events[pslot].record()

            self._ctx.set_input_shape(self.input_name, (bs, *self._in_gpu.shape[1:]))
            self._ctx.set_tensor_address(self.input_name, self._in_gpu[:bs].data_ptr())
            for name, buf in self._out_gpu.items():
                self._ctx.set_tensor_address(name, buf[:bs].data_ptr())
            if not self._ctx.execute_async_v3(stream):
                raise RuntimeError('BT6 TRT execute_async_v3 failed')

            if need_policy:
                out_pol[start:start + bs].copy_(self._out_gpu[self.policy_name][:bs])
            wdl_slice = self._out_gpu[self.wdl_name][:bs]
            if not self.wdl_is_probs:
                wdl_slice = torch.softmax(wdl_slice, dim=-1)
            out_wdl[start:start + bs].copy_(wdl_slice)

        # Ensure pinned buffers are safe before returning
        for ev in self._h2d_events:
            ev.synchronize()
        return out_pol, out_wdl

    def close(self) -> None:
        self._ctx = None
        self._engine = None
        self._runtime = None


# ---------------------------------------------------------------------------
# Async Compact Shard Packer & Atomic Drive Publisher (neurochess-shards-v1)
# ---------------------------------------------------------------------------
class StreamingPackPublisher:
    """Packs DTYPE rows into ``.ncs.zst`` shards and updates ``catalog.json`` atomically."""

    def __init__(
        self,
        publish_dir: Path,
        source_name: str = 'bt6_mistakes',
        pack_rows: int = 65_536,
        zstd_level: int = 9,
        resume: bool = True,
        provenance: dict | None = None,
    ):
        self.publish_dir = Path(publish_dir)
        self.source_name = source_name
        self.pack_rows = int(pack_rows)
        self.zstd_level = int(zstd_level)
        self.provenance = dict(provenance or {})
        self.publish_dir.mkdir(parents=True, exist_ok=True)
        (self.publish_dir / self.source_name).mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._shards: list[dict] = []
        self._next_idx: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
        self._published_counts: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
        self._verified_once = False

        cat_path = self.publish_dir / CATALOG
        if resume and cat_path.exists():
            old = json.loads(cat_path.read_text(encoding='utf-8'))
            self._shards = list(old.get('shards', []))
            for item in self._shards:
                if item.get('source') == self.source_name:
                    sp = item['split']
                    self._published_counts[sp] += int(item['rows'])
                    # Extract shard index from path like "bt6_mistakes/train-000003.ncs.zst"
                    stem = Path(item['path']).name.split('.')[0]
                    idx = int(stem.split('-')[-1])
                    self._next_idx[sp] = max(self._next_idx[sp], idx + 1)

        self._buffers: dict[str, list[np.ndarray]] = {'train': [], 'val': [], 'test': []}
        self._buf_rows: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
        self._q: queue.Queue[tuple[str, np.ndarray] | None] = queue.Queue(maxsize=4)
        self._err: BaseException | None = None
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def load_existing_keys(self) -> set[bytes]:
        """Load canonical keys from already-published shards for restart-safe dedup."""
        keys: set[bytes] = set()
        for item in self._shards:
            p = self.publish_dir / item['path']
            if not p.exists():
                continue
            rows = ncs_decode(p.read_bytes())
            for k in rows['key']:
                keys.add(k.tobytes())
        return keys

    def _run_worker(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    self._q.task_done()
                    return
                split, arr = item
                self._write_pack(split, arr)
                self._q.task_done()
        except BaseException as exc:
            self._err = exc

    def _write_pack(self, split: str, arr: np.ndarray) -> None:
        if len(arr) == 0:
            return
        t0 = time.perf_counter()
        blob = ncs_encode(arr, level=self.zstd_level)
        if not self._verified_once:
            decoded = ncs_decode(blob)
            if len(decoded) != len(arr) or not np.array_equal(decoded.view('u1'), arr.view('u1')):
                raise RuntimeError('Compact shard round-trip byte verification failed!')
            self._verified_once = True

        sha = hashlib.sha256(blob).hexdigest()
        with self._lock:
            idx = self._next_idx[split]
            self._next_idx[split] = idx + 1

        rel_path = f'{self.source_name}/{split}-{idx:06d}.ncs.zst'
        final_path = self.publish_dir / rel_path
        tmp_path = self.publish_dir / f'{rel_path}.tmp'
        tmp_path.write_bytes(blob)
        os.replace(tmp_path, final_path)

        entry = dict(
            path=rel_path,
            source=self.source_name,
            split=split,
            rows=int(len(arr)),
            bytes=int(len(blob)),
            sha256=sha,
        )
        with self._lock:
            self._shards.append(entry)
            self._published_counts[split] += int(len(arr))
            self._write_catalog_locked()

        dt = time.perf_counter() - t0
        ratio = 100.0 * (1.0 - len(blob) / (len(arr) * DTYPE.itemsize))
        print(
            f'  [publish] {rel_path}: {len(arr):,} rows -> {len(blob)/1e6:.2f} MB '
            f'({ratio:.1f}% saved) in {dt:.1f}s | total_published={sum(self._published_counts.values()):,}',
            flush=True,
        )

    def _write_catalog_locked(self) -> None:
        catalog = dict(
            format=FORMAT,
            dataset_manifest=dict(
                schema=2,
                counts=dict(self._published_counts),
                row_bytes=DTYPE.itemsize,
            ),
            source_provenance={self.source_name: self.provenance},
            shards=self._shards,
        )
        cat_path = self.publish_dir / CATALOG
        tmp = self.publish_dir / f'{CATALOG}.tmp'
        tmp.write_text(json.dumps(catalog, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, cat_path)

    def add_rows(self, rows: np.ndarray) -> None:
        if self._err is not None:
            raise self._err
        if len(rows) == 0:
            return
        # Vectorized deterministic 98/1/1 split by little-endian uint64 key[:8] % 100
        buckets = rows['key'][:, :8].copy().view('<u8').ravel() % 100
        for split, mask in (
            ('train', buckets >= 2),
            ('val', buckets == 0),
            ('test', buckets == 1),
        ):
            sub = rows[mask]
            if len(sub) == 0:
                continue
            self._buffers[split].append(sub)
            self._buf_rows[split] += len(sub)
            limit = self.pack_rows if split == 'train' else min(self.pack_rows, 16_384)
            while self._buf_rows[split] >= limit:
                merged = np.concatenate(self._buffers[split], axis=0)
                chunk = np.ascontiguousarray(merged[:limit])
                rem = merged[limit:]
                self._buffers[split] = [rem] if len(rem) > 0 else []
                self._buf_rows[split] = len(rem)
                self._q.put((split, chunk))

    def flush_all(self, provenance_update: dict | None = None) -> dict[str, int]:
        if provenance_update:
            with self._lock:
                self.provenance.update(provenance_update)
        for split in ('train', 'val', 'test'):
            if self._buf_rows[split] > 0:
                merged = np.ascontiguousarray(np.concatenate(self._buffers[split], axis=0))
                self._buffers[split].clear()
                self._buf_rows[split] = 0
                for start in range(0, len(merged), self.pack_rows):
                    self._q.put((split, np.ascontiguousarray(merged[start:start + self.pack_rows])))
        self._q.join()
        if self._err is not None:
            raise self._err
        with self._lock:
            self._write_catalog_locked()
            return dict(self._published_counts)

    def close(self, provenance_update: dict | None = None) -> dict[str, int]:
        counts = self.flush_all(provenance_update=provenance_update)
        self._q.put(None)
        self._worker.join(timeout=30.0)
        return counts

    def published_total(self) -> int:
        with self._lock:
            return sum(self._published_counts.values())

    def write_status(self, payload: dict) -> None:
        st_path = self.publish_dir / 'status.json'
        tmp = self.publish_dir / 'status.json.tmp'
        tmp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, st_path)


# ---------------------------------------------------------------------------
# Multi-source Interleaved Double-Buffered Producer
# ---------------------------------------------------------------------------
class BatchSlotBuffers:
    def __init__(self, cap: int):
        self.tokens = np.zeros((cap, 64), dtype=np.uint8)
        self.meta = np.zeros((cap, 12), dtype=np.float32)
        self.moves = np.full((cap, 256), -1, dtype=np.int16)
        self.n_legal = np.zeros(cap, dtype=np.int16)
        self.keys = np.zeros((cap, 16), dtype=np.uint8)
        self.planes = np.zeros((cap, 112, 8, 8), dtype=np.float32)
        self.info = np.zeros((cap, 4), dtype=np.int32)


class MultiSourceProducer:
    """Interleaves multiple weighted C++ sources (e.g. Puzzles + PGNs) with double buffering."""

    def __init__(
        self,
        lib_path: Path,
        source_specs: Sequence[tuple[str, str, float]],
        exclude_keys: Sequence[Path],
        exclude_fens: Sequence[Path],
        macro_batch: int,
        *,
        min_elo: int = 2000,
        min_ply: int = 10,
        max_ply: int = 160,
        stride: int = 3,
        min_time_sec: int = 180,
        min_puzzle_rating: int = 1400,
        sample_puzzle_ply2: bool = True,
        rule50_scale: float = 1.0,
        seed: int = 20261214,
    ):
        self.macro_batch = int(macro_batch)
        self.feeders: list[NativeFeeder] = []
        self.weights: list[float] = []
        self.labels: list[str] = []
        self.active: list[bool] = []
        self.slots = [BatchSlotBuffers(self.macro_batch), BatchSlotBuffers(self.macro_batch)]
        self._slot_slices: list[list[tuple[int, int, int]]] = [[], []]  # per slot: [(feeder_idx, off, count)]

        for idx, (stype, path_or_cmd, weight) in enumerate(source_specs):
            f = NativeFeeder(lib_path, seed=seed + idx * 1009)
            n_ex_k = sum(f.load_exclude_keys(p) for p in exclude_keys if p.exists())
            n_ex_f = sum(f.load_exclude_fens(p) for p in exclude_fens if p.exists())
            ok = f.open_source(
                stype,
                path_or_cmd,
                min_elo=min_elo,
                min_ply=min_ply,
                max_ply=max_ply,
                stride=stride,
                min_time_sec=min_time_sec,
                min_puzzle_rating=min_puzzle_rating,
                sample_puzzle_ply2=sample_puzzle_ply2,
                rule50_scale=rule50_scale,
            )
            if not ok:
                raise RuntimeError(f'Failed to open source {stype}:{path_or_cmd}')
            print(
                f'  [feeder {idx}] opened {stype}:{path_or_cmd} (weight={weight:.2f}, '
                f'excluded={n_ex_k + n_ex_f:,} keys)',
                flush=True,
            )
            self.feeders.append(f)
            self.weights.append(float(weight))
            self.labels.append(f'{stype}:{Path(path_or_cmd).name}')
            self.active.append(True)

    def fill_slot(self, slot_idx: int) -> int:
        buf = self.slots[slot_idx]
        active_idxs = [i for i, a in enumerate(self.active) if a]
        if not active_idxs:
            self._slot_slices[slot_idx] = []
            return 0

        w_sum = sum(self.weights[i] for i in active_idxs)
        quotas = {}
        rem = self.macro_batch
        for k, i in enumerate(active_idxs):
            if k == len(active_idxs) - 1:
                q = rem
            else:
                q = max(1, int(round(self.macro_batch * self.weights[i] / w_sum)))
                q = min(q, rem)
            quotas[i] = q
            rem -= q

        slices: list[tuple[int, int, int]] = []
        offset = 0
        # First pass: draw proportional quotas from each active source
        for i in active_idxs:
            q = quotas[i]
            if q <= 0 or offset >= self.macro_batch:
                continue
            got = self.feeders[i].next_batch_into(
                slot_idx,
                q,
                buf.tokens[offset:offset + q],
                buf.meta[offset:offset + q],
                buf.moves[offset:offset + q],
                buf.n_legal[offset:offset + q],
                buf.keys[offset:offset + q],
                buf.planes[offset:offset + q],
                buf.info[offset:offset + q],
            )
            if got < q:
                self.active[i] = False
                print(f'  [feeder {i}] source exhausted ({self.labels[i]}): stats={self.feeders[i].stats()}', flush=True)
            if got > 0:
                slices.append((i, offset, got))
                offset += got

        self._slot_slices[slot_idx] = slices
        return offset

    def expand_children_for_slot(
        self,
        slot_idx: int,
        req_cand_idx: np.ndarray,
        req_move_slot: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Expand 1-ply children across all source slices in ``slot_idx``."""
        total_req = len(req_cand_idx)
        if total_req == 0:
            return (
                np.zeros((0, 112, 8, 8), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.uint8),
            )

        out_planes = np.empty((total_req, 112, 8, 8), dtype=np.float32)
        out_nn_req_idx = np.empty(total_req, dtype=np.int32)
        out_term_q = np.zeros(total_req, dtype=np.float32)
        out_is_term = np.zeros(total_req, dtype=np.uint8)

        nn_cursor = 0
        for f_idx, off, cnt in self._slot_slices[slot_idx]:
            mask = (req_cand_idx >= off) & (req_cand_idx < off + cnt)
            sub_pos = np.flatnonzero(mask)
            if len(sub_pos) == 0:
                continue
            local_ci = np.ascontiguousarray(req_cand_idx[sub_pos] - off, dtype=np.int32)
            local_sl = np.ascontiguousarray(req_move_slot[sub_pos], dtype=np.int16)
            sub_planes = out_planes[nn_cursor:nn_cursor + len(sub_pos)]
            sub_nn_local = np.empty(len(sub_pos), dtype=np.int32)
            sub_tq = np.zeros(len(sub_pos), dtype=np.float32)
            sub_it = np.zeros(len(sub_pos), dtype=np.uint8)

            nn_cnt = self.feeders[f_idx].expand_children(
                slot_idx,
                local_ci,
                local_sl,
                sub_planes,
                sub_nn_local,
                sub_tq,
                sub_it,
            )
            out_term_q[sub_pos] = sub_tq
            out_is_term[sub_pos] = sub_it
            if nn_cnt > 0:
                out_nn_req_idx[nn_cursor:nn_cursor + nn_cnt] = sub_pos[sub_nn_local[:nn_cnt]]
                nn_cursor += nn_cnt

        return out_planes[:nn_cursor], out_nn_req_idx[:nn_cursor], out_term_q, out_is_term

    def combined_stats(self) -> list[dict]:
        return [dict(label=lbl, active=act, **f.stats()) for lbl, act, f in zip(self.labels, self.active, self.feeders)]

    def close(self) -> None:
        for f in self.feeders:
            f.close()


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def parse_source_spec(spec: str) -> tuple[str, str, float]:
    """Parse ``type:path[:weight]`` (supports ``pgn:cmd:...`` with ``@weight`` suffix too)."""
    weight = 1.0
    if '@' in spec:
        spec, w_str = spec.rsplit('@', 1)
        weight = float(w_str)
    stype, rest = spec.split(':', 1)
    if stype not in SOURCE_TYPE_MAP:
        raise ValueError(f'Unknown source type {stype!r}; expected one of {tuple(SOURCE_TYPE_MAP)}')
    return stype, rest, weight


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student-plan', type=Path, required=True, help='Student NeuroChess TensorRT .plan')
    p.add_argument('--bt6-plan', type=Path, required=True, help='Teacher BT6 TensorRT .plan')
    p.add_argument('--feeder-lib', type=Path, required=True, help='Compiled libbt6_feeder.so path')
    p.add_argument('--source', action='append', required=True,
                   help='Source spec: type:path[@weight], e.g. pgn:/path/file.pgn.zst@3 puzzle:/path/p.csv.zst@1')
    p.add_argument('--publish-dir', type=Path, required=True, help='Output directory for .ncs.zst pack + catalog.json')
    p.add_argument('--source-name', default='bt6_mistakes', help='Dataset source name inside catalog.json')
    p.add_argument('--exclude-keys', type=Path, action='append', default=[], help='Binary 16-byte key exclusion file(s)')
    p.add_argument('--exclude-fens', type=Path, action='append', default=[], help='FEN exclusion file(s)')
    p.add_argument('--target-rows', type=int, default=0, help='Stop after writing this many mistake rows (0 = until sources EOF)')
    p.add_argument('--macro-batch', type=int, default=1024, help='Candidates per double-buffered macro-batch')
    p.add_argument('--student-batch', type=int, default=64, help='Student TRT batch size')
    p.add_argument('--bt6-batch', type=int, default=128, help='BT6 TRT batch size')
    p.add_argument('--pack-rows', type=int, default=65536, help='Rows per published train .ncs.zst shard')
    p.add_argument('--zstd-level', type=int, default=9)
    p.add_argument('--no-resume', action='store_true')

    # Source filtering options
    p.add_argument('--min-elo', type=int, default=2000)
    p.add_argument('--min-ply', type=int, default=10)
    p.add_argument('--max-ply', type=int, default=160)
    p.add_argument('--stride', type=int, default=3)
    p.add_argument('--min-time-sec', type=int, default=180)
    p.add_argument('--min-puzzle-rating', type=int, default=1400)
    p.add_argument('--no-puzzle-ply2', action='store_true')
    p.add_argument('--rule50-scale', type=float, default=1.0)

    # Mistake-book grading & selection thresholds
    p.add_argument('--kl-thr', type=float, default=0.35, help='Policy KL mistake trigger')
    p.add_argument('--gap-thr', type=float, default=0.20, help='BT6 policy mass gap trigger (top1 - student_pick)')
    p.add_argument('--val-thr', type=float, default=0.12, help='WDL value error mistake trigger')
    p.add_argument('--min-keep-rate', type=float, default=0.22, help='Minimum fraction kept per macro-batch')
    p.add_argument('--max-keep-rate', type=float, default=0.42, help='Maximum fraction kept per macro-batch')
    p.add_argument('--anchor-rate', type=float, default=0.03, help='Small uniform non-trivial anchor fraction')

    # Pass-2 1-ply Q expansion budget
    p.add_argument('--full-action-max-legal', type=int, default=10, help='Expand all legal moves if n_legal <= this')
    p.add_argument('--q-mass-target', type=float, default=0.95, help='Dynamic BT6 cumulative policy mass target for 1-ply Q')
    p.add_argument('--min-top-k', type=int, default=4)
    p.add_argument('--max-top-k', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261214)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    source_specs = [parse_source_spec(s) for s in args.source]

    stop_flag = False

    def _on_signal(signum, _frame):
        nonlocal stop_flag
        print(f'\n[signal {signum}] Graceful shutdown requested; flushing active shards...', flush=True)
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    print('=== Initializing BT6 Mistake-Book Pipeline ===', flush=True)
    student = StudentTrtRunner(args.student_plan, batch_size=args.student_batch)
    teacher = Bt6TrtRunner(args.bt6_plan, batch_size=args.bt6_batch)
    print(
        f'  [gpu] Student={args.student_plan.name} (bs={student.batch_size}) | '
        f'Teacher={args.bt6_plan.name} (bs={teacher.batch_size}, pol_probs={teacher.policy_is_probs}, wdl_probs={teacher.wdl_is_probs})',
        flush=True,
    )

    lut_gpu = torch.from_numpy(build_move_id_to_lc0_lut()).to(device='cuda', dtype=torch.int64)

    provenance = dict(
        pipeline='bt6_mistake_book_v1',
        student_plan=args.student_plan.name,
        bt6_plan=args.bt6_plan.name,
        sources=[f'{s}:{Path(p).name}@{w}' for s, p, w in source_specs],
        thresholds=dict(
            kl=args.kl_thr,
            gap=args.gap_thr,
            val=args.val_thr,
            min_keep_rate=args.min_keep_rate,
            max_keep_rate=args.max_keep_rate,
            anchor_rate=args.anchor_rate,
        ),
        pass2_q=dict(
            full_action_max_legal=args.full_action_max_legal,
            q_mass_target=args.q_mass_target,
            min_top_k=args.min_top_k,
            max_top_k=args.max_top_k,
            includes_student_top_moves=True,
        ),
    )
    publisher = StreamingPackPublisher(
        args.publish_dir,
        source_name=args.source_name,
        pack_rows=args.pack_rows,
        zstd_level=args.zstd_level,
        resume=not args.no_resume,
        provenance=provenance,
    )

    # Cross-source & cross-restart dedup set for kept rows (also loaded into C++ feeders!)
    kept_keys_seen: set[bytes] = publisher.load_existing_keys()
    exclude_key_files = list(args.exclude_keys)
    resume_keys_tmp: Path | None = None
    if kept_keys_seen:
        print(f'  [resume] loaded {len(kept_keys_seen):,} existing published keys for zero-waste dedup', flush=True)
        resume_keys_tmp = Path(f'/tmp/bt6_resume_keys_{os.getpid()}.bin')
        resume_keys_tmp.write_bytes(b''.join(kept_keys_seen))
        exclude_key_files.append(resume_keys_tmp)

    try:
        producer = MultiSourceProducer(
            args.feeder_lib,
            source_specs,
            exclude_key_files,
            args.exclude_fens,
            args.macro_batch,
            min_elo=args.min_elo,
            min_ply=args.min_ply,
            max_ply=args.max_ply,
            stride=args.stride,
            min_time_sec=args.min_time_sec,
            min_puzzle_rating=args.min_puzzle_rating,
            sample_puzzle_ply2=not args.no_puzzle_ply2,
            rule50_scale=args.rule50_scale,
            seed=args.seed,
        )
    finally:
        if resume_keys_tmp is not None and resume_keys_tmp.exists():
            resume_keys_tmp.unlink()
    rng = np.random.default_rng(args.seed)

    # Running telemetry counters
    t0 = time.perf_counter()
    last_log_t = t0
    scanned_total = 0
    kept_total = 0
    mistake_flagged_total = 0
    pass1_evals = 0
    pass2_evals = 0
    pass2_term_hits = 0
    mate1_refined = 0
    sum_kl_scan = 0.0
    sum_kl_kept = 0.0
    sum_val_scan = 0.0
    sum_val_kept = 0.0
    sum_top1_miss_scan = 0
    sum_top1_miss_kept = 0
    sum_q_cov = 0
    sum_n_legal_kept = 0
    sum_full_action_kept = 0
    kept_by_source: dict[int, int] = {}

    # Double-buffered CPU feeder executor (1 thread -> overlaps C++ PGN/Puzzle decoding with GPU!)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        cur_slot = 0
        next_fut: Future[int] = pool.submit(producer.fill_slot, cur_slot)

        while not stop_flag:
            b = next_fut.result()
            if b <= 0:
                break
            # Immediately prefetch next macro-batch into the OTHER buffer slot!
            nxt_slot = cur_slot ^ 1
            if not stop_flag and (args.target_rows <= 0 or kept_total < args.target_rows):
                next_fut = pool.submit(producer.fill_slot, nxt_slot)
            else:
                next_fut = None

            buf = producer.slots[cur_slot]
            toks_np = buf.tokens[:b]
            meta_np = buf.meta[:b]
            moves_np = buf.moves[:b]
            nleg_np = buf.n_legal[:b]
            keys_np = buf.keys[:b]
            planes_np = buf.planes[:b]
            info_np = buf.info[:b]

            # --- Pass 1a: Student FP8 TRT on GPU ---
            toks_gpu = torch.from_numpy(toks_np).to(device='cuda', dtype=torch.int32, non_blocking=True)
            meta_gpu = torch.from_numpy(meta_np).to(device='cuda', dtype=torch.float32, non_blocking=True)
            moves_gpu = torch.from_numpy(moves_np).to(device='cuda', dtype=torch.int32, non_blocking=True)
            s_pol_logits, s_q, s_wdl_logits = student.eval_gpu(toks_gpu, meta_gpu, moves_gpu)

            # --- Pass 1b: Teacher BT6 TRT on GPU ---
            t_pol_1858, t_wdl_gpu = teacher.eval_planes_gpu(planes_np, need_policy=True)
            pass1_evals += b

            # --- Vectorized GPU Mistake Grading ---
            safe_mids = moves_gpu.clamp(min=0, max=20479).long()
            lc0_idx = lut_gpu[safe_mids]
            king_e1 = (toks_gpu[:, 4] == 6).unsqueeze(1)
            lc0_idx = torch.where(king_e1 & (moves_gpu == _KING_E1_STM_ID_OO), _LC0_IDX_E1H1, lc0_idx)
            lc0_idx = torch.where(king_e1 & (moves_gpu == _KING_E1_STM_ID_OOO), _LC0_IDX_E1A1, lc0_idx)
            legal = (moves_gpu >= 0) & (lc0_idx >= 0)

            safe_lc0 = lc0_idx.clamp(min=0)
            t_raw = torch.gather(t_pol_1858, 1, safe_lc0)
            if teacher.policy_is_probs:
                bt6_p = torch.where(legal, t_raw.clamp_min(0.0), torch.zeros_like(t_raw))
                bt6_p = bt6_p / bt6_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            else:
                t_logits = t_raw.masked_fill(~legal, -1e9)
                bt6_p = torch.softmax(t_logits, dim=-1)
                bt6_p = torch.where(legal, bt6_p, torch.zeros_like(bt6_p))
                bt6_p = bt6_p / bt6_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            t_wdl = t_wdl_gpu.clamp_min(0.0)
            t_wdl = t_wdl / t_wdl.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            s_pol_m = s_pol_logits.masked_fill(~legal, -1e9)
            s_p = torch.softmax(s_pol_m, dim=-1)
            s_q_c = s_q.clamp(-1.0, 1.0)
            mean_sq = (s_p * s_q_c).sum(dim=-1, keepdim=True)
            s_qprior = (s_pol_logits + 2.0 * (s_q_c - mean_sq)).masked_fill(~legal, -1e9)

            pol_kl = (bt6_p * (bt6_p.clamp_min(1e-8).log() - s_p.clamp_min(1e-8).log())).sum(dim=-1).clamp_min(0.0)
            t_top1 = bt6_p.argmax(dim=-1)
            s_top1 = s_p.argmax(dim=-1)
            s_qp_top1 = s_qprior.argmax(dim=-1)
            # Also track Student's 2nd move for blunder coverage
            s_p_no1 = s_p.scatter(1, s_top1.unsqueeze(1), -1.0)
            s_top2 = s_p_no1.argmax(dim=-1)
            s_top2_p = s_p.gather(1, s_top2.unsqueeze(1)).squeeze(1)

            t_top1_p = bt6_p.gather(1, t_top1.unsqueeze(1)).squeeze(1)
            t_at_s1 = bt6_p.gather(1, s_top1.unsqueeze(1)).squeeze(1)
            t_at_sqp1 = bt6_p.gather(1, s_qp_top1.unsqueeze(1)).squeeze(1)
            blunder_gap = (t_top1_p - t_at_s1).clamp_min(0.0)
            qp_blunder_gap = (t_top1_p - t_at_sqp1).clamp_min(0.0)

            s_wdl = torch.softmax(s_wdl_logits, dim=-1)
            s_v = s_wdl[:, 0] - s_wdl[:, 2]
            t_v = t_wdl[:, 0] - t_wdl[:, 2]
            val_err = (s_v - t_v).abs()
            s_q_at_s1 = s_q_c.gather(1, s_top1.unsqueeze(1)).squeeze(1)
            q_root_err = (s_q_at_s1 - t_v).abs()

            is_dead_easy = (t_v.abs() > 0.94) & (val_err < 0.08) & (blunder_gap < 0.15) & (qp_blunder_gap < 0.15)
            mistake_score = (
                pol_kl.clamp_max(4.0)
                + 1.5 * blunder_gap
                + 1.2 * qp_blunder_gap
                + 3.0 * val_err
                + 0.5 * q_root_err
            )
            is_mistake = (~is_dead_easy) & (
                (pol_kl >= args.kl_thr)
                | (blunder_gap >= args.gap_thr)
                | (qp_blunder_gap >= args.gap_thr)
                | (val_err >= args.val_thr)
            )
            top1_miss = (s_top1 != t_top1)

            # Pull compact grading summaries to CPU (tiny transfer!)
            pol_kl_cpu = pol_kl.cpu().numpy()
            val_err_cpu = val_err.cpu().numpy()
            top1_miss_cpu = top1_miss.cpu().numpy()
            score_cpu = mistake_score.cpu().numpy()
            is_mistake_cpu = is_mistake.cpu().numpy()
            is_dead_cpu = is_dead_easy.cpu().numpy()
            s_top1_cpu = s_top1.cpu().numpy()
            s_qp_top1_cpu = s_qp_top1.cpu().numpy()
            s_top2_cpu = s_top2.cpu().numpy()
            s_top2_p_cpu = s_top2_p.cpu().numpy()

            scanned_total += b
            mistake_flagged_total += int(is_mistake_cpu.sum())
            sum_kl_scan += float(pol_kl_cpu.sum())
            sum_val_scan += float(val_err_cpu.sum())
            sum_top1_miss_scan += int(top1_miss_cpu.sum())

            # --- Select Mistake-Book indices ---
            min_k = max(1, int(round(b * args.min_keep_rate)))
            max_k = max(min_k, int(round(b * args.max_keep_rate)))

            mistake_idxs = np.flatnonzero(is_mistake_cpu)
            if len(mistake_idxs) > max_k:
                order = np.argsort(-score_cpu[mistake_idxs])
                sel_list = mistake_idxs[order[:max_k]].tolist()
            else:
                sel_list = mistake_idxs.tolist()
                if len(sel_list) < min_k:
                    rem_pool = np.flatnonzero((~is_mistake_cpu) & (~is_dead_cpu))
                    if len(rem_pool) > 0:
                        need = min(min_k - len(sel_list), len(rem_pool))
                        order = np.argsort(-score_cpu[rem_pool])
                        sel_list.extend(rem_pool[order[:need]].tolist())

            if args.anchor_rate > 0.0:
                sel_set = set(sel_list)
                non_sel = np.array([i for i in range(b) if (i not in sel_set) and (not is_dead_cpu[i])], dtype=np.int32)
                n_anc = min(len(non_sel), int(round(b * args.anchor_rate)))
                if n_anc > 0:
                    picks = rng.choice(non_sel, size=n_anc, replace=False)
                    sel_list.extend(picks.tolist())

            # Cross-source dedup filter on selected positions
            dedup_sel: list[int] = []
            for idx in sel_list:
                kb = keys_np[idx].tobytes()
                if kb not in kept_keys_seen:
                    kept_keys_seen.add(kb)
                    dedup_sel.append(idx)

            if args.target_rows > 0 and kept_total + len(dedup_sel) > args.target_rows:
                dedup_sel = dedup_sel[: max(0, args.target_rows - kept_total)]

            if dedup_sel:
                sel_arr = np.asarray(dedup_sel, dtype=np.int32)
                sel_idx_gpu = torch.from_numpy(sel_arr).to(device='cuda', dtype=torch.long)
                bt6_p_sel = bt6_p.index_select(0, sel_idx_gpu).cpu().numpy()
                bt6_wdl_sel = t_wdl.index_select(0, sel_idx_gpu).cpu().numpy()

                # --- Pass 2: Build dynamic BT6 top-K UNION Student's blunder moves ---
                req_ci_list: list[int] = []
                req_sl_list: list[int] = []
                req_row_list: list[int] = []

                for r_pos, ci in enumerate(dedup_sel):
                    nl = int(nleg_np[ci])
                    if nl <= args.full_action_max_legal:
                        slots = range(nl)
                    else:
                        bp = bt6_p_sel[r_pos, :nl]
                        order = np.argsort(-bp)
                        csum = np.cumsum(bp[order])
                        k_mass = int(np.searchsorted(csum, args.q_mass_target) + 1)
                        k = max(args.min_top_k, min(args.max_top_k, k_mass, nl))
                        slot_set = {int(s) for s in order[:k]}
                        # ALWAYS expand Student's chosen moves so Q-head learns exact refutations!
                        s1 = int(s_top1_cpu[ci])
                        sq1 = int(s_qp_top1_cpu[ci])
                        if 0 <= s1 < nl:
                            slot_set.add(s1)
                        if 0 <= sq1 < nl:
                            slot_set.add(sq1)
                        if float(s_top2_p_cpu[ci]) >= 0.15:
                            s2 = int(s_top2_cpu[ci])
                            if 0 <= s2 < nl:
                                slot_set.add(s2)
                        slots = sorted(slot_set)

                    for sl in slots:
                        req_ci_list.append(ci)
                        req_sl_list.append(sl)
                        req_row_list.append(r_pos)

                req_ci_np = np.asarray(req_ci_list, dtype=np.int32)
                req_sl_np = np.asarray(req_sl_list, dtype=np.int16)
                req_row_np = np.asarray(req_row_list, dtype=np.int32)

                c_planes, nn_req_idx, term_q, is_term = producer.expand_children_for_slot(
                    cur_slot, req_ci_np, req_sl_np
                )
                n_nn = len(nn_req_idx)
                pass2_evals += n_nn
                pass2_term_hits += len(req_ci_np) - n_nn

                final_q = term_q.copy()
                if n_nn > 0:
                    _, c_wdl_gpu = teacher.eval_planes_gpu(c_planes, need_policy=False)
                    c_q_gpu = (c_wdl_gpu[:, 2] - c_wdl_gpu[:, 0]).clamp(-1.0, 1.0)
                    final_q[nn_req_idx] = c_q_gpu.cpu().numpy()

                # --- Assemble DTYPE rows cleanly (compact-shard compliant!) ---
                n_sel = len(dedup_sel)
                out_rows = np.zeros(n_sel, dtype=DTYPE)
                out_rows['tokens'] = toks_np[sel_arr]
                out_rows['meta'] = meta_np[sel_arr]
                out_rows['moves'] = moves_np[sel_arr]
                out_rows['key'] = keys_np[sel_arr]
                out_rows['value'] = bt6_wdl_sel.astype(np.float32)
                out_rows['value_weight'] = np.float32(1.0)

                # Fill policy (fp16, strictly 0.0 on inactive slots)
                for r_pos, ci in enumerate(dedup_sel):
                    nl = int(nleg_np[ci])
                    bp = bt6_p_sel[r_pos, :nl]
                    bs = float(bp.sum())
                    if bs > 0.0:
                        bp = bp / bs
                    else:
                        bp = np.full(nl, 1.0 / nl, dtype=np.float32)
                    out_rows['policy'][r_pos, :nl] = bp.astype(np.float16)

                # Fill 1-ply Q & qmask (also track C++-proven exact checkmate-in-1 moves)
                exact_mate1_by_row: dict[int, list[int]] = {}
                for req_i in range(len(req_ci_np)):
                    r_pos = int(req_row_np[req_i])
                    sl = int(req_sl_np[req_i])
                    out_rows['q'][r_pos, sl] = np.float16(final_q[req_i])
                    out_rows['qmask'][r_pos, sl] = True
                    if is_term[req_i] and term_q[req_i] > 0.5:
                        exact_mate1_by_row.setdefault(r_pos, []).append(sl)

                # Mate-in-1 tactical refinement + FLAG_FULL_ACTION
                for r_pos, ci in enumerate(dedup_sel):
                    nl = int(nleg_np[ci])
                    qm = out_rows['qmask'][r_pos, :nl]
                    q_cnt = int(qm.sum())
                    sum_q_cov += q_cnt
                    sum_n_legal_kept += nl
                    if q_cnt == nl:
                        out_rows['flags'][r_pos] = np.uint8(FLAG_FULL_ACTION)
                        sum_full_action_kept += 1

                    # If C++ proved an exact forced checkmate-in-1, ensure value & policy reflect it
                    mate_slots = exact_mate1_by_row.get(r_pos)
                    if mate_slots:
                        out_rows['value'][r_pos] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                        # Only adjust policy if BT6 didn't already put >=0.80 mass on mating moves
                        mate_mass = float(out_rows['policy'][r_pos, mate_slots].astype(np.float32).sum())
                        if mate_mass < 0.80:
                            new_p = np.zeros(nl, dtype=np.float32)
                            new_p[mate_slots] = 1.0 / len(mate_slots)
                            out_rows['policy'][r_pos, :nl] = new_p.astype(np.float16)
                            mate1_refined += 1

                    st_tag = int(info_np[ci, 0])
                    kept_by_source[st_tag] = kept_by_source.get(st_tag, 0) + 1

                publisher.add_rows(out_rows)
                kept_total += n_sel
                sum_kl_kept += float(pol_kl_cpu[sel_arr].sum())
                sum_val_kept += float(val_err_cpu[sel_arr].sum())
                sum_top1_miss_kept += int(top1_miss_cpu[sel_arr].sum())

            now = time.perf_counter()
            if now - last_log_t >= 15.0 or (args.target_rows > 0 and kept_total >= args.target_rows):
                last_log_t = now
                el = max(1e-3, now - t0)
                tot_bt6 = pass1_evals + pass2_evals
                keep_pct = 100.0 * kept_total / max(1, scanned_total)
                mflag_pct = 100.0 * mistake_flagged_total / max(1, scanned_total)
                scan_kl = sum_kl_scan / max(1, scanned_total)
                kept_kl = sum_kl_kept / max(1, kept_total)
                scan_vm = sum_val_scan / max(1, scanned_total)
                kept_vm = sum_val_kept / max(1, kept_total)
                scan_miss = 100.0 * sum_top1_miss_scan / max(1, scanned_total)
                kept_miss = 100.0 * sum_top1_miss_kept / max(1, kept_total)
                avg_q_per_row = sum_q_cov / max(1, kept_total)
                q_cov_pct = 100.0 * sum_q_cov / max(1, sum_n_legal_kept)
                full_pct = 100.0 * sum_full_action_kept / max(1, kept_total)
                print(
                    f'[bt6_mistakes] kept={kept_total:,} ({kept_total/el:.1f} rows/s) '
                    f'scanned={scanned_total:,} ({scanned_total/el:.1f}/s) keep={keep_pct:.1f}% (flagged={mflag_pct:.1f}%) | '
                    f'BT6={tot_bt6/el:.1f} eval/s | '
                    f'KL: {scan_kl:.3f}->{kept_kl:.3f} top1_err: {scan_miss:.1f}%->{kept_miss:.1f}% '
                    f'val_err: {scan_vm:.3f}->{kept_vm:.3f} | '
                    f'Q/row={avg_q_per_row:.2f} ({q_cov_pct:.1f}%, full={full_pct:.1f}%) '
                    f'pub={publisher.published_total():,}',
                    flush=True,
                )
                publisher.write_status(dict(
                    updated_at=time.time(),
                    elapsed_sec=round(el, 1),
                    scanned_total=scanned_total,
                    kept_total=kept_total,
                    published_total=publisher.published_total(),
                    kept_rows_per_sec=round(kept_total / el, 2),
                    scanned_per_sec=round(scanned_total / el, 2),
                    bt6_evals_per_sec=round(tot_bt6 / el, 1),
                    keep_rate=round(keep_pct / 100.0, 4),
                    mistake_flag_rate=round(mflag_pct / 100.0, 4),
                    scan_avg_kl=round(scan_kl, 4),
                    kept_avg_kl=round(kept_kl, 4),
                    scan_top1_miss_rate=round(scan_miss / 100.0, 4),
                    kept_top1_miss_rate=round(kept_miss / 100.0, 4),
                    scan_val_mae=round(scan_vm, 4),
                    kept_val_mae=round(kept_vm, 4),
                    avg_q_per_row=round(avg_q_per_row, 2),
                    q_coverage=round(q_cov_pct / 100.0, 4),
                    full_action_rate=round(full_pct / 100.0, 4),
                    mate1_refined=mate1_refined,
                    pass2_term_hits=pass2_term_hits,
                    kept_by_source=kept_by_source,
                    feeders=producer.combined_stats(),
                ))

            if args.target_rows > 0 and kept_total >= args.target_rows:
                break
            if next_fut is None:
                break
            cur_slot = nxt_slot

    finally:
        pool.shutdown(wait=True)
        el = max(1e-3, time.perf_counter() - t0)
        final_stats = dict(
            elapsed_sec=round(el, 2),
            scanned_total=scanned_total,
            kept_total=kept_total,
            kept_rows_per_sec=round(kept_total / el, 2),
            bt6_evals_per_sec=round((pass1_evals + pass2_evals) / el, 1),
            kept_avg_kl=round(sum_kl_kept / max(1, kept_total), 4),
            kept_top1_miss_rate=round(sum_top1_miss_kept / max(1, kept_total), 4),
            kept_val_mae=round(sum_val_kept / max(1, kept_total), 4),
            avg_q_per_row=round(sum_q_cov / max(1, kept_total), 2),
            kept_by_source=kept_by_source,
        )
        counts = publisher.close(provenance_update=dict(run_stats=final_stats))
        publisher.write_status(dict(state='completed', counts=counts, **final_stats))
        producer.close()
        student.close()
        teacher.close()
        print(f'=== DONE: kept={kept_total:,} published={counts} in {el:.1f}s ({kept_total/el:.1f} rows/s) ===', flush=True)


if __name__ == '__main__':
    main()
