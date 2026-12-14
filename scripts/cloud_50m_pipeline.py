#!/usr/bin/env python3
"""Stockfish-only 50M+ position cloud labeling pipeline for NeuroChess.

Dedicates CPU workers to Stockfish 18 warm-TT hybrid labeling (``60k MP1 + 20k MP4``)
over streamed Lichess Puzzles and disjoint Lichess monthly PGN dumps using a
zero-disk RAM ring buffer (``BoundedHttpZstd``). Each 2M-row batch is packed into
``.ncs.zst`` shards under ``--packages-dir``, verified by size and SHA-256,
recorded in ``INDEX.json``, and cleaned from temporary ``.npy`` storage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures as cf
import csv
import fcntl
from http.client import HTTPException
import io
import json
import multiprocessing as mp
import multiprocessing.util as mp_util
import os
from pathlib import Path
import queue
import random
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Iterator, Sequence
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import chess
import chess.engine
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.encoding import position_key, split_for_key
from neurochess.records import DTYPE, ShardWriter, empty_record
from neurochess.targets import assign_targets, score_targets
from scripts.build_iron_gate import KEY_DTYPE, collect_exclusion_keys_array, unique_sorted_keys
from scripts.data_shards import CATALOG, _verified_blob, pack, read_catalog
from scripts.prepare_local_data import (
    LICHESS_PUZZLE_URL,
    _iter_filtered_pgn_blocks,
    lichess_games_month_url,
)

MIB = 1024 * 1024
HTTP_TIMEOUT = 20

DEFAULT_W1_MONTHS: tuple[str, ...] = (
    '2024-12', '2024-10', '2024-08', '2024-06', '2024-04', '2024-01',
    '2023-12', '2023-10', '2023-08', '2023-06', '2023-04', '2023-02',
)
DEFAULT_W2_MONTHS: tuple[str, ...] = (
    '2024-11', '2024-09', '2024-07', '2024-05', '2024-03', '2023-11',
    '2023-09', '2023-07', '2023-05', '2023-03', '2023-01',
)

# Stockfish worker globals
_SF_HYB_ENGINE: chess.engine.SimpleEngine | None = None
_SF_PASS1_NODES = 60_000
_SF_PASS2_NODES = 20_000
_SF_PASS2_MULTIPV = 4
_SF_PLIES_PER_GAME = 5
_SF_MIN_PLY_GAP = 5
_SF_MIN_MOVES = 24


def _shutdown_sf_hybrid() -> None:
    global _SF_HYB_ENGINE
    if _SF_HYB_ENGINE is not None:
        try:
            _SF_HYB_ENGINE.quit()
        except Exception:
            try:
                _SF_HYB_ENGINE.close()
            except Exception:
                pass
        _SF_HYB_ENGINE = None


def _init_sf_hybrid(
    sf_path: str,
    pass1_nodes: int,
    pass2_nodes: int,
    pass2_multipv: int,
    plies_per_game: int = 5,
    min_ply_gap: int = 5,
    min_moves: int = 24,
) -> None:
    global _SF_HYB_ENGINE, _SF_PASS1_NODES, _SF_PASS2_NODES, _SF_PASS2_MULTIPV
    global _SF_PLIES_PER_GAME, _SF_MIN_PLY_GAP, _SF_MIN_MOVES
    _SF_PASS1_NODES = int(pass1_nodes)
    _SF_PASS2_NODES = int(pass2_nodes)
    _SF_PASS2_MULTIPV = int(pass2_multipv)
    _SF_PLIES_PER_GAME = max(1, int(plies_per_game))
    _SF_MIN_PLY_GAP = max(1, int(min_ply_gap))
    _SF_MIN_MOVES = max(16, int(min_moves))
    _SF_HYB_ENGINE = chess.engine.SimpleEngine.popen_uci(sf_path)
    _SF_HYB_ENGINE.configure({'Threads': 1, 'Hash': 16})
    mp_util.Finalize(None, _shutdown_sf_hybrid, exitpriority=16)


def _info_to_pv_entry(info: dict[str, Any], board: chess.Board) -> tuple[str, float, int, dict[str, Any]] | None:
    pv = info.get('pv')
    score = info.get('score')
    if not pv or score is None:
        return None
    wscore = score.white()
    uci = pv[0].uci()
    entry: dict[str, Any] = {'line': uci}
    if wscore.is_mate():
        mate = wscore.mate()
        if mate is None or mate == 0:
            return None
        entry['mate'] = int(mate)
    else:
        cp = wscore.score()
        if cp is None:
            return None
        entry['cp'] = int(cp)
    rank, _, _ = score_targets(entry, board.turn)
    return uci, float(rank), int(info.get('depth', 0)), entry


def _sf_hybrid_label_batch(fens: list[str]) -> tuple[list[tuple[bytes, np.ndarray]], dict[str, int]]:
    """Label FENs via warm-TT hybrid ``60k MP1 + 20k MP4`` Stockfish searches."""
    if _SF_HYB_ENGINE is None:
        raise RuntimeError('Stockfish worker engine not initialized')
    rows: list[tuple[bytes, np.ndarray]] = []
    stats: Counter = Counter()

    for fen in fens:
        stats['candidates'] += 1
        try:
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over(claim_draw=False):
                stats['invalid'] += 1
                continue
            legal_cnt = board.legal_moves.count()
            if legal_cnt < 2:
                stats['invalid'] += 1
                continue

            row, legal = empty_record(board)
            _SF_HYB_ENGINE.configure({'Clear Hash': None})

            info1 = _SF_HYB_ENGINE.analyse(
                board,
                chess.engine.Limit(nodes=_SF_PASS1_NODES),
                multipv=1,
            )
            if isinstance(info1, list):
                info1 = info1[0]
            p1 = _info_to_pv_entry(info1, board)

            eff_mpv = max(1, min(_SF_PASS2_MULTIPV, legal_cnt))
            # Reuse Pass 1's transposition table intentionally (warm TT).
            infos2 = _SF_HYB_ENGINE.analyse(
                board,
                chess.engine.Limit(nodes=_SF_PASS2_NODES),
                multipv=eff_mpv,
            )
            if isinstance(infos2, dict):
                infos2 = [infos2]

            by_uci: dict[str, tuple[float, int, dict[str, Any]]] = {}
            if p1 is not None:
                uci1, rank1, d1, entry1 = p1
                by_uci[uci1] = (rank1, d1, entry1)
            for info in infos2:
                p2 = _info_to_pv_entry(info, board)
                if p2 is None:
                    continue
                uci2, rank2, d2, entry2 = p2
                prev = by_uci.get(uci2)
                if prev is None or d2 > prev[1]:
                    by_uci[uci2] = (rank2, d2, entry2)

            if not by_uci:
                stats['sf_empty'] += 1
                continue

            ordered = sorted(by_uci.values(), key=lambda x: x[0], reverse=True)[:4]
            pvs = [item[2] for item in ordered]
            assign_targets(row, board, legal, pvs)
            rows.append((row['key'].tobytes(), row))
        except Exception:
            stats['errors'] += 1
    return rows, dict(stats)


def _sf_hybrid_label_pgn_batch(games: list[tuple[str, int]]) -> tuple[list[tuple[bytes, np.ndarray]], dict[str, int]]:
    """Parse raw PGN games, sample up to N well-spaced plies per game, and label."""
    fens: list[str] = []
    parse_stats: Counter = Counter()
    for pgn_text, game_seed in games:
        try:
            game = chess.pgn.read_game(io.StringIO(pgn_text))
        except Exception:
            parse_stats['pgn_errors'] += 1
            continue
        if game is None:
            continue
        moves = list(game.mainline_moves())
        if len(moves) < _SF_MIN_MOVES:
            continue

        lo, hi = 10, len(moves) - 4
        if hi <= lo:
            continue
        target_k = min(_SF_PLIES_PER_GAME, max(1, (hi - lo) // _SF_MIN_PLY_GAP))
        rng = random.Random(game_seed)
        candidates = list(range(lo, hi))
        rng.shuffle(candidates)
        picks: list[int] = []
        for ply in candidates:
            if all(abs(ply - p) >= _SF_MIN_PLY_GAP for p in picks):
                picks.append(ply)
                if len(picks) >= target_k:
                    break
        pick_set = set(picks)

        board = game.board()
        for ply, mv in enumerate(moves):
            if ply in pick_set:
                fens.append(board.fen())
            board.push(mv)

    rows, st = _sf_hybrid_label_batch(fens)
    for k, v in parse_stats.items():
        st[k] = st.get(k, 0) + v
    return rows, st


def _identity(headers) -> str | None:
    etag = headers.get('ETag')
    if etag and not etag.startswith('W/'):
        return etag
    return headers.get('Last-Modified')


class BoundedHttpZstd:
    """Zero-disk RAM-ring producer-consumer HTTP stream feeding ``zstd -dc``."""

    def __init__(self, url: str, queue_mib: int = 256):
        if queue_mib < 4:
            raise ValueError('queue_mib must be at least 4')
        self.url = url
        self._q: queue.Queue[bytes | None] = queue.Queue(maxsize=int(queue_mib))
        self.cancelled = threading.Event()
        self.error: BaseException | None = None
        self.downloaded = 0
        self.fed = 0
        self.proc = subprocess.Popen(
            ['zstd', '-dc'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=MIB,
            start_new_session=True,
        )
        self.stdout = self.proc.stdout
        self._threads = [
            threading.Thread(target=self._produce, daemon=True),
            threading.Thread(target=self._feed, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def _put_item(self, item: bytes | None) -> bool:
        while not self.cancelled.is_set():
            try:
                self._q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _open_response(self, offset: int, identity: str | None, total: int | None):
        headers: dict[str, str] = {
            'Accept-Encoding': 'identity',
            'User-Agent': 'NeuroChess/2.0',
        }
        if offset > 0:
            headers['Range'] = f'bytes={offset}-'
            if identity:
                headers['If-Range'] = identity
        req = Request(self.url, headers=headers)
        resp = urlopen(req, timeout=HTTP_TIMEOUT)
        if offset > 0:
            if resp.status != 206:
                resp.close()
                raise ValueError(f'Expected 206 resume at offset {offset}, got {resp.status}')
            if identity and _identity(resp.headers) != identity:
                resp.close()
                raise ValueError('Upstream identity changed during resume')
            if total is not None:
                expected = f'bytes {offset}-{total - 1}/{total}'
                if resp.headers.get('Content-Range', '') != expected:
                    resp.close()
                    raise ValueError(f'Unexpected Content-Range: {resp.headers.get("Content-Range")}')
        elif resp.status != 200:
            resp.close()
            raise ValueError(f'Unexpected HTTP status {resp.status}')
        return resp

    def _produce(self) -> None:
        offset = 0
        identity: str | None = None
        total: int | None = None
        attempt = 0
        stamp = time.monotonic()
        interval_bytes = 0

        try:
            while not self.cancelled.is_set() and (total is None or offset < total):
                try:
                    with self._open_response(offset, identity, total) as resp:
                        if offset == 0:
                            identity = _identity(resp.headers)
                            cl = resp.headers.get('Content-Length', '')
                            total = int(cl) if cl.isdecimal() else None
                        attempt = 0
                        while not self.cancelled.is_set():
                            chunk = resp.read(MIB)
                            if not chunk:
                                if total is not None and offset != total:
                                    raise OSError(f'Truncated HTTP body at {offset}/{total}')
                                break
                            if total is not None and offset + len(chunk) > total:
                                raise ValueError('HTTP body exceeded declared Content-Length')
                            if not self._put_item(chunk):
                                break
                            offset += len(chunk)
                            self.downloaded = offset
                            interval_bytes += len(chunk)
                            now = time.monotonic()
                            if now - stamp >= 20.0:
                                rate = interval_bytes / MIB / max(1e-3, now - stamp)
                                print(
                                    f'  [stream] {offset / MIB:.1f} MiB fetched ({rate:.2f} MiB/s) '
                                    f'| q={self._q.qsize()} MiB | {Path(self.url).name}',
                                    flush=True,
                                )
                                interval_bytes, stamp = 0, now
                    if total is None or offset >= total:
                        break
                except HTTPError as err:
                    with err:
                        retryable = err.code in (429, 500, 502, 503, 504)
                        if not retryable or attempt >= 10 or (offset > 0 and identity is None):
                            raise
                        ra = err.headers.get('Retry-After', '')
                        wait_s = max(min(60, 2 ** attempt), int(ra)) if ra.isdecimal() else min(60, 2 ** attempt)
                    attempt += 1
                    print(f'  [stream] HTTP {err.code} at {offset / MIB:.1f} MiB; retry {attempt}/10 in {wait_s}s', flush=True)
                    self.cancelled.wait(wait_s)
                except (OSError, HTTPException, TimeoutError) as err:
                    if attempt >= 10 or (offset > 0 and (identity is None or total is None)):
                        raise
                    wait_s = min(60, 2 ** attempt)
                    attempt += 1
                    print(f'  [stream] {type(err).__name__} at {offset / MIB:.1f} MiB; retry {attempt}/10 in {wait_s}s', flush=True)
                    self.cancelled.wait(wait_s)
        except BaseException as err:
            if not self.cancelled.is_set():
                self.error = err
                print(f'  [stream] ERROR {self.url}: {err}', flush=True)
        finally:
            try:
                self._q.put(None, timeout=1.0)
            except queue.Full:
                pass

    def _feed(self) -> None:
        try:
            while not self.cancelled.is_set():
                try:
                    chunk = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                assert self.proc.stdin is not None
                self.proc.stdin.write(chunk)
                self.fed += len(chunk)
            if self.proc.stdin is not None:
                self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass

    def stop(self) -> None:
        self.cancelled.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    self.proc.kill()
                self.proc.wait()
        for t in self._threads:
            t.join(timeout=5)


class PersistentCompactDedup:
    """~16 B/key sorted uint64 deduplicator backed by an atomic binary checkpoint."""

    def __init__(
        self,
        seen_bin: Path,
        exclude_files: Sequence[Path] = (),
        merge_threshold: int = 250_000,
    ):
        self.seen_bin = Path(seen_bin)
        self.merge_threshold = int(merge_threshold)
        self._recent: set[bytes] = set()

        parts: list[np.ndarray] = []
        for p in list(exclude_files) + [self.seen_bin]:
            p = Path(p)
            if not p.exists() or p.stat().st_size == 0:
                continue
            sz = p.stat().st_size
            if sz % 16 != 0:
                raise ValueError(f'Key file {p} size {sz} is not a multiple of 16')
            parts.append(np.fromfile(p, dtype=KEY_DTYPE))
        if parts:
            merged = unique_sorted_keys(np.concatenate(parts, dtype=KEY_DTYPE) if len(parts) > 1 else parts[0])
        else:
            merged = np.empty(0, dtype=KEY_DTYPE)
        self._set_sorted(merged)

    def _set_sorted(self, arr: np.ndarray) -> None:
        if len(arr) == 0:
            self._hi = np.empty(0, dtype=np.uint64)
            self._lo = np.empty(0, dtype=np.uint64)
            self._has_hi_ties = False
            return
        self._hi = np.ascontiguousarray(arr['hi'], dtype=np.uint64)
        self._lo = np.ascontiguousarray(arr['lo'], dtype=np.uint64)
        self._has_hi_ties = len(self._hi) > 1 and bool(np.any(self._hi[:-1] == self._hi[1:]))

    def __len__(self) -> int:
        return len(self._hi) + len(self._recent)

    def contains(self, key_bytes: bytes) -> bool:
        if key_bytes in self._recent:
            return True
        n = len(self._hi)
        if n == 0:
            return False
        hi_v, lo_v = struct.unpack('>QQ', key_bytes)
        idx = int(np.searchsorted(self._hi, np.uint64(hi_v), side='left'))
        if not self._has_hi_ties:
            return idx < n and int(self._hi[idx]) == hi_v and int(self._lo[idx]) == lo_v
        while idx < n and int(self._hi[idx]) == hi_v:
            if int(self._lo[idx]) == lo_v:
                return True
            idx += 1
        return False

    def flush(self) -> None:
        if not self._recent:
            return
        rec = np.frombuffer(b''.join(self._recent), dtype=KEY_DTYPE).copy()
        self._recent.clear()
        if len(self._hi):
            cur = np.empty(len(self._hi), dtype=KEY_DTYPE)
            cur['hi'] = self._hi
            cur['lo'] = self._lo
            merged = unique_sorted_keys(np.concatenate([cur, rec], dtype=KEY_DTYPE))
        else:
            merged = unique_sorted_keys(rec)
        self._set_sorted(merged)

    def try_add(self, key_bytes: bytes) -> bool:
        if self.contains(key_bytes):
            return False
        self._recent.add(key_bytes)
        if len(self._recent) >= self.merge_threshold:
            self.flush()
        return True

    def save(self) -> None:
        self.flush()
        self.seen_bin.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.seen_bin.with_suffix('.bin.tmp')
        if len(self._hi):
            out = np.empty(len(self._hi), dtype=KEY_DTYPE)
            out['hi'] = self._hi
            out['lo'] = self._lo
            with tmp.open('wb') as fh:
                out.tofile(fh)
        else:
            tmp.write_bytes(b'')
        tmp.replace(self.seen_bin)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def _read_json_or(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def _batch_marker_path(state_dir: Path, batch_name: str) -> Path:
    return state_dir / 'batches' / f'{batch_name}.json'


def commit_batch(
    batch_dir: Path,
    batch_name: str,
    source_name: str,
    packages_dir: Path,
    state_dir: Path,
    dedup: PersistentCompactDedup,
    provenance: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    """Pack shards locally, verify SHA-256, update INDEX.json, and reclaim raw .npy disk."""
    rows_dir = batch_dir / 'rows'
    packages_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = packages_dir / f'.staging-{batch_name}'
    final_dir = packages_dir / batch_name
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    if final_dir.exists():
        shutil.rmtree(final_dir)

    print(f'  [commit] Packing {batch_name} -> {final_dir}...', flush=True)
    catalog = pack(rows_dir, staging_dir, parts=8, level=9)
    checked = read_catalog(staging_dir / CATALOG)
    for item in checked['shards']:
        _verified_blob(staging_dir / item['path'], item)
    staging_dir.rename(final_dir)

    total_rows = sum(item['rows'] for item in catalog['shards'])
    packed_bytes = sum(item['bytes'] for item in catalog['shards'])
    splits: dict[str, int] = {'train': 0, 'val': 0, 'test': 0}
    for item in catalog['shards']:
        splits[item['split']] += int(item['rows'])

    dedup.save()

    record = dict(
        batch=batch_name,
        source=source_name,
        path=batch_name,
        rows=int(total_rows),
        splits=splits,
        shards=len(catalog['shards']),
        packed_bytes=int(packed_bytes),
        elapsed_seconds=round(elapsed_s, 2),
        packed_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        provenance=provenance,
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / 'index.lock'
    index_path = state_dir / 'index.json'
    pub_index_path = packages_dir / 'INDEX.json'
    with lock_path.open('a+b') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        index = _read_json_or(index_path, {'format': 'neurochess-cloud-index-v1', 'batches': {}})
        batches = index.setdefault('batches', {})
        batches[batch_name] = record
        by_source: dict[str, int] = {}
        for b in batches.values():
            by_source[b['source']] = by_source.get(b['source'], 0) + int(b['rows'])
        index['total_rows'] = sum(int(b['rows']) for b in batches.values())
        index['total_packed_bytes'] = sum(int(b['packed_bytes']) for b in batches.values())
        index['total_batches'] = len(batches)
        index['rows_by_source'] = by_source
        index['updated_at'] = record['packed_at']
        _atomic_write_json(index_path, index)
        _atomic_write_json(pub_index_path, index)

    _atomic_write_json(_batch_marker_path(state_dir, batch_name), record)
    shutil.rmtree(batch_dir, ignore_errors=True)
    print(
        f'  [commit] DONE {batch_name}: {total_rows:,} rows ({packed_bytes / MIB:.1f} MiB) '
        f'| cumulative_rows={index["total_rows"]:,} '
        f'| cumulative_gb={index["total_packed_bytes"] / (1024 ** 3):.2f} GiB',
        flush=True,
    )
    return record


def run_build_exclude(args: argparse.Namespace) -> None:
    keys = collect_exclusion_keys_array(
        exclude_keys=[args.iron_gate_keys] if args.iron_gate_keys else (),
        exclude_dirs=(),
        calibration_fen=args.calibration_fen,
    )
    if args.openings_fen and Path(args.openings_fen).exists():
        open_keys = []
        for line in Path(args.openings_fen).read_text(encoding='utf-8').splitlines():
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            b = chess.Board(s)
            open_keys.append(position_key(b))
        if open_keys:
            ok_arr = np.frombuffer(b''.join(open_keys), dtype=KEY_DTYPE).copy()
            keys = unique_sorted_keys(np.concatenate([keys, ok_arr], dtype=KEY_DTYPE) if len(keys) else ok_arr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.bin.tmp')
    with tmp.open('wb') as fh:
        keys.tofile(fh)
    tmp.replace(args.out)
    print(f'[build-exclude] Wrote {len(keys):,} unique keys -> {args.out}', flush=True)


def _write_live_status(
    state_dir: Path,
    worker_id: str,
    *,
    batch: str,
    source: str,
    month: str,
    added_in_batch: int,
    target: int,
    elapsed_s: float,
    deduped: int,
    status: str,
) -> None:
    _atomic_write_json(
        state_dir / f'live_{worker_id}.json',
        dict(
            worker_id=worker_id,
            status=status,
            batch=batch,
            source=source,
            month=month,
            added_in_batch=int(added_in_batch),
            target=int(target),
            pos_per_sec=round(added_in_batch / max(1e-3, elapsed_s), 2),
            deduped=int(deduped),
            updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        ),
    )


def _sf_puzzles(
    *,
    worker_id: str,
    work_dir: Path,
    state_dir: Path,
    packages_dir: Path,
    dedup: PersistentCompactDedup,
    stockfish: Path,
    sf_workers: int,
    quota: int,
    min_rating: int,
) -> None:
    if quota <= 0:
        return
    batch_name = f'{worker_id}-lichess_puzzles-b01'
    if _batch_marker_path(state_dir, batch_name).exists():
        print(f'[{worker_id}:puzzles] {batch_name} already published; skipping.', flush=True)
        return

    batch_dir = work_dir / batch_name
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    writer = ShardWriter(batch_dir / 'rows' / 'lichess_puzzles', shard_size=16384)
    stats: Counter = Counter()
    t0 = time.perf_counter()
    last_live = 0
    last_log = 0
    print(f'\n[{worker_id}:puzzles] Starting {batch_name} (target={quota:,}, sf_workers={sf_workers})', flush=True)
    _write_live_status(
        state_dir, worker_id,
        batch=batch_name, source='lichess_puzzles', month='puzzles',
        added_in_batch=0, target=quota, elapsed_s=0.0, deduped=0, status='running',
    )

    stream_obj = BoundedHttpZstd(LICHESS_PUZZLE_URL, queue_mib=128)
    assert stream_obj.stdout is not None
    text_stream = io.TextIOWrapper(stream_obj.stdout, encoding='utf-8', errors='replace')
    pool = cf.ProcessPoolExecutor(
        max_workers=max(1, sf_workers),
        mp_context=mp.get_context('spawn'),
        initializer=_init_sf_hybrid,
        initargs=(str(stockfish), _SF_PASS1_NODES, _SF_PASS2_NODES, _SF_PASS2_MULTIPV),
    )

    try:
        inflight: list[cf.Future] = []
        max_inflight = max(4, sf_workers * 2)
        pending_fens: list[str] = []

        def _drain_one() -> None:
            nonlocal last_live, last_log
            rows, st = inflight.pop(0).result()
            for k, v in st.items():
                stats[k] += v
            for kb, row in rows:
                if stats['added'] >= quota:
                    break
                if not dedup.try_add(kb):
                    stats['deduped'] += 1
                    continue
                sp = split_for_key(kb)
                writer.add(sp, row)
                stats[sp] += 1
                stats['added'] += 1

            el = max(1e-3, time.perf_counter() - t0)
            if stats['added'] - last_live >= 10_000:
                last_live = stats['added']
                _write_live_status(
                    state_dir, worker_id,
                    batch=batch_name, source='lichess_puzzles', month='puzzles',
                    added_in_batch=stats['added'], target=quota,
                    elapsed_s=el, deduped=stats['deduped'], status='running',
                )
            if stats['added'] - last_log >= 50_000:
                last_log = stats['added']
                print(
                    f'  [{batch_name}] {stats["added"]:,}/{quota:,} ({stats["added"] / el:.1f} pos/s) '
                    f'| scanned={stats["scanned"]:,} deduped={stats["deduped"]:,}',
                    flush=True,
                )

        reader = csv.reader(text_stream)
        for row_csv in reader:
            if stats['added'] >= quota:
                break
            if len(row_csv) < 4 or row_csv[0] == 'PuzzleId':
                continue
            stats['scanned'] += 1
            try:
                rating = int(row_csv[3])
            except ValueError:
                continue
            if rating < min_rating:
                stats['low_rating'] += 1
                continue
            fen = row_csv[1]
            uci_moves = row_csv[2].split()
            if len(uci_moves) < 2:
                continue
            try:
                board = chess.Board(fen)
                board.push_uci(uci_moves[0])
                if not dedup.contains(position_key(board)):
                    pending_fens.append(board.fen())
                if len(uci_moves) >= 3:
                    board.push_uci(uci_moves[1])
                    if not dedup.contains(position_key(board)):
                        pending_fens.append(board.fen())
            except Exception:
                continue

            if len(pending_fens) >= 32:
                inflight.append(pool.submit(_sf_hybrid_label_batch, pending_fens))
                pending_fens = []
                if len(inflight) >= max_inflight:
                    _drain_one()

        if pending_fens and stats['added'] < quota:
            inflight.append(pool.submit(_sf_hybrid_label_batch, pending_fens))
        while inflight and stats['added'] < quota:
            _drain_one()
        for fut in inflight:
            fut.cancel()
    finally:
        stream_obj.stop()
        writer.close(provenance=dict(
            source='lichess_puzzles',
            batch=batch_name,
            min_rating=min_rating,
            sf_config='warm_tt_60k_mp1_plus_20k_mp4',
            stats=dict(stats),
        ))
        pool.shutdown(wait=True, cancel_futures=True)

    if stats['added'] > 0:
        commit_batch(
            batch_dir=batch_dir,
            batch_name=batch_name,
            source_name='lichess_puzzles',
            packages_dir=packages_dir,
            state_dir=state_dir,
            dedup=dedup,
            provenance=dict(source='lichess_puzzles', rows=stats['added'], sf='60k_mp1+20k_mp4'),
            elapsed_s=time.perf_counter() - t0,
        )
    else:
        shutil.rmtree(batch_dir, ignore_errors=True)


def _iter_multi_month_pgns(
    worker_id: str,
    months: Sequence[str],
    cursor_path: Path,
    min_elo: int = 2200,
) -> Iterator[tuple[str, int, str]]:
    """Stream PGN blocks continuously across monthly dumps, saving resume cursor."""
    cur = _read_json_or(cursor_path, {'month_idx': 0, 'games_skip': 0})
    start_m_idx = int(cur.get('month_idx', 0))
    start_skip = int(cur.get('games_skip', 0))

    for m_idx in range(start_m_idx, len(months)):
        month = months[m_idx]
        url = lichess_games_month_url(month)
        skip = start_skip if m_idx == start_m_idx else 0
        print(f'[{worker_id}:games] Opening {month} (skip_games={skip:,}): {url}', flush=True)
        stream_obj = BoundedHttpZstd(url, queue_mib=256)
        assert stream_obj.stdout is not None
        text_stream = io.TextIOWrapper(stream_obj.stdout, encoding='utf-8', errors='replace')
        m_stats: Counter = Counter()
        try:
            for pgn_text in _iter_filtered_pgn_blocks(text_stream, min_elo, m_stats, skip_games=skip):
                yield month, int(m_stats['games']), pgn_text
            if stream_obj.error is not None:
                raise RuntimeError(f'PGN stream {month} failed: {stream_obj.error}')
        finally:
            stream_obj.stop()
        _atomic_write_json(cursor_path, {'month_idx': m_idx + 1, 'games_skip': 0})
        start_skip = 0


def _sf_games(
    *,
    worker_id: str,
    work_dir: Path,
    state_dir: Path,
    packages_dir: Path,
    dedup: PersistentCompactDedup,
    stockfish: Path,
    sf_workers: int,
    batch_size: int,
    num_batches: int,
    months: Sequence[str],
    min_elo: int = 2000,
    plies_per_game: int = 5,
    min_ply_gap: int = 5,
    min_moves: int = 24,
) -> None:
    pending_batches = [
        b_idx for b_idx in range(1, num_batches + 1)
        if not _batch_marker_path(state_dir, f'{worker_id}-lichess_games-b{b_idx:02d}').exists()
    ]
    if not pending_batches:
        print(f'[{worker_id}:games] All {num_batches} Lichess Games batches already published; skipping.', flush=True)
        return

    cursor_path = state_dir / f'{worker_id}_games_cursor.json'
    pgn_iter = _iter_multi_month_pgns(worker_id, months, cursor_path, min_elo=min_elo)
    exhausted = False
    leftover_rows: list[tuple[bytes, np.ndarray]] = []

    pool = cf.ProcessPoolExecutor(
        max_workers=max(1, sf_workers),
        mp_context=mp.get_context('spawn'),
        initializer=_init_sf_hybrid,
        initargs=(
            str(stockfish),
            _SF_PASS1_NODES,
            _SF_PASS2_NODES,
            _SF_PASS2_MULTIPV,
            plies_per_game,
            min_ply_gap,
            min_moves,
        ),
    )
    rng = random.Random(20261220 + hash(worker_id) % 10000)
    inflight: list[tuple[str, int, cf.Future]] = []

    try:
        for b_idx in pending_batches:
            if exhausted and not leftover_rows and not inflight:
                break

            batch_name = f'{worker_id}-lichess_games-b{b_idx:02d}'
            batch_dir = work_dir / batch_name
            if batch_dir.exists():
                shutil.rmtree(batch_dir)
            writer = ShardWriter(batch_dir / 'rows' / 'lichess_games', shard_size=16384)
            stats: Counter = Counter()
            t0 = time.perf_counter()
            last_live = 0
            last_log = 0
            print(f'\n[{worker_id}:games] Starting {batch_name} (target={batch_size:,}, sf_workers={sf_workers})', flush=True)
            _write_live_status(
                state_dir, worker_id,
                batch=batch_name, source='lichess_games', month=months[0] if months else '',
                added_in_batch=0, target=batch_size, elapsed_s=0.0, deduped=0, status='running',
            )

            max_inflight = max(4, sf_workers * 2)
            pending_games: list[tuple[str, int]] = []
            last_month = ''
            last_gnum = 0

            try:
                if leftover_rows:
                    used = 0
                    for idx, (kb, row) in enumerate(leftover_rows):
                        if stats['added'] >= batch_size:
                            break
                        used = idx + 1
                        if not dedup.try_add(kb):
                            stats['deduped'] += 1
                            continue
                        sp = split_for_key(kb)
                        writer.add(sp, row)
                        stats[sp] += 1
                        stats['added'] += 1
                    leftover_rows = leftover_rows[used:]

                while stats['added'] < batch_size:
                    while not exhausted and len(inflight) < max_inflight:
                        try:
                            m_name, g_num, pgn_text = next(pgn_iter)
                        except StopIteration:
                            exhausted = True
                            break
                        last_month, last_gnum = m_name, g_num
                        pending_games.append((pgn_text, rng.randrange(1 << 30)))
                        if len(pending_games) >= 24:
                            inflight.append((m_name, g_num, pool.submit(_sf_hybrid_label_pgn_batch, pending_games)))
                            pending_games = []
                    if exhausted and pending_games:
                        inflight.append((last_month, last_gnum, pool.submit(_sf_hybrid_label_pgn_batch, pending_games)))
                        pending_games = []
                    if not inflight:
                        break

                    m_name, g_num, fut = inflight.pop(0)
                    rows, st = fut.result()
                    last_month, last_gnum = m_name, g_num
                    for k, v in st.items():
                        stats[k] += v
                    for idx, (kb, row) in enumerate(rows):
                        if stats['added'] >= batch_size:
                            leftover_rows.extend(rows[idx:])
                            break
                        if not dedup.try_add(kb):
                            stats['deduped'] += 1
                            continue
                        sp = split_for_key(kb)
                        writer.add(sp, row)
                        stats[sp] += 1
                        stats['added'] += 1

                    el = max(1e-3, time.perf_counter() - t0)
                    if stats['added'] - last_live >= 10_000:
                        last_live = stats['added']
                        _write_live_status(
                            state_dir, worker_id,
                            batch=batch_name, source='lichess_games', month=m_name,
                            added_in_batch=stats['added'], target=batch_size,
                            elapsed_s=el, deduped=stats['deduped'], status='running',
                        )
                    if stats['added'] - last_log >= 50_000:
                        last_log = stats['added']
                        print(
                            f'  [{batch_name}] {stats["added"]:,}/{batch_size:,} ({stats["added"] / el:.1f} pos/s) '
                            f'| month={m_name} game={g_num:,} deduped={stats["deduped"]:,}',
                            flush=True,
                        )
            finally:
                writer.close(provenance=dict(
                    source='lichess_games',
                    batch=batch_name,
                    month=last_month,
                    game_cursor=last_gnum,
                    min_elo=min_elo,
                    plies_per_game=plies_per_game,
                    min_ply_gap=min_ply_gap,
                    sf_config='warm_tt_60k_mp1_plus_20k_mp4',
                    stats=dict(stats),
                ))

            if stats['added'] == 0:
                shutil.rmtree(batch_dir, ignore_errors=True)
                break
            commit_batch(
                batch_dir=batch_dir,
                batch_name=batch_name,
                source_name='lichess_games',
                packages_dir=packages_dir,
                state_dir=state_dir,
                dedup=dedup,
                provenance=dict(source='lichess_games', month=last_month, game_cursor=last_gnum),
                elapsed_s=time.perf_counter() - t0,
            )
            if last_month and last_month in months:
                _atomic_write_json(cursor_path, {
                    'month_idx': months.index(last_month),
                    'games_skip': max(0, last_gnum - 50),
                })
    finally:
        for _, _, f in inflight:
            f.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def run_sf_worker(args: argparse.Namespace) -> None:
    worker_id = args.worker_id
    work_dir: Path = args.work_dir / worker_id
    state_dir: Path = args.state_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    months = tuple(m.strip() for m in args.months.split(',') if m.strip())
    if not months:
        raise ValueError('--months must list at least one YYYY-MM month')

    excl: list[Path] = []
    if args.exclude_bin and args.exclude_bin.exists():
        excl.append(args.exclude_bin)
    if args.extra_exclude_bins:
        for item in args.extra_exclude_bins.split(','):
            s = item.strip()
            if s and Path(s).exists():
                excl.append(Path(s))

    dedup = PersistentCompactDedup(
        state_dir / f'{worker_id}_seen.bin',
        exclude_files=excl,
    )
    print(
        f'[{worker_id}] Dedup ready: {len(dedup):,} excluded/prior keys | '
        f'min_elo={args.min_elo} plies/game={args.plies_per_game} gap={args.min_ply_gap} | months={list(months)}',
        flush=True,
    )

    if args.smoke:
        puz_q = 100 if args.puzzle_quota > 0 else 0
        gam_bs, gam_nb = 200, 1
        sf_w = 4
    else:
        puz_q = args.puzzle_quota
        gam_bs, gam_nb = args.games_batch_size, args.games_batches
        sf_w = args.sf_workers

    _sf_puzzles(
        worker_id=worker_id,
        work_dir=work_dir,
        state_dir=state_dir,
        packages_dir=args.packages_dir,
        dedup=dedup,
        stockfish=args.stockfish,
        sf_workers=sf_w,
        quota=puz_q,
        min_rating=args.puzzle_min_rating,
    )
    _sf_games(
        worker_id=worker_id,
        work_dir=work_dir,
        state_dir=state_dir,
        packages_dir=args.packages_dir,
        dedup=dedup,
        stockfish=args.stockfish,
        sf_workers=sf_w,
        batch_size=gam_bs,
        num_batches=gam_nb,
        months=months,
        min_elo=args.min_elo,
        plies_per_game=args.plies_per_game,
        min_ply_gap=args.min_ply_gap,
        min_moves=args.min_moves,
    )
    _write_live_status(
        state_dir, worker_id,
        batch='completed', source='all', month='-',
        added_in_batch=0, target=0, elapsed_s=1.0, deduped=0, status='completed',
    )
    print(f'[{worker_id}] ALL BATCHES COMPLETE.', flush=True)


def run_salvage_batch(args: argparse.Namespace) -> None:
    """Safely pack already-flushed .npy shards of an interrupted batch and persist seen keys."""
    worker_id = args.worker_id
    batch_name = args.batch_name
    batch_dir = args.work_dir / worker_id / batch_name
    src_dir = batch_dir / 'rows' / args.source
    if not src_dir.is_dir():
        raise FileNotFoundError(f'Missing source directory: {src_dir}')

    # Remove any leftover atomic .tmp.npy files from interrupted flush.
    for tmp in src_dir.glob('*.tmp.npy'):
        tmp.unlink()

    counts = {'train': 0, 'val': 0, 'test': 0}
    dedup = PersistentCompactDedup(args.state_dir / f'{worker_id}_seen.bin')
    npy_files = sorted(
        p for p in src_dir.glob('*.npy')
        if not p.name.endswith('.tmp.npy') and p.name.split('-')[0] in counts
    )
    if not npy_files:
        raise RuntimeError(f'No valid .npy shards found in {src_dir}')

    added_keys = 0
    for p in npy_files:
        split = p.name.split('-')[0]
        arr = np.load(p, mmap_mode='r', allow_pickle=False)
        counts[split] += len(arr)
        for k in arr['key']:
            if dedup.try_add(k.tobytes()):
                added_keys += 1

    manifest_path = src_dir / 'manifest.json'
    if not manifest_path.exists():
        _atomic_write_json(manifest_path, dict(
            schema=2,
            counts=counts,
            row_bytes=DTYPE.itemsize,
            provenance=dict(
                source=args.source,
                batch=batch_name,
                month=args.month,
                game_cursor=args.game_cursor,
                salvaged=True,
                sf_config='warm_tt_60k_mp1_plus_20k_mp4',
            ),
        ))

    rec = commit_batch(
        batch_dir=batch_dir,
        batch_name=batch_name,
        source_name=args.source,
        packages_dir=args.packages_dir,
        state_dir=args.state_dir,
        dedup=dedup,
        provenance=dict(source=args.source, month=args.month, game_cursor=args.game_cursor, salvaged=True),
        elapsed_s=args.elapsed_seconds,
    )
    if args.update_cursor:
        cursor_path = args.state_dir / f'{worker_id}_games_cursor.json'
        cur = _read_json_or(cursor_path, {'month_idx': 0, 'games_skip': 0})
        cur['games_skip'] = max(int(cur.get('games_skip', 0)), max(0, int(args.game_cursor) - 500))
        _atomic_write_json(cursor_path, cur)
    print(
        f'[salvage] Committed {batch_name}: {rec["rows"]:,} rows | added {added_keys:,} new keys to {worker_id}_seen.bin',
        flush=True,
    )


def run_merge_bins(args: argparse.Namespace) -> None:
    """Merge one or more uint64x2 key .bin files into a deduplicated sorted snapshot."""
    parts: list[np.ndarray] = []
    for raw in args.inputs:
        p = Path(raw)
        if p.exists() and p.stat().st_size > 0:
            sz = p.stat().st_size
            if sz % 16 != 0:
                raise ValueError(f'{p} size {sz} not multiple of 16')
            parts.append(np.fromfile(p, dtype=KEY_DTYPE))
    merged = unique_sorted_keys(np.concatenate(parts, dtype=KEY_DTYPE) if len(parts) > 1 else parts[0]) if parts else np.empty(0, dtype=KEY_DTYPE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.bin.tmp')
    with tmp.open('wb') as fh:
        merged.tofile(fh)
    tmp.replace(args.out)
    print(f'[merge-bins] Wrote {len(merged):,} unique keys -> {args.out}', flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    ex = sub.add_parser('build-exclude', help='Consolidate Iron Gate + Calibration + Openings exclusion keys')
    ex.add_argument('--iron-gate-keys', type=Path, default=Path('/work/exclude/exclude-keys.bin'))
    ex.add_argument('--openings-fen', type=Path, default=Path('/work/exclude/balanced-openings-10000.fen'))
    ex.add_argument('--calibration-fen', type=Path, default=ROOT / 'neurochess/calibration.fen')
    ex.add_argument('--out', type=Path, default=Path('/work/exclude/iron-gate-and-openings.bin'))

    mb = sub.add_parser('merge-bins', help='Merge uint64x2 key .bin files into a single sorted snapshot')
    mb.add_argument('--out', type=Path, required=True)
    mb.add_argument('inputs', nargs='+')

    sb = sub.add_parser('salvage-batch', help='Pack flushed .npy shards of an interrupted batch and commit it')
    sb.add_argument('--worker-id', required=True)
    sb.add_argument('--batch-name', required=True)
    sb.add_argument('--source', default='lichess_games')
    sb.add_argument('--month', default='')
    sb.add_argument('--game-cursor', type=int, default=0)
    sb.add_argument('--elapsed-seconds', type=float, default=0.0)
    sb.add_argument('--update-cursor', action='store_true')
    sb.add_argument('--work-dir', type=Path, default=Path('/work/work'))
    sb.add_argument('--state-dir', type=Path, default=Path('/work/state'))
    sb.add_argument('--packages-dir', type=Path, default=Path('/work/packages'))

    sw = sub.add_parser('sf-worker', help='Stockfish warm-TT labeling worker over Puzzles + Monthly PGNs')
    sw.add_argument('--worker-id', required=True, help='Short worker ID (e.g. w1, w2)')
    sw.add_argument('--work-dir', type=Path, default=Path('/work/work'))
    sw.add_argument('--state-dir', type=Path, default=Path('/work/state'))
    sw.add_argument('--exclude-bin', type=Path, default=Path('/work/exclude/iron-gate-and-openings.bin'))
    sw.add_argument('--extra-exclude-bins', default='', help='Comma-separated extra .bin exclusion files')
    sw.add_argument('--packages-dir', type=Path, default=Path('/work/packages'))
    sw.add_argument('--stockfish', type=Path, default=Path('/usr/local/bin/stockfish'))
    sw.add_argument('--sf-workers', type=int, default=23)
    sw.add_argument('--puzzle-quota', type=int, default=0)
    sw.add_argument('--puzzle-min-rating', type=int, default=1800)
    sw.add_argument('--games-batch-size', type=int, default=2_000_000)
    sw.add_argument('--games-batches', type=int, default=12)
    sw.add_argument('--min-elo', type=int, default=2000)
    sw.add_argument('--plies-per-game', type=int, default=5)
    sw.add_argument('--min-ply-gap', type=int, default=5)
    sw.add_argument('--min-moves', type=int, default=24)
    sw.add_argument('--months', default=','.join(DEFAULT_W1_MONTHS))
    sw.add_argument('--smoke', action='store_true')

    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.cmd == 'build-exclude':
        run_build_exclude(args)
    elif args.cmd == 'merge-bins':
        run_merge_bins(args)
    elif args.cmd == 'salvage-batch':
        run_salvage_batch(args)
    elif args.cmd == 'sf-worker':
        run_sf_worker(args)


if __name__ == '__main__':
    main()
