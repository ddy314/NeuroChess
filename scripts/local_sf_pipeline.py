#!/usr/bin/env python3
"""Zero-disk local streaming Stockfish 18 labeling pipeline for NeuroChess.

Streams compressed Lichess monthly PGN dumps purely through a RAM ring buffer
into ``zstd -dc`` -> ``sf18_labeler`` -> ``.ncs.zst`` shard packs with SHA-256
verification, deleting raw ``.npy`` shards immediately on every committed batch.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_iron_gate import KEY_DTYPE, unique_sorted_keys
from scripts.cloud_50m_pipeline import (
    BoundedHttpZstd,
    PersistentCompactDedup,
    _atomic_write_json,
    _batch_marker_path,
    _read_json_or,
    _write_live_status,
    commit_batch,
    run_build_exclude,
    run_salvage_batch,
)
from scripts.prepare_local_data import _iter_filtered_pgn_blocks, lichess_games_month_url

DEFAULT_BASE_DIR = ROOT / 'output' / 'local-sf-pipeline'
DEFAULT_LABELER = ROOT / 'native' / 'sf_labeler' / 'build' / 'sf18_labeler'
DEFAULT_IRON_GATE_KEYS = ROOT / 'data' / 'iron-gate-v4' / 'exclude-keys.bin'
DEFAULT_OPENINGS_FEN = ROOT / 'data' / 'balanced-openings-10000.fen'
DEFAULT_CALIBRATION_FEN = ROOT / 'neurochess' / 'calibration.fen'

# Fresh 2022 monthly dumps: disjoint from cloud 2023-2024 months, 2026, 2025-12, 2024-02, 2021-03, and salvaged 2022-12 b01.
DEFAULT_LOCAL_MONTHS: tuple[str, ...] = (
    '2022-11', '2022-10', '2022-09', '2022-08', '2022-07', '2022-06',
    '2022-05', '2022-04', '2022-03', '2022-02', '2022-01',
)

PROGRESS_RE = re.compile(
    r'\[progress\]\s+added=(\d+)\s+quota=(\d+)\s+rate=([\d.]+)\s+pos/s\s+nps=([\d.]+)\s+Mnps\s+deduped=(\d+)\s+games=(\d+)'
)
FINAL_PGN_RE = re.compile(
    r'\[sf18_labeler:pgn\].*added=(\d+)\s+elapsed=([\d.]+)s\s+rate=([\d.]+)\s+pos/s\s+nps=([\d.]+)\s+Mnps\s+deduped=(\d+)\s+games=(\d+)'
)


def _dirs_for_base(base_dir: Path) -> tuple[Path, Path, Path, Path]:
    return (
        base_dir / 'work',
        base_dir / 'state',
        base_dir / 'packages',
        base_dir / 'exclude',
    )


def ensure_exclude_bin(exclude_bin: Path) -> Path:
    if exclude_bin.exists() and exclude_bin.stat().st_size > 0:
        return exclude_bin
    print(f'[exclude] Building base exclusion keys -> {exclude_bin}', flush=True)
    run_build_exclude(SimpleNamespace(
        iron_gate_keys=DEFAULT_IRON_GATE_KEYS if DEFAULT_IRON_GATE_KEYS.exists() else None,
        openings_fen=DEFAULT_OPENINGS_FEN if DEFAULT_OPENINGS_FEN.exists() else None,
        calibration_fen=DEFAULT_CALIBRATION_FEN,
        out=exclude_bin,
    ))
    return exclude_bin


def write_combined_exclude_snapshot(dedup: PersistentCompactDedup, out_path: Path) -> None:
    dedup.flush()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.bin.tmp')
    if len(dedup._hi):
        arr = np.empty(len(dedup._hi), dtype=KEY_DTYPE)
        arr['hi'] = dedup._hi
        arr['lo'] = dedup._lo
        with tmp.open('wb') as fh:
            arr.tofile(fh)
    else:
        tmp.write_bytes(b'')
    tmp.replace(out_path)


def absorb_batch_keys_into_dedup(rows_src_dir: Path, dedup: PersistentCompactDedup) -> int:
    added = 0
    if not rows_src_dir.is_dir():
        return 0
    for npy_p in sorted(rows_src_dir.glob('*.npy')):
        if npy_p.name.endswith('.tmp.npy'):
            continue
        arr = np.load(npy_p, mmap_mode='r', allow_pickle=False)
        for k in arr['key']:
            if dedup.try_add(k.tobytes()):
                added += 1
    dedup.flush()
    return added


class MultiMonthStreamFeeder:
    """Runs K parallel HTTP->zstd month streams in RAM, feeding one shared queue."""

    def __init__(
        self,
        months: Sequence[str],
        cursor_path: Path,
        min_elo: int,
        parallel_streams: int = 3,
        queue_mib: int = 64,
    ) -> None:
        self.months = tuple(months)
        self.cursor_path = cursor_path
        self.min_elo = int(min_elo)
        self.k = max(1, min(int(parallel_streams), len(self.months)))
        self.queue_mib = max(16, int(queue_mib))
        self.shards: list[tuple[str, ...]] = [tuple(self.months[s::self.k]) for s in range(self.k)]

        raw_cur = _read_json_or(cursor_path, {})
        self.cursors: dict[str, dict[str, int]] = {
            str(s): {
                'month_idx': int(raw_cur.get(str(s), {}).get('month_idx', 0)),
                'games_skip': int(raw_cur.get(str(s), {}).get('games_skip', 0)),
            }
            for s in range(self.k)
        }

        self._q: queue.Queue[tuple[int, str, int, str] | None] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._streams: list[BoundedHttpZstd | None] = [None] * self.k
        self._stream_pos: dict[int, tuple[str, int]] = {}
        self._lock = threading.Lock()
        self._active = self.k
        self._exhausted = False
        self._pushback: tuple[int, str, int, str] | None = None
        self.errors: list[BaseException] = []

        self._threads = [
            threading.Thread(target=self._run_stream, args=(s,), daemon=True)
            for s in range(self.k)
        ]
        for t in self._threads:
            t.start()

    def _put_block(self, item: tuple[int, str, int, str]) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _run_stream(self, s_idx: int) -> None:
        months = self.shards[s_idx]
        cur = self.cursors[str(s_idx)]
        start_m = int(cur['month_idx'])
        start_skip = int(cur['games_skip'])

        try:
            for m_idx in range(start_m, len(months)):
                if self._stop.is_set():
                    break
                month = months[m_idx]
                url = lichess_games_month_url(month)
                skip = start_skip if m_idx == start_m else 0
                print(f'[stream-{s_idx}] Opening {month} (skip_games={skip:,}): {url}', flush=True)
                st_obj = BoundedHttpZstd(url, queue_mib=self.queue_mib)
                with self._lock:
                    self._streams[s_idx] = st_obj
                assert st_obj.stdout is not None
                text_stream = io.TextIOWrapper(st_obj.stdout, encoding='utf-8', errors='replace')
                m_stats: Counter = Counter()
                try:
                    for pgn_text in _iter_filtered_pgn_blocks(text_stream, self.min_elo, m_stats, skip_games=skip):
                        if self._stop.is_set():
                            break
                        g_num = int(m_stats['games'])
                        with self._lock:
                            self._stream_pos[s_idx] = (month, g_num)
                        if not self._put_block((s_idx, month, g_num, pgn_text)):
                            break
                    if not self._stop.is_set() and st_obj.error is not None:
                        raise RuntimeError(f'[stream-{s_idx}] {month} failed: {st_obj.error}')
                finally:
                    with self._lock:
                        self._streams[s_idx] = None
                    st_obj.stop()

                if self._stop.is_set():
                    break
                with self._lock:
                    self.cursors[str(s_idx)] = {'month_idx': m_idx + 1, 'games_skip': 0}
                start_skip = 0
        except BaseException as exc:
            if not self._stop.is_set():
                self.errors.append(exc)
                print(f'[stream-{s_idx}] ERROR: {exc}', flush=True)
        finally:
            with self._lock:
                self._active -= 1
                done_all = self._active == 0
            if done_all:
                try:
                    self._q.put(None, timeout=1.0)
                except queue.Full:
                    pass

    def next_block(self, timeout_s: float = 0.5) -> tuple[bool, tuple[int, str, int, str] | None]:
        if self._pushback is not None:
            blk = self._pushback
            self._pushback = None
            return True, blk
        if self._exhausted:
            return True, None
        try:
            item = self._q.get(timeout=timeout_s)
        except queue.Empty:
            return False, None
        if item is None:
            self._exhausted = True
            return True, None
        return True, item

    def pushback(self, blk: tuple[int, str, int, str]) -> None:
        self._pushback = blk

    def save_cursors(self) -> None:
        with self._lock:
            snap: dict[str, dict[str, int]] = {}
            for s_idx in range(self.k):
                base = dict(self.cursors[str(s_idx)])
                pos = self._stream_pos.get(s_idx)
                if pos is not None and pos[0] in self.shards[s_idx]:
                    m_name, g_num = pos
                    m_idx = self.shards[s_idx].index(m_name)
                    if m_idx >= base['month_idx']:
                        base = {'month_idx': m_idx, 'games_skip': max(0, int(g_num) - 50)}
                snap[str(s_idx)] = base
        _atomic_write_json(self.cursor_path, snap)

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            active_streams = [s for s in self._streams if s is not None]
        for s_obj in active_streams:
            s_obj.stop()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        for t in self._threads:
            t.join(timeout=5)


def run_pipeline(args: argparse.Namespace) -> int:
    base_dir: Path = args.base_dir
    work_dir, state_dir, packages_dir, exclude_dir = _dirs_for_base(base_dir)
    worker_id = args.worker_id
    worker_work = work_dir / worker_id
    worker_work.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    packages_dir.mkdir(parents=True, exist_ok=True)
    exclude_dir.mkdir(parents=True, exist_ok=True)

    months = tuple(m.strip() for m in args.months.split(',') if m.strip())
    if not months:
        raise ValueError('--months must specify at least one YYYY-MM month')

    labeler_bin: Path = args.labeler
    if not labeler_bin.is_file():
        raise FileNotFoundError(f'Missing sf18_labeler binary: {labeler_bin}')

    exclude_bin = ensure_exclude_bin(args.exclude_bin or (exclude_dir / 'iron-gate-and-openings.bin'))
    excl_files = [exclude_bin]
    if args.extra_exclude_bins:
        for item in args.extra_exclude_bins.split(','):
            s = item.strip()
            if s and Path(s).exists():
                excl_files.append(Path(s))

    dedup = PersistentCompactDedup(state_dir / f'{worker_id}_seen.bin', exclude_files=excl_files)
    print(
        f'[{worker_id}] Ready | excluded/seen={len(dedup):,} | threads={args.threads} hash_kb={args.hash_kb} '
        f'| nodes={args.pass1_nodes}+{args.pass2_nodes} | early_stop={args.early_stop} | months={list(months)}',
        flush=True,
    )

    if args.smoke:
        batch_size = 200
        num_batches = 1
        threads = min(args.threads, 16)
        progress_every = 100
        shard_size = 16384
        parallel_streams = 1
    else:
        batch_size = int(args.batch_size)
        num_batches = int(args.batches)
        threads = int(args.threads)
        progress_every = int(args.progress_every)
        shard_size = int(args.shard_size)
        parallel_streams = int(args.parallel_streams)

    pending_batches = [
        b_idx for b_idx in range(1, num_batches + 1)
        if not _batch_marker_path(state_dir, f'{worker_id}-lichess_games-b{b_idx:02d}').exists()
    ]
    if not pending_batches:
        print(f'[{worker_id}] All {num_batches} batches already completed.', flush=True)
        return 0

    stop_requested = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f'\n[{worker_id}] Received signal {signum}; draining current batch cleanly...', flush=True)
        stop_requested.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    cursor_path = state_dir / f'{worker_id}_stream_cursors.json'
    active_exclude_path = state_dir / f'{worker_id}_active_exclude.bin'
    per_stream_mib = 64 if parallel_streams > 1 else args.queue_mib
    stream_mgr = MultiMonthStreamFeeder(
        months,
        cursor_path,
        min_elo=args.min_elo,
        parallel_streams=parallel_streams,
        queue_mib=per_stream_mib,
    )

    last_month = months[0]
    last_gnum = 0

    try:
        for b_idx in pending_batches:
            if stop_requested.is_set():
                break

            batch_name = f'{worker_id}-lichess_games-b{b_idx:02d}'
            batch_dir = worker_work / batch_name
            if batch_dir.exists():
                shutil.rmtree(batch_dir)
            rows_dir = batch_dir / 'rows' / 'lichess_games'
            rows_dir.mkdir(parents=True, exist_ok=True)

            write_combined_exclude_snapshot(dedup, active_exclude_path)
            t0 = time.perf_counter()
            print(f'\n[{batch_name}] Starting (quota={batch_size:,}, threads={threads}, exclude={len(dedup):,})', flush=True)
            _write_live_status(
                state_dir, worker_id,
                batch=batch_name, source='lichess_games', month=last_month,
                added_in_batch=0, target=batch_size, elapsed_s=0.0, deduped=0, status='running',
            )

            cmd = [
                str(labeler_bin),
                '--pgn-stream', '-',
                '--out-dir', str(rows_dir),
                '--exclude-bin', str(active_exclude_path),
                '--threads', str(threads),
                '--hash-kb', str(args.hash_kb),
                '--pass1-nodes', str(args.pass1_nodes),
                '--pass2-nodes', str(args.pass2_nodes),
                '--pass2-multipv', str(args.pass2_multipv),
                '--min-elo', str(args.min_elo),
                '--plies-per-game', str(args.plies_per_game),
                '--min-ply-gap', str(args.min_ply_gap),
                '--min-moves', str(args.min_moves),
                '--quota', str(batch_size),
                '--shard-size', str(shard_size),
                '--progress-every', str(progress_every),
            ]
            if not args.clear_history:
                cmd.append('--no-clear-history')
            if args.early_stop:
                cmd.extend([
                    '--early-stop',
                    '--early-stop-min-nodes', str(args.early_stop_min_nodes),
                    '--early-stop-stable-depths', str(args.early_stop_stable_depths),
                    '--early-stop-decisive-cp', str(args.early_stop_decisive_cp),
                ])

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=1024 * 1024,
            )

            shared_stats: dict[str, Any] = {'added': 0, 'deduped': 0, 'rate': 0.0, 'mnps': 0.0, 'games': 0}
            month_box: list[Any] = [last_month, last_gnum]

            def _read_stderr() -> None:
                assert proc.stderr is not None
                last_log = 0
                for raw_line in proc.stderr:
                    line = raw_line.decode('utf-8', errors='replace').rstrip('\r\n')
                    mp = PROGRESS_RE.search(line)
                    if mp:
                        added_n = int(mp.group(1))
                        rate_f = float(mp.group(3))
                        mnps_f = float(mp.group(4))
                        dedup_n = int(mp.group(5))
                        games_n = int(mp.group(6))
                        shared_stats.update(added=added_n, deduped=dedup_n, rate=rate_f, mnps=mnps_f, games=games_n)
                        el_now = time.perf_counter() - t0
                        _write_live_status(
                            state_dir, worker_id,
                            batch=batch_name, source='lichess_games', month=str(month_box[0]),
                            added_in_batch=added_n, target=batch_size,
                            elapsed_s=el_now, deduped=dedup_n, status='running',
                        )
                        if added_n - last_log >= max(20_000, progress_every) or added_n >= batch_size:
                            last_log = added_n
                            print(
                                f'  [{batch_name}] {added_n:,}/{batch_size:,} ({rate_f:.1f} pos/s, {mnps_f:.2f} Mnps) '
                                f'| month={month_box[0]} game={month_box[1]:,} deduped={dedup_n:,}',
                                flush=True,
                            )
                        continue
                    mf = FINAL_PGN_RE.search(line)
                    if mf:
                        shared_stats.update(
                            added=int(mf.group(1)),
                            rate=float(mf.group(3)),
                            mnps=float(mf.group(4)),
                            deduped=int(mf.group(5)),
                            games=int(mf.group(6)),
                        )
                    elif line.strip():
                        print(f'  [sf18_labeler] {line}', flush=True)

            err_thread = threading.Thread(target=_read_stderr, daemon=True)
            err_thread.start()

            term_sent = False
            exhausted = False
            assert proc.stdin is not None
            try:
                while proc.poll() is None:
                    if stop_requested.is_set():
                        if not term_sent:
                            proc.terminate()
                            term_sent = True
                        break
                    got_item, blk = stream_mgr.next_block(timeout_s=0.5)
                    if not got_item:
                        continue
                    if blk is None:
                        exhausted = True
                        break
                    _s_idx, m_name, g_num, pgn_text = blk
                    last_month, last_gnum = m_name, g_num
                    month_box[0], month_box[1] = m_name, g_num
                    payload = pgn_text if pgn_text.endswith('\n\n') else (pgn_text.rstrip('\r\n') + '\n\n')
                    try:
                        proc.stdin.write(payload.encode('utf-8'))
                    except (BrokenPipeError, OSError):
                        stream_mgr.pushback(blk)
                        break
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            if stop_requested.is_set() and not term_sent:
                proc.terminate()
            try:
                rc = proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            err_thread.join(timeout=5)

            if stop_requested.is_set():
                _write_live_status(
                    state_dir, worker_id,
                    batch=batch_name, source='lichess_games', month=last_month,
                    added_in_batch=int(shared_stats['added']), target=batch_size,
                    elapsed_s=time.perf_counter() - t0, deduped=int(shared_stats['deduped']),
                    status='stopped',
                )
                print(
                    f'[{batch_name}] Interrupted cleanly; shards kept at {rows_dir}. '
                    f'Run `salvage --batch-name {batch_name}` to pack partial shards if needed.',
                    flush=True,
                )
                break

            if rc != 0:
                raise RuntimeError(f'sf18_labeler exited with code {rc} during {batch_name}')

            new_keys = absorb_batch_keys_into_dedup(rows_dir, dedup)
            manifest = _read_json_or(rows_dir / 'manifest.json', {})
            row_tot = sum(int(v) for v in manifest.get('counts', {}).values())
            if row_tot <= 0:
                shutil.rmtree(batch_dir, ignore_errors=True)
                if exhausted:
                    print(f'[{batch_name}] Streams exhausted cleanly with 0 remaining rows.', flush=True)
                    break
                continue

            commit_batch(
                batch_dir=batch_dir,
                batch_name=batch_name,
                source_name='lichess_games',
                packages_dir=packages_dir,
                state_dir=state_dir,
                dedup=dedup,
                provenance=dict(
                    source='lichess_games',
                    month=last_month,
                    game_cursor=last_gnum,
                    min_elo=args.min_elo,
                    plies_per_game=args.plies_per_game,
                    min_ply_gap=args.min_ply_gap,
                    sf_config=f'{args.pass1_nodes}_mp1+{args.pass2_nodes}_mp{args.pass2_multipv}',
                    early_stop=bool(args.early_stop),
                    deduped=int(shared_stats['deduped']),
                    new_keys_absorbed=new_keys,
                ),
                elapsed_s=time.perf_counter() - t0,
            )
            stream_mgr.save_cursors()
            if exhausted:
                print(f'[{batch_name}] Reached end of configured months.', flush=True)
                break

        if not stop_requested.is_set():
            _write_live_status(
                state_dir, worker_id,
                batch='completed', source='all', month=last_month,
                added_in_batch=0, target=0, elapsed_s=1.0, deduped=0, status='completed',
            )
            print(f'[{worker_id}] Pipeline finished cleanly.', flush=True)
        return 0
    finally:
        stream_mgr.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    rn = sub.add_parser('run', help='Run continuous zero-disk Lichess streaming Stockfish labeling')
    rn.add_argument('--base-dir', type=Path, default=DEFAULT_BASE_DIR)
    rn.add_argument('--worker-id', default='local')
    rn.add_argument('--labeler', type=Path, default=DEFAULT_LABELER)
    rn.add_argument('--exclude-bin', type=Path, default=None)
    rn.add_argument('--extra-exclude-bins', default='')
    rn.add_argument('--months', default=','.join(DEFAULT_LOCAL_MONTHS))
    rn.add_argument('--threads', type=int, default=20)
    rn.add_argument('--hash-kb', type=int, default=4096)
    rn.add_argument('--pass1-nodes', type=int, default=60_000)
    rn.add_argument('--pass2-nodes', type=int, default=20_000)
    rn.add_argument('--pass2-multipv', type=int, default=4)
    rn.add_argument('--no-clear-history', dest='clear_history', action='store_false')
    rn.set_defaults(clear_history=True)
    rn.add_argument('--early-stop', action='store_true')
    rn.add_argument('--early-stop-min-nodes', type=int, default=15_000)
    rn.add_argument('--early-stop-stable-depths', type=int, default=4)
    rn.add_argument('--early-stop-decisive-cp', type=int, default=500)
    rn.add_argument('--min-elo', type=int, default=2000)
    rn.add_argument('--plies-per-game', type=int, default=5)
    rn.add_argument('--min-ply-gap', type=int, default=5)
    rn.add_argument('--min-moves', type=int, default=24)
    rn.add_argument('--batch-size', type=int, default=500_000)
    rn.add_argument('--batches', type=int, default=40)
    rn.add_argument('--shard-size', type=int, default=16_384)
    rn.add_argument('--progress-every', type=int, default=2_000)
    rn.add_argument('--queue-mib', type=int, default=128)
    rn.add_argument('--parallel-streams', type=int, default=3)
    rn.add_argument('--smoke', action='store_true')

    sb = sub.add_parser('salvage', help='Pack interrupted batch .npy shards into .ncs.zst and commit')
    sb.add_argument('--base-dir', type=Path, default=DEFAULT_BASE_DIR)
    sb.add_argument('--worker-id', default='local')
    sb.add_argument('--batch-name', required=True)
    sb.add_argument('--source', default='lichess_games')
    sb.add_argument('--month', default='')
    sb.add_argument('--game-cursor', type=int, default=0)
    sb.add_argument('--elapsed-seconds', type=float, default=0.0)
    sb.add_argument('--update-cursor', action='store_true')

    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == 'run':
        return run_pipeline(args)
    if args.cmd == 'salvage':
        work_dir, state_dir, packages_dir, _ = _dirs_for_base(args.base_dir)
        run_salvage_batch(SimpleNamespace(
            worker_id=args.worker_id,
            batch_name=args.batch_name,
            source=args.source,
            month=args.month,
            game_cursor=args.game_cursor,
            elapsed_seconds=args.elapsed_seconds,
            update_cursor=args.update_cursor,
            work_dir=work_dir,
            state_dir=state_dir,
            packages_dir=packages_dir,
        ))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
