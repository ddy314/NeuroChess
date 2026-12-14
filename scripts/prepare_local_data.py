#!/usr/bin/env python3
"""One-click multi-source dataset download, Stockfish/Lc0/Syzygy labeling, and global dedup.

Produces leak-free 98/1/1 train/val/test ``.npy`` shards under ``--out/<source>/``
using ``neurochess.dataset.DTYPE`` with zero duplicate canonical positions within
or across sources.

Examples:
    # Fast smoke/verification (~220k positions)
    python -m scripts.prepare_local_data --out data/fresh-quick --preset quick

    # Standard local training set (~10.3M unique positions, all 5 sources)
    python -m scripts.prepare_local_data --out data/fresh-v2 --preset standard

    # Large training set (~30.6M unique positions, skipping first 10M of Lichess Eval DB)
    python -m scripts.prepare_local_data --out data/fresh-30m --preset large --lichess-eval-skip 10000000
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import multiprocessing.util as mp_util
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import chess.syzygy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.records import DTYPE, FLAG_FULL_ACTION, FLAG_POLICY_SET, ShardWriter, empty_record
from neurochess.encoding import position_key, split_for_key
from neurochess.lc0_decode import V6_RECORD_SIZE, decode_v6_record
from neurochess.targets import assign_targets, score_targets

LICHESS_EVAL_URL = 'https://database.lichess.org/lichess_db_eval.jsonl.zst'
LICHESS_PUZZLE_URL = 'https://database.lichess.org/lichess_db_puzzle.csv.zst'
LICHESS_GAMES_MONTH_URL = 'https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst'
GAMES_CURSOR_NAME = '_games_cursor.json'
GAMES_CURSOR_MIN_STEP = 50_000  # persist the cursor at most once per this many games


def lichess_games_month_url(month: str) -> str:
    """URL of a monthly standard-rated PGN dump, e.g. ``2026-08``."""
    if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', month):
        raise ValueError(f'--lichess-games-month must look like YYYY-MM, got {month!r}')
    return LICHESS_GAMES_MONTH_URL.format(month=month)


def read_games_cursor(src_dir: Path, source: str) -> int:
    """Games already consumed (and safely committed to shards) from *source*; 0 if unknown."""
    path = src_dir / GAMES_CURSOR_NAME
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return 0
    if data.get('source') != source:
        return 0
    return max(0, int(data.get('games_committed', 0)))


def write_games_cursor(src_dir: Path, source: str, games_committed: int) -> None:
    path = src_dir / GAMES_CURSOR_NAME
    tmp = path.with_name(path.name + '.tmp')
    src_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(dict(source=source, games_committed=int(games_committed))), encoding='utf-8')
    tmp.replace(path)
LICHESS_GAMES_LIST_URL = 'https://database.lichess.org/standard/list.txt'
LC0_INDEX_URLS = (
    'https://storage.lczero.org/files/training_data/test80/',
    'https://storage.lczero.org/files/training_data/test79/',
    'https://storage.lczero.org/files/training_data/',
)

PRESETS = {
    'quick': dict(syzygy_local=50_000, lichess_eval=100_000, lc0=50_000, lichess_games=10_000, lichess_puzzles=10_000, chessbench=25_000),
    'standard': dict(syzygy_local=300_000, lichess_eval=5_000_000, lc0=4_000_000, lichess_games=500_000, lichess_puzzles=500_000, chessbench=1_000_000),
    'large': dict(syzygy_local=600_000, lichess_eval=15_000_000, lc0=12_000_000, lichess_games=1_500_000, lichess_puzzles=1_500_000, chessbench=3_000_000),
}

DEFAULT_WEIGHTS = {
    'lichess_eval': 0.42,
    'lc0': 0.30,
    'lichess_games': 0.12,
    'lichess_puzzles': 0.08,
    'syzygy_local': 0.08,
    'chessbench': 0.05,
}
DEFAULT_MAX_EPOCHS = {
    'lichess_eval': 2.0,
    'lc0': 2.0,
    'lichess_games': 3.0,
    'lichess_puzzles': 3.0,
    'syzygy_local': 4.0,
    'chessbench': 1.0,
}

# Material mixes for local 3–5 piece Syzygy tablebases (always includes both Kings).
SYZYGY_MATERIALS = {
    3: ['KQvK', 'KRvK', 'KPvK'],
    4: [
        'KPvKP', 'KQvKP', 'KRvKP', 'KRvKR', 'KBNvK', 'KBBvK', 'KBPvK', 'KNPvK',
        'KPPvK', 'KRBvK', 'KRNvK', 'KQBvK', 'KQNvK', 'KQRvK',
    ],
    5: [
        'KPPvKP', 'KRPvKR', 'KQPvKQ', 'KQPvKR', 'KBPvKP', 'KNPvKP',
        'KRPvKB', 'KRPvKN', 'KBNvKP', 'KBBvKP', 'KNNvKP', 'KRRvKR',
        'KRBvKR', 'KRNvKR', 'KQBvKQ', 'KQNvKQ', 'KQRvKQ', 'KPPvKB',
        'KPPvKN', 'KPPvKR', 'KRPvKP', 'KQPvKP',
    ],
}


class GlobalKeyRegistry:
    """Global canonical-board deduplicator seeded from prior shards & optional exclusion files."""

    def __init__(self, out_dir: Path, exclude_paths: list[Path] | None = None):
        self.seen: set[bytes] = set()
        self.seeded_exclusions = 0
        self.resumed_keys = 0
        self.existing_counts: dict[str, dict[str, int]] = {}

        for p in exclude_paths or []:
            if not p.exists():
                continue
            if p.suffix == '.npy':
                arr = np.load(p, mmap_mode='r', allow_pickle=False)
                raw = arr['key'].tobytes() if arr.dtype.names and 'key' in arr.dtype.names else arr.tobytes()
            else:
                raw = p.read_bytes()
            if len(raw) % 16 != 0:
                raise ValueError(f'Exclusion file {p} byte size is not a multiple of 16')
            mv = memoryview(raw)
            for off in range(0, len(raw), 16):
                k = bytes(mv[off:off + 16])
                if k not in self.seen:
                    self.seen.add(k)
                    self.seeded_exclusions += 1

        if out_dir.exists():
            for src_dir in sorted(out_dir.iterdir()):
                if not src_dir.is_dir() or src_dir.name.startswith('_'):
                    continue
                counts = {'train': 0, 'val': 0, 'test': 0}
                for shard in sorted(src_dir.glob('*.npy')):
                    if shard.name.endswith('.tmp.npy'):
                        continue
                    split = shard.name.split('-')[0]
                    if split not in counts:
                        continue
                    arr = np.load(shard, mmap_mode='r', allow_pickle=False)
                    if arr.dtype != DTYPE:
                        continue
                    counts[split] += len(arr)
                    for k_row in arr['key']:
                        k = k_row.tobytes()
                        if k not in self.seen:
                            self.seen.add(k)
                            self.resumed_keys += 1
                self.existing_counts[src_dir.name] = counts

    def try_add(self, key_bytes: bytes) -> bool:
        if key_bytes in self.seen:
            return False
        self.seen.add(key_bytes)
        return True


def _download_file(url: str, dest: Path) -> None:
    """Download *url* to *dest* using aria2c (multi-connection, resumable) with curl fallback."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    if shutil.which('aria2c'):
        aria2_ctrl = dest.with_name(part.name + '.aria2')
        cmd = [
            'aria2c',
            '--file-allocation=none',
            '-x', '5',
            '-s', '5',
            '-k', '4M',
            '--max-tries=5',
            '--retry-wait=3',
            '--summary-interval=5',
            '--auto-file-renaming=false',
            '-d', str(part.parent),
            '-o', part.name,
        ]
        if aria2_ctrl.exists():
            cmd.append('--continue=true')
        else:
            # Overwrite any partial non-aria2 file (e.g., from an interrupted curl run).
            cmd.append('--allow-overwrite=true')
        cmd.append(url)
        res = subprocess.run(cmd)
        if res.returncode == 0 and part.exists():
            part.replace(dest)
            return
        if aria2_ctrl.exists():
            raise RuntimeError(f'aria2c exited with {res.returncode}; resume with {aria2_ctrl}')
        print(f'  [download] aria2c exited with {res.returncode}; falling back to curl for {url}', flush=True)
    # Curl resumes sequential bytes; an aria2 partial file can contain sparse gaps.
    curl_part = dest.with_name(dest.name + '.curl.part')
    subprocess.run(['curl', '-fL', '-C', '-', '--retry', '3', '-o', str(curl_part), url], check=True)
    curl_part.replace(dest)


def _open_zst_stream(url_or_path: str, keep_path: Path | None = None):
    """Decode a local file or consume a bounded disk buffer populated over HTTP."""
    path = Path(url_or_path)
    if not path.exists() and keep_path is not None:
        _download_file(url_or_path, keep_path)
        path = keep_path
    if path.exists():
        proc = subprocess.Popen(['zstd', '-dc', str(path)], stdout=subprocess.PIPE, bufsize=1 << 20)
        return proc, proc.stdout

    from scripts.raw_stream import DiskBufferedZstd
    buffered = DiskBufferedZstd(url_or_path, os.environ.get('NEUROCHESS_RAW_CACHE'),
                                int(os.environ.get('NEUROCHESS_DOWNLOAD_AHEAD_MIB', '512')))
    buffered.proc._buffered_source = buffered
    return buffered.proc, buffered.proc.stdout


def _stop_stream(proc: subprocess.Popen | None):
    if proc is None:
        return
    buffered = getattr(proc, '_buffered_source', None)
    if buffered is not None:
        buffered.stop()
        return
    try:
        if proc.poll() is None:
            try:
                # A local zstd reader shares the collector's process group.
                if os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                proc.terminate()
            proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _syzygy_symmetries(board: chess.Board):
    """Valid board symmetries preserving pawn direction and no-castling semantics."""
    variants = [board]
    if not board.has_castling_rights(chess.WHITE) and not board.has_castling_rights(chess.BLACK) and board.ep_square is None:
        variants.append(board.transform(chess.flip_horizontal))
        variants.append(board.mirror())
        variants.append(board.mirror().transform(chess.flip_horizontal))
    return variants


def collect_syzygy_local(
    out_dir: Path,
    registry: GlobalKeyRegistry,
    quota: int,
    syzygy_dir: Path,
    seed: int = 42,
) -> dict:
    """Generate exact 3–5 piece positions labeled on ALL legal moves via local Syzygy WDL tables."""
    src_dir = out_dir / 'syzygy_local'
    existing = registry.existing_counts.get('syzygy_local', {'train': 0, 'val': 0, 'test': 0})
    already = sum(existing.values())
    stats = Counter(existing)
    stats['existing'] = already
    if already >= quota:
        return dict(stats)
    if not syzygy_dir.exists() or not any(syzygy_dir.glob('*.rtbw')):
        raise FileNotFoundError(f'Missing local Syzygy .rtbw tables in {syzygy_dir}')

    tb = chess.syzygy.open_tablebase(str(syzygy_dir))
    writer = ShardWriter(src_dir)
    rng = random.Random(seed)
    added = 0
    attempts = 0
    max_attempts = max(quota * 20, 200_000)

    try:
        while already + added < quota and attempts < max_attempts:
            attempts += 1
            pieces = rng.choices([3, 4, 5], weights=[0.1, 0.35, 0.55])[0]
            material = rng.choice(SYZYGY_MATERIALS[pieces])
            white_syms, black_syms = material.split('v')
            squares = rng.sample(range(64), pieces)
            board = chess.Board(None)
            idx = 0
            bad_pawn = False
            for color, syms in ((True, white_syms), (False, black_syms)):
                for sym in syms:
                    sq = squares[idx]
                    idx += 1
                    if sym == 'P' and chess.square_rank(sq) in (0, 7):
                        bad_pawn = True
                        break
                    board.set_piece_at(sq, chess.Piece.from_symbol(sym if color else sym.lower()))
                if bad_pawn:
                    break
            if bad_pawn:
                continue
            board.turn = rng.choice((True, False))
            board.halfmove_clock = 0
            board.fullmove_number = 1
            if not board.is_valid() or board.is_game_over(claim_draw=False) or board.legal_moves.count() < 2:
                continue

            for var in _syzygy_symmetries(board):
                if already + added >= quota:
                    break
                if not var.is_valid() or var.is_game_over(claim_draw=False):
                    continue
                key = position_key(var)
                if key in registry.seen:
                    stats['deduped'] += 1
                    continue
                try:
                    row, legal = empty_record(var)
                    qs = []
                    for move in legal:
                        child = var.copy(stack=False)
                        child.push(move)
                        outcome = child.outcome(claim_draw=False)
                        if outcome is not None:
                            q = 0.0 if outcome.winner is None else (1.0 if outcome.winner == var.turn else -1.0)
                        else:
                            wdl = tb.probe_wdl(child)
                            q = -1.0 if wdl == 2 else (1.0 if wdl == -2 else 0.0)
                        qs.append(q)
                except (KeyError, ValueError):
                    stats['rejected'] += 1
                    continue

                if not registry.try_add(key):
                    stats['deduped'] += 1
                    continue
                qs_arr = np.asarray(qs, dtype=np.float32)
                best = float(qs_arr.max())
                optimal = qs_arr == best
                row['q'][:len(legal)] = qs_arr
                row['qmask'][:len(legal)] = True
                row['policy'][:len(legal)] = optimal.astype(np.float32) / float(optimal.sum())
                row['value'] = [float(best == 1.0), float(best == 0.0), float(best == -1.0)]
                row['value_weight'] = 1.0
                row['flags'] = FLAG_POLICY_SET | FLAG_FULL_ACTION
                split = split_for_key(key)
                writer.add(split, row)
                stats[split] += 1
                added += 1
                if added % 25_000 == 0:
                    print(f'  [syzygy_local] {already + added:,}/{quota:,} (attempts={attempts:,})', flush=True)
    finally:
        tb.close()
        writer.close(provenance=dict(source='syzygy_local', path=str(syzygy_dir)))
    stats['added'] = added
    return dict(stats)


# --- Lichess Eval DB strict worker ---
_EVAL_MIN_DEPTH = 20
_EVAL_MIN_KNODES = 500


def _init_eval_worker(min_depth: int, min_knodes: int):
    global _EVAL_MIN_DEPTH, _EVAL_MIN_KNODES
    _EVAL_MIN_DEPTH = min_depth
    _EVAL_MIN_KNODES = min_knodes


def _eval_batch_worker(lines: list[bytes]):
    rows = []
    stats = Counter()
    for raw in lines:
        stats['scanned'] += 1
        try:
            entry = json.loads(raw)
        except Exception:
            stats['malformed'] += 1
            continue
        evals = entry.get('evals')
        fen = entry.get('fen')
        if not isinstance(evals, list) or not isinstance(fen, str) or len(fen.split()) != 4:
            stats['malformed'] += 1
            continue
        qualified = [
            e for e in evals
            if isinstance(e, dict)
            and isinstance(e.get('depth'), int) and e['depth'] >= _EVAL_MIN_DEPTH
            and isinstance(e.get('knodes'), int) and e['knodes'] >= _EVAL_MIN_KNODES
            and isinstance(e.get('pvs'), list) and len(e['pvs']) >= 1
        ]
        multipv = [e for e in qualified if len(e['pvs']) >= 2]
        if not multipv:
            stats['below_threshold'] += 1
            continue
        try:
            board = chess.Board(fen + ' 0 1')
        except ValueError:
            stats['malformed'] += 1
            continue
        if not board.is_valid() or board.is_game_over(claim_draw=False) or board.legal_moves.count() < 2:
            stats['terminal_or_invalid'] += 1
            continue

        chosen = max(multipv, key=lambda e: (e['depth'], e['knodes'], len(e['pvs'])))
        ref = max(qualified, key=lambda e: (e['depth'], e['knodes']))
        try:
            seen_first = set()
            ranks, wdls, cps = [], [], []
            for pv in chosen['pvs']:
                mv = pv['line'].split()[0]
                if mv in seen_first:
                    raise ValueError('duplicate_pv')
                seen_first.add(mv)
                r, q, _ = score_targets(pv, board.turn)
                ranks.append(r)
                wdls.append(q)
                cps.append(pv.get('cp'))
            if ranks[0] != max(ranks):
                raise ValueError('unsorted_pv')
            _, ref_q, _ = score_targets(ref['pvs'][0], board.turn)
            if abs(wdls[0] - ref_q) > 0.10 + 1e-9:
                raise ValueError('global_wdl_gap')
            if ('mate' in chosen['pvs'][0]) != ('mate' in ref['pvs'][0]):
                raise ValueError('mate_cp_mismatch')
            ref_cp = ref['pvs'][0].get('cp')
            if cps[0] is not None and ref_cp is not None and abs(cps[0] - ref_cp) > 100:
                raise ValueError('global_cp_gap')
            row, legal = empty_record(board)
            assign_targets(row, board, legal, chosen['pvs'])
        except Exception:
            stats['rejected_consistency'] += 1
            continue
        rows.append((row['key'].tobytes(), row))
    return rows, dict(stats)


def collect_lichess_eval(
    out_dir: Path,
    registry: GlobalKeyRegistry,
    quota: int,
    source: str | None = None,
    min_depth: int = 20,
    min_knodes: int = 500,
    skip_lines: int = 0,
    workers: int = 8,
    keep_raw_dir: Path | None = None,
) -> dict:
    """Stream/convert Lichess Eval DB JSONL.ZST with strict MultiPV filtering & global dedup."""
    src_dir = out_dir / 'lichess_eval'
    existing = registry.existing_counts.get('lichess_eval', {'train': 0, 'val': 0, 'test': 0})
    already = sum(existing.values())
    stats = Counter(existing)
    stats['existing'] = already
    if already >= quota:
        return dict(stats)

    url = source or LICHESS_EVAL_URL
    keep_path = (keep_raw_dir / 'lichess_db_eval.jsonl.zst') if (keep_raw_dir and not Path(url).exists()) else None
    proc, stream = _open_zst_stream(url, keep_path)
    writer = ShardWriter(src_dir)
    added = 0
    batch_lines: list[bytes] = []
    batch_size = 2000

    try:
        if skip_lines > 0:
            print(f'  [lichess_eval] Skipping first {skip_lines:,} JSONL lines...', flush=True)
            skipped = 0
            while skipped < skip_lines:
                line = stream.readline()
                if not line:
                    break
                skipped += 1
            stats['skipped_prefix'] = skipped

        with cf.ProcessPoolExecutor(
            max_workers=max(1, workers),
            mp_context=mp.get_context('spawn'),
            initializer=_init_eval_worker,
            initargs=(min_depth, min_knodes),
        ) as pool:
            inflight: list[cf.Future] = []
            max_inflight = max(2, workers * 2)

            def _drain_one(fut: cf.Future):
                nonlocal added
                rows, st = fut.result()
                for k, v in st.items():
                    stats[k] += v
                for key_bytes, row in rows:
                    if already + added >= quota:
                        break
                    if not registry.try_add(key_bytes):
                        stats['deduped'] += 1
                        continue
                    split = split_for_key(key_bytes)
                    writer.add(split, row)
                    stats[split] += 1
                    added += 1
                    if added % 100_000 == 0:
                        print(
                            f'  [lichess_eval] {already + added:,}/{quota:,} '
                            f'(scanned={stats["scanned"]:,}, deduped={stats["deduped"]:,})',
                            flush=True,
                        )

            for line in stream:
                if already + added >= quota:
                    break
                batch_lines.append(line)
                if len(batch_lines) >= batch_size:
                    inflight.append(pool.submit(_eval_batch_worker, batch_lines))
                    batch_lines = []
                    if len(inflight) >= max_inflight:
                        _drain_one(inflight.pop(0))
            if batch_lines and already + added < quota:
                inflight.append(pool.submit(_eval_batch_worker, batch_lines))
            for fut in inflight:
                if already + added >= quota:
                    fut.cancel()
                    continue
                _drain_one(fut)
    finally:
        _stop_stream(proc)
        writer.close(provenance=dict(source='lichess_eval', url=url, min_depth=min_depth, min_knodes=min_knodes, skip_lines=skip_lines))
    stats['added'] = added
    return dict(stats)


# --- Lc0 V6 training tar/gz pipeline ---
def _lc0_gz_worker(args: tuple[bytes, int]):
    gz_bytes, min_visits = args
    rows = []
    scanned = rejected = 0
    try:
        raw = gzip.decompress(gz_bytes)
    except Exception:
        return [], 0, 1
    n = len(raw) // V6_RECORD_SIZE
    for i in range(n):
        scanned += 1
        rec = raw[i * V6_RECORD_SIZE:(i + 1) * V6_RECORD_SIZE]
        row = decode_v6_record(rec, min_visits=min_visits)
        if row is None:
            rejected += 1
            continue
        rows.append((row['key'].tobytes(), row))
    return rows, scanned, rejected


def _fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={'User-Agent': 'curl/8.5.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode('utf-8', errors='ignore')


def _discover_lc0_tar_urls() -> list[str]:
    urls: list[str] = []
    errors: list[str] = []
    for base in LC0_INDEX_URLS:
        try:
            html = _fetch_text(base, timeout=20)
        except Exception as exc:
            errors.append(f'{base}: {exc}')
            continue
        found = []
        for match in re.finditer(r'href="(training-[^"]+\.tar)"[^>]*>[^<]*</a>\s+\S+\s+\S+\s+(\d+)', html):
            name, size = match.group(1), int(match.group(2))
            if size >= 1_000_000:
                found.append((name, base + name))
        found.sort(key=lambda x: x[0], reverse=True)
        urls.extend(u for _, u in found)
    if not urls and errors:
        raise RuntimeError('Failed to list Lc0 tar archives: ' + '; '.join(errors))
    return urls


def collect_lc0(
    out_dir: Path,
    registry: GlobalKeyRegistry,
    quota: int,
    lc0_dir: Path | None = None,
    min_visits: int = 100,
    workers: int = 8,
    keep_raw_dir: Path | None = None,
) -> dict:
    """Stream Lc0 V6TrainingData .tar archives and decode MCTS policy/Q/WDL labels."""
    src_dir = out_dir / 'lc0'
    existing = registry.existing_counts.get('lc0', {'train': 0, 'val': 0, 'test': 0})
    already = sum(existing.values())
    stats = Counter(existing)
    stats['existing'] = already
    if already >= quota:
        return dict(stats)

    writer = ShardWriter(src_dir)
    added = 0
    sources: list[tuple[str, bool]] = []  # (path_or_url, is_local)
    if lc0_dir is not None and lc0_dir.exists():
        for p in sorted(lc0_dir.glob('*.tar'), reverse=True):
            sources.append((str(p), True))
    else:
        for u in _discover_lc0_tar_urls():
            sources.append((u, False))

    if not sources:
        writer.close(provenance=dict(source='lc0', status='no_tars_found'))
        return dict(stats)

    try:
        with cf.ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context('spawn')) as pool:
            for item, is_local in sources:
                if already + added >= quota:
                    break
                proc = None
                fobj = None
                try:
                    if is_local:
                        fobj = open(item, 'rb')
                    elif keep_raw_dir is not None:
                        local_tar = keep_raw_dir / Path(item).name
                        _download_file(item, local_tar)
                        fobj = open(local_tar, 'rb')
                    else:
                        proc = subprocess.Popen(
                            ['curl', '-fsSL', '--retry', '3', item],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            bufsize=1 << 20,
                            preexec_fn=os.setsid,
                        )
                        fobj = proc.stdout

                    inflight: list[cf.Future] = []
                    max_inflight = max(4, workers * 4)

                    def _drain():
                        nonlocal added
                        rows, sc, rej = inflight.pop(0).result()
                        stats['scanned'] += sc
                        stats['rejected'] += rej
                        for key_bytes, row in rows:
                            if already + added >= quota:
                                break
                            if not registry.try_add(key_bytes):
                                stats['deduped'] += 1
                                continue
                            split = split_for_key(key_bytes)
                            writer.add(split, row)
                            stats[split] += 1
                            added += 1
                            if added % 100_000 == 0:
                                print(
                                    f'  [lc0] {already + added:,}/{quota:,} '
                                    f'(scanned={stats["scanned"]:,}, deduped={stats["deduped"]:,})',
                                    flush=True,
                                )

                    with tarfile.open(fileobj=fobj, mode='r|*') as tf:
                        for member in tf:
                            if already + added >= quota:
                                break
                            if not member.isfile() or not member.name.endswith('.gz'):
                                continue
                            extracted = tf.extractfile(member)
                            if extracted is None:
                                continue
                            gz_bytes = extracted.read()
                            inflight.append(pool.submit(_lc0_gz_worker, (gz_bytes, min_visits)))
                            if len(inflight) >= max_inflight:
                                _drain()
                    while inflight and already + added < quota:
                        _drain()
                    for fut in inflight:
                        fut.cancel()
                except Exception as exc:
                    stats['stream_errors'] += 1
                    print(f'  [lc0] warning reading {item}: {exc}', flush=True)
                finally:
                    if fobj is not None and is_local:
                        fobj.close()
                    _stop_stream(proc)
    finally:
        writer.close(provenance=dict(source='lc0', min_visits=min_visits))
    stats['added'] = added
    return dict(stats)


# --- Stockfish worker for Lichess PGN games & Lichess Puzzles ---
_SF_ENGINE = None
_SF_NODES = 50_000
_SF_MULTIPV = 4


def _shutdown_sf_worker():
    global _SF_ENGINE
    if _SF_ENGINE is not None:
        try:
            _SF_ENGINE.quit()
        except Exception:
            try:
                _SF_ENGINE.close()
            except Exception:
                pass
        _SF_ENGINE = None


def _init_sf_worker(engine_path: str, nodes: int, multipv: int):
    global _SF_ENGINE, _SF_NODES, _SF_MULTIPV
    _SF_NODES = nodes
    _SF_MULTIPV = multipv
    if engine_path:
        _SF_ENGINE = chess.engine.SimpleEngine.popen_uci(engine_path)
        _SF_ENGINE.configure({'Threads': 1, 'Hash': 32})
        mp_util.Finalize(None, _shutdown_sf_worker, exitpriority=16)
    else:
        _SF_ENGINE = None


def _sf_label_batch(items: list[tuple[str, str | None]]):
    """Label ``(fen, fallback_played_uci)`` via Stockfish MultiPV or fallback policy-only."""
    rows = []
    stats = Counter()
    for fen, fallback_uci in items:
        stats['candidates'] += 1
        try:
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over(claim_draw=False) or board.legal_moves.count() < 2:
                stats['invalid'] += 1
                continue
            row, legal = empty_record(board)
            if _SF_ENGINE is not None:
                infos = _SF_ENGINE.analyse(board, chess.engine.Limit(nodes=_SF_NODES), multipv=_SF_MULTIPV)
                if not isinstance(infos, list):
                    infos = [infos]
                pvs = []
                for info in infos:
                    pv = info.get('pv')
                    sc = info.get('score')
                    if not pv or sc is None:
                        continue
                    white_sc = sc.white()
                    entry = {'line': pv[0].uci()}
                    if white_sc.is_mate():
                        entry['mate'] = int(white_sc.mate())
                    else:
                        entry['cp'] = int(white_sc.score())
                    pvs.append(entry)
                if not pvs:
                    stats['sf_empty'] += 1
                    continue
                assign_targets(row, board, legal, pvs)
            else:
                if not fallback_uci:
                    stats['no_fallback_move'] += 1
                    continue
                mv = board.parse_uci(fallback_uci)
                slot = legal.index(mv)
                row['policy'][slot] = 1.0
                row['value_weight'] = 0.0  # never poison value head without engine evaluation
            rows.append((row['key'].tobytes(), row))
        except Exception:
            stats['errors'] += 1
    return rows, dict(stats)


def _sf_label_pgn_batch(games: list[tuple[str, int]]):
    """Parse raw PGN game texts in parallel workers and label sampled positions via Stockfish."""
    items: list[tuple[str, str | None]] = []
    parse_stats = Counter()
    for pgn_text, game_seed in games:
        try:
            game = chess.pgn.read_game(io.StringIO(pgn_text))
        except Exception:
            parse_stats['pgn_errors'] += 1
            continue
        if game is None:
            continue
        moves = list(game.mainline_moves())
        if len(moves) < 28:
            continue
        rng = random.Random(game_seed)
        picks = set(rng.sample(range(12, len(moves) - 4), min(2, max(1, (len(moves) - 16) // 8))))
        board = game.board()
        for ply, mv in enumerate(moves):
            if ply in picks:
                items.append((board.fen(), mv.uci()))
            board.push(mv)
    rows, st = _sf_label_batch(items)
    for k, v in parse_stats.items():
        st[k] = st.get(k, 0) + v
    return rows, st


def _iter_filtered_pgn_blocks(text_stream, min_elo: int, stats: Counter, skip_games: int = 0):
    """Fast raw-text PGN scanner: filters Elo/TimeControl before invoking python-chess."""
    if skip_games > 0:
        print(f'  [lichess_games] Skipping first {skip_games:,} PGN games...', flush=True)
    while True:
        headers: list[str] = []
        w_elo = 0
        b_elo = 0
        tc = ''
        saw_header = False
        skipping = stats['games'] < skip_games
        for line in text_stream:
            s = line.strip()
            if not s:
                if saw_header:
                    break
                continue
            if line.startswith('['):
                saw_header = True
                if not skipping:
                    headers.append(line)
                    if line.startswith('[WhiteElo "'):
                        try:
                            w_elo = int(line[11:line.find('"', 11)])
                        except ValueError:
                            w_elo = -1
                    elif line.startswith('[BlackElo "'):
                        try:
                            b_elo = int(line[11:line.find('"', 11)])
                        except ValueError:
                            b_elo = -1
                    elif line.startswith('[TimeControl "'):
                        end_q = line.find('"', 14)
                        if end_q != -1:
                            tc = line[14:end_q]
            else:
                # Non-header line encountered without blank separator.
                if not skipping:
                    headers.append(line)
                break
        if not saw_header:
            break

        stats['games'] += 1
        if skipping:
            if stats['games'] % 2_000_000 == 0 or stats['games'] == skip_games:
                print(f'  [lichess_games] Skipped {stats["games"]:,}/{skip_games:,} games...', flush=True)
            for line in text_stream:
                if not line.strip():
                    break
            continue

        keep = True
        if w_elo < 0 or b_elo < 0:
            keep = False
        elif min(w_elo, b_elo) < min_elo:
            stats['low_elo'] += 1
            keep = False
        elif _min_tc_seconds(tc) < 180:
            stats['bullet_skipped'] += 1
            keep = False

        movetext: list[str] = []
        for line in text_stream:
            if not line.strip():
                break
            if keep:
                movetext.append(line)
        if keep and movetext:
            yield ''.join(headers) + '\n' + ''.join(movetext)


def _close_sf_pool(pool):
    pool.shutdown(wait=True, cancel_futures=True)


def _min_tc_seconds(tc_str: str) -> int:
    m = re.match(r'^(\d+)\+(\d+)$', tc_str.strip())
    if not m:
        return 9999
    return int(m.group(1)) + 40 * int(m.group(2))


def collect_lichess_games(
    out_dir: Path,
    registry: GlobalKeyRegistry,
    quota: int,
    pgn_source: str | None = None,
    stockfish_path: Path | None = None,
    sf_workers: int = 12,
    sf_nodes: int = 50_000,
    sf_multipv: int = 4,
    min_elo: int = 2200,
    keep_raw_dir: Path | None = None,
    seed: int = 42,
    skip_games: int = 0,
) -> dict:
    """Stream Lichess standard rated games (>=min_elo, non-bullet) and label with Stockfish."""
    src_dir = out_dir / 'lichess_games'
    existing = registry.existing_counts.get('lichess_games', {'train': 0, 'val': 0, 'test': 0})
    already = sum(existing.values())
    stats = Counter(existing)
    stats['existing'] = already
    if already >= quota:
        return dict(stats)

    if pgn_source is None:
        urls = [l.strip() for l in _fetch_text(LICHESS_GAMES_LIST_URL, timeout=20).splitlines() if l.strip()]
        if not urls:
            raise RuntimeError('Empty Lichess standard game list')
        pgn_source = urls[0]

    # Resume: a committed cursor for this exact source replaces the hand-picked skip count.
    cursor_games = read_games_cursor(src_dir, pgn_source)
    if cursor_games > skip_games:
        print(f'  [lichess_games] Resuming from committed cursor: game {cursor_games:,}', flush=True)
        skip_games = cursor_games

    keep_path = (keep_raw_dir / Path(pgn_source).name) if (keep_raw_dir and not Path(pgn_source).exists()) else None
    proc, stream = _open_zst_stream(pgn_source, keep_path)
    text_stream = io.TextIOWrapper(stream, encoding='utf-8', errors='replace')
    writer = ShardWriter(src_dir)
    rng = random.Random(seed)
    added = 0
    engine_str = str(stockfish_path) if (stockfish_path and stockfish_path.exists()) else ''

    try:
        pool = cf.ProcessPoolExecutor(
            max_workers=max(1, sf_workers),
            mp_context=mp.get_context('spawn'),
            initializer=_init_sf_worker,
            initargs=(engine_str, sf_nodes, sf_multipv),
        )
        inflight: list[tuple[cf.Future, int]] = []  # (future, index of first game in the batch)
        max_inflight = max(2, sf_workers * 2)
        pending_games: list[tuple[str, int]] = []
        pending_first_idx = skip_games
        game_batch_size = 32
        # Oldest batch whose rows still sit in an unflushed writer buffer, per split.
        buffered_since: dict[str, int | None] = {'train': None, 'val': None, 'test': None}
        last_cursor = skip_games

        def _commit_cursor(next_idx: int) -> None:
            nonlocal last_cursor
            live = [v for v in buffered_since.values() if v is not None]
            safe = min(live) if live else next_idx
            if safe >= last_cursor + GAMES_CURSOR_MIN_STEP:
                write_games_cursor(src_dir, pgn_source, safe)
                last_cursor = safe

        draining_idx: int | None = None

        def _drain_one():
            nonlocal added, draining_idx
            fut, first_idx = inflight.pop(0)
            draining_idx = first_idx
            rows, st = fut.result()
            for k, v in st.items():
                stats[k] += v
            for key_bytes, row in rows:
                if already + added >= quota:
                    break
                if not registry.try_add(key_bytes):
                    stats['deduped'] += 1
                    continue
                split = split_for_key(key_bytes)
                if not writer.buffers[split]:
                    buffered_since[split] = first_idx
                writer.add(split, row)
                if not writer.buffers[split]:  # shard flushed
                    buffered_since[split] = None
                stats[split] += 1
                added += 1
                if added % 25_000 == 0:
                    print(
                        f'  [lichess_games] {already + added:,}/{quota:,} '
                        f'(games={stats["games"]:,}, deduped={stats["deduped"]:,})',
                        flush=True,
                    )
            draining_idx = None
            if inflight:
                nxt = inflight[0][1]
            elif pending_games:
                nxt = pending_first_idx
            else:
                nxt = int(stats['games'])
            _commit_cursor(nxt)

        for pgn_text in _iter_filtered_pgn_blocks(text_stream, min_elo, stats, skip_games=skip_games):
            if already + added >= quota:
                break
            if not pending_games:
                pending_first_idx = int(stats['games']) - 1  # games to skip to restart at this one
            pending_games.append((pgn_text, rng.randrange(1 << 30)))
            if len(pending_games) >= game_batch_size:
                inflight.append((pool.submit(_sf_label_pgn_batch, pending_games), pending_first_idx))
                pending_games = []
                if len(inflight) >= max_inflight:
                    _drain_one()
        if pending_games and already + added < quota:
            inflight.append((pool.submit(_sf_label_pgn_batch, pending_games), pending_first_idx))
        while inflight and already + added < quota:
            _drain_one()
        for fut, _ in inflight:
            fut.cancel()
    finally:
        _stop_stream(proc)
        writer.close(provenance=dict(source='lichess_games', url=pgn_source, min_elo=min_elo, stockfish=bool(engine_str), sf_nodes=sf_nodes))
        # close() flushed every buffer, so all drained batches are durable. Resume at the
        # oldest batch that was not (fully) drained; positions already saved dedup harmlessly.
        if draining_idx is not None:
            nxt = draining_idx
        elif inflight:
            nxt = inflight[0][1]
        elif pending_games:
            nxt = pending_first_idx
        else:
            nxt = int(stats['games'])
        write_games_cursor(src_dir, pgn_source, nxt)
        _close_sf_pool(pool)
    stats['added'] = added
    return dict(stats)


def collect_lichess_puzzles(
    out_dir: Path,
    registry: GlobalKeyRegistry,
    quota: int,
    puzzle_source: str | None = None,
    stockfish_path: Path | None = None,
    sf_workers: int = 12,
    sf_nodes: int = 50_000,
    sf_multipv: int = 4,
    min_rating: int = 1800,
    keep_raw_dir: Path | None = None,
) -> dict:
    """Stream Lichess puzzles CSV.ZST and sample balanced pre/post-tactic positions."""
    src_dir = out_dir / 'lichess_puzzles'
    existing = registry.existing_counts.get('lichess_puzzles', {'train': 0, 'val': 0, 'test': 0})
    already = sum(existing.values())
    stats = Counter(existing)
    stats['existing'] = already
    if already >= quota:
        return dict(stats)

    url = puzzle_source or LICHESS_PUZZLE_URL
    keep_path = (keep_raw_dir / 'lichess_db_puzzle.csv.zst') if (keep_raw_dir and not Path(url).exists()) else None
    proc, stream = _open_zst_stream(url, keep_path)
    text_stream = io.TextIOWrapper(stream, encoding='utf-8', errors='replace')
    writer = ShardWriter(src_dir)
    added = 0
    engine_str = str(stockfish_path) if (stockfish_path and stockfish_path.exists()) else ''

    try:
        pool = cf.ProcessPoolExecutor(
            max_workers=max(1, sf_workers),
            mp_context=mp.get_context('spawn'),
            initializer=_init_sf_worker,
            initargs=(engine_str, sf_nodes, sf_multipv),
        )
        inflight: list[cf.Future] = []
        max_inflight = max(2, sf_workers * 2)
        pending_items: list[tuple[str, str | None]] = []
        batch_size = 64

        def _drain_one():
            nonlocal added
            rows, st = inflight.pop(0).result()
            for k, v in st.items():
                stats[k] += v
            for key_bytes, row in rows:
                if already + added >= quota:
                    break
                if not registry.try_add(key_bytes):
                    stats['deduped'] += 1
                    continue
                split = split_for_key(key_bytes)
                writer.add(split, row)
                stats[split] += 1
                added += 1
                if added % 25_000 == 0:
                    print(
                        f'  [lichess_puzzles] {already + added:,}/{quota:,} '
                        f'(scanned={stats["scanned"]:,}, deduped={stats["deduped"]:,})',
                        flush=True,
                    )

        reader = csv.reader(text_stream)
        for row_csv in reader:
            if already + added >= quota:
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
                # Position after blunder (solver's winning tactic)
                board.push_uci(uci_moves[0])
                if position_key(board) in registry.seen:
                    stats['deduped'] += 1
                else:
                    pending_items.append((board.fen(), uci_moves[1]))
                # Also include defender's reply position (balancing side-to-move losing/defensive cases!)
                if len(uci_moves) >= 3:
                    board.push_uci(uci_moves[1])
                    if position_key(board) in registry.seen:
                        stats['deduped'] += 1
                    else:
                        pending_items.append((board.fen(), uci_moves[2]))
            except Exception:
                continue
            if len(pending_items) >= batch_size:
                inflight.append(pool.submit(_sf_label_batch, pending_items))
                pending_items = []
                if len(inflight) >= max_inflight:
                    _drain_one()
        if pending_items and already + added < quota:
            inflight.append(pool.submit(_sf_label_batch, pending_items))
        while inflight and already + added < quota:
            _drain_one()
        for fut in inflight:
            fut.cancel()
    finally:
        _stop_stream(proc)
        writer.close(provenance=dict(source='lichess_puzzles', url=url, min_rating=min_rating, stockfish=bool(engine_str), sf_nodes=sf_nodes))
        _close_sf_pool(pool)
    stats['added'] = added
    return dict(stats)


def collect_chessbench(
    out_dir: Path,
    registry: GlobalKeyRegistry,
    quota: int,
    start_shard: int = 3,
    keep_raw_dir: Path | None = None,
) -> dict:
    """Optional opt-in: download/parse Google DeepMind ChessBench action-value Bag shards."""
    import struct
    src_dir = out_dir / 'chessbench'
    existing = registry.existing_counts.get('chessbench', {'train': 0, 'val': 0, 'test': 0})
    already = sum(existing.values())
    stats = Counter(existing)
    stats['existing'] = already
    if already >= quota:
        return dict(stats)

    def _read_varint(buf: bytes, pos: int):
        val = shift = 0
        while True:
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, pos
            shift += 7

    writer = ShardWriter(src_dir)
    added = 0
    work_bag_dir = keep_raw_dir or (out_dir / '_tmp_bags')
    work_bag_dir.mkdir(parents=True, exist_ok=True)
    shard_idx = start_shard

    try:
        while already + added < quota and shard_idx < 2148:
            ident = f'{shard_idx:05d}'
            url = f'https://storage.googleapis.com/searchless_chess/data/train/action_value-{ident}-of-02148_data.bag'
            bag_path = work_bag_dir / f'action_value-{ident}.bag'
            _download_file(url, bag_path)
            data = bag_path.read_bytes()
            if keep_raw_dir is None:
                bag_path.unlink(missing_ok=True)
            index_off = struct.unpack_from('<Q', data, len(data) - 8)[0]
            n_rec = (len(data) - index_off) // 8
            offset = 0
            for i in range(n_rec):
                if already + added >= quota:
                    break
                end = struct.unpack_from('<Q', data, index_off + i * 8)[0]
                rec = data[offset:end]
                offset = end
                stats['scanned'] += 1
                try:
                    fl, pos = _read_varint(rec, 0)
                    fen = rec[pos:pos + fl].decode('ascii')
                    pos += fl
                    ml, pos = _read_varint(rec, pos)
                    move_uci = rec[pos:pos + ml].decode('ascii')
                    pos += ml
                    prob = struct.unpack_from('>d', rec, pos)[0]
                    board = chess.Board(fen)
                    if board.occupied.bit_count() < 8 or board.halfmove_clock >= 80 or not board.is_valid():
                        continue
                    row, legal = empty_record(board)
                    slot = legal.index(board.parse_uci(move_uci))
                    if prob <= 1e-8:
                        q = -1.0
                    elif prob >= 1.0 - 1e-8:
                        q = 1.0
                    else:
                        cp = int(round(math.log(prob / (1.0 - prob)) / 0.00368208))
                        w = chess.engine.Cp(cp).wdl(model='sf16', ply=32)
                        q = (w.wins - w.losses) / 1000.0
                    row['q'][slot] = q
                    row['qmask'][slot] = True
                    row['value_weight'] = 0.0
                except Exception:
                    stats['rejected'] += 1
                    continue
                key_bytes = row['key'].tobytes()
                if not registry.try_add(key_bytes):
                    stats['deduped'] += 1
                    continue
                split = split_for_key(key_bytes)
                writer.add(split, row)
                stats[split] += 1
                added += 1
            shard_idx += 1
    finally:
        if keep_raw_dir is None and work_bag_dir.exists():
            shutil.rmtree(work_bag_dir, ignore_errors=True)
        writer.close(provenance=dict(source='chessbench', start_shard=start_shard))
    stats['added'] = added
    return dict(stats)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, type=Path, help='Output dataset root directory')
    p.add_argument('--preset', choices=sorted(PRESETS), default='standard')
    p.add_argument('--sources', default='syzygy_local,lichess_eval,lichess_games,lichess_puzzles,lc0',
                   help='Comma-separated priority list of sources')
    p.add_argument('--quota-syzygy', type=int)
    p.add_argument('--quota-lichess-eval', type=int)
    p.add_argument('--quota-lc0', type=int)
    p.add_argument('--quota-lichess-games', type=int)
    p.add_argument('--quota-lichess-puzzles', type=int)
    p.add_argument('--quota-chessbench', type=int)

    p.add_argument('--syzygy-dir', type=Path, default=ROOT / 'data/syzygy-3-5')
    p.add_argument('--lichess-eval-file', help='Optional local lichess_db_eval.jsonl.zst')
    p.add_argument('--lichess-eval-min-depth', type=int, default=20)
    p.add_argument('--lichess-eval-min-knodes', type=int, default=500)
    p.add_argument('--lichess-eval-skip', type=int, default=0,
                   help='Skip first N lines of Lichess Eval DB (useful to bypass previously used rows)')
    p.add_argument('--lc0-dir', type=Path, help='Optional local dir of Lc0 .tar archives')
    p.add_argument('--lc0-min-visits', type=int, default=100)
    p.add_argument('--pgn-file', help='Optional local .pgn.zst file or URL')
    p.add_argument('--lichess-games-month', metavar='YYYY-MM',
                   help='Stream this monthly standard-rated dump (prefix only; stops at quota). '
                        'Ignored when --pgn-file is given. Resumes from a committed cursor.')
    p.add_argument('--lichess-games-skip', type=int, default=0,
                   help='Skip first N PGN games in Lichess games stream without running Stockfish')
    p.add_argument('--puzzle-file', help='Optional local lichess_db_puzzle.csv.zst')
    p.add_argument('--chessbench-start-shard', type=int, default=3)

    p.add_argument('--stockfish', type=Path,
                   default=ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2')
    p.add_argument('--no-stockfish', action='store_true',
                   help='Skip local Stockfish labeling on PGN games & puzzles (policy-only)')
    p.add_argument('--sf-workers', type=int, default=max(4, min(16, (os.cpu_count() or 8) // 2)))
    p.add_argument('--sf-nodes', type=int, default=50_000)
    p.add_argument('--sf-multipv', type=int, default=4)
    p.add_argument('--workers', type=int, default=max(2, min(12, (os.cpu_count() or 8) // 2)))
    p.add_argument('--exclude-keys', nargs='*', type=Path, default=[],
                   help='Optional .npy or raw 16-byte .bin files of canonical keys to exclude')
    p.add_argument('--index-cache', type=Path, default=None,
                   help='Persistent sorted dedup index (compact, ~16 B/key). Later runs only read shards '
                        'added since the last run instead of rebuilding from every shard.')
    p.add_argument('--keep-raw', action='store_true',
                   help='Keep downloaded raw .zst/.tar archives under <out>/_downloads for caching')
    p.add_argument('--require-quota', action='store_true', help='Fail unless each selected source reaches its quota')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_dir = (out_dir / '_downloads') if args.keep_raw else None
    quotas = dict(PRESETS[args.preset])
    overrides = {
        'syzygy_local': args.quota_syzygy,
        'lichess_eval': args.quota_lichess_eval,
        'lc0': args.quota_lc0,
        'lichess_games': args.quota_lichess_games,
        'lichess_puzzles': args.quota_lichess_puzzles,
        'chessbench': args.quota_chessbench,
    }
    for k, v in overrides.items():
        if v is not None:
            quotas[k] = v

    sources = [s.strip() for s in args.sources.split(',') if s.strip()]
    print(f'Initializing global key deduplicator under {out_dir}...', flush=True)
    t0 = time.perf_counter()
    if args.index_cache is not None:
        from scripts.convert_kovax import CompactKeyRegistry  # lazy: convert_kovax imports this module
        registry = CompactKeyRegistry(out_dir, args.exclude_keys, index_cache=args.index_cache)
    else:
        registry = GlobalKeyRegistry(out_dir, args.exclude_keys)
    print(
        f'Registry ready in {time.perf_counter() - t0:.1f}s: '
        f'seeded_exclusions={registry.seeded_exclusions:,}, resumed_keys={registry.resumed_keys:,}',
        flush=True,
    )

    sf_path = None if args.no_stockfish else args.stockfish
    if sf_path is not None and not sf_path.exists():
        print(f'Warning: Stockfish binary not found at {sf_path}; PGN/puzzles will run policy-only.', flush=True)
        sf_path = None

    reports = {}
    for src in sources:
        q = quotas.get(src, 0)
        if q <= 0:
            continue
        print(f'\n=== Collecting source={src} (target={q:,}) ===', flush=True)
        st = time.perf_counter()
        if src == 'syzygy_local':
            rep = collect_syzygy_local(out_dir, registry, q, args.syzygy_dir, args.seed)
        elif src == 'lichess_eval':
            rep = collect_lichess_eval(
                out_dir, registry, q, args.lichess_eval_file,
                args.lichess_eval_min_depth, args.lichess_eval_min_knodes,
                args.lichess_eval_skip, args.workers, keep_dir,
            )
        elif src == 'lc0':
            rep = collect_lc0(out_dir, registry, q, args.lc0_dir, args.lc0_min_visits, args.workers, keep_dir)
        elif src == 'lichess_games':
            rep = collect_lichess_games(
                out_dir, registry, q,
                args.pgn_file or (lichess_games_month_url(args.lichess_games_month) if args.lichess_games_month else None),
                sf_path,
                args.sf_workers, args.sf_nodes, args.sf_multipv, 2200, keep_dir, args.seed,
                skip_games=args.lichess_games_skip,
            )
        elif src == 'lichess_puzzles':
            rep = collect_lichess_puzzles(
                out_dir, registry, q, args.puzzle_file, sf_path,
                args.sf_workers, args.sf_nodes, args.sf_multipv, 1800, keep_dir,
            )
        elif src == 'chessbench':
            rep = collect_chessbench(out_dir, registry, q, args.chessbench_start_shard, keep_dir)
        else:
            raise ValueError(f'Unknown source: {src}')
        rep['elapsed_seconds'] = round(time.perf_counter() - st, 2)
        reports[src] = rep
        print(f'  Done {src}: {json.dumps(rep)}', flush=True)
        checked = sum(rep.get(split, 0) for split in ('train', 'val', 'test'))
        if args.require_quota and checked < q:
            raise RuntimeError(f'{src} supplied {checked:,}/{q:,} rows, refusing to publish a partial job')

    active_weights = {s: DEFAULT_WEIGHTS[s] for s in reports if reports[s].get('train', 0) > 0}
    w_sum = sum(active_weights.values()) or 1.0
    norm_weights = {s: round(w / w_sum, 4) for s, w in active_weights.items()}
    summary = dict(
        schema=2,
        created_at=time.time(),
        preset=args.preset,
        total_unique_keys=len(registry.seen),
        recommended_mixture=norm_weights,
        recommended_max_epochs={s: DEFAULT_MAX_EPOCHS[s] for s in reports},
        sources=reports,
    )
    (out_dir / 'manifest.json').write_text(json.dumps(summary, indent=2))
    (out_dir / 'dedup-report.json').write_text(json.dumps(dict(
        total_unique_keys=len(registry.seen),
        total_deduped_across_sources=sum(r.get('deduped', 0) for r in reports.values()),
        per_source=reports,
    ), indent=2))
    print(f'\nAll done! Wrote {out_dir / "manifest.json"} (total unique keys: {len(registry.seen):,})', flush=True)


if __name__ == '__main__':
    main()
