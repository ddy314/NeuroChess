#!/usr/bin/env python3
"""Build and audit the 1,000-position Stockfish MultiPV=5 Iron Gate benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures as cf
import json
import multiprocessing as mp
import multiprocessing.util as mp_util
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Iterator, Sequence

import chess
import chess.engine
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.records import DTYPE, empty_record, read_npy_header
from neurochess.encoding import position_key
from neurochess.targets import assign_targets, score_targets
from scripts.prepare_local_data import LICHESS_EVAL_URL, _open_zst_stream, _stop_stream

DEFAULT_STOCKFISH = ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2'
DEFAULT_CALIBRATION = ROOT / 'neurochess/calibration.fen'

DEFAULT_BUCKETS: dict[str, int] = {
    'middlegame': 300,
    'endgame_6_14': 350,
    'tactical': 250,
    'post_opening': 100,
}

_SF_ENGINE = None
_SF_NODES = 150_000
_SF_DEPTH = 0
_SF_MULTIPV = 5

KEY_DTYPE = np.dtype([('hi', '>u8'), ('lo', '>u8')])


def unique_sorted_keys(arr: np.ndarray) -> np.ndarray:
    """Sort and deduplicate a 1D ``KEY_DTYPE`` array via native uint64 C sorts."""
    n = len(arr)
    if n <= 1:
        return np.ascontiguousarray(arr if arr.dtype == KEY_DTYPE else arr.astype(KEY_DTYPE))
    hi = np.asarray(arr['hi'], dtype=np.uint64)
    lo = np.asarray(arr['lo'], dtype=np.uint64)

    if bool(np.all((hi[:-1] < hi[1:]) | ((hi[:-1] == hi[1:]) & (lo[:-1] < lo[1:])))):
        return np.ascontiguousarray(arr if arr.dtype == KEY_DTYPE else arr.astype(KEY_DTYPE))

    order = np.argsort(hi, kind='quicksort')
    hi_s = hi[order]
    lo_s = lo[order]
    del order
    ties = np.flatnonzero(hi_s[:-1] == hi_s[1:])
    if len(ties) > 0:
        starts = ties[np.concatenate(([True], ties[1:] != (ties[:-1] + 1)))]
        for s in starts.tolist():
            e = s + 2
            val = hi_s[s]
            while e < n and hi_s[e] == val:
                e += 1
            lo_s[s:e] = np.sort(lo_s[s:e], kind='quicksort')

    keep = np.ones(n, dtype=bool)
    keep[1:] = (hi_s[1:] != hi_s[:-1]) | (lo_s[1:] != lo_s[:-1])
    hi_u = hi_s[keep]
    lo_u = lo_s[keep]
    out = np.empty(len(hi_u), dtype=KEY_DTYPE)
    out['hi'] = hi_u
    out['lo'] = lo_u
    return out


def _iter_npy_shards(root: Path) -> Iterator[Path]:
    """Yield sorted ``*.npy`` paths under *root*, following symlinks without cycles."""
    root = Path(root)
    if not root.exists():
        for index in sorted((root.parent / 'archives').glob('*.index.json')):
            metadata = json.loads(index.read_text(encoding='utf-8'))
            if root.name == metadata.get('dataset') or root.name in metadata.get('datasets', {}):
                archive = index.with_name(metadata['archive']['filename'])
                if archive.is_file():
                    raise FileNotFoundError(
                        f'Dataset {root} is archived at {archive}. Restore it to {root.parent} before scanning keys.'
                    )
        return
    seen_dirs: set[tuple[int, int]] = set()
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        try:
            st = os.stat(dirpath)
            did = (st.st_dev, st.st_ino)
            if did in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(did)
        except OSError:
            dirnames[:] = []
            continue
        dirnames.sort()
        for fname in sorted(filenames):
            if fname.endswith('.npy') and not fname.endswith('.tmp.npy'):
                found.append(Path(dirpath) / fname)
    yield from sorted(found)


def _extract_npy_key_array(path: Path, *, require_dataset_dtype: bool = False) -> np.ndarray | None:
    """Load canonical 16-byte keys from one ``.npy`` file as a contiguous ``KEY_DTYPE`` array."""
    arr = np.load(path, mmap_mode='r', allow_pickle=False)
    try:
        if require_dataset_dtype and arr.dtype != DTYPE:
            return None
        raw = arr['key'] if (arr.dtype.names and 'key' in arr.dtype.names) else arr
        if raw.nbytes == 0:
            return np.empty(0, dtype=KEY_DTYPE)
        if raw.nbytes % 16 != 0:
            raise ValueError(f'Exclusion key file {path} length ({raw.nbytes}) is not a multiple of 16')
        owned = np.array(raw, copy=True, order='C')
        return owned.view(KEY_DTYPE).reshape(-1)
    finally:
        mm = getattr(arr, '_mmap', None)
        if mm is not None:
            mm.close()


def collect_exclusion_keys_array(
    exclude_keys: Sequence[Path] = (),
    exclude_dirs: Sequence[Path] = (),
    calibration_fen: Path | None = DEFAULT_CALIBRATION,
    compact_threshold: int = 5_000_000,
) -> np.ndarray:
    """Load canonical 16-byte keys as a sorted, unique ``KEY_DTYPE`` array (~16 B/key)."""
    chunks: list[np.ndarray] = []
    pending = 0

    def _compact(force: bool = False):
        nonlocal pending
        if not chunks:
            return
        if not force and pending < compact_threshold:
            return
        merged = np.concatenate(chunks, dtype=KEY_DTYPE) if len(chunks) > 1 else chunks[0]
        chunks[:] = [unique_sorted_keys(merged)]
        pending = 0

    for p in exclude_keys:
        p = Path(p)
        if not p.exists():
            continue
        if p.suffix == '.npy':
            k_arr = _extract_npy_key_array(p, require_dataset_dtype=False)
            if k_arr is not None and len(k_arr):
                chunks.append(k_arr)
                pending += len(k_arr)
                _compact()
        else:
            sz = p.stat().st_size
            if sz % 16 != 0:
                raise ValueError(f'Exclusion key file {p} length ({sz}) is not a multiple of 16')
            if sz:
                k_arr = np.fromfile(p, dtype=KEY_DTYPE)
                chunks.append(k_arr)
                pending += len(k_arr)
                _compact()

    for d in exclude_dirs:
        for shard in _iter_npy_shards(Path(d)):
            k_arr = _extract_npy_key_array(shard, require_dataset_dtype=True)
            if k_arr is not None and len(k_arr):
                chunks.append(k_arr)
                pending += len(k_arr)
                _compact()

    if calibration_fen is not None and Path(calibration_fen).exists():
        cal_keys: list[bytes] = []
        for line in Path(calibration_fen).read_text(encoding='utf-8').splitlines():
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            try:
                cal_keys.append(position_key(chess.Board(s)))
            except ValueError:
                continue
        if cal_keys:
            k_arr = np.frombuffer(b''.join(cal_keys), dtype=KEY_DTYPE).copy()
            chunks.append(k_arr)
            pending += len(k_arr)

    if not chunks:
        return np.empty(0, dtype=KEY_DTYPE)
    _compact(force=True)
    return chunks[0]


def collect_exclusion_keys(
    exclude_keys: Sequence[Path] = (),
    exclude_dirs: Sequence[Path] = (),
    calibration_fen: Path | None = DEFAULT_CALIBRATION,
) -> set[bytes]:
    """Load canonical 16-byte keys from ``.bin``/``.npy`` files, shard dirs, and calibration FENs."""
    seen: set[bytes] = set()
    for p in exclude_keys:
        p = Path(p)
        if not p.exists():
            continue
        if p.suffix == '.npy':
            arr = np.load(p, mmap_mode='r', allow_pickle=False)
            try:
                raw = arr['key'].tobytes() if (arr.dtype.names and 'key' in arr.dtype.names) else arr.tobytes()
            finally:
                mm = getattr(arr, '_mmap', None)
                if mm is not None:
                    mm.close()
        else:
            raw = p.read_bytes()
        if len(raw) % 16 != 0:
            raise ValueError(f'Exclusion key file {p} length ({len(raw)}) is not a multiple of 16')
        mv = memoryview(raw)
        for off in range(0, len(raw), 16):
            seen.add(bytes(mv[off:off + 16]))

    for d in exclude_dirs:
        for shard in _iter_npy_shards(Path(d)):
            arr = np.load(shard, mmap_mode='r', allow_pickle=False)
            try:
                if arr.dtype != DTYPE:
                    continue
                raw = arr['key'].tobytes()
                mv = memoryview(raw)
                for off in range(0, len(raw), 16):
                    seen.add(bytes(mv[off:off + 16]))
            finally:
                mm = getattr(arr, '_mmap', None)
                if mm is not None:
                    mm.close()

    if calibration_fen is not None and Path(calibration_fen).exists():
        for line in Path(calibration_fen).read_text(encoding='utf-8').splitlines():
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            try:
                seen.add(position_key(chess.Board(s)))
            except ValueError:
                continue
    return seen


def verify_zero_overlap(gate_keys_path: Path, dataset_dirs: Sequence[Path]) -> dict:
    """Audit all ``.npy`` shards under ``dataset_dirs`` (following symlinks) for canonical overlap."""
    gate_keys = collect_exclusion_keys(exclude_keys=[gate_keys_path], calibration_fen=None)
    if not gate_keys:
        raise ValueError(f'No keys found in {gate_keys_path}')
    total_rows = 0
    total_overlaps = 0
    per_source: dict[str, dict[str, int]] = {}

    for d in dataset_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for shard in _iter_npy_shards(d):
            shape, dtype = read_npy_header(shard)
            if dtype != DTYPE:
                continue
            rel = str(shard.relative_to(d).parent)
            src_name = f'{d.name}/{rel}' if rel != '.' else d.name
            rec = per_source.setdefault(src_name, {'rows': 0, 'overlaps': 0})
            arr = np.load(shard, mmap_mode='r', allow_pickle=False)
            try:
                rec['rows'] += len(arr)
                total_rows += len(arr)
                raw = arr['key'].tobytes()
                mv = memoryview(raw)
                for off in range(0, len(raw), 16):
                    if bytes(mv[off:off + 16]) in gate_keys:
                        rec['overlaps'] += 1
                        total_overlaps += 1
            finally:
                mm = getattr(arr, '_mmap', None)
                if mm is not None:
                    mm.close()

    return dict(
        gate_keys=len(gate_keys),
        total_rows=total_rows,
        overlaps=total_overlaps,
        per_source=per_source,
    )


def classify_bucket(
    piece_count: int,
    legal_count: int,
    pv0_q: float,
    top1_gap: float,
    is_mate: bool,
    remaining: dict[str, int],
    tactical_pos_count: int,
    tactical_neg_count: int,
    tactical_quota: int,
) -> str | None:
    """Assign a Stockfish-labeled position to one of the four Iron Gate buckets."""
    if remaining.get('tactical', 0) > 0 and piece_count >= 6 and legal_count >= 4:
        if is_mate or top1_gap >= 0.25:
            max_pol = max(1, int(round(0.65 * tactical_quota)))
            if pv0_q >= 0.0 and tactical_pos_count < max_pol:
                return 'tactical'
            if pv0_q < 0.0 and tactical_neg_count < max_pol:
                return 'tactical'
            if tactical_pos_count + tactical_neg_count >= int(0.8 * tactical_quota):
                return 'tactical'

    if remaining.get('endgame_6_14', 0) > 0 and 6 <= piece_count <= 14 and legal_count >= 3:
        return 'endgame_6_14'
    if (
        remaining.get('post_opening', 0) > 0
        and 27 <= piece_count <= 32
        and legal_count >= 10
        and abs(pv0_q) <= 0.35
        and top1_gap < 0.25
        and not is_mate
    ):
        return 'post_opening'
    if (
        remaining.get('middlegame', 0) > 0
        and 15 <= piece_count <= 26
        and legal_count >= 5
        and top1_gap < 0.25
        and not is_mate
    ):
        return 'middlegame'
    return None


def _could_fill_any_bucket(board: chess.Board, remaining: dict[str, int]) -> bool:
    pieces = board.occupied.bit_count()
    if pieces < 6 or board.is_game_over(claim_draw=False):
        return False
    n_legal = board.legal_moves.count()
    if n_legal < 3:
        return False
    if remaining.get('tactical', 0) > 0 and n_legal >= 4:
        return True
    if remaining.get('endgame_6_14', 0) > 0 and 6 <= pieces <= 14:
        return True
    if remaining.get('post_opening', 0) > 0 and 27 <= pieces <= 32 and n_legal >= 10:
        return True
    if remaining.get('middlegame', 0) > 0 and 15 <= pieces <= 26 and n_legal >= 5:
        return True
    return False


def _shutdown_sf():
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


def _init_sf_worker(engine_path: str, nodes: int, depth: int, multipv: int):
    global _SF_ENGINE, _SF_NODES, _SF_DEPTH, _SF_MULTIPV
    _SF_NODES = int(nodes)
    _SF_DEPTH = int(depth)
    _SF_MULTIPV = int(multipv)
    _SF_ENGINE = chess.engine.SimpleEngine.popen_uci(engine_path)
    _SF_ENGINE.configure({'Threads': 1, 'Hash': 64})
    mp_util.Finalize(None, _shutdown_sf, exitpriority=16)


def _sf_label_fens(fens: list[str]) -> list[dict]:
    assert _SF_ENGINE is not None
    limit = (
        chess.engine.Limit(depth=_SF_DEPTH, nodes=_SF_NODES)
        if _SF_DEPTH > 0 and _SF_NODES > 0
        else (chess.engine.Limit(depth=_SF_DEPTH) if _SF_DEPTH > 0 else chess.engine.Limit(nodes=_SF_NODES))
    )
    results: list[dict] = []
    for fen in fens:
        try:
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over(claim_draw=False):
                continue
            row, legal = empty_record(board)
            if len(legal) < 3:
                continue
            k_req = min(_SF_MULTIPV, len(legal))
            infos = _SF_ENGINE.analyse(board, limit, multipv=k_req)
            if not isinstance(infos, list):
                infos = [infos]
            entries = []
            seen_uci: set[str] = set()
            for info in infos:
                pv = info.get('pv')
                sc = info.get('score')
                if not pv or sc is None:
                    continue
                uci = pv[0].uci()
                if uci in seen_uci:
                    continue
                seen_uci.add(uci)
                white_sc = sc.white()
                entry: dict = {'line': uci}
                if white_sc.is_mate():
                    entry['mate'] = int(white_sc.mate())
                else:
                    entry['cp'] = int(white_sc.score())
                rank, q_val, wdl = score_targets(entry, board.turn)
                slot = legal.index(board.parse_uci(uci))
                rec = dict(
                    uci=uci,
                    move_id=int(row['moves'][slot]),
                    cp=entry.get('cp'),
                    mate=entry.get('mate'),
                    q=float(q_val),
                    wdl=[float(x) for x in wdl],
                )
                entries.append((rank, q_val, entry, rec))
            entries.sort(key=lambda item: item[0], reverse=True)
            pvs = [item[2] for item in entries]
            pv_records = [item[3] for item in entries]
            qs = [item[1] for item in entries]
            if len(pvs) < min(3, len(legal)):
                continue
            assign_targets(row, board, legal, pvs)
            top1_gap = (qs[0] - qs[1]) if len(qs) >= 2 else 0.0
            results.append(dict(
                fen=board.fen(),
                key=row['key'].tobytes(),
                piece_count=board.occupied.bit_count(),
                legal_count=len(legal),
                pv0_q=float(qs[0]),
                top1_gap=float(top1_gap),
                is_mate=('mate' in pvs[0]),
                pvs=pv_records,
                row=row,
            ))
        except Exception:
            continue
    return results


def _iter_candidate_fens(
    fen_files: Sequence[Path] = (),
    lichess_eval: str | None = None,
    lichess_eval_skip: int = 20_000_000,
    pgn_file: Path | None = None,
    seed: int = 20261210,
) -> Iterator[str]:
    rng = random.Random(seed)
    for fp in fen_files:
        fp = Path(fp)
        if not fp.exists():
            raise FileNotFoundError(f'FEN file not found: {fp}')
        lines = [ln.strip() for ln in fp.read_text(encoding='utf-8').splitlines() if ln.strip() and not ln.startswith('#')]
        rng.shuffle(lines)
        for ln in lines:
            yield ln

    if lichess_eval:
        is_url = lichess_eval.startswith(('http://', 'https://'))
        if not is_url and not Path(lichess_eval).exists():
            raise FileNotFoundError(f'Lichess eval file not found: {lichess_eval}')
        proc, stream = _open_zst_stream(lichess_eval)
        assert stream is not None
        try:
            skipped = 0
            for raw in stream:
                if skipped < lichess_eval_skip:
                    skipped += 1
                    continue
                try:
                    obj = json.loads(raw)
                    fen = obj.get('fen')
                    if isinstance(fen, str) and len(fen.split()) == 4:
                        yield fen + ' 0 1'
                except Exception:
                    continue
        finally:
            _stop_stream(proc)

    if pgn_file is not None and Path(pgn_file).exists():
        pgn_path = Path(pgn_file)
        if pgn_path.suffix == '.zst':
            proc = subprocess.Popen(['zstd', '-dc', str(pgn_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace')
            stream = proc.stdout
        else:
            proc = None
            stream = pgn_path.open('r', encoding='utf-8', errors='replace')
        try:
            while True:
                game = chess.pgn.read_game(stream)
                if game is None:
                    break
                moves = list(game.mainline_moves())
                if len(moves) < 24:
                    continue
                picks = sorted(rng.sample(range(12, len(moves) - 2), min(4, max(1, (len(moves) - 14) // 10))))
                b = game.board()
                pick_set = set(picks)
                for ply, mv in enumerate(moves):
                    if ply in pick_set:
                        yield b.fen()
                    b.push(mv)
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3)
            elif stream is not None:
                stream.close()


def build_iron_gate(
    out_dir: Path,
    *,
    fen_files: Sequence[Path] = (),
    lichess_eval: str | None = None,
    lichess_eval_skip: int = 20_000_000,
    pgn_file: Path | None = None,
    stockfish: Path = DEFAULT_STOCKFISH,
    sf_workers: int = 12,
    sf_nodes: int = 150_000,
    sf_depth: int = 0,
    sf_multipv: int = 5,
    buckets: dict[str, int] | None = None,
    exclude_keys: Sequence[Path] = (),
    exclude_dirs: Sequence[Path] = (),
    calibration_fen: Path | None = DEFAULT_CALIBRATION,
    seed: int = 20261210,
) -> dict:
    """Build and write a zero-overlap Stockfish MultiPV=5 Iron Gate benchmark."""
    if not stockfish.exists():
        raise FileNotFoundError(f'Stockfish binary not found: {stockfish}')

    targets = dict(DEFAULT_BUCKETS if buckets is None else buckets)
    remaining = {k: int(v) for k, v in targets.items() if v > 0}
    total_target = sum(remaining.values())
    if total_target <= 0:
        raise ValueError('Total Iron Gate target size must be positive')

    seen = collect_exclusion_keys(exclude_keys=exclude_keys, exclude_dirs=exclude_dirs, calibration_fen=calibration_fen)
    print(f'[iron_gate] Loaded {len(seen):,} exclusion keys', flush=True)

    accepted_rows: list[np.ndarray] = []
    accepted_meta: list[dict] = []
    accepted_keys: list[bytes] = []
    counts = Counter()
    tactical_pos = 0
    tactical_neg = 0

    if not fen_files and not lichess_eval and pgn_file is None:
        lichess_eval = LICHESS_EVAL_URL

    cand_iter = _iter_candidate_fens(
        fen_files=fen_files,
        lichess_eval=lichess_eval,
        lichess_eval_skip=lichess_eval_skip,
        pgn_file=pgn_file,
        seed=seed,
    )

    batch_size = 32
    pending: list[str] = []
    max_inflight = max(2, sf_workers * 2)

    with cf.ProcessPoolExecutor(
        max_workers=max(1, sf_workers),
        mp_context=mp.get_context('spawn'),
        initializer=_init_sf_worker,
        initargs=(str(stockfish), sf_nodes, sf_depth, sf_multipv),
    ) as pool:
        inflight: list[cf.Future] = []

        def _drain_one():
            nonlocal tactical_pos, tactical_neg
            items = inflight.pop(0).result()
            for item in items:
                if sum(remaining.values()) <= 0:
                    break
                k = item['key']
                if k in seen:
                    continue
                bucket = classify_bucket(
                    item['piece_count'],
                    item['legal_count'],
                    item['pv0_q'],
                    item['top1_gap'],
                    item['is_mate'],
                    remaining,
                    tactical_pos,
                    tactical_neg,
                    targets.get('tactical', 0),
                )
                if bucket is None or remaining.get(bucket, 0) <= 0:
                    continue
                seen.add(k)
                remaining[bucket] -= 1
                counts[bucket] += 1
                if bucket == 'tactical':
                    if item['pv0_q'] >= 0.0:
                        tactical_pos += 1
                    else:
                        tactical_neg += 1
                idx = len(accepted_rows)
                accepted_rows.append(item['row'])
                accepted_keys.append(k)
                accepted_meta.append(dict(
                    index=idx,
                    fen=item['fen'],
                    bucket=bucket,
                    piece_count=item['piece_count'],
                    legal_count=item['legal_count'],
                    key_hex=k.hex(),
                    pv0_q=item['pv0_q'],
                    top1_gap=item['top1_gap'],
                    pvs=item['pvs'],
                ))
                if len(accepted_rows) % 50 == 0 or len(accepted_rows) == total_target:
                    print(
                        f'[iron_gate] {len(accepted_rows)}/{total_target} | counts={dict(counts)}',
                        flush=True,
                    )

        for fen in cand_iter:
            if sum(remaining.values()) <= 0:
                break
            try:
                board = chess.Board(fen)
            except ValueError:
                continue
            if not board.is_valid() or not _could_fill_any_bucket(board, remaining):
                continue
            k = position_key(board)
            if k in seen:
                continue
            pending.append(board.fen())
            if len(pending) >= batch_size:
                inflight.append(pool.submit(_sf_label_fens, pending))
                pending = []
                if len(inflight) >= max_inflight:
                    _drain_one()
        if pending and sum(remaining.values()) > 0:
            inflight.append(pool.submit(_sf_label_fens, pending))
        while inflight and sum(remaining.values()) > 0:
            _drain_one()
        for fut in inflight:
            fut.cancel()

    if len(accepted_rows) < total_target:
        raise RuntimeError(
            f'Only collected {len(accepted_rows)}/{total_target} positions (remaining={remaining}). '
            'Provide additional candidate sources.'
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_arr = np.asarray(accepted_rows, dtype=DTYPE)
    gate_tmp = out_dir / 'gate.tmp.npy'
    np.save(gate_tmp, gate_arr, allow_pickle=False)
    gate_tmp.replace(out_dir / 'gate.npy')

    meta_tmp = out_dir / 'gate_meta.tmp.jsonl'
    with meta_tmp.open('w', encoding='utf-8') as f:
        for rec in accepted_meta:
            f.write(json.dumps(rec) + '\n')
    meta_tmp.replace(out_dir / 'gate_meta.jsonl')

    keys_tmp = out_dir / 'exclude-keys.tmp.bin'
    keys_tmp.write_bytes(b''.join(accepted_keys))
    keys_tmp.replace(out_dir / 'exclude-keys.bin')

    manifest = dict(
        schema=1,
        total=len(accepted_rows),
        targets=targets,
        counts=dict(counts),
        tactical_polarity=dict(pos=tactical_pos, neg=tactical_neg),
        sf_nodes=int(sf_nodes),
        sf_depth=int(sf_depth),
        sf_multipv=int(sf_multipv),
        stockfish=str(stockfish),
        seed=int(seed),
    )
    man_tmp = out_dir / 'manifest.tmp.json'
    man_tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    man_tmp.replace(out_dir / 'manifest.json')
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'data/iron-gate-v4')
    p.add_argument('--fen-files', nargs='*', type=Path, default=[])
    p.add_argument('--lichess-eval', help='Path to local lichess_db_eval.jsonl.zst')
    p.add_argument('--lichess-eval-skip', type=int, default=20_000_000)
    p.add_argument('--pgn-file', type=Path, default=None)
    p.add_argument('--stockfish', type=Path, default=DEFAULT_STOCKFISH)
    p.add_argument('--sf-workers', type=int, default=12)
    p.add_argument('--sf-nodes', type=int, default=150_000)
    p.add_argument('--sf-depth', type=int, default=0)
    p.add_argument('--sf-multipv', type=int, default=5)
    p.add_argument('--middlegame', type=int, default=300)
    p.add_argument('--endgame', type=int, default=350)
    p.add_argument('--tactical', type=int, default=250)
    p.add_argument('--post-opening', type=int, default=100)
    p.add_argument('--exclude-keys', nargs='*', type=Path, default=[ROOT / 'data/fresh-v2-exclude-keys.bin'])
    p.add_argument('--exclude-dirs', nargs='*', type=Path, default=[ROOT / 'data/fresh-v2', ROOT / 'data/fresh-v3-colab'])
    p.add_argument('--calibration-fen', type=Path, default=DEFAULT_CALIBRATION)
    p.add_argument('--seed', type=int, default=20261210)
    p.add_argument('--verify-overlap', action='store_true', help='Only verify zero overlap against existing datasets')
    p.add_argument('--gate-keys', type=Path, default=ROOT / 'data/iron-gate-v4/exclude-keys.bin')
    p.add_argument('--check-dirs', nargs='*', type=Path, default=[ROOT / 'data/fresh-v4'])
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None):
    args = parse_args(argv)
    if args.verify_overlap:
        rep = verify_zero_overlap(args.gate_keys, args.check_dirs)
        print(json.dumps(rep, indent=2), flush=True)
        if rep['overlaps'] > 0:
            raise SystemExit(f'FATAL: found {rep["overlaps"]} overlapping keys with {args.gate_keys}')
        return

    buckets = dict(
        middlegame=args.middlegame,
        endgame_6_14=args.endgame,
        tactical=args.tactical,
        post_opening=args.post_opening,
    )
    manifest = build_iron_gate(
        args.out,
        fen_files=args.fen_files,
        lichess_eval=args.lichess_eval,
        lichess_eval_skip=args.lichess_eval_skip,
        pgn_file=args.pgn_file,
        stockfish=args.stockfish,
        sf_workers=args.sf_workers,
        sf_nodes=args.sf_nodes,
        sf_depth=args.sf_depth,
        sf_multipv=args.sf_multipv,
        buckets=buckets,
        exclude_keys=args.exclude_keys,
        exclude_dirs=args.exclude_dirs,
        calibration_fen=args.calibration_fen,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
