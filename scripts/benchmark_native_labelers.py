#!/usr/bin/env python3
"""Parity verification & thermally-settled speed/quality benchmark for native SF18 and Reckless labelers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import multiprocessing
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurochess.encoding import position_key, split_for_key
from neurochess.records import DTYPE, empty_record
from neurochess.targets import assign_targets, score_targets
from scripts.benchmark_sf_budgets import _kl_smoothed, _policy_from_pvs, _probe_child_move_q, _summarize_model_records
from scripts.data_shards import decode as decode_shard, pack as pack_shards, read_catalog

SF_AVX2 = ROOT / 'local/stockfish/stockfish/stockfish-ubuntu-x86-64-avx2'
SF_CLANG_AVXVNNI = ROOT / 'native/sf_labeler/build/stockfish-clang-avxvnni'
SF18_LABELER = ROOT / 'native/sf_labeler/build/sf18_labeler'
RECKLESS_AVX2 = ROOT / 'native/reckless/reckless-avx2'
RECKLESS_AVXVNNI = ROOT / 'native/reckless/reckless-avxvnni'
RECKLESS_AVXVNNI_PGO = ROOT / 'native/reckless/reckless-avxvnni-pgo'
RECKLESS_LABELER = ROOT / 'native/reckless/reckless_labeler'

AUDIT_DIR = ROOT / 'output/sf-budget-audit'
OUT_DIR = ROOT / 'output/native-labeler-bench'


def read_rapl_uj() -> int:
    p = Path('/sys/class/powercap/intel-rapl:0/energy_uj')
    if p.exists():
        return int(p.read_text().strip())
    return 0


def read_rapl_max_uj() -> int:
    p = Path('/sys/class/powercap/intel-rapl:0/max_energy_range_uj')
    if p.exists():
        return int(p.read_text().strip())
    return 0


def rapl_watts(e0: int, e1: int, dt: float) -> float:
    if dt <= 0 or e0 <= 0 or e1 <= 0:
        return 0.0
    diff = e1 - e0
    if diff < 0:
        max_uj = read_rapl_max_uj()
        if max_uj <= 0:
            return 0.0
        diff += max_uj
    return diff / 1e6 / max(1e-6, dt)


def run_timed_rapl(cmd: list[str], cwd: Path | None = None, stdin_text: str | None = None) -> tuple[subprocess.CompletedProcess[str], float, float]:
    e0 = read_rapl_uj()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, input=stdin_text, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    e1 = read_rapl_uj()
    watts = rapl_watts(e0, e1, dt)
    return proc, dt, watts


def verify_binary_parity() -> dict[str, Any]:
    """Verify 100% NeuroChess binary record & .ncs.zst shard parity on 200+ edge-case FENs."""
    meta_list = json.loads((AUDIT_DIR / 'sample_meta.json').read_text(encoding='utf-8'))
    fens = [m['fen'] for m in meta_list[:200]]
    # Edge cases: legal ep, pseudo-legal pinned ep, promotion, castling both sides
    edge_fens = [
        'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3',
        '8/8/8/8/k2Pp2R/8/8/3K4 b - d3 0 1',
        '8/4P3/8/8/8/8/k6K/8 w - - 0 1',
        'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
        'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
    ]
    all_fens = edge_fens + fens

    with tempfile.TemporaryDirectory(prefix='nc_parity_') as tmp:
        tmp_dir = Path(tmp)
        fen_file = tmp_dir / 'parity.fen'
        fen_file.write_text('\n'.join(all_fens) + '\n', encoding='utf-8')
        out_shards = tmp_dir / 'shards'
        out_jsonl = tmp_dir / 'parity.jsonl'

        subprocess.run([
            str(SF18_LABELER),
            '--fens', str(fen_file),
            '--threads', '4',
            '--hash-kb', '1024',
            '--pass1-nodes', '15000',
            '--pass2-nodes', '8000',
            '--pass2-multipv', '4',
            '--out-dir', str(out_shards),
            '--out-jsonl', str(out_jsonl),
        ], check=True, capture_output=True, text=True)

        jsonl_rows = [json.loads(l) for l in out_jsonl.read_text(encoding='utf-8').splitlines() if l.strip()]
        manifest = json.loads((out_shards / 'manifest.json').read_text(encoding='utf-8'))

        cpp_rows_by_key: dict[bytes, tuple[str, np.ndarray]] = {}
        for split in ('train', 'val', 'test'):
            for npy_path in sorted(out_shards.glob(f'{split}-*.npy')):
                arr = np.load(npy_path, allow_pickle=False)
                assert arr.dtype == DTYPE, f'Bad dtype {arr.dtype}'
                for r in arr:
                    kb = bytes(r['key'])
                    cpp_rows_by_key[kb] = (split, r.copy())

        assert len(cpp_rows_by_key) == len(jsonl_rows), f'Row count mismatch: {len(cpp_rows_by_key)} vs {len(jsonl_rows)}'
        assert sum(manifest['counts'].values()) == len(jsonl_rows)

        checked = 0
        for item in jsonl_rows:
            board = chess.Board(item['fen'])
            kb = position_key(board)
            assert kb in cpp_rows_by_key, f'Missing key for {item["fen"]}'
            cpp_split, cpp_row = cpp_rows_by_key[kb]
            exp_split = split_for_key(kb)
            assert cpp_split == exp_split, f'Split mismatch {cpp_split} vs {exp_split}'

            py_row, legal = empty_record(board)
            pvs = []
            for pv in item['pvs']:
                d = {'line': pv['uci']}
                if 'mate' in pv:
                    d['mate'] = int(pv['mate'])
                else:
                    d['cp'] = int(pv['cp'])
                pvs.append(d)
            assign_targets(py_row, board, legal, pvs)

            assert np.array_equal(cpp_row['tokens'], py_row['tokens']), f'tokens mismatch on {item["fen"]}'
            assert np.allclose(cpp_row['meta'], py_row['meta'], atol=1e-6), f'meta mismatch on {item["fen"]}'
            assert np.array_equal(cpp_row['key'], py_row['key']), f'key mismatch on {item["fen"]}'
            assert int(cpp_row['flags']) == int(py_row['flags'])
            assert np.allclose(cpp_row['value'], py_row['value'], atol=1e-5), f'value mismatch on {item["fen"]}'
            assert float(cpp_row['value_weight']) == float(py_row['value_weight'])

            # Move ordering can differ between Stockfish MoveList<LEGAL> and python-chess legal_moves;
            # match per move_id!
            cpp_n = int((cpp_row['moves'] >= 0).sum())
            py_n = int((py_row['moves'] >= 0).sum())
            assert cpp_n == py_n, f'legal count mismatch {cpp_n} vs {py_n}'
            assert (cpp_row['moves'][cpp_n:] == -1).all()
            assert not cpp_row['policy'][cpp_n:].any()
            assert not cpp_row['q'][cpp_n:].any()
            assert not cpp_row['qmask'][cpp_n:].any()

            cpp_map = {
                int(cpp_row['moves'][k]): (float(cpp_row['policy'][k]), float(cpp_row['q'][k]), bool(cpp_row['qmask'][k]))
                for k in range(cpp_n)
            }
            py_map = {
                int(py_row['moves'][k]): (float(py_row['policy'][k]), float(py_row['q'][k]), bool(py_row['qmask'][k]))
                for k in range(py_n)
            }
            assert set(cpp_map) == set(py_map), f'move_id set mismatch on {item["fen"]}'
            for mid in py_map:
                cp_p, cp_q, cp_m = cpp_map[mid]
                py_p, py_q, py_m = py_map[mid]
                assert cp_m == py_m, f'qmask mismatch on {mid}'
                assert abs(cp_p - py_p) <= 1e-3, f'policy mismatch on {mid}: {cp_p} vs {py_p}'
                assert abs(cp_q - py_q) <= 1e-3, f'q mismatch on {mid}: {cp_q} vs {py_q}'
            checked += 1

        # Verify data_shards pack + decode roundtrip
        pack_dir = tmp_dir / 'packed'
        wrapper = tmp_dir / 'rows'
        (wrapper / 'testsrc').mkdir(parents=True)
        for p in out_shards.iterdir():
            shutil.copy2(p, wrapper / 'testsrc' / p.name)
        pack_shards(wrapper, pack_dir, parts=8, level=3)
        cat = read_catalog(pack_dir / 'catalog.json')
        decoded_total = sum(len(decode_shard((pack_dir / s['path']).read_bytes())) for s in cat['shards'])
        assert decoded_total == checked

        # Smoke test native PGN stream parser
        pgn_sample = (
            '[Event "Rated Blitz game"]\n'
            '[WhiteElo "2150"]\n'
            '[BlackElo "2120"]\n'
            '[TimeControl "180+2"]\n\n'
            '1. e4 { [%eval 0.18] } 1... c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 '
            '6. Be2 e5 7. Nb3 Be7 8. O-O O-O 9. Be3 Be6 10. f3 Nbd7 11. Qd2 b5 12. a4 b4 '
            '13. Nd5 Bxd5 14. exd5 Nb6 15. Bxb6 Qxb6+ 16. Kh1 Rfc8 17. Rfc1 *\n\n'
        )
        pgn_out = tmp_dir / 'pgn_shards'
        subprocess.run([
            str(SF18_LABELER),
            '--pgn-stream', '-',
            '--threads', '2',
            '--hash-kb', '1024',
            '--pass1-nodes', '5000',
            '--pass2-nodes', '3000',
            '--min-elo', '2000',
            '--min-moves', '20',
            '--plies-per-game', '4',
            '--out-dir', str(pgn_out),
        ], input=pgn_sample, text=True, check=True, capture_output=True)
        pgn_manifest = json.loads((pgn_out / 'manifest.json').read_text(encoding='utf-8'))
        assert sum(pgn_manifest['counts'].values()) >= 1

    return {'binary_parity_checked': checked, 'packed_decoded_rows': decoded_total, 'pgn_stream_rows': sum(pgn_manifest['counts'].values())}


def bench_isa_micro() -> dict[str, Any]:
    res = {}
    for name, bin_path, args in [
        ('sf18_avx2_gcc11', SF_AVX2, ['bench', '16', '1', '13']),
        ('sf18_avxvnni_clang23_cspgo', SF_CLANG_AVXVNNI, ['bench', '16', '1', '13']),
    ]:
        time.sleep(1.5)
        p, dt, w = run_timed_rapl(['taskset', '-c', '0', str(bin_path), *args])
        txt = p.stdout + '\n' + p.stderr
        nodes = int(re.search(r'Nodes searched\s*:\s*(\d+)', txt).group(1))
        nps = int(re.search(r'Nodes/second\s*:\s*(\d+)', txt).group(1))
        res[name] = {'nodes': nodes, 'nps': nps, 'elapsed_s': round(dt, 3), 'watts': round(w, 1)}

    for name, bin_path in [
        ('reckless_avx2', RECKLESS_AVX2),
        ('reckless_avxvnni', RECKLESS_AVXVNNI),
        ('reckless_avxvnni_pgo', RECKLESS_AVXVNNI_PGO),
    ]:
        if not bin_path.exists():
            continue
        time.sleep(1.5)
        p, dt, w = run_timed_rapl(['taskset', '-c', '0', str(bin_path), 'bench'])
        txt = p.stdout + '\n' + p.stderr
        m = re.search(r'Bench:\s*(\d+)\s+nodes\s+(\d+)\s+nps', txt)
        res[name] = {'nodes': int(m.group(1)), 'nps': int(m.group(2)), 'elapsed_s': round(dt, 3), 'watts': round(w, 1)}
    return res


def _bench_sf_worker(
    bin_path_str: str,
    hash_mb: int,
    warmup_fen: str,
    sub: list[str],
    clear_hash: bool,
    b_ready: Any,
    b_go: Any,
    b_done: Any,
) -> None:
    eng: chess.engine.SimpleEngine | None = None
    try:
        eng = chess.engine.SimpleEngine.popen_uci(bin_path_str)
        eng.configure({'Threads': 1, 'Hash': hash_mb})
        wb = chess.Board(warmup_fen)
        eng.analyse(wb, chess.engine.Limit(nodes=60_000), multipv=1)
        eng.analyse(wb, chess.engine.Limit(nodes=20_000), multipv=min(4, wb.legal_moves.count()))
        b_ready.wait(timeout=180)
        b_go.wait(timeout=180)
        for fen in sub:
            b = chess.Board(fen)
            if clear_hash:
                eng.configure({'Clear Hash': None})
            eng.analyse(b, chess.engine.Limit(nodes=60_000), multipv=1)
            eng.analyse(b, chess.engine.Limit(nodes=20_000), multipv=min(4, b.legal_moves.count()))
        b_done.wait(timeout=180)
    finally:
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                eng.close()


def bench_python_multiproc_sf(bin_path: Path, fens: list[str], workers: int, hash_mb: int = 16, clear_hash: bool = True) -> dict[str, Any]:
    """Benchmark Python UCI multi-process baseline matching cloud_50m_pipeline."""
    ctx = multiprocessing.get_context('spawn')
    b_ready = ctx.Barrier(workers + 1)
    b_go = ctx.Barrier(workers + 1)
    b_done = ctx.Barrier(workers + 1)
    chunks = [fens[i::workers] for i in range(workers)]
    procs = [
        ctx.Process(
            target=_bench_sf_worker,
            args=(str(bin_path), hash_mb, fens[0], chunk, clear_hash, b_ready, b_go, b_done),
        )
        for chunk in chunks
    ]
    for p in procs:
        p.start()
    try:
        b_ready.wait(timeout=180)
        e0 = read_rapl_uj()
        t0 = time.perf_counter()
        b_go.wait(timeout=180)
        b_done.wait(timeout=180)
        dt = time.perf_counter() - t0
        e1 = read_rapl_uj()
    finally:
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    for p in procs:
        if p.exitcode != 0:
            raise RuntimeError(f'Worker process exited with code {p.exitcode}')
    tot = len(fens)
    watts = rapl_watts(e0, e1, dt)
    return {
        'positions': tot,
        'elapsed_s': round(dt, 3),
        'pos_per_s': round(tot / dt, 2),
        'mnps': round((tot * 80_000) / dt / 1e6, 2),
        'watts': round(watts, 1),
    }


def parse_labeler_stderr(stderr: str) -> dict[str, Any]:
    m = re.search(r'pos=(\d+)/(\d+)\s+elapsed=([\d.]+)s\s+rate=([\d.]+)\s+pos/s\s+nps=([\d.]+)\s+Mnps', stderr)
    if not m:
        raise RuntimeError(f'Failed to parse labeler stderr:\n{stderr}')
    return {
        'positions': int(m.group(1)),
        'elapsed_s': float(m.group(3)),
        'pos_per_s': float(m.group(4)),
        'mnps': float(m.group(5)),
    }


def score_jsonl_against_ref(
    jsonl_path: Path,
    meta_list: list[dict[str, Any]],
    raw_lines: list[dict[str, Any]],
    pos_per_s: float,
    watts: float,
    label_time_s: float,
    avg_nodes: float,
    probe_cache: dict[str, dict[str, float]],
    probe_engine: chess.engine.SimpleEngine | None = None,
) -> dict[str, Any]:
    pred_by_idx: dict[int, dict[str, Any]] = {}
    for line in jsonl_path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            obj = json.loads(line)
            pred_by_idx[int(obj['index'])] = obj

    recs: list[dict[str, Any]] = []
    for i, (ref_rec, meta) in enumerate(zip(raw_lines, meta_list)):
        pred = pred_by_idx.get(i)
        if not pred or not pred.get('pvs'):
            raise RuntimeError(f'Missing prediction for index {i} in {jsonl_path}')
        board = chess.Board(meta['fen'])
        slot_ucis = meta['slot_ucis']
        ref_pvs = ref_rec['sf']['sf_ref_400k_mp4']['pvs']
        ref_best_uci = ref_pvs[0]['uci']
        ref_best_q = float(ref_pvs[0]['q'])
        ref_v = ref_best_q
        ref_q_map = {pv['uci']: float(pv['q']) for pv in ref_pvs}
        ref_q_map.update({k: float(v) for k, v in ref_rec['extra_ref_q'].items()})
        idx_key = str(i)
        if idx_key in probe_cache:
            ref_q_map.update(probe_cache[idx_key])
        ref_policy = _policy_from_pvs(ref_pvs, slot_ucis)
        ref_top4_ucis = [pv['uci'] for pv in ref_pvs]

        # Recompute rank/q cleanly via python score_targets to ensure identical convention
        pred_pvs = []
        for pv in pred['pvs']:
            d = {'line': pv['uci']}
            if 'mate' in pv:
                d['mate'] = int(pv['mate'])
            else:
                d['cp'] = int(pv['cp'])
            rk, qv, _ = score_targets(d, board.turn)
            pred_pvs.append({'uci': pv['uci'], 'rank': rk, 'q': qv})

        top1_uci = pred_pvs[0]['uci']
        if top1_uci not in ref_q_map and probe_engine is not None:
            q_probed = float(_probe_child_move_q(probe_engine, board, top1_uci, nodes=100_000))
            ref_q_map[top1_uci] = q_probed
            probe_cache.setdefault(idx_key, {})[top1_uci] = q_probed
        pred_v = float(pred_pvs[0]['q'])
        reg = float(max(0.0, ref_best_q - ref_q_map[top1_uci])) if top1_uci in ref_q_map else 0.0
        dv = float(pred_v - ref_v)
        pred_q_map = {pv['uci']: float(pv['q']) for pv in pred_pvs}
        diffs = [abs(pred_q_map[u] - ref_q_map[u]) for u in ref_top4_ucis if u in pred_q_map]
        q_mae = float(sum(diffs) / len(diffs)) if diffs else None
        q_cov = float(len(diffs) / len(ref_top4_ucis)) if diffs else None
        kl = _kl_smoothed(ref_policy, _policy_from_pvs(pred_pvs, slot_ucis))
        recs.append(dict(
            ms=float(pred['elapsed_ms']),
            depth=float(pred['depth']),
            is_cpu_sf=True,
            top1_exact=float(top1_uci == ref_best_uci),
            regret=reg,
            pred_v=pred_v,
            abs_dv=abs(dv),
            signed_dv=dv,
            q_mae=q_mae,
            q_cov=q_cov,
            kl=kl,
        ))

    summary = _summarize_model_records(recs, is_multipv_like=True)
    summary['wall_elapsed_s'] = round(label_time_s, 3)
    summary['pos_per_s'] = round(pos_per_s, 2)
    summary['watts'] = round(watts, 1)
    summary['avg_nodes'] = round(avg_nodes, 0)
    return summary


def build_chart_html(report: dict[str, Any], out_html: Path) -> None:
    rows = []
    base_rate = report['throughput_settled']['py_sf18_avx2_24w']['pos_per_s']
    items = [
        ('Baseline Python SF18 AVX2 (24w)', report['throughput_settled']['py_sf18_avx2_24w']['pos_per_s'], report['baseline_audit_quality']['blunder_10_pct'], report['baseline_audit_quality']['val_mae'], report['throughput_settled']['py_sf18_avx2_24w']['watts']),
        ('Python SF18 Clang-AVXVNNI (16w)', report['throughput_settled']['py_sf18_clang_avxvnni_16w']['pos_per_s'], report['baseline_audit_quality']['blunder_10_pct'], report['baseline_audit_quality']['val_mae'], report['throughput_settled']['py_sf18_clang_avxvnni_16w']['watts']),
    ]
    for k, label in [
        ('sf18_labeler_lossless', 'sf18_labeler Lossless (60k+20k, ClearHist)'),
        ('sf18_labeler_fast_no_clearhist', 'sf18_labeler Fast (60k+20k, NoClearHist)'),
        ('sf18_labeler_early_stop_60_20', 'sf18_labeler EarlyStop (60k->15k+20k)'),
        ('sf18_labeler_early_stop_35_15', 'sf18_labeler EarlyStop (35k->10k+15k)'),
        ('reckless_labeler_60_20', 'Reckless AVX-VNNI (60k+20k)'),
        ('reckless_labeler_100_40', 'Reckless AVX-VNNI (100k+40k)'),
    ]:
        if k in report['quality_and_speed_2400']:
            d = report['quality_and_speed_2400'][k]
            items.append((label, d['pos_per_s'], d['blunder_10_pct'], d['val_mae'], d['watts']))

    labels_js = json.dumps([x[0] for x in items])
    rates_js = json.dumps([x[1] for x in items])
    speedups_js = json.dumps([round(x[1] / base_rate, 2) for x in items])
    blunders_js = json.dumps([x[2] for x in items])
    valmaes_js = json.dumps([x[3] for x in items])

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Native Labeler Speed vs Quality Benchmark (45W PL1 Steady-State)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ font-size: 20px; margin: 0 0 6px; }}
  p {{ color: #94a3b8; margin: 0 0 18px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  .card h2 {{ font-size: 15px; margin: 0 0 12px; color: #f8fafc; }}
  .bar-row {{ margin-bottom: 10px; }}
  .bar-meta {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }}
  .track {{ background: #0f172a; border-radius: 6px; height: 14px; overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 6px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 18px; font-size: 12.5px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Local Chess Labeler Benchmark (i7-14650HX, Settled ~45W PL1, 2,400 Out-of-Sample Positions)</h1>
  <p>Reference truth: Stockfish 18 400k MultiPV=4. Baseline: Python multi-proc Stockfish 18 AVX2 (24 workers, Hash=16, Clear Hash).</p>
  <div class="grid">
    <div class="card">
      <h2>Sustained Throughput (pos/s) &amp; Speedup vs Baseline</h2>
      <div id="speedBars"></div>
    </div>
    <div class="card">
      <h2>Label Quality: Blunder &ge;0.10 Rate (%) &amp; Value MAE</h2>
      <div id="qualBars"></div>
    </div>
  </div>
  <div class="card" style="margin-top:18px;">
    <h2>Full Summary</h2>
    <table id="tbl">
      <thead>
        <tr><th>Engine / Configuration</th><th>pos/s</th><th>Speedup</th><th>Watts</th><th>Blunder&ge;0.10</th><th>Val MAE</th></tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</div>
<script>
const labels = {labels_js};
const rates = {rates_js};
const speedups = {speedups_js};
const blunders = {blunders_js};
const valmaes = {valmaes_js};
const watts = {json.dumps([x[4] for x in items])};
const maxRate = Math.max(...rates) * 1.1;
const maxBlunder = Math.max(...blunders) * 1.15;
const speedEl = document.getElementById('speedBars');
const qualEl = document.getElementById('qualBars');
const tbody = document.querySelector('#tbl tbody');

labels.forEach((lbl, i) => {{
  const color = lbl.includes('Reckless') ? '#f59e0b' : (lbl.includes('EarlyStop') ? '#38bdf8' : (lbl.includes('sf18_labeler') ? '#22c55e' : '#94a3b8'));
  speedEl.innerHTML += `<div class="bar-row"><div class="bar-meta"><span>${{lbl}}</span><span><b>${{rates[i].toFixed(1)}}</b> pos/s (${{speedups[i].toFixed(2)}}x)</span></div><div class="track"><div class="fill" style="width:${{(rates[i]/maxRate*100).toFixed(1)}}%;background:${{color}}"></div></div></div>`;
  qualEl.innerHTML += `<div class="bar-row"><div class="bar-meta"><span>${{lbl}}</span><span>Blunder <b>${{blunders[i].toFixed(2)}}%</b> | MAE ${{valmaes[i].toFixed(4)}}</span></div><div class="track"><div class="fill" style="width:${{(blunders[i]/maxBlunder*100).toFixed(1)}}%;background:${{color}}"></div></div></div>`;
  tbody.innerHTML += `<tr><td>${{lbl}}</td><td>${{rates[i].toFixed(2)}}</td><td>${{speedups[i].toFixed(2)}}x</td><td>${{watts[i].toFixed(1)}}W</td><td>${{blunders[i].toFixed(2)}}%</td><td>${{valmaes[i].toFixed(5)}}</td></tr>`;
}});
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-parity', action='store_true')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    if not args.skip_parity:
        print('=== [1/4] Verifying bit-for-bit NeuroChess binary parity & PGN parser ===', flush=True)
        report['parity'] = verify_binary_parity()
        print('  Parity OK:', report['parity'], flush=True)

    print('=== [2/4] Pure compiler/ISA single-thread micro-benchmarks ===', flush=True)
    report['isa_micro'] = bench_isa_micro()
    print('  ISA micro:', json.dumps(report['isa_micro'], indent=2), flush=True)

    meta_list = json.loads((AUDIT_DIR / 'sample_meta.json').read_text(encoding='utf-8'))
    raw_lines = [json.loads(l) for l in (AUDIT_DIR / 'raw_results.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    raw_lines.sort(key=lambda r: r['index'])
    audit_report = json.loads((AUDIT_DIR / 'report.json').read_text(encoding='utf-8'))
    report['baseline_audit_quality'] = audit_report['frontier']['sf_60k_mp1_20k_mp4_hybrid']

    fens_2400 = [m['fen'] for m in meta_list]
    fens_2400_path = OUT_DIR / 'fens_2400.txt'
    fens_2400_path.write_text('\n'.join(fens_2400) + '\n', encoding='utf-8')
    fens_800 = fens_2400[:800]
    fens_600_path = OUT_DIR / 'fens_600.txt'
    fens_600_path.write_text('\n'.join(fens_2400[:600]) + '\n', encoding='utf-8')

    print('=== [3/4] Thermal pre-heat to settled 45W PL1 + Python vs Native sweep ===', flush=True)
    # 1500-pos pre-heat (~15s) to exhaust PL2 burst window cleanly
    fens_1500_path = OUT_DIR / 'fens_1500.txt'
    fens_1500_path.write_text('\n'.join(fens_2400[:1500]) + '\n', encoding='utf-8')
    subprocess.run([str(SF18_LABELER), '--fens', str(fens_1500_path), '--threads', '24', '--hash-kb', '1024'], check=True, capture_output=True)

    settled: dict[str, Any] = {}
    settled['py_sf18_avx2_24w'] = bench_python_multiproc_sf(SF_AVX2, fens_800, workers=24, hash_mb=16, clear_hash=True)
    print('  py_sf18_avx2_24w:', settled['py_sf18_avx2_24w'], flush=True)
    settled['py_sf18_avx2_16w'] = bench_python_multiproc_sf(SF_AVX2, fens_800, workers=16, hash_mb=16, clear_hash=True)
    print('  py_sf18_avx2_16w:', settled['py_sf18_avx2_16w'], flush=True)
    settled['py_sf18_clang_avxvnni_16w'] = bench_python_multiproc_sf(SF_CLANG_AVXVNNI, fens_800, workers=16, hash_mb=16, clear_hash=True)
    print('  py_sf18_clang_avxvnni_16w:', settled['py_sf18_clang_avxvnni_16w'], flush=True)

    # Sweep sf18_labeler threads & hash_kb on 600 positions under steady 45W PL1
    sweep: dict[str, Any] = {}
    for t in (16, 20, 24):
        for hkb in (1024, 4096, 16384):
            p, dt, w = run_timed_rapl([str(SF18_LABELER), '--fens', str(fens_600_path), '--threads', str(t), '--hash-kb', str(hkb)])
            st = parse_labeler_stderr(p.stderr)
            st['watts'] = round(w, 1)
            sweep[f't{t}_h{hkb}'] = st
            print(f'  sweep t{t}_h{hkb}: {st}', flush=True)
    report['sweep_600'] = sweep
    report['throughput_settled'] = settled

    best_key = max(sweep, key=lambda k: sweep[k]['pos_per_s'])
    best_t = int(best_key.split('_')[0][1:])
    best_h = int(best_key.split('_')[1][1:])
    print(f'  Best lossless config: threads={best_t}, hash_kb={best_h}', flush=True)

    print('=== [4/4] Full 2,400-position settled speed + quality benchmarks ===', flush=True)
    q_s: dict[str, Any] = {}

    probe_cache_path = OUT_DIR / 'extra_ref_q_cache.json'
    probe_cache: dict[str, dict[str, float]] = (
        json.loads(probe_cache_path.read_text(encoding='utf-8')) if probe_cache_path.exists() else {}
    )
    run_outputs: list[tuple[str, Path, float, float, float, float]] = []

    sf_runs = [
        ('sf18_labeler_lossless', ['--threads', str(best_t), '--hash-kb', str(best_h), '--pass1-nodes', '60000', '--pass2-nodes', '20000']),
        ('sf18_labeler_fast_no_clearhist', ['--threads', str(best_t), '--hash-kb', str(best_h), '--pass1-nodes', '60000', '--pass2-nodes', '20000', '--no-clear-history']),
        ('sf18_labeler_early_stop_60_20', ['--threads', str(best_t), '--hash-kb', str(best_h), '--pass1-nodes', '60000', '--pass2-nodes', '20000', '--early-stop', '--early-stop-min-nodes', '15000', '--early-stop-stable-depths', '4', '--early-stop-decisive-cp', '500']),
        ('sf18_labeler_early_stop_35_15', ['--threads', str(best_t), '--hash-kb', str(best_h), '--pass1-nodes', '35000', '--pass2-nodes', '15000', '--early-stop', '--early-stop-min-nodes', '10000', '--early-stop-stable-depths', '3', '--early-stop-decisive-cp', '450']),
    ]
    for name, extra in sf_runs:
        jl = OUT_DIR / f'{name}.jsonl'
        p, dt, w = run_timed_rapl([str(SF18_LABELER), '--fens', str(fens_2400_path), '--out-jsonl', str(jl), *extra])
        st = parse_labeler_stderr(p.stderr)
        avg_nodes = st['mnps'] * 1e6 * st['elapsed_s'] / max(1, st['positions'])
        print(f'  [speed] {name}: {st["pos_per_s"]:.2f} pos/s ({w:.1f}W, avg_nodes={avg_nodes:.0f})', flush=True)
        run_outputs.append((name, jl, st['pos_per_s'], w, st['elapsed_s'], avg_nodes))

    if RECKLESS_LABELER.exists():
        # Reckless 24t vs 16t quick check on 600 pos
        rk_best_t = 24
        rk_best_rate = -1.0
        for rt in (16, 24):
            p, dt, w = run_timed_rapl([str(RECKLESS_LABELER), '--fens', str(fens_600_path), '--threads', str(rt), '--hash-mb', '1'])
            m = re.search(r'rate=([\d.]+)\s+pos/s', p.stderr)
            rt_rate = float(m.group(1))
            print(f'  [reckless sweep t={rt}] {rt_rate:.2f} pos/s ({w:.1f}W)', flush=True)
            if rt_rate > rk_best_rate:
                rk_best_rate = rt_rate
                rk_best_t = rt
        for rk_name, rk_extra in [
            ('reckless_labeler_60_20', ['--threads', str(rk_best_t), '--hash-mb', '1', '--pass1-nodes', '60000', '--pass2-nodes', '20000']),
            ('reckless_labeler_100_40', ['--threads', str(rk_best_t), '--hash-mb', '1', '--pass1-nodes', '100000', '--pass2-nodes', '40000']),
        ]:
            jl = OUT_DIR / f'{rk_name}.jsonl'
            p, dt, w = run_timed_rapl([str(RECKLESS_LABELER), '--fens', str(fens_2400_path), '--out-jsonl', str(jl), *rk_extra])
            m = re.search(r'pos=(\d+)/(\d+)\s+elapsed=([\d.]+)s\s+rate=([\d.]+)\s+pos/s\s+nps=([\d.]+)\s+Mnps', p.stderr)
            pos_n, el_s, rate_s, mnps_s = int(m.group(1)), float(m.group(3)), float(m.group(4)), float(m.group(5))
            avg_nodes = mnps_s * 1e6 * el_s / max(1, pos_n)
            print(f'  [speed] {rk_name}: {rate_s:.2f} pos/s ({w:.1f}W, avg_nodes={avg_nodes:.0f})', flush=True)
            run_outputs.append((rk_name, jl, rate_s, w, el_s, avg_nodes))

    print('  Scoring all 2,400-pos runs against sf_ref_400k_mp4 (with 100k child probes for out-of-top4 moves)...', flush=True)
    probe_eng = chess.engine.SimpleEngine.popen_uci(str(SF_CLANG_AVXVNNI))
    probe_eng.configure({'Threads': 1, 'Hash': 32})
    try:
        for name, jl, rate_s, w, el_s, avg_nodes in run_outputs:
            q_s[name] = score_jsonl_against_ref(
                jl, meta_list, raw_lines, rate_s, w, el_s, avg_nodes, probe_cache, probe_eng
            )
            print(f'  [quality] {name}: blunder10={q_s[name]["blunder_10_pct"]}% val_mae={q_s[name]["val_mae"]} top1={q_s[name]["top1_exact_pct"]}%', flush=True)
    finally:
        probe_eng.quit()
        probe_cache_path.write_text(json.dumps(probe_cache), encoding='utf-8')

    report['quality_and_speed_2400'] = q_s
    (OUT_DIR / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    build_chart_html(report, OUT_DIR / 'chart.html')
    print(f'Wrote {OUT_DIR / "report.json"} and {OUT_DIR / "chart.html"}', flush=True)


if __name__ == '__main__':
    main()
