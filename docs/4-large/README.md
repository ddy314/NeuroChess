# NeuroChess 4 Large

[NeuroChess project](../../README.md) · [Quick start](../../README.md#quick-start) · [Hugging Face weights](https://huggingface.co/natsu314/NeuroChess-4-Large) · [Release article (中文)](https://ddy314.github.io/myblog/posts/neurochess-4-large/)

**NeuroChess 4 Large** delivers **+100 to +143 Elo** over V3 across matched search tiers while using **5.7× fewer parameters** (27.3M vs 155.5M). At the **Max** tier (`16,384` simulations), it reaches **+262 Elo** above Stockfish 18 at 8,000 nodes per move, outperforming Stockfish 18 at 32,000 nodes.

## Playing strength

<p align="center">
  <img src="charts/strength-scaling.svg" alt="NeuroChess 4 Large playing strength by search tier" width="100%">
</p>

Ratings come from a Joint Bradley–Terry MLE fit across **1,408 color-paired games** (22 matchups × 64 games, 32 balanced openings as White and Black), anchored at Stockfish 18 @ 8,000 nodes = `0 Elo`. NeuroChess ran TensorRT INT8 inference and Stockfish 18 used 1 thread with a 64 MB hash. Across the five tiers, 4 Large scales at **+59.4 Elo per 2× search** (`R² = 0.97`).

| Search tier | Simulations / move | 4 Large Elo | V3 Elo | Gain vs V3 | 4 Large vs Stockfish 18 |
|---|---:|---:|---:|---:|---|
| **Minimal** | 1,024 | +39 | — | — | 4k: 76.6% · 8k: 54.7% |
| **Low** | 2,048 | +84 | −16 | +100 | 4k: 78.1% · 8k: 64.8% · 16k: 45.3% |
| **Medium** | 4,096 | +180 | +38 | +142 | 8k: 75.0% · 16k: 60.9% · 32k: 39.1% |
| **High** | 8,192 | +232 | +89 | +143 | 16k: 68.0% · 32k: 51.6% · 64k: 38.3% |
| **Max** | 16,384 | +262 | — | — | 32k: 58.6% · 64k: 43.0% · 128k: 36.7% |

In direct head-to-head play at the **Low** tier (`2,048` simulations per move), 4 Large scored **61.7%** against V3 (`20W–39D–5L`).

## Strategic and position benchmarks

<p align="center">
  <img src="charts/benchmarks.svg" alt="NeuroChess 4 Large vs V3 benchmark comparison" width="100%">
</p>

On the 1,500-position Strategic Test Suite (STS) at 2,048 simulations, 4 Large reaches **12,276 / 15,000** (`81.8%`), gaining **+534 points** over V3 and leading in 13 of the 15 strategic themes. Both models pass **20 / 30** ZPTS tactical positions. On silent fortress move tests, V3 leads with **73 / 158** (`46.2%`) compared with **65 / 158** (`41.1%`) for 4 Large.

On the 1,000-position Iron Gate evaluation set (single-pass INT8, also used for checkpoint selection), 4 Large lifts overall policy top-1 accuracy from **69.8%** to **73.2%**. Gains concentrate in complex phases, led by **+9.0 pp** in post-opening positions and **+4.7 pp** in the middlegame.

## Checkpoint details

The released PyTorch EMA checkpoint contains **27,330,343 parameters** along with the embedded model configuration (preset key `medium`). Export to TensorRT INT8 with `--loops 4 --quant int8` for native UCI search; complete per-matchup scores, Iron Gate bucket metrics, and raw timing measurements live in [`results.json`](results.json).

## Evaluation records

- [4 Large vs V3 PGN (`vs-v3.pgn`)](vs-v3.pgn) — all 64 color-paired games at 2,048 simulations
- [4 Large vs Stockfish 18 PGN (`vs-sf18.pgn`)](vs-sf18.pgn) — 64 games at 2,048 simulations vs 8,000 nodes
- [V3 vs Stockfish 18 PGN (`v3-vs-sf18.pgn`)](v3-vs-sf18.pgn) — 64 baseline games at 2,048 simulations vs 8,000 nodes
- [Structured metrics (`results.json`)](results.json) — Bradley–Terry MLE ratings, scaling matrix, suite breakdowns, and raw timings

Player names inside every PGN match the standardized publication labels above.
