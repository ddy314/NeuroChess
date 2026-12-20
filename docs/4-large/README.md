# NeuroChess 4 Large

[NeuroChess project](../../README.md) · [Quick start](../../README.md#quick-start) · [Hugging Face weights](https://huggingface.co/natsu314/NeuroChess-4-Large) · [Release article (中文)](https://ddy314.github.io/myblog/posts/neurochess-4-large/)

NeuroChess 4 Large is a **27,330,343-parameter** looped Transformer that reaches **61.7%** against V3 (`20W–39D–5L`) and **64.8%** against Stockfish 18 at 8,000 nodes per move (`26W–31D–7L`). Compared with the 155.5M-parameter V3 baseline, it delivers roughly **2.0× the equivalent Stockfish 18 strength** at 2,048 simulations while using **5.7× fewer parameters**.

## Playing strength

<p align="center">
  <img src="charts/strength-scaling.svg" alt="NeuroChess 4 Large playing strength and Stockfish 18 scaling" width="100%">
</p>

Each Stockfish 18 matchup plays 64 color-paired games from 32 balanced openings using TensorRT INT8 inference on NeuroChess and 1 thread with a 64 MB hash on Stockfish 18. Crossover values give the Stockfish 18 node budget where interpolated match score equals 50% (using log-linear interpolation; 1,024 simulations extrapolates slightly past 8,000 nodes).

| Model | Simulations / move | Stockfish 18 nodes / move | Match score | 50%-score crossover |
|---|---:|---|---:|---:|
| 4 Large | 1,024 | 4k / 8k | 76.6% / 54.7% | 9,281 nodes |
| 4 Large | 2,048 | 4k / 8k / 16k | 78.1% / 64.8% / 45.3% | 13,548 nodes |
| 4 Large | 4,096 | 8k / 16k / 32k | 75.0% / 60.9% / 39.1% | 22,627 nodes |
| 4 Large | 8,192 | 16k / 32k / 64k | 68.0% / 51.6% / 38.3% | 34,719 nodes |
| 4 Large | 16,384 | 32k / 64k / 128k | 58.6% / 43.0% / 36.7% | 46,851 nodes |
| V3 (baseline) | 2,048 | 1k / 2k / 4k / 8k | 90.6% / 87.5% / 70.3% / 44.5% | 6,906 nodes |

In direct head-to-head play at 2,048 simulations per move over the same 32 paired openings, 4 Large scored **61.7%** against V3 (`20W–39D–5L`).

## Strategic and position benchmarks

<p align="center">
  <img src="charts/benchmarks.svg" alt="NeuroChess 4 Large vs V3 benchmark comparison" width="100%">
</p>

On the 1,500-position Strategic Test Suite (STS) at 2,048 simulations, 4 Large reaches **12,276 / 15,000** (`81.8%`), gaining **+534 points** over V3 and leading in 13 of the 15 strategic themes. Both models pass **20 / 30** ZPTS tactical positions. On silent fortress move tests, V3 leads with **73 / 158** (`46.2%`) compared with **65 / 158** (`41.1%`) for 4 Large.

On the 1,000-position Iron Gate evaluation set (single-pass INT8, also used for checkpoint selection), 4 Large lifts overall policy top-1 accuracy from **69.8%** to **73.2%**. Gains concentrate in complex phases, led by **+9.0 pp** in post-opening positions and **+4.7 pp** in the middlegame.

## Architecture

The network encodes 64 board squares and position metadata from the side to move. Two prelude layers feed a shared three-layer Transformer core run for four iterations (`K=4`) with rank-32 per-iteration LoRA adapters and gated prelude input injection. Two coda layers bring the effective depth to **16 layers** using 512 channels and 8 attention heads. Three output heads predict legal move priors, 128-bin per-move action values (`Q`), and win/draw/loss probabilities.

The released PyTorch EMA checkpoint packages model weights alongside the embedded configuration for `K=4` inference. Its internal preset key `medium` identifies the training configuration.

## Runtime efficiency

<p align="center">
  <img src="charts/architecture-and-efficiency.svg" alt="Recurrent iteration scaling and median per-move search time" width="100%">
</p>

Single-pass FP32 accuracy on Iron Gate climbs from `54.1%` (`K=1`) and `66.1%` (`K=2`) to a peak of **`72.7%` at `K=4`**, confirming four iterations as the operating point before dropping to `62.9%` at `K=8`.

In full PUCT search at 2,048 simulations per move, 4 Large cuts median search time by **51.6%**, from **507.1 ms** to **245.5 ms** (P95 drops from `880.6 ms` to `421.9 ms`). At **4,096 simulations**, 4 Large finishes in **480.2 ms**, delivering double the search budget inside V3's 2,048-simulation time envelope.

Raw TensorRT INT8 forward-pass measurements below were collected on an NVIDIA GeForce RTX 4060 Laptop GPU using GPU-resident inputs, 10 warm-up calls, and CUDA synchronization per batch.

| Batch size | 4 Large median / P95 (ms) | V3 median / P95 (ms) | 4 Large positions/s | V3 positions/s |
|---:|---:|---:|---:|---:|
| 1 | 1.381 / 1.468 | 1.850 / 1.867 | 724.3 | 540.4 |
| 8 | 1.841 / 1.855 | 3.232 / 3.253 | 4,344.9 | 2,475.1 |
| 32 | 4.458 / 4.489 | 9.396 / 9.583 | 7,178.1 | 3,405.7 |
| 64 | 8.936 / 8.975 | 20.965 / 21.083 | 7,161.9 | 3,052.7 |

## Evaluation records

- [4 Large vs V3 PGN (`vs-v3.pgn`)](vs-v3.pgn) — all 64 color-paired games at 2,048 simulations
- [4 Large vs Stockfish 18 PGN (`vs-sf18.pgn`)](vs-sf18.pgn) — 64 games at 2,048 simulations vs 8,000 nodes
- [V3 vs Stockfish 18 PGN (`v3-vs-sf18.pgn`)](v3-vs-sf18.pgn) — 64 baseline games at 2,048 simulations vs 8,000 nodes
- [Structured metrics (`results.json`)](results.json) — scaling matrix, suite breakdowns, Iron Gate buckets, and latency timings

Player names inside every PGN match the standardized publication labels above.
