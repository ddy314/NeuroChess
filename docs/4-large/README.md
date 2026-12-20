# NeuroChess 4 Large

[NeuroChess project](../../README.md) · [Quick start](../../README.md#quick-start) · [Model weights](https://huggingface.co/natsu314/NeuroChess-4-Large) · [Release article (中文)](https://ddy314.github.io/myblog/posts/neurochess-4-large/)

NeuroChess 4 Large is a 27,330,343-parameter chess model. Compared with V3, it reduced median single-position inference latency by **25.4%** and delivered **2.11× the throughput** at batch size 32. It scored **61.7%** against V3 in 64 games at 2,048 simulations per move.

## Inference and search

We measured TensorRT INT8 inference on an NVIDIA GeForce RTX 4060 Laptop GPU. Each batch size had 10 warm-up calls. Inputs were already on the GPU and timing included CUDA synchronization. Latency covers the entire batch. Throughput is batch size divided by median latency.

| Batch size | 4 Large median / P95 (ms) | V3 median / P95 (ms) | 4 Large positions/s | V3 positions/s |
|---:|---:|---:|---:|---:|
| 1 | 1.381 / 1.468 | 1.850 / 1.867 | 724.3 | 540.4 |
| 8 | 1.841 / 1.855 | 3.232 / 3.253 | 4,344.9 | 2,475.1 |
| 32 | 4.458 / 4.489 | 9.396 / 9.583 | 7,178.1 | 3,405.7 |
| 64 | 8.936 / 8.975 | 20.965 / 21.083 | 7,161.9 | 3,052.7 |

At 2,048 simulations per move, median search time fell **51.6%**, from 507.09 ms to 245.45 ms. P95 fell from 880.62 ms to 421.94 ms. At 4,096 simulations, 4 Large took 480.21 ms at the median. Search includes tree traversal, network evaluation and backpropagation of position values. Timings depend on hardware and runtime settings.

## Evaluation

Each match used 32 openings played once per color. NeuroChess used INT8 inference and 2,048 simulations per move. Stockfish 18 searched 8,000 nodes per move.

| Match | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| 4 Large vs V3 | 20 | 39 | 5 | 61.7% |
| 4 Large vs Stockfish 18 | 26 | 31 | 7 | 64.8% |
| V3 vs Stockfish 18 | 15 | 27 | 22 | 44.5% |

Score counts a draw as half a point. These small fixed-work matches do not establish equal-time strength or an absolute Elo rating.

| Measure | 4 Large | V3 |
|---|---:|---:|
| Iron Gate policy top-1, INT8, 1,000 positions | 73.2% | 69.8% |
| STS, 1,500 positions | 12,276 / 15,000 | 11,742 / 15,000 |
| ZPTS | 20 / 30 | 20 / 30 |
| Fortress move tests | 65 / 158 | 73 / 158 |

Iron Gate was also used for checkpoint selection. With FP32 inference and no search, top-1 accuracy at 1, 2, 4 and 8 iterations was 54.1%, 66.1%, 72.7% and 62.9%. The three move suites used 2,048 simulations. Fortress performance regressed.

## Architecture

The model encodes 64 squares and position metadata from the side to move. Two input layers feed a shared three-layer Transformer core with four iterations and rank-32 per-iteration adapters. Two output layers bring the effective depth to 16. The network uses 512 channels and eight attention heads. Its three heads predict legal move priors, per-move action values and win/draw/loss probabilities.

The released PyTorch EMA checkpoint includes configuration and model tensors. Its internal preset key `medium` identifies the original training configuration. Use the embedded configuration with four iterations (K=4). No optimizer state or device-specific TensorRT engine is included.

## Evaluation records

[4 Large vs V3](vs-v3.pgn) · [4 Large vs Stockfish 18](vs-sf18.pgn) · [V3 vs Stockfish 18](v3-vs-sf18.pgn) · [Metrics and latency](results.json)

Each PGN contains the starting FEN and moves for all 64 games in playing order. Player labels have been standardized for publication.
