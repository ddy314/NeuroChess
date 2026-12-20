# NeuroChess 4 Large

<p align="center">
  <img src="docs/assets/mascot.png" alt="NeuroChess mascot" width="440">
</p>
<p align="center"><em>“What do you mean, just calculate harder?”</em></p>

**NeuroChess 4 Large** is a 27,330,343-parameter chess model for position evaluation and batched PUCT search. In 64 color-paired games against NeuroChess V3, it scored **61.7%** at 2,048 simulations per move for each engine.

[Release article (中文)](https://ddy314.github.io/myblog/posts/neurochess-4-large/) · [Hugging Face weights](https://huggingface.co/natsu314/NeuroChess-4-Large) · [Source and game records](https://github.com/ddy314/NeuroChess/tree/main/docs/4-large)

## Architecture

The model encodes 64 squares and position metadata from the side to move. Two input layers feed a shared three-layer Transformer core with four iterations and rank-32 per-iteration adapters. Two output layers bring the effective depth to 16. The network uses 512 channels and eight attention heads. Its three heads predict legal move priors, per-move action values and win/draw/loss probabilities.

The released PyTorch EMA checkpoint includes configuration and model tensors. Its internal preset key `medium` identifies the original training configuration. Use the embedded configuration with four iterations (K=4). No optimizer state or device-specific TensorRT engine is included.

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
| Local median search latency, 2,048 simulations | 245.45 ms | 507.09 ms |

Iron Gate was also used for checkpoint selection. With FP32 inference and no search, top-1 accuracy at 1, 2, 4 and 8 iterations was 54.1%, 66.1%, 72.7% and 62.9%. The three move suites used 2,048 simulations. Fortress performance regressed. Latency varies by hardware and runtime configuration.

## Quick start

Use Python 3.11+ and a current checkout of [NeuroChess](https://github.com/ddy314/NeuroChess). The CPU example evaluates the position before White's queen sacrifice in game 39 against Stockfish 18.

```bash
git clone https://github.com/ddy314/NeuroChess.git
cd NeuroChess
python -m venv .venv
source .venv/bin/activate
pip install -e .
mkdir -p models
curl -fL -o models/neurochess-4-large.pt \
  https://huggingface.co/natsu314/NeuroChess-4-Large/resolve/main/neurochess-4-large.pt
echo '4461c0517dcfa1b25218318b1a2c2e7c477e88ee6da591a7681e6c72fcfe4406  models/neurochess-4-large.pt' | sha256sum -c -
python -m neurochess.predict --device cpu --model models/neurochess-4-large.pt \
  --fen '6rk/3nqrpp/2p1p3/2PpBpR1/3P3Q/1P3P1P/5P1K/6R1 w - - 1 30'
```

The raw network ranks **Qxh7+** first (prior 0.663). The game continued 30... Kxh7 31. Rh5#.

### Play over UCI

The native engine requires an NVIDIA GPU, CUDA Toolkit, TensorRT 10+, CMake 3.24+, and a C++17 compiler. Install the `tensorrt` Python package matching your local TensorRT SDK, then export the TensorRT plan and build the engine on the target machine:

```bash
pip install -e '.[export]'
python -m neurochess.export --model models/neurochess-4-large.pt --out models/ \
  --name neurochess-4-large-k4-int8 --loops 4 --quant int8 --verify-export
cmake -S engine -B engine/build -DTENSORRT_ROOT=/path/to/TensorRT
cmake --build engine/build -j
```

Launch the UCI engine:

```bash
./engine/build/neurochess --engine models/neurochess-4-large-k4-int8.plan \
  --uci --history-free --batch 32 --q-prior-beta 2 --cache 32768 \
  --time -1 --simulations 2048
```

Register this command in any UCI-compatible chess GUI.

## Evaluation records

[4 Large vs V3](docs/4-large/vs-v3.pgn) · [4 Large vs Stockfish 18](docs/4-large/vs-sf18.pgn) · [V3 vs Stockfish 18](docs/4-large/v3-vs-sf18.pgn) · [Metrics and latency](docs/4-large/results.json)

Each PGN contains the starting FEN and moves for all 64 games in playing order. Player labels have been standardized for publication.

## Previous release

[V3 checkpoint](https://github.com/ddy314/NeuroChess/releases/tag/model-v3) · [V3 architecture](docs/MODEL.md) · [Training](docs/TRAINING.md) · [V3 evaluation](docs/EVALUATION.md)

## Repository

| Directory | Contents |
|---|---|
| [`neurochess/`](neurochess/) | Transformer model, board encoding, Python evaluation, and TensorRT INT8 export |
| [`engine/`](engine/) | Native C++/CUDA UCI engine, PUCT search, and TensorRT runtime |
| [`docs/`](docs/) | Architecture, training, and evaluation documentation |
| [`tests/`](tests/) | Model unit tests and UCI integration tests |

Run `pytest -q` for the model tests. To include native UCI tests with a local engine plan, run `NEUROCHESS_PLAN=models/neurochess-4-large-k4-int8.plan pytest -q` after building the engine.

Move generation uses [Disservin/chess-library](https://github.com/Disservin/chess-library) under the MIT license.
