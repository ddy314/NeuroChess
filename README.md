# NeuroChess

NeuroChess is a chess engine pairing Transformer neural networks with native C++/CUDA PUCT tree search. The network evaluates positions and ranks legal moves in one forward pass, guiding the search toward promising lines.

**[NeuroChess 4 Large](docs/4-large/)** · [Hugging Face weights](https://huggingface.co/natsu314/NeuroChess-4-Large) · [Quick start](#quick-start) · [Model releases](#model-releases)

<p align="center">
  <img src="docs/assets/mascot.webp" alt="NeuroChess mascot" width="400">
</p>
<p align="center"><em>“What do you mean, just calculate harder?”</em></p>

## Playing strength

**NeuroChess 4 Large** matches a 16-layer effective depth inside **27.3M parameters** (5.7× smaller than V3). At 2,048 simulations per move, it scores **61.7%** against V3 and **64.8%** against Stockfish 18 (8,000 nodes). Across 1,024 to 16,384 simulations per move, its 50%-score equivalent strength scales smoothly from **9.3k to 46.9k Stockfish 18 nodes**.

<p align="center">
  <img src="docs/4-large/charts/strength-scaling.svg" alt="NeuroChess 4 Large playing strength and Stockfish 18 scaling" width="100%">
</p>

The [NeuroChess 4 Large report](docs/4-large/) covers strategic and tactical benchmarks, the looped Transformer architecture, runtime measurements, and complete PGN game records.

## Model releases

Weights for the latest model live on Hugging Face. Earlier checkpoints remain on GitHub Releases alongside their matching code and documentation.

| Model | Weights | Documentation |
|---|---|---|
| **NeuroChess 4 Large** (latest) | [Hugging Face](https://huggingface.co/natsu314/NeuroChess-4-Large) | [Architecture and evaluation](docs/4-large/) · [Release article (中文)](https://ddy314.github.io/myblog/posts/neurochess-4-large/) |
| NeuroChess V3 | [GitHub Releases](https://github.com/ddy314/NeuroChess/releases/tag/model-v3) | [Code and setup](https://github.com/ddy314/NeuroChess/tree/model-v3) · [Evaluation](https://github.com/ddy314/NeuroChess/blob/model-v3/docs/EVALUATION.md) |
| NeuroChess V1 | [GitHub Releases](https://github.com/ddy314/NeuroChess/releases/tag/model-v1) | [Code and setup](https://github.com/ddy314/NeuroChess/tree/model-v1) · [Evaluation](https://github.com/ddy314/NeuroChess/blob/model-v1/docs/EVALUATION.md) |

## Quick start

These commands run **NeuroChess 4 Large** with Python 3.11+. Setup guides for V3 and V1 are linked in [Model releases](#model-releases).

### Evaluate a position on CPU

Evaluate the starting position directly with the neural network:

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
python -m neurochess.predict --device cpu --model models/neurochess-4-large.pt
```

Output reports win, draw, and loss probabilities alongside legal move priors and action values. Pass `--fen "<FEN>"` to inspect any board state.

### Play over UCI

The native engine requires an NVIDIA GPU, CUDA Toolkit, TensorRT 10+, CMake 3.24+, and a C++17 compiler. Install the `tensorrt` Python package matching your local TensorRT SDK, export the INT8 plan, and build the binary:

```bash
pip install -e '.[export]'
python -m neurochess.export --model models/neurochess-4-large.pt --out models/ \
  --name neurochess-4-large-k4-int8 --loops 4 --quant int8 --verify-export
cmake -S engine -B engine/build -DTENSORRT_ROOT=/path/to/TensorRT
cmake --build engine/build -j
```

Start the UCI engine and register this command in any UCI-compatible chess GUI:

```bash
./engine/build/neurochess --engine models/neurochess-4-large-k4-int8.plan \
  --uci --history-free --batch 32 --q-prior-beta 2 --cache 32768 \
  --time -1 --simulations 2048
```

## Repository

| Directory | Contents |
|---|---|
| [`neurochess/`](neurochess/) | Transformer models, board encoding, Python evaluation, and TensorRT INT8 export |
| [`scripts/`](scripts/) | Data preparation, training, and engine match runners |
| [`engine/`](engine/) | Native C++/CUDA UCI engine, PUCT search, and TensorRT runtime |
| [`docs/`](docs/) | Architecture, training, and evaluation documentation |
| [`tests/`](tests/) | Model unit tests and UCI integration tests |

Run `pytest -q` for the model unit tests. After building the engine, pass `NEUROCHESS_PLAN=models/neurochess-4-large-k4-int8.plan pytest -q` to include native UCI tests.

Move generation uses [Disservin/chess-library](https://github.com/Disservin/chess-library) under the MIT license.
