# NeuroChess

<p align="center">
  <img src="docs/assets/mascot.png" alt="NeuroChess mascot" width="440">
</p>
<p align="center"><em>“What do you mean, just calculate harder?”</em></p>

NeuroChess V3 is a chess engine built around a 155.5M-parameter Transformer and PUCT tree search. It encodes the 64 board squares as tokens, evaluates all legal moves in a single forward pass with policy, action-value, and win/draw/loss heads, and searches through a native C++/CUDA engine with INT8 TensorRT inference over UCI.

[Download the model](https://github.com/ddy314/NeuroChess/releases/tag/model-v3) · [Model and engine](docs/MODEL.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md)

[**EvilChess**](https://github.com/dongxuelian2/EvilChess): 0 trainable parameters, unlimited faith in alpha–beta. Apparently, training is a skill issue.

## Architecture

| Component | Design |
|---|---|
| Backbone | 16-layer pre-norm Transformer (896 channels, 14 heads, 155.5M parameters) |
| Input | Side-to-move square tokens (64 squares), position metadata, and legal move IDs |
| Policy head | Scores every legal move simultaneously from source, destination, and promotion embeddings |
| Action-value head | Cross-attends each legal move to the board to predict a 128-bin value distribution over `[-1, 1]` |
| Value head | Predicts win, draw, and loss probabilities for the side to move |
| Search | Batched C++ PUCT with Q-guided priors, LRU evaluation cache, and subtree reuse |
| Runtime | C++17, CUDA Graphs, TensorRT INT8, and UCI |

During search, the C++ engine folds per-move action-value predictions into the search priors (`--q-prior-beta`), batches uncached leaf positions with virtual loss, runs INT8 TensorRT inference via CUDA Graphs, and reuses the surviving search subtree across consecutive moves.

## Results

In 64-game color-paired matches against Stockfish 18 (1 thread, 64 MB hash, full strength):

| NeuroChess simulations / move | Stockfish 18 nodes / move | NeuroChess score | Estimated equivalence |
|---:|---:|---:|---:|
| 2,048 | 1,000 / 2,000 / 4,000 / 8,000 | 90.6% / 87.5% / 70.3% / 44.5% | ~6,906 nodes / move |
| 4,096 | 16,000 / 64,000 | 30.5% / 26.6% | < 16,000 nodes / move |
| 8,192 | 64,000 | 24.2% | < 64,000 nodes / move |

See [Evaluation](docs/EVALUATION.md) for the full match breakdown and calibrated reference scores.

## Quick start

### Evaluate a position

Requires Python 3.11 or later and the V3 checkpoint, `neurochess-v3.pt`. Place the checkpoint in `models/`.

```bash
git clone https://github.com/ddy314/NeuroChess.git
cd NeuroChess
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
mkdir -p models
curl -L -o models/neurochess-v3.pt \
  https://github.com/ddy314/NeuroChess/releases/download/model-v3/neurochess-v3.pt
python -m neurochess.predict --model models/neurochess-v3.pt
```

This evaluates the starting position with the network (no search) and prints the side-to-move win/draw/loss probabilities along with each top move's prior probability and expected action value `Q`. Pass `--fen '<FEN>'` for another position or `--device cpu` to run on CPU.

### Play over UCI

The native engine requires an NVIDIA GPU, CUDA Toolkit, TensorRT 10+, CMake 3.24+, and a C++17 compiler. Install the `tensorrt` Python package matching your local TensorRT SDK, then export the TensorRT plan and build the engine on the target machine:

```bash
pip install -e '.[export]'
python -m neurochess.export --model models/neurochess-v3.pt --out models/ --name neurochess-v3-int8
cmake -S engine -B engine/build -DTENSORRT_ROOT=/path/to/TensorRT
cmake --build engine/build -j
```

Launch the UCI engine:

```bash
./engine/build/neurochess --engine models/neurochess-v3-int8.plan \
  --uci --history-free --batch 16 --q-prior-beta 2 --cache 32768 \
  --time -1 --simulations 8192
```

Register this command in any UCI-compatible chess GUI. See [Model and engine](docs/MODEL.md) for architecture, quantization, and search details.

## Repository

| Directory | Contents |
|---|---|
| [`neurochess/`](neurochess/) | Transformer model, board encoding, Python evaluation, and TensorRT INT8 export |
| [`engine/`](engine/) | Native C++/CUDA UCI engine, PUCT search, and TensorRT runtime |
| [`docs/`](docs/) | Architecture, training, and evaluation documentation |
| [`tests/`](tests/) | Model unit tests and UCI integration tests |

Run `pytest -q` for the model tests. To include native UCI tests with V3, run `NEUROCHESS_PLAN=models/neurochess-v3-int8.plan pytest -q` after building the engine.

Move generation uses [Disservin/chess-library](https://github.com/Disservin/chess-library) under the MIT license.
