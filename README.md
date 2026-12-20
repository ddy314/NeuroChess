# NeuroChess

NeuroChess is a chess engine that combines Transformer models with PUCT tree search. The network evaluates the position and ranks legal moves. The search uses those predictions to decide which lines to explore.

You can inspect a position in Python, run the C++/CUDA engine in a UCI chess GUI, or use the training and evaluation tools to compare models.

**Latest model · [NeuroChess 4 Large](docs/4-large/)** — [Download weights](https://huggingface.co/natsu314/NeuroChess-4-Large) · [Quick start](#quick-start) · [All releases](#model-releases)

On an RTX 4060 Laptop GPU, 4 Large evaluates a single position in **1.381 ms** (median, TensorRT INT8) and processes **7,178 positions/s** at batch size 32. It scored **61.7%** against V3 over 64 games at 2,048 simulations per move. [See performance measurements](docs/4-large/#inference-and-search).

<p align="center">
  <img src="docs/assets/mascot.png" alt="NeuroChess mascot" width="440">
</p>
<p align="center"><em>“What do you mean, just calculate harder?”</em></p>

## Model releases

The latest weights are on Hugging Face. GitHub Releases hosts the earlier checkpoints. Each older version links to the code and instructions published with that model.

| Model | Weights | Documentation |
|---|---|---|
| **NeuroChess 4 Large** (latest) | [Hugging Face](https://huggingface.co/natsu314/NeuroChess-4-Large) | [Architecture and evaluation](docs/4-large/) · [Release article (中文)](https://ddy314.github.io/myblog/posts/neurochess-4-large/) |
| NeuroChess V3 | [GitHub Releases](https://github.com/ddy314/NeuroChess/releases/tag/model-v3) | [Code and setup](https://github.com/ddy314/NeuroChess/tree/model-v3) · [Evaluation](https://github.com/ddy314/NeuroChess/blob/model-v3/docs/EVALUATION.md) |
| NeuroChess V1 | [GitHub Releases](https://github.com/ddy314/NeuroChess/releases/tag/model-v1) | [Code and setup](https://github.com/ddy314/NeuroChess/tree/model-v1) · [Evaluation](https://github.com/ddy314/NeuroChess/blob/model-v1/docs/EVALUATION.md) |

## Quick start

The examples below use **NeuroChess 4 Large** and Python 3.11+. For V3 or V1, use the setup instructions linked in [Model releases](#model-releases).

### Evaluate a position on CPU

This example evaluates the starting position without tree search.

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

The output includes win, draw and loss probabilities, move priors and action values. Pass `--fen "<FEN>"` to evaluate another position.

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

## Repository

| Directory | Contents |
|---|---|
| [`neurochess/`](neurochess/) | Transformer model, board encoding, Python evaluation, and TensorRT INT8 export |
| [`scripts/`](scripts/) | Data preparation, training, and engine matches |
| [`engine/`](engine/) | Native C++/CUDA UCI engine, PUCT search, and TensorRT runtime |
| [`docs/`](docs/) | Architecture, training, and evaluation documentation |
| [`tests/`](tests/) | Model unit tests and UCI integration tests |

Run `pytest -q` for the model tests. To include native UCI tests with a local engine plan, run `NEUROCHESS_PLAN=models/neurochess-4-large-k4-int8.plan pytest -q` after building the engine.

Move generation uses [Disservin/chess-library](https://github.com/Disservin/chess-library) under the MIT license.
