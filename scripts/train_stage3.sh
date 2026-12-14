#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=output/run-v4-medium-stage3
init=(--init output/run-v4-medium-stage2/best-ema.pt)
if [[ ${1:-} == --resume ]]; then
  [[ -f "$out/last.pt" ]] || { echo "Missing $out/last.pt" >&2; exit 1; }
  init=(--resume)
elif [[ $# != 0 || -e "$out" ]]; then
  echo "Usage: bash scripts/train_stage3.sh [--resume]. Fresh runs require an unused output directory." >&2
  exit 1
fi
[[ -s data/v4-stage3/manifest.json ]] || { echo "Missing Stage 3 manifest" >&2; exit 1; }
for src in kovax_bt4 lichess_eval lichess_games chessbench syzygy_local lichess_puzzles; do
  [[ -s data/v4-stage3/$src/train-index.json ]] || { echo "Missing Stage 3 index for $src" >&2; exit 1; }
done
exec .venv/bin/python -u -m scripts.train_v4 --data data/v4-stage3 --out "$out" \
  "${init[@]}" --preset medium --loops 4 --precision fp8 --compile \
  --microbatch 64 --effective-batch 2048 --steps 6000 --warmup 150 \
  --trunk-muon-lr 0.0001 --qhead-muon-lr 0.00015 --lora-lr 0.0001 \
  --surgery-lr 0.0001 --adam-lr 0.00003 --decay-fraction 0.25 \
  --ema-decay 0.999 --strict-single-pass --validate-every 250 --save-every 500 \
  --iron-gate data/iron-gate-v4 --select-by iron_gate --seed 20261212
