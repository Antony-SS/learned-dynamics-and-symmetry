#!/usr/bin/env bash
set -euo pipefail

# Run all Ackermann (Stanford DDL, held-out laps) training and evaluation experiments.
# Override defaults via env vars, e.g.:
#   SEEDS="0 1" EPOCHS=30 DEVICE=cpu ./ackermann/run_experiments.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-.venv/bin/python}"
DEVICE="${DEVICE:-auto}"
SEEDS="${SEEDS:-0 1 2 3 4}"
FAMILIES=(naive quotient quotient_aug quotient_sym escnn)

EXTRA_TRAIN_ARGS=()
if [[ -n "${EPOCHS:-}" ]]; then
  EXTRA_TRAIN_ARGS+=(--epochs "$EPOCHS")
fi

echo "=== Training Ackermann models (seeds: $SEEDS, device: $DEVICE) ==="
for family in "${FAMILIES[@]}"; do
  for seed in $SEEDS; do
    echo "--- Training $family (seed $seed) ---"
    "$PYTHON" -m "ackermann.experiments.train.${family}" \
      --seed "$seed" \
      --device "$DEVICE" \
      ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"}
  done
done

echo "=== Evaluating physics baseline ==="
"$PYTHON" -m ackermann.experiments.eval.physics --device "$DEVICE"

echo "=== Evaluating trained models ==="
for family in "${FAMILIES[@]}"; do
  echo "--- Evaluating $family ---"
  "$PYTHON" -m "ackermann.experiments.eval.${family}" --all --device "$DEVICE"
done

echo "=== Done! Results saved under runs/ackermann/eval/ ==="
