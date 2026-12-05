#!/usr/bin/env bash
# Train every unicycle family over all seeds, one run at a time, then score them on test.
#
#   caffeinate -is unicycle/experiments/train/train_all_seeds.sh
#
# Env overrides: FAMILIES, SEEDS, DEVICE.
# Each run resumes from its last.pt, so a finished run exits immediately.
# Output is shown and also saved to runs/unicycle/logs/<family>_seed<k>.log
set -uo pipefail

cd "$(dirname "$0")/../../.."
FAMILIES="${FAMILIES:-naive quotient quotient_aug quotient_sym}"
SEEDS="${SEEDS:-0 1 2 3 4}"
DEVICE="${DEVICE:-auto}"
LOGS=runs/unicycle/logs
mkdir -p "$LOGS"

for family in $FAMILIES; do
  for seed in $SEEDS; do
    log="$LOGS/${family}_seed${seed}.log"
    echo "=== $family seed $seed ==="
    if ! .venv/bin/python -m "unicycle.experiments.train.$family" --seed "$seed" --device "$DEVICE" 2>&1 | tee "$log"; then
      echo "FAIL $family seed $seed (see $log)"
    fi
  done
done

echo "=== test set ==="
.venv/bin/python -m unicycle.experiments.eval.physics 2>&1 | tee "$LOGS/eval_physics.log"
for family in $FAMILIES; do
  .venv/bin/python -m "unicycle.experiments.eval.$family" --all --device "$DEVICE" 2>&1 | tee "$LOGS/eval_${family}.log"
done
echo "all runs finished"
