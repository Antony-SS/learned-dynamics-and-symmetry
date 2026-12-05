#!/usr/bin/env bash
# Train the retrained phys+res baseline and every physics + quotient quad family
# over all seeds, one run at a time.
# phys_quotient_aug trains on 4x the windows (flights + 3 mirrors): ~2.5 h per seed.
#
#   caffeinate -is quadrotor/idsia/train/train_quotient_all.sh
#
# Env overrides: FAMILIES, SEEDS, DEVICE.
# Each run resumes from its last.pt, so a finished run exits immediately.
# Output is shown and also saved to runs/quadrotor/logs/<family>_seed<k>.log
set -uo pipefail

cd "$(dirname "$0")/../../.."
FAMILIES="${FAMILIES:-phys_res_retrain phys_quotient phys_quotient_aug phys_quotient_sym}"
SEEDS="${SEEDS:-0 1 2 3 4}"
DEVICE="${DEVICE:-auto}"
LOGS=runs/quadrotor/logs
mkdir -p "$LOGS"

for family in $FAMILIES; do
  for seed in $SEEDS; do
    log="$LOGS/${family}_seed${seed}.log"
    echo "=== $family seed $seed ==="
    if ! .venv/bin/python -m "quadrotor.idsia.train.$family" --seed "$seed" --device "$DEVICE" 2>&1 | tee "$log"; then
      echo "FAIL $family seed $seed (see $log)"
    fi
  done
done
echo "all runs finished"
