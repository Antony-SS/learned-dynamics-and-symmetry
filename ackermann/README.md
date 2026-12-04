# Ackermann dynamics

A full-size car (VW Golf, wheelbase 2.63 m) from the Stanford DDL Vehicle Dynamics Dataset ([purl.stanford.edu/hh613qz0317](https://purl.stanford.edu/hh613qz0317)). Same five model families and the same open-loop trainer as [`unicycle/experiments`](../unicycle/experiments/), adapted to car states and controls.

```bash
uv run python -m ackermann.data.fetch          # ~410 MB of CSVs into ackermann/data/stanford-ddl-benchmark/
./ackermann/run_experiments.sh                 # train every family over seeds 0–4, then score on test
```

Single runs: `python -m ackermann.experiments.train.<family> --seed k` and `python -m ackermann.experiments.eval.<family> --all`. Plots: `python -m ackermann.experiments.viz`. Checkpoints go to `runs/ackermann/<family>/seed_k/`, test metrics to `runs/ackermann/eval/<family>/`.

## Data and split

- **Rate:** logged at 200 Hz, subsampled ×10 to 20 Hz (`dt ≈ 0.05 s`). Duplicate CSVs in the deposit are dropped by content hash.
- **Segments:** contiguous stretches with `v_x > 1 m/s` and at least 6 s long.
- **Split (held-out laps):** each of the 20 unique logs is about one lap of the track (100–120 s). Whole logs go to one split. Sorted by path, log `i` is **test** if `i % 5 == 4`, **val** if `i % 5 == 2`, and **train** otherwise. That gives 12 / 4 / 4 laps (25.3 / 6.1 / 7.3 min), with October and November sessions in every split.

Every split covers the whole track at the same speeds and steering angles. The 95th percentile of `|δ|` is 8.8° / 9.1° / 9.5° (train / val / test), and the training laps cover the test laps' full steering range. `python -m ackermann.experiments.viz --dataset-only` draws the laps by split, by speed, and the steering histogram per split.

An earlier version cut the track spatially (North for train/val, South for test). That left the training data without the South hairpins: test steered about 2× harder than train at the 95th percentile and braked 3× as often. So it measured extrapolation to unseen corners rather than dynamics on an unseen lap.

## State and controls

- **State:** pose `(x, y, θ)` in SE(2) and body rates `(v_x, v_y, ω)`. Heading is the dataset's yaw (north-referenced) plus π/2, so θ is measured counter-clockwise from east.
- **Controls:** road-wheel steering angle `δ`, throttle command (%), and mean brake pressure over the four wheels (bar).

## One step, in tangent space

Every model produces a tangent increment `ξ = (ρ_x, ρ_y, φ, Δv_x, Δv_y, Δω)`: the body twist times `dt` (in se(2)) plus the change in body rates. The physics model and the network each output one, they are **added in that vector space**, and the sum is integrated once:

```
ξ      = ξ_phys(rates, controls) + ξ_net(features)
pose'  = pose · Exp(ρ_x, ρ_y, φ)          # exact SE(2) exponential (circular arc)
rates' = rates + (Δv_x, Δv_y, Δω)
```

- **No physics:** `physics` alone is `ξ_net = 0`.
- **Correction starts at zero:** the network's output layer is zero-initialized, so every learned model starts as the physics baseline and learns only a correction.
- **Pose-free physics:** `ξ_phys` never depends on pose, so it is SE(2)-invariant by construction.
- **The mirror acts linearly on `ξ` and commutes with `Exp`:** a mirror-equivariant `ξ_net` keeps the whole step equivariant.

This differs from the quadrotor on purpose. There, IDSIA's physics outputs a next world state, so we kept their RK4 and composed our correction after it to reproduce their baseline exactly. Here we own the physics, so physics and correction share the tangent space.

## Symmetry

- **Continuous (SE(2)):** the quotient drops `(x, y, θ)`, leaving the 6-D `(v_x, v_y, ω, δ, throttle, brake)`.
- **Morphological (Z₂, left–right mirror):** `v_y`, `ω`, `δ` flip sign in the input. `Δy`, `Δθ`, `Δv_y`, `Δω` flip sign in the output. Everything else is unchanged.
- **`SymmetricQuotientMLP`:** averages the network over both mirror images, which makes it exactly equivariant. `symmetrize_feature_stats` keeps the feature normalization mirror-invariant (see the unicycle README, *Normalization*).

## Families

| family         | input                              | notes                                                                |
| -------------- | ---------------------------------- | -------------------------------------------------------------------- |
| `physics`      | `v_x`, `δ`, throttle, brake        | calibrated bicycle, 4 constants fit on train, no network             |
| `naive`        | world 9-D `(x, y, θ, rates, controls)` | physics + unconstrained MLP correction                           |
| `quotient`     | quotient 6-D                       | physics + unconstrained MLP correction                               |
| `quotient_aug` | quotient 6-D                       | same as `quotient`, trained on train logs plus their mirror images   |
| `quotient_sym` | quotient 6-D                       | physics + Z₂-averaged MLP correction, exactly mirror-equivariant     |
| `escnn`        | quotient 6-D                       | physics + C₂-equivariant steerable MLP (`EscnnQuotientMLP`)          |

All five learned models share the same frozen physics (fit on the unmirrored train logs) and differ only in the correction network and its input.

### Physics baseline

A bicycle model with two corrections that matter at track speed (mean `v_x` ≈ 23 m/s):

- **Yaw rate with understeer:** `ω = v_x tan δ / (L + K v_x²)`. The kinematic bicycle (`K = 0`) overpredicts the measured yaw rate by about 2× at these speeds.
- **Speed:** `v̇_x = a · throttle − b · brake − c`, so the speed responds to the pedals instead of being held constant. A `v²` drag term fit to zero, so it is left out.
- **Tangent increment:** `ξ_phys = (v_x dt, 0, ω dt, v̇_x dt, −v_y, ω(v_x') − ω)`. The pose follows the arc for the twist `(v_x, 0, ω)` with no sideslip. The rates move to the model's values at the new speed.

`PhysicsBicycle.fit` sets `K` (grid search on yaw-rate error) and `(a, b, c)` (least squares on finite-difference acceleration) from the **train** laps only. The values are written to `runs/ackermann/physics/params.json`. On the current split, K ≈ 0.0058 s²/m, a ≈ 0.019 m/s² per % throttle, b ≈ 0.23 m/s² per bar, c ≈ 0.28 m/s². Both laws commute with the left–right mirror.

| test MAE (m / rad)               | 1 s           | 5 s          | 10 s         |
| -------------------------------- | ------------- | ------------ | ------------ |
| kinematic bicycle, constant speed | 3.27 / 0.218 | 53.2 / 1.02  | 151.1 / 1.45 |
| calibrated bicycle (`physics`)   | 0.73 / 0.040  | 13.2 / 0.15  | 38.4 / 0.24  |

## Results (seed 0, preliminary)

Test MAE in m / rad on the 4 held-out laps. The windows start at every step. The 10 s column uses 4 of the 5 test segments, because one is exactly 10 s long. **full** is averaged along each whole segment.

| family         | 1 s          | 5 s         | 10 s        | full        | best val (epoch) |
| -------------- | ------------ | ----------- | ----------- | ----------- | ---------------- |
| `physics`      | 0.73 / 0.040 | 13.2 / 0.15 | 38.4 / 0.24 | 130 / 0.66  | n/a              |
| `naive`        | 0.86 / 0.017 | 7.7 / 0.053 | 20.1 / 0.083 | 126 / 0.58 | 33.4 (3)         |
| `quotient`     | 0.68 / 0.017 | 6.0 / 0.056 | 16.6 / 0.097 | 97 / 0.33  | 13.5 (24)        |
| `quotient_aug` | 0.71 / 0.019 | 6.4 / 0.060 | 16.8 / 0.102 | 95 / 0.23  | 13.8 (26)        |
| `quotient_sym` | **0.62** / 0.017 | 6.4 / 0.053 | 17.0 / 0.094 | **85** / 0.24 | 14.1 (26) |

One seed only. The gaps among the three quotient models are within what seed noise is likely to be, so run all five seeds before reading anything into their order.

## Training

Adam, learning rate 1e-3 cosine-annealed to 1e-5 over 30 epochs, batch 256. The loss is open-loop xyyaw over 5 s windows (100 steps), with training windows starting every 0.25 s. Heading error is weighted by a 20 m length. The checkpoint kept is the epoch with the lowest validation loss. Test reports position and heading MAE at the end of 1 s, 5 s and 10 s windows started at every step, and averaged along each full segment of the test laps.
