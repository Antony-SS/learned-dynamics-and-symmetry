# Learning dynamics

Incorporating continuous and morphological symmetries of the body for learned robot dynamics.  This repository accompanies the paper available [HERE - Add Link].  

The repository is broken down by robot platform, with a folder for each.  Currently we have code and data for:

- Quadrotors
- Differentiable Drive Unicycle Robots

We evaluate and train only on real robot data and each platform comes with an associated dataset.

## Setup

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). From this directory:

```bash
uv sync
source .venv/bin/activate
```

That creates `.venv`, installs the lockfile (`uv.lock`), and installs this repo editable. Dependencies are pinned in `uv.lock` from `pyproject.toml` (numpy, torch, matplotlib, pandas, plotly, pillow, jupyter, requests).

IDSIA Melon CSVs (git + git-lfs):

```bash
# macOS: brew install git-lfs && git lfs install
uv run python -m quadrotor.idsia.data.fetch
```

Unicycle Robotarium logs are not in this repo. Download the [Robotarium dataset](https://drive.google.com/drive/folders/1clnovbZEz0lmSBDjoV2VMztKRxhU-Eog?usp=drive_link) and use **robot 11 `standard_collections`**. The loader expects that folder at

`../robotarium-capstone-data/single_robots/data_robot_11/standard_collections`.

`runs/` is gitignored. Train locally, or copy someone else's `runs/quadrotor` / `runs/unicycle` checkpoints.

## Layout

- `unicycle`: SE(2) geometry and dynamics wrappers. Robotarium experiments live in `unicycle/experiments/`.
- `quadrotor/flight.py` and `quadrotor/geometry.py`: `PreparedFlight` and SO(3) / kinematics.
- `quadrotor/idsia`: Busetto et al. Crazyflie sys-id.
- `ackermann`: car dynamics on the Stanford DDL dataset (`uv run python -m ackermann.data.fetch`). Experiments live in `ackermann/experiments/`.

## Run

```bash
uv run python -m quadrotor.idsia.train.sym_quad_dynamics --seed 0
uv run python -m quadrotor.idsia.visualizations.interactive
uv run python -m unicycle.experiments.interactive
```

Open `unicycle/experiments/train/train.ipynb` or `quadrotor/idsia/train/train.ipynb` with the `.venv` kernel.

## Evaluation & Figures (from `runs.zip`)

To reproduce the evaluation plots from the pre-trained checkpoints in `runs.zip` without retraining, unzip `runs.zip` from the repository root (this populates `runs/ackermann`, `runs/quadrotor`, and `runs/unicycle`):

```bash
unzip runs.zip
```

Then generate the MAE-vs-horizon figures (`figures/*.png` and `figures/*.pdf`) and summary JSONs (`results/`):

```bash
# Quadrotor (Melon test set; requires `quadrotor.idsia.data.fetch` first)
uv run python -m quadrotor.idsia.eval.mae_vs_horizon --rerun

# Unicycle (Robotarium test set; requires Robotarium data at `../robotarium-capstone-data/...`)
uv run python -m unicycle.experiments.eval.mae_vs_horizon --rerun

# Ackermann (Stanford DDL stratified sectors; requires `ackermann.data.fetch` first)
uv run python -m ackermann.experiments.eval.mae_vs_horizon --rerun
```

Once `results/*_mae_vs_h.json` exists, re-running without `--rerun` redraws the figures immediately from the cached JSON. For additional Ackermann plots (10 s rollout paths, spatial error heatmaps, and curvature/speed breakdowns under `ackermann/experiments/visualizations/`):

```bash
uv run python -m ackermann.experiments.viz
```

The IDSIA benchmark is from Busetto et al., *Control Engineering Practice* 172 (2026), 106871.

## License

MIT, see [LICENSE](LICENSE).
