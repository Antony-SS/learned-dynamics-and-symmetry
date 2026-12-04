"""Generate evaluation plots and predicted-vs-ground-truth path comparisons for Ackermann."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ackermann.experiments.data import (
    DEFAULT_ROOT,
    MIN_VX,
    STRIDE,
    _read_stanford_csv,
    _unique_csvs,
    load_split,
)
import ackermann.experiments.eval.metrics as eval_metrics
import ackermann.experiments.train.lib as train_lib
import ackermann.experiments.utils.params as params
from ackermann.experiments.eval.metrics import _windows, load_physics
from ackermann.experiments.train.lib import list_seeds, load_trained
from ackermann.experiments.utils.params import EVAL, RUNS, run_dir
from ackermann.symmetry import wrap_angle

OUT_DIR = Path(__file__).resolve().parent / "visualizations"

FAMILY_LABELS = {
    "physics": "Physics",
    "naive": "Full-State (Naive)",
    "quotient": "Quot",
    "quotient_aug": "Quot+Aug",
    "quotient_sym": "Quot+Sym",
    "escnn": "ESCNN",
}

FAMILY_COLORS = {
    "physics": "#555555",
    "naive": "#d62728",
    "quotient": "#9467bd",
    "quotient_aug": "#ff7f0e",
    "quotient_sym": "#2ca02c",
    "escnn": "#1f77b4",
}


def _best_seed(family: str) -> int:
    """Pick the seed with the lowest validation loss (the held-out val laps).

    Never selects on the test laps, so the plotted seed is not cherry-picked.
    """
    seeds = list_seeds(family)
    if not seeds:
        raise FileNotFoundError(f"No checkpoints for {family}")

    def best_val(seed: int) -> float:
        path = run_dir(family, seed) / "curve.json"
        return float(json.loads(path.read_text())["best_val"]) if path.is_file() else float("inf")

    return min(seeds, key=best_val)


@torch.no_grad()
def plot_rollout_paths(test_logs, device: torch.device) -> Path:
    """Plot 10s open-loop predicted vs ground-truth paths on the 4 longest test segments."""
    long_logs = sorted(test_logs, key=lambda l: l.n_steps, reverse=True)[:4]

    models = {"physics": load_physics(device)}
    for fam in params.TRAIN_FAMILIES:
        if not list_seeds(fam):
            continue
        seed = _best_seed(fam)
        models[fam] = load_trained(fam, seed, device=device)

    horizon_s = 10.0
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for ax, log in zip(axes, long_logs):
        h = min(int(round(horizon_s / log.dt)), log.n_steps)
        # Start ~2s into the segment so the car is mid-maneuver
        start = min(int(round(2.0 / log.dt)), max(0, log.n_steps - h))
        pose0 = torch.tensor(log.poses[start], dtype=torch.float32, device=device).unsqueeze(0)
        rates0 = torch.tensor(log.rates[start], dtype=torch.float32, device=device).unsqueeze(0)
        cmds = torch.tensor(log.commands[start : start + h], dtype=torch.float32, device=device).unsqueeze(0)
        gt = log.poses[start : start + h + 1]

        ax.plot(gt[:, 0], gt[:, 1], color="black", linewidth=2.5, label="Ground Truth", zorder=10)
        ax.scatter(gt[0, 0], gt[0, 1], color="lime", edgecolor="black", s=60, zorder=12, label="Start")

        for fam, model in models.items():
            pred = model.rollout(pose0, rates0, cmds, log.dt).cpu().squeeze(0).numpy()
            path = np.vstack([gt[0:1, :2], pred[:, :2]])
            ls = "--" if fam == "physics" else "-"
            ax.plot(
                path[:, 0],
                path[:, 1],
                linestyle=ls,
                linewidth=1.8,
                alpha=0.9,
                color=FAMILY_COLORS[fam],
                label=FAMILY_LABELS[fam],
            )

        ax.set_aspect("equal")
        ax.set_title(f"{log.name} ({h * log.dt:.1f}s rollout)", fontsize=10)
        ax.set_xlabel("posE [m]")
        ax.set_ylabel("posN [m]")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("10s Open-Loop Predicted vs. Ground-Truth Paths (Held-Out Test Sectors)", fontsize=13, y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
        frameon=True,
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    out = OUT_DIR / "rollout_paths.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def plot_error_vs_horizon(test_logs, device: torch.device) -> Path:
    """Plot position and heading MAE over 0..10s (mean +- std across seeds)."""
    pose, rates, command, target, dt, h = _windows(test_logs, 10.0, stride_s=1.0)
    t_axis = np.arange(1, h + 1) * dt

    def rollout_curves(model):
        preds = []
        for start in range(0, len(pose), 256):
            preds.append(
                model.rollout(
                    pose[start : start + 256].to(device),
                    rates[start : start + 256].to(device),
                    command[start : start + 256].to(device),
                    dt,
                ).cpu()
            )
        pred = torch.cat(preds, dim=0)
        pos_err = torch.linalg.vector_norm(pred[..., :2] - target[..., :2], dim=-1).mean(dim=0).numpy()
        hd_err = (wrap_angle(pred[..., 2] - target[..., 2]).abs().mean(dim=0).numpy()) * (180.0 / np.pi)
        return pos_err, hd_err

    fig, (ax_pos, ax_hd) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Physics
    p_pos, p_hd = rollout_curves(load_physics(device))
    ax_pos.plot(t_axis, p_pos, "--", color=FAMILY_COLORS["physics"], linewidth=2.0, label=FAMILY_LABELS["physics"])
    ax_hd.plot(t_axis, p_hd, "--", color=FAMILY_COLORS["physics"], linewidth=2.0, label=FAMILY_LABELS["physics"])

    # Learned families
    for fam in params.TRAIN_FAMILIES:
        seeds = list_seeds(fam)
        if not seeds:
            continue
        pos_runs, hd_runs = [], []
        for s in seeds:
            pe, he = rollout_curves(load_trained(fam, s, device=device))
            pos_runs.append(pe)
            hd_runs.append(he)
        pos_arr = np.stack(pos_runs)
        hd_arr = np.stack(hd_runs)

        for ax, arr in ((ax_pos, pos_arr), (ax_hd, hd_arr)):
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ax.plot(t_axis, mean, color=FAMILY_COLORS[fam], linewidth=2.0, label=FAMILY_LABELS[fam])
            ax.fill_between(t_axis, mean - std, mean + std, color=FAMILY_COLORS[fam], alpha=0.15)

    ax_pos.set_title("Position MAE vs. Horizon (Test Sectors)")
    ax_pos.set_xlabel("Horizon [s]")
    ax_pos.set_ylabel("Position MAE [m]")
    ax_pos.grid(True, alpha=0.3)

    ax_hd.set_title("Heading MAE vs. Horizon (Test Sectors)")
    ax_hd.set_xlabel("Horizon [s]")
    ax_hd.set_ylabel("Heading MAE [deg]")
    ax_hd.grid(True, alpha=0.3)
    ax_hd.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    out = OUT_DIR / "error_vs_horizon.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_summary_bars() -> Path:
    """Plot 1s / 5s / 10s bar comparison from saved eval JSONs."""
    horizons = ["1s", "5s", "10s"]
    families = [
        fam
        for fam in params.FAMILIES
        if (fam == "physics" and (EVAL / "physics" / "seed_0" / "test.json").is_file())
        or (fam != "physics" and (EVAL / fam / "summary.json").is_file())
    ]

    fig, (ax_pos, ax_hd) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(horizons))
    width = 0.75 / max(len(families), 1)

    for i, fam in enumerate(families):
        pos_m, pos_s, hd_m, hd_s = [], [], [], []
        if fam == "physics":
            d = json.loads((EVAL / "physics" / "seed_0" / "test.json").read_text())
            for h in horizons:
                pos_m.append(d[h]["position_mae"])
                pos_s.append(0.0)
                hd_m.append(d[h]["heading_mae"] * 180.0 / np.pi)
                hd_s.append(0.0)
        else:
            d = json.loads((EVAL / fam / "summary.json").read_text())
            for h in horizons:
                pos_m.append(d[h]["position_mae"]["mean"])
                pos_s.append(d[h]["position_mae"]["std"])
                hd_m.append(d[h]["heading_mae"]["mean"] * 180.0 / np.pi)
                hd_s.append(d[h]["heading_mae"]["std"] * 180.0 / np.pi)

        offset = (i - (len(families) - 1) / 2.0) * width
        ax_pos.bar(x + offset, pos_m, width, yerr=pos_s, capsize=3, color=FAMILY_COLORS[fam], label=FAMILY_LABELS[fam])
        ax_hd.bar(x + offset, hd_m, width, yerr=hd_s, capsize=3, color=FAMILY_COLORS[fam], label=FAMILY_LABELS[fam])

    for ax, ylabel, title in (
        (ax_pos, "Position MAE [m]", "Test Position MAE (Mean ± Std)"),
        (ax_hd, "Heading MAE [deg]", "Test Heading MAE (Mean ± Std)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(horizons)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)

    ax_hd.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = OUT_DIR / "summary_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves() -> Path:
    """Plot validation loss vs epoch for the learned families."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for fam in params.TRAIN_FAMILIES:
        curves = sorted((RUNS / fam).glob("seed_*/curve.json"))
        if not curves:
            continue
        vals = []
        epochs = None
        for c in curves:
            rows = json.loads(c.read_text())["curve"]
            epochs = [r["epoch"] for r in rows]
            vals.append([r["val"] for r in rows])
        arr = np.asarray(vals, dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax.plot(epochs, mean, color=FAMILY_COLORS[fam], linewidth=2.0, label=FAMILY_LABELS[fam])
        ax.fill_between(epochs, mean - std, mean + std, color=FAMILY_COLORS[fam], alpha=0.15)

    ax.set_title("Validation Loss on Held-Out Validation Sectors (5s xyyaw, Mean ± Std)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "training_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


SPLIT_COLORS = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#d62728"}


def plot_dataset_split(train, val, test) -> Path:
    """(a) every lap on the track map by split, (b) speed along the laps,
    (c) steering-angle distribution per split. Needs no checkpoints.

    Gray is logged driving that is not used (``v_x ≤ MIN_VX``).
    """
    raw_x, raw_y = [], []
    for path in _unique_csvs(DEFAULT_ROOT):
        frame = _read_stanford_csv(path).iloc[::STRIDE]
        raw_x.append(frame["posE_m"].to_numpy(dtype=float))
        raw_y.append(frame["posN_m"].to_numpy(dtype=float))
    raw_x, raw_y = np.concatenate(raw_x), np.concatenate(raw_y)

    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 1.1))
    ax_split = fig.add_subplot(grid[0])
    ax_speed = fig.add_subplot(grid[1], sharex=ax_split, sharey=ax_split)
    ax_steer = fig.add_subplot(grid[2])
    for ax in (ax_split, ax_speed):
        ax.scatter(raw_x, raw_y, s=0.5, color="#cccccc", linewidths=0, rasterized=True, zorder=1)
        ax.set_aspect("equal")
        ax.set_xlabel("posE [m]")
        ax.grid(True, alpha=0.3)
    ax_split.set_ylabel("posN [m]")

    splits = (("train", train), ("val", val), ("test", test))
    bins = np.linspace(-35.0, 35.0, 141)
    for z, (name, logs) in enumerate(splits):
        minutes = sum(log.n_steps * log.dt for log in logs) / 60.0
        n_laps = len({log.path for log in logs})
        label = f"{name}: {n_laps} laps, {minutes:.1f} min"
        for k, log in enumerate(logs):
            ax_split.plot(
                log.poses[:, 0], log.poses[:, 1], color=SPLIT_COLORS[name], linewidth=0.8, alpha=0.7,
                zorder=4 + z, label=label if k == 0 else None,
            )
        steer_deg = np.degrees(np.concatenate([log.commands[:, 0] for log in logs]))
        ax_steer.hist(steer_deg, bins=bins, density=True, histtype="step", linewidth=1.6,
                      color=SPLIT_COLORS[name], label=label)
    ax_split.plot([], [], color="#cccccc", linewidth=3, label=f"unused (v_x ≤ {MIN_VX:g} m/s)")
    ax_split.legend(loc="best", fontsize=8, framealpha=0.9)
    ax_split.set_title("Stratified track sectors (train / val / test)", fontsize=10)

    used = train + val + test
    xy = np.concatenate([log.poses[:-1, :2] for log in used])
    speed = np.concatenate([log.rates[:, 0] for log in used])
    points = ax_speed.scatter(xy[:, 0], xy[:, 1], c=speed, s=1.0, cmap="viridis", linewidths=0, rasterized=True, zorder=4)
    fig.colorbar(points, ax=ax_speed, shrink=0.7, label="v_x [m/s]")
    ax_speed.set_title("Speed along the used laps", fontsize=10)

    ax_steer.set_yscale("log")
    ax_steer.set_xlabel("road-wheel steering angle δ [deg]")
    ax_steer.set_ylabel("density")
    ax_steer.set_title("Steering coverage per split", fontsize=10)
    ax_steer.grid(True, alpha=0.3)
    ax_steer.legend(fontsize=8)

    out = OUT_DIR / "dataset_split.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def _set_runs_dir(runs_dir: Path) -> None:
    global RUNS, EVAL
    resolved = runs_dir.resolve()
    eval_dir = resolved / "eval"
    RUNS = params.RUNS = train_lib.RUNS = eval_metrics.RUNS = resolved
    EVAL = params.EVAL = eval_metrics.EVAL = eval_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Ackermann figures")
    parser.add_argument("--dataset-only", action="store_true", help="only the track map (needs no checkpoints)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS, help="runs directory (default: runs/ackermann)")
    args = parser.parse_args()
    _set_runs_dir(args.runs_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    train, val, test_logs = load_split()

    print("Generating plots...")
    print(" ->", plot_dataset_split(train, val, test_logs))
    if args.dataset_only:
        return
    print(" ->", plot_rollout_paths(test_logs, device))
    print(" ->", plot_error_vs_horizon(test_logs, device))
    print(" ->", plot_summary_bars())
    print(" ->", plot_training_curves())


if __name__ == "__main__":
    main()
