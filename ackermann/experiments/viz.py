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
from ackermann.experiments.eval.mae_vs_horizon import _load_model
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
    "escnn": "E-CNN",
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
    for fam in ("naive", "quotient", "quotient_aug", "quotient_sym", "escnn"):
        if not (RUNS / fam).is_dir():
            continue
        seed = _best_seed(fam)
        models[fam] = _load_model(fam, seed, device)

    horizon_s = 10.0
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), layout="constrained")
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
        lap_label = Path(log.path).stem
        ax.set_title(f"{lap_label} ({h * log.dt:.1f}s rollout)", fontsize=10, pad=8)
        ax.set_xlabel("posE [m]")
        ax.set_ylabel("posN [m]")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("10s Open-Loop Predicted vs. Ground-Truth Paths (Held-Out Test Sectors)", fontsize=13)
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        frameon=True,
        fontsize=9,
    )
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
    for fam in ("naive", "quotient", "quotient_aug", "quotient_sym"):
        seeds = list_seeds(fam)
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
    families = ["physics", "naive", "quotient", "quotient_aug", "quotient_sym"]

    fig, (ax_pos, ax_hd) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(horizons))
    width = 0.15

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
    """Plot validation loss vs epoch for the 4 learned families."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for fam in ("naive", "quotient", "quotient_aug", "quotient_sym"):
        curves = sorted((RUNS / fam).glob("seed_*/curve.json"))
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


@torch.no_grad()
def plot_error_heatmaps(
    logs,
    device: torch.device,
    horizon_s: float = 5.0,
    *,
    prefix: str = "error_heatmap",
    scope_label: str = "Test Sectors",
) -> tuple[Path, Path]:
    """Spatial heatmaps of ``horizon_s`` endpoint position error:
    (1) averaged across all 5 methods, and (2) one panel per method.
    """
    pose, rates, command, target, dt, _h = _windows(logs, horizon_s, stride_s=0.25)
    xy = pose[:, :2].numpy()

    # Background track outline
    bg_x, bg_y = [], []
    for path in _unique_csvs(DEFAULT_ROOT)[:3]:
        frame = _read_stanford_csv(path).iloc[::STRIDE]
        bg_x.append(frame["posE_m"].to_numpy(dtype=float))
        bg_y.append(frame["posN_m"].to_numpy(dtype=float))
    bg_x, bg_y = np.concatenate(bg_x), np.concatenate(bg_y)

    def window_pos_err(model) -> np.ndarray:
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
        return torch.linalg.vector_norm(pred[:, -1, :2] - target[:, -1, :2], dim=-1).numpy()

    families = ["physics", "naive", "quotient", "quotient_aug", "quotient_sym"]
    err_by_fam: dict[str, np.ndarray] = {}
    err_by_fam["physics"] = window_pos_err(load_physics(device))
    for fam in ("naive", "quotient", "quotient_aug", "quotient_sym"):
        runs = [window_pos_err(load_trained(fam, s, device=device)) for s in list_seeds(fam)]
        err_by_fam[fam] = np.mean(runs, axis=0)

    overall = np.mean(list(err_by_fam.values()), axis=0)
    vmax_all = float(np.percentile(overall, 98))

    # 1. Overall heatmap across all methods
    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    ax.scatter(bg_x, bg_y, s=0.5, color="#dddddd", linewidths=0, rasterized=True, zorder=1)
    sc = ax.scatter(
        xy[:, 0], xy[:, 1], c=overall, cmap="inferno", vmin=0.0, vmax=vmax_all,
        s=6, alpha=0.85, linewidths=0, rasterized=True, zorder=3,
    )
    fig.colorbar(sc, ax=ax, shrink=0.75, label=f"{horizon_s:g}s Position Error [m]")
    ax.set_aspect("equal")
    ax.set_title(f"Mean {horizon_s:g}s Error Across All Methods ({scope_label})")
    ax.set_xlabel("posE [m]")
    ax.set_ylabel("posN [m]")
    ax.grid(True, alpha=0.3)
    out_overall = OUT_DIR / f"{prefix}_overall.png"
    fig.savefig(out_overall, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Per-method heatmaps with shared color scale
    all_errs = np.concatenate(list(err_by_fam.values()))
    vmax_fam = float(np.percentile(all_errs, 98))
    fig, axes = plt.subplots(1, len(families), figsize=(21, 5.5), sharex=True, sharey=True)
    for ax, fam in zip(axes, families):
        ax.scatter(bg_x, bg_y, s=0.4, color="#dddddd", linewidths=0, rasterized=True, zorder=1)
        sc = ax.scatter(
            xy[:, 0], xy[:, 1], c=err_by_fam[fam], cmap="inferno", vmin=0.0, vmax=vmax_fam,
            s=5, alpha=0.85, linewidths=0, rasterized=True, zorder=3,
        )
        ax.set_aspect("equal")
        ax.set_title(f"{FAMILY_LABELS[fam]}\nmean {err_by_fam[fam].mean():.2f} m", fontsize=10)
        ax.set_xlabel("posE [m]")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("posN [m]")
    fig.subplots_adjust(right=0.93, wspace=0.08)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.012, 0.7])
    fig.colorbar(sc, cax=cbar_ax, label=f"{horizon_s:g}s Position Error [m]")
    fig.suptitle(f"{horizon_s:g}s Open-Loop Position Error by Method ({scope_label}, Mean over Seeds)", fontsize=12, y=0.98)
    out_by_method = OUT_DIR / f"{prefix}_by_method.png"
    fig.savefig(out_by_method, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return out_overall, out_by_method


@torch.no_grad()
def plot_regime_breakdown(test_logs, device: torch.device, horizon_s: float = 5.0) -> Path:
    """Plot 5s position and heading MAE binned by (left) mean |steering| quintile
    and (right) mean speed v_x quintile, mean +- std over seeds (like Fig. 3 in the paper).
    """
    pose, rates, command, target, dt, _h = _windows(test_logs, horizon_s, stride_s=0.25)

    # Compute per-window regime metrics over the rollout horizon
    # command: (N, H, 3) -> steer is index 0; rates is only initial, so use |steer| and |dtheta|/dt or speed from target poses
    mean_steer_deg = np.degrees(command[..., 0].abs().mean(dim=-1).numpy())
    # Approximate window mean speed from ground-truth pose displacements
    disp = torch.linalg.vector_norm(target[:, 1:, :2] - target[:, :-1, :2], dim=-1) / dt
    mean_speed = disp.mean(dim=-1).numpy()

    def window_errors(model) -> tuple[np.ndarray, np.ndarray]:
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
        pos_err = torch.linalg.vector_norm(pred[:, -1, :2] - target[:, -1, :2], dim=-1).numpy()
        hd_err = np.degrees(wrap_angle(pred[:, -1, 2] - target[:, -1, 2]).abs().numpy())
        return pos_err, hd_err

    families = ["physics", "naive", "quotient", "quotient_aug", "quotient_sym"]
    pos_by_fam: dict[str, np.ndarray] = {}
    hd_by_fam: dict[str, np.ndarray] = {}
    pos_by_fam["physics"], hd_by_fam["physics"] = window_errors(load_physics(device))
    for fam in ("naive", "quotient", "quotient_aug", "quotient_sym"):
        runs = [window_errors(load_trained(fam, s, device=device)) for s in list_seeds(fam)]
        pos_by_fam[fam] = np.stack([r[0] for r in runs])  # (S, N)
        hd_by_fam[fam] = np.stack([r[1] for r in runs])   # (S, N)

    n_bins = 5
    steer_edges = np.quantile(mean_steer_deg, np.linspace(0, 1, n_bins + 1))
    speed_edges = np.quantile(mean_speed, np.linspace(0, 1, n_bins + 1))
    steer_bin = np.clip(np.digitize(mean_steer_deg, steer_edges[1:-1]), 0, n_bins - 1)
    speed_bin = np.clip(np.digitize(mean_speed, speed_edges[1:-1]), 0, n_bins - 1)

    steer_labels = [f"Q{b+1}\n{steer_edges[b]:.1f}–{steer_edges[b+1]:.1f}°" for b in range(n_bins)]
    speed_labels = [f"Q{b+1}\n{speed_edges[b]:.0f}–{speed_edges[b+1]:.0f}" for b in range(n_bins)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    xs = np.arange(n_bins)

    for col, (bins, xlabels, xlabel) in enumerate((
        (steer_bin, steer_labels, "Mean |steering| quintile [deg]"),
        (speed_bin, speed_labels, "Mean speed quintile [m/s]"),
    )):
        for row, (err_dict, ylabel) in enumerate((
            (pos_by_fam, f"{horizon_s:g}s Position MAE [m]"),
            (hd_by_fam, f"{horizon_s:g}s Heading MAE [deg]"),
        )):
            ax = axes[row, col]
            for fam in families:
                arr = err_dict[fam]
                ls = "--" if fam == "physics" else "-"
                marker = "o" if fam != "physics" else "s"
                if arr.ndim == 1:
                    vals = [arr[bins == b].mean() for b in range(n_bins)]
                    ax.plot(xs, vals, linestyle=ls, marker=marker, markersize=5, linewidth=2.0,
                            color=FAMILY_COLORS[fam], label=FAMILY_LABELS[fam])
                else:
                    # (S, N) -> per-seed mean in each bin -> mean +- std across seeds
                    seed_vals = np.array([[arr[s, bins == b].mean() for b in range(n_bins)] for s in range(arr.shape[0])])
                    m = seed_vals.mean(axis=0)
                    sd = seed_vals.std(axis=0)
                    ax.plot(xs, m, linestyle=ls, marker=marker, markersize=5, linewidth=2.0,
                            color=FAMILY_COLORS[fam], label=FAMILY_LABELS[fam])
                    ax.fill_between(xs, m - sd, m + sd, color=FAMILY_COLORS[fam], alpha=0.15)
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels, fontsize=8.5)
            ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel(xlabel)
            ax.grid(True, alpha=0.3)

    axes[0, 0].set_title("Breakdown by Turn Sharpness (Curvature)")
    axes[0, 1].set_title("Breakdown by Speed")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=5, frameon=True, fontsize=9)
    fig.suptitle(f"{horizon_s:g}s Open-Loop Error Breakdown by Curvature & Speed (Test Sectors, Mean ± Std)", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "breakdown_by_regime.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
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
    out_overall, out_by_method = plot_error_heatmaps(test_logs, device)
    print(" ->", out_overall)
    print(" ->", out_by_method)
    out_all_overall, out_all_method = plot_error_heatmaps(
        train + val + test_logs, device, prefix="error_heatmap_full_track", scope_label="Whole Track"
    )
    print(" ->", out_all_overall)
    print(" ->", out_all_method)
    print(" ->", plot_regime_breakdown(test_logs, device))


if __name__ == "__main__":
    main()
