"""Generate combined rollout and MAE plots for the unicycle experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from unicycle.experiments.data import load_split
from unicycle.experiments.eval.metrics import _windows, load_physics
from unicycle.experiments.models import FAMILIES, PHYSICS
from unicycle.experiments.train.lib import list_seeds, load_trained
from unicycle.experiments.utils.params import EVAL, TEST_HORIZONS_S, VIZ
from unicycle.symmetry import wrap_angle

LABELS = {
    "physics": "Physics",
    "naive": "Full-State (Naive)",
    "quotient": "Quot",
    "quotient_aug": "Quot+Aug",
    "quotient_sym": "Quot+Sym",
}

COLORS = {
    "physics": "#555555",
    "naive": "#d62728",
    "quotient": "#9467bd",
    "quotient_aug": "#ff7f0e",
    "quotient_sym": "#2ca02c",
}


def _available_models(device: torch.device) -> dict[str, list]:
    models: dict[str, list] = {PHYSICS: [load_physics(device)]}
    for fam in FAMILIES:
        if fam == PHYSICS:
            continue
        seeds = list_seeds(fam)
        if seeds:
            models[fam] = [load_trained(fam, s, device=device) for s in seeds]
    return models


@torch.no_grad()
def plot_rollout_paths(models: dict[str, list], test_logs, window_s: float = 30.0) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    axes = axes.ravel()

    for ax, log in zip(axes, test_logs):
        h = min(int(round(window_s / log.dt)), log.n_steps)
        pose0 = torch.tensor(log.poses[0], dtype=torch.float32).unsqueeze(0)
        rates0 = torch.tensor(log.rates[0], dtype=torch.float32).unsqueeze(0)
        cmds = torch.tensor(log.commands[:h], dtype=torch.float32).unsqueeze(0)
        gt = log.poses[: h + 1]

        ax.plot(gt[:, 0], gt[:, 1], color="black", linewidth=2.4, label="Ground Truth", zorder=10)
        ax.scatter(gt[0, 0], gt[0, 1], color="lime", edgecolor="black", s=55, zorder=12, label="Start")

        for fam, fam_models in models.items():
            pred = fam_models[0].rollout(pose0, rates0, cmds, log.dt).squeeze(0).cpu().numpy()
            path = np.vstack([gt[0:1, :2], pred[:, :2]])
            ls = "--" if fam == PHYSICS else "-"
            ax.plot(path[:, 0], path[:, 1], linestyle=ls, linewidth=1.7, color=COLORS[fam], label=LABELS[fam])

        ax.set_aspect("equal")
        ax.set_title(f"{log.name} ({h * log.dt:.0f}s rollout)", fontsize=10)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Unicycle {window_s:g}s Open-Loop Predicted vs. Ground-Truth Paths", fontsize=13)
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, fontsize=9)
    out = VIZ / "unicycle_rollout_paths.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def plot_error_vs_horizon(models: dict[str, list], test_logs, horizon_s: float = 30.0) -> Path:
    pose, rates, command, target, dt, h = _windows(test_logs, horizon_s)
    t_axis = np.arange(1, h + 1) * dt

    def curves(m):
        preds = []
        for start in range(0, len(pose), 256):
            preds.append(m.rollout(pose[start : start + 256], rates[start : start + 256], command[start : start + 256], dt).cpu())
        pred = torch.cat(preds, dim=0)
        pos_mm = torch.linalg.vector_norm(pred[..., :2] - target[..., :2], dim=-1).mean(dim=0).numpy() * 1000.0
        hd_deg = np.degrees(wrap_angle(pred[..., 2] - target[..., 2]).abs().mean(dim=0).numpy())
        return pos_mm, hd_deg

    fig, (ax_pos, ax_hd) = plt.subplots(1, 2, figsize=(12, 4.5))
    for fam, fam_models in models.items():
        runs = [curves(m) for m in fam_models]
        pos_arr = np.stack([r[0] for r in runs])
        hd_arr = np.stack([r[1] for r in runs])
        ls = "--" if fam == PHYSICS else "-"
        for ax, arr in ((ax_pos, pos_arr), (ax_hd, hd_arr)):
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ax.plot(t_axis, mean, linestyle=ls, linewidth=2.0, color=COLORS[fam], label=LABELS[fam])
            if arr.shape[0] > 1:
                ax.fill_between(t_axis, mean - std, mean + std, color=COLORS[fam], alpha=0.15)

    ax_pos.set_title("Unicycle Position MAE vs. Horizon")
    ax_pos.set_xlabel("Horizon [s]")
    ax_pos.set_ylabel("Position MAE [mm]")
    ax_pos.grid(True, alpha=0.3)

    ax_hd.set_title("Unicycle Heading MAE vs. Horizon")
    ax_hd.set_xlabel("Horizon [s]")
    ax_hd.set_ylabel("Heading MAE [deg]")
    ax_hd.grid(True, alpha=0.3)
    ax_hd.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    out = VIZ / "unicycle_error_vs_horizon.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_summary_bars() -> Path | None:
    horizons = [f"{h:g}s" for h in TEST_HORIZONS_S]
    rows: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for fam in FAMILIES:
        files = sorted((EVAL / fam).glob("seed_*/test.json"))
        if not files:
            continue
        data = [json.loads(f.read_text()) for f in files]
        pos = np.asarray([[d[h]["position_mae"] * 1000.0 for h in horizons] for d in data], dtype=float)
        hd = np.asarray([[d[h]["heading_mae"] * 180.0 / np.pi for h in horizons] for d in data], dtype=float)
        rows[fam] = (pos.mean(axis=0), pos.std(axis=0), hd.mean(axis=0), hd.std(axis=0))

    if not rows:
        return None

    x = np.arange(len(horizons))
    n_fam = len(rows)
    width = min(0.16, 0.8 / max(n_fam, 1))
    fig, (ax_pos, ax_hd) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (fam, (pm, ps, hm, hs)) in enumerate(rows.items()):
        offset = (i - (n_fam - 1) / 2.0) * width
        ax_pos.bar(x + offset, pm, width, yerr=ps if (ps > 0).any() else None, capsize=3, color=COLORS[fam], label=LABELS[fam])
        ax_hd.bar(x + offset, hm, width, yerr=hs if (hs > 0).any() else None, capsize=3, color=COLORS[fam], label=LABELS[fam])

    for ax, ylabel, title in (
        (ax_pos, "Position MAE [mm]", "Unicycle Test Position MAE"),
        (ax_hd, "Heading MAE [deg]", "Unicycle Test Heading MAE"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(horizons)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)

    ax_hd.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = VIZ / "unicycle_summary_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    VIZ.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    _train, _val, test_logs = load_split()
    models = _available_models(device)
    print("Loaded unicycle families:", list(models.keys()))
    print(" ->", plot_rollout_paths(models, test_logs))
    print(" ->", plot_error_vs_horizon(models, test_logs))
    bars = plot_summary_bars()
    if bars is not None:
        print(" ->", bars)


if __name__ == "__main__":
    main()
