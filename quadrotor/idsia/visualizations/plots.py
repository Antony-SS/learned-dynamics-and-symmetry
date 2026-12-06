"""Generate static rollout and Melon MAE plots for the quadrotor benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

from quadrotor.evaluate import benchmark_mae
from quadrotor.geometry import _integrate, train_device
from quadrotor.idsia.baselines import load_phys_res, load_physics
from quadrotor.idsia.data import load_idsia_prepared
from quadrotor.idsia.eval.mae_vs_horizon import _load_quad_model
from quadrotor.idsia.train.lib import list_seeds
from quadrotor.idsia.utils.idsia_training_reproduction_params import (
    EVAL,
    FAMILIES,
    HORIZON,
    KEYS,
    PHYS_RES,
    PHYSICS,
)

OUT_DIR = Path(__file__).resolve().parent / "out"

LABELS = {
    "physics": "Physics",
    "phys_res": "Phys+Res (Pub.)",
    "phys_res_retrain": "Full-state",
    "phys_quotient": "Quot",
    "phys_quotient_aug": "Quot+Aug",
    "phys_quotient_sym": "Quot+Sym",
    "phys_quotient_escnn": "E-CNN",
    "sym_quad_dynamics": "SymQuad (No RK4)",
}

COLORS = {
    "physics": "#a0a0a0",
    "phys_res": "#8c564b",
    "phys_res_retrain": "#7f7f7f",
    "phys_quotient": "#d62728",
    "phys_quotient_aug": "#ff7f0e",
    "phys_quotient_sym": "#2ca02c",
    "phys_quotient_escnn": "#1f77b4",
    "sym_quad_dynamics": "#9467bd",
}

CHANNEL_META = {
    "position": ("Position MAE [mm]", 1000.0),
    "rotation": ("Attitude MAE [deg]", 180.0 / np.pi),
    "velocity": ("Velocity MAE [mm/s]", 1000.0),
    "omega": ("Angular Rate MAE [deg/s]", 180.0 / np.pi),
}


def _available_models(device: torch.device) -> dict[str, list]:
    models: dict[str, list] = {}
    models[PHYSICS] = [load_physics(device=device)]
    for fam in ("phys_res_retrain", "phys_quotient", "phys_quotient_aug", "phys_quotient_sym", "phys_quotient_escnn"):
        seeds = list_seeds(fam)
        if seeds:
            models[fam] = [_load_quad_model(fam, s, device) for s in seeds]
    return models


@torch.no_grad()
def plot_melon_mae_curves(models: dict[str, list], test_flights) -> Path:
    t_ms = np.arange(1, HORIZON + 1) * 10.0  # 10 ms per step -> 500 ms
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    axes = axes.ravel()

    curves: dict[str, dict[str, np.ndarray]] = {}
    for fam, fam_models in models.items():
        per_seed = [benchmark_mae(m, test_flights, horizon=HORIZON, start_stride=5) for m in fam_models]
        curves[fam] = {k: np.stack([r[k] for r in per_seed]) for k in KEYS}

    for ax, key in zip(axes, KEYS):
        ylabel, scale = CHANNEL_META[key]
        for fam, fam_curves in curves.items():
            arr = fam_curves[key] * scale
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            ls = "--" if fam in (PHYSICS, PHYS_RES) else "-"
            ax.plot(t_ms, mean, linestyle=ls, linewidth=2.0, color=COLORS[fam], label=LABELS[fam])
            if arr.shape[0] > 1:
                ax.fill_between(t_ms, mean - std, mean + std, color=COLORS[fam], alpha=0.15)
        ax.set_ylabel(ylabel)
        ax.set_title(key.capitalize())
        ax.grid(True, alpha=0.3)

    axes[2].set_xlabel("Horizon [ms]")
    axes[3].set_xlabel("Horizon [ms]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, fontsize=9)
    fig.suptitle("Quadrotor Melon Test MAE vs. Horizon (h = 1..50, 10 ms/step)", fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    out = OUT_DIR / "melon_mae_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_melon_summary_bars() -> Path | None:
    rows: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for fam in FAMILIES:
        files = sorted((EVAL / fam).glob("seed_*/mae.json"))
        if not files:
            continue
        data = [json.loads(f.read_text()) for f in files]
        rows[fam] = {}
        for key in KEYS:
            arr = np.asarray([d[key] for d in data], dtype=float)
            rows[fam][key] = (arr.mean(axis=0), arr.std(axis=0))

    if not rows:
        return None

    horizons = ["10 ms (h=1)", "100 ms (h=10)", "500 ms (h=50)"]
    x = np.arange(len(horizons))
    n_fam = len(rows)
    width = min(0.16, 0.8 / max(n_fam, 1))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    axes = axes.ravel()
    for ax, key in zip(axes, KEYS):
        ylabel, scale = CHANNEL_META[key]
        for i, (fam, fam_dict) in enumerate(rows.items()):
            mean, std = fam_dict[key]
            offset = (i - (n_fam - 1) / 2.0) * width
            ax.bar(
                x + offset,
                mean * scale,
                width,
                yerr=std * scale if (std > 0).any() else None,
                capsize=3,
                color=COLORS[fam],
                label=LABELS[fam],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(horizons)
        ax.set_ylabel(ylabel)
        ax.set_title(key.capitalize())
        ax.grid(True, axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, fontsize=9)
    fig.suptitle("Quadrotor Melon Test MAE Summary (Mean ± Std)", fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    out = OUT_DIR / "melon_summary_bars.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def plot_melon_rollout_paths(models: dict[str, list], test_flights, horizon_steps: int = 100) -> Path:
    fig, axes = plt.subplots(
        1,
        len(test_flights),
        figsize=(5.6 * len(test_flights), 5.2),
        subplot_kw={"projection": "3d"},
        layout="constrained",
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, flight in zip(axes, test_flights):
        start = min(100, max(0, flight.n_steps - horizon_steps))
        h = min(horizon_steps, flight.n_steps - start)
        gt_p = flight.position[start : start + h + 1]
        ax.plot(gt_p[:, 0], gt_p[:, 1], gt_p[:, 2], color="black", linewidth=2.5, label="Ground Truth", zorder=10)
        ax.scatter([gt_p[0, 0]], [gt_p[0, 1]], [gt_p[0, 2]], color="lime", edgecolor="black", s=55, zorder=12, label="Start")

        u = torch.as_tensor(flight.motors[start : start + h], dtype=torch.float32).unsqueeze(0)
        dt_t = torch.as_tensor(flight.dt[start : start + h], dtype=torch.float32).unsqueeze(0)
        p0 = torch.as_tensor(flight.position[start], dtype=torch.float32).unsqueeze(0)
        r0 = torch.as_tensor(flight.rotation[start], dtype=torch.float32).unsqueeze(0)
        v0 = torch.as_tensor(flight.velocity_world[start], dtype=torch.float32).unsqueeze(0)
        w0 = torch.as_tensor(flight.omega_body[start], dtype=torch.float32).unsqueeze(0)
        dt_mean = float(np.mean(flight.dt[start : start + h]))
        for fam, fam_models in models.items():
            m = fam_models[0]
            pos_hat, _, _, _ = _integrate(m, u, dt_t, p0, r0, v0, w0)
            pred_p = pos_hat.squeeze(0).cpu().numpy()
            path = np.vstack([gt_p[0:1, :3], pred_p[:, :3]])
            ls = "--" if fam in (PHYSICS, PHYS_RES) else "-"
            ax.plot(path[:, 0], path[:, 1], path[:, 2], linestyle=ls, linewidth=1.8, color=COLORS[fam], label=LABELS[fam])

        ax.set_title(f"{flight.name} ({h * dt_mean:.2f}s)", fontsize=10, pad=8)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.view_init(elev=25, azim=-55)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Quadrotor {horizon_steps * 0.01:.1f}s Open-Loop 3D Rollouts (Melon Test)", fontsize=13)
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, fontsize=9)
    out = OUT_DIR / "melon_rollout_paths.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def plot_melon_rollout_paths_html(models: dict[str, list], test_flights, horizon_steps: int = 100) -> Path:
    fig = make_subplots(
        rows=1,
        cols=len(test_flights),
        specs=[[{"type": "scene"} for _ in test_flights]],
        subplot_titles=[f"{f.name} ({min(horizon_steps, f.n_steps) * 0.01:.2f}s)" for f in test_flights],
    )

    for col, flight in enumerate(test_flights, start=1):
        start = min(100, max(0, flight.n_steps - horizon_steps))
        h = min(horizon_steps, flight.n_steps - start)
        gt_p = flight.position[start : start + h + 1]
        show_legend = col == 1

        fig.add_trace(
            go.Scatter3d(
                x=gt_p[:, 0], y=gt_p[:, 1], z=gt_p[:, 2],
                mode="lines", name="Ground Truth", legendgroup="gt", showlegend=show_legend,
                line=dict(color="black", width=5),
            ),
            row=1, col=col,
        )
        fig.add_trace(
            go.Scatter3d(
                x=[gt_p[0, 0]], y=[gt_p[0, 1]], z=[gt_p[0, 2]],
                mode="markers", name="Start", legendgroup="start", showlegend=show_legend,
                marker=dict(color="lime", size=5, line=dict(color="black", width=1)),
            ),
            row=1, col=col,
        )

        u = torch.as_tensor(flight.motors[start : start + h], dtype=torch.float32).unsqueeze(0)
        dt_t = torch.as_tensor(flight.dt[start : start + h], dtype=torch.float32).unsqueeze(0)
        p0 = torch.as_tensor(flight.position[start], dtype=torch.float32).unsqueeze(0)
        r0 = torch.as_tensor(flight.rotation[start], dtype=torch.float32).unsqueeze(0)
        v0 = torch.as_tensor(flight.velocity_world[start], dtype=torch.float32).unsqueeze(0)
        w0 = torch.as_tensor(flight.omega_body[start], dtype=torch.float32).unsqueeze(0)

        for fam, fam_models in models.items():
            pos_hat, _, _, _ = _integrate(fam_models[0], u, dt_t, p0, r0, v0, w0)
            pred_p = pos_hat.squeeze(0).cpu().numpy()
            path = np.vstack([gt_p[0:1, :3], pred_p[:, :3]])
            dash = "dash" if fam in (PHYSICS, PHYS_RES) else "solid"
            fig.add_trace(
                go.Scatter3d(
                    x=path[:, 0], y=path[:, 1], z=path[:, 2],
                    mode="lines", name=LABELS[fam], legendgroup=fam, showlegend=show_legend,
                    line=dict(color=COLORS[fam], width=4, dash=dash),
                ),
                row=1, col=col,
            )

        scene_key = "scene" if col == 1 else f"scene{col}"
        fig.update_layout(**{scene_key: dict(xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]", aspectmode="data")})

    fig.update_layout(
        title=f"Quadrotor {horizon_steps * 0.01:.1f}s Open-Loop 3D Rollouts (Melon Test)",
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="center", x=0.5),
    )
    out = OUT_DIR / "melon_rollout_paths.html"
    fig.write_html(out, include_plotlyjs="cdn")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = train_device("cpu")
    _train, _val, test_flights = load_idsia_prepared()
    models = _available_models(device)
    print("Loaded quadrotor families:", list(models.keys()))
    print(" ->", plot_melon_mae_curves(models, test_flights))
    bars = plot_melon_summary_bars()
    if bars is not None:
        print(" ->", bars)
    print(" ->", plot_melon_rollout_paths(models, test_flights))
    print(" ->", plot_melon_rollout_paths_html(models, test_flights))


if __name__ == "__main__":
    main()
