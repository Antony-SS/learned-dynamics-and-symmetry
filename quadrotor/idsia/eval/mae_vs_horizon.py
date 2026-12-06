"""Melon test MAE at every horizon h = 1..50 (the main table, as a curve).

    .venv/bin/python -m quadrotor.idsia.eval.mae_vs_horizon            # evaluate if needed, then plot
    .venv/bin/python -m quadrotor.idsia.eval.mae_vs_horizon --rerun    # force re-evaluation

Uses ``benchmark_mae`` on every Melon window (stride 1), so h = 1, 10, 50 match
each run's stored ``mae.json``; the script stops if they do not. Models: the
analytic physics model and five seeds of each trained family. Std over seeds
uses ddof=1, as in the quad table.

Writes ``results/quad_mae_vs_h.{json,csv}`` and ``figures/quad_mae_vs_h.{png,pdf}``.
Re-running without ``--rerun`` only redraws the figure from the saved JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quadrotor.evaluate import benchmark_mae
from quadrotor.idsia.baselines import load_physics
from quadrotor.idsia.data import load_idsia_prepared
from quadrotor.idsia.train.lib import load_trained
from quadrotor.idsia.train.models import PhysicsResidual
from quadrotor.idsia.utils.idsia_training_reproduction_params import eval_dir, run_dir
from quadrotor.symmetry import Quotient

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "quad_mae_vs_h"
FIGURE = ROOT / "figures" / "quad_mae_vs_h"
H = 50
SEEDS = (0, 1, 2, 3, 4)
# family -> (label, color, linestyle, marker); physics has no seeds or band
MODELS = {
    "physics": ("Physics", "#a0a0a0", "--", None),
    "phys_res_retrain": ("Full-state", "#7f7f7f", "-", "o"),
    "phys_quotient": ("Quot", "#d62728", ":", "D"),
    "phys_quotient_aug": ("Quot+Aug", "#ff7f0e", "-.", "s"),
    "phys_quotient_sym": ("Quot+Sym", "#2ca02c", "-", "^"),
    "phys_quotient_escnn": ("E-CNN", "#1f77b4", "-", "v"),
}
# channel -> (panel title, factor from SI to the plotted unit)
CHANNELS = {
    "position": ("Position [mm]", 1e3),
    "rotation": ("Attitude [°]", np.degrees(1.0)),
    "velocity": ("Velocity [mm/s]", 1e3),
    "omega": ("Body rate [°/s]", np.degrees(1.0)),
}
MARK_H = (1, 10, 20, 30, 40, 50)


class _EscnnQuadResidual(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(state[f"residual.hidden_layers.{i}.matrix"].clone(), requires_grad=False) for i in range(5)]
            + [nn.Parameter(state["residual.out.matrix"].clone(), requires_grad=False)]
        )
        self.biases = nn.ParameterList(
            [nn.Parameter(state[f"residual.hidden_layers.{i}.expanded_bias"].clone(), requires_grad=False) for i in range(5)]
            + [nn.Parameter(state["residual.out.expanded_bias"].clone(), requires_grad=False)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(5):
            x = F.relu(F.linear(x, self.weights[i], self.biases[i]))
        return F.linear(x, self.weights[5], self.biases[5])


def _load_quad_model(family: str, seed: int, device: torch.device) -> nn.Module:
    if family == "physics":
        return load_physics(device)
    if family == "phys_quotient_escnn":
        ckpt = torch.load(run_dir(family, seed) / "best.pt", map_location="cpu", weights_only=False)
        state = ckpt["state"]
        # Prefix may be neural.* or residual.*
        if "neural.out.matrix" in state:
            state = {k.replace("neural.", "residual.", 1): v for k, v in state.items()}
        model = PhysicsResidual(_EscnnQuadResidual(state), Quotient())
        model.feat_mean.copy_(state["feat_mean"])
        model.feat_scale.copy_(state["feat_scale"].clamp_min(1e-6))
        return model.to(device).eval()
    return load_trained(family, seed, device=device)


def evaluate() -> dict:
    device = torch.device("cpu")
    _train, _val, melon = load_idsia_prepared()
    per_seed: dict = {}
    for family in MODELS:
        seeds = (0,) if family == "physics" else SEEDS
        for seed in seeds:
            model = _load_quad_model(family, seed, device)
            mae = benchmark_mae(model, melon, horizon=H, start_stride=1)
            mae_path = eval_dir(family, seed) / "mae.json"
            if mae_path.is_file():
                stored = json.loads(mae_path.read_text())
                for i, h in enumerate(stored["h"]):
                    for key in CHANNELS:
                        if abs(mae[key][h - 1] - stored[key][i]) > 1e-4 * abs(stored[key][i]):
                            sys.exit(f"MISMATCH {family} seed {seed} {key} h={h}: {mae[key][h - 1]} vs {stored[key][i]}")
                print(f"{family} seed {seed}: ok vs mae.json", flush=True)
            else:
                print(f"{family} seed {seed}: ok (no mae.json)", flush=True)
            per_seed.setdefault(family, {})[str(seed)] = {k: (f * np.asarray(mae[k])).tolist() for k, (_t, f) in CHANNELS.items()}
    summary = {}
    for family, runs in per_seed.items():
        summary[family] = {}
        for key in CHANNELS:
            arr = np.array([runs[s][key] for s in runs])
            std = arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(H)
            summary[family][key] = {"mean": arr.mean(0).tolist(), "std": std.tolist()}
    return {
        "units": {"position": "mm", "rotation": "deg", "velocity": "mm/s", "omega": "deg/s"},
        "data": "Melon test flights, every window (stride 1), benchmark_mae",
        "std_ddof": 1,
        "h": list(range(1, H + 1)),
        "per_seed": per_seed,
        "summary": summary,
    }


def save(data: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.with_suffix(".json").write_text(json.dumps(data, indent=1))
    rows = ["model,h," + ",".join(f"{k}_mean,{k}_std" for k in CHANNELS)]
    for family, stats in data["summary"].items():
        for i in range(H):
            rows.append(f"{family},{i + 1}," + ",".join(f"{stats[k]['mean'][i]:.4f},{stats[k]['std'][i]:.4f}" for k in CHANNELS))
    RESULTS.with_suffix(".csv").write_text("\n".join(rows) + "\n")


def plot(data: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    h = np.arange(1, H + 1)
    mark = np.array(MARK_H) - 1
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.9), sharex=True)
    for ax, (key, (title, _f)) in zip(axes.flat, CHANNELS.items()):
        for family, (_label, color, ls, marker) in MODELS.items():
            mean = np.array(data["summary"][family][key]["mean"])
            std = np.array(data["summary"][family][key]["std"])
            ax.plot(h, mean, color=color, ls=ls, lw=1.1)
            if marker:
                ax.plot(h[mark], mean[mark], marker, color=color, ms=3.2, ls="none")
                ax.fill_between(h, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlim(1, H)
        ax.set_ylim(bottom=0)
        ax.set_xticks(MARK_H)
        ax.grid(lw=0.4, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Horizon $h$ [steps, 10 ms]")
    handles = [plt.Line2D([], [], color=c, ls=ls, marker=m, ms=3.2, lw=1.1) for _l, c, ls, m in MODELS.values()]
    fig.legend(handles, [v[0] for v in MODELS.values()], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.supylabel("Test MAE (Melon)", x=0.015, fontsize=8)
    fig.subplots_adjust(left=0.135, right=0.98, bottom=0.14, top=0.80, hspace=0.38, wspace=0.28)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=600)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    print(f"wrote {FIGURE}.png/.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true", help="re-evaluate even if the results JSON exists")
    args = parser.parse_args()
    path = RESULTS.with_suffix(".json")
    if args.rerun or not path.is_file():
        data = evaluate()
        save(data)
        print(f"wrote {RESULTS}.json/.csv")
    else:
        data = json.loads(path.read_text())
        print(f"using saved {path} (pass --rerun to re-evaluate)")
    plot(data)


if __name__ == "__main__":
    main()
