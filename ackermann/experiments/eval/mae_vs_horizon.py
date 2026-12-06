"""Ackermann test MAE at every horizon 0.05..10.0 s (the main table, as a curve).

    .venv/bin/python -m ackermann.experiments.eval.mae_vs_horizon            # evaluate if needed, then plot
    .venv/bin/python -m ackermann.experiments.eval.mae_vs_horizon --rerun    # force re-evaluation

Uses stride-1 test windows up to 10.0 s, matching ``eval/metrics.py``.
Std over seeds uses ddof=1.

Writes ``results/ackermann_mae_vs_h.{json,csv}`` and ``figures/ackermann_mae_vs_h.{png,pdf}``.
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

import ackermann.experiments.eval.metrics as eval_metrics
import ackermann.experiments.train.lib as train_lib
import ackermann.experiments.utils.params as params
from ackermann.experiments.data import load_split
from ackermann.experiments.eval.metrics import _windows, load_physics
from ackermann.experiments.models import PhysicsBicycle, make_model
from ackermann.experiments.train.lib import load_trained
from ackermann.experiments.utils.params import EVAL, RUNS, eval_dir
from ackermann.symmetry import apply_body_dx, wrap_angle

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "ackermann_mae_vs_h"
FIGURE = ROOT / "figures" / "ackermann_mae_vs_h"
HORIZON_S = 10.0
SEEDS = (0, 1, 2, 3, 4)

# family -> (label, color, linestyle, marker); physics has no seeds or band
MODELS = {
    "physics": ("Physics", "#a0a0a0", "--", None),
    "naive": ("Full-state", "#7f7f7f", "-", "o"),
    "quotient": ("Quot", "#d62728", ":", "D"),
    "quotient_aug": ("Quot+Aug", "#ff7f0e", "-.", "s"),
    "quotient_sym": ("Quot+Sym", "#2ca02c", "-", "^"),
    "escnn": ("E-CNN", "#1f77b4", "-", "v"),
}

# channel -> (panel title, factor from SI to the plotted unit)
CHANNELS = {
    "position": ("Position [m]", 1.0),
    "heading": ("Heading [°]", np.degrees(1.0)),
}
MARK_S = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def _set_runs_dir(runs_dir: Path) -> None:
    global RUNS, EVAL
    resolved = runs_dir.resolve()
    eval_root = resolved / "eval"
    RUNS = params.RUNS = train_lib.RUNS = eval_metrics.RUNS = resolved
    EVAL = params.EVAL = eval_metrics.EVAL = eval_root


class _EscnnStep(nn.Module):
    """Inference-only loader for ``escnn`` checkpoints using saved ``matrix`` & ``expanded_bias``."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.register_buffer("feat_mean", state["feat_mean"].clone())
        self.register_buffer("feat_scale", state["feat_scale"].clone().clamp_min(1e-6))
        self.physics = PhysicsBicycle()
        self.physics.understeer.copy_(state["physics.understeer"])
        self.physics.accel.copy_(state["physics.accel"])
        self.weights = nn.ParameterList(
            [nn.Parameter(state[f"neural.hidden_layers.{i}.matrix"].clone(), requires_grad=False) for i in range(3)]
            + [nn.Parameter(state["neural.out.matrix"].clone(), requires_grad=False)]
        )
        self.biases = nn.ParameterList(
            [nn.Parameter(state[f"neural.hidden_layers.{i}.expanded_bias"].clone(), requires_grad=False) for i in range(3)]
            + [nn.Parameter(state["neural.out.expanded_bias"].clone(), requires_grad=False)]
        )

    def body_dx(self, rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        x = (torch.cat((rates, command), dim=-1) - self.feat_mean) / self.feat_scale
        for i in range(3):
            x = F.relu(F.linear(x, self.weights[i], self.biases[i]))
        return F.linear(x, self.weights[3], self.biases[3])

    def rollout(self, pose: torch.Tensor, rates: torch.Tensor, commands: torch.Tensor, dt: float) -> torch.Tensor:
        preds = []
        for t in range(commands.shape[-2]):
            cmd = commands[..., t, :]
            xi = self.physics.tangent(rates, cmd, dt) + self.body_dx(rates, cmd)
            pose, rates = apply_body_dx(pose, rates, xi)
            preds.append(pose)
        return torch.stack(preds, dim=-2)


def _load_model(family: str, seed: int, device: torch.device) -> nn.Module:
    if family == "physics":
        return load_physics(device)
    if family == "escnn":
        ckpt = torch.load(params.RUNS / "escnn" / f"seed_{seed}" / "best.pt", map_location="cpu", weights_only=False)
        return _EscnnStep(ckpt["state"]).to(device).eval()
    return load_trained(family, seed, device=device)


@torch.no_grad()
def _horizon_curves(model, pose, rates, command, target, dt: float, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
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
    pos = torch.linalg.vector_norm(pred[..., :2] - target[..., :2], dim=-1).mean(dim=0).numpy()
    hd = wrap_angle(pred[..., 2] - target[..., 2]).abs().mean(dim=0).numpy()
    return {"position": pos, "heading": hd}


def evaluate() -> dict:
    device = torch.device("cpu")
    _train, _val, test_logs = load_split()
    pose, rates, command, target, dt, h_steps = _windows(test_logs, HORIZON_S, stride_s=None)
    t_axis = (np.arange(1, h_steps + 1) * dt).tolist()

    per_seed: dict = {}
    for family in MODELS:
        if family != "physics" and not (RUNS / family).is_dir():
            continue
        seeds = (0,) if family == "physics" else SEEDS
        for seed in seeds:
            model = _load_model(family, seed, device)
            mae = _horizon_curves(model, pose, rates, command, target, dt, device)
            test_json = eval_dir(family, seed) / "test.json"
            if test_json.is_file():
                stored = json.loads(test_json.read_text())
                idx_10s = h_steps - 1
                if abs(mae["position"][idx_10s] - stored["10s"]["position_mae"]) > 1e-3 * abs(stored["10s"]["position_mae"]):
                    sys.exit(
                        f"MISMATCH {family} seed {seed} 10s pos: {mae['position'][idx_10s]} vs {stored['10s']['position_mae']}"
                    )
            per_seed.setdefault(family, {})[str(seed)] = {
                k: (f * np.asarray(mae[k])).tolist() for k, (_t, f) in CHANNELS.items()
            }
            print(f"{family} seed {seed}: ok", flush=True)

    summary = {}
    for family, runs in per_seed.items():
        summary[family] = {}
        for key in CHANNELS:
            arr = np.array([runs[s][key] for s in runs])
            std = arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(h_steps)
            summary[family][key] = {"mean": arr.mean(0).tolist(), "std": std.tolist()}

    return {
        "units": {"position": "m", "heading": "deg"},
        "data": "Stanford DDL held-out test sectors, stride-1 windows up to 10.0 s",
        "std_ddof": 1,
        "dt": dt,
        "t_s": t_axis,
        "per_seed": per_seed,
        "summary": summary,
    }


def save(data: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.with_suffix(".json").write_text(json.dumps(data, indent=1))
    t_s = data["t_s"]
    rows = ["model,t_s," + ",".join(f"{k}_mean,{k}_std" for k in CHANNELS)]
    for family, stats in data["summary"].items():
        for i, t in enumerate(t_s):
            rows.append(
                f"{family},{t:.4f}," + ",".join(f"{stats[k]['mean'][i]:.4f},{stats[k]['std'][i]:.4f}" for k in CHANNELS)
            )
    RESULTS.with_suffix(".csv").write_text("\n".join(rows) + "\n")


def plot(data: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    t_s = np.asarray(data["t_s"], dtype=float)
    mark = [int(np.argmin(np.abs(t_s - target_t))) for target_t in MARK_S]

    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0), sharex=True)
    for ax, (key, (title, _f)) in zip(axes.flat, CHANNELS.items()):
        for family, (_label, color, ls, marker) in MODELS.items():
            if family not in data["summary"]:
                continue
            mean = np.array(data["summary"][family][key]["mean"])
            std = np.array(data["summary"][family][key]["std"])
            ax.plot(t_s, mean, color=color, ls=ls, lw=1.1)
            if marker:
                ax.plot(t_s[mark], mean[mark], marker, color=color, ms=3.2, ls="none")
                ax.fill_between(t_s, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlim(t_s[0], t_s[-1])
        ax.set_ylim(bottom=0)
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.set_xlabel("Horizon $t$ [s]")
        ax.grid(lw=0.4, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles = [
        plt.Line2D([], [], color=c, ls=ls, marker=m, ms=3.2, lw=1.1)
        for fam, (_l, c, ls, m) in MODELS.items()
        if fam in data["summary"]
    ]
    labels = [v[0] for fam, v in MODELS.items() if fam in data["summary"]]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.supylabel("Test MAE", x=0.015, fontsize=8)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.20, top=0.73, wspace=0.28)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=600)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    print(f"wrote {FIGURE}.png/.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true", help="re-evaluate even if the results JSON exists")
    parser.add_argument("--runs-dir", type=Path, default=RUNS, help="runs directory (default: runs/ackermann)")
    args = parser.parse_args()
    _set_runs_dir(args.runs_dir)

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
