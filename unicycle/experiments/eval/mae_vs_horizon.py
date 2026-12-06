"""Ground-robot test MAE at every horizon up to 30 s (the main table, as a curve).

    .venv/bin/python -m unicycle.experiments.eval.mae_vs_horizon            # evaluate if needed, then plot
    .venv/bin/python -m unicycle.experiments.eval.mae_vs_horizon --rerun    # force re-evaluation

Every start in the test logs is rolled out open-loop for 30 s. The error at step
k is averaged over the starts that still have k steps of log left, which is
exactly what ``eval_horizon`` averages at that horizon, so 1, 10 and 30 s match
each run's stored ``test.json``; the script stops if they do not. Models: the
ideal-unicycle physics model and five seeds of each trained family. Std over
seeds uses ddof=0, as in the ground-robot table. The figure shows one point per
second.

Writes ``results/ground_mae_vs_h.json`` and ``figures/ground_mae_vs_h.{png,pdf}``.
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

from unicycle.experiments.eval.metrics import load_physics, test_logs
from unicycle.experiments.models import NAIVE, PHYSICS, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM, BodyStep
from unicycle.experiments.train.lib import list_seeds, load_trained
from unicycle.experiments.utils.params import eval_dir, run_dir
from unicycle.symmetry import Quotient

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "ground_mae_vs_h.json"
FIGURE = ROOT / "figures" / "ground_mae_vs_h"
HORIZON_S = 30.0
SEEDS = (0, 1, 2, 3, 4)
BATCH = 2048
CHECK_S = {"1s": 1.0, "10s": 10.0, "30s": 30.0}  # keys of the stored test.json
# family -> (label, color, linestyle, marker); physics has no seeds or band
MODELS = {
    PHYSICS: ("Physics", "#a0a0a0", "--", None),
    NAIVE: ("Full-state", "#7f7f7f", "-", "o"),
    QUOTIENT: ("Quot", "#d62728", ":", "D"),
    QUOTIENT_AUG: ("Quot+Aug", "#ff7f0e", "-.", "s"),
    QUOTIENT_SYM: ("Quot+Sym", "#2ca02c", "-", "^"),
    "escnn": ("E-CNN", "#1f77b4", "-", "v"),
}
PANELS = {"position_mm": "Position [mm]", "heading_deg": "Heading [°]"}


@torch.no_grad()
def curves(model, logs, dt: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean position [m] and heading [rad] error after 1..steps commands."""
    pos_sum, head_sum, count = np.zeros(steps), np.zeros(steps), np.zeros(steps)
    for log in logs:
        # Pad past the end of the log; padded targets are NaN and masked out.
        commands = np.concatenate([log.commands, np.zeros((steps, 2))])
        targets = np.concatenate([log.poses[1:], np.full((steps, 3), np.nan)])
        for first in range(0, log.n_steps, BATCH):
            starts = np.arange(first, min(first + BATCH, log.n_steps))
            pred = model.rollout(
                torch.tensor(log.poses[starts], dtype=torch.float32),
                torch.tensor(log.rates[starts], dtype=torch.float32),
                torch.tensor(np.stack([commands[i : i + steps] for i in starts]), dtype=torch.float32),
                dt,
            ).numpy()
            truth = np.stack([targets[i : i + steps] for i in starts])
            valid = ~np.isnan(truth[..., 0])
            pos = np.linalg.norm(pred[..., :2] - truth[..., :2], axis=-1)
            head = np.abs((pred[..., 2] - truth[..., 2] + np.pi) % (2 * np.pi) - np.pi)
            pos_sum += np.where(valid, pos, 0.0).sum(0)
            head_sum += np.where(valid, head, 0.0).sum(0)
            count += valid.sum(0)
    return pos_sum / count, head_sum / count


class _EscnnUnicycleMlp(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(state[f"neural.hidden_layers.{i}.matrix"].clone(), requires_grad=False) for i in range(3)]
            + [nn.Parameter(state["neural.out.matrix"].clone(), requires_grad=False)]
        )
        self.biases = nn.ParameterList(
            [nn.Parameter(state[f"neural.hidden_layers.{i}.expanded_bias"].clone(), requires_grad=False) for i in range(3)]
            + [nn.Parameter(state["neural.out.expanded_bias"].clone(), requires_grad=False)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(3):
            x = F.relu(F.linear(x, self.weights[i], self.biases[i]))
        return F.linear(x, self.weights[3], self.biases[3])


def _load_unicycle_model(family: str, seed: int, device: torch.device) -> nn.Module:
    if family == PHYSICS:
        return load_physics(device)
    if family == "escnn":
        ckpt = torch.load(run_dir(family, seed) / "best.pt", map_location="cpu", weights_only=False)
        state = ckpt["state"]
        model = BodyStep(_EscnnUnicycleMlp(state), Quotient())
        model.feat_mean.copy_(state["feat_mean"])
        model.feat_scale.copy_(state["feat_scale"].clamp_min(1e-6))
        return model.to(device).eval()
    return load_trained(family, seed, device=device)


def evaluate() -> dict:
    device = torch.device("cpu")
    logs = test_logs()
    dt = logs[0].dt
    if any(abs(log.dt - dt) > 1e-9 for log in logs):
        sys.exit("test logs have different time steps")
    steps = int(round(HORIZON_S / dt))
    per_seed: dict = {}
    for family in MODELS:
        seeds = (0,) if family == PHYSICS else list_seeds(family)
        for seed in seeds:
            model = _load_unicycle_model(family, seed, device)
            model.eval()
            pos, head = curves(model, logs, dt, steps)
            test_path = eval_dir(family, seed) / "test.json"
            if test_path.is_file():
                stored = json.loads(test_path.read_text())
                for key, seconds in CHECK_S.items():
                    k = int(round(seconds / dt)) - 1
                    for name, value in (("position_mae", pos[k]), ("heading_mae", head[k])):
                        ref = stored[key][name]
                        if abs(value - ref) > 1e-4 * abs(ref) + 1e-6:
                            sys.exit(f"MISMATCH {family} seed {seed} {key} {name}: {value} vs {ref}")
                print(f"{family} seed {seed}: ok vs test.json", flush=True)
            else:
                print(f"{family} seed {seed}: ok (no test.json)", flush=True)
            per_seed.setdefault(family, {})[str(seed)] = {
                "position_mm": (1e3 * pos).tolist(),
                "heading_deg": np.degrees(head).tolist(),
            }
    return {
        "dt": dt,
        "t_s": (dt * np.arange(1, steps + 1)).tolist(),
        "data": "test logs, every start, open-loop rollout",
        "std_ddof": 0,
        "per_seed": per_seed,
    }


def plot(data: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    t = np.array(data["t_s"])
    seconds = np.arange(1, int(round(HORIZON_S)) + 1)
    index = [int(np.argmin(np.abs(t - s))) for s in seconds]  # one point per second
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.95))
    for ax, (key, title) in zip(axes, PANELS.items()):
        for family, (_label, color, ls, marker) in MODELS.items():
            runs = data["per_seed"][family]
            arr = np.array([runs[s][key] for s in runs])[:, index]
            mean, std = arr.mean(0), arr.std(0)  # ddof=0, as in the ground-robot table
            ax.plot(seconds, mean, color=color, ls=ls, lw=1.0, marker=marker, ms=1.5, mew=0)
            if marker:
                ax.fill_between(seconds, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlim(0.5, HORIZON_S + 0.5)
        ax.set_ylim(bottom=0)
        ax.set_xticks([1, 10, 20, 30])
        ax.set_xlabel("Horizon [s]")
        ax.grid(lw=0.4, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], color=c, ls=ls, marker=m, ms=2.6, lw=1.0) for _l, c, ls, m in MODELS.values()]
    fig.legend(handles, [v[0] for v in MODELS.values()], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.supylabel("Test MAE", x=0.015, fontsize=8)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.2, top=0.72, wspace=0.38)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=600)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    print(f"wrote {FIGURE}.png/.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true", help="re-evaluate even if the results JSON exists")
    args = parser.parse_args()
    if args.rerun or not RESULTS.is_file():
        data = evaluate()
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(data))
        print(f"wrote {RESULTS}")
    else:
        data = json.loads(RESULTS.read_text())
        print(f"using saved {RESULTS} (pass --rerun to re-evaluate)")
    plot(data)


if __name__ == "__main__":
    main()
