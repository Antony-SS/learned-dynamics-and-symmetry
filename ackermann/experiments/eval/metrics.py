"""Test-set MAE at ``TEST_HORIZONS_S`` and over the full segments of the held-out test laps."""

from __future__ import annotations

import json

import numpy as np
import torch

from ackermann.experiments.data import Trajectory, load_split
from ackermann.experiments.models import PHYSICS, make_model
from ackermann.experiments.train.lib import write_json, xyyaw_loss
from ackermann.experiments.utils.params import EVAL, RUNS, TEST_HORIZONS_S, eval_dir
from ackermann.symmetry import wrap_angle
from quadrotor.geometry import train_device


def metric_keys() -> tuple[str, ...]:
    return tuple(f"{h:g}s" for h in TEST_HORIZONS_S) + ("full",)


def _errors(pred: torch.Tensor, target: torch.Tensor, *, endpoint: bool) -> dict[str, float]:
    if endpoint:
        pred_at, target_at = pred[..., -1:, :], target[..., -1:, :]
    else:
        pred_at, target_at = pred, target
    pos = float(torch.linalg.vector_norm(pred_at[..., :2] - target_at[..., :2], dim=-1).mean())
    heading = float(wrap_angle(pred_at[..., 2] - target_at[..., 2]).abs().mean())
    return {"position_mae": pos, "heading_mae": heading, "xyyaw": float(xyyaw_loss(pred, target))}


def coverage(logs: list[Trajectory]) -> str:
    """How many test segments and start windows each horizon actually scores.

    A segment shorter than the horizon contributes no windows at that horizon, so
    the horizons are not all averaged over the same driving.
    """
    dt = logs[0].dt
    total_s = sum(log.n_steps for log in logs) * dt
    lines = [f"test: {len(logs)} segments, {total_s:.0f} s, dt {dt:.3f} s"]
    for horizon_s in TEST_HORIZONS_S:
        h = max(int(round(horizon_s / dt)), 1)
        used = [log for log in logs if log.n_steps >= h]
        n_windows = sum(log.n_steps - h + 1 for log in used)
        dropped_s = sum(log.n_steps for log in logs if log.n_steps < h) * dt
        lines.append(
            f"  {horizon_s:g}s: {len(used)}/{len(logs)} segments, {n_windows} windows"
            + (f", {len(logs) - len(used)} too short ({dropped_s:.0f} s dropped)" if len(used) < len(logs) else "")
        )
    lines.append(f"  full: {len(logs)}/{len(logs)} segments, one rollout each")
    return "\n".join(lines)


def _windows(logs: list[Trajectory], horizon_s: float, stride_s: float | None = None):
    """Start windows whose horizon fits inside their segment.

    The default (``stride_s=None``) starts one at every step, as in unicycle; test
    metrics always use it. Plots may pass a coarser ``stride_s``.
    """
    poses0, rates0, commands, targets = [], [], [], []
    dt = logs[0].dt
    h = max(int(round(horizon_s / dt)), 1)
    stride = 1 if stride_s is None else max(int(round(stride_s / dt)), 1)
    for log in logs:
        if log.n_steps < h:
            continue
        for i in range(0, log.n_steps - h + 1, stride):
            poses0.append(log.poses[i])
            rates0.append(log.rates[i])
            commands.append(log.commands[i : i + h])
            targets.append(log.poses[i + 1 : i + 1 + h])
    return (
        torch.tensor(np.stack(poses0), dtype=torch.float32),
        torch.tensor(np.stack(rates0), dtype=torch.float32),
        torch.tensor(np.stack(commands), dtype=torch.float32),
        torch.tensor(np.stack(targets), dtype=torch.float32),
        dt,
        h,
    )


@torch.no_grad()
def eval_horizon(model, logs: list[Trajectory], horizon_s: float, device: torch.device) -> dict[str, float]:
    pose, rates, command, target, dt, _h = _windows(logs, horizon_s)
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
    return _errors(torch.cat(preds, dim=0), target, endpoint=True)


@torch.no_grad()
def eval_full(model, logs: list[Trajectory], device: torch.device) -> dict[str, float]:
    pos, heading, xyyaw = [], [], []
    for log in logs:
        pose = torch.tensor(log.poses[0], dtype=torch.float32, device=device).unsqueeze(0)
        rates = torch.tensor(log.rates[0], dtype=torch.float32, device=device).unsqueeze(0)
        command = torch.tensor(log.commands, dtype=torch.float32, device=device).unsqueeze(0)
        target = torch.tensor(log.poses[1:], dtype=torch.float32)
        pred = model.rollout(pose, rates, command, log.dt).cpu().squeeze(0)
        row = _errors(pred, target, endpoint=False)
        pos.append(row["position_mae"])
        heading.append(row["heading_mae"])
        xyyaw.append(row["xyyaw"])
    return {
        "position_mae": float(np.mean(pos)),
        "heading_mae": float(np.mean(heading)),
        "xyyaw": float(np.mean(xyyaw)),
    }


def eval_model(model, logs: list[Trajectory], family: str, seed: int, device: torch.device | None = None) -> dict:
    device = train_device() if device is None else device
    model.eval()
    payload = {"family": family, "seed": seed}
    for horizon in TEST_HORIZONS_S:
        payload[f"{horizon:g}s"] = eval_horizon(model, logs, horizon, device)
    payload["full"] = eval_full(model, logs, device)
    dest = eval_dir(family, seed)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "test.json", payload)
    return payload


def family_summary(family: str) -> dict:
    rows = []
    folder = EVAL / family
    for path in sorted(folder.glob("seed_*/test.json")):
        rows.append(json.loads(path.read_text()))
    if not rows:
        raise FileNotFoundError(f"no eval under {folder}")
    keys = list(metric_keys())
    summary = {"family": family, "n": len(rows)}
    for key in keys:
        for metric in ("position_mae", "heading_mae", "xyyaw"):
            values = [row[key][metric] for row in rows]
            summary.setdefault(key, {})[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
    write_json(folder / "summary.json", summary)
    return summary


def load_physics(device: torch.device | None = None) -> torch.nn.Module:
    """The calibrated bicycle, fit on the train laps (never val or test)."""
    device = train_device() if device is None else device
    train, _val, _test = load_split()
    model = make_model(PHYSICS)
    params = model.fit(train)
    write_json(RUNS / PHYSICS / "params.json", params)
    print("physics fit: " + "  ".join(f"{k} {v:.4g}" for k, v in params.items()), flush=True)
    model.to(device)
    model.eval()
    return model


def test_logs():
    _train, _val, test = load_split()
    return test
