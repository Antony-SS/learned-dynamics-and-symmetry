"""Stanford DDL dataset loader with North (train/val) and South (test) spatial split."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "stanford-data-loading"
    / "stanford-ddl-benchmark"
    / "data"
)

STRIDE = 10  # 200 Hz -> 20 Hz (dt ~= 0.05 s)
MIN_VX = 1.0
Y_SPLIT = -200.0
BUFFER = 10.0
MIN_SEGMENT_S = 6.0
HELD_OUT_FRACTION = 0.25


def _wrap_angle_np(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def _read_stanford_csv(csv_path: Path) -> pd.DataFrame:
    skip = 0
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.count(",") >= 5:
                skip = i
                break
    return pd.read_csv(csv_path, skiprows=skip)


@dataclass
class Trajectory:
    name: str
    poses: np.ndarray     # (N, 3) -> (x, y, theta)
    rates: np.ndarray     # (N-1, 3) -> (vx, vy, omega)
    commands: np.ndarray  # (N-1, 3) -> (steer, throttle, mean_brake)
    dt: float
    path: str

    @property
    def n_poses(self) -> int:
        return int(self.poses.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.commands.shape[0])


def _contiguous_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if j - i >= min_len:
            runs.append((i, j))
        i = j
    return runs


def _extract_segments(
    csv_path: Path,
    *,
    stride: int = STRIDE,
    min_segment_s: float = MIN_SEGMENT_S,
) -> tuple[list[Trajectory], list[Trajectory]]:
    df = _read_stanford_csv(csv_path).iloc[::stride].reset_index(drop=True)
    t = df["t_s"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    min_len = max(int(round(min_segment_s / dt)) + 1, 2)

    x = df["posE_m"].to_numpy(dtype=float)
    y = df["posN_m"].to_numpy(dtype=float)
    theta = _wrap_angle_np(df["yawAngle_rad"].to_numpy(dtype=float) + 0.5 * np.pi)
    poses = np.column_stack((x, y, theta))

    vx = df["Vx_mps"].to_numpy(dtype=float)
    vy = df["Vy_mps"].to_numpy(dtype=float)
    omega = df["yawRate_radps"].to_numpy(dtype=float)
    rates = np.column_stack((vx, vy, omega))

    steer = df["roadWheelAngle_rad"].to_numpy(dtype=float)
    throttle = df["throttleCmd_percent"].to_numpy(dtype=float)
    brake = df[
        ["brakeCmd_fl_bar", "brakeCmd_fr_bar", "brakeCmd_rl_bar", "brakeCmd_rr_bar"]
    ].to_numpy(dtype=float).mean(axis=1)
    commands = np.column_stack((steer, throttle, brake))

    active = vx > MIN_VX
    north_mask = active & (y > Y_SPLIT + BUFFER)
    south_mask = active & (y < Y_SPLIT - BUFFER)

    def build(runs: list[tuple[int, int]], region: str) -> list[Trajectory]:
        out: list[Trajectory] = []
        for k, (start, stop) in enumerate(runs):
            out.append(
                Trajectory(
                    name=f"{csv_path.stem}_{region}_{k}",
                    poses=poses[start:stop],
                    rates=rates[start : stop - 1],
                    commands=commands[start : stop - 1],
                    dt=dt,
                    path=str(csv_path),
                )
            )
        return out

    return build(_contiguous_runs(north_mask, min_len), "north"), build(
        _contiguous_runs(south_mask, min_len), "south"
    )


def mirror_log(log: Trajectory) -> Trajectory:
    """Left-right mirror: y, theta, vy, omega, steer flip; x, vx, throttle, brake stay."""
    poses = log.poses.copy()
    poses[:, 1] *= -1.0
    poses[:, 2] = _wrap_angle_np(-poses[:, 2])
    rates = log.rates.copy()
    rates[:, 1] *= -1.0
    rates[:, 2] *= -1.0
    commands = log.commands.copy()
    commands[:, 0] *= -1.0
    return Trajectory(
        name=f"{log.name} (mirror)",
        poses=poses,
        rates=rates,
        commands=commands,
        dt=log.dt,
        path=log.path,
    )


def _segment(log: Trajectory, start: int, stop: int, label: str) -> Trajectory:
    return Trajectory(
        name=f"{log.name} ({label})",
        poses=log.poses[start:stop],
        rates=log.rates[start : stop - 1],
        commands=log.commands[start : stop - 1],
        dt=log.dt,
        path=log.path,
    )


def _unique_csvs(root: Path) -> list[Path]:
    csvs = sorted(root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"no Stanford CSVs under {root}")
    seen: set[str] = set()
    unique: list[Path] = []
    for path in csvs:
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(path)
    return unique


def load_split(
    root: str | Path = DEFAULT_ROOT,
    *,
    augment_train: bool = False,
) -> tuple[list[Trajectory], list[Trajectory], list[Trajectory]]:
    """North (train 75% / val 25% of each North segment) and South (held-out test)."""
    north_all: list[Trajectory] = []
    south_all: list[Trajectory] = []
    for path in _unique_csvs(Path(root)):
        n_segs, s_segs = _extract_segments(path)
        north_all.extend(n_segs)
        south_all.extend(s_segs)

    train: list[Trajectory] = []
    validation: list[Trajectory] = []
    for seg in north_all:
        steps = seg.n_steps
        held = min(max(int(round(steps * HELD_OUT_FRACTION)), 1), steps - 1)
        cut = steps - held
        if cut >= 10:
            train.append(_segment(seg, 0, cut + 1, "train"))
        if steps - cut >= 10:
            validation.append(_segment(seg, cut, seg.n_poses, "val"))

    if augment_train:
        train = train + [mirror_log(log) for log in train]

    return train, validation, south_all
