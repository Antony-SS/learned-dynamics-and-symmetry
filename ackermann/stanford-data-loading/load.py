"""Loader for the Stanford DDL Vehicle Dynamics Dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parent / "stanford-ddl-benchmark"

# Update these values after running `python load.py` if the CSV headers differ
COLUMN_MAP = {
    "t": "t_s",
    "x": "posE_m",
    "y": "posN_m",
    "yaw": "yawAngle_rad",
    "vx": "Vx_mps",
    "vy": "Vy_mps",
    "omega_z": "yawRate_radps",
    "steer": "roadWheelAngle_rad",
    "throttle": "throttleCmd_percent",
    "brake_fl": "brakeCmd_fl_bar",
    "brake_fr": "brakeCmd_fr_bar",
    "brake_rl": "brakeCmd_rl_bar",
    "brake_rr": "brakeCmd_rr_bar",
}


@dataclass
class PreparedDrive:
    name: str
    position: np.ndarray       # (N, 2) -> x, y
    rotation: np.ndarray       # (N, 2, 2) -> SO(2)
    velocity_body: np.ndarray  # (N, 2) -> vx, vy
    omega_z: np.ndarray        # (N,) -> yaw rate
    controls: np.ndarray       # (N-1, 2) -> [steer, accel]
    dt: np.ndarray             # (N-1,)


def _yaw_to_matrix(yaw: np.ndarray) -> np.ndarray:
    # Convert North-referenced yaw to standard East-CCW math angle.
    # If arrows point backward or mirror turns, swap to `yaw + np.pi / 2`.
    theta = yaw + np.pi / 2.0
    c, s = np.cos(theta), np.sin(theta)
    mat = np.empty((len(yaw), 2, 2), dtype=np.float32)
    mat[:, 0, 0] = c
    mat[:, 0, 1] = -s
    mat[:, 1, 0] = s
    mat[:, 1, 1] = c
    return mat


def load_stanford_drive(csv_path: str | Path, col_map: dict[str, str] = COLUMN_MAP) -> PreparedDrive:
    csv_path = Path(csv_path)
    frame = _read_stanford_csv(csv_path)

    missing = [v for v in col_map.values() if v not in frame.columns]
    if missing:
        raise KeyError(
            f"{csv_path.name} is missing mapped columns {missing}.\n"
            f"Available columns: {list(frame.columns)}"
        )

    ordered_cols = [
        col_map["t"],
        col_map["x"], col_map["y"],
        col_map["yaw"],
        col_map["vx"], col_map["vy"],
        col_map["omega_z"],
        col_map["steer"], col_map["throttle"],
        col_map["brake_fl"], col_map["brake_fr"],
        col_map["brake_rl"], col_map["brake_rr"],
    ]
    values = frame.loc[:, ordered_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{csv_path.name} contains NaN/Inf values")

    dt = np.diff(values[:, 0]).astype(np.float32)
    if np.any(dt <= 0):
        raise ValueError(f"{csv_path.name} has non-positive time increments")

    # Combine [steer, throttle, mean_brake_cmd] -> shape (N-1, 3)
    mean_brake = values[:-1, 9:13].mean(axis=1, keepdims=True)
    controls = np.hstack([values[:-1, 7:9], mean_brake])

    return PreparedDrive(
        name=csv_path.stem,
        position=values[:, 1:3],
        rotation=_yaw_to_matrix(values[:, 3]),
        velocity_body=values[:, 4:6],
        omega_z=values[:, 6],
        controls=controls,
        dt=dt,
    )


def make_horizon_windows(drive: PreparedDrive, horizon: int = 20, max_dt: float | None = None):
    n_steps = len(drive.dt)
    num_windows = n_steps - horizon + 1
    vel_full = np.column_stack([drive.velocity_body, drive.omega_z])

    valid_idx = []
    for i in range(num_windows):
        if max_dt is not None and np.any(drive.dt[i : i + horizon] > max_dt):
            continue
        valid_idx.append(i)

    valid_idx = np.asarray(valid_idx, dtype=np.int64)
    init_pos = drive.position[valid_idx]
    init_rot = drive.rotation[valid_idx]
    init_vel = vel_full[valid_idx]
    ctrl_seq = np.stack([drive.controls[i : i + horizon] for i in valid_idx])
    dt_seq = np.stack([drive.dt[i : i + horizon] for i in valid_idx])
    target_pos = np.stack([drive.position[i + 1 : i + 1 + horizon] for i in valid_idx])

    return init_pos, init_rot, init_vel, ctrl_seq, dt_seq, target_pos

def _read_stanford_csv(csv_path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Skip single-column metadata lines at the top of Stanford DDL CSVs."""
    skip = 0
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.count(",") >= 5:  # Found the real multi-column header
                skip = i
                break
    return pd.read_csv(csv_path, skiprows=skip, nrows=nrows)

if __name__ == "__main__":
    csvs = sorted((DEFAULT_ROOT / "data").rglob("*.csv"))
    print(f"Found {len(csvs)} CSV files:")
    for p in csvs[:10]:
        cols = list(_read_stanford_csv(p, nrows=0).columns)
        print(f" - {p.name} ({len(cols)} cols): {cols[:12]}...")