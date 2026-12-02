"""Stanford DDL dataset loader with curviness-stratified spatial sector split.

The track is partitioned into ``N_SECTORS`` contiguous spatial sectors along a
reference lap. Each sector is scored by its steering curviness across all laps,
stratified into low- and high-curviness bins, and shuffled (with a fixed seed)
into train (50%), val (25%), and test (25%) sectors. Every ``(x, y)`` sector
belongs to the same split across all laps, preventing track memorization while
matching corner/speed coverage across train, val, and test.
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ackermann.data.fetch import DEFAULT_ROOT

STRIDE = 10  # 200 Hz -> 20 Hz (dt ~= 0.05 s)
MIN_VX = 1.0
MIN_SEGMENT_S = 6.0
N_SECTORS = 8
BOUNDARY_BUFFER_STEPS = 4  # ~0.2 s (~5 m) trimmed where adjacent sectors change split
SPLIT_SEED = 42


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
) -> list[Trajectory]:
    """Contiguous stretches of one log with ``v_x > MIN_VX``, at least ``min_segment_s`` long."""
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

    return [
        Trajectory(
            name=f"{csv_path.parent.name}/{csv_path.stem}_{k}",
            poses=poses[start:stop],
            rates=rates[start : stop - 1],
            commands=commands[start : stop - 1],
            dt=dt,
            path=str(csv_path),
        )
        for k, (start, stop) in enumerate(_contiguous_runs(vx > MIN_VX, min_len))
    ]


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


def _build_reference_sectors(all_segs: list[Trajectory], n_sectors: int = N_SECTORS):
    """Pick a clean 1-lap reference and partition it into ``n_sectors`` equal-duration bins."""
    single_laps = [s for s in all_segs if 100.0 <= s.n_steps * s.dt <= 125.0]
    ref = min(single_laps or all_segs, key=lambda s: abs(s.n_steps * s.dt - 112.0))
    ref_xy = ref.poses[:-1, :2]
    edges = np.linspace(0, len(ref_xy), n_sectors + 1, dtype=int)
    ref_sector = np.empty(len(ref_xy), dtype=int)
    for k in range(n_sectors):
        ref_sector[edges[k] : edges[k + 1]] = k
    return ref_xy, ref_sector


def _map_to_sectors(seg: Trajectory, ref_xy: np.ndarray, ref_sector: np.ndarray) -> np.ndarray:
    """Assign each step of ``seg`` to its nearest reference-lap sector."""
    xy = seg.poses[:-1, :2]
    d2 = ((xy[:, None, :] - ref_xy[None, :, :]) ** 2).sum(axis=-1)
    return ref_sector[np.argmin(d2, axis=1)]


def _stratified_sector_assignment(
    all_segs: list[Trajectory],
    mapped_sectors: list[np.ndarray],
    n_sectors: int = N_SECTORS,
) -> dict[int, str]:
    """Assign spatial sectors (50% train / 25% val / 25% test) to match steering quantiles."""
    sec_steer: list[np.ndarray] = []
    for k in range(n_sectors):
        parts = [
            np.abs(seg.commands[sec == k, 0])
            for seg, sec in zip(all_segs, mapped_sectors)
            if np.any(sec == k)
        ]
        sec_steer.append(np.concatenate(parts) if parts else np.zeros(1))

    all_idx = set(range(n_sectors))
    n_hold = max(1, n_sectors // 4)
    qs = (50, 75, 90, 95, 99)
    best_score = float("inf")
    best_assign: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None

    for val_s in itertools.combinations(range(n_sectors), n_hold):
        rem = sorted(all_idx - set(val_s))
        for test_s in itertools.combinations(rem, n_hold):
            train_s = tuple(sorted(all_idx - set(val_s) - set(test_s)))
            q_tr = np.percentile(np.concatenate([sec_steer[k] for k in train_s]), qs)
            q_va = np.percentile(np.concatenate([sec_steer[k] for k in val_s]), qs)
            q_te = np.percentile(np.concatenate([sec_steer[k] for k in test_s]), qs)
            score = float(np.abs(q_tr - q_te).sum() + np.abs(q_tr - q_va).sum() + np.abs(q_va - q_te).sum())
            if score < best_score:
                best_score = score
                best_assign = (train_s, val_s, test_s)

    assert best_assign is not None
    train_s, val_s, test_s = best_assign
    assignment: dict[int, str] = {}
    for k in train_s:
        assignment[k] = "train"
    for k in val_s:
        assignment[k] = "val"
    for k in test_s:
        assignment[k] = "test"
    return assignment


def load_split(
    root: str | Path = DEFAULT_ROOT,
    *,
    augment_train: bool = False,
) -> tuple[list[Trajectory], list[Trajectory], list[Trajectory]]:
    """Train / val / test segments from curviness-stratified spatial track sectors."""
    all_segs: list[Trajectory] = []
    for path in _unique_csvs(Path(root)):
        all_segs.extend(_extract_segments(path))

    ref_xy, ref_sector = _build_reference_sectors(all_segs, N_SECTORS)
    mapped = [_map_to_sectors(seg, ref_xy, ref_sector) for seg in all_segs]
    sec_to_split = _stratified_sector_assignment(all_segs, mapped, N_SECTORS)

    split: dict[str, list[Trajectory]] = {"train": [], "val": [], "test": []}
    for seg, sec in zip(all_segs, mapped):
        labels = np.array([sec_to_split[int(k)] for k in sec])
        min_len = max(int(round(MIN_SEGMENT_S / seg.dt)), 2)
        for target_split in ("train", "val", "test"):
            for i, j in _contiguous_runs(labels == target_split, min_len + 2 * BOUNDARY_BUFFER_STEPS):
                a = i + BOUNDARY_BUFFER_STEPS
                b = j - BOUNDARY_BUFFER_STEPS
                if b - a < min_len:
                    continue
                split[target_split].append(
                    Trajectory(
                        name=f"{seg.name}_{target_split}_{a}",
                        poses=seg.poses[a : b + 1],
                        rates=seg.rates[a:b],
                        commands=seg.commands[a:b],
                        dt=seg.dt,
                        path=seg.path,
                    )
                )

    train = split["train"]
    if augment_train:
        train = train + [mirror_log(log) for log in train]
    return train, split["val"], split["test"]
