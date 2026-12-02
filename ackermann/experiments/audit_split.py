"""Audit the train/val/test split for turn balance, speed, spatial separation, and window coverage."""

from __future__ import annotations

import numpy as np

from ackermann.experiments.data import Trajectory, load_split
from ackermann.experiments.eval.metrics import coverage
from ackermann.experiments.utils.params import HORIZON_S


def _min_dist(a: np.ndarray, b: np.ndarray, chunk: int = 500) -> float:
    best = float("inf")
    for i in range(0, len(a), chunk):
        d = np.sqrt(((a[i : i + chunk, None, :] - b[None, :, :]) ** 2).sum(axis=-1)).min()
        if d < best:
            best = float(d)
    return best


def _subsample_xy(logs: list[Trajectory], stride: int = 5) -> np.ndarray:
    return np.concatenate([log.poses[:, :2] for log in logs])[::stride]


def main() -> None:
    train, val, test = load_split()

    eps = 0.005  # rad (~0.29 deg)
    print("=== Turn Balance & Speed ===")
    for name, logs in (("train", train), ("val", val), ("test", test)):
        st = np.concatenate([log.commands[:, 0] for log in logs])
        w = np.concatenate([log.rates[:, 2] for log in logs])
        vx = np.concatenate([log.rates[:, 0] for log in logs])
        dur = sum(log.n_steps * log.dt for log in logs) / 60.0
        left = float((st > eps).mean() * 100.0)
        right = float((st < -eps).mean() * 100.0)
        straight = float((np.abs(st) <= eps).mean() * 100.0)
        print(
            f"{name:<5}: {len(logs):2d} segs, {dur:5.1f} min | "
            f"left={left:4.1f}% right={right:4.1f}% straight={straight:4.1f}% | "
            f"p50/p95|steer|={np.degrees(np.percentile(np.abs(st), 50)):4.2f}/"
            f"{np.degrees(np.percentile(np.abs(st), 95)):4.2f} deg | "
            f"p50/p95|omega|={np.percentile(np.abs(w), 50):.3f}/"
            f"{np.percentile(np.abs(w), 95):.3f} rad/s | "
            f"vx=[{vx.min():.1f}, {vx.mean():.1f}, {vx.max():.1f}]"
        )

    p_tr, p_va, p_te = _subsample_xy(train), _subsample_xy(val), _subsample_xy(test)
    print("\n=== Spatial Disjointness (Min Euclidean Distance) ===")
    print(f"train <-> val : {_min_dist(p_tr, p_va):.2f} m")
    print(f"train <-> test: {_min_dist(p_tr, p_te):.2f} m")
    print(f"val   <-> test: {_min_dist(p_va, p_te):.2f} m")

    h_train = int(round(HORIZON_S / train[0].dt))
    tr_w = sum(max(0, log.n_steps - h_train + 1) for log in train)
    va_w = sum(max(0, log.n_steps - h_train + 1) for log in val)
    print(f"\n=== {HORIZON_S:g}s Train/Val Window Counts (stride 1) ===")
    print(f"train: {tr_w} windows ({sum(log.n_steps >= h_train for log in train)}/{len(train)} segs >= {HORIZON_S:g}s)")
    print(f"val  : {va_w} windows ({sum(log.n_steps >= h_train for log in val)}/{len(val)} segs >= {HORIZON_S:g}s)")

    print("\n=== Test Horizon Coverage ===")
    print(coverage(test))


if __name__ == "__main__":
    main()
