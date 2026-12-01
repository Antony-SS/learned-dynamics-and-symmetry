"""Argparse helpers for Ackermann train / test CLIs."""

from __future__ import annotations

import argparse

from quadrotor.geometry import train_device
from ackermann.experiments.data import load_split
from ackermann.experiments.eval.metrics import coverage, eval_model, family_summary, load_physics
from ackermann.experiments.models import PHYSICS
from ackermann.experiments.train.lib import list_seeds, load_trained, train_family
from ackermann.experiments.utils.params import TEST_HORIZONS_S


def _test_columns() -> str:
    return "  ".join(f"{h:g}s" for h in TEST_HORIZONS_S) + "  full"


def _fmt(row: dict) -> str:
    parts = []
    for key in [f"{h:g}s" for h in TEST_HORIZONS_S] + ["full"]:
        parts.append(f"{row[key]['position_mae']:.4f}/{row[key]['heading_mae']:.3f}")
    return "  ".join(parts)


def train_main(family: str) -> None:
    parser = argparse.ArgumentParser(description=f"Train {family}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto (MPS if available), cpu, mps, cuda")
    args = parser.parse_args()
    kwargs = {"device": train_device(args.device)}
    if args.epochs is not None:
        kwargs["epochs"] = args.epochs
    train_family(family, args.seed, **kwargs)


def test_main(family: str) -> None:
    parser = argparse.ArgumentParser(description=f"Test-set xyyaw for {family}")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="auto", help="auto (MPS if available), cpu, mps, cuda")
    args = parser.parse_args()
    device = train_device(args.device)
    _train, _val, test = load_split()
    print(coverage(test), flush=True)
    if family == PHYSICS:
        model = load_physics(device)
        print(f"{'seed':6s}  pos/heading MAE at {_test_columns()}", flush=True)
        row = eval_model(model, test, family, 0, device=device)
        print(f"{'phys':<6s}  {_fmt(row)}", flush=True)
        return
    seeds = list_seeds(family) if args.all or args.seed is None else [args.seed]
    if args.seed is not None and not args.all:
        seeds = [args.seed]
    if not seeds:
        raise SystemExit(f"no checkpoints under runs/ackermann/{family}/")
    print(f"{'seed':6s}  pos/heading MAE at {_test_columns()}", flush=True)
    for seed in seeds:
        model = load_trained(family, seed, device=device)
        row = eval_model(model, test, family, seed, device=device)
        print(f"{seed:<6d}  {_fmt(row)}", flush=True)
    if len(seeds) > 1:
        family_summary(family)
        print(f"wrote runs/ackermann/eval/{family}/summary.json", flush=True)
