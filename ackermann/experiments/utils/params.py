"""Ackermann experiment constants."""

from __future__ import annotations

from pathlib import Path

from ackermann.experiments.models import ESCNN, NAIVE, PHYSICS, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM

HORIZON_S = 5.0
TEST_HORIZONS_S = (1.0, 5.0, 10.0)
HEADING_LENGTH = 20.0
EPOCHS = 30
BATCH = 256
LR = 1e-3
LR_MIN = 1e-5
SEEDS = (0, 1, 2, 3, 4)

RUNS = Path(__file__).resolve().parents[3] / "runs" / "ackermann"
EVAL = RUNS / "eval"

FAMILIES = (PHYSICS, NAIVE, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM, ESCNN)
TRAIN_FAMILIES = (NAIVE, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM, ESCNN)


def run_dir(family: str, seed: int) -> Path:
    return RUNS / family / f"seed_{int(seed)}"


def eval_dir(family: str, seed: int) -> Path:
    return EVAL / family / f"seed_{int(seed)}"


def n_params(model) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
