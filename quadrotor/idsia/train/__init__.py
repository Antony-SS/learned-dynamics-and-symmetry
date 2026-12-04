"""Train the three leftover families."""

from quadrotor.idsia.train.lib import list_seeds, load_trained, train_family
from quadrotor.idsia.train.models import EscnnQuadMLP, PhysQuotient, EscnnQuadDynamicsNet, PhysQuotientEscnn, PhysQuotientSym, SymmetryQuadDynamicsNet, make_model

__all__ = [
    "EscnnQuadDynamicsNet",
    "EscnnQuadMLP",
    "PhysQuotient",
    "PhysQuotientEscnn",
    "PhysQuotientSym",
    "SymmetryQuadDynamicsNet",
    "list_seeds",
    "load_trained",
    "make_model",
    "train_family",
]
