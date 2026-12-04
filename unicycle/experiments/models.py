"""Commanded body-step families. Learned output is (Δx, Δy, Δθ, Δv, Δω)."""

from __future__ import annotations

import torch
import torch.nn as nn

from escnn import group, gspaces
from escnn import nn as enn

from unicycle.symmetry import (
    SymmetricQuotientMLP,
    Quotient,
    WorldFeatures,
    apply_body_dx,
    apply_pose_dx,
    physics_body_dx,
    symmetrize_feature_stats,
    GROUP_FEAT_SIGN,
    GROUP_DX_SIGN,
)

HIDDEN = 32
N_HIDDEN = 3

NAIVE = "naive"
QUOTIENT = "quotient"
QUOTIENT_AUG = "quotient_aug"
QUOTIENT_SYM = "quotient_sym"
ESCNN = "escnn"
PHYSICS = "physics"
TRAIN_FAMILIES = (NAIVE, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM, ESCNN)
FAMILIES = (PHYSICS,) + TRAIN_FAMILIES


# ---------------------------------------------------------------------
# Ordinary MLP
# ---------------------------------------------------------------------

class BodyMlp(nn.Module):
    """Geometry-free MLP. Writes ``(Δx, Δy, Δθ, Δv, Δω)``."""

    def __init__(self, in_dim: int, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = int(in_dim)
        for _ in range(int(n_hidden)):
            layers += [nn.Linear(dim, hidden), nn.ReLU()]
            dim = int(hidden)
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dim, 5)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(features))


# ---------------------------------------------------------------------
# escnn C2-equivariant MLP
# ---------------------------------------------------------------------

class EscnnQuotientMLP(nn.Module):
    """Exactly equivariant R^4 -> R^5 network under left-right reflection.

    Input:
        (v, omega, v_cmd, omega_cmd)

    Output:
        (dx, dy, dtheta, dv, domega)

    Uses 32 hidden channels, 3 hidden layers, and ReLU.

    Hidden channels use regular representations of C2.
    Reflection swaps the two channels in each regular-representation pair,
    making pointwise ReLU exactly equivariant.
    """

    requires_symmetric_feature_stats = True

    def __init__(
        self,
        hidden: int = HIDDEN,
        n_hidden: int = N_HIDDEN,
    ) -> None:
        super().__init__()

        if hidden % 2:
            raise ValueError("hidden must be even")

        # Reflection group C2 = {identity, mirror}
        self.gspace = gspaces.no_base_space(
            group.cyclic_group(2)
        )

        trivial = self.gspace.trivial_repr
        sign = self.gspace.fibergroup.irrep(1)
        regular = self.gspace.regular_repr

        # Input representation:
        # v, omega, v_cmd, omega_cmd
        self.in_type = enn.FieldType(
            self.gspace,
            [trivial, sign, trivial, sign],
        )

        # hidden/2 copies of the 2D regular representation
        self.hidden_type = enn.FieldType(
            self.gspace,
            [regular] * (hidden // 2),
        )

        # Output representation:
        # dx, dy, dtheta, dv, domega
        self.out_type = enn.FieldType(
            self.gspace,
            [trivial, sign, sign, trivial, sign],
        )

        self.hidden_layers = nn.ModuleList()
        self.activations = nn.ModuleList()

        current_type = self.in_type

        for _ in range(n_hidden):
            self.hidden_layers.append(
                enn.Linear(current_type, self.hidden_type)
            )

            self.activations.append(
                enn.ReLU(self.hidden_type)
            )

            current_type = self.hidden_type

        self.out = enn.Linear(
            current_type,
            self.out_type,
        )

        # Match the zero-initialized output of BodyMlp.
        with torch.no_grad():
            self.out.weights.zero_()

            if self.out.bias is not None:
                self.out.bias.zero_()

        self.register_buffer(
            "feat_sign",
            torch.tensor(GROUP_FEAT_SIGN, dtype=torch.float32),
        )

        self.register_buffer(
            "dx_sign",
            torch.tensor(GROUP_DX_SIGN, dtype=torch.float32),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = enn.GeometricTensor(
            features,
            self.in_type,
        )

        for linear, activation in zip(
            self.hidden_layers,
            self.activations,
        ):
            x = activation(linear(x))

        return self.out(x).tensor

    @torch.no_grad()
    def equivariance_error(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Maximum absolute reflection-equivariance error."""

        mirrored_features = features * self.feat_sign[1]

        prediction = self(features)
        mirrored_prediction = self(mirrored_features)

        expected = prediction * self.dx_sign[1]

        return (mirrored_prediction - expected).abs().max()


# ---------------------------------------------------------------------
# Body-step wrapper
# ---------------------------------------------------------------------

class BodyStep(nn.Module):
    def __init__(self, net: nn.Module, features: nn.Module) -> None:
        super().__init__()
        self.neural = net
        self.feature_map = features
        dim = int(getattr(features, "dim"))
        self.register_buffer("feat_mean", torch.zeros(dim))
        self.register_buffer("feat_scale", torch.ones(dim))

    def set_feature_stats(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        if (isinstance(self.neural, SymmetricQuotientMLP) or getattr(self.neural, "requires_symmetric_feature_stats", False)):
            # The group average mirrors normalized features; keep the mirror at raw ω = 0.
            mean, scale = symmetrize_feature_stats(mean, scale)
        with torch.no_grad():
            self.feat_mean.copy_(mean.reshape_as(self.feat_mean).to(self.feat_mean))
            self.feat_scale.copy_(scale.reshape_as(self.feat_scale).to(self.feat_scale).clamp_min(1e-6))

    def body_dx(self, pose: torch.Tensor, rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        """Body increment ``(Δx, Δy, Δθ, Δv, Δω)``, sideslip included."""
        feat = (self.feature_map(pose, rates, command) - self.feat_mean) / self.feat_scale
        return self.neural(feat)

    def step(
        self,
        pose: torch.Tensor,
        rates: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del dt
        return apply_body_dx(pose, rates, self.body_dx(pose, rates, command))

    def rollout(self, pose: torch.Tensor, rates: torch.Tensor, commands: torch.Tensor, dt: float) -> torch.Tensor:
        """Open-loop poses after each command. ``commands`` is (..., T, 2)."""
        preds = []
        for t in range(commands.shape[-2]):
            pose, rates = self.step(pose, rates, commands[..., t, :], dt)
            preds.append(pose)
        return torch.stack(preds, dim=-2)


# ---------------------------------------------------------------------
# Physics model
# ---------------------------------------------------------------------

class PhysicsUnicycle(nn.Module):
    """Ideal unicycle on commanded (v, ω). No parameters."""

    def body_dx(self, pose: torch.Tensor, rates: torch.Tensor, command: torch.Tensor, dt: float) -> torch.Tensor:
        del pose, rates
        return physics_body_dx(command, dt)

    def step(
        self,
        pose: torch.Tensor,
        rates: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rates
        dx = physics_body_dx(command, dt)
        return apply_pose_dx(pose, dx), command

    def rollout(self, pose: torch.Tensor, rates: torch.Tensor, commands: torch.Tensor, dt: float) -> torch.Tensor:
        preds = []
        for t in range(commands.shape[-2]):
            pose, rates = self.step(pose, rates, commands[..., t, :], dt)
            preds.append(pose)
        return torch.stack(preds, dim=-2)


# ---------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------

def load_state(model: nn.Module, payload: dict) -> None:
    model.load_state_dict(payload["state"])


def make_model(family: str) -> nn.Module:
    if family == PHYSICS:
        return PhysicsUnicycle()
    if family == NAIVE:
        return BodyStep(BodyMlp(WorldFeatures.dim), WorldFeatures())
    if family in (QUOTIENT, QUOTIENT_AUG):
        return BodyStep(BodyMlp(Quotient.dim), Quotient())
    if family == QUOTIENT_SYM:
        return BodyStep(SymmetricQuotientMLP(BodyMlp(Quotient.dim)), Quotient())
    if family == ESCNN:
        return BodyStep(EscnnQuotientMLP(), Quotient())
    raise ValueError(f"unknown family {family}")
