"""Ackermann dynamics model families."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from escnn import group, gspaces
from escnn import nn as enn

from ackermann.symmetry import (
    GROUP_DX_SIGN,
    GROUP_FEAT_SIGN,
    INCREMENT_DIM,
    WHEELBASE,
    Quotient,
    SymmetricQuotientMLP,
    WorldFeatures,
    apply_body_dx,
    physics_bicycle_tangent,
    symmetrize_feature_stats,
)

HIDDEN = 64
N_HIDDEN = 3

NAIVE = "naive"
QUOTIENT = "quotient"
QUOTIENT_AUG = "quotient_aug"
QUOTIENT_SYM = "quotient_sym"
ESCNN = "escnn"
PHYSICS = "physics"
TRAIN_FAMILIES = (NAIVE, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM, ESCNN)
FAMILIES = (PHYSICS,) + TRAIN_FAMILIES


class BodyMlp(nn.Module):
    """Geometry-free MLP. Writes a tangent correction ``(ρ_x, ρ_y, φ, Δv_x, Δv_y, Δω)``."""

    def __init__(self, in_dim: int, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = int(in_dim)
        for _ in range(int(n_hidden)):
            layers += [nn.Linear(dim, hidden), nn.ReLU()]
            dim = int(hidden)
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dim, INCREMENT_DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(features))


class EscnnQuotientMLP(nn.Module):
    """Exactly equivariant R^6 -> R^6 network under left-right reflection.

    Input:
        (v_x, v_y, omega, steer, throttle, brake)

    Output:
        (rho_x, rho_y, phi, dv_x, dv_y, domega)

    Uses 64 hidden channels, 3 hidden layers, and ReLU.
    Hidden channels use regular representations of C2 so pointwise ReLU is
    exactly equivariant.
    """

    requires_symmetric_feature_stats = True

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__()
        if hidden % 2:
            raise ValueError("hidden must be even")

        self.gspace = gspaces.no_base_space(group.cyclic_group(2))
        trivial = self.gspace.trivial_repr
        sign = self.gspace.fibergroup.irrep(1)
        regular = self.gspace.regular_repr

        # Input: (vx, vy, omega, steer, throttle, brake)
        self.in_type = enn.FieldType(self.gspace, [trivial, sign, sign, sign, trivial, trivial])
        self.hidden_type = enn.FieldType(self.gspace, [regular] * (hidden // 2))

        # Output: (dx, dy, dtheta, dvx, dvy, domega)
        self.out_type = enn.FieldType(self.gspace, [trivial, sign, sign, trivial, sign, sign])

        self.hidden_layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        current_type = self.in_type
        for _ in range(int(n_hidden)):
            self.hidden_layers.append(enn.Linear(current_type, self.hidden_type))
            self.activations.append(enn.ReLU(self.hidden_type))
            current_type = self.hidden_type

        self.out = enn.Linear(current_type, self.out_type)
        with torch.no_grad():
            self.out.weights.zero_()
            if self.out.bias is not None:
                self.out.bias.zero_()

        self.register_buffer("feat_sign", torch.tensor(GROUP_FEAT_SIGN, dtype=torch.float32))
        self.register_buffer("dx_sign", torch.tensor(GROUP_DX_SIGN, dtype=torch.float32))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = enn.GeometricTensor(features, self.in_type)
        for linear, activation in zip(self.hidden_layers, self.activations):
            x = activation(linear(x))
        return self.out(x).tensor

    @torch.no_grad()
    def equivariance_error(self, features: torch.Tensor) -> torch.Tensor:
        """Maximum absolute reflection-equivariance error."""
        mirrored_features = features * self.feat_sign[1]
        prediction = self(features)
        mirrored_prediction = self(mirrored_features)
        expected = prediction * self.dx_sign[1]
        return (mirrored_prediction - expected).abs().max()


class BodyStep(nn.Module):
    """Physics and a learned correction, summed in tangent space, then one ``Exp``.

    Both the frozen calibrated bicycle and the network map the current state to a
    tangent increment ``ξ = (ρ_x, ρ_y, φ, Δv_x, Δv_y, Δω)`` (body twist times ``dt``
    plus rate changes). They are added in that vector space and integrated once:
    ``pose' = pose · Exp(ρ + ρ̂)``, ``rates' = rates + Δ + Δ̂``.

    The output layer starts at zero, so an untrained model is the physics
    baseline. Only ``neural`` is optimized; the physics constants are fit once on
    the train logs and kept as buffers. The mirror acts linearly on ``ξ``
    (``GROUP_DX_SIGN``) and commutes with ``Exp``, so a mirror-equivariant
    correction keeps the whole step mirror-equivariant.
    """

    def __init__(self, net: nn.Module, features: nn.Module) -> None:
        super().__init__()
        self.neural = net
        self.feature_map = features
        self.physics = PhysicsBicycle()
        dim = int(getattr(features, "dim"))
        self.register_buffer("feat_mean", torch.zeros(dim))
        self.register_buffer("feat_scale", torch.ones(dim))

    def set_feature_stats(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        if (isinstance(self.neural, SymmetricQuotientMLP) or getattr(self.neural, "requires_symmetric_feature_stats", False)):
            mean, scale = symmetrize_feature_stats(mean, scale)
        with torch.no_grad():
            self.feat_mean.copy_(mean.reshape_as(self.feat_mean).to(self.feat_mean))
            self.feat_scale.copy_(scale.reshape_as(self.feat_scale).to(self.feat_scale).clamp_min(1e-6))

    def body_dx(self, pose: torch.Tensor, rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        feat = (self.feature_map(pose, rates, command) - self.feat_mean) / self.feat_scale
        return self.neural(feat)

    def step(
        self,
        pose: torch.Tensor,
        rates: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xi = self.physics.tangent(rates, command, dt) + self.body_dx(pose, rates, command)
        return apply_body_dx(pose, rates, xi)

    def rollout(self, pose: torch.Tensor, rates: torch.Tensor, commands: torch.Tensor, dt: float) -> torch.Tensor:
        preds = []
        for t in range(commands.shape[-2]):
            pose, rates = self.step(pose, rates, commands[..., t, :], dt)
            preds.append(pose)
        return torch.stack(preds, dim=-2)


class PhysicsBicycle(nn.Module):
    """Calibrated bicycle (see ``physics_bicycle_tangent``). Four constants, no network.

    Built uncalibrated (kinematic bicycle at constant speed). ``fit`` sets the
    understeer gradient ``K`` and the speed model ``(a, b, c)`` by least squares on
    the training logs only.
    """

    UNDERSTEER_GRID = np.linspace(0.0, 0.05, 5001)

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("understeer", torch.zeros(()))
        self.register_buffer("accel", torch.zeros(3))

    def fit(self, logs: list) -> dict[str, float]:
        vx = np.concatenate([log.rates[:-1, 0] for log in logs])
        vx_next = np.concatenate([log.rates[1:, 0] for log in logs])
        omega = np.concatenate([log.rates[:-1, 2] for log in logs])
        steer, throttle, brake = np.concatenate([log.commands[:-1] for log in logs]).T
        dt = float(logs[0].dt)

        # Understeer gradient: the K whose yaw-rate law best matches the measured yaw rate.
        drive = vx * np.tan(steer)
        mse = [np.mean((omega - drive / (WHEELBASE + k * vx**2)) ** 2) for k in self.UNDERSTEER_GRID]
        understeer = float(self.UNDERSTEER_GRID[int(np.argmin(mse))])

        # Speed model: finite-difference acceleration on (throttle, -brake, -1).
        design = np.column_stack((throttle, -brake, -np.ones_like(vx)))
        accel, *_ = np.linalg.lstsq(design, (vx_next - vx) / dt, rcond=None)

        with torch.no_grad():
            self.understeer.fill_(understeer)
            self.accel.copy_(torch.as_tensor(accel, dtype=self.accel.dtype))
        return {
            "understeer_s2_per_m": understeer,
            "accel_per_throttle_pct": float(accel[0]),
            "decel_per_brake_bar": float(accel[1]),
            "decel_const_mps2": float(accel[2]),
        }

    def tangent(self, rates: torch.Tensor, command: torch.Tensor, dt: float) -> torch.Tensor:
        """Tangent increment ``(ρ_x, ρ_y, φ, Δv_x, Δv_y, Δω)``; see ``physics_bicycle_tangent``."""
        return physics_bicycle_tangent(rates, command, dt, understeer=self.understeer, accel=self.accel)

    def step(
        self,
        pose: torch.Tensor,
        rates: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_body_dx(pose, rates, self.tangent(rates, command, dt))

    def rollout(self, pose: torch.Tensor, rates: torch.Tensor, commands: torch.Tensor, dt: float) -> torch.Tensor:
        preds = []
        for t in range(commands.shape[-2]):
            pose, rates = self.step(pose, rates, commands[..., t, :], dt)
            preds.append(pose)
        return torch.stack(preds, dim=-2)


def load_state(model: nn.Module, payload: dict) -> None:
    model.load_state_dict(payload["state"])


def make_model(family: str) -> nn.Module:
    if family == PHYSICS:
        return PhysicsBicycle()
    if family == NAIVE:
        return BodyStep(BodyMlp(WorldFeatures.dim), WorldFeatures())
    if family in (QUOTIENT, QUOTIENT_AUG):
        return BodyStep(BodyMlp(Quotient.dim), Quotient())
    if family == QUOTIENT_SYM:
        return BodyStep(SymmetricQuotientMLP(BodyMlp(Quotient.dim)), Quotient())
    if family == ESCNN:
        return BodyStep(EscnnQuotientMLP(), Quotient())
    raise ValueError(f"unknown family {family}")
