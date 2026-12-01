"""Ackermann dynamics model families."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ackermann.symmetry import (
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
PHYSICS = "physics"
TRAIN_FAMILIES = (NAIVE, QUOTIENT, QUOTIENT_AUG, QUOTIENT_SYM)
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
        if isinstance(self.neural, SymmetricQuotientMLP):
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
    raise ValueError(f"unknown family {family}")
