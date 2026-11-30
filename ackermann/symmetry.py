"""Quotient features, the left-right mirror average, and the body-increment lift for Ackermann vehicles.

State: ``(pose, rates)`` where ``pose = (x, y, θ) ∈ SE(2)`` and
``rates = (v_x, v_y, ω) ∈ ℝ³`` (body longitudinal velocity, lateral velocity, yaw rate).
Control: ``command = (δ, τ_throttle, b_brake) ∈ ℝ³`` (road wheel steering angle,
throttle %, mean brake pressure).

* **Continuous spatial symmetry** ``SE(2)``: drops ``(x, y, θ)``, leaving the 6-D
  quotient ``(v_x, v_y, ω, δ, τ_throttle, b_brake)``.
* **Discrete morphological symmetry** ``Z₂``: left-right reflection through the
  vehicle's longitudinal ``xz`` plane. Polar quantities ``(v_x, τ_throttle, b_brake, Δx, Δv_x)``
  are unchanged; axial/lateral quantities ``(v_y, ω, δ, Δy, Δθ, Δv_y, Δω)`` flip sign.
"""

from __future__ import annotations

import torch
import torch.nn as nn

WHEELBASE = 2.63  # VW Golf wheelbase (m)
N_GROUP = 2
QUOTIENT_DIM = 6
WORLD_DIM = 9
INCREMENT_DIM = 6

# Quotient row: (vx, vy, omega, steer, throttle, brake).
GROUP_FEAT_SIGN = (
    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0, -1.0, 1.0, 1.0),
)
# Increment: (dx, dy, dtheta, dvx, dvy, domega).
GROUP_DX_SIGN = (
    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0, 1.0, -1.0, -1.0),
)


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles to ``[-π, π)``."""
    return (angle + torch.pi) % (2.0 * torch.pi) - torch.pi


def apply_pose_dx(pose: torch.Tensor, dx_pose: torch.Tensor) -> torch.Tensor:
    """Compose a planar pose ``(x, y, θ)`` with a body step ``(Δx, Δy, Δθ)``."""
    cosine = torch.cos(pose[..., 2])
    sine = torch.sin(pose[..., 2])
    x = pose[..., 0] + cosine * dx_pose[..., 0] - sine * dx_pose[..., 1]
    y = pose[..., 1] + sine * dx_pose[..., 0] + cosine * dx_pose[..., 1]
    theta = wrap_angle(pose[..., 2] + dx_pose[..., 2])
    return torch.stack((x, y, theta), dim=-1)


def apply_body_dx(
    pose: torch.Tensor, rates: torch.Tensor, dx_body: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply body increment ``(Δx, Δy, Δθ, Δv_x, Δv_y, Δω)``."""
    next_pose = apply_pose_dx(pose, dx_body[..., 0:3])
    next_rates = rates + dx_body[..., 3:6]
    return next_pose, next_rates


def physics_bicycle_step(
    pose: torch.Tensor,
    rates: torch.Tensor,
    command: torch.Tensor,
    dt: float,
    wheelbase: float = WHEELBASE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kinematic bicycle step using current ``v_x`` and steering angle ``δ``."""
    vx = rates[..., 0]
    steer = command[..., 0]
    omega_kin = (vx / wheelbase) * torch.tan(steer)
    zeros = torch.zeros_like(vx)
    dx_pose = torch.stack((vx * dt, zeros, omega_kin * dt), dim=-1)
    next_pose = apply_pose_dx(pose, dx_pose)
    next_rates = torch.stack((vx, zeros, omega_kin), dim=-1)
    return next_pose, next_rates


def world_features(pose: torch.Tensor, rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """9-D world features ``(x, y, θ, v_x, v_y, ω, δ, τ_throttle, b_brake)``."""
    return torch.cat((pose, rates, command), dim=-1)


def quotient_features(rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """6-D quotient features ``(v_x, v_y, ω, δ, τ_throttle, b_brake)``."""
    return torch.cat((rates, command), dim=-1)


def group_features(features: torch.Tensor) -> torch.Tensor:
    """Both mirror images of 6-D quotient rows. Shape ``(2, B, 6)``."""
    signs = features.new_tensor(GROUP_FEAT_SIGN)
    return features.unsqueeze(0) * signs.unsqueeze(1)


def symmetrize_feature_stats(mean: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror-invariant mean and std for the 6-D quotient features."""
    second_moment = scale.square() + mean.square()
    sym_mean = group_features(mean.unsqueeze(0)).mean(dim=0).squeeze(0)
    sym_second = group_features(second_moment.unsqueeze(0)).abs().mean(dim=0).squeeze(0)
    sym_scale = (sym_second - sym_mean.square()).clamp_min(0.0).sqrt()
    return sym_mean, sym_scale


class Quotient(nn.Module):
    """``(pose, rates, command)`` → 6-D quotient features. Pose is dropped."""

    dim = QUOTIENT_DIM

    def forward(self, pose: torch.Tensor, rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        del pose
        return quotient_features(rates, command)


class WorldFeatures(nn.Module):
    """``(pose, rates, command)`` → 9-D world features."""

    dim = WORLD_DIM

    def forward(self, pose: torch.Tensor, rates: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        return world_features(pose, rates, command)


class SymmetricQuotientMLP(nn.Module):
    """Make any ``ℝ⁶ → ℝ⁶`` network exactly equivariant to the left-right mirror."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("feat_sign", torch.tensor(GROUP_FEAT_SIGN))
        self.register_buffer("dx_sign", torch.tensor(GROUP_DX_SIGN))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        stacked = (features.unsqueeze(0) * self.feat_sign.unsqueeze(1)).reshape(N_GROUP * batch, QUOTIENT_DIM)
        raw = self.net(stacked).reshape(N_GROUP, batch, INCREMENT_DIM)
        return (raw * self.dx_sign.unsqueeze(1)).mean(dim=0)
