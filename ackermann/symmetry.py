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


def compose_pose(pose: torch.Tensor, relative: torch.Tensor) -> torch.Tensor:
    """Group product ``pose · relative`` on SE(2), both as ``(x, y, θ)``."""
    cosine = torch.cos(pose[..., 2])
    sine = torch.sin(pose[..., 2])
    x = pose[..., 0] + cosine * relative[..., 0] - sine * relative[..., 1]
    y = pose[..., 1] + sine * relative[..., 0] + cosine * relative[..., 1]
    theta = wrap_angle(pose[..., 2] + relative[..., 2])
    return torch.stack((x, y, theta), dim=-1)


def se2_exp(xi: torch.Tensor) -> torch.Tensor:
    """Exact ``Exp: se(2) → SE(2)`` for body tangent coordinates ``ξ = (ρ_x, ρ_y, φ)``.

    The result is the relative pose reached by holding the body twist ``ξ / dt``
    constant for one step: a circular arc, not "translate, then rotate".
    Uses ``V(φ) = [[sin φ / φ, −(1 − cos φ) / φ], [(1 − cos φ) / φ, sin φ / φ]]``,
    with Taylor terms near ``φ = 0``.
    """
    rho_x, rho_y, phi = xi[..., 0], xi[..., 1], xi[..., 2]
    small = phi.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(phi), phi)
    phi2 = phi.square()
    a = torch.where(small, 1.0 - phi2 / 6.0, torch.sin(safe) / safe)
    b = torch.where(small, phi / 2.0 - phi * phi2 / 24.0, (1.0 - torch.cos(safe)) / safe)
    return torch.stack((a * rho_x - b * rho_y, b * rho_x + a * rho_y, phi), dim=-1)


def apply_body_dx(
    pose: torch.Tensor, rates: torch.Tensor, dx_body: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate one tangent increment ``(ρ_x, ρ_y, φ, Δv_x, Δv_y, Δω)``.

    ``pose' = pose · Exp(ρ_x, ρ_y, φ)`` on SE(2), and ``rates' = rates + Δrates``
    in the body frame (the rates live in a vector space).
    """
    next_pose = compose_pose(pose, se2_exp(dx_body[..., 0:3]))
    next_rates = rates + dx_body[..., 3:6]
    return next_pose, next_rates


def physics_bicycle_tangent(
    rates: torch.Tensor,
    command: torch.Tensor,
    dt: float,
    wheelbase: float = WHEELBASE,
    understeer: float | torch.Tensor = 0.0,
    accel: tuple[float, float, float] | torch.Tensor = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Calibrated bicycle as a tangent increment ``(ρ_x, ρ_y, φ, Δv_x, Δv_y, Δω)``.

    * Yaw rate: ``ω = v_x tan δ / (L + K v_x²)``. ``K = 0`` is the kinematic bicycle.
    * Speed: ``v̇_x = a · throttle − b · brake − c`` with ``accel = (a, b, c)``.
      All zeros holds ``v_x`` constant.

    Pose part: the body twist ``(v_x, 0, ω)`` times ``dt`` (no sideslip). Rate part:
    ``v_x`` changes by ``v̇_x dt`` (clamped so speed stays ≥ 0), and ``v_y``, ``ω``
    move to the model's values at the new speed (``0`` and the yaw-rate law).
    Pose does not enter: the increment is SE(2)-invariant. Both laws commute
    with the left-right mirror (``δ``, ``ω``, ``v_y`` flip; ``v_x``, throttle, brake do not).
    """
    vx, vy, omega_now = rates[..., 0], rates[..., 1], rates[..., 2]
    steer, throttle, brake = command[..., 0], command[..., 1], command[..., 2]
    omega = vx * torch.tan(steer) / (wheelbase + understeer * vx.square())
    vx_dot = accel[0] * throttle - accel[1] * brake - accel[2]
    next_vx = (vx + vx_dot * dt).clamp_min(0.0)
    next_omega = next_vx * torch.tan(steer) / (wheelbase + understeer * next_vx.square())
    return torch.stack(
        (vx * dt, torch.zeros_like(vx), omega * dt, next_vx - vx, -vy, next_omega - omega_now),
        dim=-1,
    )


def physics_bicycle_step(
    pose: torch.Tensor,
    rates: torch.Tensor,
    command: torch.Tensor,
    dt: float,
    **params,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Physics only: integrate ``physics_bicycle_tangent`` with ``apply_body_dx``."""
    return apply_body_dx(pose, rates, physics_bicycle_tangent(rates, command, dt, **params))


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
