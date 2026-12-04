"""The leftover families we train.

- ``phys_quotient``: frozen Crazyflie RK4 + body residual on the quotient
- ``phys_quotient_aug``: same model as ``phys_quotient``, trained on mirror-augmented flights
- ``phys_quotient_sym``: same RK4 + residual, Reynolds-averaged over Z₂×Z₂
- ``phys_quotient_escnn``: same RK4 + Z₂×Z₂-equivariant escnn steerable MLP
- ``sym_quad_dynamics``: quotient + Z₂×Z₂, rigid-body integrate (no analytic Crazyflie model)
- ``escnn_quad_dynamics``: quotient + Z₂×Z₂-equivariant escnn MLP, rigid-body integrate

The MLP always writes body ``(Δp, Δv, Δθ, Δω)``. Polar parts lift through ``R``.
- ``phys_res_retrain``: their phys+res (RK4 + MLP on the normalized world chart),
  retrained here; the published checkpoint stays a loaded baseline in ``baselines/``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from escnn import group, gspaces
from escnn import nn as enn

from quadrotor.geometry import _so3_exp
from quadrotor.idsia.baselines.published import BaseQuadModel, PhysQuadModel, PhysResQuadModel, ResidualQuadModel
from quadrotor.symmetry import N_GROUP, ORBIT_AXIAL, ORBIT_POLAR, Orbit, Quotient, apply_body_dx, apply_orbit_element, quotient, symmetrize_feature_stats

HIDDEN = 64
N_HIDDEN = 5


class NaiveResidual(nn.Module):
    """Geometry-free MLP ``ℝ^{in} → ℝ^{12}`` writing body ``(Δp, Δv, Δθ, Δω)``."""

    def __init__(self, in_dim: int, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        layers: list[nn.Module] = []
        dim = self.in_dim
        for _ in range(int(n_hidden)):
            layers += [nn.Linear(dim, hidden), nn.ReLU()]
            dim = int(hidden)
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dim, 12)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(features))


class EscnnQuadMLP(nn.Module):
    """Exactly Z₂×Z₂-equivariant R¹³ → R¹² network under airframe mirrors.

    Input:
        13-D quotient ``(g_body, v_body, ω, Ω)`` where motors ``Ω`` are ordered
        ``(m1, m2, m3, m4)`` (front-right, back-right, back-left, front-left).

    Output:
        12-D body increment ``(Δp, Δv, Δθ, Δω)``.

    Uses 64 hidden channels, 5 hidden layers, and ReLU. Hidden channels use
    regular representations of ``Klein4`` (Z₂×Z₂) so pointwise ReLU is exactly
    equivariant. Motors are permuted to ``(m1, m4, m2, m3)`` to match the
    group's regular representation basis.
    """

    requires_symmetric_feature_stats = True
    _INPUT_PERM = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 10, 11)

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__()
        if hidden % 4:
            raise ValueError("hidden must be divisible by 4")

        self.gspace = gspaces.no_base_space(group.klein4_group())
        irreps = {ir.id: ir for ir in self.gspace.fibergroup.irreps()}
        rep_pp = irreps[((0,), (0,), 0)]  # +1 under xz and yz mirrors
        rep_pm = irreps[((0,), (1,), 0)]  # flips under xz mirror (y -> -y)
        rep_mp = irreps[((1,), (0,), 0)]  # flips under yz mirror (x -> -x)
        rep_mm = irreps[((1,), (1,), 0)]  # flips under single mirrors, +1 under 180z
        regular = self.gspace.regular_repr

        # Input: g_body (polar), v_body (polar), omega (axial), motors (regular)
        self.in_type = enn.FieldType(
            self.gspace,
            [
                rep_mp, rep_pm, rep_pp,
                rep_mp, rep_pm, rep_pp,
                rep_pm, rep_mp, rep_mm,
                regular,
            ],
        )
        self.hidden_type = enn.FieldType(self.gspace, [regular] * (hidden // 4))
        # Output: dp (polar), dv (polar), dtheta (axial), domega (axial)
        self.out_type = enn.FieldType(
            self.gspace,
            [
                rep_mp, rep_pm, rep_pp,
                rep_mp, rep_pm, rep_pp,
                rep_pm, rep_mp, rep_mm,
                rep_pm, rep_mp, rep_mm,
            ],
        )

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

        self.register_buffer("input_perm", torch.tensor(self._INPUT_PERM, dtype=torch.long), persistent=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = enn.GeometricTensor(features.index_select(-1, self.input_perm), self.in_type)
        for linear, activation in zip(self.hidden_layers, self.activations):
            x = activation(linear(x))
        return self.out(x).tensor

    @torch.no_grad()
    def equivariance_error(self, features: torch.Tensor) -> torch.Tensor:
        """Maximum absolute Z₂×Z₂ equivariance error across all 4 group elements."""
        prediction = self(features)
        max_err = features.new_zeros(())
        for index in range(N_GROUP):
            mirrored_in = apply_orbit_element(features, index)
            mirrored_out = self(mirrored_in)
            polar = features.new_tensor(ORBIT_POLAR[index])
            axial = features.new_tensor(ORBIT_AXIAL[index])
            dx_sign = torch.cat((polar, polar, axial, axial), dim=-1)
            expected = prediction * dx_sign
            max_err = torch.maximum(max_err, (mirrored_out - expected).abs().max())
        return max_err


class BodyLeftover(BaseQuadModel):
    """MLP leftover in the body. Subclasses choose how to integrate it."""

    def __init__(self, residual: nn.Module, features: nn.Module) -> None:
        super().__init__()
        self.neural = residual
        self.feature_map = features
        dim = int(getattr(features, "dim"))
        self.register_buffer("feat_mean", torch.zeros(dim))
        self.register_buffer("feat_scale", torch.ones(dim))

    def set_feature_stats(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        if (isinstance(self.neural, Orbit) or getattr(self.neural, "requires_symmetric_feature_stats", False)):
            # The orbit mirrors standardized features, so the standardization
            # must be mirror-invariant for exact equivariance.
            mean, scale = symmetrize_feature_stats(mean, scale)
        with torch.no_grad():
            self.feat_mean.copy_(mean.reshape_as(self.feat_mean).to(self.feat_mean))
            self.feat_scale.copy_(scale.reshape_as(self.feat_scale).to(self.feat_scale).clamp_min(1e-6))

    def body_dx(self, x: torch.Tensor, u: torch.Tensor, rotation: torch.Tensor | None = None) -> torch.Tensor:
        feat = (self.feature_map(x, u, rotation) - self.feat_mean) / self.feat_scale
        return self.neural(feat)


class NaiveBodyStep(BodyLeftover):
    """Integrate the body increment from the current state. No analytic physics."""

    def one_step(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        rotation = _so3_exp(x[:, 6:9])  # once per step, shared by features and lift
        return apply_body_dx(x, x, self.body_dx(x, u, rotation), rotation)


class PhysicsResidual(BodyLeftover):
    """Frozen Crazyflie RK4, then add the body increment."""

    def __init__(self, residual: nn.Module, features: nn.Module) -> None:
        super().__init__(residual, features)
        self.phys = PhysQuadModel(zero_omega_dot=True)

    def one_step(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x_phys = self.phys.one_step(x, u)
        rotation = _so3_exp(x[:, 6:9])  # once per step, shared by features and lift
        return apply_body_dx(x_phys, x, self.body_dx(x, u, rotation), rotation)


class PhysQuotient(PhysicsResidual):
    """Physics + body residual on the 13-D quotient (no orbit)."""

    family = "phys_quotient"

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__(NaiveResidual(13, hidden, n_hidden), Quotient())


class PhysQuotientAug(PhysQuotient):
    """``PhysQuotient`` unchanged. Only the training data differs: every train
    flight plus its three Z₂×Z₂ mirror images (see ``train.lib._prepare``)."""

    family = "phys_quotient_aug"


class PhysQuotientSym(PhysicsResidual):
    """Physics + orbit-averaged body residual on the 13-D quotient."""

    family = "phys_quotient_sym"

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__(Orbit(NaiveResidual(13, hidden, n_hidden)), Quotient())


class PhysQuotientEscnn(PhysicsResidual):
    """Physics + Z₂×Z₂-equivariant escnn body residual on the 13-D quotient."""

    family = "phys_quotient_escnn"

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__(EscnnQuadMLP(hidden, n_hidden), Quotient())


class PhysResRetrain(PhysResQuadModel):
    """Their physics + residual, same architecture as the published checkpoint
    (frozen RK4 with ω̇ = 0, 5×64 MLP on normalized world ``(p, v, log R, ω, Ω)``),
    trained with our recipe. Rolls out in real units like every other family."""

    family = "phys_res_retrain"

    def __init__(self) -> None:
        super().__init__(PhysQuadModel(zero_omega_dot=True), ResidualQuadModel(hidden_dim=64, num_layers=5))

    def set_feature_stats(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        del mean, scale  # uses the world scalers below, not quotient feature stats

    def set_world_scalers(self, x_mean, x_scale, u_mean, u_scale) -> None:
        with torch.no_grad():
            for name, value in (("x_mean", x_mean), ("x_scale", x_scale), ("u_mean", u_mean), ("u_scale", u_scale)):
                getattr(self, name).copy_(torch.as_tensor(value).to(getattr(self, name)))

    def forward(self, x0: torch.Tensor, u_seq: torch.Tensor) -> torch.Tensor:
        """Open-loop rollout in real units (``one_step`` itself works in the normalized chart)."""
        if u_seq.ndim == 2:
            u_seq = u_seq.unsqueeze(1)
        x = x0.squeeze(1) if x0.ndim == 3 else x0
        preds = []
        for index in range(u_seq.shape[1]):
            x = self.step_real(x, u_seq[:, index])
            preds.append(x.unsqueeze(1))
        return torch.cat(preds, dim=1)


class SymmetryQuadDynamicsNet(NaiveBodyStep):
    """Quotient + Z₂×Z₂ leftover, rigid-body integrate. No Crazyflie model."""

    family = "sym_quad_dynamics"

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__(Orbit(NaiveResidual(13, hidden, n_hidden)), Quotient())


class EscnnQuadDynamicsNet(NaiveBodyStep):
    """Quotient + Z₂×Z₂-equivariant escnn leftover, rigid-body integrate. No Crazyflie model."""

    family = "escnn_quad_dynamics"

    def __init__(self, hidden: int = HIDDEN, n_hidden: int = N_HIDDEN) -> None:
        super().__init__(EscnnQuadMLP(hidden, n_hidden), Quotient())


def make_model(family: str, symmetric: bool = True) -> nn.Module:
    if family == "phys_res_retrain":
        return PhysResRetrain()
    if family == "phys_quotient":
        return PhysQuotient()
    if family == "phys_quotient_aug":
        return PhysQuotientAug()
    if family == "phys_quotient_sym":
        return PhysQuotientSym() if symmetric else PhysQuotient()
    if family == "phys_quotient_escnn":
        return PhysQuotientEscnn()
    if family in {"sym_quad_dynamics", "quad_dynamics"}:
        return SymmetryQuadDynamicsNet()
    if family == "escnn_quad_dynamics":
        return EscnnQuadDynamicsNet()
    raise ValueError(f"unknown family {family}")


__all__ = [
    "NaiveResidual",
    "EscnnQuadMLP",
    "NaiveBodyStep",
    "PhysicsResidual",
    "PhysQuotient",
    "PhysQuotientAug",
    "PhysQuotientSym",
    "PhysQuotientEscnn",
    "PhysResRetrain",
    "SymmetryQuadDynamicsNet",
    "EscnnQuadDynamicsNet",
    "make_model",
    "quotient",
]
