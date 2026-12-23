"""Nuxel v2.2 Differentiable Geometric Physics World Model (Nuxel-GeoWM), BPTT Policy Learning,
Online Inverse-Physics Gradient System-ID, and Matched Model-Free PPO Baselines.

Key components:
  1. `DifferentiableNuxelGeometryLayer`: Exact PyTorch differentiable analytical superquadric SDF,
     outward normal, eccentric-CoM lever arm (`r_com x (-n)`), support tipping margin, smooth spatial
     oil-patch friction `mu_eff(x)`, and analytical inverse-mass / Coulomb / viscous drag primitives.
  2. `NuxelGeoWorldModel`: Supports controlled ablation across 3 identical-capacity architectures:
       - `"blind"`       : state + action only (SuperMimic-style robot/pose-only world model)
       - `"mlp_phys"`    : state + action + raw geo + phi (black-box physics-conditioned MLP WM)
       - `"nuxel_geowm"` : state + action + raw geo + phi + DifferentiableNuxelGeometryLayer
  3. `BPTTPolicy` & `train_world_model_bptt`: SuperMimic-style joint world-model fitting + analytic
     backpropagation-through-time (BPTT) policy optimization with iterative real-MuJoCo refinement.
  4. `infer_physics_online_grad`: Causal MAP-inspired regularized gradient system-ID in standardized
     prior space recovering hidden continuous dynamics parameters from contact observations.
  5. `train_ppo_baseline`: Strong CleanRL-grade PyTorch PPO baseline sharing the exact same MuJoCo env.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .envs.manipulation import (
    ACT_DIM,
    EE_RADIUS,
    G_ACCEL,
    GEO_DIM,
    GOAL_DIM,
    MultiPhysicsNuxelEnvPool,
    PHYS_DIM,
    SAFETY_DIM,
    STATE_DIM,
    TaskSpec,
    active_phys_mask,
    sample_task_spec,
    task_physics_bounds,
    task_physics_prior,
)

GEO_FEAT_DIM = 19


@torch.jit.script
def _compute_nuxel_geo_feats_jit(
    state: torch.Tensor,
    geo: torch.Tensor,
    phi: torch.Tensor,
    ee_radius: float,
    g_accel: float,
) -> torch.Tensor:
    """JIT-fused differentiable analytical superquadric SDF, contact lever arm, and spatial friction."""
    p_ee = state[..., 0:3]
    v_ee = state[..., 3:6]
    p_obj = state[..., 6:9]
    yaw = state[..., 9]
    v_obj_x = state[..., 11]
    v_obj_y = state[..., 12]

    ax = geo[..., 0].clamp(min=0.008)
    ay = geo[..., 1].clamp(min=0.008)
    az = geo[..., 2].clamp(min=0.008)
    e1 = geo[..., 3].clamp(min=0.14, max=2.0)
    e2 = geo[..., 4].clamp(min=0.14, max=2.0)
    x_oil = geo[..., 7]
    r_oil = geo[..., 8]

    mass = phi[..., 0].clamp(min=0.08, max=10.0)
    mu_dry = phi[..., 1].clamp(min=0.02, max=1.5)
    com_dx = phi[..., 2]
    com_dy = phi[..., 3]
    com_dz = phi[..., 4]
    mu_oil = phi[..., 5].clamp(min=0.005, max=1.5)
    j_damp = phi[..., 6].clamp(min=0.0, max=25.0)
    j_stic = phi[..., 7].clamp(min=0.0, max=25.0)

    rel = p_ee - p_obj
    cy = torch.cos(yaw)
    sy = torch.sin(yaw)
    lx = cy * rel[..., 0] + sy * rel[..., 1]
    ly = -sy * rel[..., 0] + cy * rel[..., 1]
    lz = rel[..., 2]

    eps_s = 1e-10
    abs_lx = torch.sqrt(lx * lx + eps_s)
    abs_ly = torch.sqrt(ly * ly + eps_s)
    abs_lz = torch.sqrt(lz * lz + eps_s)
    nx_r = (abs_lx / ax).clamp(min=1e-5, max=12.0)
    ny_r = (abs_ly / ay).clamp(min=1e-5, max=12.0)
    nz_r = (abs_lz / az).clamp(min=1e-5, max=12.0)

    p_xy = 2.0 / e2
    p_z = 2.0 / e1
    log_nx = p_xy * torch.log(nx_r)
    log_ny = p_xy * torch.log(ny_r)
    m_xy = torch.maximum(log_nx, log_ny)
    log_sum_xy = m_xy + torch.log(torch.exp(log_nx - m_xy) + torch.exp(log_ny - m_xy) + 1e-12)
    log_xy_e1 = (e2 / e1) * log_sum_xy
    log_nz = p_z * torch.log(nz_r)
    m_all = torch.maximum(log_xy_e1, log_nz)
    log_F = 0.5 * e1 * (m_all + torch.log(torch.exp(log_xy_e1 - m_all) + torch.exp(log_nz - m_all) + 1e-12))
    F_val = torch.exp(log_F.clamp(-10.0, 10.0)).clamp(min=1e-6)

    r_norm = torch.sqrt(lx * lx + ly * ly + lz * lz + eps_s)
    sdf = (r_norm * (1.0 - 1.0 / F_val)).clamp(-0.25, 0.50)

    # Exact chain-rule outward normal of implicit superquadric F(x, y, z) = 1:
    # d(log F)/dx = (T_xy / (T_xy + T_z)) * (u_x / (u_x + u_y)) * (x / x^2),
    # d(log F)/dy = (T_xy / (T_xy + T_z)) * (u_y / (u_x + u_y)) * (y / y^2),
    # d(log F)/dz = (T_z  / (T_xy + T_z)) * (z / z^2).
    # Both outer (T_xy, T_z) and inner (u_x, u_y) softmax weights MUST be normalized!
    w_xy_raw = torch.exp((log_xy_e1 - m_all).clamp(-20.0, 0.0))
    w_z_raw = torch.exp((log_nz - m_all).clamp(-20.0, 0.0))
    w_all_sum = w_xy_raw + w_z_raw + 1e-12
    w_xy = w_xy_raw / w_all_sum
    w_z = w_z_raw / w_all_sum

    wx_raw = torch.exp((log_nx - m_xy).clamp(-20.0, 0.0))
    wy_raw = torch.exp((log_ny - m_xy).clamp(-20.0, 0.0))
    w_xy_sum = wx_raw + wy_raw + 1e-12
    wx = wx_raw / w_xy_sum
    wy = wy_raw / w_xy_sum

    gx = w_xy * wx * (lx / (abs_lx * abs_lx))
    gy = w_xy * wy * (ly / (abs_ly * abs_ly))
    gz = w_z * (lz / (abs_lz * abs_lz))
    gnorm = torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
    nlx, nly, nlz = gx / gnorm, gy / gnorm, gz / gnorm
    nwx = cy * nlx - sy * nly
    nwy = sy * nlx + cy * nly
    nwz = nlz

    pen = F.softplus((ee_radius - sdf) / 0.012) * 0.012
    contact_gate = torch.sigmoid((ee_radius + 0.008 - sdf) / 0.015)
    v_rel_x = v_ee[..., 0] - v_obj_x
    v_rel_y = v_ee[..., 1] - v_obj_y
    v_rel_z = v_ee[..., 2]
    v_rel_n = -(v_rel_x * nwx + v_rel_y * nwy + v_rel_z * nwz)

    com_wx = p_obj[..., 0] + cy * com_dx - sy * com_dy
    com_wy = p_obj[..., 1] + sy * com_dx + cy * com_dy
    com_wz = p_obj[..., 2] + com_dz
    rx = p_ee[..., 0] - com_wx
    ry = p_ee[..., 1] - com_wy
    rz = p_ee[..., 2] - com_wz
    tau_z_lever = rx * (-nwy) - ry * (-nwx)
    tau_tip_lever = rz
    com_rad = torch.sqrt(com_dx * com_dx + com_dy * com_dy + 1e-8)
    tip_margin = (torch.minimum(ax, ay) - com_rad) / (az + com_dz).clamp(min=0.01)

    has_oil = (r_oil > 1e-3).to(state.dtype)
    oil_gate = torch.sigmoid((r_oil - torch.abs(p_obj[..., 0] - x_oil)) / 0.020) * has_oil
    mu_eff = (1.0 - oil_gate) * mu_dry + oil_gate * mu_oil
    inv_mass = 1.0 / mass
    coulomb_n = (mu_eff * mass * g_accel + j_stic) * 0.1
    viscous_n = (j_damp * v_obj_x) * 0.1
    Iz = (mass * ((ax * ax + ay * ay) / 3.0 + com_dx * com_dx + com_dy * com_dy)).clamp(min=2e-4)
    inv_Iz_scaled = (1.0 / Iz) * 0.002

    return torch.stack([
        sdf * 10.0,
        pen * 50.0,
        contact_gate,
        nwx, nwy, nwz,
        v_rel_n,
        rx * 10.0, ry * 10.0, rz * 10.0,
        tau_z_lever * 10.0,
        tau_tip_lever * 10.0,
        tip_margin,
        oil_gate,
        mu_eff,
        inv_mass,
        coulomb_n,
        viscous_n,
        inv_Iz_scaled,
    ], dim=-1)


class DifferentiableNuxelGeometryLayer(nn.Module):
    """Exact differentiable analytical superquadric SDF, contact lever arm, and spatial friction layer."""

    def forward(
        self,
        state: torch.Tensor,
        geo: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        return _compute_nuxel_geo_feats_jit(state, geo, phi, float(EE_RADIUS), float(G_ACCEL))


class NuxelGeoWorldModel(nn.Module):
    """Differentiable residual contact world model supporting `blind`, `mlp_phys`, and `nuxel_geowm`."""

    def __init__(
        self,
        variant: str = "nuxel_geowm",
        hidden_dim: int = 256,
        dt: float = 0.04,
    ) -> None:
        super().__init__()
        if variant not in ("blind", "mlp_phys", "nuxel_geowm"):
            raise ValueError(f"Unknown world model variant {variant!r}")
        self.variant = variant
        self.dt = float(dt)
        self.geo_layer = DifferentiableNuxelGeometryLayer() if variant == "nuxel_geowm" else None

        if variant == "blind":
            in_dim = STATE_DIM + ACT_DIM
        elif variant == "mlp_phys":
            in_dim = STATE_DIM + ACT_DIM + GEO_DIM + PHYS_DIM
        else:
            in_dim = STATE_DIM + ACT_DIM + GEO_DIM + PHYS_DIM + GEO_FEAT_DIM

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden_dim, STATE_DIM)
        self.force_head = nn.Linear(hidden_dim, 1)

        # Learnable-free input/output running standardization buffers (populated from training data)
        self.register_buffer("s_mean", torch.zeros(STATE_DIM))
        self.register_buffer("s_std", torch.ones(STATE_DIM))
        self.register_buffer("d_std", torch.ones(STATE_DIM))
        self.register_buffer("g_mean", torch.zeros(GEO_DIM))
        self.register_buffer("g_std", torch.ones(GEO_DIM))
        self.register_buffer("p_mean", torch.zeros(PHYS_DIM))
        self.register_buffer("p_std", torch.ones(PHYS_DIM))

    def set_normalizers(
        self,
        states: torch.Tensor,
        deltas: torch.Tensor,
        geos: torch.Tensor,
        phys: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            self.s_mean.copy_(states.mean(dim=0))
            self.s_std.copy_(states.std(dim=0).clamp(min=0.02))
            self.d_std.copy_(deltas.std(dim=0).clamp(min=0.005))
            self.g_mean.copy_(geos.mean(dim=0))
            self.g_std.copy_(geos.std(dim=0).clamp(min=0.02))
            self.p_mean.copy_(phys.mean(dim=0))
            self.p_std.copy_(phys.std(dim=0).clamp(min=0.02))

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        geo: torch.Tensor,
        phi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_norm = (state - self.s_mean) / self.s_std
        if self.variant == "blind":
            x = torch.cat([s_norm, action], dim=-1)
        elif self.variant == "mlp_phys":
            g_norm = (geo - self.g_mean) / self.g_std
            p_norm = (phi - self.p_mean) / self.p_std
            x = torch.cat([s_norm, action, g_norm, p_norm], dim=-1)
        else:
            g_norm = (geo - self.g_mean) / self.g_std
            p_norm = (phi - self.p_mean) / self.p_std
            gf = self.geo_layer(state, geo, phi)
            x = torch.cat([s_norm, action, g_norm, p_norm, gf], dim=-1)

        h = self.net(x)
        delta_norm = self.delta_head(h)
        next_state = state + delta_norm * self.d_std
        # Clamp angles & coordinates to broad physical safety envelope to prevent BPTT explosion
        next_state = torch.clamp(next_state, -10.0, 10.0)
        force_pred = F.softplus(self.force_head(h).squeeze(-1))
        return next_state, force_pred


class BPTTPolicy(nn.Module):
    """Smooth continuous feedback policy trained via analytic BPTT gradients through the world model."""

    def __init__(self, use_physics: bool = True, hidden_dim: int = 192) -> None:
        super().__init__()
        self.use_physics = bool(use_physics)
        in_dim = STATE_DIM + GOAL_DIM + GEO_DIM + (PHYS_DIM + SAFETY_DIM if use_physics else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, ACT_DIM),
        )
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))

    def build_input(
        self,
        state: torch.Tensor,
        goal: torch.Tensor,
        geo: torch.Tensor,
        phi: torch.Tensor,
        safety: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_physics:
            return torch.cat([state, goal, geo, phi, safety], dim=-1)
        return torch.cat([state, goal, geo], dim=-1)

    def forward(
        self,
        state: torch.Tensor,
        goal: torch.Tensor,
        geo: torch.Tensor,
        phi: torch.Tensor,
        safety: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.build_input(state, goal, geo, phi, safety)
        x = (raw - self.in_mean) / self.in_std
        return torch.tanh(self.net(x))


def differentiable_task_cost(
    task: str,
    state: torch.Tensor,
    action: torch.Tensor,
    force_pred: torch.Tensor,
    goal: torch.Tensor,
    safety_prior: torch.Tensor,
    geo: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable per-step cost mirroring real MuJoCo task reward using ONLY causal safety belief."""
    x_obj = state[..., 6]
    y_obj = state[..., 7]
    yaw = state[..., 9]
    tilt = state[..., 10]
    vx = state[..., 11]
    wz = state[..., 13]
    x_goal = goal[..., 0]
    err_x = torch.sqrt((x_obj - x_goal) ** 2 + 1e-5)
    ctrl_pen = 0.01 * torch.sum(action * action, dim=-1)

    # Risk-averse causal yield force cap: mu_Fy - 1.5 * sigma_Fy (NEVER uses oracle yield_true!)
    f_cap_safe = (safety_prior[..., 0] - 1.5 * safety_prior[..., 1]).clamp(min=4.0)

    if task == "fragile_cup":
        exc = force_pred - 0.78 * f_cap_safe
        crush_bar = 10.0 * F.softplus(exc / 0.45) * 0.45 + 2.5 * (F.relu(force_pred - 0.85 * f_cap_safe) ** 2)
        return (
            4.0 * err_x
            + 1.2 * torch.sqrt(y_obj * y_obj + 1e-5)
            + 2.5 * torch.sqrt(tilt * tilt + 1e-5)
            + 0.15 * torch.sqrt(vx * vx + 1e-5)
            + crush_bar
            + ctrl_pen
        )

    if task == "eccentric_box":
        # Purely observable rear-face contact gap prevents zero-contact retreat local minimum (shared across ALL WMs!)
        ax_g = geo[..., 0] if geo is not None else 0.042
        ee_gap = F.softplus(((x_obj - ax_g - EE_RADIUS) - state[..., 0]) / 0.006) * 0.006
        return (
            6.0 * err_x
            + 3.5 * ee_gap
            + 1.5 * torch.sqrt(y_obj * y_obj + 1e-5)
            + 2.8 * torch.sqrt(yaw * yaw + 1e-5)
            + 0.25 * torch.sqrt(wz * wz + 1e-5)
            + 2.0 * torch.sqrt(tilt * tilt + 1e-5)
            + 0.15 * torch.sqrt(vx * vx + 1e-5)
            + ctrl_pen
        )

    if task == "oil_patch_slide":
        overshoot = F.softplus((x_obj - (x_goal + 0.020)) / 0.008) * 0.008
        return (
            4.5 * err_x
            + 4.5 * overshoot
            + 0.35 * torch.sqrt(vx * vx + 1e-5)
            + 1.0 * torch.sqrt(y_obj * y_obj + 1e-5)
            + ctrl_pen
        )

    # articulated_drawer
    exc = force_pred - 0.78 * f_cap_safe
    crush_bar = 10.0 * F.softplus(exc / 0.45) * 0.45 + 2.5 * (F.relu(force_pred - 0.85 * f_cap_safe) ** 2)
    slam_bar = 6.0 * F.softplus((x_obj - 0.226) / 0.005) * 0.005
    return (
        5.5 * err_x
        + 0.25 * torch.sqrt(vx * vx + 1e-5)
        + crush_bar
        + slam_bar
        + ctrl_pen
    )


def infer_physics_online_grad(
    world_model: NuxelGeoWorldModel,
    task: str,
    s_hist: torch.Tensor,       # (B, T+1, STATE_DIM)
    a_hist: torch.Tensor,       # (B, T, ACT_DIM)
    f_hist: torch.Tensor,       # (B, T)
    geo: torch.Tensor,          # (B, GEO_DIM)
    phi_init: torch.Tensor | None = None,
    n_steps: int = 16,
    lr: float = 0.12,
    prior_reg: float = 0.08,
) -> torch.Tensor:
    """MAP-inspired regularized gradient system-ID via differentiable world-model backprop.

    Optimizes continuous `phi` in standardized prior space `z = (phi - mu_0) / sd_0` to explain observed
    causal multi-step trajectories `(s_0..s_T, f_1..f_T)`.
    """
    device = s_hist.device
    B, Tp1, _ = s_hist.shape
    T = Tp1 - 1
    if T <= 0:
        mu_np, _ = task_physics_prior(task)
        return torch.tensor(mu_np, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1).clone()

    mu_np, sd_np = task_physics_prior(task)
    lo_np, hi_np = task_physics_bounds(task)
    mask_np = active_phys_mask(task)

    mu0 = torch.tensor(mu_np, device=device, dtype=torch.float32).unsqueeze(0)
    sd0 = torch.tensor(sd_np, device=device, dtype=torch.float32).unsqueeze(0).clamp(min=1e-3)
    lo = torch.tensor(lo_np, device=device, dtype=torch.float32).unsqueeze(0)
    hi = torch.tensor(hi_np, device=device, dtype=torch.float32).unsqueeze(0)
    mask = torch.tensor(mask_np, device=device, dtype=torch.float32).unsqueeze(0)

    if phi_init is None:
        z = torch.zeros((B, PHYS_DIM), device=device, dtype=torch.float32, requires_grad=True)
    else:
        z = (((phi_init - mu0) / sd0) * mask).detach().clone().requires_grad_(True)

    # Task-focused state weights (heavily emphasize informative object dynamics: pos, yaw, vel, wz)
    w_state = torch.tensor(
        [0.4, 0.4, 0.2, 0.5, 0.5, 0.2, 3.0, 1.5, 0.5, 4.0, 1.5, 3.5, 1.5, 4.0],
        device=device, dtype=torch.float32,
    )
    inv_dstd2 = 1.0 / (world_model.d_std.detach().clamp(min=0.005) ** 2)

    # Freeze world model weights during gradient-based system ID
    was_training = world_model.training
    world_model.eval()
    opt = torch.optim.Adam([z], lr=lr)

    # Vectorize across all T history steps in 1 batched GPU call (~15x faster, exact same math!)
    s_in = s_hist[:, :-1].reshape(B * T, STATE_DIM)
    a_in = a_hist.reshape(B * T, ACT_DIM)
    s_tg = s_hist[:, 1:].reshape(B * T, STATE_DIM)
    f_tg = f_hist.reshape(B * T)
    g_in = geo.unsqueeze(1).expand(B, T, GEO_DIM).reshape(B * T, GEO_DIM)
    if T > 1:
        a_in2 = a_hist[:, 1:].reshape(B * (T - 1), ACT_DIM)
        s_tg2 = s_hist[:, 2:].reshape(B * (T - 1), STATE_DIM)
        g_in2 = geo.unsqueeze(1).expand(B, T - 1, GEO_DIM).reshape(B * (T - 1), GEO_DIM)

    def _compose_phi(z_var: torch.Tensor) -> torch.Tensor:
        phi_c = torch.clamp(mu0 + (z_var * mask) * sd0, lo, hi)
        if task in ("fragile_cup", "eccentric_box"):
            phi_c = torch.cat((phi_c[:, :5], phi_c[:, 1:2], phi_c[:, 6:]), dim=-1)
        return phi_c

    for _ in range(n_steps):
        opt.zero_grad()
        phi_cur = _compose_phi(z)
        p_in = phi_cur.unsqueeze(1).expand(B, T, PHYS_DIM).reshape(B * T, PHYS_DIM)
        s_pred, f_pred = world_model(s_in, a_in, g_in, p_in)
        err_s = (s_pred - s_tg) ** 2
        loss = torch.mean(err_s * w_state * inv_dstd2) + 0.08 * torch.mean(((f_pred - f_tg) / 5.0) ** 2)
        if T > 1:
            s_p1 = s_pred.view(B, T, STATE_DIM)[:, :-1].reshape(B * (T - 1), STATE_DIM)
            p_in2 = phi_cur.unsqueeze(1).expand(B, T - 1, PHYS_DIM).reshape(B * (T - 1), PHYS_DIM)
            s_pred2, _ = world_model(s_p1, a_in2, g_in2, p_in2)
            err_s2 = (s_pred2 - s_tg2) ** 2
            loss = loss + 0.6 * torch.mean(err_s2 * w_state * inv_dstd2)
        loss = loss + (float(prior_reg) / float(max(1, T))) * torch.mean((z * mask) ** 2)
        # Differentiate strictly w.r.t. `z` so world_model weights never accumulate stale `.grad`!
        z.grad = torch.autograd.grad(loss, z)[0]
        opt.step()

    if was_training:
        world_model.train()
    with torch.no_grad():
        phi_out = _compose_phi(z)
    return phi_out.detach()


def _collect_episodes(
    pool: MultiPhysicsNuxelEnvPool,
    specs: list[TaskSpec],
    policy: BPTTPolicy | None,
    device: torch.device,
    explore_std: float = 0.25,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Collect real MuJoCo trajectories across `specs` using `policy` (or diverse exploration when None)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    n_tot = len(specs)
    H = pool.horizon
    n_envs = pool.n_envs

    S_all = np.zeros((n_tot, H + 1, STATE_DIM), dtype=np.float32)
    A_all = np.zeros((n_tot, H, ACT_DIM), dtype=np.float32)
    F_all = np.zeros((n_tot, H), dtype=np.float32)
    R_all = np.zeros((n_tot, H), dtype=np.float32)
    G_all = np.stack([sp.geo for sp in specs], axis=0).astype(np.float32)
    P_all = np.stack([sp.phys_true for sp in specs], axis=0).astype(np.float32)
    SF_all = np.stack([sp.safety_prior for sp in specs], axis=0).astype(np.float32)
    GL_all = np.stack([sp.goal for sp in specs], axis=0).astype(np.float32)

    for start in range(0, n_tot, n_envs):
        end = min(start + n_envs, n_tot)
        chunk = specs[start:end]
        pad = n_envs - len(chunk)
        batch_specs = chunk + [chunk[-1]] * pad
        obs, _ = pool.reset(batch_specs)
        S_all[start:end, 0] = obs[:len(chunk)]

        # Smooth piecewise-constant / sinusoidal exploratory actions when policy is None
        if policy is None:
            a_base = rng.uniform(-0.85, 0.85, size=(n_envs, ACT_DIM)).astype(np.float32)
            a_drift = rng.uniform(-0.04, 0.04, size=(n_envs, ACT_DIM)).astype(np.float32)
            change_t = rng.integers(5, 16, size=n_envs)

        geo_t = torch.tensor(np.stack([sp.geo for sp in batch_specs]), device=device, dtype=torch.float32)
        phi_t = torch.tensor(np.stack([sp.phys_true for sp in batch_specs]), device=device, dtype=torch.float32)
        saf_t = torch.tensor(np.stack([sp.safety_prior for sp in batch_specs]), device=device, dtype=torch.float32)
        gol_t = torch.tensor(np.stack([sp.goal for sp in batch_specs]), device=device, dtype=torch.float32)

        for t in range(H):
            if policy is None:
                for ei in range(n_envs):
                    if t == change_t[ei] or t == change_t[ei] + 10:
                        a_base[ei] = rng.uniform(-0.9, 0.9, size=ACT_DIM)
                act = np.clip(a_base + a_drift * t + rng.normal(0.0, 0.20, size=(n_envs, ACT_DIM)), -1.0, 1.0).astype(np.float32)
            else:
                with torch.no_grad():
                    s_t = torch.tensor(obs, device=device, dtype=torch.float32)
                    act_t = policy(s_t, gol_t, geo_t, phi_t, saf_t)
                    act = act_t.cpu().numpy()
                if explore_std > 0.0:
                    act = np.clip(act + rng.normal(0.0, explore_std, size=act.shape), -1.0, 1.0).astype(np.float32)

            nxt, rew, _term, _trunc, infos = pool.step(act)
            S_all[start:end, t + 1] = nxt[:len(chunk)]
            A_all[start:end, t] = act[:len(chunk)]
            R_all[start:end, t] = rew[:len(chunk)]
            F_all[start:end, t] = np.array([infos[i]["measured_force_n"] for i in range(len(chunk))], dtype=np.float32)
            obs = nxt

    return {
        "S": S_all, "A": A_all, "F": F_all, "R": R_all,
        "geo": G_all, "phi": P_all, "safety": SF_all, "goal": GL_all,
    }


def _fit_world_model(
    wm: NuxelGeoWorldModel,
    buf: dict[str, torch.Tensor],
    epochs: int = 35,
    batch_size: int = 256,
    rollout_k: int = 6,
    lr: float = 1.5e-3,
) -> float:
    """Fit differentiable world model on multi-step rollout loss (1..rollout_k steps)."""
    S, A, F_obs = buf["S"], buf["A"], buf["F"]
    geo, phi = buf["geo"], buf["phi"]
    N, Tp1, _ = S.shape
    T = Tp1 - 1

    # Update normalizers on current buffer
    deltas = (S[:, 1:] - S[:, :-1]).reshape(-1, STATE_DIM)
    wm.set_normalizers(S[:, :-1].reshape(-1, STATE_DIM), deltas, geo, phi)

    opt = torch.optim.AdamW(wm.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    inv_dstd2 = 1.0 / (wm.d_std.detach().clamp(min=0.005) ** 2)

    wm.train()
    last_loss = 0.0
    max_t0 = max(1, T - rollout_k + 1)
    steps_per_epoch = max(8, min(18, (N * max_t0) // (batch_size * 4)))

    for _ in range(epochs):
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            ep_idx = torch.randint(0, N, (batch_size,), device=S.device)
            t0 = torch.randint(0, max_t0, (batch_size,), device=S.device)
            s_cur = S[ep_idx, t0]
            g_b = geo[ep_idx]
            p_b = phi[ep_idx]

            loss = torch.zeros((), device=S.device)
            for k in range(rollout_k):
                tk = t0 + k
                a_k = A[ep_idx, tk]
                s_tgt = S[ep_idx, tk + 1]
                f_tgt = F_obs[ep_idx, tk]
                s_pred, f_pred = wm(s_cur, a_k, g_b, p_b)
                # Normalized residual MSE + Huber force loss
                loss = loss + torch.mean(((s_pred - s_tgt) ** 2) * inv_dstd2)
                loss = loss + 0.15 * F.smooth_l1_loss(f_pred / 5.0, f_tgt / 5.0)
                s_cur = s_pred
            loss = loss / float(rollout_k)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()
        last_loss = ep_loss / steps_per_epoch
    return last_loss


def _train_policy_bptt(
    wm: NuxelGeoWorldModel,
    policy: BPTTPolicy,
    task: str,
    buf: dict[str, torch.Tensor],
    iters: int = 160,
    batch_size: int = 512,
    imag_horizon: int = 26,
    lr: float = 1.5e-3,
    init_normalizer: bool = True,
    bptt_decay: float = 0.85,
) -> float:
    """Train continuous policy via SuperMimic/SHAC-style Leaky BPTT analytic gradients through frozen world model."""
    S, geo, phi, safety, goal = buf["S"], buf["geo"], buf["phi"], buf["safety"], buf["goal"]
    N, Tp1, _ = S.shape

    # Compute policy input normalizer across ALL timesteps ONCE (never overwrite trained weights' input scaling!)
    if init_normalizer:
        with torch.no_grad():
            s_flat = S.reshape(N * Tp1, STATE_DIM)
            gl_flat = goal.unsqueeze(1).expand(N, Tp1, GOAL_DIM).reshape(N * Tp1, GOAL_DIM)
            g_flat = geo.unsqueeze(1).expand(N, Tp1, GEO_DIM).reshape(N * Tp1, GEO_DIM)
            p_flat = phi.unsqueeze(1).expand(N, Tp1, PHYS_DIM).reshape(N * Tp1, PHYS_DIM)
            sf_flat = safety.unsqueeze(1).expand(N, Tp1, SAFETY_DIM).reshape(N * Tp1, SAFETY_DIM)
            inp_all = policy.build_input(s_flat, gl_flat, g_flat, p_flat, sf_flat)
            policy.in_mean.copy_(inp_all.mean(dim=0))
            policy.in_std.copy_(inp_all.std(dim=0).clamp(min=0.05))

    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, iters), eta_min=lr * 0.1)
    last_cost = 0.0
    max_t0 = max(1, Tp1 - imag_horizon)

    for _ in range(iters):
        idx = torch.randint(0, N, (batch_size,), device=S.device)
        # 80% full-episode start from t=0 + 20% early-episode stabilization
        t_start = torch.where(
            torch.rand(batch_size, device=S.device) < 0.80,
            torch.zeros(batch_size, dtype=torch.long, device=S.device),
            torch.randint(0, max_t0, (batch_size,), device=S.device),
        )
        s_cur = S[idx, t_start]
        g_b = geo[idx]
        p_b = phi[idx]
        sf_b = safety[idx]
        gl_b = goal[idx]

        total_cost = torch.zeros(batch_size, device=S.device)
        gamma = 1.0
        a_prev = None
        for h in range(imag_horizon):
            a_h = policy(s_cur, gl_b, g_b, p_b, sf_b)
            s_nxt, f_pred = wm(s_cur, a_h, g_b, p_b)
            step_c = differentiable_task_cost(task, s_nxt, a_h, f_pred, gl_b, sf_b, geo=g_b)
            if a_prev is not None:
                step_c = step_c + 0.04 * torch.sum((a_h - a_prev) ** 2, dim=-1)
            a_prev = a_h
            # Progressive settling weight emphasizes reaching AND stopping cleanly at goal!
            w_h = 0.7 + 1.1 * (h / max(1, imag_horizon - 1))
            total_cost = total_cost + (gamma * w_h) * step_c
            # Leaky BPTT (exact forward dynamics, smooth exponentially damped Jacobian across contact steps!)
            s_cur = bptt_decay * s_nxt + (1.0 - bptt_decay) * s_nxt.detach()
            gamma *= 0.99

        loss = total_cost.mean() / float(imag_horizon)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt.step()
        sched.step()
        last_cost = float(loss.item())

    for p in wm.parameters():
        p.requires_grad_(True)
    return last_cost


def train_world_model_bptt(
    task: str,
    variant: str,
    pool: MultiPhysicsNuxelEnvPool,
    device: torch.device,
    seed: int = 2026,
    init_episodes: int = 320,
    dagger_rounds: int = 3,
    round_episodes: int = 160,
    wm_epochs: int = 26,
    bptt_iters: int = 160,
) -> tuple[NuxelGeoWorldModel, BPTTPolicy, dict[str, Any]]:
    """SuperMimic-style joint world-model + BPTT policy training loop on real MuJoCo transitions."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 101)

    wm = NuxelGeoWorldModel(variant=variant, hidden_dim=256).to(device)
    policy = BPTTPolicy(use_physics=(variant != "blind"), hidden_dim=192).to(device)

    # Round 0: Diverse exploration rollouts in real MuJoCo
    init_specs = [sample_task_spec(task, rng, split="train") for _ in range(init_episodes)]
    buf_np = _collect_episodes(pool, init_specs, policy=None, device=device, rng=rng)
    total_transitions = init_episodes * pool.horizon

    history = []
    for r in range(dagger_rounds + 1):
        buf_t = {k: torch.tensor(v, device=device, dtype=torch.float32) for k, v in buf_np.items()}
        ep_r = wm_epochs if r == 0 else max(16, wm_epochs // 2)
        wm_loss = _fit_world_model(wm, buf_t, epochs=ep_r, batch_size=512, rollout_k=6)
        it_r = bptt_iters if r == 0 else max(100, int(0.75 * bptt_iters))
        lr_r = 1.5e-3 if r == 0 else 8.0e-4
        bptt_cost = _train_policy_bptt(
            wm, policy, task, buf_t,
            iters=it_r, batch_size=512, imag_horizon=26, lr=lr_r,
            init_normalizer=(r == 0), bptt_decay=0.85,
        )
        history.append({
            "round": r,
            "transitions": int(total_transitions),
            "wm_loss": round(wm_loss, 5),
            "bptt_cost": round(bptt_cost, 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        })
        if r < dagger_rounds:
            # On-policy refinement rollouts in real MuJoCo (reduces covariate shift!)
            new_specs = [sample_task_spec(task, rng, split="train") for _ in range(round_episodes)]
            exp_std = max(0.06, 0.22 * (0.65 ** r))
            new_np = _collect_episodes(pool, new_specs, policy=policy, device=device, explore_std=exp_std, rng=rng)
            for k in buf_np:
                buf_np[k] = np.concatenate([buf_np[k], new_np[k]], axis=0)
            total_transitions += round_episodes * pool.horizon

    return wm, policy, {
        "variant": variant,
        "total_transitions": int(total_transitions),
        "train_wall_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def evaluate_wm_rollout_mse(
    wm: NuxelGeoWorldModel,
    pool: MultiPhysicsNuxelEnvPool,
    specs: list[TaskSpec],
    policy: BPTTPolicy,
    device: torch.device,
    horizon_eval: int = 10,
) -> dict[str, float]:
    """Measure open-loop multi-step (1-step & 10-step) world-model prediction error on real MuJoCo trajectories."""
    rng = np.random.default_rng(999)
    data = _collect_episodes(pool, specs, policy=policy, device=device, explore_std=0.0, rng=rng)
    S = torch.tensor(data["S"], device=device, dtype=torch.float32)
    A = torch.tensor(data["A"], device=device, dtype=torch.float32)
    F_obs = torch.tensor(data["F"], device=device, dtype=torch.float32)
    geo = torch.tensor(data["geo"], device=device, dtype=torch.float32)
    phi = torch.tensor(data["phi"], device=device, dtype=torch.float32)

    wm.eval()
    with torch.no_grad():
        s_cur = S[:, 0]
        errs_pos = []
        errs_yaw = []
        errs_f = []
        for t in range(min(horizon_eval, A.shape[1])):
            s_pred, f_pred = wm(s_cur, A[:, t], geo, phi)
            errs_pos.append(torch.mean(torch.abs(s_pred[:, 6:8] - S[:, t + 1, 6:8])).item())
            errs_yaw.append(torch.mean(torch.abs(s_pred[:, 9] - S[:, t + 1, 9])).item())
            errs_f.append(torch.mean(torch.abs(f_pred - F_obs[:, t])).item())
            s_cur = s_pred
    return {
        "step1_pos_mae_mm": round(errs_pos[0] * 1000.0, 3),
        "step10_pos_mae_mm": round(errs_pos[-1] * 1000.0, 3),
        "step10_yaw_mae_deg": round(math.degrees(errs_yaw[-1]), 3),
        "mean_force_mae_n": round(float(np.mean(errs_f)), 3),
    }


def evaluate_policy_in_mujoco(
    task: str,
    pool: MultiPhysicsNuxelEnvPool,
    specs: list[TaskSpec],
    policy: nn.Module,
    device: torch.device,
    *,
    mode: str = "known_phi",          # "known_phi" | "blind" | "online_grad_id" | "ppo_blind" | "ppo_oracle"
    world_model: NuxelGeoWorldModel | None = None,
    id_steps: tuple[int, ...] = (3, 6, 10, 15),
    grad_steps: int = 16,
) -> dict[str, Any]:
    """Paired real-MuJoCo evaluation returning exact success, safety, return, and Grad-ID parameter MAE."""
    n_tot = len(specs)
    n_envs = pool.n_envs
    H = pool.horizon
    mu0_np, _ = task_physics_prior(task)
    mask_np = active_phys_mask(task)

    returns = np.zeros(n_tot, dtype=np.float64)
    successes = np.zeros(n_tot, dtype=bool)
    crushed = np.zeros(n_tot, dtype=bool)
    tipped = np.zeros(n_tot, dtype=bool)
    goal_errs = np.zeros(n_tot, dtype=np.float64)
    yaw_errs = np.zeros(n_tot, dtype=np.float64)
    phi_est_all = np.zeros((n_tot, PHYS_DIM), dtype=np.float64)
    phi_true_all = np.stack([sp.phys_true for sp in specs], axis=0).astype(np.float64)
    id_time_ms_list: list[float] = []

    policy.eval()
    if world_model is not None:
        world_model.eval()

    for start in range(0, n_tot, n_envs):
        end = min(start + n_envs, n_tot)
        chunk = specs[start:end]
        B = len(chunk)
        pad = n_envs - B
        batch_specs = chunk + [chunk[-1]] * pad

        obs, _ = pool.reset(batch_specs)
        geo_t = torch.tensor(np.stack([sp.geo for sp in batch_specs]), device=device, dtype=torch.float32)
        gol_t = torch.tensor(np.stack([sp.goal for sp in batch_specs]), device=device, dtype=torch.float32)
        saf_t = torch.tensor(np.stack([sp.safety_prior for sp in batch_specs]), device=device, dtype=torch.float32)
        phi_true_t = torch.tensor(np.stack([sp.phys_true for sp in batch_specs]), device=device, dtype=torch.float32)

        if mode in ("known_phi", "ppo_oracle"):
            phi_cur = phi_true_t.clone()
        else:
            # STRICT ZERO PRIVILEGED PHYSICS AT t=0!
            phi_cur = torch.tensor(mu0_np, device=device, dtype=torch.float32).unsqueeze(0).expand(n_envs, -1).clone()

        s_hist = np.zeros((n_envs, H + 1, STATE_DIM), dtype=np.float32)
        a_hist = np.zeros((n_envs, H, ACT_DIM), dtype=np.float32)
        f_hist = np.zeros((n_envs, H), dtype=np.float32)
        s_hist[:, 0] = obs

        ep_ret = np.zeros(n_envs, dtype=np.float64)
        last_infos = None

        for t in range(H):
            if mode == "online_grad_id" and world_model is not None and t in id_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_id0 = time.perf_counter()
                s_ht = torch.tensor(s_hist[:, :t + 1], device=device, dtype=torch.float32)
                a_ht = torch.tensor(a_hist[:, :t], device=device, dtype=torch.float32)
                f_ht = torch.tensor(f_hist[:, :t], device=device, dtype=torch.float32)
                phi_cur = infer_physics_online_grad(
                    world_model, task, s_ht, a_ht, f_ht, geo_t,
                    phi_init=phi_cur, n_steps=grad_steps, lr=0.12,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                id_time_ms_list.append((time.perf_counter() - t_id0) * 1000.0 / n_envs)

            with torch.no_grad():
                s_t = torch.tensor(obs, device=device, dtype=torch.float32)
                if mode in ("ppo_blind", "ppo_oracle"):
                    act = policy.act_deterministic(s_t, gol_t, geo_t, phi_cur, saf_t).cpu().numpy()
                else:
                    act = policy(s_t, gol_t, geo_t, phi_cur, saf_t).cpu().numpy()

            nxt, rew, _term, _trunc, infos = pool.step(act)
            s_hist[:, t + 1] = nxt
            a_hist[:, t] = act
            f_hist[:, t] = np.array([infos[i]["measured_force_n"] for i in range(n_envs)], dtype=np.float32)
            ep_ret += rew
            obs = nxt
            last_infos = infos

        returns[start:end] = ep_ret[:B]
        phi_est_all[start:end] = phi_cur[:B].cpu().numpy()
        for i in range(B):
            inf = last_infos[i]
            successes[start + i] = bool(inf["success"])
            crushed[start + i] = bool(inf["crushed"])
            tipped[start + i] = bool(inf["tipped"])
            goal_errs[start + i] = float(inf["goal_err_m"])
            yaw_errs[start + i] = float(inf["yaw_deg"])

    # Compute online parameter recovery MAE vs prior baseline on active hidden parameters
    param_names = ["mass_kg", "friction_dry", "com_dx", "com_dy", "com_dz", "mu_oil", "joint_damping", "joint_stiction"]
    prior_mae = {}
    est_mae = {}
    for j, nm in enumerate(param_names):
        if mask_np[j] > 0.5:
            prior_mae[nm] = round(float(np.mean(np.abs(phi_true_all[:, j] - mu0_np[j]))), 4)
            est_mae[nm] = round(float(np.mean(np.abs(phi_true_all[:, j] - phi_est_all[:, j]))), 4)

    return {
        "n_episodes": int(n_tot),
        "success_rate": round(float(np.mean(successes)), 4),
        "mean_return": round(float(np.mean(returns)), 3),
        "crush_rate": round(float(np.mean(crushed)), 4),
        "tip_rate": round(float(np.mean(tipped)), 4),
        "mean_goal_err_mm": round(float(np.mean(goal_errs) * 1000.0), 2),
        "mean_yaw_deg": round(float(np.mean(yaw_errs)), 2),
        "prior_param_mae": prior_mae,
        "inferred_param_mae": est_mae,
        "mean_grad_id_ms_per_env": round(float(np.mean(id_time_ms_list)), 3) if id_time_ms_list else 0.0,
    }


# ---------------------------------------------------------------------------
# CleanRL-Grade Model-Free PPO Baseline (Same MuJoCo Pool, Zero Strawman!)
# ---------------------------------------------------------------------------

class PPOActorCritic(nn.Module):
    def __init__(self, use_physics: bool = False, hidden_dim: int = 256) -> None:
        super().__init__()
        self.use_physics = bool(use_physics)
        in_dim = STATE_DIM + GOAL_DIM + GEO_DIM + (PHYS_DIM + SAFETY_DIM if use_physics else 0)
        self.in_dim = in_dim

        def _mlp():
            m = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            )
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(layer.bias)
            return m

        self.actor_body = _mlp()
        self.actor_mean = nn.Linear(hidden_dim, ACT_DIM)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
        self.actor_logstd = nn.Parameter(torch.full((ACT_DIM,), -0.4))

        self.critic_body = _mlp()
        self.critic_head = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

        self.register_buffer("obs_mean", torch.zeros(in_dim))
        self.register_buffer("obs_var", torch.ones(in_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

    def build_obs(
        self,
        state: torch.Tensor,
        goal: torch.Tensor,
        geo: torch.Tensor,
        phi: torch.Tensor,
        safety: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_physics:
            return torch.cat([state, goal, geo, phi, safety], dim=-1)
        return torch.cat([state, goal, geo], dim=-1)

    def update_rms(self, x: torch.Tensor) -> None:
        with torch.no_grad():
            b_mean = x.mean(dim=0)
            b_var = x.var(dim=0, unbiased=False)
            b_n = float(x.shape[0])
            tot = self.obs_count + b_n
            delta = b_mean - self.obs_mean
            self.obs_mean.add_(delta * (b_n / tot))
            m_a = self.obs_var * self.obs_count
            m_b = b_var * b_n
            m2 = m_a + m_b + (delta ** 2) * (self.obs_count * b_n / tot)
            self.obs_var.copy_(m2 / tot)
            self.obs_count.copy_(tot)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var.clamp(min=1e-4)), -10.0, 10.0)

    def act_deterministic(
        self,
        state: torch.Tensor,
        goal: torch.Tensor,
        geo: torch.Tensor,
        phi: torch.Tensor,
        safety: torch.Tensor,
    ) -> torch.Tensor:
        x = self._norm(self.build_obs(state, goal, geo, phi, safety))
        return torch.tanh(self.actor_mean(self.actor_body(x)))

    def get_action_and_value_norm(
        self,
        x_norm: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate policy/value on ALREADY-normalized obs so PPO ratio == 1.000 at epoch 0 step 0."""
        mean = torch.tanh(self.actor_mean(self.actor_body(x_norm)))
        std = torch.exp(self.actor_logstd.clamp(-2.5, 0.5)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_head(self.critic_body(x_norm)).squeeze(-1)
        return action, logprob, entropy, value

    def get_action_and_value(
        self,
        x_raw: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.get_action_and_value_norm(self._norm(x_raw), action)


def train_ppo_baseline(
    task: str,
    use_physics: bool,
    pool: MultiPhysicsNuxelEnvPool,
    device: torch.device,
    seed: int = 2026,
    total_transitions: int = 24000,
    episodes_per_update: int = 32,
    lr: float = 3e-4,
    ppo_epochs: int = 6,
    minibatch_size: int = 256,
) -> tuple[PPOActorCritic, dict[str, Any]]:
    """Train CleanRL-style PPO on the exact same real MuJoCo task pool."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 707)

    ac = PPOActorCritic(use_physics=use_physics, hidden_dim=256).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=lr, eps=1e-5)

    H = pool.horizon
    n_envs = pool.n_envs
    trans_per_upd = episodes_per_update * H
    n_updates = max(1, int(math.ceil(total_transitions / trans_per_upd)))
    done_trans = 0

    for upd in range(n_updates):
        # Linear LR annealing
        frac = 1.0 - upd / max(1, n_updates)
        opt.param_groups[0]["lr"] = lr * max(0.1, frac)

        # Collect `episodes_per_update` real MuJoCo episodes
        specs = [sample_task_spec(task, rng, split="train") for _ in range(episodes_per_update)]
        obs_buf = torch.zeros((episodes_per_update, H, ac.in_dim), device=device)
        act_buf = torch.zeros((episodes_per_update, H, ACT_DIM), device=device)
        logp_buf = torch.zeros((episodes_per_update, H), device=device)
        rew_buf = torch.zeros((episodes_per_update, H), device=device)
        val_buf = torch.zeros((episodes_per_update, H), device=device)

        for start in range(0, episodes_per_update, n_envs):
            end = min(start + n_envs, episodes_per_update)
            chunk = specs[start:end]
            B = len(chunk)
            pad = n_envs - B
            batch_specs = chunk + [chunk[-1]] * pad
            obs, _ = pool.reset(batch_specs)

            geo_t = torch.tensor(np.stack([sp.geo for sp in batch_specs]), device=device, dtype=torch.float32)
            gol_t = torch.tensor(np.stack([sp.goal for sp in batch_specs]), device=device, dtype=torch.float32)
            saf_t = torch.tensor(np.stack([sp.safety_prior for sp in batch_specs]), device=device, dtype=torch.float32)
            phi_t = torch.tensor(np.stack([sp.phys_true for sp in batch_specs]), device=device, dtype=torch.float32)

            for t in range(H):
                with torch.no_grad():
                    s_t = torch.tensor(obs, device=device, dtype=torch.float32)
                    x_raw = ac.build_obs(s_t, gol_t, geo_t, phi_t, saf_t)
                    ac.update_rms(x_raw[:B])
                    x_norm = ac._norm(x_raw)
                    a_t, lp_t, _ent, v_t = ac.get_action_and_value_norm(x_norm)
                a_np = np.clip(a_t.cpu().numpy(), -1.0, 1.0)
                nxt, rew, _term, _trunc, _infos = pool.step(a_np)

                # Store exact sampling-time normalized obs -> guarantees exact on-policy ratio=1.0!
                obs_buf[start:end, t] = x_norm[:B]
                act_buf[start:end, t] = a_t[:B]
                logp_buf[start:end, t] = lp_t[:B]
                rew_buf[start:end, t] = torch.tensor(rew[:B], device=device, dtype=torch.float32)
                val_buf[start:end, t] = v_t[:B]
                obs = nxt

        done_trans += episodes_per_update * H

        # Compute GAE (episodes terminate cleanly at fixed horizon H)
        adv_buf = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(episodes_per_update, device=device)
        gamma, gae_lam = 0.99, 0.95
        for t in reversed(range(H)):
            next_val = val_buf[:, t + 1] if t < H - 1 else torch.zeros(episodes_per_update, device=device)
            delta = rew_buf[:, t] + gamma * next_val - val_buf[:, t]
            last_gae = delta + gamma * gae_lam * last_gae
            adv_buf[:, t] = last_gae
        ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, ac.in_dim)
        b_act = act_buf.reshape(-1, ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret_buf.reshape(-1)
        n_samp = b_obs.shape[0]

        for _ in range(ppo_epochs):
            perm = torch.randperm(n_samp, device=device)
            for mb_s in range(0, n_samp, minibatch_size):
                mb = perm[mb_s:mb_s + minibatch_size]
                _, new_lp, ent, new_v = ac.get_action_and_value_norm(b_obs[mb], b_act[mb])
                ratio = torch.exp((new_lp - b_logp[mb]).clamp(-5.0, 5.0))
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

    return ac, {
        "mode": "ppo_oracle" if use_physics else "ppo_blind",
        "total_transitions": int(done_trans),
        "train_wall_s": round(time.perf_counter() - t0, 2),
    }
