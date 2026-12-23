"""Two-Stage SDF-Informed Differentiable Tactile-Visual (Geometry + Physics) Online System-ID.

Backpropagates trajectory state + force Huber residuals through a frozen differentiable world model
(e.g., `NuxelGeoWorldModel`, whose geometry layer computes analytical superquadric radial SDF,
normals, and contact lever arms) to jointly refine perceived half-extents `(ax, ay)` and continuous
hidden dynamics parameters `phi` (mass, friction, CoM offset, oil-patch friction, joint damping/stiction).

Key mathematical guarantees:
  1. Exact Circular Symmetry & Bounds Intersection (P0-3): Circular priors (`eps2 > 0.7`) use a
     single shared radius parameter projected onto the exact intersection of absolute bounds
     `[0.015, 0.14]` and relative shift bounds `[r_vis - max_geo_delta_m, r_vis + max_geo_delta_m]`,
     guaranteeing `ax_out == ay_out` everywhere (and raising `ValueError` on infeasible inputs).
  2. Matched Loss Weighting (P1-2): `w_force` is identical between `optimize_geo=True` and
     `optimize_geo=False` so physics-only ablations are strictly confounded-free.
  3. Objective-Consistent Sequential Verified Trust Gate (P1-1): Evaluates the exact same 1-step +
     0.6x 2-step Huber trajectory objective sequentially — first finalizing `geo_final` (verifying
     `L(mu0, geo_final) <= L(mu0, geo_vis)`), then evaluating `phi_opt` strictly on `geo_final`
     and verifying `L(phi_final, geo_final) <= L(mu0, geo_final) <= L(mu0, geo_vis)`.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .envs.manipulation import (
    ACT_DIM,
    GEO_DIM,
    PHYS_DIM,
    STATE_DIM,
    active_phys_mask,
    task_physics_bounds,
    task_physics_prior,
)

AX_ABS_LO = 0.015
AX_ABS_HI = 0.140
AY_ABS_LO = 0.015
AY_ABS_HI = 0.160


def _round_inward_interval_relative(
    center_t: torch.Tensor,
    abs_lo64: float,
    abs_hi64: float,
    d64: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact representable `[lo_t, hi_t]` in `center_t.dtype` guaranteed inward for BOTH abs & relative float64 bounds.

    Even in IEEE-754 float64, `center64 +/- d64` can round outward by 0.5-1 ULP so `|bound - center64| > d64`.
    Iteratively shrinking endpoints toward `center_t` via `torch.nextafter` until BOTH exact float64 absolute bounds
    `[abs_lo64, abs_hi64]` AND exact float64 relative displacement `|bound64 - center64| <= d64` hold eliminates
    1-ULP overruns across all float32/float64 inputs and all finite `d64 >= 0`.
    """
    dt = center_t.dtype
    center64 = center_t.to(torch.float64)
    lo_t = torch.clamp(center64 - d64, min=abs_lo64).to(dt)
    hi_t = torch.clamp(center64 + d64, max=abs_hi64).to(dt)
    for _ in range(4):
        lo64 = lo_t.to(torch.float64)
        bad_lo = (lo64 < abs_lo64) | (torch.abs(lo64 - center64) > d64)
        if not bool(torch.any(bad_lo)):
            break
        lo_t = torch.where(bad_lo, torch.nextafter(lo_t, center_t), lo_t)
    for _ in range(4):
        hi64 = hi_t.to(torch.float64)
        bad_hi = (hi64 > abs_hi64) | (torch.abs(hi64 - center64) > d64)
        if not bool(torch.any(bad_hi)):
            break
        hi_t = torch.where(bad_hi, torch.nextafter(hi_t, center_t), hi_t)
    return lo_t, hi_t


def _validate_and_compute_geo_bounds(
    geo_vis: torch.Tensor,
    max_geo_delta_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly validate visual prior lies inside absolute bounds (ZERO slack) and compute inward-rounded feasible box.

    Enforcing strict `geo_vis in B_abs`, exact `ax_vis == ay_vis` for circular priors, and IEEE-754
    inward-rounded representable bounds `[eff_lo, eff_hi]` guarantees across ALL code paths (`optimize_geo=True/False`,
    `use_trust_gate=True/False`, `T == 0`, accepted, blended, and rejected, float32 and float64) that:
      - `geo_final[:, :2]` strictly lies within exact float64 absolute bounds,
      - `|geo_final[:, :2] - geo_vis[:, :2]| <= max_geo_delta_m` in exact float64 arithmetic (0 ULP overrun!),
      - `geo_final[:, 0] == geo_final[:, 1]` bit-exact whenever `eps2 > 0.7`.
    """
    d64 = float(max_geo_delta_m)
    if not math.isfinite(d64) or d64 < 0.0:
        raise ValueError(f"max_geo_delta_m must be finite and >= 0, got {max_geo_delta_m}")
    if not bool(torch.all(torch.isfinite(geo_vis[:, :2]))):
        raise ValueError("Visual prior geo_vis[:, :2] contains non-finite values")

    ax_lo_abs64 = float(AX_ABS_LO)
    ax_hi_abs64 = float(AX_ABS_HI)
    ay_lo_abs64 = float(AY_ABS_LO)
    ay_hi_abs64 = float(AY_ABS_HI)
    r_hi_abs64 = float(min(AX_ABS_HI, AY_ABS_HI))

    is_circ = (geo_vis[:, 4:5] > 0.7).to(torch.bool)
    ax_vis = geo_vis[:, 0:1]
    ay_vis = geo_vis[:, 1:2]
    ax64 = ax_vis.to(torch.float64)
    ay64 = ay_vis.to(torch.float64)

    if bool(torch.any(is_circ)):
        if bool(torch.any(is_circ & (ax_vis != ay_vis))):
            bad = float(torch.max(torch.abs(ax64 - ay64)[is_circ]).item())
            raise ValueError(
                f"Circular visual prior (eps2 > 0.7) must satisfy exact ax == ay, got |ax - ay| = {bad:.9e} m"
            )
        r_chk_bad = is_circ & ((ax64 < ax_lo_abs64) | (ax64 > r_hi_abs64))
        if bool(torch.any(r_chk_bad)):
            raise ValueError(
                f"Circular visual prior radius lies strictly outside exact absolute bounds [{ax_lo_abs64}, {r_hi_abs64}] m"
            )

    non_circ = ~is_circ
    if bool(torch.any(non_circ)):
        ax_bad = non_circ & ((ax64 < ax_lo_abs64) | (ax64 > ax_hi_abs64))
        ay_bad = non_circ & ((ay64 < ay_lo_abs64) | (ay64 > ay_hi_abs64))
        if bool(torch.any(ax_bad)) or bool(torch.any(ay_bad)):
            raise ValueError(
                f"Visual prior half-extents lie strictly outside exact absolute bounds "
                f"[{ax_lo_abs64}, {ax_hi_abs64}] x [{ay_lo_abs64}, {ay_hi_abs64}] m"
            )

    # Exact inward-rounded representable bounds for BOTH abs & relative float64 displacement (0 ULP overrun!)
    ax_lo, ax_hi = _round_inward_interval_relative(ax_vis, ax_lo_abs64, ax_hi_abs64, d64)
    ay_lo, ay_hi = _round_inward_interval_relative(ay_vis, ay_lo_abs64, ay_hi_abs64, d64)
    r_lo, r_hi = _round_inward_interval_relative(ax_vis, ax_lo_abs64, r_hi_abs64, d64)

    r_vis = ax_vis
    eff_ax_lo = torch.where(is_circ, r_lo, ax_lo)
    eff_ax_hi = torch.where(is_circ, r_hi, ax_hi)
    eff_ay_lo = torch.where(is_circ, r_lo, ay_lo)
    eff_ay_hi = torch.where(is_circ, r_hi, ay_hi)

    if bool(torch.any(eff_ax_lo > eff_ax_hi)) or bool(torch.any(eff_ay_lo > eff_ay_hi)):
        raise ValueError(
            "Infeasible geometry bounds: visual prior cannot satisfy both absolute bounds "
            f"[{AX_ABS_LO}, {AX_ABS_HI}]x[{AY_ABS_LO}, {AY_ABS_HI}] and |delta| <= {max_geo_delta_m}"
        )
    return is_circ, r_vis, eff_ax_lo, eff_ax_hi, eff_ay_lo, eff_ay_hi, ax_vis


def infer_joint_geo_phys_online_grad(
    world_model: torch.nn.Module,
    task: str,
    s_hist: torch.Tensor,       # (B, T+1, STATE_DIM)
    a_hist: torch.Tensor,       # (B, T, ACT_DIM)
    f_hist: torch.Tensor,       # (B, T)
    geo_vis: torch.Tensor,      # (B, GEO_DIM) initial visual perception prior
    phi_init: torch.Tensor | None = None,
    geo_init: torch.Tensor | None = None,
    *,
    geo_steps: int = 10,
    phys_steps: int = 16,
    lr_geo: float = 0.12,
    lr_phi: float = 0.10,
    prior_reg_geo: float = 0.18,
    prior_reg_phi: float = 0.20,
    w_force: float = 0.30,
    w_force_geo: float = 0.50,
    sigma_geo_m: float = 0.008,
    max_geo_delta_m: float = 0.022,
    optimize_geo: bool = True,
    use_trust_gate: bool = True,
    trust_scale: float = 2.2,
    return_diagnostics: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Two-stage SDF-informed differentiable tactile-visual `(geo, phi)` online system-ID.

    Never mutates `world_model` parameter `.grad` buffers.
    Returns `(phi_out, geo_out)` (or `(phi_out, geo_out, diag)` when `return_diagnostics=True`).
    """
    device = s_hist.device
    B, Tp1, _ = s_hist.shape
    T = Tp1 - 1

    mu_np, sd_np = task_physics_prior(task)
    lo_np, hi_np = task_physics_bounds(task)
    mask_np = active_phys_mask(task)
    mu0 = torch.tensor(mu_np, device=device, dtype=torch.float32).unsqueeze(0)
    sd0 = torch.tensor(sd_np, device=device, dtype=torch.float32).unsqueeze(0).clamp(min=1e-3)
    lo = torch.tensor(lo_np, device=device, dtype=torch.float32).unsqueeze(0)
    hi = torch.tensor(hi_np, device=device, dtype=torch.float32).unsqueeze(0)
    mask = torch.tensor(mask_np, device=device, dtype=torch.float32).unsqueeze(0)

    eff_delta = float(max_geo_delta_m) if optimize_geo else 0.0
    is_circ, r_vis, eff_ax_lo, eff_ax_hi, eff_ay_lo, eff_ay_hi, _ = _validate_and_compute_geo_bounds(
        geo_vis, eff_delta,
    )

    if T <= 0:
        phi0 = mu0.expand(B, -1).clone()
        geo0 = geo_vis.clone()
        if optimize_geo:
            # Ensure bit-exact circular symmetry on validated prior even for T == 0
            geo0 = torch.cat((
                torch.where(is_circ, r_vis, geo0[:, 0:1]),
                torch.where(is_circ, r_vis, geo0[:, 1:2]),
                geo0[:, 2:],
            ), dim=-1)
        if return_diagnostics:
            z = torch.zeros(B, device=device, dtype=torch.float32)
            return phi0, geo0, {"alpha_geo": z, "alpha_phi": z, "e_prior": z, "e_returned": z}
        return phi0, geo0

    z_phi = (
        torch.zeros((B, PHYS_DIM), device=device, dtype=torch.float32)
        if phi_init is None
        else (((phi_init - mu0) / sd0) * mask).detach().clone()
    ).requires_grad_(True)

    if geo_init is None:
        z_geo_0 = torch.zeros((B, 2), device=device, dtype=torch.float32)
    else:
        dx0 = (geo_init[:, 0:1] - geo_vis[:, 0:1]) / sigma_geo_m
        dy0 = (geo_init[:, 1:2] - geo_vis[:, 1:2]) / sigma_geo_m
        z_geo_0 = torch.cat((dx0, torch.where(is_circ, dx0, dy0)), dim=-1).detach().clone()
    z_geo = z_geo_0.requires_grad_(optimize_geo)

    w_state = torch.tensor(
        [0.4, 0.4, 0.2, 0.5, 0.5, 0.2, 3.0, 1.5, 0.5, 4.0, 1.5, 3.5, 1.5, 4.0],
        device=device, dtype=torch.float32,
    )
    inv_dstd = 1.0 / world_model.d_std.detach().clamp(min=0.005)

    was_training = world_model.training
    world_model.eval()

    s_in = s_hist[:, :-1].reshape(B * T, STATE_DIM)
    a_in = a_hist.reshape(B * T, ACT_DIM)
    s_tg = s_hist[:, 1:].reshape(B * T, STATE_DIM)
    f_tg = f_hist.reshape(B * T)
    if T > 1:
        a_in2 = a_hist[:, 1:].reshape(B * (T - 1), ACT_DIM)
        s_tg2 = s_hist[:, 2:].reshape(B * (T - 1), STATE_DIM)

    def _compose_phi(zv: torch.Tensor) -> torch.Tensor:
        pc = torch.clamp(mu0 + (zv * mask) * sd0, lo, hi)
        if task in ("fragile_cup", "eccentric_box"):
            pc = torch.cat((pc[:, :5], pc[:, 1:2], pc[:, 6:]), dim=-1)
        return pc

    def _compose_geo(zg: torch.Tensor) -> torch.Tensor:
        if not optimize_geo:
            return geo_vis
        # Exact intersection projection: circular inputs share ONE scalar radius -> guaranteed ax == ay!
        r_new = torch.minimum(torch.maximum(r_vis + zg[:, 0:1] * sigma_geo_m, eff_ax_lo), eff_ax_hi)
        ax_free = torch.minimum(torch.maximum(geo_vis[:, 0:1] + zg[:, 0:1] * sigma_geo_m, eff_ax_lo), eff_ax_hi)
        ay_free = torch.minimum(torch.maximum(geo_vis[:, 1:2] + zg[:, 1:2] * sigma_geo_m, eff_ay_lo), eff_ay_hi)
        ax_new = torch.where(is_circ, r_new, ax_free)
        ay_new = torch.where(is_circ, r_new, ay_free)
        return torch.cat((ax_new, ay_new, geo_vis[:, 2:]), dim=-1)

    def _per_env_full_huber_loss(phi_c: torch.Tensor, geo_c: torch.Tensor, wf: float) -> torch.Tensor:
        """Per-environment 1-step + 0.6x 2-step Huber trajectory + force loss -> (B,)."""
        p_in = phi_c.unsqueeze(1).expand(B, T, PHYS_DIM).reshape(B * T, PHYS_DIM)
        g_in = geo_c.unsqueeze(1).expand(B, T, GEO_DIM).reshape(B * T, GEO_DIM)
        s_pred, f_pred = world_model(s_in, a_in, g_in, p_in)
        diff_n = (s_pred - s_tg) * inv_dstd
        err_s = (
            F.huber_loss(diff_n, torch.zeros_like(diff_n), reduction="none", delta=2.2) * w_state
        ).mean(dim=-1).view(B, T).mean(dim=-1)
        err_f = F.huber_loss(f_pred / 4.0, f_tg / 4.0, reduction="none", delta=1.5).view(B, T).mean(dim=-1)
        total = err_s + wf * err_f
        if T > 1:
            s_p1 = s_pred.view(B, T, STATE_DIM)[:, :-1].reshape(B * (T - 1), STATE_DIM)
            p_in2 = phi_c.unsqueeze(1).expand(B, T - 1, PHYS_DIM).reshape(B * (T - 1), PHYS_DIM)
            g_in2 = geo_c.unsqueeze(1).expand(B, T - 1, GEO_DIM).reshape(B * (T - 1), GEO_DIM)
            s_pred2, _ = world_model(s_p1, a_in2, g_in2, p_in2)
            d2 = (s_pred2 - s_tg2) * inv_dstd
            e2 = (
                F.huber_loss(d2, torch.zeros_like(d2), reduction="none", delta=2.2) * w_state
            ).mean(dim=-1).view(B, T - 1).mean(dim=-1)
            total = total + 0.6 * e2
        return total

    # Stage 1: SDF-Informed Geometry Lock-On (pure z_geo optimization while holding phi fixed)
    if optimize_geo and geo_steps > 0:
        opt_g = torch.optim.Adam([z_geo], lr=lr_geo)
        phi_fixed = _compose_phi(z_phi).detach()
        for _ in range(geo_steps):
            opt_g.zero_grad()
            geo_cur = _compose_geo(z_geo)
            loss_g = _per_env_full_huber_loss(phi_fixed, geo_cur, wf=w_force_geo).mean()
            loss_g = loss_g + (prior_reg_geo / float(max(1, T))) * torch.mean(z_geo ** 2)
            z_geo.grad = torch.autograd.grad(loss_g, z_geo)[0]
            opt_g.step()

    # Stage 2: Hidden Physics Identification (matched w_force for both optimize_geo=True and False!)
    params = [{"params": [z_phi], "lr": lr_phi}]
    if optimize_geo:
        params.append({"params": [z_geo], "lr": lr_geo * 0.35})
    opt_p = torch.optim.Adam(params)
    for _ in range(phys_steps):
        opt_p.zero_grad()
        phi_cur = _compose_phi(z_phi)
        geo_cur = _compose_geo(z_geo)
        loss_p = _per_env_full_huber_loss(phi_cur, geo_cur, wf=w_force).mean()
        loss_p = loss_p + (prior_reg_phi / float(max(1, T))) * torch.mean((z_phi * mask) ** 2)
        if optimize_geo:
            loss_p = loss_p + (prior_reg_geo / float(max(1, T))) * torch.mean(z_geo ** 2)
            g_phi, g_geo = torch.autograd.grad(loss_p, (z_phi, z_geo))
            z_phi.grad, z_geo.grad = g_phi, g_geo
        else:
            z_phi.grad = torch.autograd.grad(loss_p, z_phi)[0]
        opt_p.step()

    if was_training:
        world_model.train()

    with torch.no_grad():
        phi_opt = _compose_phi(z_phi)
        geo_opt = _compose_geo(z_geo)
        alpha_geo_out = torch.ones(B, device=device, dtype=torch.float32) if optimize_geo else torch.zeros(B, device=device, dtype=torch.float32)
        alpha_phi_out = torch.ones(B, device=device, dtype=torch.float32)
        e_prior = _per_env_full_huber_loss(mu0.expand(B, -1), geo_vis, wf=w_force)

        if use_trust_gate:
            # Step 1: Finalize geometry first and verify monotonic improvement over (mu0, geo_vis)
            if optimize_geo:
                e_geo_opt = _per_env_full_huber_loss(mu0.expand(B, -1), geo_opt, wf=w_force)
                imp_geo = torch.clamp((e_prior - e_geo_opt) / (e_prior + 1e-4), 0.0, 1.0)
                alpha_geo_raw = torch.where(e_geo_opt < e_prior, 0.45 + 0.55 * imp_geo, torch.zeros_like(imp_geo))
                geo_cand_raw = (1.0 - alpha_geo_raw.unsqueeze(-1)) * geo_vis + alpha_geo_raw.unsqueeze(-1) * geo_opt
                # Clamp convex blend onto inward-rounded representable bounds + enforce bit-exact circular symmetry
                r_cand = torch.minimum(
                    torch.maximum((1.0 - alpha_geo_raw.unsqueeze(-1)) * r_vis + alpha_geo_raw.unsqueeze(-1) * geo_opt[:, 0:1], eff_ax_lo),
                    eff_ax_hi,
                )
                ax_cand = torch.minimum(torch.maximum(geo_cand_raw[:, 0:1], eff_ax_lo), eff_ax_hi)
                ay_cand = torch.minimum(torch.maximum(geo_cand_raw[:, 1:2], eff_ay_lo), eff_ay_hi)
                geo_cand = torch.cat((
                    torch.where(is_circ, r_cand, ax_cand),
                    torch.where(is_circ, r_cand, ay_cand),
                    geo_vis[:, 2:],
                ), dim=-1)
                e_geo_cand = _per_env_full_huber_loss(mu0.expand(B, -1), geo_cand, wf=w_force)
                # Keep blended geometry iff it does not exceed visual prior error
                keep_geo = e_geo_cand <= e_prior
                geo_final = torch.where(keep_geo.unsqueeze(-1), geo_cand, geo_vis)
                # Preserve exact circular symmetry even on the rejected visual-prior branch
                r_fin = torch.where(keep_geo.unsqueeze(-1), r_cand, r_vis)
                geo_final = torch.cat((
                    torch.where(is_circ, r_fin, geo_final[:, 0:1]),
                    torch.where(is_circ, r_fin, geo_final[:, 1:2]),
                    geo_final[:, 2:],
                ), dim=-1)
                alpha_geo_out = torch.where(keep_geo, alpha_geo_raw, torch.zeros_like(alpha_geo_raw))
                e_geo_final = torch.where(keep_geo, e_geo_cand, e_prior)
            else:
                geo_final = geo_vis.clone()
                alpha_geo_out = torch.zeros(B, device=device, dtype=torch.float32)
                e_geo_final = e_prior

            # Step 2: Evaluate physics update STRICTLY on `geo_final` (never on rejected `geo_opt`!)
            e_post_on_final_geo = _per_env_full_huber_loss(phi_opt, geo_final, wf=w_force)
            imp_phi = torch.clamp((e_geo_final - e_post_on_final_geo) / (e_geo_final + 1e-4), 0.0, 1.0)
            fit_qual = torch.exp(-e_post_on_final_geo / trust_scale)
            alpha_phi_raw = torch.where(
                e_post_on_final_geo < e_geo_final,
                torch.clamp(fit_qual * (0.35 + 0.65 * imp_phi), 0.0, 1.0),
                torch.zeros_like(imp_phi),
            )
            phi_cand = (1.0 - alpha_phi_raw.unsqueeze(-1)) * mu0 + alpha_phi_raw.unsqueeze(-1) * phi_opt
            if task in ("fragile_cup", "eccentric_box"):
                phi_cand = torch.cat((phi_cand[:, :5], phi_cand[:, 1:2], phi_cand[:, 6:]), dim=-1)

            # Step 3: Final joint verification on exact returned tuple (phi_final, geo_final)!
            e_cand_returned = _per_env_full_huber_loss(phi_cand, geo_final, wf=w_force)
            keep_phi = e_cand_returned <= e_geo_final
            phi_final = torch.where(keep_phi.unsqueeze(-1), phi_cand, mu0.expand(B, -1))
            if task in ("fragile_cup", "eccentric_box"):
                phi_final = torch.cat((phi_final[:, :5], phi_final[:, 1:2], phi_final[:, 6:]), dim=-1)
            alpha_phi_out = torch.where(keep_phi, alpha_phi_raw, torch.zeros_like(alpha_phi_raw))
            e_returned = torch.where(keep_phi, e_cand_returned, e_geo_final)
        else:
            phi_final = phi_opt
            geo_final = geo_opt
            e_returned = _per_env_full_huber_loss(phi_final, geo_final, wf=w_force)

        # Final strict independent runtime post-verification in EXACT float64 (active even under `python -O`!)
        gf64 = geo_final[:, :2].to(torch.float64)
        gv64 = geo_vis[:, :2].to(torch.float64)
        if not (
            bool(torch.all(gf64[:, 0:1] >= float(AX_ABS_LO)))
            and bool(torch.all(gf64[:, 0:1] <= float(AX_ABS_HI)))
            and bool(torch.all(gf64[:, 1:2] >= float(AY_ABS_LO)))
            and bool(torch.all(gf64[:, 1:2] <= float(AY_ABS_HI)))
            and bool(torch.all((~is_circ) | (gf64[:, 1:2] <= float(min(AX_ABS_HI, AY_ABS_HI)))))
            and bool(torch.all((~is_circ) | (geo_final[:, 0:1] == geo_final[:, 1:2])))
            and bool(torch.all(torch.abs(gf64 - gv64) <= eff_delta))
        ):
            raise RuntimeError("Geometry bound post-verification invariant violated in infer_joint_geo_phys_online_grad")

    if return_diagnostics:
        diag = {
            "alpha_geo": alpha_geo_out.detach(),
            "alpha_phi": alpha_phi_out.detach(),
            "e_prior": e_prior.detach(),
            "e_returned": e_returned.detach(),
        }
        return phi_final.detach(), geo_final.detach(), diag
    return phi_final.detach(), geo_final.detach()


__all__ = ["infer_joint_geo_phys_online_grad"]
