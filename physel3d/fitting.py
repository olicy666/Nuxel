"""Differentiable perception-to-Physel fitting utilities."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .primitives import GaussianParam, MaterialBelief, Physel, PhyselBody, rotmat_to_quat


@dataclass
class FitConfig:
    n_physels: int = 4
    n_iters: int = 200
    lr: float = 0.03
    lambda_normal: float = 0.1
    lambda_free_space: float = 2.0
    lambda_sparsity: float = 1e-5
    smooth_min_k: float = 40.0
    seed: int = 0


@dataclass
class FitResult:
    body: PhyselBody
    surface_rmse: float
    normal_error_deg: float
    free_space_violation_rate: float
    fit_time_s: float
    backend: str
    history: list[float]


def _initialise(surface_points, n_physels, seed):
    points = np.asarray(surface_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("surface_points must have shape (N, 3) and be nonempty")
    rng = np.random.default_rng(seed)
    n = min(int(n_physels), len(points))
    centers = [points[rng.integers(len(points))]]
    for _ in range(1, n):
        dist = np.min(((points[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        centers.append(points[int(np.argmax(dist))])
    centers = np.asarray(centers)
    labels = np.argmin(((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1), axis=1)
    result = []
    for i in range(n):
        cluster = points[labels == i]
        if len(cluster) < 4:
            cluster = points
        mean = cluster.mean(0)
        cov = np.cov(cluster - mean, rowvar=False) + np.eye(3) * 1e-8
        vals, vecs = np.linalg.eigh(cov)
        # Put the most distinct principal axis (axisymmetric cylinder/slab symmetry axis) on local Z
        if abs(vals[2] - vals[1]) >= abs(vals[1] - vals[0]):
            order = np.array([0, 1, 2])
        else:
            order = np.array([2, 1, 0])
        rotation = vecs[:, order]
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        local = (cluster - mean) @ rotation
        size = np.maximum(np.max(np.abs(local), axis=0) * 1.03, 1e-3)
        # world_to_local computes (p - pos) @ R, so R must equal the PCA column basis.
        result.append((mean, rotmat_to_quat(rotation), size))
    while len(result) < n_physels:
        result.append(result[-1])
    return result


def _make_body(params, n_physels, body_id, regime, smooth_min_k, initial_belief=None):
    physels = []
    stride = 13
    for i in range(n_physels):
        p = params[i * stride:(i + 1) * stride]
        pos, quat, log_size = p[:3], p[3:7], p[7:10]
        eps = 0.12 + 1.83 / (1.0 + np.exp(-p[10:12]))
        belief = copy.deepcopy(initial_belief) if initial_belief is not None else MaterialBelief()
        physels.append(Physel(f"p{i}", pos, quat, np.exp(log_size), eps, belief=belief))
    return PhyselBody(body_id, regime, physels, smooth_min_k=smooth_min_k)


def _pack_initial(initial, n):
    packed = []
    for mean, quat, size in initial[:n]:
        packed.extend(mean)
        packed.extend(quat)
        packed.extend(np.log(np.maximum(size, 1e-4)))
        packed.extend([-0.5, -0.5, 0.0])
    return np.asarray(packed, dtype=float)


def _loss(params, points, normals, free, cfg, body_id, regime):
    body = _make_body(params, cfg.n_physels, body_id, regime, cfg.smooth_min_k)
    d, n = body.sdf_and_normal(points)
    value = float(np.mean(d ** 2))
    if normals is not None:
        value += cfg.lambda_normal * float(np.mean(1.0 - np.sum(n * normals, axis=1)))
    if free is not None and len(free):
        value += cfg.lambda_free_space * float(np.mean(np.maximum(-body.sdf(free), 0.0) ** 2))
    value += cfg.lambda_sparsity * float(np.mean(np.exp(np.asarray(params)[7::13])))
    return value


def fit_physels_numpy(surface_points, surface_normals=None, free_space_points=None,
                      body_id="fitted_body", regime="rigid", config=None,
                      initial_belief=None):
    cfg = config or FitConfig()
    points = np.asarray(surface_points, dtype=float)
    normals = None if surface_normals is None else np.asarray(surface_normals, dtype=float)
    free = None if free_space_points is None else np.asarray(free_space_points, dtype=float)
    x0 = _pack_initial(_initialise(points, cfg.n_physels, cfg.seed), cfg.n_physels)
    bounds = []
    for _ in range(cfg.n_physels):
        bounds.extend([(None, None)] * 7 + [(-5.0, 1.0)] * 3 + [(-8.0, 8.0), (-8.0, 8.0), (None, None)])
    history = []
    def objective(x):
        value = _loss(x, points, normals, free, cfg, body_id, regime)
        history.append(value)
        return value
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": cfg.n_iters, "ftol": 1e-12, "maxls": 30})
    return _result_from_params(result.x, points, normals, free, cfg, body_id, regime,
                               "numpy", history, initial_belief=initial_belief)


def fit_physels_torch(surface_points, surface_normals=None, free_space_points=None,
                      body_id="fitted_body", regime="rigid", config=None,
                      device="auto", initial_belief=None):
    import torch
    cfg = config or FitConfig()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    points = torch.as_tensor(surface_points, dtype=torch.float64, device=device)
    normals = None if surface_normals is None else torch.as_tensor(surface_normals, dtype=torch.float64, device=device)
    free = None if free_space_points is None else torch.as_tensor(free_space_points, dtype=torch.float64, device=device)
    init = _pack_initial(_initialise(np.asarray(surface_points), cfg.n_physels, cfg.seed), cfg.n_physels)
    raw = torch.nn.Parameter(torch.as_tensor(init, dtype=torch.float64, device=device))
    opt = torch.optim.Adam([raw], lr=cfg.lr)
    history = []

    def sdf_all(x):
        vals = []
        for i in range(cfg.n_physels):
            p = raw[i * 13:(i + 1) * 13]
            pos = p[:3]
            quat = p[3:7] / torch.linalg.vector_norm(p[3:7]).clamp_min(1e-12)
            size = torch.exp(p[7:10].clamp(-5.0, 1.5))
            eps = 0.12 + 1.83 * torch.sigmoid(p[10:12])
            w, qx, qy, qz = quat
            R = torch.stack((
                torch.stack((1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w))),
                torch.stack((2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w))),
                torch.stack((2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy))),
            ))
            local = (x - pos) @ R
            r = torch.linalg.vector_norm(local, dim=-1).clamp_min(1e-9)
            pwr = 2.0 / eps[1]
            qwr = 2.0 / eps[0]
            ax_term = (torch.abs(local[:, 0]) / size[0]).clamp_min(1e-9).pow(pwr)
            ay_term = (torch.abs(local[:, 1]) / size[1]).clamp_min(1e-9).pow(pwr)
            u = (ax_term + ay_term).clamp_min(1e-12)
            az_term = (torch.abs(local[:, 2]) / size[2]).clamp_min(1e-9).pow(qwr)
            F = (u.pow(eps[1] / eps[0]) + az_term).clamp_min(1e-12)
            vals.append(r * (1.0 - F.pow(-eps[0] / 2.0)))
        D = torch.stack(vals)
        return -torch.logsumexp(-cfg.smooth_min_k * D, dim=0) / cfg.smooth_min_k

    for _ in range(cfg.n_iters):
        opt.zero_grad()
        pts_in = points.detach().requires_grad_(normals is not None)
        d = sdf_all(pts_in)
        loss = torch.mean(d * d)
        if normals is not None:
            g_pts = torch.autograd.grad(d.sum(), pts_in, create_graph=True)[0]
            n_pred = g_pts / torch.linalg.vector_norm(g_pts, dim=-1, keepdim=True).clamp_min(1e-9)
            loss = loss + cfg.lambda_normal * torch.mean(1.0 - torch.sum(n_pred * normals, dim=-1))
        if free is not None and len(free):
            loss = loss + cfg.lambda_free_space * torch.mean(torch.relu(-sdf_all(free)) ** 2)
        loss = loss + cfg.lambda_sparsity * torch.mean(torch.exp(raw[7::13].clamp(-5.0, 1.5)))
        loss.backward()
        opt.step()
        history.append(float(loss.detach().cpu()))
    params = raw.detach().cpu().numpy()
    return _result_from_params(
        params,
        np.asarray(surface_points),
        None if surface_normals is None else np.asarray(surface_normals),
        None if free_space_points is None else np.asarray(free_space_points),
        cfg,
        body_id,
        regime,
        "torch",
        history,
        initial_belief=initial_belief,
    )


def _result_from_params(params, points, normals, free, cfg, body_id, regime, backend, history, initial_belief=None):
    body = _make_body(params, cfg.n_physels, body_id, regime, cfg.smooth_min_k, initial_belief=initial_belief)
    d, n = body.sdf_and_normal(points)
    normal_error = 0.0 if normals is None else np.degrees(np.arccos(np.clip(np.sum(n * normals, axis=1), -1, 1))).mean()
    violation = 0.0 if free is None or len(free) == 0 else float(np.mean(body.sdf(free) < -1e-4))
    return FitResult(body, float(np.sqrt(np.mean(d ** 2))), float(normal_error), violation, 0.0, backend, history)


def fit_physel_body(surface_points, body_id="fitted_body", regime="rigid", surface_normals=None,
                    free_space_points=None, config=None, backend="auto", device="auto", initial_belief=None):
    cfg = config or FitConfig()
    start = time.perf_counter()
    if backend == "auto":
        try:
            import torch  # noqa: F401
            backend = "torch"
        except ImportError:
            backend = "numpy"
    kwargs = dict(surface_points=surface_points, surface_normals=surface_normals, free_space_points=free_space_points,
                  body_id=body_id, regime=regime, config=cfg, initial_belief=initial_belief)
    if backend == "torch":
        result = fit_physels_torch(device=device, **kwargs)
    elif backend == "numpy":
        result = fit_physels_numpy(**kwargs)
    else:
        raise ValueError("backend must be auto, numpy, or torch")
    result.fit_time_s = time.perf_counter() - start
    return result


def sample_free_space_along_rays(camera_origins, surface_points, n_per_ray=3, margin=0.015, seed=0):
    origins = np.asarray(camera_origins, dtype=float)
    surfaces = np.asarray(surface_points, dtype=float)
    if len(origins) == 1:
        origins = np.repeat(origins, len(surfaces), axis=0)
    rng = np.random.default_rng(seed)
    out = []
    for origin, surface in zip(origins, surfaces):
        direction = surface - origin
        distance = np.linalg.norm(direction)
        if distance <= margin:
            continue
        direction /= distance
        fractions = np.sort(rng.uniform(0.05, 0.95, n_per_ray))
        for fraction in fractions:
            travel = min(distance * fraction, distance - margin)
            out.append(origin + direction * travel)
    return np.asarray(out, dtype=float).reshape(-1, 3)


def fit_physel_body_adaptive(
    surface_points,
    body_id: str = "fitted_body",
    regime: str = "rigid",
    surface_normals=None,
    free_space_points=None,
    max_physels: int = 4,
    rmse_tol: float = 0.005,
    n_iters: int = 180,
    backend: str = "auto",
    device: str = "auto",
    initial_belief=None,
    allow_cavities: bool = True,
    canonicalize: bool = True,
    seed: int = 0,
) -> FitResult:
    """Auto-LOD adaptive fitting: discovers required primitive count and subtractive CSG cavities automatically."""
    from .canonical import canonicalize_body

    start = time.perf_counter()
    pts = np.asarray(surface_points, dtype=float)
    norms = None if surface_normals is None else np.asarray(surface_normals, dtype=float)
    free = None if free_space_points is None else np.asarray(free_space_points, dtype=float)

    # Stage 0: coarse Level-0 single-physel envelope
    best = fit_physel_body(
        pts,
        body_id=body_id,
        regime=regime,
        surface_normals=norms,
        free_space_points=free,
        config=FitConfig(n_physels=1, n_iters=n_iters, seed=seed),
        backend=backend,
        device=device,
        initial_belief=initial_belief,
    )

    # Check for subtractive CSG cavity: interior points strictly inside Level-0 hull with inward normals
    if allow_cavities and best.surface_rmse > rmse_tol and max_physels >= 2:
        centroid = np.mean(pts, axis=0)
        d0 = best.body.sdf(pts)
        if norms is not None:
            radial = pts - centroid
            radial_norm = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
            inward_dot = np.sum(radial_norm * norms, axis=1)
            # Cavity inner walls face inward toward the centroid and lie inside/near the coarse Level-0 envelope
            cavity_mask = (inward_dot < -0.15) & (d0 < 0.005)
        else:
            cavity_mask = d0 < -0.006

        n_cav = int(np.sum(cavity_mask))
        n_out = int(np.sum(~cavity_mask))
        if n_cav >= max(16, int(0.10 * len(pts))) and n_out >= max(24, int(0.25 * len(pts))):
            outer_pts = pts[~cavity_mask]
            outer_norms = None if norms is None else norms[~cavity_mask]
            cav_pts = pts[cavity_mask]
            # Subtractive cavity's outward surface normal is opposite to the solid's inner wall normal
            cav_norms = None if norms is None else -norms[cavity_mask]

            fit_out = fit_physel_body(
                outer_pts,
                body_id=body_id,
                regime=regime,
                surface_normals=outer_norms,
                free_space_points=free,
                config=FitConfig(n_physels=1, n_iters=n_iters, seed=seed),
                backend=backend,
                device=device,
                initial_belief=initial_belief,
            )
            cav_belief = copy.deepcopy(initial_belief) if initial_belief is not None else MaterialBelief()
            cav_belief.mass_kg = GaussianParam(0.0, 0.0)
            fit_cav = fit_physel_body(
                cav_pts,
                body_id=f"{body_id}_cav",
                regime=regime,
                surface_normals=cav_norms,
                free_space_points=None,
                config=FitConfig(n_physels=1, n_iters=n_iters, seed=seed + 1),
                backend=backend,
                device=device,
                initial_belief=cav_belief,
            )
            p_out = copy.deepcopy(fit_out.body.physels[0])
            p_out.pid = "p0"
            p_out.sign = 1
            p_out.level = 0
            p_out.parent_pid = None

            p_cav = copy.deepcopy(fit_cav.body.physels[0])
            p_cav.pid = "p1"
            p_cav.sign = -1
            p_cav.level = 1
            p_cav.parent_pid = "p0"
            # Extend top of open cavity slightly above outer rim if cavity points reach upper half
            cav_z_max = float(np.max(cav_pts[:, 2]))
            out_z_max = float(p_out.pos[2] + p_out.size[2])
            if cav_z_max >= out_z_max - 0.015:
                extra = 0.012
                p_cav.pos[2] += 0.5 * extra
                p_cav.size[2] += 0.5 * extra

            csg_body = PhyselBody(body_id, regime, [p_out, p_cav], smooth_min_k=best.body.smooth_min_k)
            d_csg, n_csg = csg_body.sdf_and_normal(pts)
            rmse_csg = float(np.sqrt(np.mean(d_csg ** 2)))
            n_err_csg = (
                0.0
                if norms is None
                else float(np.degrees(np.arccos(np.clip(np.sum(n_csg * norms, axis=1), -1.0, 1.0))).mean())
            )
            viol_csg = 0.0 if free is None or len(free) == 0 else float(np.mean(csg_body.sdf(free) < -1e-4))
            if rmse_csg < 0.80 * best.surface_rmse and viol_csg <= best.free_space_violation_rate + 0.01:
                best = FitResult(
                    csg_body,
                    rmse_csg,
                    n_err_csg,
                    viol_csg,
                    0.0,
                    fit_out.backend,
                    best.history + fit_out.history + fit_cav.history,
                )

    # Additive Auto-LOD splitting if solid multi-part error still exceeds rmse_tol
    has_cavity = any(p.sign < 0 for p in best.body.physels)
    if not has_cavity and best.surface_rmse > rmse_tol:
        for n_p in range(2, max(2, int(max_physels)) + 1):
            cand = fit_physel_body(
                pts,
                body_id=body_id,
                regime=regime,
                surface_normals=norms,
                free_space_points=free,
                config=FitConfig(n_physels=n_p, n_iters=n_iters, seed=seed + n_p),
                backend=backend,
                device=device,
                initial_belief=initial_belief,
            )
            if cand.surface_rmse < 0.85 * best.surface_rmse:
                # Assign coarse Level 0 to largest primitive and Level 1 to detail children
                vols = [p.volume_estimate() for p in cand.body.physels]
                root_idx = int(np.argmax(vols))
                root_pid = cand.body.physels[root_idx].pid
                for idx, p in enumerate(cand.body.physels):
                    if idx == root_idx:
                        p.level = 0
                        p.parent_pid = None
                    else:
                        p.level = 1
                        p.parent_pid = root_pid
                best = cand
                if best.surface_rmse <= rmse_tol:
                    break
            else:
                break

    if canonicalize:
        best.body, _ = canonicalize_body(best.body, rename_physels=True)
        d_f, n_f = best.body.sdf_and_normal(pts)
        best.surface_rmse = float(np.sqrt(np.mean(d_f ** 2)))
        best.normal_error_deg = (
            0.0
            if norms is None
            else float(np.degrees(np.arccos(np.clip(np.sum(n_f * norms, axis=1), -1.0, 1.0))).mean())
        )
        best.free_space_violation_rate = (
            0.0 if free is None or len(free) == 0 else float(np.mean(best.body.sdf(free) < -1e-4))
        )

    best.fit_time_s = time.perf_counter() - start
    return best
