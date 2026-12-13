"""Differentiable perception-to-Physel fitting utilities."""
from __future__ import annotations

import copy
import math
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


def _point_scale_sq(points: np.ndarray) -> float:
    """Mean squared radius of point cloud (m^2) for dimensionally consistent normal/SDF loss weighting."""
    pts = np.asarray(points, dtype=float)
    return max(float(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))), 1e-4)


def _loss(params, points, normals, free, cfg, body_id, regime, scale_sq: float = 1.0):
    body = _make_body(params, cfg.n_physels, body_id, regime, cfg.smooth_min_k)
    d, n = body.sdf_and_normal(points)
    value = float(np.mean(d ** 2))
    if normals is not None:
        value += cfg.lambda_normal * scale_sq * float(np.mean(1.0 - np.sum(n * normals, axis=1)))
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
    scale_sq = _point_scale_sq(points)
    x0 = _pack_initial(_initialise(points, cfg.n_physels, cfg.seed), cfg.n_physels)
    bounds = []
    for _ in range(cfg.n_physels):
        bounds.extend([(None, None)] * 7 + [(-5.0, 1.0)] * 3 + [(-8.0, 8.0), (-8.0, 8.0), (None, None)])
    history = []
    def objective(x):
        value = _loss(x, points, normals, free, cfg, body_id, regime, scale_sq=scale_sq)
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
            r = torch.linalg.vector_norm(local, dim=-1)
            r_safe = r.clamp_min(1e-12)
            u = local / r_safe.unsqueeze(-1)
            ux = (torch.abs(u[:, 0]) / size[0]).clamp_min(1e-12)
            uy = (torch.abs(u[:, 1]) / size[1]).clamp_min(1e-12)
            uz = (torch.abs(u[:, 2]) / size[2]).clamp_min(1e-12)
            # Exact homogeneous log-domain superquadric radial SDF (matches NumPy Physel.sdf < 1e-12)
            log_xy = torch.logaddexp((2.0 / eps[1]) * torch.log(ux), (2.0 / eps[1]) * torch.log(uy))
            log_F = torch.logaddexp((eps[1] / eps[0]) * log_xy, (2.0 / eps[0]) * torch.log(uz))
            rho = torch.exp(-0.5 * eps[0] * log_F)
            d_sq = torch.where(r < 1e-12, -torch.min(size), r - rho)
            vals.append(d_sq)
        D = torch.stack(vals)
        return -torch.logsumexp(-cfg.smooth_min_k * D, dim=0) / cfg.smooth_min_k

    scale_sq = _point_scale_sq(np.asarray(surface_points, dtype=float))
    for _ in range(cfg.n_iters):
        opt.zero_grad()
        pts_in = points.detach().requires_grad_(normals is not None)
        d = sdf_all(pts_in)
        loss = torch.mean(d * d)
        if normals is not None:
            g_pts = torch.autograd.grad(d.sum(), pts_in, create_graph=True)[0]
            n_pred = g_pts / torch.linalg.vector_norm(g_pts, dim=-1, keepdim=True).clamp_min(1e-9)
            loss = loss + (cfg.lambda_normal * scale_sq) * torch.mean(1.0 - torch.sum(n_pred * normals, dim=-1))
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


def _pack_physel(p: Physel) -> list[float]:
    e = np.clip((np.asarray(p.eps, dtype=float) - 0.12) / 1.83, 1e-4, 1.0 - 1e-4)
    logit_e = np.log(e / (1.0 - e))
    return (
        list(np.asarray(p.pos, dtype=float))
        + list(np.asarray(p.quat, dtype=float))
        + list(np.log(np.maximum(np.asarray(p.size, dtype=float), 1e-4)))
        + [float(logit_e[0]), float(logit_e[1]), 0.0]
    )


def _unpack_csg_pair(params, body_id: str, regime: str, smooth_min_k: float,
                     out_belief: MaterialBelief, cav_belief: MaterialBelief) -> PhyselBody:
    def _one(arr, pid, sign, level, parent_pid, belief):
        pos = arr[:3]
        quat = arr[3:7]
        size = np.exp(np.clip(arr[7:10], -5.0, 1.0))
        eps = 0.12 + 1.83 / (1.0 + np.exp(-np.clip(arr[10:12], -8.0, 8.0)))
        return Physel(pid, pos, quat, size, eps, belief=copy.deepcopy(belief), sign=sign, level=level, parent_pid=parent_pid)

    p_out = _one(params[:13], "p0", 1, 0, None, out_belief)
    p_cav = _one(params[13:26], "p1", -1, 1, "p0", cav_belief)
    return PhyselBody(body_id, regime, [p_out, p_cav], smooth_min_k=smooth_min_k)


def _init_open_cavity_from_outer(p_out: Physel, cav_pts: np.ndarray, free: np.ndarray | None,
                                 cav_belief: MaterialBelief) -> Physel:
    """Initialize an open-mouth subtractive cavity aligned with p_out's principal frame."""
    from .primitives import local_to_world, world_to_local

    cav_loc = world_to_local(cav_pts, p_out.pos, p_out.quat)
    out_sz = np.asarray(p_out.size, dtype=float)
    lo = np.min(cav_loc, axis=0)
    hi = np.max(cav_loc, axis=0)

    # Detect open mouth face among +/- 3 principal axes of p_out:
    # Check where free-space points penetrate inside p_out OR where inner wall approaches outer rim with open center
    mouth_axis = 2
    mouth_sign = 1
    best_score = -1e9
    free_in_out = None
    if free is not None and len(free) > 0:
        f_loc = world_to_local(free, p_out.pos, p_out.quat)
        in_box = np.all(np.abs(f_loc) <= out_sz * 1.15, axis=1)
        if np.any(in_box):
            free_in_out = f_loc[in_box]

    for ax in range(3):
        other = [k for k in range(3) if k != ax]
        for sgn in (1, -1):
            face_coord = sgn * out_sz[ax]
            # Count cavity points near this face's central cap vs rim
            near_face = (sgn * cav_loc[:, ax]) > (0.65 * out_sz[ax])
            center_cap = near_face & (np.linalg.norm(cav_loc[:, other] / np.maximum(out_sz[other], 1e-4), axis=1) < 0.45)
            rim_reach = float(hi[ax] / max(out_sz[ax], 1e-4)) if sgn > 0 else float(-lo[ax] / max(out_sz[ax], 1e-4))
            score = 2.0 * rim_reach - 3.0 * (float(np.sum(center_cap)) / max(len(cav_loc), 1))
            if free_in_out is not None and len(free_in_out) > 0:
                # Free-space rays near this open face strongly confirm mouth orientation
                near_free = np.mean((sgn * free_in_out[:, ax]) > (0.40 * out_sz[ax]))
                score += 4.0 * float(near_free)
            if score > best_score:
                best_score = score
                mouth_axis = ax
                mouth_sign = sgn

    cav_center_loc = 0.5 * (lo + hi)
    cav_size = np.maximum(0.5 * (hi - lo), 0.008)
    # Extend the open mouth strictly past p_out's face (+18 mm margin) so Boolean Difference cuts an open vessel
    margin = max(0.015, 0.25 * float(out_sz[mouth_axis]))
    if mouth_sign > 0:
        closed_end = float(lo[mouth_axis])
        open_end = float(out_sz[mouth_axis] + margin)
    else:
        closed_end = float(hi[mouth_axis])
        open_end = float(-out_sz[mouth_axis] - margin)
    cav_center_loc[mouth_axis] = 0.5 * (closed_end + open_end)
    cav_size[mouth_axis] = max(0.010, 0.5 * abs(open_end - closed_end))

    # Clamp lateral cavity radii inside outer shell (at least 2mm wall thickness)
    for ax in range(3):
        if ax != mouth_axis:
            cav_size[ax] = min(float(cav_size[ax]), max(0.006, float(out_sz[ax]) - 0.002))

    cav_pos_world = local_to_world(cav_center_loc[None, :], p_out.pos, p_out.quat)[0]
    return Physel(
        "p1",
        cav_pos_world,
        p_out.quat.copy(),
        cav_size,
        p_out.eps.copy(),
        belief=copy.deepcopy(cav_belief),
        sign=-1,
        level=1,
        parent_pid="p0",
    )


def _refine_csg_pair(
    p_out_init: Physel,
    p_cav_init: Physel,
    pts: np.ndarray,
    norms: np.ndarray | None,
    free: np.ndarray | None,
    body_id: str,
    regime: str,
    smooth_min_k: float,
    n_iters: int,
    backend: str,
    device: str,
) -> tuple[PhyselBody, list[float]]:
    """Jointly optimize outer solid (sign=+1) and subtractive cavity (sign=-1) under combined CSG SDF."""
    out_belief = copy.deepcopy(p_out_init.belief)
    cav_belief = copy.deepcopy(p_cav_init.belief)
    cav_belief.mass_kg = GaussianParam(0.0, 0.0)
    scale_sq = _point_scale_sq(pts)
    x0 = np.asarray(_pack_physel(p_out_init) + _pack_physel(p_cav_init), dtype=float)
    use_torch = False
    if backend == "torch":
        use_torch = True
    elif backend == "auto":
        try:
            import torch  # noqa: F401
            use_torch = True
        except ImportError:
            use_torch = False

    history: list[float] = []
    if use_torch:
        import torch

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        pts_t = torch.as_tensor(pts, dtype=torch.float64, device=dev)
        norms_t = None if norms is None else torch.as_tensor(norms, dtype=torch.float64, device=dev)
        free_t = None if (free is None or len(free) == 0) else torch.as_tensor(free, dtype=torch.float64, device=dev)
        # Scale-aware step size so 5cm cups do not overshoot in Adam
        obj_scale = math.sqrt(scale_sq)
        pos_scale = max(obj_scale, 0.02)
        p_pos = torch.nn.Parameter(torch.as_tensor(np.concatenate([x0[:3], x0[13:16]]), dtype=torch.float64, device=dev))
        p_rest = torch.nn.Parameter(torch.as_tensor(np.concatenate([x0[3:13], x0[16:26]]), dtype=torch.float64, device=dev))
        opt = torch.optim.Adam([
            {"params": [p_pos], "lr": 0.025 * pos_scale},
            {"params": [p_rest], "lr": 0.012},
        ])
        n_steps = max(120, int(n_iters))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

        def _assemble():
            p0 = torch.cat([p_pos[:3], p_rest[:10]])
            p1 = torch.cat([p_pos[3:6], p_rest[10:20]])
            return p0, p1

        def _sq_sdf(x, p):
            pos = p[:3]
            quat = p[3:7] / torch.linalg.vector_norm(p[3:7]).clamp_min(1e-12)
            size = torch.exp(p[7:10].clamp(-5.0, 1.0))
            eps = 0.12 + 1.83 * torch.sigmoid(p[10:12].clamp(-8.0, 8.0))
            w, qx, qy, qz = quat
            R = torch.stack((
                torch.stack((1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w))),
                torch.stack((2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w))),
                torch.stack((2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy))),
            ))
            local = (x - pos) @ R
            r = torch.linalg.vector_norm(local, dim=-1)
            r_safe = r.clamp_min(1e-12)
            u = local / r_safe.unsqueeze(-1)
            ux = (torch.abs(u[:, 0]) / size[0]).clamp_min(1e-12)
            uy = (torch.abs(u[:, 1]) / size[1]).clamp_min(1e-12)
            uz = (torch.abs(u[:, 2]) / size[2]).clamp_min(1e-12)
            log_xy = torch.logaddexp((2.0 / eps[1]) * torch.log(ux), (2.0 / eps[1]) * torch.log(uy))
            log_F = torch.logaddexp((eps[1] / eps[0]) * log_xy, (2.0 / eps[0]) * torch.log(uz))
            rho = torch.exp(-0.5 * eps[0] * log_F)
            return torch.where(r < 1e-12, -torch.min(size), r - rho)

        def _csg_sdf(x):
            p0, p1 = _assemble()
            d_pos = _sq_sdf(x, p0)
            d_neg = _sq_sdf(x, p1)
            # Exact zero-bias CSG difference matching PhyselBody.sdf: max(d_pos, -d_neg)
            return torch.maximum(d_pos, -d_neg)

        best_loss = float("inf")
        best_x = x0.copy()
        for _ in range(n_steps):
            opt.zero_grad()
            pts_in = pts_t.detach().requires_grad_(norms_t is not None)
            d = _csg_sdf(pts_in)
            loss = torch.mean(d * d)
            if norms_t is not None:
                g_pts = torch.autograd.grad(d.sum(), pts_in, create_graph=True)[0]
                n_pred = g_pts / torch.linalg.vector_norm(g_pts, dim=-1, keepdim=True).clamp_min(1e-9)
                loss = loss + (0.15 * scale_sq) * torch.mean(1.0 - torch.sum(n_pred * norms_t, dim=-1))
            if free_t is not None:
                loss = loss + 4.0 * torch.mean(torch.relu(-_csg_sdf(free_t)) ** 2)
            val = float(loss.detach().cpu())
            if val < best_loss:
                best_loss = val
                p0_d, p1_d = _assemble()
                best_x = np.concatenate([p0_d.detach().cpu().numpy(), p1_d.detach().cpu().numpy()])
            loss.backward()
            opt.step()
            sched.step()
            history.append(val)
        x_opt = best_x
    else:
        bounds = []
        for _ in range(2):
            bounds.extend([(None, None)] * 7 + [(-5.0, 1.0)] * 3 + [(-8.0, 8.0), (-8.0, 8.0), (None, None)])

        def _obj(x):
            cand = _unpack_csg_pair(x, body_id, regime, smooth_min_k, out_belief, cav_belief)
            d, n = cand.sdf_and_normal(pts)
            val = float(np.mean(d ** 2))
            if norms is not None:
                val += (0.15 * scale_sq) * float(np.mean(1.0 - np.sum(n * norms, axis=1)))
            if free is not None and len(free) > 0:
                val += 4.0 * float(np.mean(np.maximum(-cand.sdf(free), 0.0) ** 2))
            history.append(val)
            return val

        res = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": max(40, int(n_iters)), "ftol": 1e-11, "maxls": 25})
        x_opt = res.x

    return _unpack_csg_pair(x_opt, body_id, regime, smooth_min_k, out_belief, cav_belief), history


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

    def _model_score(res: FitResult) -> float:
        """Unified MDL-regularized physical fit score (lower is better; compares CSG vs additive fairly)."""
        return (
            float(res.surface_rmse)
            + 0.040 * float(res.free_space_violation_rate)
            + 0.004 * (float(res.normal_error_deg) / 90.0)
            + 0.0008 * max(0, len(res.body.physels) - 1)
        )

    # Trigger refinement whenever surface RMSE, normal error, or free-space violation indicates complex geometry
    needs_refine = (
        best.surface_rmse > rmse_tol
        or best.free_space_violation_rate > 0.02
        or (norms is not None and best.normal_error_deg > 14.0)
    )
    candidates: list[FitResult] = [best]

    # Hypothesis A: Subtractive CSG cavity (inward-facing inner-wall points inside outer point envelope)
    if allow_cavities and needs_refine and int(max_physels) >= 2:
        centroid = np.mean(pts, axis=0)
        if norms is not None:
            radial = pts - centroid
            radial_norm = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
            inward_dot = np.sum(radial_norm * norms, axis=1)
            cavity_mask = inward_dot < -0.15
        else:
            d0 = best.body.sdf(pts)
            cavity_mask = d0 < -0.006

        n_cav = int(np.sum(cavity_mask))
        n_out = int(np.sum(~cavity_mask))
        if n_cav >= max(16, int(0.10 * len(pts))) and n_out >= max(24, int(0.25 * len(pts))):
            outer_pts = pts[~cavity_mask]
            outer_norms = None if norms is None else norms[~cavity_mask]
            cav_pts = pts[cavity_mask]

            # Fit outer hull first (do NOT apply cavity-interior free-space to outer-only hull!)
            outer_free = None
            if free is not None and len(free) > 0:
                o_lo, o_hi = outer_pts.min(axis=0), outer_pts.max(axis=0)
                outside_bbox = np.any((free < o_lo - 0.005) | (free > o_hi + 0.005), axis=1)
                outer_free = free[outside_bbox] if np.any(outside_bbox) else None

            fit_out = fit_physel_body(
                outer_pts,
                body_id=body_id,
                regime=regime,
                surface_normals=outer_norms,
                free_space_points=outer_free,
                config=FitConfig(n_physels=1, n_iters=n_iters, seed=seed),
                backend=backend,
                device=device,
                initial_belief=initial_belief,
            )
            p_out_init = copy.deepcopy(fit_out.body.physels[0])
            p_out_init.pid = "p0"
            p_out_init.sign = 1
            p_out_init.level = 0
            p_out_init.parent_pid = None

            cav_belief = copy.deepcopy(initial_belief) if initial_belief is not None else MaterialBelief()
            cav_belief.mass_kg = GaussianParam(0.0, 0.0)
            p_cav_init = _init_open_cavity_from_outer(p_out_init, cav_pts, free, cav_belief)

            csg_body, csg_hist = _refine_csg_pair(
                p_out_init,
                p_cav_init,
                pts,
                norms,
                free,
                body_id=body_id,
                regime=regime,
                smooth_min_k=best.body.smooth_min_k,
                n_iters=n_iters,
                backend=backend,
                device=device,
            )
            d_csg, n_csg = csg_body.sdf_and_normal(pts)
            rmse_csg = float(np.sqrt(np.mean(d_csg ** 2)))
            n_err_csg = (
                0.0
                if norms is None
                else float(np.degrees(np.arccos(np.clip(np.sum(n_csg * norms, axis=1), -1.0, 1.0))).mean())
            )
            viol_csg = 0.0 if free is None or len(free) == 0 else float(np.mean(csg_body.sdf(free) < -1e-4))
            candidates.append(
                FitResult(
                    csg_body,
                    rmse_csg,
                    n_err_csg,
                    viol_csg,
                    0.0,
                    fit_out.backend,
                    best.history + fit_out.history + csg_hist,
                )
            )

    # Hypothesis B: Additive Auto-LOD splitting (competes fairly against CSG via unified _model_score!)
    if needs_refine and int(max_physels) >= 2:
        add_best = best
        for n_p in range(2, int(max_physels) + 1):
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
            candidates.append(cand)
            if _model_score(cand) < 0.90 * _model_score(add_best):
                add_best = cand
                if add_best.surface_rmse <= rmse_tol and add_best.free_space_violation_rate <= 0.02:
                    break
            else:
                break

    best = min(candidates, key=_model_score)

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
