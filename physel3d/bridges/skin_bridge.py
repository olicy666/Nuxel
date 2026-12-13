"""Decoupled visual surfel skins bound to Physel geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..primitives import PhyselBody, local_to_world, world_to_local


@dataclass
class BoundVisualSkin:
    local_offsets: np.ndarray
    colors: np.ndarray
    scales: np.ndarray
    opacities: np.ndarray
    body_id: str
    physel_ids: np.ndarray | None = None


def bind_skin_to_body(
    body: PhyselBody,
    n_surfels_per_physel: int = 128,
    color_rgb: tuple[float, float, float] = (0.25, 0.55, 0.85),
    seed: int = 0,
    surface_tol_m: float = 0.004,
) -> BoundVisualSkin:
    """Sample visible CSG zero-level surface anchors and store them in each Physel's local frame."""
    count = max(1, int(n_surfels_per_physel))
    has_composite = len(body.physels) > 1
    offsets, colors, scales, opacities, ids = [], [], [], [], []
    for index, physel in enumerate(body.physels):
        oversample = count * 3 if has_composite else count
        points = physel.sample_surface_points(oversample, seed=seed + index)
        if has_composite:
            # Keep only visible zero-level CSG boundary points (filters occluded interiors & protruding cavity caps)
            body_d = np.abs(body.sdf(points))
            visible = points[body_d <= surface_tol_m]
            if len(visible) == 0:
                continue
            points = visible[:count]
        n_kept = len(points)
        offsets.append(world_to_local(points, physel.pos, physel.quat))
        colors.append(np.tile(np.asarray(color_rgb, dtype=float), (n_kept, 1)))
        scales.append(np.tile(np.maximum(physel.size, 1e-4) / 64.0, (n_kept, 1)))
        opacities.append(np.ones(n_kept, dtype=float))
        ids.extend([physel.pid] * n_kept)
    skin = BoundVisualSkin(
        np.concatenate(offsets, axis=0) if offsets else np.empty((0, 3)),
        np.concatenate(colors, axis=0) if colors else np.empty((0, 3)),
        np.concatenate(scales, axis=0) if scales else np.empty((0, 3)),
        np.concatenate(opacities, axis=0) if opacities else np.empty((0,)),
        body.id,
        np.asarray(ids, dtype=object),
    )
    body.skin_ref = {"type": "bound_surfel_skin", "n_surfels": int(len(skin.local_offsets)), "bound": True}
    return skin


def transform_skin_world(body: PhyselBody, skin: BoundVisualSkin) -> tuple[np.ndarray, np.ndarray]:
    """Transform bound anchors with the current Physel poses."""
    if skin.body_id != body.id:
        raise ValueError(f"skin belongs to {skin.body_id}, not {body.id}")
    if len(skin.local_offsets) == 0:
        return np.empty((0, 3)), np.asarray(skin.colors).copy()
    if skin.physel_ids is None:
        if len(body.physels) != 1:
            raise ValueError("skin lacks physel association for a multi-physel body")
        return local_to_world(skin.local_offsets, body.physels[0].pos, body.physels[0].quat), skin.colors.copy()
    world_points = np.empty_like(skin.local_offsets, dtype=float)
    for pid in np.unique(skin.physel_ids):
        mask = skin.physel_ids == pid
        physel = next((item for item in body.physels if item.pid == pid), None)
        if physel is None:
            raise ValueError(f"unknown physel {pid} in skin")
        world_points[mask] = local_to_world(skin.local_offsets[mask], physel.pos, physel.quat)
    return world_points, skin.colors.copy()
