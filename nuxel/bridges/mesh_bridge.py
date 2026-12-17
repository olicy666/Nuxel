"""Standard 3D Mesh bridge (`export_to_mesh` for GLB/OBJ/STL + `from_mesh` fitting to NuxelWorld)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from ..bridges.blender_bridge import _material_color, superquadric_mesh_arrays
from ..field import PhysicsField
from ..fitting import FitConfig, fit_nuxel_body
from ..primitives import GaussianParam, MaterialBelief, NuxelBody
from ..world import NuxelWorld


def world_to_trimesh_scene(world: NuxelWorld, u_res: int = 32, v_res: int = 20):
    """Build a colored `trimesh.Scene` from a `NuxelWorld` (supports GLB/OBJ/STL/PLY export)."""
    import trimesh

    scene = trimesh.Scene()
    for body in world.bodies:
        rgba = _material_color(body.regime)
        rgba_u8 = np.array([int(round(c * 255)) for c in rgba], dtype=np.uint8)
        for p in body.nuxels:
            if p.sign < 0:
                continue
            verts, faces = superquadric_mesh_arrays(p, u_res=u_res, v_res=v_res)
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            mesh.visual.vertex_colors = np.tile(rgba_u8, (len(verts), 1))
            scene.add_geometry(mesh, node_name=f"{body.id}_{p.pid}", geom_name=f"{body.id}_{p.pid}")
    return scene


def export_to_mesh(
    world: NuxelWorld,
    output_path: Union[str, Path],
    u_res: int = 32,
    v_res: int = 20,
) -> Path:
    """Export a `NuxelWorld` directly to `.glb`, `.gltf`, `.obj`, `.stl`, or `.ply`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = world_to_trimesh_scene(world, u_res=u_res, v_res=v_res)
    ext = out.suffix.lower()
    if ext in (".stl", ".ply"):
        merged = scene.dump(concatenate=True)
        merged.export(str(out))
    else:
        scene.export(str(out))
    return out


def from_mesh(
    mesh_or_path: Union[str, Path, object],
    body_id: str = "mesh_body",
    regime: str = "rigid",
    mass_kg: float = 1.0,
    friction: float = 0.5,
    stiffness_npm: float = 30000.0,
    yield_force_n: float = 80.0,
    n_primitives: int = 2,
    n_surface_points: int = 600,
    seed: int = 0,
) -> NuxelWorld:
    """Fit a compact canonical `NuxelWorld` directly from a `.glb`, `.obj`, `.stl`, `.ply`, or `trimesh.Trimesh`."""
    import trimesh

    if isinstance(mesh_or_path, (str, Path)):
        loaded = trimesh.load(str(mesh_or_path), force="mesh")
    else:
        loaded = mesh_or_path
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    pts, _ = trimesh.sample.sample_surface(mesh, int(n_surface_points), seed=int(seed))
    pts = np.asarray(pts, dtype=float)

    # Divide total target mass evenly across fitted nuxels so body.total_mass_belief().mean == mass_kg!
    k_nux = max(1, int(n_primitives))
    per_mass = float(mass_kg) / k_nux
    belief = MaterialBelief(
        mass_kg=GaussianParam(per_mass, 0.1 * per_mass),
        friction=GaussianParam(float(friction), 0.08 * float(friction)),
        stiffness_npm=GaussianParam(float(stiffness_npm), 0.1 * float(stiffness_npm)),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(float(yield_force_n), 0.1 * float(yield_force_n)),
    )
    cfg = FitConfig(n_nuxels=k_nux, n_iters=80, seed=int(seed))
    fit_res = fit_nuxel_body(pts, body_id=body_id, regime=regime, initial_belief=belief, config=cfg)
    return NuxelWorld(field=PhysicsField(), bodies=[fit_res.body])
