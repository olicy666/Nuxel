"""Honest traditional 3-D representation baselines."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..bridges.blender_bridge import compile_to_blender_script
from ..bridges.mujoco_bridge import compile_to_mujoco_xml
from ..primitives import PhyselBody
from ..world import PhyselWorld


def _as_points(points: np.ndarray) -> np.ndarray:
    value = np.asarray(points, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    return value


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def evaluate_geometry_representation(
    rep: Any,
    gt_body: PhyselBody,
    surface_points: np.ndarray,
    surface_normals: np.ndarray,
    interior_points: np.ndarray,
    exterior_points: np.ndarray,
    free_space_points: np.ndarray,
) -> dict:
    """Measure geometry fidelity and query throughput with common observations."""
    surface_points = _as_points(surface_points)
    surface_normals = _as_points(surface_normals)
    interior_points = _as_points(interior_points)
    exterior_points = _as_points(exterior_points)
    free_space_points = _as_points(free_space_points)
    distances, normals = rep.sdf_and_normal(surface_points)
    normals = np.asarray(normals, dtype=float)
    target = np.asarray(surface_normals, dtype=float)
    cosine = np.sum(normals * target, axis=1)
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    query = np.concatenate((interior_points, exterior_points), axis=0)
    expected = np.asarray(gt_body.sdf(query)) < 0.0
    predicted = np.asarray(rep.sdf(query)) < 0.0
    probe = np.concatenate((surface_points, free_space_points), axis=0)
    start = time.perf_counter()
    for _ in range(max(1, int(np.ceil(1000 / len(probe))))):
        rep.sdf(probe)
    elapsed = max(time.perf_counter() - start, 1e-12)
    calls = max(1, int(np.ceil(1000 / len(probe)))) * len(probe)
    return {
        "primitive_count": int(rep.primitive_count()),
        "byte_size": int(rep.byte_size()),
        "estimated_tokens": int(rep.estimated_tokens()),
        "inside_outside_acc": float(np.mean(predicted == expected)),
        "surface_rmse": _rmse(distances),
        "normal_error_deg": float(np.mean(angles)),
        "floater_false_contact_rate": float(np.mean(np.asarray(rep.sdf(free_space_points)) < 0.005)),
        "query_fps": float(calls / elapsed),
    }


@dataclass
class PointCloudRep:
    points: np.ndarray
    normals: np.ndarray | None = None
    k_neighbors: int = 12

    def __post_init__(self):
        self.points = _as_points(self.points).astype(np.float32)
        self.normals = None if self.normals is None else _as_points(self.normals).astype(np.float32)
        from scipy.spatial import cKDTree
        self._tree = cKDTree(self.points)

    @classmethod
    def from_surface(cls, points, normals=None, k_neighbors=12):
        return cls(points, normals, k_neighbors)

    def sdf(self, pts):
        values = _as_points(np.asarray(pts, dtype=float))
        return self._tree.query(values, k=1)[0]

    def sdf_and_normal(self, pts):
        values = _as_points(np.asarray(pts, dtype=float))
        distances, indices = self._tree.query(values, k=1)
        normals = []
        for point, index in zip(values, indices):
            if self.normals is not None:
                normal = self.normals[index]
            else:
                k = min(max(3, self.k_neighbors), len(self.points))
                _, neighbors = self._tree.query(point, k=k)
                centered = self.points[neighbors] - np.mean(self.points[neighbors], axis=0)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                normal = vh[-1]
            normals.append(normal / max(np.linalg.norm(normal), 1e-12))
        return distances, np.asarray(normals)

    def primitive_count(self):
        return len(self.points)

    def byte_size(self):
        return int(self.points.nbytes)

    def to_llm_text(self, max_points=40):
        sample = self.points[:max_points].round(5).tolist()
        extent = np.ptp(self.points, axis=0).round(5).tolist()
        return json.dumps({"type": "point_cloud", "count": len(self.points),
                           "sample_points": sample, "aabb_extent": extent}, separators=(",", ":"))

    def estimated_tokens(self):
        return max(1, round(len(self.to_llm_text()) / 4))


@dataclass
class VoxelRep:
    occupancy: np.ndarray
    origin: np.ndarray
    voxel_size: float
    signed_distance: np.ndarray

    @classmethod
    def from_surface(cls, points, voxel_size=0.015, pad_voxels=3):
        from scipy.ndimage import binary_fill_holes, distance_transform_edt
        points = _as_points(points)
        size = float(voxel_size)
        lower = points.min(axis=0) - pad_voxels * size
        shape = np.ceil((points.max(axis=0) - lower) / size).astype(int) + 1
        indices = np.floor((points - lower) / size).astype(int)
        occupancy = np.zeros(tuple(shape), dtype=bool)
        occupancy[tuple(indices.T)] = True
        occupancy = binary_fill_holes(occupancy)
        outside = distance_transform_edt(~occupancy) * size
        inside = distance_transform_edt(occupancy) * size
        signed = outside - inside
        return cls(occupancy, lower, size, signed.astype(np.float32))

    def _lookup(self, pts):
        from scipy.ndimage import map_coordinates
        pts = _as_points(np.asarray(pts, dtype=float))
        coords = ((pts - self.origin) / self.voxel_size).T
        values = map_coordinates(self.signed_distance, coords, order=1, mode="nearest")
        gradients = np.gradient(self.signed_distance, self.voxel_size, edge_order=1)
        grad = np.column_stack([map_coordinates(g, coords, order=1, mode="nearest") for g in gradients])
        return values, grad

    def sdf(self, pts):
        return self._lookup(pts)[0]

    def sdf_and_normal(self, pts):
        values, gradients = self._lookup(pts)
        return values, gradients / np.maximum(np.linalg.norm(gradients, axis=1, keepdims=True), 1e-12)

    def primitive_count(self):
        return int(self.occupancy.size)

    def byte_size(self):
        return int(self.occupancy.nbytes)

    def to_llm_text(self):
        return json.dumps({"type": "voxel_grid", "shape": list(self.occupancy.shape),
                           "voxel_size_m": self.voxel_size}, separators=(",", ":"))

    def estimated_tokens(self):
        return max(1, round(len(self.to_llm_text()) / 4))


@dataclass
class MeshRep:
    mesh: Any

    @classmethod
    def from_surface(cls, points, gt_mesh=None):
        if gt_mesh is None:
            import trimesh
            mesh = trimesh.PointCloud(_as_points(points)).convex_hull
        else:
            mesh = gt_mesh.copy()
        return cls(mesh)

    def _query(self, pts):
        import trimesh
        pts = _as_points(np.asarray(pts, dtype=float))
        if len(pts) == 0:
            return np.zeros((0,), dtype=float), np.zeros((0, 3), dtype=float)
        # Fast exact naive triangle distance on small convex meshes avoids trimesh+rtree empty-candidate IndexError
        if not (self.mesh.is_convex and len(self.mesh.faces) <= 512):
            try:
                signed = -trimesh.proximity.signed_distance(self.mesh, pts)
                _, _, face = trimesh.proximity.closest_point(self.mesh, pts)
                normals = self.mesh.face_normals[np.asarray(face, dtype=int)]
                return signed, normals
            except (ImportError, ModuleNotFoundError, IndexError):
                pass
        # Exact pure-NumPy closest-triangle path (never unsigned vertex distance!)
        closest, dist, face = trimesh.proximity.closest_point_naive(self.mesh, pts)
        normals = self.mesh.face_normals[np.asarray(face, dtype=int)]
        if self.mesh.is_convex:
            # Exact convex-hull inside/outside via face half-spaces: inside iff dot(p - c_f, n_f) <= 0 for all f
            tri_c = np.asarray(self.mesh.triangles_center, dtype=float)
            tri_n = np.asarray(self.mesh.face_normals, dtype=float)
            signed_planes = np.einsum("ij,fj->if", pts, tri_n) - np.einsum("fj,fj->f", tri_c, tri_n)[None, :]
            inside = np.all(signed_planes <= 1e-7, axis=1)
            signed = np.where(inside, -dist, dist)
        else:
            dot = np.sum((pts - closest) * normals, axis=1)
            signed = np.where(dot < 0.0, -dist, dist)
        return signed, normals

    def sdf(self, pts):
        return self._query(pts)[0]

    def sdf_and_normal(self, pts):
        return self._query(pts)

    def primitive_count(self):
        return int(len(self.mesh.faces))

    def byte_size(self):
        return int(np.asarray(self.mesh.vertices, dtype=np.float32).nbytes +
                   np.asarray(self.mesh.faces, dtype=np.int32).nbytes)

    def to_llm_text(self):
        return json.dumps({"type": "triangle_mesh", "vertices": len(self.mesh.vertices),
                           "faces": len(self.mesh.faces)}, separators=(",", ":"))

    def estimated_tokens(self):
        return max(1, round(len(self.to_llm_text()) / 4))


@dataclass
class Gaussian3DRep:
    positions: np.ndarray
    scales: np.ndarray
    quaternions: np.ndarray
    opacity: np.ndarray
    colors: np.ndarray
    normals: np.ndarray

    @classmethod
    def from_observations(cls, surface_points, surface_normals=None, free_space_points=None,
                          n_gaussians=1200, floater_ratio=0.0, seed=0, corruption_points=None):
        """Construct 3DGS baseline from surface observations.

        Note: Never injects floaters from evaluation free_space_points (prevents circularity).
        Pass floater_ratio > 0 or explicit independent corruption_points for shared-corruption stress tests.
        """
        points = _as_points(surface_points)
        rng = np.random.default_rng(seed)
        count = int(n_gaussians)
        indices = rng.choice(len(points), count, replace=len(points) < count)
        positions = points[indices].copy()
        if surface_normals is None:
            normals = np.tile([0.0, 0.0, 1.0], (count, 1))
        else:
            normals = _as_points(surface_normals)[indices].copy()
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        scales = np.column_stack((np.full(count, 0.006), np.full(count, 0.006), np.full(count, 0.001)))
        floaters = 0
        if corruption_points is not None and len(corruption_points) > 0:
            corr = _as_points(corruption_points)
            floaters = len(corr)
            positions = np.vstack((positions, corr))
            normals = np.vstack((normals, np.tile([0.0, 0.0, 1.0], (floaters, 1))))
            scales = np.vstack((scales, np.full((floaters, 3), 0.012)))
        elif float(floater_ratio) > 0.0:
            # Independent uniform off-surface floaters inside expanded AABB (strictly disjoint from eval queries)
            floaters = int(count * float(floater_ratio))
            if floaters > 0:
                lo = points.min(axis=0)
                hi = points.max(axis=0)
                span = np.maximum(hi - lo, 0.05)
                pad = 0.6 * span
                cand = rng.uniform(lo - pad, hi + pad, size=(floaters * 4, 3))
                d_surf = np.min(np.linalg.norm(cand[:, None, :] - points[None, :, :], axis=2), axis=1)
                off = cand[d_surf > 0.025]
                chosen = off[:floaters] if len(off) >= floaters else cand[:floaters]
                floaters = len(chosen)
                positions = np.vstack((positions, chosen))
                normals = np.vstack((normals, np.tile([0.0, 0.0, 1.0], (floaters, 1))))
                scales = np.vstack((scales, np.full((floaters, 3), 0.012)))
        total = len(positions)
        quaternions = np.tile([1.0, 0.0, 0.0, 0.0], (total, 1))
        opacity = np.ones(total, dtype=float)
        if floaters:
            opacity[-floaters:] = rng.uniform(0.05, 0.35, floaters)
        colors = rng.uniform(0.2, 0.9, (total, 3))
        return cls(positions, scales, quaternions, opacity, colors, normals)

    def _query(self, pts):
        pts = _as_points(np.asarray(pts, dtype=float))
        delta = pts[:, None, :] - self.positions[None, :, :]
        mahalanobis = np.sqrt(np.sum((delta / np.maximum(self.scales[None, :, :], 1e-8)) ** 2, axis=2))
        index = np.argmin(mahalanobis, axis=1)
        return mahalanobis[np.arange(len(pts)), index] * np.min(self.scales[index], axis=1), self.normals[index]

    def sdf(self, pts):
        return self._query(pts)[0]

    def sdf_and_normal(self, pts):
        return self._query(pts)

    def primitive_count(self):
        return int(len(self.positions))

    def byte_size(self):
        return int(len(self.positions) * 14 * 4)

    def to_llm_text(self):
        return json.dumps({"type": "3d_gaussian_splats", "count": len(self.positions),
                           "floaters": int(np.sum(self.opacity < 0.5)),
                           "bounds": np.ptp(self.positions, axis=0).round(5).tolist(),
                           "scale_mean": self.scales.mean(axis=0).round(5).tolist()}, separators=(",", ":"))

    def estimated_tokens(self):
        return max(1, round(len(self.to_llm_text()) / 4))


@dataclass
class StaticURDFRep:
    xml: str
    world: PhyselWorld | None = None

    @classmethod
    def from_world(cls, world):
        import xml.etree.ElementTree as ET
        root = ET.Element("robot", name="scene_urdf")
        ET.SubElement(root, "link", name="world")
        for body in world.bodies:
            if body.regime == "fluid" and body.container_id:
                continue
            link = ET.SubElement(root, "link", name=body.id)
            mass = body.total_mass_belief().mean
            com = body.com_world()
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "origin", xyz=" ".join(f"{x:.4f}" for x in com), rpy="0 0 0")
            ET.SubElement(inertial, "mass", value=f"{mass:.4f}")
            ET.SubElement(inertial, "inertia", ixx="1e-3", ixy="0", ixz="0", iyy="1e-3", iyz="0", izz="1e-3")
            for physel in body.physels:
                kind = "box" if np.all(physel.eps < 0.4) else "cylinder"
                for tag in ("visual", "collision"):
                    node = ET.SubElement(link, tag, name=f"{body.id}_{physel.pid}_{tag}")
                    ET.SubElement(node, "origin", xyz=" ".join(f"{x:.4f}" for x in physel.pos), rpy="0 0 0")
                    geom = ET.SubElement(node, "geometry")
                    if kind == "box":
                        ET.SubElement(geom, "box", size=" ".join(f"{2 * x:.4f}" for x in physel.size))
                    else:
                        ET.SubElement(
                            geom,
                            "cylinder",
                            radius=f"{float(np.mean(physel.size[:2])):.4f}",
                            length=f"{2 * physel.size[2]:.4f}",
                        )
            jtype = "prismatic" if body.regime == "articulated" else ("fixed" if body.regime == "fixed" else "floating")
            joint = ET.SubElement(root, "joint", name=f"joint_{body.id}", type=jtype)
            ET.SubElement(joint, "parent", link="world")
            ET.SubElement(joint, "child", link=body.id)
            if jtype == "prismatic":
                ET.SubElement(joint, "axis", xyz="1 0 0")
                ET.SubElement(joint, "limit", lower="0.0", upper="0.30", effort="100", velocity="1.0")
        return cls(ET.tostring(root, encoding="unicode"), world)

    def to_llm_text(self):
        return self.xml

    def byte_size(self):
        return len(self.xml.encode())

    def estimated_tokens(self):
        return max(1, round(len(self.xml) / 4))

    def primitive_count(self):
        return self.xml.count("<visual ")

    def sdf(self, pts):
        if self.world is None or not self.world.bodies:
            raise RuntimeError("URDF geometry queries require a source world")
        return np.min(np.stack([body.sdf(pts) for body in self.world.bodies]), axis=0)

    def sdf_and_normal(self, pts):
        if self.world is None or not self.world.bodies:
            raise RuntimeError("URDF geometry queries require a source world")
        values = [body.sdf_and_normal(pts) for body in self.world.bodies]
        distances = np.stack([item[0] for item in values])
        index = np.argmin(distances, axis=0)
        normals = np.stack([item[1] for item in values])
        return np.min(distances, axis=0), np.take_along_axis(normals, index[None, ..., None], axis=0)[0]


@dataclass
class BlenderCodeRep:
    script: str
    world: PhyselWorld | None = None

    @classmethod
    def from_world(cls, world):
        """Procedural LL3M-style Blender Python modeling script (visual geometry & shaders only)."""
        lines = [
            "import bpy",
            "bpy.ops.wm.read_factory_settings(use_empty=True)",
        ]
        for body in world.bodies:
            for physel in body.physels:
                pos = tuple(round(float(v), 4) for v in physel.pos)
                size = tuple(round(float(v), 4) for v in physel.size)
                if physel.eps[0] < 0.4 and physel.eps[1] < 0.4:
                    lines.append(f"bpy.ops.mesh.primitive_cube_add(size=2.0, location={pos})")
                    lines.append(f"obj = bpy.context.active_object; obj.name = '{body.id}_{physel.pid}'; obj.scale = {size}")
                elif physel.eps[0] < 0.4 and physel.eps[1] >= 0.7:
                    rad = round(float(0.5 * (physel.size[0] + physel.size[1])), 4)
                    depth = round(float(2.0 * physel.size[2]), 4)
                    lines.append(f"bpy.ops.mesh.primitive_cylinder_add(radius={rad}, depth={depth}, location={pos})")
                    lines.append(f"obj = bpy.context.active_object; obj.name = '{body.id}_{physel.pid}'")
                else:
                    lines.append(f"bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location={pos})")
                    lines.append(f"obj = bpy.context.active_object; obj.name = '{body.id}_{physel.pid}'; obj.scale = {size}")
                lines.append(f"mat = bpy.data.materials.new('{body.id}_mat'); obj.data.materials.append(mat)")
        return cls("\n".join(lines) + "\n", world)

    def to_llm_text(self):
        return self.script

    def byte_size(self):
        return len(self.script.encode())

    def estimated_tokens(self):
        return max(1, round(len(self.script) / 4))

    def primitive_count(self):
        return self.script.count("bpy.ops.mesh.primitive_")

    def sdf(self, pts):
        if self.world is None or not self.world.bodies:
            raise RuntimeError("Blender script geometry queries require a source world")
        return np.min(np.stack([body.sdf(pts) for body in self.world.bodies]), axis=0)

    def sdf_and_normal(self, pts):
        if self.world is None or not self.world.bodies:
            raise RuntimeError("Blender script geometry queries require a source world")
        values = [body.sdf_and_normal(pts) for body in self.world.bodies]
        distances = np.stack([item[0] for item in values])
        index = np.argmin(distances, axis=0)
        normals = np.stack([item[1] for item in values])
        return np.min(distances, axis=0), np.take_along_axis(normals, index[None, ..., None], axis=0)[0]


@dataclass
class TwoDSceneSummaryRep:
    image_path: str | None
    object_names: list[str]

    @classmethod
    def from_world(cls, world, image_path=None):
        return cls(image_path, [body.id for body in world.bodies])

    def to_llm_text(self):
        return json.dumps(
            {"type": "2d_rgb_observation", "image_attached": bool(self.image_path), "objects": self.object_names},
            separators=(",", ":"),
        )

    def byte_size(self):
        return len(self.to_llm_text().encode())

    def estimated_tokens(self):
        return max(1, round(len(self.to_llm_text()) / 4))

    def primitive_count(self):
        return len(self.object_names)
