"""Blender mesh and script bridge for Nuxel superquadrics."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..primitives import Nuxel, local_to_world
from ..world import NuxelWorld


def _signed_power(value, exponent):
    return np.sign(value) * np.abs(value) ** exponent


def superquadric_mesh_arrays(
    nuxel: Nuxel,
    u_res: int = 24,
    v_res: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed, pole-welded, outward-winding manifold superquadric mesh in world coordinates."""
    u_res = max(4, int(u_res))
    v_res = max(4, int(v_res))
    u = np.linspace(-np.pi, np.pi, u_res, endpoint=False)
    v_rings = np.linspace(-np.pi / 2.0, np.pi / 2.0, v_res + 1)[1:-1]
    n_rings = len(v_rings)
    e1, e2 = np.asarray(nuxel.eps, dtype=float)

    south_pole = np.array([[0.0, 0.0, -float(nuxel.size[2])]], dtype=float)
    north_pole = np.array([[0.0, 0.0, float(nuxel.size[2])]], dtype=float)
    vv, uu = np.meshgrid(v_rings, u, indexing="ij")  # shape: (n_rings, u_res)
    ring_verts = np.column_stack((
        nuxel.size[0] * _signed_power(np.cos(vv).ravel(), e1) * _signed_power(np.cos(uu).ravel(), e2),
        nuxel.size[1] * _signed_power(np.cos(vv).ravel(), e1) * _signed_power(np.sin(uu).ravel(), e2),
        nuxel.size[2] * _signed_power(np.sin(vv).ravel(), e1),
    ))
    vertices_local = np.vstack((south_pole, ring_verts, north_pole))
    if nuxel.is_deformed():
        vertices_local = nuxel.deform_forward_local(vertices_local)
    vertices = local_to_world(vertices_local, nuxel.pos, nuxel.quat)

    south_idx = 0
    north_idx = 1 + n_rings * u_res

    def _ring_vid(ring_idx: int, u_idx: int) -> int:
        return 1 + ring_idx * u_res + (u_idx % u_res)

    faces = []
    # South cap (outward CCW normal)
    for i in range(u_res):
        ni = (i + 1) % u_res
        faces.append((south_idx, _ring_vid(0, ni), _ring_vid(0, i)))
    # Interior quad strips
    for r in range(n_rings - 1):
        for i in range(u_res):
            ni = (i + 1) % u_res
            a = _ring_vid(r, i)
            b = _ring_vid(r, ni)
            c = _ring_vid(r + 1, ni)
            d = _ring_vid(r + 1, i)
            faces.append((a, b, d))
            faces.append((b, c, d))
    # North cap (outward CCW normal)
    top_r = n_rings - 1
    for i in range(u_res):
        ni = (i + 1) % u_res
        faces.append((_ring_vid(top_r, i), _ring_vid(top_r, ni), north_idx))
    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int32)


def _material_color(regime):
    return {"fixed": (0.28, 0.32, 0.38, 1.0), "rigid": (0.16, 0.35, 0.55, 1.0),
            "elastoplastic": (0.80, 0.28, 0.20, 1.0), "articulated": (0.85, 0.55, 0.10, 1.0),
            "fluid": (0.10, 0.70, 0.85, 0.55)}.get(regime, (0.5, 0.5, 0.5, 1.0))


def compile_to_blender_script(
    world: NuxelWorld,
    output_png: str | None = None,
    output_blend: str | None = None,
    samples: int = 16,
    resolution: tuple[int, int] = (512, 384),
) -> str:
    """Generate a standalone Blender 5 script containing baked mesh arrays."""
    mesh_blocks = []
    for body in world.bodies:
        for nuxel in body.nuxels:
            vertices, faces = superquadric_mesh_arrays(nuxel)
            mesh_blocks.append((body.id, nuxel.pid, body.regime, nuxel.sign, vertices.tolist(), faces.tolist()))
    all_pts = [np.asarray(p.pos, dtype=float) for b in world.bodies for p in b.nuxels]
    if all_pts:
        centroid = np.mean(all_pts, axis=0)
        radius = max(
            float(np.linalg.norm(np.asarray(p.pos, dtype=float) - centroid) + p.bounding_radius())
            for b in world.bodies
            for p in b.nuxels
        )
    else:
        centroid, radius = np.zeros(3), 1.0
    cam_dist = max(radius * 2.2, 0.9)
    lines = ["import bpy, mathutils", "", "bpy.ops.wm.read_factory_settings(use_empty=True)",
             "materials = {}", ""]
    lines += [
        "def make_material(name, color):",
        "    material = bpy.data.materials.new(name)",
        "    material.diffuse_color = color",
        "    bsdf = material.node_tree.nodes.get('Principled BSDF') if material.node_tree else None",
        "    if bsdf is None:",
        "        material.use_nodes = True",
        "        bsdf = material.node_tree.nodes.get('Principled BSDF')",
        "    bsdf.inputs['Base Color'].default_value = color",
        "    bsdf.inputs['Roughness'].default_value = 0.38",
        "    if color[3] < 1.0:",
        "        bsdf.inputs['Alpha'].default_value = color[3]",
        "        material.surface_render_method = 'DITHERED'",
        "    return material",
        "",
        "solid_by_body = {}",
        "cavity_by_body = {}",
        "",
    ]
    for regime in {item[2] for item in mesh_blocks}:
        lines.append(f"materials[{regime!r}] = make_material({regime!r}, {_material_color(regime)!r})")
    for body_id, pid, regime, sign, vertices, faces in mesh_blocks:
        name = f"{body_id}_{pid}"
        bucket = "cavity_by_body" if sign < 0 else "solid_by_body"
        lines += [f"verts = {vertices!r}", f"faces = {faces!r}",
                  f"mesh = bpy.data.meshes.new({name!r})", "mesh.from_pydata(verts, [], faces)",
                  "mesh.update()", f"obj = bpy.data.objects.new({name!r}, mesh)",
                  "bpy.context.collection.objects.link(obj)",
                  "for polygon in mesh.polygons:", "    polygon.use_smooth = True",
                  f"obj.data.materials.append(materials[{regime!r}])",
                  f"{bucket}.setdefault({body_id!r}, []).append(obj)", ""]
    lines += [
        "for body_id, cutters in cavity_by_body.items():",
        "    for cut_obj in cutters:",
        "        for target_obj in solid_by_body.get(body_id, []):",
        "            bpy.context.view_layer.objects.active = target_obj",
        "            mod = target_obj.modifiers.new(name=f'csg_{cut_obj.name}', type='BOOLEAN')",
        "            mod.operation = 'DIFFERENCE'",
        "            mod.solver = 'EXACT'",
        "            mod.object = cut_obj",
        "            bpy.ops.object.modifier_apply(modifier=mod.name)",
        "        bpy.data.objects.remove(cut_obj, do_unlink=True)",
        "",
    ]
    lines += [
        f"centroid = mathutils.Vector({_fmt(centroid)})",
        f"cam_dist = {cam_dist:.9g}",
        "bpy.ops.object.light_add(type='SUN', location=centroid + mathutils.Vector((2.0, -3.0, 4.0)))",
        "bpy.context.object.data.energy = 3.0",
        "bpy.ops.object.camera_add(location=centroid + mathutils.Vector((cam_dist, -cam_dist, 0.7 * cam_dist)))",
        "camera = bpy.context.object",
        "camera.rotation_euler = (centroid - camera.location).to_track_quat('-Z', 'Y').to_euler()",
        "bpy.context.scene.camera = camera",
        "scene = bpy.context.scene",
        "scene.render.engine = 'CYCLES'",
        "scene.cycles.device = 'CPU'",
        f"scene.cycles.samples = {int(samples)}",
        f"scene.render.resolution_x = {int(resolution[0])}",
        f"scene.render.resolution_y = {int(resolution[1])}",
        "scene.render.resolution_percentage = 100",
    ]
    if output_blend:
        lines.append(f"bpy.ops.wm.save_as_mainfile(filepath={str(output_blend)!r})")
    if output_png:
        lines += [f"scene.render.filepath = {str(output_png)!r}", "bpy.ops.render.render(write_still=True)"]
    return "\n".join(lines) + "\n"


def _fmt(values):
    return tuple(float(v) for v in np.asarray(values).reshape(-1))


def render_with_bpy(
    world: NuxelWorld,
    output_png: str,
    output_blend: str | None = None,
    samples: int = 16,
    resolution: tuple[int, int] = (512, 384),
) -> dict:
    """Build and render meshes in an active Blender Python process."""
    try:
        import bpy
        import mathutils
    except ImportError as exc:
        raise ImportError("Blender rendering requires the optional 'bpy' package") from exc
    from PIL import Image

    start = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials = {}
    for body in world.bodies:
        if body.regime in materials:
            continue
        material = bpy.data.materials.new(f"nuxel_{body.regime}")
        material.diffuse_color = _material_color(body.regime)
        bsdf = material.node_tree.nodes.get("Principled BSDF") if material.node_tree else None
        if bsdf is None:
            material.use_nodes = True
            bsdf = material.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = _material_color(body.regime)
        bsdf.inputs["Roughness"].default_value = 0.38
        if body.regime == "fluid":
            bsdf.inputs["Alpha"].default_value = 0.55
            material.surface_render_method = "DITHERED"
        materials[body.regime] = material
    mesh_count = 0
    all_solid_objs = []
    centers = []
    for body in world.bodies:
        solid_objs = []
        cavity_objs = []
        for nuxel in body.nuxels:
            vertices, faces = superquadric_mesh_arrays(nuxel)
            mesh = bpy.data.meshes.new(f"{body.id}_{nuxel.pid}")
            mesh.from_pydata(vertices.tolist(), [], faces.tolist())
            mesh.update()
            for polygon in mesh.polygons:
                polygon.use_smooth = True
            obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.collection.objects.link(obj)
            obj.data.materials.append(materials[body.regime])
            if nuxel.sign < 0:
                cavity_objs.append(obj)
            else:
                solid_objs.append(obj)
                all_solid_objs.append(obj)
                mesh_count += 1
                centers.append(np.asarray(nuxel.pos, dtype=float))
        # Apply real Blender EXACT Boolean Difference for subtractive CSG cavities (sign == -1)
        for cut_obj in cavity_objs:
            for target_obj in solid_objs:
                bpy.context.view_layer.objects.active = target_obj
                mod = target_obj.modifiers.new(name=f"csg_{cut_obj.name}", type="BOOLEAN")
                mod.operation = "DIFFERENCE"
                mod.solver = "EXACT"
                mod.object = cut_obj
                bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.data.objects.remove(cut_obj, do_unlink=True)
    # Count vertices AFTER CSG Boolean modifiers have been applied
    vertex_count = sum(len(obj.data.vertices) for obj in all_solid_objs)
    centroid = np.mean(centers, axis=0) if centers else np.zeros(3)
    radius = (
        max(
            float(np.linalg.norm(np.asarray(p.pos, dtype=float) - centroid) + p.bounding_radius())
            for b in world.bodies
            for p in b.nuxels
        )
        if centers
        else 1.0
    )
    cam_dist = max(radius * 2.2, 0.9)
    bpy.ops.object.light_add(type="SUN", location=centroid + np.array([2.0, -3.0, 4.0]))
    bpy.context.object.data.energy = 3.0
    bpy.ops.object.camera_add(location=centroid + np.array([cam_dist, -cam_dist, 0.7 * cam_dist]))
    camera = bpy.context.object
    camera.rotation_euler = (mathutils.Vector(centroid.tolist()) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.render.resolution_x, scene.render.resolution_y = map(int, resolution)
    scene.render.resolution_percentage = 100
    if output_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(output_blend))
    scene.render.filepath = str(output_png)
    bpy.ops.render.render(write_still=True)
    image = Image.open(output_png).convert("RGB")
    pixels = np.asarray(image)
    return {"output_png": output_png, "output_blend": output_blend,
            "mesh_count": mesh_count, "vertex_count": vertex_count,
            "render_time_s": time.perf_counter() - start, "image_shape": pixels.shape,
            "mean_intensity": float(pixels.mean())}
