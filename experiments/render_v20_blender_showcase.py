"""Render Figure 25: Real Blender 5.0.1 Cycles Studio Showcase of Nuxel v2.0 MuJoCo-Simulated Worlds.

Produces 3 real Cycles CPU renders stitched into a clean 3-panel showcase PNG:
  1. Tapered Hollow Ceramic Mug (D taper + EXACT CSG Boolean cavity + Barr-bent C-handle)
     with a marble dropped INSIDE the cavity via real MuJoCo 4.1.0 physics!
  2. 2-Hop Nested Articulated Hollow Chest (`chest_base -> chest_lid`) with offset back-edge
     hinge pivot (`JP`) swung open by real MuJoCo 4.1.0!
  3. X-Ray Cutaway of `eccentric_box` revealing the discovered internal metal ballast `P`
     shifting CoM +61 mm along +Y!
"""

from __future__ import annotations

import copy
from pathlib import Path

import bpy
import mathutils
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nuxel import (
    compile_to_mujoco_xml,
    demo_world,
    superquadric_mesh_arrays,
    sync_back_to_world,
)

OUT_DIR = Path("results_v20_interact")


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_pbr(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.28,
              metallic: float = 0.0, alpha: float = 1.0, coat: float = 0.2,
              emission_strength: float = 0.0):
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf is None:
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if alpha < 0.99:
        bsdf.inputs["Alpha"].default_value = alpha
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.06
        mat.surface_render_method = "BLENDED"
    return mat


def _setup_studio(centroid: np.ndarray, cam_offset: tuple[float, float, float],
                  samples: int = 48, res=(640, 480), lens: float = 52.0):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background") if world.node_tree else None
    if bg is None:
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.95, 0.96, 0.98, 1.0)
        bg.inputs[1].default_value = 0.85

    # Infinite clean white studio tabletop plane at z=0 so background edge never leaks!
    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.0, -0.0005))
    studio_floor = bpy.context.object
    studio_floor.data.materials.append(_make_pbr("StudioFloor", (0.91, 0.92, 0.94, 1.0), roughness=0.55, coat=0.0))

    # Studio 3-point + overhead cavity fill lighting
    lights = [
        ("Key", (0.55, -0.65, 0.95), 42.0, 0.55, (1.0, 0.98, 0.94)),
        ("Fill", (-0.65, -0.45, 0.70), 22.0, 0.75, (0.88, 0.94, 1.0)),
        ("TopFill", (0.05, -0.05, 0.85), 24.0, 0.45, (1.0, 1.0, 1.0)),
        ("Rim", (-0.25, 0.75, 0.65), 24.0, 0.50, (1.0, 1.0, 1.0)),
    ]
    c_vec = mathutils.Vector(centroid.tolist())
    for lname, loc, energy, sz, col in lights:
        ldata = bpy.data.lights.new(lname, type="AREA")
        ldata.energy = energy
        ldata.size = sz
        ldata.color = col
        lobj = bpy.data.objects.new(lname, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = c_vec + mathutils.Vector(loc)
        lobj.rotation_euler = (c_vec - lobj.location).to_track_quat("-Z", "Y").to_euler()

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = float(lens)
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = c_vec + mathutils.Vector(cam_offset)
    cam_obj.rotation_euler = (c_vec - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj


def _build_world_meshes(world, mat_map: dict[str, Any], u_res: int = 56, v_res: int = 36, skip_table: bool = True) -> None:
    for body in world.bodies:
        if skip_table and body.regime == "fixed":
            continue
        solid_objs = []
        cav_objs = []
        for p in body.nuxels:
            verts, faces = superquadric_mesh_arrays(p, u_res=u_res, v_res=v_res)
            mesh = bpy.data.meshes.new(f"{body.id}_{p.pid}")
            mesh.from_pydata(verts.tolist(), [], faces.tolist())
            mesh.update()
            for poly in mesh.polygons:
                poly.use_smooth = True
            obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.collection.objects.link(obj)
            key = f"{body.id}.{p.pid}"
            mat = mat_map.get(key) or mat_map.get(body.id) or mat_map["default"]
            obj.data.materials.append(mat)
            if p.sign < 0:
                cav_objs.append(obj)
            else:
                solid_objs.append(obj)
        # Apply Blender EXACT Boolean difference for true open hollow cavities
        for cut in cav_objs:
            for tgt in solid_objs:
                if tgt.name.endswith("_p0"):
                    bpy.context.view_layer.objects.active = tgt
                    mod = tgt.modifiers.new(name=f"csg_{cut.name}", type="BOOLEAN")
                    mod.operation = "DIFFERENCE"
                    mod.solver = "EXACT"
                    mod.object = cut
                    bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.data.objects.remove(cut, do_unlink=True)


def _make_xray_shell_mat(name: str, rgba: tuple[float, float, float, float]):
    """Clean Cycles Fresnel X-ray acrylic shader: crisp tinted silhouette edges + crystal-clear interior."""
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    glossy = nt.nodes.new("ShaderNodeBsdfPrincipled")
    glossy.inputs["Base Color"].default_value = rgba
    glossy.inputs["Roughness"].default_value = 0.08
    if "Coat Weight" in glossy.inputs:
        glossy.inputs["Coat Weight"].default_value = 0.6

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.50
    math_pow = nt.nodes.new("ShaderNodeMath")
    math_pow.operation = "POWER"
    math_pow.inputs[1].default_value = 2.6
    math_mul = nt.nodes.new("ShaderNodeMath")
    math_mul.operation = "MULTIPLY"
    math_mul.inputs[1].default_value = 0.72
    math_add = nt.nodes.new("ShaderNodeMath")
    math_add.operation = "ADD"
    math_add.inputs[1].default_value = 0.03

    nt.links.new(lw.outputs["Facing"], math_pow.inputs[0])
    nt.links.new(math_pow.outputs["Value"], math_mul.inputs[0])
    nt.links.new(math_mul.outputs["Value"], math_add.inputs[0])
    nt.links.new(math_add.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _render_panel_taper_mug(out_png: Path) -> None:
    # Step 1: Run REAL MuJoCo 4.1.0 dropping a 38 mm glossy orange marble INSIDE the open tapered hollow mug!
    w = demo_world("taper_mug")
    # Classic wide coffee-mug proportions (r_out=44mm, h=86mm) + clean Boolean top clearance (+6mm) so rim is crisp
    # and the real MuJoCo-settled marble inside the cavity is unmistakably visible from an oblique 58 deg view!
    p_out, p_cav, p_hdl = w.get_body("taper_mug").nuxels
    p_out.pos = np.array([0.0, 0.0, 0.044])
    p_out.size = np.array([0.044, 0.044, 0.043])
    p_cav.pos = np.array([0.0, 0.0, 0.055])
    p_cav.size = np.array([0.036, 0.036, 0.038])  # extends 6mm cleanly above rim for zero-jaggy Boolean cut
    p_hdl.pos = np.array([0.059, 0.0, 0.044])
    p_hdl.size = np.array([0.006, 0.007, 0.038])
    p_hdl.bend = np.array([-25.0, 0.0])
    marb_n = w.get_body("marble").nuxels[0]
    marb_n.pos = np.array([0.0, 0.0, 0.118])
    marb_n.size = np.array([0.020, 0.020, 0.020])  # 40 mm bright orange ball fits cleanly inside 72 mm inner diameter!

    xml = compile_to_mujoco_xml(w, timestep=0.002, hollow_collision="walls")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(420):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    poses = {
        b.id: {"pos": d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.id)].tolist(),
               "quat": d.xquat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.id)].tolist()}
        for b in w.bodies if b.regime != "fixed"
    }
    w_sim = sync_back_to_world(w, poses)
    marb_p = w_sim.get_body("marble").nuxels[0].pos
    print(f"Panel 1 real MuJoCo settled marble pos = {np.round(marb_p, 4).tolist()}")

    _clear_scene()
    mats = {
        "taper_mug": _make_pbr("CeramicMug", (0.10, 0.42, 0.50, 1.0), roughness=0.16, coat=0.65),
        "marble": _make_pbr("VividOrangeMarble", (0.72, 0.12, 0.004, 1.0), roughness=0.10, metallic=0.0, coat=0.95, emission_strength=0.04),
        "default": _make_pbr("Def", (0.6, 0.6, 0.6, 1.0)),
    }
    _build_world_meshes(w_sim, mats, u_res=64, v_res=40)
    # 60 deg elevation looks cleanly down into the mug cavity showing BOTH the orange marble inside AND the tapered silhouette + C-handle!
    _setup_studio(np.array([0.014, 0.0, 0.044]), (0.120, -0.155, 0.285), samples=48, lens=54.0)
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def _render_panel_hinged_chest(out_png: Path) -> None:
    # Step 1: Run REAL MuJoCo 4.1.0 opening the 2-hop nested hinged lid cleanly around its back-edge pivot!
    w = demo_world("hinged_chest")
    xml = compile_to_mujoco_xml(w, timestep=0.002, hollow_collision="walls")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    lid_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest_lid")
    for _ in range(165):
        d.qfrc_applied[:] = 0.0
        cp = d.xpos[lid_bid] + d.xmat[lid_bid].reshape(3, 3) @ np.array([0.065, 0.0, 0.0])
        mujoco.mj_applyFT(m, d, np.array([0.0, 0.0, 3.8]), np.zeros(3), cp, lid_bid, d.qfrc_applied)
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    poses = {
        b.id: {"pos": d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.id)].tolist(),
               "quat": d.xquat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.id)].tolist()}
        for b in w.bodies if b.regime != "fixed"
    }
    w_sim = sync_back_to_world(w, poses)

    _clear_scene()
    mats = {
        "chest_base": _make_pbr("OakBase", (0.58, 0.36, 0.18, 1.0), roughness=0.36, coat=0.25),
        "chest_lid": _make_pbr("BrassLid", (0.82, 0.56, 0.16, 1.0), roughness=0.24, metallic=0.25, coat=0.45),
        "default": _make_pbr("Def", (0.6, 0.6, 0.6, 1.0)),
    }
    _build_world_meshes(w_sim, mats)
    # Visualize exact offset hinge pivot line (-0.075, y, 0.083) shifted with chest_base
    base_shift = np.asarray(poses["chest_base"]["pos"]) - np.asarray([0.0, 0.0, 0.041])
    bpy.ops.mesh.primitive_cylinder_add(radius=0.0045, depth=0.136, location=(-0.075 + base_shift[0], base_shift[1], 0.083), rotation=(np.pi / 2, 0.0, 0.0))
    pin = bpy.context.object
    pin.data.materials.append(_make_pbr("HingePin", (0.90, 0.12, 0.10, 1.0), roughness=0.22, metallic=0.35, emission_strength=0.12))
    # Pull camera back ~30% and raise target so 100% of open lid & base sit cleanly inside frame with generous margins!
    _setup_studio(np.array([base_shift[0] - 0.015, base_shift[1], 0.095]), (0.37, -0.45, 0.33), samples=48, lens=46.0)
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def _render_panel_eccentric_xray(out_png: Path) -> None:
    w = demo_world("eccentric_box")
    _clear_scene()
    mats = {
        "eccentric_box.p0": _make_xray_shell_mat("FresnelXrayShell", (0.008, 0.08, 0.52, 1.0)),
        "eccentric_box.p1": _make_pbr("DeepCrimsonBallast", (0.45, 0.004, 0.004, 1.0), roughness=0.28, metallic=0.0, coat=0.15),
        "default": _make_pbr("Def", (0.6, 0.6, 0.6, 1.0)),
    }
    _build_world_meshes(w, mats)
    # Disable shadows on the transparent outer shell so interior ballast & CoM markers render rich & vivid!
    shell_obj = bpy.data.objects.get("eccentric_box_p0")
    if shell_obj is not None:
        shell_obj.visible_shadow = False

    # Place clean elevated CAD-style shift indicator right above the top face (z=0.090 m) with vertical stems
    # dropping cleanly to exact geom_center (0, 0, 0.036) and shifted CoM (0, +0.062, 0.036) -> ZERO cube clipping!
    geom_c = w.get_body("eccentric_box").geom_center_world()
    com = w.get_body("eccentric_box").com_world()
    z_top_ind = 0.092
    gc_top = np.array([geom_c[0], geom_c[1], z_top_ind])
    com_top = np.array([com[0], com[1], z_top_ind])

    slate_mat = _make_pbr("GeomCenter", (0.14, 0.18, 0.26, 1.0), roughness=0.25)
    green_mat = _make_pbr("VividCoM", (0.005, 0.48, 0.03, 1.0), roughness=0.18, emission_strength=0.45)

    # Vertical stem from geom_center up to callout bar + slate reference dot
    bpy.ops.mesh.primitive_cylinder_add(radius=0.0022, depth=z_top_ind - geom_c[2], location=(geom_c[0], geom_c[1], 0.5 * (geom_c[2] + z_top_ind)))
    bpy.context.object.data.materials.append(slate_mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0085, location=gc_top.tolist())
    bpy.context.object.data.materials.append(slate_mat)

    # Vertical stem from shifted CoM up to vivid emerald CoM sphere (zero intersection with ballast!)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.0026, depth=z_top_ind - com[2], location=(com[0], com[1], 0.5 * (com[2] + z_top_ind)))
    bpy.context.object.data.materials.append(green_mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0135, location=com_top.tolist())
    bpy.context.object.data.materials.append(green_mat)

    # Horizontal vivid emerald shift bar connecting geometric center -> shifted CoM (+62 mm)
    mid = 0.5 * (gc_top + com_top)
    span = float(np.linalg.norm(com_top - gc_top))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.0040, depth=span, location=mid.tolist(), rotation=(np.pi / 2, 0.0, 0.0))
    bpy.context.object.data.materials.append(green_mat)

    # Center framing squarely on full 22 cm box + elevated CoM shift callout with generous margins!
    _setup_studio(np.array([0.0, 0.008, 0.052]), (0.38, -0.19, 0.25), samples=48, lens=46.0)
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1 = OUT_DIR / "_panel_v20_mug.png"
    p2 = OUT_DIR / "_panel_v20_chest.png"
    p3 = OUT_DIR / "_panel_v20_eccentric.png"
    _render_panel_taper_mug(p1)
    _render_panel_hinged_chest(p2)
    _render_panel_eccentric_xray(p3)

    imgs = [Image.open(p).convert("RGB") for p in (p1, p2, p3)]
    w_i, h_i = imgs[0].size
    pad = 18
    header_h = 74
    cap_h = 56
    canvas = Image.new("RGB", (3 * w_i + 4 * pad, header_h + h_i + cap_h + pad), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        font_cap = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        font_cap2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font_title = font_sub = font_cap = font_cap2 = ImageFont.load_default()

    draw.text((pad, 14), "Nuxel v2.0 — Real Blender 5.0.1 Cycles + Linux MuJoCo 4.1.0 Physical Showcase", fill=(15, 23, 42), font=font_title)
    draw.text((pad, 46), "Barr Taper/Bend (D) · True 9-Geom Hollow Containment · 2-Hop Nested Hinges (JP) · X-Ray Hidden Ballast (ΔCoM)", fill=(71, 85, 105), font=font_sub)

    captions = [
        ("1. Tapered Hollow Mug + Bent Handle (3 Nuxels)", "Real MuJoCo 4.1.0 marble drop caught inside open cavity"),
        ("2. 2-Hop Nested Hinged Chest (JP Offset Pivot)", "Back-edge pivot (red pin) swung open in real MuJoCo"),
        ("3. Eccentric Box X-Ray (Discovered ΔCoM Ballast)", "Red internal ballast P shifts CoM (green dot) +62 mm"),
    ]
    for idx, (im, (c1, c2)) in enumerate(zip(imgs, captions)):
        x0 = pad + idx * (w_i + pad)
        y0 = header_h
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + w_i - 1, y0 + h_i - 1], outline=(203, 213, 225), width=2)
        draw.text((x0 + 6, y0 + h_i + 8), c1, fill=(15, 23, 42), font=font_cap)
        draw.text((x0 + 6, y0 + h_i + 31), c2, fill=(71, 85, 105), font=font_cap2)

    out_final = OUT_DIR / "fig25_nuxel_v20_blender_showcase.png"
    canvas.save(out_final)
    print(f"Saved -> {out_final} ({canvas.size})")


if __name__ == "__main__":
    main()
