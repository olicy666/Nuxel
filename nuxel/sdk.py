"""High-level ergonomic Python SDK for Nuxel v1.0.

Quickstart:
    import nuxel
    world = nuxel.demo_world("stack")
    tokens = nuxel.format(world)                      # canonical full_decimal_anchored tokens
    edited = world.edit("fragile_cup", friction=0.05) # chainable physics editing
    res = edited.simulate(duration_s=0.5)             # direct MuJoCo rollout
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Union

import numpy as np

from .bridges.blender_bridge import compile_to_blender_script
from .bridges.mesh_bridge import export_to_mesh, from_mesh
from .bridges.mujoco_bridge import MuJoCoVerifier, compile_to_mujoco_xml
from .bridges.urdf_bridge import compile_to_urdf, load_from_urdf
from .canonical import canonicalize_world
from .factory import make_hollow_vessel
from .field import PhysicsField
from .interact import (
    epistemic_frontier,
    execute_probe_in_mujoco,
    ingest_interaction,
    plan_safe_probe,
)
from .interactions import JointEdge
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from .tokenizer import decode_world_codec, encode_world_codec
from .world import NuxelWorld

DEMO_SCENES = ("stack", "drawer", "hollow_cup", "lunar_desk", "taper_mug", "eccentric_box", "hinged_chest")


def parse(text: str, codec: str = "auto", strict: bool = True) -> NuxelWorld:
    """Parse any Nuxel representation (FullDecimal, Anchored, Opaque10, CompactJSON, YAML/JSON NuxIR)."""
    s = text.strip()
    if codec != "auto":
        if codec in ("yaml", "nuxir_yaml", "nuxir_json"):
            return NuxelWorld.from_nuxir(s, fmt="json" if codec == "nuxir_json" else "yaml")
        return decode_world_codec(s, codec=codec, strict=strict)

    if "<W>" in s and "</W>" in s:
        # Auto-distinguish decimal codecs from opaque integer-bin codecs by inspecting F and P lines
        f_line = next((ln.strip() for ln in s.splitlines() if ln.strip().startswith("F ")), "")
        p_lines = [ln.strip() for ln in s.splitlines() if ln.strip().startswith("P ")]
        f_cols = f_line.split()[1:]
        is_decimal = any(("." in c or c.startswith("-")) for c in f_cols) or any(
            any("." in tok or tok.startswith("-") for tok in pl.split()[3:]) for pl in p_lines[:2]
        )
        if is_decimal:
            return decode_world_codec(s, codec="full_decimal_anchored", strict=strict)
        raise ValueError(
            "Ambiguous opaque integer-bin <W>...</W> stream (cannot auto-distinguish 8-bit vs 10-bit bins); "
            "pass explicit codec='opaque_8bit' or codec='opaque_10bit'."
        )
    if s.startswith("{"):
        try:
            return decode_world_codec(s, codec="compact_json", strict=strict)
        except Exception:
            return NuxelWorld.from_nuxir(s, fmt="json")
    return NuxelWorld.from_nuxir(s, fmt="yaml")


def format_world(
    world: NuxelWorld,
    codec: str = "full_decimal_anchored",
    canonicalize: bool = True,
) -> str:
    """Encode a `NuxelWorld` to canonical Nuxel tokens (default v1.0 `full_decimal_anchored`)."""
    if codec in ("yaml", "nuxir_yaml"):
        w = canonicalize_world(world) if canonicalize else world
        return w.to_nuxir("yaml")
    if codec == "nuxir_json":
        w = canonicalize_world(world) if canonicalize else world
        return w.to_nuxir("json")
    return encode_world_codec(world, codec=codec, canonicalize=canonicalize)


def demo_world(name: str = "stack") -> NuxelWorld:
    """Return one of 4 curated showcase physical worlds ready for instant editing, export, and MuJoCo simulation."""
    if name not in DEMO_SCENES:
        raise ValueError(f"Unknown demo scene {name!r}; expected one of {DEMO_SCENES}")

    def _mat(m: float, mu: float, k: float, yf: float, rel_m: float = 0.1) -> MaterialBelief:
        return MaterialBelief(
            mass_kg=GaussianParam(m, round(rel_m * m, 9)),
            friction=GaussianParam(mu, round(0.08 * mu, 9)),
            stiffness_npm=GaussianParam(k, round(0.08 * k, 9)),
            damping_ratio=GaussianParam(0.6, 0.05),
            yield_force_n=GaussianParam(yf, round(0.08 * yf, 9)),
        )

    table = NuxelBody(
        "table",
        "fixed",
        [Nuxel("p0", [0.0, 0.0, -0.05], [1, 0, 0, 0], [0.65, 0.55, 0.05], [0.12, 0.12], belief=_mat(50.0, 0.5, 12000.0, 800.0, 0.0))],
    )

    if name == "stack":
        base = NuxelBody(
            "base_block",
            "rigid",
            [Nuxel("p0", [0.06, 0.0, 0.041], [1, 0, 0, 0], [0.048, 0.040, 0.040], [0.16, 0.16], belief=_mat(0.70, 0.55, 45000.0, 95.0))],
        )
        cup = make_hollow_vessel("fragile_cup", "elastoplastic", (0.06, 0.0), 0.035, 0.042, 0.008, _mat(0.20, 0.48, 18000.0, 9.5))
        dz = 0.124 - float(cup.nuxels[0].pos[2])
        for p in cup.nuxels:
            p.pos = np.asarray(p.pos, dtype=float) + np.array([0.0, 0.0, dz])
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[table, base, cup])

    if name == "drawer":
        drawer = NuxelBody(
            "drawer",
            "articulated",
            [
                Nuxel("p0", [0.0, 0.0, 0.055], [1, 0, 0, 0], [0.080, 0.070, 0.040], [0.14, 0.14], belief=_mat(1.15, 0.48, 50000.0, 85.0)),
                Nuxel("p1", [0.0, 0.0, 0.117], [1, 0, 0, 0], [0.016, 0.036, 0.024], [0.16, 0.16], belief=_mat(0.12, 0.65, 50000.0, 85.0), level=1, parent_pid="p0"),
            ],
        )
        joint = JointEdge(
            eid="j_drawer",
            pair=("table.p0", "drawer.p0"),
            joint_type="prismatic",
            axis=np.array([1.0, 0.0, 0.0]),
            anchor=np.zeros(3),
            limits=(0.0, 0.22),
            damping_belief=GaussianParam(1.4, 0.15),
            static_friction_belief=GaussianParam(1.6, 0.15),
        )
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[table, drawer], interactions=[joint])

    if name == "hollow_cup":
        cup = make_hollow_vessel("fragile_cup", "elastoplastic", (0.04, -0.09), 0.038, 0.052, 0.008, _mat(0.20, 0.45, 16000.0, 8.5))
        heavy = NuxelBody(
            "heavy_cylinder",
            "rigid",
            [Nuxel("p0", [0.04, 0.09, 0.053], [1, 0, 0, 0], [0.038, 0.038, 0.052], [0.18, 1.00], belief=_mat(1.50, 0.28, 80000.0, 140.0))],
        )
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[table, cup, heavy])

    if name == "taper_mug":
        # v2.0 showcase: tapered hollow ceramic mug + Barr-bent C-shaped handle + drop-in marble!
        mug_mat = _mat(0.28, 0.45, 22000.0, 45.0)
        mug_outer = Nuxel(
            "p0", [0.0, 0.0, 0.056], [1, 0, 0, 0], [0.038, 0.038, 0.055], [0.16, 1.00],
            belief=mug_mat, sign=1, level=0, taper=[0.18, 0.18],
        )
        mug_cav = Nuxel(
            "p1", [0.0, 0.0, 0.063], [1, 0, 0, 0], [0.030, 0.030, 0.049], [0.16, 1.00],
            belief=MaterialBelief(mass_kg=GaussianParam(0.0, 0.0)), sign=-1, level=1, parent_pid="p0",
            taper=[0.18, 0.18],
        )
        mug_handle = Nuxel(
            "p2", [0.058, 0.0, 0.056], [1, 0, 0, 0], [0.006, 0.007, 0.044], [0.25, 1.00],
            belief=_mat(0.05, 0.50, 30000.0, 45.0), sign=1, level=1, parent_pid="p0",
            bend=[-22.0, 0.0],
        )
        mug = NuxelBody("taper_mug", "rigid", [mug_outer, mug_cav, mug_handle])
        marble_mat = _mat(0.03, 0.35, 35000.0, 120.0)
        marble_mat.restitution = GaussianParam(0.55, 0.05)
        marble = NuxelBody(
            "marble", "rigid",
            [Nuxel("p0", [0.0, 0.0, 0.128], [1, 0, 0, 0], [0.014, 0.014, 0.014], [1.0, 1.0], belief=marble_mat)],
        )
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[table, mug, marble])

    if name == "eccentric_box":
        # v2.0 showcase: elongated container with hidden heavy ballast shifting CoM +60 mm along +Y
        shell = Nuxel(
            "p0", [0.0, 0.0, 0.036], [1, 0, 0, 0], [0.042, 0.110, 0.035], [0.14, 0.14],
            belief=_mat(0.25, 0.42, 45000.0, 90.0), sign=1, level=0,
        )
        ballast = Nuxel(
            "p1", [0.0, 0.078, 0.036], [1, 0, 0, 0], [0.024, 0.024, 0.025], [0.14, 0.14],
            belief=_mat(0.95, 0.42, 80000.0, 180.0), sign=1, level=1, parent_pid="p0",
        )
        box = NuxelBody("eccentric_box", "rigid", [shell, ballast])
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[table, box])

    if name == "hinged_chest":
        # v2.0 showcase: 2-hop articulated nested chain (movable hollow chest + back-edge offset-pivot hinged lid)
        chest_outer = Nuxel(
            "p0", [0.0, 0.0, 0.041], [1, 0, 0, 0], [0.075, 0.065, 0.040], [0.14, 0.14],
            belief=_mat(1.20, 0.55, 60000.0, 120.0), sign=1, level=0,
        )
        chest_cav = Nuxel(
            "p1", [0.0, 0.0, 0.047], [1, 0, 0, 0], [0.063, 0.053, 0.036], [0.14, 0.14],
            belief=MaterialBelief(mass_kg=GaussianParam(0.0, 0.0)), sign=-1, level=1, parent_pid="p0",
        )
        chest = NuxelBody("chest_base", "rigid", [chest_outer, chest_cav])
        lid = NuxelBody(
            "chest_lid", "articulated",
            [Nuxel("p0", [0.0, 0.0, 0.091], [1, 0, 0, 0], [0.075, 0.065, 0.008], [0.14, 0.14],
                   belief=_mat(0.28, 0.48, 50000.0, 80.0))],
        )
        hinge = JointEdge(
            eid="j_lid",
            pair=("chest_base.p0", "chest_lid.p0"),
            joint_type="revolute",
            axis=np.array([0.0, -1.0, 0.0]),
            anchor=np.array([-0.075, 0.0, 0.083]),
            limits=(0.0, 1.85),
            damping_belief=GaussianParam(0.06, 0.01),
            static_friction_belief=GaussianParam(0.05, 0.01),
        )
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[table, chest, lid], interactions=[hinge])

    # lunar_desk
    cargo = NuxelBody(
        "lunar_cargo",
        "elastoplastic",
        [Nuxel("p0", [0.05, -0.06, 0.041], [1, 0, 0, 0], [0.044, 0.036, 0.040], [0.16, 0.16], belief=_mat(0.42, 0.45, 40000.0, 7.8))],
    )
    sample = make_hollow_vessel("sample_vessel", "rigid", (0.08, 0.12), 0.036, 0.046, 0.009, _mat(0.24, 0.42, 32000.0, 18.0))
    return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -1.62)), bodies=[table, cargo, sample])


def edit_world(
    world: NuxelWorld,
    body_id: str | None = None,
    *,
    mass: float | None = None,
    friction: float | None = None,
    stiffness: float | None = None,
    yield_force: float | None = None,
    pos: list[float] | tuple[float, float, float] | None = None,
    regime: str | None = None,
    gravity: tuple[float, float, float] | float | None = None,
) -> NuxelWorld:
    """Return a clean edited copy of `world` (chainable physics & geometry editing)."""
    out = copy.deepcopy(world)
    if gravity is not None:
        if isinstance(gravity, (int, float)):
            g_val = -abs(float(gravity)) if float(gravity) > 0 else float(gravity)
            out.field.gravity_mps2 = (0.0, 0.0, g_val)
        else:
            out.field.gravity_mps2 = tuple(float(v) for v in gravity)
    if body_id is not None:
        body = out.get_body(body_id)
        if regime is not None:
            body.regime = str(regime)
        solids = [p for p in body.nuxels if p.sign >= 0]
        if pos is not None and solids:
            delta = np.asarray(pos, dtype=float) - np.asarray(solids[0].pos, dtype=float)
            for p in body.nuxels:
                p.pos = np.asarray(p.pos, dtype=float) + delta
        if mass is not None and solids:
            # Scale per-nuxel masses proportionally to preserve exact heterogeneous CoM!
            old_total = sum(max(float(p.belief.mass_kg.mean), 0.0) for p in solids)
            if old_total > 1e-9:
                ratio = float(mass) / old_total
                for p in solids:
                    m_new = float(p.belief.mass_kg.mean) * ratio
                    rel = p.belief.mass_kg.relative_uncertainty()
                    p.belief.mass_kg = GaussianParam(m_new, m_new * rel)
            else:
                per_m = float(mass) / len(solids)
                for p in solids:
                    rel = p.belief.mass_kg.relative_uncertainty()
                    p.belief.mass_kg = GaussianParam(per_m, per_m * rel)
        for p in body.nuxels:
            if friction is not None:
                rel = p.belief.friction.relative_uncertainty()
                p.belief.friction = GaussianParam(float(friction), float(friction) * rel)
            if stiffness is not None:
                rel = p.belief.stiffness_npm.relative_uncertainty()
                p.belief.stiffness_npm = GaussianParam(float(stiffness), float(stiffness) * rel)
            if yield_force is not None:
                rel = p.belief.yield_force_n.relative_uncertainty()
                p.belief.yield_force_n = GaussianParam(float(yield_force), float(yield_force) * rel)
    return out


def simulate_world(
    world: NuxelWorld,
    duration_s: float = 0.6,
    applied_forces: dict[str, np.ndarray] | None = None,
    timestep: float = 0.002,
    video_path: Union[str, Path, None] = None,
    width: int = 640,
    height: int = 480,
    fps: int = 24,
) -> dict[str, Any]:
    """Run a real MuJoCo rollout on `world`, optionally saving an MP4/GIF video."""
    verifier = MuJoCoVerifier()
    if video_path is None:
        return verifier.verify_rollout(world, applied_forces=applied_forces, duration_s=duration_s, timestep=timestep)

    import mujoco
    from PIL import Image

    xml = compile_to_mujoco_xml(world, timestep=timestep, include_floor=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)}
    forces = applied_forces or {}
    renderer = mujoco.Renderer(model, height=height, width=width)
    n_steps = max(1, int(round(duration_s / timestep)))
    capture_every = max(1, int(round((1.0 / fps) / timestep)))
    frames: list[np.ndarray] = []

    for step in range(n_steps):
        for bid, vec in forces.items():
            if bid in names:
                v = np.asarray(vec, dtype=float).reshape(-1)
                data.xfrc_applied[names[bid], :min(6, v.size)] = v[:6]
        mujoco.mj_step(model, data)
        if step % capture_every == 0:
            renderer.update_scene(data, camera="main_cam")
            frames.append(np.asarray(renderer.render(), dtype=np.uint8).copy())
    renderer.close()

    out = Path(video_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".gif":
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(round(1000 / fps)), loop=0, optimize=True)
    else:
        import cv2
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()

    res = verifier.verify_rollout(world, applied_forces=applied_forces, duration_s=duration_s, timestep=timestep)
    res["video_path"] = str(out)
    res["n_frames"] = len(frames)
    return res


def from_images(
    view_oblique: Union[str, Path],
    view_topdown: Union[str, Path],
    prompt: str | None = None,
    base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    adapter_path: Union[str, Path, None] = None,
    codec: str = "full_decimal",
    max_new_tokens: int = 640,
    device: str = "auto",
) -> tuple[NuxelWorld, str]:
    """Run end-to-end dual-view RGB -> Nuxel inference using Qwen3-VL + Nuxel LoRA weights."""
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from .v07_scaling import get_v07_system_prompt

    sys_prompt = get_v07_system_prompt(codec, modality="mm")
    user_prompt = prompt or (
        "Compile the observed physical scene from the calibrated RGB views directly into Nuxel format.\n"
        "Environment: downward gravity |g|=9.81 m/s^2, scale_ref=10 cm."
    )
    img1 = Image.open(view_oblique).convert("RGB").resize((448, 448))
    img2 = Image.open(view_topdown).convert("RGB").resize((448, 448))

    proc = AutoProcessor.from_pretrained(base_model_path)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=device,
    )
    model = PeftModel.from_pretrained(base, str(adapter_path)) if adapter_path else base
    model.eval()

    msgs = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": user_prompt}]},
    ]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img1, img2], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    raw = proc.tokenizer.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return parse(raw, codec=codec, strict=False), raw


def _attach_world_convenience_methods() -> None:
    """Attach ergonomic SDK methods directly onto `NuxelWorld` without modifying legacy attributes."""
    NuxelWorld.canonicalize = lambda self, mode="closest_identity": canonicalize_world(self, mode=mode)
    NuxelWorld.to_tokens = lambda self, codec="full_decimal_anchored", canonicalize=True: format_world(self, codec=codec, canonicalize=canonicalize)
    NuxelWorld.edit = edit_world
    NuxelWorld.to_mjcf = lambda self, timestep=0.002, include_floor=False: compile_to_mujoco_xml(self, timestep=timestep, include_floor=include_floor)
    NuxelWorld.to_urdf = lambda self, robot_name="nuxel_world": compile_to_urdf(self, robot_name=robot_name)
    NuxelWorld.to_blender_script = lambda self, **kw: compile_to_blender_script(self, **kw)
    NuxelWorld.export_mesh = lambda self, output_path, u_res=32, v_res=20: export_to_mesh(self, output_path, u_res=u_res, v_res=v_res)
    NuxelWorld.simulate = simulate_world
    NuxelWorld.epistemic_frontier = epistemic_frontier
    NuxelWorld.plan_safe_probe = plan_safe_probe
    NuxelWorld.ingest_interaction = ingest_interaction


_attach_world_convenience_methods()

__all__ = [
    "DEMO_SCENES",
    "parse",
    "format_world",
    "demo_world",
    "edit_world",
    "simulate_world",
    "from_images",
    "from_mesh",
    "export_to_mesh",
    "compile_to_urdf",
    "load_from_urdf",
]
