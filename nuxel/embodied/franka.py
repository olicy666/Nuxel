"""Self-contained 7-DoF Franka Emika Panda MuJoCo model injection & damped-least-squares IK controller.

Requires zero external mesh downloads: models exact Franka Emika Panda kinematic chain (7 revolute joints
+ 2 parallel-jaw fingers with high-friction tactile pads), realistic link geometry & studio materials,
force-limited parallel-jaw actuators (controlled by Nuxel yield-force beliefs), and analytical MuJoCo
6-DoF Jacobian IK (`mj_jacSite`).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from ..bridges.mujoco_bridge import compile_to_mujoco_xml
from ..primitives import quat_normalize, quat_to_rotmat
from ..world import NuxelWorld


# Canonical ready posture (7 arm joints in radians) pointing the gripper straight down over the tabletop
FRANKA_HOME_QPOS = np.array([0.0, 0.35, 0.0, 1.55, 0.0, 1.24, 0.0], dtype=float)
FRANKA_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
FRANKA_FINGER_NAMES = ("panda_finger_joint1", "panda_finger_joint2")

# Joint limits (radians) matching Franka Emika Panda stroke ranges (sign-aligned to +Y forward pitch)
FRANKA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, 0.0698, -2.8973, -0.0175, -2.8973], dtype=float)
FRANKA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, 3.0718, 2.8973, 3.7525, 2.8973], dtype=float)


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.asarray(vals).reshape(-1))


def _cam_xyaxes(cam_pos: np.ndarray, lookat: np.ndarray) -> str:
    fwd = np.asarray(lookat, dtype=float) - np.asarray(cam_pos, dtype=float)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    up_w = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(fwd, up_w)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=float)
    right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-12)
    return _fmt(np.concatenate([right, up]))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def topdown_rotmat(yaw_rad: float = 0.0) -> np.ndarray:
    """Return 3x3 rotation matrix pointing TCP straight down (-Z), fingers opening along rotated +/-Y."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # Rz(yaw) @ Ry(pi) = Rz(yaw) @ diag(-1, 1, -1) -> aligns cleanly with q7=0 at FRANKA_HOME_QPOS!
    return np.array([
        [-c, -s, 0.0],
        [-s, c, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=float)


def _rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-7:
        return np.zeros(3, dtype=float)
    denom = 2.0 * math.sin(theta)
    if abs(denom) < 1e-7:
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        return axis / max(float(np.linalg.norm(axis)), 1e-9) * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float) / denom
    return axis * theta


def build_franka_xml_elements(
    base_pos: tuple[float, float, float] = (-0.48, 0.0, 0.0),
    finger_max_force_n: float = 40.0,
    finger_friction: float = 1.6,
) -> tuple[ET.Element, ET.Element, ET.Element]:
    """Return `(worldbody_subtree, actuator_element, equality_element)` for a 7-DoF Franka Panda."""
    # Exact Franka Emika Panda kinematic chain:
    # link0 -> j1(+Z, z=0.333) -> j2(+Y) -> j3(+Z, z=0.316) -> j4(-Y, x=0.0825)
    #       -> j5(+Z, x=-0.0825, z=0.384) -> j6(+Y) -> j7(+Z, x=0.088, z=0.107) -> hand -> tcp(+z=0.103)
    # Note: joint7 flange points along +Z when rotated 180 deg around X so tool Z faces downward cleanly at HOME.
    white = "0.93 0.94 0.96 1"
    dark = "0.16 0.19 0.24 1"
    accent = "0.08 0.58 0.68 1"
    metal = "0.62 0.66 0.72 1"
    pad_col = "0.12 0.13 0.15 1"

    base = ET.Element("body", name="panda_link0", pos=_fmt(base_pos))
    ET.SubElement(base, "geom", name="panda_pedestal", type="cylinder", pos="0 0 -0.025",
                  size="0.095 0.025", rgba=dark, contype="0", conaffinity="0")
    ET.SubElement(base, "geom", name="panda_link0_v", type="cylinder", pos="0 0 0.075",
                  size="0.068 0.075", rgba=white, contype="0", conaffinity="0")

    l1 = ET.SubElement(base, "body", name="panda_link1", pos="0 0 0.333")
    ET.SubElement(l1, "inertial", pos="0 0 -0.08", mass="3.0", diaginertia="0.02 0.02 0.015")
    ET.SubElement(l1, "joint", name="panda_joint1", type="hinge", axis="0 0 1",
                  range="-2.8973 2.8973", damping="4.0", armature="0.1")
    ET.SubElement(l1, "geom", name="panda_link1_v", type="capsule", fromto="0 0 -0.19 0 0 0.02",
                  size="0.056", rgba=white, contype="0", conaffinity="0")
    ET.SubElement(l1, "geom", name="panda_j1_ring", type="cylinder", pos="0 0 -0.14",
                  size="0.060 0.018", rgba=dark, contype="0", conaffinity="0")

    l2 = ET.SubElement(l1, "body", name="panda_link2", pos="0 0 0")
    ET.SubElement(l2, "inertial", pos="0 0 0.09", mass="2.8", diaginertia="0.02 0.02 0.015")
    ET.SubElement(l2, "joint", name="panda_joint2", type="hinge", axis="0 1 0",
                  range="-1.7628 1.7628", damping="4.0", armature="0.1")
    ET.SubElement(l2, "geom", name="panda_j2_hub", type="cylinder", pos="0 0 0", quat="0.7071 0.7071 0 0",
                  size="0.058 0.062", rgba=dark, contype="0", conaffinity="0")
    ET.SubElement(l2, "geom", name="panda_link2_v", type="capsule", fromto="0 0 0.02 0 0 0.19",
                  size="0.052", rgba=white, contype="0", conaffinity="0")

    l3 = ET.SubElement(l2, "body", name="panda_link3", pos="0 0 0.316")
    ET.SubElement(l3, "inertial", pos="0.03 0 -0.06", mass="2.5", diaginertia="0.018 0.018 0.012")
    ET.SubElement(l3, "joint", name="panda_joint3", type="hinge", axis="0 0 1",
                  range="-2.8973 2.8973", damping="3.5", armature="0.08")
    ET.SubElement(l3, "geom", name="panda_link3_v", type="capsule", fromto="0 0 -0.13 0.0825 0 0",
                  size="0.048", rgba=white, contype="0", conaffinity="0")
    ET.SubElement(l3, "geom", name="panda_j3_ring", type="cylinder", pos="0 0 -0.10",
                  size="0.054 0.014", rgba=accent, contype="0", conaffinity="0")

    l4 = ET.SubElement(l3, "body", name="panda_link4", pos="0.0825 0 0")
    ET.SubElement(l4, "inertial", pos="-0.04 0 0.06", mass="2.4", diaginertia="0.018 0.018 0.012")
    ET.SubElement(l4, "joint", name="panda_joint4", type="hinge", axis="0 1 0",
                  range="0.0698 3.0718", damping="3.5", armature="0.08")
    ET.SubElement(l4, "geom", name="panda_j4_hub", type="cylinder", pos="0 0 0", quat="0.7071 0.7071 0 0",
                  size="0.052 0.054", rgba=dark, contype="0", conaffinity="0")
    ET.SubElement(l4, "geom", name="panda_link4_v", type="capsule", fromto="0 0 0 -0.0825 0 0.14",
                  size="0.044", rgba=white, contype="0", conaffinity="0")

    l5 = ET.SubElement(l4, "body", name="panda_link5", pos="-0.0825 0 0.384")
    ET.SubElement(l5, "inertial", pos="0 0 -0.12", mass="1.8", diaginertia="0.014 0.014 0.008")
    ET.SubElement(l5, "joint", name="panda_joint5", type="hinge", axis="0 0 1",
                  range="-2.8973 2.8973", damping="2.5", armature="0.06")
    ET.SubElement(l5, "geom", name="panda_link5_v", type="capsule", fromto="0 0 -0.24 0 0 0.0",
                  size="0.040", rgba=white, contype="0", conaffinity="0")
    ET.SubElement(l5, "geom", name="panda_j5_ring", type="cylinder", pos="0 0 -0.12",
                  size="0.044 0.014", rgba=dark, contype="0", conaffinity="0")

    l6 = ET.SubElement(l5, "body", name="panda_link6", pos="0 0 0")
    ET.SubElement(l6, "inertial", pos="0.04 0 0", mass="1.4", diaginertia="0.008 0.008 0.006")
    ET.SubElement(l6, "joint", name="panda_joint6", type="hinge", axis="0 1 0",
                  range="-0.0175 3.7525", damping="2.0", armature="0.05")
    ET.SubElement(l6, "geom", name="panda_j6_hub", type="cylinder", pos="0 0 0", quat="0.7071 0.7071 0 0",
                  size="0.042 0.044", rgba=dark, contype="0", conaffinity="0")
    ET.SubElement(l6, "geom", name="panda_link6_v", type="capsule", fromto="0 0 0 0.088 0 0",
                  size="0.036", rgba=white, contype="0", conaffinity="0")

    # At sum(q2 + q4 + q6) = pi (~3.1416), link6's +Z already points straight down (-Z world)!
    # Keep identity quat on link7 so flange +Z points straight down cleanly at FRANKA_HOME_QPOS!
    l7 = ET.SubElement(l6, "body", name="panda_link7", pos="0.088 0 0")
    ET.SubElement(l7, "inertial", pos="0 0 0.05", mass="0.8", diaginertia="0.004 0.004 0.004")
    ET.SubElement(l7, "joint", name="panda_joint7", type="hinge", axis="0 0 1",
                  range="-2.8973 2.8973", damping="1.5", armature="0.04")
    ET.SubElement(l7, "geom", name="panda_link7_v", type="cylinder", pos="0 0 0.045",
                  size="0.035 0.045", rgba=metal, contype="0", conaffinity="0")

    hand = ET.SubElement(l7, "body", name="panda_hand", pos="0 0 0.095")
    ET.SubElement(hand, "inertial", pos="0 0 0.025", mass="0.65", diaginertia="0.003 0.004 0.002")
    # Real solid hand collision geometry (no ghosting through stacked objects!)
    ET.SubElement(hand, "geom", name="panda_hand_body", type="box", pos="0 0 0.022",
                  size="0.024 0.082 0.020", rgba=white, friction="0.6 0.01 0.001")
    ET.SubElement(hand, "geom", name="panda_hand_cap", type="box", pos="0 0 0.002",
                  size="0.026 0.045 0.008", rgba=accent, contype="0", conaffinity="0")
    # Tool Center Point (TCP) right between the finger pad centers!
    ET.SubElement(hand, "site", name="ee_tcp", pos="0 0 0.098", size="0.006", rgba="0.1 0.9 0.3 0.0")

    f_fric = f"{float(finger_friction):.4g} 0.02 0.001"
    # Left finger (+Y side slides along +Y: 0.0 -> closed, 0.068 -> open up to 136 mm jaw gap!)
    fl = ET.SubElement(hand, "body", name="panda_leftfinger", pos="0 0 0.048")
    ET.SubElement(fl, "inertial", pos="0 0.012 0.032", mass="0.04", diaginertia="5e-5 5e-5 5e-5")
    ET.SubElement(fl, "joint", name="panda_finger_joint1", type="slide", axis="0 1 0",
                  range="0 0.068", damping="3.0", armature="0.01")
    ET.SubElement(fl, "geom", name="panda_lf_stem", type="box", pos="0 0.010 0.024",
                  size="0.011 0.006 0.024", rgba=metal, contype="0", conaffinity="0")
    ET.SubElement(fl, "geom", name="panda_lf_pad", type="box", pos="0 0.006 0.050",
                  size="0.014 0.006 0.022", rgba=pad_col,
                  friction=f_fric, condim="4", priority="0",
                  solref="0.012 1.0", solimp="0.90 0.95 0.002")

    # Right finger (-Y side slides along -Y)
    fr = ET.SubElement(hand, "body", name="panda_rightfinger", pos="0 0 0.048")
    ET.SubElement(fr, "inertial", pos="0 -0.012 0.032", mass="0.04", diaginertia="5e-5 5e-5 5e-5")
    ET.SubElement(fr, "joint", name="panda_finger_joint2", type="slide", axis="0 -1 0",
                  range="0 0.068", damping="3.0", armature="0.01")
    ET.SubElement(fr, "geom", name="panda_rf_stem", type="box", pos="0 -0.010 0.024",
                  size="0.011 0.006 0.024", rgba=metal, contype="0", conaffinity="0")
    ET.SubElement(fr, "geom", name="panda_rf_pad", type="box", pos="0 -0.006 0.050",
                  size="0.014 0.006 0.022", rgba=pad_col,
                  friction=f_fric, condim="4", priority="0",
                  solref="0.012 1.0", solimp="0.90 0.95 0.002")

    act = ET.Element("actuator")
    arm_kp = (1600, 1600, 1400, 1400, 800, 700, 500)
    arm_kv = (95, 95, 85, 85, 48, 42, 30)
    arm_trq = (87, 87, 87, 87, 25, 25, 25)
    for idx in range(7):
        ET.SubElement(
            act,
            "position",
            name=f"act_panda_j{idx + 1}",
            joint=f"panda_joint{idx + 1}",
            kp=str(arm_kp[idx]),
            kv=str(arm_kv[idx]),
            forcerange=f"{-arm_trq[idx]} {arm_trq[idx]}",
            ctrlrange=f"{FRANKA_Q_MIN[idx]:.4f} {FRANKA_Q_MAX[idx]:.4f}",
        )
    fmax = max(0.5, float(finger_max_force_n))
    for i_f, jn in enumerate(FRANKA_FINGER_NAMES, start=1):
        ET.SubElement(
            act,
            "position",
            name=f"act_panda_finger{i_f}",
            joint=jn,
            kp="2600",
            kv="45",
            forcerange=f"{-fmax:.4g} {fmax:.4g}",
            ctrlrange="0 0.068",
        )

    # Do NOT add rigid <equality> between fingers: unlimited Lagrange multipliers bypass actuator forcerange!
    # Independent symmetric position actuators with exact forcerange give genuine compliant force control.
    # Enable internal robot-link gravity compensation (standard Franka torque controller) so arm links
    # track Cartesian targets accurately from Lunar 1.62 to High-G 14.2 m/s^2 (scene objects remain uncompensated!)
    for bnode in base.iter("body"):
        if bnode is not base:
            bnode.set("gravcomp", "1")
    eq = ET.Element("equality")
    return base, act, eq


def compile_world_with_franka(
    world: NuxelWorld,
    base_pos: tuple[float, float, float] = (-0.48, 0.0, 0.0),
    finger_max_force_n: float = 40.0,
    finger_friction: float = 1.6,
    timestep: float = 0.002,
    width: int = 720,
    height: int = 540,
    cam_pos: tuple[float, float, float] = (0.98, -1.04, 1.00),
    cam_lookat: tuple[float, float, float] = (-0.08, 0.0, 0.22),
    body_colors: dict[str, str] | None = None,
) -> str:
    """Compile a `NuxelWorld` to MuJoCo XML and inject a real 7-DoF Franka Panda arm + studio cameras."""
    base_xml = compile_to_mujoco_xml(world, timestep=timestep, include_floor=False)
    root = ET.fromstring(base_xml)

    # Balanced studio lighting & matte backdrop so contact shadows and white Franka links pop cleanly
    asset = root.find("asset")
    if asset is not None:
        for tex in list(asset):
            if tex.get("name") == "sky":
                tex.set("rgb1", "0.20 0.25 0.34")
                tex.set("rgb2", "0.09 0.12 0.19")
            elif tex.get("name") == "checker":
                tex.set("rgb1", "0.26 0.30 0.37")
                tex.set("rgb2", "0.20 0.24 0.30")

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(int(width)))
    glob.set("offheight", str(int(height)))
    ET.SubElement(visual, "headlight", ambient="0.22 0.24 0.28", diffuse="0.34 0.35 0.38", specular="0.12 0.12 0.14")
    ET.SubElement(visual, "quality", shadowsize="2048")

    wb = root.find("worldbody")
    assert wb is not None
    # Soften base default light to avoid white tabletop blowout while preserving crisp contact shadows
    for lgt in wb.findall("light"):
        lgt.set("diffuse", "0.52 0.53 0.56")
        lgt.set("specular", "0.18 0.18 0.20")
        lgt.set("pos", "0.7 -0.9 2.4")
        lgt.set("dir", "-0.25 0.35 -1")
    # Override body colors if requested (for crystal-clear visual distinction in demos)
    if body_colors:
        for geom in wb.iter("geom"):
            gname = geom.get("name", "")
            for bid, rgba in body_colors.items():
                if gname.startswith(f"{bid}_"):
                    geom.set("rgba", rgba)
                    break

    # Subtle cool fill light + dark studio floor underneath table
    ET.SubElement(wb, "light", pos="-1.3 1.1 2.0", dir="0.5 -0.4 -1", diffuse="0.24 0.26 0.30", castshadow="false")
    ET.SubElement(wb, "geom", name="studio_floor", type="plane", pos="0 0 -0.105",
                  size="6 6 0.1", material="floor_mat", contype="0", conaffinity="0")
    # Add visual-only guide rails for any articulated prismatic JointEdge so viewers clearly see the track
    from ..interactions import JointEdge
    for edge in world.interactions:
        if isinstance(edge, JointEdge) and edge.joint_type == "prismatic":
            cid = edge.pair[1].split(".", 1)[0]
            try:
                cb = world.get_body(cid)
                p0 = cb.nuxels[0]
                ax = np.asarray(edge.axis, dtype=float)
                ax /= max(float(np.linalg.norm(ax)), 1e-9)
                lim = float(edge.limits[1])
                mid = np.asarray(p0.pos, dtype=float) + 0.5 * lim * ax
                rail_z = float(p0.pos[2]) - float(p0.size[2]) - 0.006
                if abs(ax[0]) > abs(ax[1]):
                    half_len = 0.5 * lim + float(p0.size[0]) + 0.015
                    for sy_off in (-float(p0.size[1]) - 0.008, float(p0.size[1]) + 0.008):
                        ET.SubElement(
                            wb, "geom", name=f"rail_vis_{cid}_{sy_off:.2f}", type="box",
                            pos=_fmt([mid[0], p0.pos[1] + sy_off, rail_z]),
                            size=_fmt([half_len, 0.006, 0.006]),
                            rgba="0.18 0.22 0.28 1", contype="0", conaffinity="0",
                        )
                else:
                    half_len = 0.5 * lim + float(p0.size[1]) + 0.015
                    for sx_off in (-float(p0.size[0]) - 0.008, float(p0.size[0]) + 0.008):
                        ET.SubElement(
                            wb, "geom", name=f"rail_vis_{cid}_{sx_off:.2f}", type="box",
                            pos=_fmt([p0.pos[0] + sx_off, mid[1], rail_z]),
                            size=_fmt([0.006, half_len, 0.006]),
                            rgba="0.18 0.22 0.28 1", contype="0", conaffinity="0",
                        )
            except Exception:
                pass
    ET.SubElement(
        wb,
        "camera",
        name="hero_cam",
        pos=_fmt(cam_pos),
        xyaxes=_cam_xyaxes(np.asarray(cam_pos), np.asarray(cam_lookat)),
        fovy="44",
    )
    ET.SubElement(
        wb,
        "camera",
        name="side_cam",
        pos=_fmt((0.02, -1.05, 0.42)),
        xyaxes=_cam_xyaxes(np.array([0.02, -1.05, 0.42]), np.array([-0.05, 0.0, 0.14])),
        fovy="38",
    )

    panda_body, act_el, eq_el = build_franka_xml_elements(
        base_pos=base_pos,
        finger_max_force_n=finger_max_force_n,
        finger_friction=finger_friction,
    )
    wb.append(panda_body)
    root.append(act_el)
    root.append(eq_el)
    return ET.tostring(root, encoding="unicode")


@dataclass
class GripForceMonitor:
    """Tracks live MuJoCo contact forces, crush events, and object states per step."""

    max_contact_force_by_body: dict[str, float]
    crush_events: list[str]
    max_finger_force_n: float = 0.0


class FrankaController:
    """Real MuJoCo 7-DoF Franka Panda Jacobian IK & force-limited manipulation controller."""

    def __init__(self, model, data, world: NuxelWorld | None = None):
        import mujoco

        self.mj = mujoco
        self.model = model
        self.data = data
        self.world = world
        self.arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in FRANKA_JOINT_NAMES]
        self.arm_qadr = [int(model.jnt_qposadr[j]) for j in self.arm_jids]
        self.arm_dadr = [int(model.jnt_dofadr[j]) for j in self.arm_jids]
        self.finger_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in FRANKA_FINGER_NAMES]
        self.finger_qadr = [int(model.jnt_qposadr[j]) for j in self.finger_jids]
        self.arm_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_panda_j{i}") for i in range(1, 8)]
        self.finger_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_panda_finger{i}") for i in (1, 2)]
        self.tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
        self.finger_gids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "panda_lf_pad"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "panda_rf_pad"),
        }
        self.yield_thresholds: dict[str, float] = {}
        if world is not None:
            for b in world.bodies:
                if b.regime != "fixed":
                    self.yield_thresholds[b.id] = min(
                        (float(p.belief.yield_force_n.mean) for p in b.nuxels if p.sign >= 0),
                        default=float("inf"),
                    )
        self.monitor = GripForceMonitor(max_contact_force_by_body={}, crush_events=[])
        self.reset_home()

    def reset_home(self, finger_width: float = 0.055) -> None:
        for adr, qv in zip(self.arm_qadr, FRANKA_HOME_QPOS):
            self.data.qpos[adr] = float(qv)
        for adr in self.finger_qadr:
            self.data.qpos[adr] = float(finger_width)
        for aid, qv in zip(self.arm_act_ids, FRANKA_HOME_QPOS):
            self.data.ctrl[aid] = float(qv)
        for aid in self.finger_act_ids:
            self.data.ctrl[aid] = float(finger_width)
        self.mj.mj_forward(self.model, self.data)

    def clear_monitor(self) -> None:
        self.monitor = GripForceMonitor(max_contact_force_by_body={}, crush_events=[])

    def set_finger_max_force(self, max_force_n: float) -> None:
        f = max(0.5, float(max_force_n))
        for aid in self.finger_act_ids:
            self.model.actuator_forcerange[aid, 0] = -f
            self.model.actuator_forcerange[aid, 1] = f

    def set_arm_stiffness_scale(self, scale: float = 1.0) -> None:
        """Scale 7-DoF arm PD impedance (e.g. 0.25 for compliant articulated drawer pulling)."""
        base_kp = (1600.0, 1600.0, 1400.0, 1400.0, 800.0, 700.0, 500.0)
        base_kv = (95.0, 95.0, 85.0, 85.0, 48.0, 42.0, 30.0)
        s = float(np.clip(scale, 0.1, 2.0))
        for aid, kp, kv in zip(self.arm_act_ids, base_kp, base_kv):
            self.model.actuator_gainprm[aid, 0] = kp * s
            self.model.actuator_biasprm[aid, 1] = -kp * s
            self.model.actuator_biasprm[aid, 2] = -kv * math.sqrt(s)

    def tcp_pos(self) -> np.ndarray:
        return np.asarray(self.data.site_xpos[self.tcp_sid], dtype=float).copy()

    def tcp_rotmat(self) -> np.ndarray:
        return np.asarray(self.data.site_xmat[self.tcp_sid], dtype=float).reshape(3, 3).copy()

    def arm_qpos(self) -> np.ndarray:
        return np.array([float(self.data.qpos[a]) for a in self.arm_qadr], dtype=float)

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rotmat: np.ndarray | None = None,
        n_iters: int = 45,
        damping: float = 0.04,
    ) -> np.ndarray:
        """Solve 6-DoF (or 3-DoF + downward orientation) IK via damped least squares on a scratch MjData."""
        d_ik = self.mj.MjData(self.model)
        d_ik.qpos[:] = self.data.qpos[:]
        t_pos = np.asarray(target_pos, dtype=float)
        if target_rotmat is None:
            target_rotmat = topdown_rotmat(0.0)
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)
        q_home = FRANKA_HOME_QPOS

        for _ in range(n_iters):
            self.mj.mj_kinematics(self.model, d_ik)
            self.mj.mj_comPos(self.model, d_ik)
            cur_pos = np.asarray(d_ik.site_xpos[self.tcp_sid], dtype=float)
            cur_R = np.asarray(d_ik.site_xmat[self.tcp_sid], dtype=float).reshape(3, 3)
            e_pos = t_pos - cur_pos
            e_rot = _rotmat_to_axis_angle(target_rotmat @ cur_R.T)
            err = np.concatenate([e_pos, 0.65 * e_rot])
            if float(np.linalg.norm(e_pos)) < 8e-4 and float(np.linalg.norm(e_rot)) < 1.5e-2:
                break
            self.mj.mj_jacSite(self.model, d_ik, jacp, jacr, self.tcp_sid)
            J = np.vstack([jacp[:, self.arm_dadr], 0.65 * jacr[:, self.arm_dadr]])  # 6x7
            JJt = J @ J.T + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            # Nullspace posture bias toward natural elbow-up Franka configuration
            q_cur = np.array([float(d_ik.qpos[a]) for a in self.arm_qadr], dtype=float)
            J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))
            dq += 0.04 * (np.eye(7) - J_pinv @ J) @ (q_home - q_cur)
            dq = np.clip(dq, -0.25, 0.25)
            q_next = np.clip(q_cur + dq, FRANKA_Q_MIN, FRANKA_Q_MAX)
            for a, qv in zip(self.arm_qadr, q_next):
                d_ik.qpos[a] = float(qv)
        return np.array([float(d_ik.qpos[a]) for a in self.arm_qadr], dtype=float)

    def _record_step_contacts(self) -> None:
        buf = np.zeros(6, dtype=float)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            self.mj.mj_contactForce(self.model, self.data, ci, buf)
            fn = abs(float(buf[0]))
            is_finger = (con.geom1 in self.finger_gids) or (con.geom2 in self.finger_gids)
            if is_finger:
                self.monitor.max_finger_force_n = max(self.monitor.max_finger_force_n, fn)
            for gid in (con.geom1, con.geom2):
                bid = int(self.model.geom_bodyid[gid])
                bname = self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_BODY, bid)
                if not bname or bname.startswith("panda_") or bname == "world":
                    continue
                prev = self.monitor.max_contact_force_by_body.get(bname, 0.0)
                if fn > prev:
                    self.monitor.max_contact_force_by_body[bname] = fn
                thr = self.yield_thresholds.get(bname, float("inf"))
                if fn > thr and bname not in self.monitor.crush_events:
                    self.monitor.crush_events.append(bname)

    def move_to(
        self,
        target_pos: np.ndarray,
        duration_s: float = 0.55,
        finger_width: float | None = None,
        target_rotmat: np.ndarray | None = None,
        frame_cb=None,
        capture_every: int = 20,
    ) -> None:
        """Smoothly interpolate in Cartesian space (via joint-space IK waypoints) with live MuJoCo stepping."""
        dt = float(self.model.opt.timestep)
        n_steps = max(1, int(round(duration_s / dt)))
        p0 = self.tcp_pos()
        p1 = np.asarray(target_pos, dtype=float)
        q_start = self.arm_qpos()
        q_goal = self.solve_ik(p1, target_rotmat=target_rotmat)
        f_start = float(self.data.ctrl[self.finger_act_ids[0]])
        f_goal = f_start if finger_width is None else float(finger_width)

        # Sub-sample intermediate Cartesian IK checkpoints for straight-line motion!
        n_wp = max(2, int(round(duration_s / 0.12)))
        wp_qs = [q_start]
        for k in range(1, n_wp):
            alpha = k / n_wp
            pm = (1.0 - alpha) * p0 + alpha * p1
            wp_qs.append(self.solve_ik(pm, target_rotmat=target_rotmat, n_iters=25))
        wp_qs.append(q_goal)

        for step in range(n_steps):
            u = (step + 1) / n_steps
            # Minimum-jerk quintic timing law for silky smooth robot motion
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            seg_f = s * n_wp
            seg_i = min(int(seg_f), n_wp - 1)
            seg_t = seg_f - seg_i
            q_des = (1.0 - seg_t) * wp_qs[seg_i] + seg_t * wp_qs[seg_i + 1]
            for aid, qv in zip(self.arm_act_ids, q_des):
                self.data.ctrl[aid] = float(qv)
            f_des = (1.0 - s) * f_start + s * f_goal
            for aid in self.finger_act_ids:
                self.data.ctrl[aid] = float(f_des)
            self.mj.mj_step(self.model, self.data)
            self._record_step_contacts()
            if frame_cb is not None and (step % capture_every == 0):
                frame_cb(self.model, self.data, self.monitor)
        # Brief 50 ms endpoint convergence hold so Cartesian accuracy hits < 2 mm before grasping/releasing
        hold_steps = max(1, int(round(0.05 / dt)))
        for h_i in range(hold_steps):
            self.mj.mj_step(self.model, self.data)
            self._record_step_contacts()
            if frame_cb is not None and ((n_steps + h_i) % capture_every == 0):
                frame_cb(self.model, self.data, self.monitor)

    def grip(
        self,
        finger_width: float,
        duration_s: float = 0.35,
        target_force_n: float | None = None,
        frame_cb=None,
        capture_every: int = 20,
    ) -> None:
        """Hold current arm targets while softly closing/opening parallel jaws with ramped force control."""
        dt = float(self.model.opt.timestep)
        n_steps = max(1, int(round(duration_s / dt)))
        f0 = float(self.data.ctrl[self.finger_act_ids[0]])
        f1 = float(finger_width)
        closing = f1 < f0 - 1e-4
        if not closing:
            # When releasing, start position ramp from measured actual finger width (never virtual penetration setpoint!)
            f0 = max(f0, float(self.data.qpos[self.finger_qadr[0]]))
        f_end = float(self.model.actuator_forcerange[self.finger_act_ids[0], 1]) if target_force_n is None else float(target_force_n)
        for step in range(n_steps):
            u = (step + 1) / n_steps
            f_cur = (1.0 - u) * f0 + u * f1
            if closing:
                # Soft touch-down at 0.8 N until fingers seat gently on surface, then ramp smoothly to exact F_end
                ramp_u = min(max((u - 0.30) / 0.60, 0.0), 1.0)
                f_lim = min(f_end, max(0.8, 0.8 + ramp_u * max(f_end - 0.8, 0.0)))
                self.set_finger_max_force(f_lim)
            for aid in self.finger_act_ids:
                self.data.ctrl[aid] = float(f_cur)
            self.mj.mj_step(self.model, self.data)
            self._record_step_contacts()
            if frame_cb is not None and (step % capture_every == 0):
                frame_cb(self.model, self.data, self.monitor)
        if closing:
            self.set_finger_max_force(f_end)

    def settle(self, duration_s: float = 0.25, frame_cb=None, capture_every: int = 20) -> None:
        dt = float(self.model.opt.timestep)
        n_steps = max(1, int(round(duration_s / dt)))
        for step in range(n_steps):
            self.mj.mj_step(self.model, self.data)
            self._record_step_contacts()
            if frame_cb is not None and (step % capture_every == 0):
                frame_cb(self.model, self.data, self.monitor)
