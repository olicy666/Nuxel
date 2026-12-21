from dataclasses import dataclass

import numpy as np

from .primitives import GaussianParam


@dataclass
class ContactEdge:
    eid: str
    pair: tuple[str, str]
    mode: str
    point: np.ndarray
    normal: np.ndarray
    penetration_m: float
    gap_m: float
    normal_force_n: float = 0.0
    tangential_force_n: float = 0.0
    friction_cone_mu: float = 0.5

    def clone(self) -> "ContactEdge":
        obj = object.__new__(ContactEdge)
        obj.eid = self.eid
        obj.pair = (self.pair[0], self.pair[1])
        obj.mode = self.mode
        obj.point = self.point.copy()
        obj.normal = self.normal.copy()
        obj.penetration_m = self.penetration_m
        obj.gap_m = self.gap_m
        obj.normal_force_n = self.normal_force_n
        obj.tangential_force_n = self.tangential_force_n
        obj.friction_cone_mu = self.friction_cone_mu
        return obj

    def to_dict(self):
        return {
            "eid": self.eid, "kind": "contact", "pair": list(self.pair),
            "mode": self.mode, "point": np.asarray(self.point).tolist(),
            "normal": np.asarray(self.normal).tolist(), "penetration_m": self.penetration_m,
            "gap_m": self.gap_m, "normal_force_n": self.normal_force_n,
            "tangential_force_n": self.tangential_force_n,
            "friction_cone_mu": self.friction_cone_mu,
        }

    @classmethod
    def from_dict(cls, data):
        force = data.get("force_n", {})
        return cls(
            data["eid"], tuple(data["pair"]), data["mode"], np.array(data["point"], float),
            np.array(data["normal"], float), data.get("penetration_m", 0.0), data.get("gap_m", 0.0),
            data.get("normal_force_n", force.get("normal", 0.0)),
            data.get("tangential_force_n", force.get("tangential", 0.0)),
            data.get("friction_cone_mu", 0.5),
        )


@dataclass
class JointEdge:
    eid: str
    pair: tuple[str, str]
    joint_type: str
    axis: np.ndarray
    anchor: np.ndarray
    limits: tuple[float, float]
    damping_belief: GaussianParam
    static_friction_belief: GaussianParam

    def clone(self) -> "JointEdge":
        obj = object.__new__(JointEdge)
        obj.eid = self.eid
        obj.pair = (self.pair[0], self.pair[1])
        obj.joint_type = self.joint_type
        obj.axis = self.axis.copy()
        obj.anchor = self.anchor.copy()
        obj.limits = (self.limits[0], self.limits[1])
        obj.damping_belief = self.damping_belief.clone()
        obj.static_friction_belief = self.static_friction_belief.clone()
        return obj

    def to_dict(self):
        return {
            "eid": self.eid, "kind": "joint", "pair": list(self.pair),
            "joint_type": self.joint_type, "axis": np.asarray(self.axis).tolist(),
            "anchor": np.asarray(self.anchor).tolist(), "limits": list(self.limits),
            "belief": {"damping": self.damping_belief.to_list(),
                       "static_friction": self.static_friction_belief.to_list()},
        }

    @classmethod
    def from_dict(cls, data):
        belief = data.get("belief", {})
        return cls(
            data["eid"], tuple(data["pair"]), data["joint_type"], np.array(data["axis"], float),
            np.array(data.get("anchor", [0, 0, 0]), float),
            tuple(data.get("limits", data.get("limits_m", [0, 0]))),
            GaussianParam.from_value(belief.get("damping", [0, 0])),
            GaussianParam.from_value(belief.get("static_friction", [0, 0])),
        )


@dataclass
class BondEdge:
    eid: str
    pair: tuple[str, str]
    rest_rel_pos: np.ndarray
    stiffness_npm: float
    yield_strain: float
    fractured: bool = False

    def clone(self) -> "BondEdge":
        obj = object.__new__(BondEdge)
        obj.eid = self.eid
        obj.pair = (self.pair[0], self.pair[1])
        obj.rest_rel_pos = self.rest_rel_pos.copy()
        obj.stiffness_npm = self.stiffness_npm
        obj.yield_strain = self.yield_strain
        obj.fractured = self.fractured
        return obj

    def to_dict(self):
        return {
            "eid": self.eid, "kind": "bond", "pair": list(self.pair),
            "rest_rel_pos": np.asarray(self.rest_rel_pos).tolist(),
            "stiffness_npm": self.stiffness_npm, "yield_strain": self.yield_strain,
            "fractured": self.fractured,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(data["eid"], tuple(data["pair"]), np.array(data["rest_rel_pos"], float),
                   data["stiffness_npm"], data["yield_strain"], data.get("fractured", False))


@dataclass
class SurfacePatchEdge:
    """Localized surface contact anomaly (Class IV SWAP patch: e.g. oil spill, ice spot, grip pad)."""

    eid: str
    pair: tuple[str, str]
    pos: np.ndarray
    radius_m: float
    friction_belief: GaussianParam
    patch_kind: str = "oil"

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float).reshape(3)
        self.radius_m = max(1e-3, float(self.radius_m))

    def clone(self) -> "SurfacePatchEdge":
        obj = object.__new__(SurfacePatchEdge)
        obj.eid = self.eid
        obj.pair = (self.pair[0], self.pair[1])
        obj.pos = self.pos.copy()
        obj.radius_m = self.radius_m
        obj.friction_belief = self.friction_belief.clone()
        obj.patch_kind = self.patch_kind
        return obj

    def to_dict(self):
        return {
            "eid": self.eid,
            "kind": "surface_patch",
            "pair": list(self.pair),
            "pos": np.asarray(self.pos).tolist(),
            "radius_m": float(self.radius_m),
            "friction": self.friction_belief.to_list(),
            "patch_kind": str(self.patch_kind),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            data["eid"],
            tuple(data["pair"]),
            np.array(data["pos"], float),
            float(data.get("radius_m", 0.05)),
            GaussianParam.from_value(data.get("friction", [0.08, 0.02])),
            str(data.get("patch_kind", "oil")),
        )


def interaction_from_dict(data):
    classes = {
        "contact": ContactEdge,
        "joint": JointEdge,
        "bond": BondEdge,
        "surface_patch": SurfacePatchEdge,
    }
    try:
        return classes[data.get("kind", "contact")].from_dict(data)
    except KeyError as exc:
        raise ValueError(f"unknown interaction kind {data.get('kind')}") from exc
