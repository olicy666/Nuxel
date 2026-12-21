from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field

import numpy as np
import yaml
from scipy.optimize import minimize

from .field import PhysicsField
from .interactions import ContactEdge, interaction_from_dict
from .primitives import GaussianParam, NuxelBody, quat_normalize


@dataclass
class NuxelWorld:
    nuxir_version: str = "0.1"
    frame: str = "world_z_up"
    field: PhysicsField = dc_field(default_factory=PhysicsField)
    bodies: list[NuxelBody] = dc_field(default_factory=list)
    interactions: list = dc_field(default_factory=list)
    diagnostics: dict = dc_field(default_factory=dict)

    def clone(self) -> "NuxelWorld":
        obj = object.__new__(NuxelWorld)
        obj.nuxir_version = self.nuxir_version
        obj.frame = self.frame
        obj.field = self.field.clone()
        obj.bodies = [b.clone() for b in self.bodies]
        obj.interactions = [e.clone() for e in self.interactions]
        obj.diagnostics = dict(self.diagnostics) if self.diagnostics else {}
        return obj

    def get_body(self, body_id):
        for body in self.bodies:
            if body.id == body_id:
                return body
        raise ValueError(f"unknown body {body_id}")

    def get_nuxel(self, body_id, pid):
        for nuxel in self.get_body(body_id).nuxels:
            if nuxel.pid == pid:
                return nuxel
        raise ValueError(f"unknown nuxel {body_id}.{pid}")

    def primitive_count(self):
        return sum(len(body.nuxels) for body in self.bodies)

    def _dict(self, include_diagnostics=True):
        data = {
            "nuxir_version": self.nuxir_version,
            "frame": self.frame,
            "field": self.field.to_dict(),
            "bodies": [body.to_dict() for body in self.bodies],
            "interactions": [interaction.to_dict() for interaction in self.interactions],
        }
        if include_diagnostics:
            data["diagnostics"] = self.diagnostics
        return data

    def byte_size(self):
        return len(self.to_nuxir("json").encode())

    def token_estimate(self):
        text = self.to_nuxir("json")
        return {
            "estimated_tokens": max(1, round(len(text) / 4)),
            "chars_per_token_estimate": max(1, len(text) / 4),
            "word_count": len(re.findall(r"\b\w+\b", text)),
            "token_count": len(re.findall(r"\S+", text)),
        }

    @staticmethod
    def _project_to_surface(nuxel, point):
        distance, normal = nuxel.euclidean_sdf_and_normal(point)
        return np.asarray(point, dtype=float) - float(distance) * np.asarray(normal)

    @staticmethod
    def _witness(nuxel_a, nuxel_b, starts):
        beta = 200.0

        def objective(point):
            da, _ = nuxel_a.euclidean_sdf_and_normal(point)
            db, _ = nuxel_b.euclidean_sdf_and_normal(point)
            return np.logaddexp(beta * da, beta * db) / beta

        best = None
        for start in starts:
            result = minimize(objective, np.asarray(start, dtype=float), method="L-BFGS-B",
                              options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-10})
            if best is None or result.fun < best.fun:
                best = result
        return np.asarray(best.x, dtype=float)

    def detect_contacts(self, prox_thresh=0.015, update_interactions=False):
        contacts = []
        for index, body_a in enumerate(self.bodies):
            for body_b in self.bodies[index + 1:]:
                if body_a.regime == body_b.regime == "fixed":
                    continue
                if body_a.container_id == body_b.id or body_b.container_id == body_a.id:
                    continue
                for nuxel_a in body_a.nuxels:
                    if nuxel_a.sign < 0:
                        continue
                    for nuxel_b in body_b.nuxels:
                        if nuxel_b.sign < 0:
                            continue
                        center_a, radius_a = nuxel_a.pos, nuxel_a.bounding_radius()
                        center_b, radius_b = nuxel_b.pos, nuxel_b.bounding_radius()
                        center_distance = float(np.linalg.norm(center_b - center_a))
                        if center_distance > radius_a + radius_b + prox_thresh:
                            continue
                        center_direction = (
                            (center_b - center_a) / center_distance
                            if center_distance >= 1e-12
                            else np.array([0.0, 0.0, 1.0], dtype=float)
                        )
                        midpoint = (center_a + center_b) / 2.0
                        starts = [
                            self._project_to_surface(nuxel_a, center_b),
                            self._project_to_surface(nuxel_b, center_a),
                            self._project_to_surface(
                                nuxel_a if radius_a <= radius_b else nuxel_b,
                                nuxel_b.pos if radius_a <= radius_b else nuxel_a.pos,
                            ),
                            midpoint,
                        ]
                        witness = self._witness(nuxel_a, nuxel_b, starts)
                        da, normal_a = nuxel_a.euclidean_sdf_and_normal(witness)
                        db, normal_b = nuxel_b.euclidean_sdf_and_normal(witness)
                        signed_gap = float(da + db)
                        penetration = max(0.0, -signed_gap)
                        gap = max(0.0, signed_gap)
                        if gap > prox_thresh:
                            continue
                        # Reject candidate contact witnesses carved away by a subtractive CSG cavity
                        if any(p.sign < 0 for p in body_a.nuxels) and float(body_a.sdf(witness)) > prox_thresh:
                            continue
                        if any(p.sign < 0 for p in body_b.nuxels) and float(body_b.sdf(witness)) > prox_thresh:
                            continue
                        raw_normal = np.asarray(normal_a, dtype=float) - np.asarray(normal_b, dtype=float)
                        raw_norm = float(np.linalg.norm(raw_normal))
                        if not np.isfinite(raw_norm) or raw_norm < 1e-12:
                            raw_normal = center_direction
                            raw_norm = float(np.linalg.norm(raw_normal))
                        if not np.isfinite(raw_norm) or raw_norm < 1e-12:
                            raw_normal = np.array([0.0, 0.0, 1.0], dtype=float)
                            raw_norm = 1.0
                        normal = raw_normal / raw_norm
                        if np.dot(normal, normal_a) < 0:
                            normal = -normal
                        relative_velocity = nuxel_b.lin_vel - nuxel_a.lin_vel
                        tangential_speed = np.linalg.norm(relative_velocity - normal * np.dot(relative_velocity, normal))
                        mode = "approaching" if gap > 0 else ("slip" if tangential_speed > 1e-5 else "stick")
                        force = penetration * max(nuxel_a.belief.stiffness_npm.mean,
                                                   nuxel_b.belief.stiffness_npm.mean)
                        yield_force = min(nuxel_a.belief.yield_force_n.mean,
                                           nuxel_b.belief.yield_force_n.mean)
                        if force > yield_force:
                            mode = "yielding"
                        contacts.append(ContactEdge(
                            f"c_{body_a.id}_{nuxel_a.pid}_{body_b.id}_{nuxel_b.pid}",
                            (f"{body_a.id}.{nuxel_a.pid}", f"{body_b.id}.{nuxel_b.pid}"),
                            mode, witness, normal, penetration, gap, force, 0.0,
                            min(nuxel_a.belief.friction.mean, nuxel_b.belief.friction.mean),
                        ))
        if update_interactions:
            self.interactions = [item for item in self.interactions if not isinstance(item, ContactEdge)] + contacts
        return contacts

    def compute_diagnostics(self, uncertainty_thresh=0.25, penetration_tol=1e-3):
        high_uncertainty = []
        violations = []
        for body in self.bodies:
            for nuxel in body.nuxels:
                for name, values in nuxel.belief.to_dict().items():
                    belief = GaussianParam.from_value(values)
                    if belief.relative_uncertainty() > uncertainty_thresh:
                        high_uncertainty.append(f"{body.id}.{nuxel.pid}.{name}")
            for name, belief in (("fill_ratio", body.fill_ratio_belief), ("viscosity_pas", body.viscosity_pas)):
                if belief is not None and belief.relative_uncertainty() > uncertainty_thresh:
                    high_uncertainty.append(f"{body.id}.{name}")
        for contact in self.detect_contacts():
            if contact.penetration_m > penetration_tol:
                violations.append({"eid": contact.eid, "penetration_m": contact.penetration_m})
        self.diagnostics = {
            "high_uncertainty_vars": high_uncertainty,
            "penetration_violations": violations,
            "safety_warnings": ["penetration detected"] if violations else [],
        }
        return self.diagnostics

    def to_nuxir(self, fmt="yaml", include_diagnostics=True):
        data = self._dict(include_diagnostics)
        if fmt == "json":
            return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return yaml.safe_dump(data, sort_keys=False)

    @classmethod
    def from_nuxir(cls, text, fmt="auto"):
        if fmt == "json" or (fmt == "auto" and text.lstrip().startswith("{")):
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
        return cls(
            data.get("nuxir_version", data.get("physir_version", "0.1")), data.get("frame", "world_z_up"),
            PhysicsField.from_dict(data.get("field", {})),
            [NuxelBody.from_dict(item) for item in data.get("bodies", [])],
            [interaction_from_dict(item) for item in data.get("interactions", [])],
            data.get("diagnostics", {}),
        )

    def apply_patch(self, patch_ops):
        for operation in patch_ops:
            kind = operation.get("op")
            if kind == "set_field":
                name = operation["field"]
                if not hasattr(self.field, name):
                    raise ValueError(f"unknown field {name}")
                setattr(self.field, name, operation["value"])
            elif kind in {"update_belief", "set_pose", "set_velocity"}:
                nuxel = self.get_nuxel(operation["body_id"], operation["pid"])
                if kind == "update_belief":
                    for name, value in operation["belief"].items():
                        if not hasattr(nuxel.belief, name):
                            raise ValueError(f"unknown belief field {name}")
                        setattr(nuxel.belief, name, GaussianParam.from_value(value))
                elif kind == "set_pose":
                    nuxel.pos = np.asarray(operation["pos"], dtype=float)
                    nuxel.quat = quat_normalize(operation.get("quat", nuxel.quat))
                else:
                    nuxel.lin_vel = np.asarray(operation.get("lin", nuxel.lin_vel), dtype=float)
                    nuxel.ang_vel = np.asarray(operation.get("ang", nuxel.ang_vel), dtype=float)
            elif kind == "add_body":
                self.bodies.append(NuxelBody.from_dict(operation["body"]))
            elif kind == "remove_body":
                self.get_body(operation["body_id"])
                self.bodies = [body for body in self.bodies if body.id != operation["body_id"]]
            elif kind == "add_interaction":
                self.interactions.append(interaction_from_dict(operation["interaction"]))
            else:
                raise ValueError(f"unknown op {kind}")
        return self.compute_diagnostics()
