from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass
class PhysicsField:
    scale_ref_m: float = 0.1
    mass_ref_kg: float = 0.5
    gravity_mps2: tuple[float, float, float] = (0.0, 0.0, -9.81)
    env_damping: float = 0.01
    time_ref_s: float | None = None

    def clone(self) -> "PhysicsField":
        obj = object.__new__(PhysicsField)
        obj.scale_ref_m = self.scale_ref_m
        obj.mass_ref_kg = self.mass_ref_kg
        obj.gravity_mps2 = tuple(self.gravity_mps2)
        obj.env_damping = self.env_damping
        obj.time_ref_s = self.time_ref_s
        return obj

    @property
    def characteristic_time_s(self):
        if self.time_ref_s is not None:
            return float(self.time_ref_s)
        gravity = float(np.linalg.norm(self.gravity_mps2))
        return math.sqrt(self.scale_ref_m / gravity) if gravity > 1e-6 else 1.0

    @classmethod
    def earth(cls):
        return cls()

    @classmethod
    def moon(cls):
        return cls(gravity_mps2=(0.0, 0.0, -1.62))

    @classmethod
    def mars(cls):
        return cls(gravity_mps2=(0.0, 0.0, -3.72))

    @classmethod
    def microgravity(cls):
        return cls(gravity_mps2=(0.0, 0.0, 0.0))

    def _scale(self, quantity: str):
        length, mass, time = self.scale_ref_m, self.mass_ref_kg, self.characteristic_time_s
        scales = {
            "length": length, "mass": mass, "time": time, "velocity": length / time,
            "angular_velocity": 1 / time, "acceleration": length / time**2,
            "force": mass * length / time**2, "torque": mass * length**2 / time**2,
            "stiffness": mass / time**2, "compliance": time**2 / mass,
        }
        if quantity not in scales:
            raise ValueError(f"unknown physical quantity {quantity}")
        return scales[quantity]

    def nondimensionalize(self, value: Any, quantity: str):
        scale = self._scale(quantity)
        return np.asarray(value) / scale if isinstance(value, (list, tuple, np.ndarray)) else value / scale

    def redimensionalize(self, value: Any, quantity: str):
        scale = self._scale(quantity)
        return np.asarray(value) * scale if isinstance(value, (list, tuple, np.ndarray)) else value * scale

    def to_dict(self):
        return {
            "scale_ref_m": self.scale_ref_m,
            "mass_ref_kg": self.mass_ref_kg,
            "gravity_mps2": list(self.gravity_mps2),
            "env_damping": self.env_damping,
            "time_ref_s": self.time_ref_s,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            float(data.get("scale_ref_m", 0.1)), float(data.get("mass_ref_kg", 0.5)),
            tuple(float(value) for value in data.get("gravity_mps2", (0, 0, -9.81))),
            float(data.get("env_damping", 0.01)), data.get("time_ref_s"),
        )
