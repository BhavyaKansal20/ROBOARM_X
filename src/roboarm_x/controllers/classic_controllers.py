from __future__ import annotations

import numpy as np

from roboarm_x.controllers.controller import Controller
from roboarm_x.controllers.pid_controller import PIDController


class PController(PIDController):
    def __init__(self, kp: float = 2.0, output_limit: float = 100.0) -> None:
        super().__init__(kp=kp, ki=0.0, kd=0.0, output_limit=output_limit)


class PIController(PIDController):
    def __init__(
        self,
        kp: float = 2.0,
        ki: float = 0.2,
        output_limit: float = 100.0,
        integral_limit: float = 20.0,
    ) -> None:
        super().__init__(kp=kp, ki=ki, kd=0.0, output_limit=output_limit, integral_limit=integral_limit)


class PDController(PIDController):
    def __init__(self, kp: float = 2.0, kd: float = 0.08, output_limit: float = 100.0) -> None:
        super().__init__(kp=kp, ki=0.0, kd=kd, output_limit=output_limit)


class ComputedTorqueController(Controller):
    """Model-based multi-joint computed-torque controller."""

    def __init__(self, kp: float = 25.0, kd: float = 10.0) -> None:
        if kp < 0 or kd < 0 or not np.isfinite([kp, kd]).all():
            raise ValueError("Computed-torque gains must be finite and non-negative.")
        self.kp = float(kp)
        self.kd = float(kd)

    def compute(
        self,
        reference_position,
        actual_position,
        reference_velocity,
        actual_velocity,
        reference_acceleration,
        mass_matrix,
        coriolis,
        gravity,
        dt: float | None = None,
    ) -> np.ndarray:
        q_ref = np.asarray(reference_position, dtype=float)
        q = np.asarray(actual_position, dtype=float)
        qd_ref = np.asarray(reference_velocity, dtype=float)
        qd = np.asarray(actual_velocity, dtype=float)
        qdd_ref = np.asarray(reference_acceleration, dtype=float)
        matrix = np.asarray(mass_matrix, dtype=float)
        c = np.asarray(coriolis, dtype=float)
        g = np.asarray(gravity, dtype=float)
        count = q.size
        if q.ndim != 1 or any(vector.shape != (count,) for vector in (q_ref, qd_ref, qd, qdd_ref, c, g)):
            raise ValueError("All computed-torque state vectors must have the same one-dimensional size.")
        if matrix.shape != (count, count):
            raise ValueError("Mass matrix dimensions must match the joint-state vectors.")
        if not all(np.all(np.isfinite(value)) for value in (q_ref, q, qd_ref, qd, qdd_ref, matrix, c, g)):
            raise ValueError("Computed-torque inputs must be finite.")
        desired_acceleration = qdd_ref + self.kp * (q_ref - q) + self.kd * (qd_ref - qd)
        return matrix @ desired_acceleration + c + g

    def reset(self) -> None:
        return None
