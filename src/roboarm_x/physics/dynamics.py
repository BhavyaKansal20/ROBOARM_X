from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class DynamicsSnapshot:
    mass_matrix: np.ndarray
    coriolis_centrifugal: np.ndarray
    gravity: np.ndarray
    inverse_dynamics_torque: np.ndarray


class PyBulletDynamicsAnalyzer:
    """Collect physically computed joint-space dynamics from a PyBullet backend."""

    def __init__(self, backend) -> None:
        required = ("mass_matrix", "coriolis_centrifugal", "gravity_compensation", "inverse_dynamics")
        missing = [name for name in required if not callable(getattr(backend, name, None))]
        if missing:
            raise TypeError(f"Backend is missing dynamics methods: {', '.join(missing)}")
        self.backend = backend

    def evaluate(
        self,
        desired_accelerations: tuple[float, ...] | np.ndarray,
        desired_velocities: tuple[float, ...] | np.ndarray | None = None,
    ) -> DynamicsSnapshot:
        mass = np.asarray(self.backend.mass_matrix(), dtype=float)
        coriolis = np.asarray(self.backend.coriolis_centrifugal(), dtype=float)
        gravity = np.asarray(self.backend.gravity_compensation(), dtype=float)
        torque = np.asarray(
            self.backend.inverse_dynamics(desired_accelerations, desired_velocities), dtype=float
        )
        dof = torque.size
        if mass.shape != (dof, dof) or coriolis.shape != (dof,) or gravity.shape != (dof,):
            raise RuntimeError("Dynamics backend returned inconsistent dimensions.")
        if not all(np.all(np.isfinite(value)) for value in (mass, coriolis, gravity, torque)):
            raise RuntimeError("Dynamics backend returned non-finite values.")
        for array in (mass, coriolis, gravity, torque):
            array.setflags(write=False)
        return DynamicsSnapshot(mass, coriolis, gravity, torque)
