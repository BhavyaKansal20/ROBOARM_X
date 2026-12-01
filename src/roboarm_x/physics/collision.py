from __future__ import annotations

import numpy as np


class PyBulletCollisionChecker:
    """Callable collision predicate adapter for RRT/RRT* and other planners."""

    def __init__(self, simulation_backend) -> None:
        if not hasattr(simulation_backend, "is_collision_free"):
            raise TypeError("The selected backend does not expose a collision-checking API.")
        self.backend = simulation_backend

    def __call__(self, joint_configuration: np.ndarray) -> bool:
        return self.backend.is_collision_free(np.asarray(joint_configuration, dtype=float).tolist())
