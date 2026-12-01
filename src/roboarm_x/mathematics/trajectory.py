from __future__ import annotations

import numpy as np


def quintic_trajectory(
    start: float,
    end: float,
    duration: float,
    sample_count: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-velocity/zero-acceleration quintic trajectory with analytic derivatives."""
    if duration <= 0:
        raise ValueError("Trajectory duration must be positive.")
    if sample_count < 2:
        raise ValueError("At least two samples are required.")
    time = np.linspace(0.0, duration, sample_count)
    tau = time / duration
    delta = end - start
    blend = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    blend_velocity = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / duration
    blend_acceleration = (60 * tau - 180 * tau**2 + 120 * tau**3) / duration**2
    position = start + delta * blend
    velocity = delta * blend_velocity
    acceleration = delta * blend_acceleration
    return time, position, velocity, acceleration


def damped_least_squares(jacobian: np.ndarray, error: np.ndarray, damping: float = 0.05) -> np.ndarray:
    """Numerically stable damped least-squares inverse-kinematics increment."""
    matrix = np.asarray(jacobian, dtype=float)
    vector = np.asarray(error, dtype=float)
    if matrix.ndim != 2 or vector.ndim != 1 or matrix.shape[0] != vector.shape[0]:
        raise ValueError("Jacobian and task-space error dimensions do not match.")
    if damping <= 0:
        raise ValueError("Damping must be positive.")
    identity = np.eye(matrix.shape[0])
    return matrix.T @ np.linalg.solve(matrix @ matrix.T + damping**2 * identity, vector)
