from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.mathematics.kinematics import forward_kinematics, geometric_jacobian


@dataclass(frozen=True, slots=True)
class SingularityMetrics:
    singular_values: tuple[float, ...]
    rank: int
    condition_number: float
    is_singular: bool


def analyse_singularity(jacobian: np.ndarray, threshold: float = 1e-4) -> SingularityMetrics:
    matrix = np.asarray(jacobian, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) == 0 or not np.all(np.isfinite(matrix)):
        raise ValueError("Jacobian must be a finite, non-empty matrix.")
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("Singularity threshold must be positive and finite.")
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular_values > threshold))
    smallest = float(singular_values[-1])
    condition = float("inf") if smallest <= threshold else float(singular_values[0] / smallest)
    return SingularityMetrics(
        singular_values=tuple(float(value) for value in singular_values),
        rank=rank,
        condition_number=condition,
        is_singular=rank < min(matrix.shape),
    )


def null_space_projector(jacobian: np.ndarray, damping: float = 1e-5) -> np.ndarray:
    matrix = np.asarray(jacobian, dtype=float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError("Jacobian must be a finite matrix.")
    if damping <= 0:
        raise ValueError("Damping must be positive.")
    task_identity = np.eye(matrix.shape[0])
    damped_inverse = matrix.T @ np.linalg.solve(
        matrix @ matrix.T + damping**2 * task_identity, task_identity
    )
    return np.eye(matrix.shape[1]) - damped_inverse @ matrix


def null_space_velocity(
    jacobian: np.ndarray,
    secondary_velocity: np.ndarray,
    damping: float = 1e-5,
) -> np.ndarray:
    secondary = np.asarray(secondary_velocity, dtype=float)
    matrix = np.asarray(jacobian, dtype=float)
    if secondary.shape != (matrix.shape[1],) or not np.all(np.isfinite(secondary)):
        raise ValueError("Secondary velocity must match the Jacobian's joint dimension.")
    return null_space_projector(matrix, damping) @ secondary


def sample_workspace(
    spec: RobotSpec,
    sample_count: int = 2000,
    seed: int | None = 7,
) -> np.ndarray:
    if sample_count < 1:
        raise ValueError("Workspace sample_count must be positive.")
    lower = np.asarray([joint.lower for joint in spec.joints], dtype=float)
    upper = np.asarray([joint.upper for joint in spec.joints], dtype=float)
    generator = np.random.default_rng(seed)
    configurations = generator.uniform(lower, upper, size=(sample_count, spec.dof))
    return np.asarray(
        [forward_kinematics(spec, configuration)[:3, 3] for configuration in configurations],
        dtype=float,
    )


def evaluate_robot_configuration(spec: RobotSpec, joint_positions) -> SingularityMetrics:
    return analyse_singularity(geometric_jacobian(spec, joint_positions))
