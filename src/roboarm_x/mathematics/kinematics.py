from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.mathematics.transforms import homogeneous_transform, rotation_matrix


@dataclass(frozen=True, slots=True)
class IKResult:
    positions: tuple[float, ...]
    success: bool
    position_error: float
    iterations: int
    orientation_error: float = 0.0


def _translation(vector: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    return homogeneous_transform(translation=vector)


def _validate_positions(spec: RobotSpec, joint_positions) -> np.ndarray:
    values = np.asarray(joint_positions, dtype=float)
    if values.shape != (spec.dof,):
        raise ValueError(f"Expected {spec.dof} joint values, received shape {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Joint values must be finite.")
    for value, joint in zip(values, spec.joints):
        if not joint.lower <= value <= joint.upper:
            raise ValueError(f"Joint value for {joint.name} violates its limits.")
    return values


def forward_kinematics(spec: RobotSpec, joint_positions) -> np.ndarray:
    """Compute the tool-flange pose for the same serial geometry used by URDF generation."""
    values = _validate_positions(spec, joint_positions)
    transform = _translation((0.0, 0.0, 0.22))
    for joint, value in zip(spec.joints, values):
        if joint.kind == "revolute":
            transform = transform @ homogeneous_transform(rotation_matrix(joint.axis, value))
        else:
            displacement = np.asarray(joint.axis, dtype=float) * value
            transform = transform @ _translation(displacement)
        transform = transform @ _translation((joint.link_length, 0.0, 0.0))
    return transform


def geometric_jacobian(spec: RobotSpec, joint_positions) -> np.ndarray:
    """Return a 6 x DOF geometric Jacobian in the world frame."""
    values = _validate_positions(spec, joint_positions)
    transform = _translation((0.0, 0.0, 0.22))
    origins: list[np.ndarray] = []
    axes_world: list[np.ndarray] = []
    for joint, value in zip(spec.joints, values):
        origins.append(transform[:3, 3].copy())
        axis_world = transform[:3, :3] @ np.asarray(joint.axis, dtype=float)
        axis_world /= np.linalg.norm(axis_world)
        axes_world.append(axis_world)
        if joint.kind == "revolute":
            transform = transform @ homogeneous_transform(rotation_matrix(joint.axis, value))
        else:
            transform = transform @ _translation(np.asarray(joint.axis, dtype=float) * value)
        transform = transform @ _translation((joint.link_length, 0.0, 0.0))

    end_position = transform[:3, 3]
    jacobian = np.zeros((6, spec.dof), dtype=float)
    for index, joint in enumerate(spec.joints):
        axis = axes_world[index]
        if joint.kind == "revolute":
            jacobian[:3, index] = np.cross(axis, end_position - origins[index])
            jacobian[3:, index] = axis
        else:
            jacobian[:3, index] = axis
    return jacobian


def numerical_inverse_kinematics(
    spec: RobotSpec,
    target_position: tuple[float, float, float] | np.ndarray,
    initial_positions: tuple[float, ...] | np.ndarray | None = None,
    damping: float = 0.04,
    tolerance: float = 1e-4,
    max_iterations: int = 250,
    step_gain: float = 0.7,
) -> IKResult:
    """Solve end-effector position IK using damped least squares and joint-limit clamping."""
    target = np.asarray(target_position, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("Target position must be a finite 3D vector.")
    if damping <= 0 or tolerance <= 0 or max_iterations < 1 or not 0 < step_gain <= 1:
        raise ValueError("Invalid inverse-kinematics solver parameters.")
    q = np.zeros(spec.dof, dtype=float) if initial_positions is None else _validate_positions(spec, initial_positions).copy()
    lower = np.asarray([joint.lower for joint in spec.joints])
    upper = np.asarray([joint.upper for joint in spec.joints])

    for iteration in range(1, max_iterations + 1):
        pose = forward_kinematics(spec, q)
        error = target - pose[:3, 3]
        error_norm = float(np.linalg.norm(error))
        if error_norm <= tolerance:
            return IKResult(tuple(float(value) for value in q), True, error_norm, iteration - 1)
        jacobian = geometric_jacobian(spec, q)[:3, :]
        identity = np.eye(3)
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * identity, error)
        delta = np.clip(delta, -0.20, 0.20)
        q = np.clip(q + step_gain * delta, lower, upper)

    final_error = float(np.linalg.norm(target - forward_kinematics(spec, q)[:3, 3]))
    return IKResult(tuple(float(value) for value in q), final_error <= tolerance, final_error, max_iterations)


def inverse_kinematics_2link(
    x: float,
    y: float,
    link_1: float,
    link_2: float,
    elbow_up: bool = True,
) -> tuple[float, float]:
    """Analytical planar 2R inverse kinematics; raises when the target is unreachable."""
    if link_1 <= 0 or link_2 <= 0:
        raise ValueError("Link lengths must be positive.")
    distance_squared = x * x + y * y
    cosine_q2 = (distance_squared - link_1**2 - link_2**2) / (2 * link_1 * link_2)
    if not -1.0 <= cosine_q2 <= 1.0:
        raise ValueError("Target is outside the two-link arm workspace.")
    sine_magnitude = np.sqrt(max(0.0, 1.0 - cosine_q2**2))
    sine_q2 = sine_magnitude if elbow_up else -sine_magnitude
    q2 = float(np.arctan2(sine_q2, cosine_q2))
    q1 = float(np.arctan2(y, x) - np.arctan2(link_2 * sine_q2, link_1 + link_2 * cosine_q2))
    return q1, q2


def _rotation_error(target_rotation: np.ndarray, current_rotation: np.ndarray) -> np.ndarray:
    relative = target_rotation @ current_rotation.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-9:
        return np.zeros(3, dtype=float)
    sine = float(np.sin(angle))
    if abs(sine) > 1e-7:
        axis = np.array(
            [
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ],
            dtype=float,
        ) / (2.0 * sine)
    else:
        eigenvalues, eigenvectors = np.linalg.eig(relative)
        axis_index = int(np.argmin(np.abs(eigenvalues - 1.0)))
        axis = np.real(eigenvectors[:, axis_index])
        axis /= max(np.linalg.norm(axis), 1e-12)
    return angle * axis


def numerical_inverse_kinematics_pose(
    spec: RobotSpec,
    target_transform: np.ndarray,
    initial_positions: tuple[float, ...] | np.ndarray | None = None,
    damping: float = 0.06,
    position_tolerance: float = 1e-4,
    orientation_tolerance: float = 1e-3,
    max_iterations: int = 500,
    step_gain: float = 0.65,
    orientation_weight: float = 0.65,
) -> IKResult:
    """Solve a full 6D end-effector pose using weighted damped least squares."""
    target = np.asarray(target_transform, dtype=float)
    if target.shape != (4, 4) or not np.all(np.isfinite(target)):
        raise ValueError("Target transform must be a finite 4 x 4 matrix.")
    if not np.allclose(target[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("Target transform has an invalid homogeneous bottom row.")
    target_rotation = target[:3, :3]
    if not np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-5) or np.linalg.det(target_rotation) < 0.999:
        raise ValueError("Target orientation must be a proper rotation matrix.")
    if damping <= 0 or position_tolerance <= 0 or orientation_tolerance <= 0:
        raise ValueError("IK damping and tolerances must be positive.")
    if max_iterations < 1 or not 0 < step_gain <= 1 or orientation_weight <= 0:
        raise ValueError("Invalid pose IK solver parameters.")
    q = np.zeros(spec.dof, dtype=float) if initial_positions is None else _validate_positions(spec, initial_positions).copy()
    lower = np.asarray([joint.lower for joint in spec.joints])
    upper = np.asarray([joint.upper for joint in spec.joints])

    position_error_norm = float("inf")
    orientation_error_norm = float("inf")
    for iteration in range(1, max_iterations + 1):
        current = forward_kinematics(spec, q)
        position_error = target[:3, 3] - current[:3, 3]
        orientation_error = _rotation_error(target_rotation, current[:3, :3])
        position_error_norm = float(np.linalg.norm(position_error))
        orientation_error_norm = float(np.linalg.norm(orientation_error))
        if position_error_norm <= position_tolerance and orientation_error_norm <= orientation_tolerance:
            return IKResult(
                tuple(float(value) for value in q), True, position_error_norm,
                iteration - 1, orientation_error_norm,
            )
        task_error = np.concatenate((position_error, orientation_weight * orientation_error))
        jacobian = geometric_jacobian(spec, q).copy()
        jacobian[3:, :] *= orientation_weight
        identity = np.eye(6)
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * identity, task_error
        )
        delta = np.clip(delta, -0.15, 0.15)
        q = np.clip(q + step_gain * delta, lower, upper)

    final = forward_kinematics(spec, q)
    position_error_norm = float(np.linalg.norm(target[:3, 3] - final[:3, 3]))
    orientation_error_norm = float(np.linalg.norm(_rotation_error(target_rotation, final[:3, :3])))
    success = position_error_norm <= position_tolerance and orientation_error_norm <= orientation_tolerance
    return IKResult(tuple(float(value) for value in q), success, position_error_norm, max_iterations, orientation_error_norm)
