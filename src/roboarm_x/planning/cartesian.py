from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.mathematics.kinematics import (
    forward_kinematics,
    inverse_kinematics_2link,
    numerical_inverse_kinematics,
)


@dataclass(frozen=True, slots=True)
class CartesianPathResult:
    """Solved joint-space trajectory and reachability metrics for a Cartesian path."""

    joint_waypoints: np.ndarray
    target_positions: np.ndarray
    achieved_positions: np.ndarray
    position_errors: np.ndarray
    max_position_error: float
    all_reachable: bool


def cartesian_line_path(
    start_xyz: tuple[float, float, float] | np.ndarray,
    end_xyz: tuple[float, float, float] | np.ndarray,
    sample_count: int = 60,
) -> np.ndarray:
    """Generate a smooth-interpolated straight-line 3D end-effector path."""
    if sample_count < 2:
        raise ValueError("Line path requires at least 2 waypoints.")
    start = np.asarray(start_xyz, dtype=float)
    end = np.asarray(end_xyz, dtype=float)
    if start.shape != (3,) or end.shape != (3,) or not (np.all(np.isfinite(start)) and np.all(np.isfinite(end))):
        raise ValueError("Start and end points must be finite 3D vectors.")
    tau = np.linspace(0.0, 1.0, sample_count)
    # Quintic time-scaling along the straight line for smooth acceleration/deceleration
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return start[None, :] + s[:, None] * (end - start)[None, :]


def cartesian_circle_path(
    center_xyz: tuple[float, float, float] | np.ndarray,
    radius: float,
    plane: str = "XY",
    sample_count: int = 90,
    revolutions: float = 1.0,
) -> np.ndarray:
    """Generate a closed or multi-turn circular end-effector path in XY, XZ, or YZ."""
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Circle radius must be positive and finite.")
    if sample_count < 8:
        raise ValueError("Circle path requires at least 8 waypoints.")
    if revolutions <= 0 or not np.isfinite(revolutions):
        raise ValueError("Revolutions must be positive and finite.")
    center = np.asarray(center_xyz, dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("Circle center must be a finite 3D vector.")

    plane_key = plane.upper().strip()
    if plane_key not in ("XY", "XZ", "YZ"):
        raise ValueError("Plane must be one of 'XY', 'XZ', or 'YZ'.")

    angles = np.linspace(0.0, 2.0 * np.pi * revolutions, sample_count)
    u = radius * np.cos(angles)
    v = radius * np.sin(angles)
    points = np.repeat(center[None, :], sample_count, axis=0)
    if plane_key == "XY":
        points[:, 0] += u
        points[:, 1] += v
    elif plane_key == "XZ":
        points[:, 0] += u
        points[:, 2] += v
    else:
        points[:, 1] += u
        points[:, 2] += v
    return points


def _is_planar_2r(spec: RobotSpec) -> bool:
    return (
        spec.dof == 2
        and all(joint.kind == "revolute" for joint in spec.joints)
        and all(np.allclose(joint.axis, (0.0, 0.0, 1.0), atol=1e-6) for joint in spec.joints)
    )


def solve_cartesian_path(
    spec: RobotSpec,
    waypoints_xyz: np.ndarray,
    initial_positions: tuple[float, ...] | np.ndarray | None = None,
    tolerance: float = 0.012,
    prefer_analytical_2link: bool = True,
) -> CartesianPathResult:
    """Convert 3D Cartesian waypoints into continuous joint configurations via IK."""
    targets = np.asarray(waypoints_xyz, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 3 or len(targets) < 1:
        raise ValueError("Waypoints must have shape (N, 3) with N >= 1.")
    if tolerance <= 0:
        raise ValueError("Reachability tolerance must be positive.")

    q_current = (
        np.zeros(spec.dof, dtype=float)
        if initial_positions is None
        else np.asarray(initial_positions, dtype=float).copy()
    )
    planar_2r = prefer_analytical_2link and _is_planar_2r(spec)

    joint_path = np.zeros((len(targets), spec.dof), dtype=float)
    achieved = np.zeros((len(targets), 3), dtype=float)
    errors = np.zeros(len(targets), dtype=float)

    for index, target in enumerate(targets):
        solved = None
        if planar_2r and abs(target[2] - 0.22) <= 1e-3:
            l1, l2 = spec.joints[0].link_length, spec.joints[1].link_length
            candidates: list[np.ndarray] = []
            for elbow_up in (True, False):
                try:
                    q1, q2 = inverse_kinematics_2link(float(target[0]), float(target[1]), l1, l2, elbow_up=elbow_up)
                except ValueError:
                    continue
                if (
                    spec.joints[0].lower <= q1 <= spec.joints[0].upper
                    and spec.joints[1].lower <= q2 <= spec.joints[1].upper
                ):
                    candidates.append(np.array([q1, q2], dtype=float))
            if candidates:
                solved = min(candidates, key=lambda c: float(np.linalg.norm(c - q_current)))

        if solved is None:
            ik = numerical_inverse_kinematics(
                spec,
                target,
                initial_positions=q_current,
                damping=0.035,
                tolerance=min(1e-4, tolerance * 0.2),
                max_iterations=220,
                step_gain=0.75,
            )
            solved = np.asarray(ik.positions, dtype=float)

        q_current = solved
        joint_path[index] = solved
        pose = forward_kinematics(spec, solved)
        achieved[index] = pose[:3, 3]
        errors[index] = float(np.linalg.norm(target - achieved[index]))

    max_err = float(np.max(errors))
    return CartesianPathResult(
        joint_waypoints=joint_path,
        target_positions=targets,
        achieved_positions=achieved,
        position_errors=errors,
        max_position_error=max_err,
        all_reachable=bool(max_err <= tolerance),
    )
