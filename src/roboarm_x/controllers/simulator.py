from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.controllers.classic_controllers import (
    ComputedTorqueController,
    PController,
    PDController,
    PIController,
)
from roboarm_x.controllers.controller import Controller
from roboarm_x.controllers.pid_controller import PIDController
from roboarm_x.mathematics.kinematics import forward_kinematics


@dataclass(frozen=True, slots=True)
class TrackingExperimentResult:
    """Recorded time-series from a closed-loop controller tracking simulation."""

    controller_name: str
    times: np.ndarray
    target_positions: np.ndarray
    actual_positions: np.ndarray
    joint_errors: np.ndarray
    cartesian_errors: np.ndarray
    control_efforts: np.ndarray
    rms_joint_error: float
    max_joint_error: float
    rms_cartesian_error: float


def build_controller_set(
    kind: str,
    dof: int,
    kp: float = 4.0,
    ki: float = 0.35,
    kd: float = 0.25,
) -> list[Controller] | ComputedTorqueController:
    """Create independent per-joint scalar controllers or a multi-joint computed-torque controller."""
    normalized = kind.strip().upper()
    if normalized == "COMPUTED TORQUE":
        return ComputedTorqueController(kp=max(1.0, kp * 6.0), kd=max(0.5, kd * 12.0))
    if normalized == "P":
        return [PController(kp=kp) for _ in range(dof)]
    if normalized == "PI":
        return [PIController(kp=kp, ki=ki) for _ in range(dof)]
    if normalized == "PD":
        return [PDController(kp=kp, kd=kd) for _ in range(dof)]
    if normalized == "PID":
        return [PIDController(kp=kp, ki=ki, kd=kd) for _ in range(dof)]
    raise ValueError(f"Unsupported controller type: {kind}")


def run_closed_loop_tracking(
    spec: RobotSpec,
    controller_kind: str,
    target_trajectory: np.ndarray,
    initial_positions: tuple[float, ...] | np.ndarray | None = None,
    dt: float = 1.0 / 60.0,
    kp: float = 4.0,
    ki: float = 0.35,
    kd: float = 0.25,
    speed_clamp_ratio: float = 1.0,
    backend=None,
) -> TrackingExperimentResult:
    """Simulate step-by-step closed-loop tracking with speed/angle clamping and error logging."""
    targets = np.asarray(target_trajectory, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != spec.dof or len(targets) < 2:
        raise ValueError(f"Target trajectory must have shape (N, {spec.dof}) with N >= 2.")
    if dt <= 0 or not 0 < speed_clamp_ratio <= 2.0:
        raise ValueError("dt must be positive and speed_clamp_ratio in (0, 2.0].")

    steps = len(targets)
    q = (
        targets[0].copy()
        if initial_positions is None
        else np.asarray(initial_positions, dtype=float).copy()
    )
    qd = np.zeros(spec.dof, dtype=float)

    lower = np.asarray([joint.lower for joint in spec.joints], dtype=float)
    upper = np.asarray([joint.upper for joint in spec.joints], dtype=float)
    max_vel = np.asarray([joint.max_velocity for joint in spec.joints], dtype=float) * speed_clamp_ratio
    max_force = np.asarray([joint.max_force for joint in spec.joints], dtype=float)
    inertia = np.asarray([max(0.25, joint.mass * (joint.link_length**2 + 0.04)) for joint in spec.joints], dtype=float)

    controllers = build_controller_set(controller_kind, spec.dof, kp=kp, ki=ki, kd=kd)
    is_ct = isinstance(controllers, ComputedTorqueController)

    times = np.arange(steps, dtype=float) * dt
    actual_positions = np.zeros_like(targets)
    joint_errors = np.zeros(steps, dtype=float)
    cartesian_errors = np.zeros(steps, dtype=float)
    control_efforts = np.zeros_like(targets)

    # Pre-compute reference velocities and accelerations via central differences for Computed Torque
    qd_ref = np.gradient(targets, dt, axis=0)
    qdd_ref = np.gradient(qd_ref, dt, axis=0)

    if backend is not None and hasattr(backend, "set_joint_positions_direct") and backend.connected:
        backend.set_joint_positions_direct(q.tolist())

    use_pybullet_dynamics = (
        is_ct
        and backend is not None
        and getattr(backend, "connected", False)
        and callable(getattr(backend, "mass_matrix", None))
    )

    for step in range(steps):
        q_ref = np.clip(targets[step], lower, upper)
        actual_positions[step] = q.copy()

        error_vec = q_ref - q
        joint_errors[step] = float(np.linalg.norm(error_vec))
        ee_target = forward_kinematics(spec, q_ref)[:3, 3]
        ee_actual = forward_kinematics(spec, q)[:3, 3]
        cartesian_errors[step] = float(np.linalg.norm(ee_target - ee_actual))

        if is_ct:
            if use_pybullet_dynamics:
                mass_mat = backend.mass_matrix()
                coriolis = backend.coriolis_centrifugal()
                gravity = backend.gravity_compensation()
            else:
                mass_mat = np.diag(inertia)
                coriolis = 0.15 * qd
                gravity = np.zeros(spec.dof, dtype=float)
            effort = controllers.compute(
                q_ref,
                q,
                qd_ref[step],
                qd,
                qdd_ref[step],
                mass_mat,
                coriolis,
                gravity,
                dt=dt,
            )
            effort = np.clip(effort, -max_force, max_force)
            control_efforts[step] = effort
            if use_pybullet_dynamics and hasattr(backend, "set_joint_torques"):
                backend.set_joint_torques(effort.tolist())
                backend.step(4)
                states = backend.read_joint_states()
                q = np.asarray([s.position for s in states], dtype=float)
                qd = np.asarray([s.velocity for s in states], dtype=float)
                continue
            # Analytical second-order joint dynamics fallback (when no PyBullet backend attached)
            qdd = (effort - 0.15 * qd) / inertia
            qd = np.clip(qd + qdd * dt, -max_vel, max_vel)
            q = np.clip(q + qd * dt, lower, upper)
        else:
            vel_cmd = np.array(
                [ctrl.compute(float(q_ref[j]), float(q[j]), dt) for j, ctrl in enumerate(controllers)],
                dtype=float,
            )
            # Clamp joint speed and integrate position safely within joint limits
            vel_clamped = np.clip(vel_cmd, -max_vel, max_vel)
            control_efforts[step] = vel_clamped
            qd = vel_clamped
            q = np.clip(q + qd * dt, lower, upper)
            if backend is not None and hasattr(backend, "set_joint_positions_direct") and backend.connected:
                backend.set_joint_positions_direct(q.tolist())

    rms_joint = float(np.sqrt(np.mean(joint_errors**2)))
    max_joint = float(np.max(joint_errors))
    rms_cart = float(np.sqrt(np.mean(cartesian_errors**2)))

    return TrackingExperimentResult(
        controller_name=controller_kind,
        times=times,
        target_positions=targets,
        actual_positions=actual_positions,
        joint_errors=joint_errors,
        cartesian_errors=cartesian_errors,
        control_efforts=control_efforts,
        rms_joint_error=rms_joint,
        max_joint_error=max_joint,
        rms_cartesian_error=rms_cart,
    )
