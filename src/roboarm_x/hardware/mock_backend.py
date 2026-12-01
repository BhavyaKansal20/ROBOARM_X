from __future__ import annotations

import numpy as np

from roboarm_x.hardware.robot_backend import RobotBackend
from roboarm_x.robotics.robot_model import JointState


class MockRobotBackend(RobotBackend):
    """Deterministic hardware stand-in for testing command and telemetry contracts."""

    def __init__(self, robot, response_fraction: float = 0.2) -> None:
        super().__init__(robot)
        if not 0 < response_fraction <= 1:
            raise ValueError("response_fraction must be in (0, 1].")
        self.response_fraction = response_fraction
        self._positions = np.asarray(robot.joint_positions, dtype=float)
        self._targets = np.asarray(robot.joint_targets, dtype=float)
        self._gripper_open = False
        self._stopped = False

    def connect(self) -> None:
        self._connected = True
        self._stopped = False

    def disconnect(self) -> None:
        self._connected = False

    def step(self, steps: int = 1) -> None:
        if not self.connected or self._stopped:
            return
        for _ in range(max(1, int(steps))):
            self._positions += (self._targets - self._positions) * self.response_fraction
        self.robot.update_positions(self._positions.tolist())

    def set_joint_targets(self, targets: tuple[float, ...] | list[float]) -> None:
        self.robot.set_joint_targets(targets)
        self._targets = np.asarray(self.robot.joint_targets, dtype=float)
        if self._stopped:
            self._targets = self._positions.copy()

    def read_joint_states(self) -> tuple[JointState, ...]:
        return tuple(
            JointState(joint.name, float(position), 0.0, 0.0)
            for joint, position in zip(self.robot.spec.joints, self._positions)
        )

    def set_gripper(self, opened: bool) -> None:
        self._gripper_open = bool(opened)

    def emergency_stop(self) -> None:
        self._stopped = True
        self._targets = self._positions.copy()

    def resume(self) -> None:
        self._stopped = False

    @property
    def gripper_open(self) -> bool:
        return self._gripper_open

    def read_gripper_opening(self) -> float:
        return 1.0 if self._gripper_open else 0.0

    def get_demo_objects(self) -> list[dict]:
        return []
