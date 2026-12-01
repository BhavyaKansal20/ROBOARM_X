from __future__ import annotations

from abc import ABC, abstractmethod

from roboarm_x.robotics.robot_model import JointState, RobotModel


class RobotBackend(ABC):
    """Common command/state interface for simulation and real robot backends."""

    def __init__(self, robot: RobotModel) -> None:
        self.robot = robot
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    @abstractmethod
    def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def step(self, steps: int = 1) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_joint_targets(self, targets: tuple[float, ...] | list[float]) -> None:
        raise NotImplementedError

    @abstractmethod
    def read_joint_states(self) -> tuple[JointState, ...]:
        raise NotImplementedError

    @abstractmethod
    def set_gripper(self, opened: bool) -> None:
        raise NotImplementedError

    @abstractmethod
    def emergency_stop(self) -> None:
        raise NotImplementedError


class SimulationBackend(RobotBackend):
    @abstractmethod
    def render(self, width: int, height: int):
        raise NotImplementedError
