from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite

from roboarm_x.config.robot_specs import JointSpec


class RobotComponent(ABC):
    """Abstract base for physical components belonging to a robot."""

    def __init__(self, name: str, mass: float) -> None:
        if not name.strip() or not isfinite(mass) or mass <= 0:
            raise ValueError("A component needs a name and positive finite mass.")
        self._name = name
        self._mass = float(mass)

    @property
    def name(self) -> str:
        return self._name

    @property
    def mass(self) -> float:
        return self._mass

    @abstractmethod
    def component_type(self) -> str:
        raise NotImplementedError


class RobotLink(RobotComponent):
    def __init__(self, name: str, mass: float, length: float) -> None:
        super().__init__(name, mass)
        if not isfinite(length) or length <= 0:
            raise ValueError("Link length must be positive and finite.")
        self._length = float(length)

    @property
    def length(self) -> float:
        return self._length

    def component_type(self) -> str:
        return "link"


class Joint(ABC):
    """Abstract joint interface; angles are radians and prismatic values metres."""

    def __init__(self, spec: JointSpec) -> None:
        self._spec = spec
        self._position = 0.0
        self._target = 0.0

    @property
    def spec(self) -> JointSpec:
        return self._spec

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def position(self) -> float:
        return self._position

    @property
    def target(self) -> float:
        return self._target

    def set_position(self, value: float) -> None:
        self._position = self._validate(value)

    def set_target(self, value: float) -> None:
        self._target = self._validate(value)

    def _validate(self, value: float) -> float:
        if not isfinite(float(value)):
            raise ValueError(f"{self.name} value must be finite.")
        if not self._spec.lower <= float(value) <= self._spec.upper:
            raise ValueError(f"{self.name} value violates its joint limits.")
        return float(value)

    @abstractmethod
    def motion_type(self) -> str:
        raise NotImplementedError


class RevoluteJoint(Joint):
    def motion_type(self) -> str:
        return "rotation"


class PrismaticJoint(Joint):
    def motion_type(self) -> str:
        return "translation"


class JointFactory:
    @staticmethod
    def create(spec: JointSpec) -> Joint:
        if spec.kind == "revolute":
            return RevoluteJoint(spec)
        if spec.kind == "prismatic":
            return PrismaticJoint(spec)
        raise ValueError(f"Unsupported joint kind: {spec.kind}")
