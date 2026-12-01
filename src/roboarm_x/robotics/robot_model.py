from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.robotics.components import Joint, JointFactory, RobotLink


@dataclass(frozen=True, slots=True)
class JointState:
    name: str
    position: float
    velocity: float
    effort: float


class RobotModel:
    """Validated, encapsulated robot composed of links and polymorphic joints."""

    def __init__(self, spec: RobotSpec) -> None:
        self._spec = spec
        self._joints: tuple[Joint, ...] = tuple(JointFactory.create(item) for item in spec.joints)
        self._links: tuple[RobotLink, ...] = tuple(
            RobotLink(f"link_{index + 1}", item.mass, item.link_length)
            for index, item in enumerate(spec.joints)
        )
        self._enabled = True

    @property
    def spec(self) -> RobotSpec:
        return self._spec

    @property
    def dof(self) -> int:
        return len(self._joints)

    @property
    def joints(self) -> tuple[Joint, ...]:
        return self._joints

    @property
    def links(self) -> tuple[RobotLink, ...]:
        return self._links

    @property
    def joint_positions(self) -> tuple[float, ...]:
        return tuple(joint.position for joint in self._joints)

    @property
    def joint_targets(self) -> tuple[float, ...]:
        return tuple(joint.target for joint in self._joints)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def set_joint_target(self, index: int, value: float) -> None:
        if not 0 <= index < self.dof:
            raise IndexError(f"Joint index {index} is outside the robot's DOF range.")
        self._joints[index].set_target(value)

    def set_joint_targets(self, values: tuple[float, ...] | list[float]) -> None:
        if len(values) != self.dof:
            raise ValueError(f"Expected {self.dof} joint targets, received {len(values)}.")
        checked: list[float] = []
        for joint, value in zip(self._joints, values):
            numeric = float(value)
            if not isfinite(numeric):
                raise ValueError(f"{joint.name} target must be finite.")
            if not joint.spec.lower <= numeric <= joint.spec.upper:
                raise ValueError(f"{joint.name} target violates its joint limits.")
            checked.append(numeric)
        for joint, value in zip(self._joints, checked):
            joint.set_target(value)

    def update_positions(self, positions: tuple[float, ...] | list[float]) -> None:
        if len(positions) != self.dof:
            raise ValueError(f"Expected {self.dof} positions, received {len(positions)}.")
        checked: list[float] = []
        for joint, value in zip(self._joints, positions):
            numeric = float(value)
            if not isfinite(numeric):
                raise ValueError(f"{joint.name} position must be finite.")
            if not joint.spec.lower <= numeric <= joint.spec.upper:
                raise ValueError(f"{joint.name} position is outside its joint limits.")
            checked.append(numeric)
        for joint, value in zip(self._joints, checked):
            joint.set_position(value)

    def reset_targets(self) -> None:
        for joint in self._joints:
            joint.set_target(joint.position)

    def joint_limit_degrees(self, index: int) -> tuple[float, float]:
        from math import degrees

        joint = self._spec.joints[index]
        if joint.kind == "prismatic":
            return joint.lower, joint.upper
        return degrees(joint.lower), degrees(joint.upper)
