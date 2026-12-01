from __future__ import annotations

from dataclasses import replace

from roboarm_x.config.robot_specs import JointKind, JointSpec, RobotSpec


class RobotBuilder:
    """Fluent builder for individually configured N-DOF serial manipulators."""

    def __init__(self, name: str = "Custom Robot", description: str = "Custom serial manipulator") -> None:
        self._name = name
        self._description = description
        self._joints: list[JointSpec] = []
        self._has_gripper = True

    def add_joint(
        self,
        name: str,
        kind: JointKind = "revolute",
        axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        lower: float = -3.141592653589793,
        upper: float = 3.141592653589793,
        link_length: float = 0.22,
        mass: float = 1.0,
        max_velocity: float = 2.0,
        max_force: float = 80.0,
    ) -> RobotBuilder:
        self._joints.append(
            JointSpec(name, kind, axis, lower, upper, link_length, max_velocity, max_force, mass)
        )
        return self

    def remove_joint(self, index: int) -> RobotBuilder:
        if not 0 <= index < len(self._joints):
            raise IndexError("Joint index is outside the current design.")
        self._joints.pop(index)
        return self

    def update_joint(self, index: int, **changes) -> RobotBuilder:
        if not 0 <= index < len(self._joints):
            raise IndexError("Joint index is outside the current design.")
        allowed = set(JointSpec.__dataclass_fields__)
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"Unknown joint properties: {', '.join(sorted(unknown))}")
        self._joints[index] = replace(self._joints[index], **changes)
        return self

    def set_gripper(self, enabled: bool) -> RobotBuilder:
        self._has_gripper = bool(enabled)
        return self

    def build(self) -> RobotSpec:
        return RobotSpec(self._name, self._description, tuple(self._joints), self._has_gripper)
