from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from typing import Literal

JointKind = Literal["revolute", "prismatic"]


@dataclass(frozen=True, slots=True)
class JointSpec:
    name: str
    kind: JointKind
    axis: tuple[float, float, float]
    lower: float
    upper: float
    link_length: float
    max_velocity: float = 2.0
    max_force: float = 90.0
    mass: float = 1.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Joint name cannot be empty.")
        if self.kind not in ("revolute", "prismatic"):
            raise ValueError(f"Unsupported joint kind: {self.kind}")
        values = (*self.axis, self.lower, self.upper, self.link_length, self.max_velocity, self.max_force, self.mass)
        if not all(isfinite(float(value)) for value in values):
            raise ValueError("Joint parameters must all be finite numbers.")
        if len(self.axis) != 3:
            raise ValueError("Joint axis must be a three-dimensional vector.")
        axis_norm = sqrt(sum(float(value) ** 2 for value in self.axis))
        if axis_norm <= 1e-12:
            raise ValueError("Joint axis must be a non-zero 3D vector.")
        object.__setattr__(self, "axis", tuple(float(value) / axis_norm for value in self.axis))
        if self.lower >= self.upper:
            raise ValueError("Joint lower limit must be less than upper limit.")
        if self.link_length <= 0 or self.max_velocity <= 0 or self.max_force <= 0 or self.mass <= 0:
            raise ValueError("Link length, mass, velocity and force must be positive.")


@dataclass(frozen=True, slots=True)
class RobotSpec:
    name: str
    description: str
    joints: tuple[JointSpec, ...]
    has_dual_jaw_gripper: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Robot name cannot be empty.")
        if not self.joints:
            raise ValueError("A robot must contain at least one joint.")
        if len({joint.name for joint in self.joints}) != len(self.joints):
            raise ValueError("Joint names must be unique.")

    @property
    def dof(self) -> int:
        return len(self.joints)


def industrial_6dof() -> RobotSpec:
    lengths = (0.30, 0.27, 0.23, 0.16, 0.13, 0.10)
    axes = (
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    joints = tuple(
        JointSpec(
            name=f"joint_{index + 1}",
            kind="revolute",
            axis=axes[index],
            lower=-pi if index in (0, 3, 5) else -2.35,
            upper=pi if index in (0, 3, 5) else 2.35,
            link_length=lengths[index],
            max_velocity=2.2 if index < 3 else 3.0,
            max_force=130.0 if index < 3 else 65.0,
            mass=max(0.65, 4.5 - index * 0.58),
        )
        for index in range(6)
    )
    return RobotSpec(
        name="Industrial 6-DOF",
        description="Six-axis articulated industrial-style manipulator with a dual-jaw gripper.",
        joints=joints,
    )


def redundant_7dof() -> RobotSpec:
    base = industrial_6dof()
    lengths = (0.28, 0.25, 0.22, 0.17, 0.14, 0.11, 0.09)
    axes = (
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    joints = tuple(
        JointSpec(
            name=f"joint_{index + 1}",
            kind="revolute",
            axis=axes[index],
            lower=-pi if index in (0, 3, 5, 6) else -2.35,
            upper=pi if index in (0, 3, 5, 6) else 2.35,
            link_length=lengths[index],
            max_velocity=2.3 if index < 3 else 3.0,
            max_force=125.0 if index < 3 else 60.0,
            mass=max(0.55, 4.2 - index * 0.5),
        )
        for index in range(7)
    )
    return RobotSpec(
        name="Redundant 7-DOF",
        description="Seven-axis redundant manipulator for null-space and advanced planning experiments.",
        joints=joints,
        has_dual_jaw_gripper=True,
    )


def custom_n_dof(
    dof: int,
    link_length: float = 0.22,
    joint_kind: JointKind = "revolute",
) -> RobotSpec:
    if not 1 <= dof <= 12:
        raise ValueError("Custom robot DOF must be between 1 and 12.")
    if link_length <= 0.04 or link_length > 1.0:
        raise ValueError("Link length must be in the range (0.04, 1.0] metres.")
    joints: list[JointSpec] = []
    axes = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    for index in range(dof):
        if joint_kind == "prismatic":
            lower, upper = 0.0, min(0.30, link_length)
        else:
            lower, upper = -pi, pi
        joints.append(
            JointSpec(
                name=f"joint_{index + 1}",
                kind=joint_kind,
                axis=axes[index % len(axes)],
                lower=lower,
                upper=upper,
                link_length=link_length,
                max_velocity=1.5 if joint_kind == "prismatic" else 2.5,
                max_force=80.0,
                mass=1.0,
            )
        )
    return RobotSpec(
        name=f"Custom {dof}-DOF",
        description=f"User-configured {dof}-joint serial manipulator.",
        joints=tuple(joints),
    )


def two_link_arm() -> RobotSpec:
    return RobotSpec(
        name="Planar 2-Link Arm",
        description="Compact two-link teaching arm for planar kinematics demonstrations.",
        joints=(
            JointSpec("joint_1", "revolute", (0.0, 0.0, 1.0), -pi, pi, 0.35, 2.0, 40.0, 1.2),
            JointSpec("joint_2", "revolute", (0.0, 0.0, 1.0), -pi, pi, 0.30, 2.0, 30.0, 0.9),
        ),
    )


def scara_4dof() -> RobotSpec:
    return RobotSpec(
        name="SCARA 4-DOF",
        description="SCARA-style R-R-P-R configuration for pick-and-place studies.",
        joints=(
            JointSpec("joint_1", "revolute", (0.0, 0.0, 1.0), -pi, pi, 0.30, 2.0, 80.0, 2.0),
            JointSpec("joint_2", "revolute", (0.0, 0.0, 1.0), -2.4, 2.4, 0.25, 2.0, 55.0, 1.5),
            JointSpec("joint_3", "prismatic", (0.0, 0.0, -1.0), 0.0, 0.20, 0.18, 0.25, 90.0, 1.0),
            JointSpec("joint_4", "revolute", (0.0, 0.0, 1.0), -pi, pi, 0.12, 3.0, 25.0, 0.6),
        ),
    )
