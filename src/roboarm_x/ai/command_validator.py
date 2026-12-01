from __future__ import annotations

from math import isfinite
from typing import Any

from roboarm_x.robotics.robot_model import RobotModel


class CommandValidationError(ValueError):
    pass


class CommandValidator:
    """Deterministic safety gate between AI-generated JSON and robot commands."""

    ALLOWED_ACTIONS = {"set_joint", "gripper", "reset"}

    @classmethod
    def validate(cls, command: dict[str, Any], robot: RobotModel) -> dict[str, Any]:
        if not isinstance(command, dict):
            raise CommandValidationError("The model response must be a JSON object.")
        action = command.get("action")
        if action not in cls.ALLOWED_ACTIONS:
            raise CommandValidationError("Unsupported action. Allowed: set_joint, gripper, reset.")

        if action == "set_joint":
            joint_number = command.get("joint")
            value = command.get("value")
            unit = command.get("unit", "degrees")
            if not isinstance(joint_number, int) or isinstance(joint_number, bool):
                raise CommandValidationError("Joint must be a 1-based integer.")
            if not 1 <= joint_number <= robot.dof:
                raise CommandValidationError(f"Joint number must be between 1 and {robot.dof}.")
            if not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise CommandValidationError("Joint value must be a finite number.")
            if unit not in ("degrees", "radians", "metres", "millimetres"):
                raise CommandValidationError("Unsupported joint unit.")
            index = joint_number - 1
            joint = robot.spec.joints[index]
            if joint.kind == "revolute":
                if unit not in ("degrees", "radians"):
                    raise CommandValidationError("Revolute joints require degrees or radians.")
                import math

                radians = math.radians(float(value)) if unit == "degrees" else float(value)
                if not joint.lower <= radians <= joint.upper:
                    raise CommandValidationError(
                        f"Requested angle is outside {joint.name}'s joint limits."
                    )
                return {"action": "set_joint", "joint": index, "value": radians}
            if unit not in ("metres", "millimetres"):
                raise CommandValidationError("Prismatic joints require metres or millimetres.")
            metres = float(value) / 1000.0 if unit == "millimetres" else float(value)
            if not joint.lower <= metres <= joint.upper:
                raise CommandValidationError(
                    f"Requested displacement is outside {joint.name}'s joint limits."
                )
            return {"action": "set_joint", "joint": index, "value": metres}

        if action == "gripper":
            state = command.get("state")
            if state not in ("open", "closed"):
                raise CommandValidationError("Gripper state must be 'open' or 'closed'.")
            if not robot.spec.has_dual_jaw_gripper:
                raise CommandValidationError("The selected robot has no gripper.")
            return {"action": "gripper", "state": state}

        return {"action": "reset"}
