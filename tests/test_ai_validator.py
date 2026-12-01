import pytest

from roboarm_x.ai.command_validator import CommandValidationError, CommandValidator
from roboarm_x.config.robot_specs import industrial_6dof, scara_4dof
from roboarm_x.robotics.robot_model import RobotModel


def test_revolute_degrees_are_converted_to_radians():
    command = CommandValidator.validate(
        {"action": "set_joint", "joint": 1, "value": 90, "unit": "degrees"},
        RobotModel(industrial_6dof()),
    )
    assert command["value"] == pytest.approx(1.57079632679)


def test_prismatic_millimetres_are_converted_to_metres():
    command = CommandValidator.validate(
        {"action": "set_joint", "joint": 3, "value": 100, "unit": "millimetres"},
        RobotModel(scara_4dof()),
    )
    assert command["value"] == pytest.approx(0.1)


def test_ai_cannot_bypass_joint_limits():
    with pytest.raises(CommandValidationError):
        CommandValidator.validate(
            {"action": "set_joint", "joint": 2, "value": 500, "unit": "degrees"},
            RobotModel(industrial_6dof()),
        )


def test_ai_cannot_issue_unrecognised_actions():
    with pytest.raises(CommandValidationError):
        CommandValidator.validate({"action": "execute_shell"}, RobotModel(industrial_6dof()))
