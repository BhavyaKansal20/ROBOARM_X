import pytest

from roboarm_x.config.robot_specs import (
    custom_n_dof,
    industrial_6dof,
    redundant_7dof,
    scara_4dof,
)
from roboarm_x.robotics.components import PrismaticJoint, RevoluteJoint
from roboarm_x.robotics.robot_model import RobotModel


def test_factory_robot_configurations_have_expected_dof():
    assert industrial_6dof().dof == 6
    assert redundant_7dof().dof == 7
    assert custom_n_dof(9).dof == 9
    assert scara_4dof().dof == 4


def test_robot_model_uses_joint_polymorphism():
    model = RobotModel(scara_4dof())
    assert isinstance(model.joints[0], RevoluteJoint)
    assert isinstance(model.joints[2], PrismaticJoint)
    assert model.joints[0].motion_type() == "rotation"
    assert model.joints[2].motion_type() == "translation"


def test_joint_limits_are_enforced():
    model = RobotModel(industrial_6dof())
    with pytest.raises(ValueError):
        model.set_joint_target(1, 9.0)


def test_set_joint_targets_is_atomic_on_invalid_input():
    model = RobotModel(industrial_6dof())
    before = model.joint_targets
    with pytest.raises(ValueError):
        model.set_joint_targets([0.2, 0.2, 0.2, 0.2, 0.2, 10.0])
    assert model.joint_targets == before


def test_custom_dof_rejects_out_of_range_values():
    with pytest.raises(ValueError):
        custom_n_dof(13)


def test_joint_axis_is_normalized():
    from roboarm_x.config.robot_specs import JointSpec

    joint = JointSpec("normalised", "revolute", (0, 0, 5), -1, 1, 0.2)
    assert joint.axis == (0.0, 0.0, 1.0)


def test_joint_spec_rejects_nan():
    from roboarm_x.config.robot_specs import JointSpec

    with pytest.raises(ValueError):
        JointSpec("invalid", "revolute", (0, 0, 1), -1, 1, float("nan"))
