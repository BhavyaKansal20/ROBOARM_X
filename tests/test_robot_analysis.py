import numpy as np

from roboarm_x.config.robot_specs import redundant_7dof, two_link_arm
from roboarm_x.mathematics.kinematics import geometric_jacobian
from roboarm_x.mathematics.robot_analysis import (
    analyse_singularity,
    null_space_projector,
    null_space_velocity,
    sample_workspace,
)


def test_planar_arm_zero_pose_is_singular():
    metrics = analyse_singularity(geometric_jacobian(two_link_arm(), [0.0, 0.0])[:3, :])
    assert metrics.is_singular


def test_redundant_arm_null_space_projector_has_joint_dimension():
    robot = redundant_7dof()
    jacobian = geometric_jacobian(robot, [0.1] * robot.dof)[:3, :]
    projector = null_space_projector(jacobian)
    assert projector.shape == (7, 7)
    assert np.linalg.norm(jacobian @ projector) < 1e-3


def test_null_space_velocity_preserves_task_direction_approximately():
    jacobian = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    secondary = np.array([0.2, -0.1, 0.3])
    velocity = null_space_velocity(jacobian, secondary, damping=1e-6)
    assert np.linalg.norm(jacobian @ velocity) < 1e-5


def test_workspace_sampling_is_reproducible():
    robot = redundant_7dof()
    first = sample_workspace(robot, sample_count=50, seed=42)
    second = sample_workspace(robot, sample_count=50, seed=42)
    assert first.shape == (50, 3)
    assert np.allclose(first, second)
