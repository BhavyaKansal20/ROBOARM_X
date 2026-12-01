import numpy as np
import pytest

from roboarm_x.mathematics.transforms import dh_transform, forward_kinematics_dh, rotation_matrix
from roboarm_x.mathematics.trajectory import damped_least_squares, quintic_trajectory
from roboarm_x.planning.joint_space import QuinticJointPlanner


def test_rotation_matrix_is_orthonormal():
    matrix = rotation_matrix((0, 0, 1), np.pi / 3)
    assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10)


def test_dh_transform_has_homogeneous_bottom_row():
    matrix = dh_transform(0.2, 0.3, 0.1, 0.4)
    assert np.allclose(matrix[3], [0, 0, 0, 1])


def test_forward_kinematics_identity_for_no_motion():
    matrix = forward_kinematics_dh([(0, 0, 0, 0), (0, 0, 0, 0)])
    assert np.allclose(matrix, np.eye(4))


def test_quintic_profile_has_zero_endpoint_velocity_and_acceleration():
    time, position, velocity, acceleration = quintic_trajectory(0.0, 1.0, 2.0)
    assert position[0] == pytest.approx(0.0)
    assert position[-1] == pytest.approx(1.0)
    assert velocity[0] == pytest.approx(0.0)
    assert velocity[-1] == pytest.approx(0.0)
    assert acceleration[0] == pytest.approx(0.0)
    assert acceleration[-1] == pytest.approx(0.0)


def test_damped_least_squares_solves_basic_system():
    delta = damped_least_squares(np.eye(2), np.array([1.0, -2.0]), damping=1e-6)
    assert np.allclose(delta, [1.0, -2.0], atol=1e-5)


def test_quintic_planner_returns_sample_by_dof_array():
    trajectory = QuinticJointPlanner(duration=3.0, sample_count=51).plan(
        np.array([0.0, 0.0]), np.array([1.0, -0.5])
    )
    assert trajectory.shape == (51, 2)
    assert np.allclose(trajectory[0], [0, 0])
    assert np.allclose(trajectory[-1], [1, -0.5])
