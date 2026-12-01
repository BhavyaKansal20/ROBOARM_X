import numpy as np
import pytest

from roboarm_x.config.robot_specs import industrial_6dof, two_link_arm
from roboarm_x.mathematics.kinematics import (
    forward_kinematics,
    geometric_jacobian,
    inverse_kinematics_2link,
    numerical_inverse_kinematics,
)


def test_forward_kinematics_uses_link_lengths_at_zero_pose():
    spec = two_link_arm()
    pose = forward_kinematics(spec, [0.0, 0.0])
    assert pose[0, 3] == pytest.approx(0.65)
    assert pose[2, 3] == pytest.approx(0.22)


def test_geometric_jacobian_matches_finite_difference_position_columns():
    spec = two_link_arm()
    q = np.array([0.25, -0.45])
    analytic = geometric_jacobian(spec, q)[:3, :]
    epsilon = 1e-6
    numerical = np.zeros((3, spec.dof))
    for index in range(spec.dof):
        perturbed = q.copy()
        perturbed[index] += epsilon
        numerical[:, index] = (
            forward_kinematics(spec, perturbed)[:3, 3]
            - forward_kinematics(spec, q)[:3, 3]
        ) / epsilon
    assert np.allclose(analytic, numerical, atol=1e-5)


def test_analytical_two_link_ik_reaches_target():
    spec = two_link_arm()
    q = inverse_kinematics_2link(0.42, 0.20, 0.35, 0.30, elbow_up=True)
    pose = forward_kinematics(spec, q)
    assert pose[0, 3] == pytest.approx(0.42, abs=1e-6)
    assert pose[1, 3] == pytest.approx(0.20, abs=1e-6)


def test_analytical_two_link_ik_rejects_unreachable_target():
    with pytest.raises(ValueError):
        inverse_kinematics_2link(2.0, 2.0, 0.3, 0.2)


def test_numerical_ik_converges_to_reachable_planar_pose():
    spec = two_link_arm()
    target = forward_kinematics(spec, [0.35, -0.60])[:3, 3]
    result = numerical_inverse_kinematics(spec, target)
    assert result.success
    assert result.position_error < 1e-4


def test_kinematics_rejects_out_of_limits():
    with pytest.raises(ValueError):
        forward_kinematics(industrial_6dof(), [0, 0, 0, 0, 0, 5])


def test_full_pose_ik_returns_exact_target_for_current_configuration():
    from roboarm_x.mathematics.kinematics import numerical_inverse_kinematics_pose

    spec = industrial_6dof()
    target = forward_kinematics(spec, [0.0] * spec.dof)
    result = numerical_inverse_kinematics_pose(spec, target)
    assert result.success
    assert result.position_error < 1e-6
    assert result.orientation_error < 1e-6


def test_full_pose_ik_rejects_invalid_rotation_matrix():
    from roboarm_x.mathematics.kinematics import numerical_inverse_kinematics_pose

    target = np.eye(4)
    target[0, 0] = 2.0
    with pytest.raises(ValueError):
        numerical_inverse_kinematics_pose(industrial_6dof(), target)


def test_full_pose_ik_converges_from_neutral_to_nearby_pose():
    from roboarm_x.mathematics.kinematics import numerical_inverse_kinematics_pose

    spec = industrial_6dof()
    target = forward_kinematics(spec, [0.05, -0.08, 0.10, 0.10, 0.08, -0.10])
    result = numerical_inverse_kinematics_pose(spec, target, max_iterations=700)
    assert result.success
    assert result.position_error < 1e-4
    assert result.orientation_error < 1e-3
