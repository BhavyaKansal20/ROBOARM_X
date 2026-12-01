import numpy as np
import pytest

from roboarm_x.config.robot_specs import (
    custom_n_dof,
    industrial_6dof,
    redundant_7dof,
    scara_4dof,
    two_link_arm,
)
from roboarm_x.controllers.simulator import run_closed_loop_tracking
from roboarm_x.hardware.pybullet_backend import PyBulletBackend
from roboarm_x.mathematics.kinematics import forward_kinematics
from roboarm_x.planning.cartesian import (
    cartesian_circle_path,
    cartesian_line_path,
    solve_cartesian_path,
)
from roboarm_x.robotics.robot_model import RobotModel
from roboarm_x.visualization.mesh_factory import build_robot_meshes


def test_cartesian_line_and_circle_paths_have_expected_geometry():
    line = cartesian_line_path((0.2, -0.1, 0.22), (0.4, 0.2, 0.22), sample_count=25)
    assert line.shape == (25, 3)
    assert np.allclose(line[0], [0.2, -0.1, 0.22])
    assert np.allclose(line[-1], [0.4, 0.2, 0.22])

    circle = cartesian_circle_path((0.35, 0.0, 0.22), radius=0.08, plane="XY", sample_count=40)
    assert circle.shape == (40, 3)
    radii = np.linalg.norm(circle[:, :2] - np.array([0.35, 0.0]), axis=1)
    assert np.allclose(radii, 0.08, atol=1e-10)
    assert np.allclose(circle[:, 2], 0.22)


def test_solve_cartesian_path_uses_2r_analytical_and_6dof_ik():
    spec_2r = two_link_arm()
    pts = cartesian_line_path((0.45, -0.10, 0.22), (0.35, 0.20, 0.22), sample_count=15)
    res_2r = solve_cartesian_path(spec_2r, pts)
    assert res_2r.all_reachable
    assert res_2r.max_position_error < 1e-4

    spec_6 = industrial_6dof()
    start_pose = forward_kinematics(spec_6, [0.1, -0.9, 0.8, 0.0, 0.4, 0.0])[:3, 3]
    circle = cartesian_circle_path(start_pose, radius=0.05, plane="XZ", sample_count=16)
    res_6 = solve_cartesian_path(spec_6, circle, initial_positions=[0.1, -0.9, 0.8, 0.0, 0.4, 0.0])
    assert res_6.joint_waypoints.shape == (16, 6)
    assert res_6.all_reachable


@pytest.mark.parametrize("controller_kind", ["P", "PI", "PD", "PID", "Computed Torque"])
def test_closed_loop_tracking_converges_for_all_controllers(controller_kind):
    spec = two_link_arm()
    goal = np.array([0.45, -0.50])
    target_traj = np.repeat(goal[None, :], 140, axis=0)
    res = run_closed_loop_tracking(
        spec=spec,
        controller_kind=controller_kind,
        target_trajectory=target_traj,
        initial_positions=[0.0, 0.0],
        kp=5.0,
        ki=0.5,
        kd=0.35,
    )
    assert res.actual_positions.shape == (140, 2)
    assert res.joint_errors[-1] < res.joint_errors[0]
    assert np.all(np.isfinite(res.cartesian_errors))


def test_cad_mesh_factory_builds_valid_geometry_for_all_topologies():
    for spec in (industrial_6dof(), redundant_7dof(), two_link_arm(), scara_4dof(), custom_n_dof(5)):
        meshes = build_robot_meshes(spec)
        assert meshes.base.vertex_count > 100
        assert len(meshes.links) == spec.dof
        for link in meshes.links:
            packed = link.packed_interleaved()
            assert packed.ndim == 2 and packed.shape[1] == 9
            assert np.all(np.isfinite(packed))
            norms = np.linalg.norm(link.normals, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-3)
        if spec.has_dual_jaw_gripper:
            assert meshes.gripper is not None
            assert meshes.gripper.gear_left.vertex_count > 50
            assert meshes.gripper.jaw_right.vertex_count > 20


def test_pybullet_backend_supports_direct_pose_gripper_and_demo_objects():
    robot = RobotModel(industrial_6dof())
    backend = PyBulletBackend(robot)
    backend.connect()
    try:
        target = [0.2, -0.8, 0.7, 0.0, 0.3, 0.0]
        backend.set_joint_positions_direct(target)
        states = backend.read_joint_states()
        assert np.allclose([s.position for s in states], target, atol=1e-4)

        backend.set_gripper(True)
        backend.step(40)
        assert backend.read_gripper_opening() > 0.4

        objs = backend.get_demo_objects()
        assert len(objs) == 1
        assert len(objs[0]["position"]) == 3
    finally:
        backend.disconnect()
