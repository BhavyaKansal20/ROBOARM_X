from xml.etree import ElementTree

from roboarm_x.config.robot_specs import industrial_6dof, redundant_7dof, custom_n_dof
from roboarm_x.robotics.urdf_generator import build_robot_urdf


def test_generated_urdf_contains_all_arm_joints_and_gripper(tmp_path):
    path = build_robot_urdf(industrial_6dof(), tmp_path / "arm.urdf")
    root = ElementTree.parse(path).getroot()
    joints = root.findall("joint")
    arm_joints = [joint for joint in joints if joint.attrib["name"].startswith("joint_")]
    gripper_joints = [joint for joint in joints if joint.attrib["name"].startswith("gripper_")]
    assert len(arm_joints) == 6
    assert len(gripper_joints) == 2


def test_generated_urdf_supports_redundant_and_custom_robots(tmp_path):
    for spec in (redundant_7dof(), custom_n_dof(10)):
        path = build_robot_urdf(spec, tmp_path / f"{spec.dof}.urdf")
        root = ElementTree.parse(path).getroot()
        arm_joints = [joint for joint in root.findall("joint") if joint.attrib["name"].startswith("joint_")]
        assert len(arm_joints) == spec.dof


def test_generated_urdf_has_no_gripper_when_disabled(tmp_path):
    from dataclasses import replace

    spec = replace(industrial_6dof(), has_dual_jaw_gripper=False)
    path = build_robot_urdf(spec, tmp_path / "no_gripper.urdf")
    root = ElementTree.parse(path).getroot()
    assert not any(joint.attrib["name"].startswith("gripper_") for joint in root.findall("joint"))
