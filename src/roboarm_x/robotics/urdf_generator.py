from __future__ import annotations

from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent

from roboarm_x.config.robot_specs import RobotSpec


def _inertial(parent: Element, mass: float, length: float, radius: float = 0.035) -> None:
    inertial = SubElement(parent, "inertial")
    SubElement(inertial, "origin", xyz=f"{length / 2:.5f} 0 0", rpy="0 0 0")
    SubElement(inertial, "mass", value=f"{mass:.5f}")
    ixx = max(0.0001, mass * (3 * radius * radius) / 12)
    iyy = max(0.0001, mass * (length * length + 3 * radius * radius) / 12)
    izz = iyy
    SubElement(inertial, "inertia", ixx=f"{ixx:.7f}", ixy="0", ixz="0", iyy=f"{iyy:.7f}", iyz="0", izz=f"{izz:.7f}")


def _link(name: str, mass: float, length: float | None = None) -> Element:
    element = Element("link", name=name)
    if length is None:
        length = 0.12
        visual_origin = "0 0 0.06"
        visual_rpy = "0 0 0"
        visual = SubElement(element, "visual")
        SubElement(visual, "origin", xyz=visual_origin, rpy=visual_rpy)
        SubElement(SubElement(visual, "geometry"), "cylinder", radius="0.075", length="0.12")
        collision = SubElement(element, "collision")
        SubElement(collision, "origin", xyz=visual_origin, rpy=visual_rpy)
        SubElement(SubElement(collision, "geometry"), "cylinder", radius="0.075", length="0.12")
        inertial = SubElement(element, "inertial")
        SubElement(inertial, "origin", xyz=visual_origin, rpy="0 0 0")
        SubElement(inertial, "mass", value=f"{mass:.5f}")
        inertia = max(0.0001, mass * 0.003)
        SubElement(inertial, "inertia", ixx=f"{inertia:.6f}", ixy="0", ixz="0", iyy=f"{inertia:.6f}", iyz="0", izz=f"{inertia:.6f}")
        return element

    _inertial(element, mass, length)
    for tag in ("visual", "collision"):
        geometry_parent = SubElement(element, tag)
        SubElement(geometry_parent, "origin", xyz=f"{length / 2:.5f} 0 0", rpy="0 1.5707963 0")
        SubElement(SubElement(geometry_parent, "geometry"), "cylinder", radius="0.035", length=f"{length:.5f}")
    return element


def build_robot_urdf(spec: RobotSpec, destination: str | Path) -> Path:
    """Generate a valid serial-link URDF from a user-editable RobotSpec."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    robot = Element("robot", name="roboarm_x_robot")
    robot.append(_link("base_link", 8.0))

    for index, joint in enumerate(spec.joints):
        child_name = f"link_{index + 1}"
        robot.append(_link(child_name, joint.mass, joint.link_length))
        joint_element = SubElement(robot, "joint", name=joint.name, type=joint.kind)
        parent_name = "base_link" if index == 0 else f"link_{index}"
        SubElement(joint_element, "parent", link=parent_name)
        SubElement(joint_element, "child", link=child_name)
        origin = "0 0 0.20" if index == 0 else f"{spec.joints[index - 1].link_length:.5f} 0 0"
        SubElement(joint_element, "origin", xyz=origin, rpy="0 0 0")
        axis = " ".join(f"{component:.6f}" for component in joint.axis)
        SubElement(joint_element, "axis", xyz=axis)
        SubElement(
            joint_element,
            "limit",
            lower=f"{joint.lower:.6f}",
            upper=f"{joint.upper:.6f}",
            effort=f"{joint.max_force:.4f}",
            velocity=f"{joint.max_velocity:.4f}",
        )
        SubElement(joint_element, "dynamics", damping="0.08", friction="0.02")

    final_parent = f"link_{spec.dof}"
    tool_link = Element("link", name="tool_flange")
    tool_inertial = SubElement(tool_link, "inertial")
    SubElement(tool_inertial, "origin", xyz="0 0 0")
    SubElement(tool_inertial, "mass", value="0.15")
    SubElement(tool_inertial, "inertia", ixx="0.0001", ixy="0", ixz="0", iyy="0.0001", iyz="0", izz="0.0001")
    tool_visual = SubElement(tool_link, "visual")
    SubElement(SubElement(tool_visual, "geometry"), "box", size="0.08 0.08 0.045")
    tool_collision = SubElement(tool_link, "collision")
    SubElement(SubElement(tool_collision, "geometry"), "box", size="0.08 0.08 0.045")
    robot.append(tool_link)
    fixed = SubElement(robot, "joint", name="tool_mount", type="fixed")
    SubElement(fixed, "parent", link=final_parent)
    SubElement(fixed, "child", link="tool_flange")
    SubElement(fixed, "origin", xyz=f"{spec.joints[-1].link_length:.5f} 0 0")

    if spec.has_dual_jaw_gripper:
        for side, axis in (("left", "0 -1 0"), ("right", "0 1 0")):
            finger_name = f"gripper_{side}_finger"
            finger = Element("link", name=finger_name)
            for tag in ("visual", "collision"):
                shape = SubElement(finger, tag)
                SubElement(shape, "origin", xyz="0.055 0 0", rpy="0 0 0")
                SubElement(SubElement(shape, "geometry"), "box", size="0.11 0.018 0.025")
            finger_inertial = SubElement(finger, "inertial")
            SubElement(finger_inertial, "origin", xyz="0.055 0 0")
            SubElement(finger_inertial, "mass", value="0.12")
            SubElement(finger_inertial, "inertia", ixx="0.0001", ixy="0", ixz="0", iyy="0.0001", iyz="0", izz="0.0001")
            robot.append(finger)
            gripper_joint = SubElement(robot, "joint", name=f"gripper_{side}_joint", type="prismatic")
            SubElement(gripper_joint, "parent", link="tool_flange")
            SubElement(gripper_joint, "child", link=finger_name)
            start_y = -0.035 if side == "left" else 0.035
            SubElement(gripper_joint, "origin", xyz=f"0.035 {start_y:.4f} 0")
            SubElement(gripper_joint, "axis", xyz=axis)
            SubElement(gripper_joint, "limit", lower="0", upper="0.025", effort="25", velocity="0.08")
            SubElement(gripper_joint, "dynamics", damping="0.05", friction="0.02")

    tree = ElementTree(robot)
    indent(tree, space="  ")
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return destination
