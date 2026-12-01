from roboarm_x.robotics.robot_builder import RobotBuilder
from roboarm_x.robotics.robot_store import RobotSpecStore


def test_robot_builder_creates_mixed_joint_robot():
    spec = (
        RobotBuilder("Hybrid Arm")
        .add_joint("base", "revolute", (0, 0, 1), -3.14, 3.14, 0.3)
        .add_joint("slide", "prismatic", (0, 0, -1), 0, 0.15, 0.2)
        .build()
    )
    assert spec.dof == 2
    assert [joint.kind for joint in spec.joints] == ["revolute", "prismatic"]


def test_robot_design_round_trip(tmp_path):
    spec = RobotBuilder("Saved Design").add_joint("j1").add_joint("j2", axis=(0, 1, 0)).build()
    path = RobotSpecStore.save(spec, tmp_path / "saved_robot.json")
    loaded = RobotSpecStore.load(path)
    assert loaded == spec
