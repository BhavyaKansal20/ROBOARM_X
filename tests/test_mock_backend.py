from roboarm_x.config.robot_specs import industrial_6dof
from roboarm_x.hardware.mock_backend import MockRobotBackend
from roboarm_x.robotics.robot_model import RobotModel


def test_mock_backend_obeys_common_backend_contract():
    robot = RobotModel(industrial_6dof())
    backend = MockRobotBackend(robot)
    backend.connect()
    targets = [0.2, 0.1, 0.0, 0.0, 0.0, 0.0]
    backend.set_joint_targets(targets)
    backend.step(20)
    states = backend.read_joint_states()
    assert len(states) == robot.dof
    assert states[0].position > 0
    backend.emergency_stop()
    frozen = tuple(state.position for state in backend.read_joint_states())
    backend.step(10)
    assert tuple(state.position for state in backend.read_joint_states()) == frozen
